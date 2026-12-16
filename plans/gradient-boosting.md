# Plan: component-based gradient boosting (reproducing XGBoost)

Branch: `feature/gradient-boosting`. Status: plan only, nothing implemented yet.
This file is removed (or moved into the docs) before the branch is merged.

## Goal

Make XGBoost, Friedman's gradient boosting machine (GBM) and its stochastic variant
*presets* of `WhiBoEnsembleClassifier` (and a new `WhiBoEnsembleRegressor`), in the same
way that bagging, random forest and AdaBoost are presets already. Every design decision
of these algorithms (loss, step, split gain, leaf value, regularization, sampling,
missing values) becomes a sub-problem with interchangeable components, so that
`ComponentSearchCV` can also design new boosting algorithms.

Success criteria:

1. With the `xgboost` preset and `tree_method="exact"` settings, predictions match the
   `xgboost` package to about 1e-6 on continuous data without ties (regression, binary,
   multiclass).
2. With the `gbm` preset, predictions match scikit-learn's `GradientBoostingRegressor` and
   `GradientBoostingClassifier` to about 1e-6.
3. Every new component can be combined with the others and with the existing ensemble and
   tree components, and appears in the catalogue and the search space.

Out of scope: XGBoost's engineering (column blocks, sparsity-aware storage, parallel and
GPU training, external memory). The results should match; the speed will not.

## Why the current ensemble family can't do it

* Its boosting is AdaBoost-style (`reweighting="adaboost"`/`"samme_r"`): it reweights cases
  and fits every member to the class labels. Gradient boosting fits each tree to the
  gradient (and Hessian) of a loss and adds the tree outputs.
* Its members are classifiers combined by voting or averaging probabilities. Gradient
  boosting uses regression trees and sums raw scores (log-odds for classification).
* The combination and ensemble-pruning sub-problems do not apply to an additive model.
* There is no regression ensemble.

## What already exists and can be reused

* **Regression tree statistics.** `WhiBoTreeRegressor` keeps `(sum w, sum w*y, sum w*y^2)`
  per node (`tree/_regression.py`). If a tree is fitted with weight `w_i = h_i` and target
  `y_i = -g_i / h_i`, then for every node `sum w = H` and `sum w*y = -G`. The XGBoost gain
  and leaf value are functions of these two numbers, so **the tree's core needs no change**;
  they are a new split criterion and a new leaf component.
* **Option binding.** `_bind_options` (`tree/_tree.py`) already passes keyword options such
  as `entropy_order` to components that declare them; `reg_lambda` and `reg_alpha` can be
  passed the same way.
* **Per-node feature sampling.** The regression tree's `attribute_selection="random"` with
  `max_features` is XGBoost's `colsample_bynode`.
* **Histogram-like splits.** `numerical_split="quantile"` approximates `tree_method="approx"`
  and `"hist"`.
* **Leaf-wise growth.** `max_leaf_nodes` grows the tree best-first (LightGBM-style
  `grow_policy="lossguide"`).
* **Instance and feature sampling.** `SAMPLING` (`none`, `subsample`, `bootstrap`) and
  `FEATURE_SAMPLING` (`none`, `random_subspace`, `rotation`) of the ensemble family give
  `subsample` and `colsample_bytree`, and new combinations (rotation + boosting).

## XGBoost facts verified against xgboost 3.2.0

Probes run on 2026-12-16 with the installed `xgboost` package:

* Split gain = `G_L^2/(H_L+lambda) + G_R^2/(H_R+lambda) - G^2/(H+lambda)`. This is
  **without** the factor 1/2 of the paper; the dumped `gain` matched to 1e-6.
* Leaf value = `-G/(H+lambda)`, then multiplied by `learning_rate`; matched to 1e-9.
* `exact` thresholds are midpoints between consecutive distinct values, like the WhiBo tree.
  `hist` thresholds are bin edges.
* `gamma` (`min_split_loss`) differs by tree method. With `exact` it is **post-pruning**:
  on a near-XOR target, a root split with gain 0.75 survived `gamma=3` because its children
  (gain 48.8) were kept. With `hist` the same root was not split: there `gamma` stops growth.
  The WhiBo tree needs both: `min_gain` already stops growth; post-pruning becomes a new
  pruning component.
* A split is made only if its gain is strictly positive (an exact XOR is not split at all).

To check during implementation: the multiclass Hessian (believed to be `2 p (1 - p)` in
XGBoost's `multi:softprob`), the default `base_score` (estimated from the data since
XGBoost 2.0; parity tests set it explicitly), `min_child_weight` semantics (sum of Hessians
in each child, default 1) and `max_delta_step`.

## Design

### Where it lives (decided 2026-12-16)

Gradient boosting is **part of `WhiBoEnsembleClassifier`**, so that one search space covers
bagging, AdaBoost and gradient boosting, and `ComponentSearchCV` can choose the kind of
ensemble too. A new `WhiBoEnsembleRegressor` shares the same sub-problems (independent
members and gradient boosting; no AdaBoost).

* The *reweight instances* sub-problem (`reweighting`) gains the gradient components:
  `None` (independent members), `adaboost`, `samme_r`, `gradient`, `treeboost`, `newton`.
* The gradient components bring conditional parameters (`loss`, `init`, early stopping),
  nested in the search space under their component, as `pruning` nests `ccp_alpha`.
* With a gradient component, members are regression trees fitted to the gradients
  (`base_estimator=None` means `WhiBoTreeRegressor`; a classifier is rejected),
  *combine members* is `"additive"` (sum of the scores, then sigmoid or softmax) and
  *prune ensemble* must be `None`. `"auto"` combination picks `"additive"`; any other
  combination or pruning with a gradient component raises an error, and the catalogue
  search space only nests valid combinations.
* Multiclass rounds fit one tree per class; `estimators_` stays a flat list in the order
  round 1 class 1, round 1 class 2, ..., with `n_trees_per_round_`. Attributes that mean
  nothing for an additive model (`oob_score_`, `estimator_accuracies_`) are not set.

### Sub-problems added to the ensemble

| Sub-problem | Parameter | Components |
|---|---|---|
| Reweight instances (boosting step) | `reweighting` | new: `gradient` (tree fitted to the negative gradient, leaves = tree means; Friedman 2001), `treeboost` (gradient tree, Newton leaf values; Friedman 2001 / scikit-learn), `newton` (tree fitted with weights `h` and targets `-g/h`, Newton gain and leaves; Chen & Guestrin 2016) |
| Loss (only with a gradient step) | `loss` | regression: `squared_error`, `absolute_error`, `huber`, `quantile`, `poisson`; classification: `log_loss` (binary logistic, multiclass softmax), `exponential` |
| Initial prediction (only with a gradient step) | `init` | `optimal` (mean, log-odds of the prior, median, ...), `zero`, a number |
| Combine members | `combination` | new: `additive` (only with a gradient step) |
| Sample instances | `sampling` | reused: `none`, `subsample` (stochastic GBM, Friedman 2002), `bootstrap`; new later: `goss` (LightGBM) |
| Sample features | `feature_sampling` | reused: `none`, `random_subspace` (`colsample_bytree`), `rotation` |
| Shrinkage | `learning_rate` | number |
| Dropout | `dropout` | `none`; later `dart` (Rashmi & Gilad-Bachrach 2015) |
| Early stopping | `n_iter_no_change`, `validation_fraction` | none or hold-out |
| Base learner | `base_estimator` | `WhiBoTreeRegressor` by default; any regressor for `gradient`; `newton` and `treeboost` need `sample_weight` support |

The tree's own components set the rest: `criterion`, `leaf_prediction`, `max_depth`,
`max_leaf_nodes`, `attribute_selection`, `numerical_split`, `missing_values`, `pruning`.

### New tree components (regression tree)

| Sub-problem | Component | Definition |
|---|---|---|
| Evaluate split (`criterion`) | `newton_gain` | `T(G_L)^2/(H_L+lambda) + T(G_R)^2/(H_R+lambda) - T(G)^2/(H+lambda)` with `T` the soft threshold by `reg_alpha` (L1); from `(sum w, sum w y)` |
| Label leaf (`leaf_prediction`) | `newton` | `-T(G)/(H+lambda)` = `T(sum w y)/(sum w + lambda)` |
| Stop (`min_weight_leaf`) | new stopping parameter | every child needs `sum w >= min_weight_leaf` (XGBoost's `min_child_weight` when `w = h`); also useful on its own |
| Prune (`pruning`) | `critical_gain` | critical value pruning (Mingers 1987) with a fixed critical value `critical_gain`: bottom-up removal of splits whose gain is below it and whose children are leaves (XGBoost `exact` gamma) |
| Handle missing values (`missing_values`) | `learned_direction` | each split sends missing values to the side that gives the larger gain (sparsity-aware split finding, Chen & Guestrin 2016) |

New tree parameters: `reg_lambda=0.0` and `reg_alpha=0.0` (used only by the Newton
components, bound with `_bind_options`), `min_weight_leaf=0.0`, and `gamma` for the pruning.

**Gain scale.** The existing regression criteria return a gain *per unit of node weight*,
and best-first growth ranks nodes by `gain * n_samples`. XGBoost's gain is absolute, and
`gamma` and `max_leaves` depend on that. Components will declare whether their gain is
absolute (an attribute on the registered function), and the tree will use it as is in the
`min_gain` comparison and the best-first priority.

### Presets

| Preset | Settings |
|---|---|
| `gbm` | `step="treeboost"`, `criterion="friedman_mse"`, `max_depth=3`, `learning_rate=0.1`, `n_estimators=100` (Friedman 2001; scikit-learn's defaults) |
| `stochastic_gbm` | `gbm` with `sampling="subsample"`, `max_samples=0.5` (Friedman 2002) |
| `xgboost` | `step="newton"`, `criterion="newton_gain"`, `leaf_prediction="newton"`, `reg_lambda=1`, `gamma=0` (post-pruning), `min_weight_leaf=1`, `max_depth=6`, `learning_rate=0.3`, `missing_values="learned_direction"` (Chen & Guestrin 2016, `tree_method="exact"`) |
| `xgboost_hist` | `xgboost` with `numerical_split="quantile"` and gamma as `min_gain` (approximation of `tree_method="hist"`; bin edges differ) |
| `lightgbm` | `xgboost` with leaf-wise growth (`max_leaf_nodes=31`, no depth limit), `numerical_split="quantile"`, later `sampling="goss"` (approximation; Ke et al. 2017) |

## Decisions taken during implementation

* Phase 1 (done): `criterion="newton_gain"`, `leaf_prediction="newton"`, `min_weight_leaf`,
  `pruning="critical_gain"`; one XGBoost tree reproduced to ~1e-7.
* Phase 2 (done): `WhiBoEnsembleRegressor` (`ensemble/_regressor.py`, components in
  `ensemble/_gradient.py`, catalogue family `"ensemble_regression"`).
  * Defaults follow the classifier (`n_estimators=10`, `learning_rate=1.0`,
    `sampling="bootstrap"`); the presets set the boosting values. With a gradient step and
    no base estimator, members are `WhiBoTreeRegressor(max_depth=3)`.
  * The regressor's `combination` and `loss` registries are not search genes: `"auto"`
    combination picks `additive` for gradient steps, and `loss` (with `learning_rate`) is
    nested under each gradient step. So a search never pairs a gradient step with
    averaging. The classifier's `combination` and `ensemble_pruning` genes are solved in
    phase 3.
  * TreeBoost needs `apply(X)`; added to both WhiBo trees (scikit-learn trees have it).
  * scikit-learn conventions copied for parity: without sample weights the initial
    constant is `np.median`/`np.percentile`; leaf line searches and the Huber threshold use
    the inverted-CDF weighted percentile with unit weights.
  * Parity found: `gbm` = `GradientBoostingRegressor` to 1e-15 for squared error and
    weighted Huber; absolute/quantile agree until the first exactly tied split (scikit-learn
    breaks ties by a random feature order). `xgboost` = `XGBRegressor(exact)` to ~1e-7
    until float32 rounding decides a near tie between thresholds (round ~26 of 100 on 400
    cases); the scores then still agree within 0.01 R^2. XGBoost's default `base_score`
    is the mean, which is `init="auto"`.
* Phase 3 (done): gradient boosting in `WhiBoEnsembleClassifier`.
  * The boosting loop moved to `ensemble/_boosting.py` (`fit_boosting`, `BoostingFit`),
    shared by both estimators; regression losses go through `ScalarLoss`. One sample and
    one feature map per round, K trees per round.
  * Losses (`LOSS` registry, family `"ensemble"`): `log_loss` (scikit-learn's leaves,
    (K-1)/K factor), `softprob` (XGBoost's multiclass Hessian `2p(1-p)`, verified; equals
    `log_loss` for binary) and `exponential` (binary only).
  * Members are regressors (default `WhiBoTreeRegressor(max_depth=3)`); combination must be
    `auto`/`additive`, pruning is refused. `decision_function` and the staged methods exist
    only after gradient fitting (`available_if`). Early stopping splits stratified.
  * Search: a class hook `_search_space_hook(genes)`, called by
    `search_space_from_catalogue`, removes the `combination` and `ensemble_pruning` genes
    and nests them (with `stacking_cv`, `pruning_fraction`) under the non-gradient
    reweighting alleles. `ensemble_component_grid()` stays the 720 non-gradient grid.
  * Parity found: `gbm` = `GradientBoostingClassifier` to 1e-15 on all rounds (binary and
    multiclass log loss, exponential, with and without weights); `xgboost` =
    `XGBClassifier(exact)` to ~1e-7 on all rounds tested (binary and multiclass, weighted
    and not).
* Phase 4 (done): `missing_values="learned_direction"` in both trees (`_learned_direction_split`
  in `tree/_tree.py`; a split tuple may carry the default child as a sixth element).
  * XGBoost exact conventions copied: candidates enumerated as forward (missing right,
    lowest threshold wins ties), then known-vs-missing, then backward (missing left,
    highest threshold wins). The known-vs-missing threshold is `max + |max| + 1e-6`.
    Splits without missing values default left, right when the column had missing values
    anywhere in training (XGBoost only runs the forward pass for such columns).
  * Categorical splits: missing values join the group where they score best.
  * Ensembles pass NaN through when `get_tags(base).input_tags.allow_nan` and the feature
    sampling is not rotation (`members_accept_nan` in `_boosting.py`); tags follow.
  * Parity found: one tree to ~1e-8 (depth 1-5); `xgboost` presets on 20-50 % missing
    data, train and new data, weighted and not: classifiers on all 100 rounds, regressor
    on all rounds in most runs, one run diverging at round 64 at a float32 near tie
    (gains equal to 1e-6 relative).
* Phase 5 (done): `_numba.best_regression_splits` (squared_error, friedman_mse,
  newton_gain, with min_weight_leaf, reg_lambda/alpha and the non-negative clamp), the
  regressor's `engine` parameter. Same operation order as NumPy: trees are bitwise
  identical in all tested configurations. Timings (s; tree depth 8; presets 100 rounds):

  | n x d | tree numpy | tree numba | xgboost numpy | xgboost numba | XGBRegressor exact | gbm numpy | gbm numba | sklearn GBR |
  |---|---|---|---|---|---|---|---|---|
  | 2 000 x 10 | 0.09 | 0.04 | 2.98 | 1.92 | 1.26 | 1.12 | 0.57 | 0.48 |
  | 20 000 x 20 | 0.63 | 0.14 | 53.2 | 10.7 | 1.53 | 25.3 | 5.6 | 11.4 |

  The rest of the time is Python node handling (`_apply_split`, routing, prediction).
* Phase 6 (done): catalogue entries were already complete (descriptions, sources,
  references, nested search parameters); search over both boosting spaces was covered in
  phases 2-3. Added: named algorithms in `run_component_experiment` and
  `preset_algorithms`; docs in the experiments and search guides. Not added: boosting rounds
  as the budget of the multi-fidelity search (its resource is the data sample).
* Phase 7 (done):
  * Tree: `numerical_split="binned"` (global edges once per tree, midpoints between distinct
    values or at quantiles; histogram search vectorized over features; training partitions
    equal exact search when bins >= distinct values); `monotonic_cst` (scikit-learn's
    HistGradientBoosting rule: clipped child values must respect the constraint, children
    bounded at the mid-point, leaves clipped; numba for unconstrained features only);
    `oblivious=True` (level-wise, one split by total gain; histogram path with bins;
    missing values left; empty leaves inherit the nearest non-empty ancestor's value).
  * Ensembles: `sampling="goss"` (|g h| ranking, (1 - a) / b amplification through the fit
    weights, no sampling in the first 1 / learning_rate rounds, as LightGBM);
    `boosting="dart"` (XGBoost's drop rule and normalize_type="tree");
    `boosting="ordered"` (one random permutation; structure from derivatives at prefix leaf
    estimates, `_ordered_values`; final leaves from the plain derivatives, by the member's
    leaf rule or TreeBoost's line search). Shared search hook `nest_gradient_genes`.
  * Presets: `lightgbm` (leaf-wise 31 leaves, 255 bins, min 20 cases), `catboost` (ordered,
    oblivious depth 6, lambda 3, 254 bins), `dart` (xgboost + dart). No parity is claimed
    with LightGBM or CatBoost (different binning, CatBoost's cosine score and categorical
    statistics are not reproduced).

## Phases

Each phase ends with passing tests and a commit on this branch.

1. **Tree components.** `newton_gain`, the `newton` leaf, `reg_lambda`/`reg_alpha`,
   `min_weight_leaf`, absolute-gain handling, `critical_gain` pruning.
   Tests: gain and leaf values computed by hand; a one-tree regression with
   `w = 1, y = residual` reproduces the XGBoost dump (split, threshold, gain, leaves) for
   depth 1-3; the near-XOR case keeps the root split under post-pruning; existing tree
   tests unchanged.
2. **`WhiBoEnsembleRegressor` with gradient boosting.** Independent members (bagging for
   regression), losses, the three gradient steps, `init`, shrinkage,
   instance and feature sampling, early stopping, `staged_predict`, the `gbm`,
   `stochastic_gbm` and `xgboost` presets.
   Tests: parity with `GradientBoostingRegressor` (`gbm`, squared, absolute, Huber, quantile)
   and with `XGBRegressor(tree_method="exact")` (`xgboost`, squared error) over many
   rounds; scikit-learn estimator checks.
3. **Gradient boosting in `WhiBoEnsembleClassifier`.** The `additive` combination, the
   checks against invalid combinations, binary logistic (one tree per round) and
   multiclass softmax (one tree per class per round), `exponential` loss, `predict_proba`,
   `decision_function`, `staged_predict_proba`.
   Tests: parity with `GradientBoostingClassifier` and `XGBClassifier(tree_method="exact")`
   (binary and multiclass; settles the softmax Hessian factor); estimator checks.
4. **Missing values.** `learned_direction` in the regression tree.
   Tests: parity with XGBoost on data with NaN.
5. **Speed.** A numba kernel for regression splits (`squared_error`, `friedman_mse`,
   `newton_gain`), like the one the classification tree has. Without it, hundreds of
   Python-grown trees are slow. Acceptance: same splits as NumPy; a timing table in the PR.
6. **Integration.** Catalogue entries with descriptions, sources and references; the
   gradient components with their nested parameters in `search_space_from_catalogue`
   (family `"ensemble"`, and a regression ensemble family); presets in the experiments module;
   `ComponentSearchCV` over the boosting space.
7. **Later components** (optional, separate PRs): `goss` sampling, `dart` dropout,
   histogram binning with XGBoost-like bin edges, monotone constraints, CatBoost's ordered
   boosting and oblivious trees.
8. **Docs and release.** User guide page "Gradient boosting" (idea, math, components,
   presets, how close each preset is), API, README table, CHANGELOG, a section in the
   ensembles slide deck. Then remove this plan file and merge.

## Risks

* **Exact parity is fragile.** Ties between equal gains, float summation order and
  `base_score` can change a split. Parity tests use continuous data without ties, set
  `base_score`, and compare predictions with a tolerance.
* **Speed.** Python tree growth per round is the bottleneck; phase 5 is needed before the
  presets are practical beyond small data.
* **Gain scale change.** Absolute gains must not change the behaviour of existing criteria;
  the existing tree tests guard this.
* **Hessians near zero** (confident logistic predictions) give huge targets `-g/h` with tiny
  weights. That is harmless for `newton_gain` (it uses only `sum w` and `sum w y`) but not for
  other criteria with `step="newton"`; clip `h` from below as XGBoost does.

## References

* Chen, T., Guestrin, C. (2016). XGBoost: a scalable tree boosting system. *KDD 2016*,
  785-794.
* Friedman, J. H. (2001). Greedy function approximation: a gradient boosting machine.
  *Annals of Statistics* 29(5):1189-1232.
* Friedman, J. H. (2002). Stochastic gradient boosting. *Computational Statistics & Data
  Analysis* 38(4):367-378.
* Ke, G., Meng, Q., Finley, T., et al. (2017). LightGBM: a highly efficient gradient
  boosting decision tree. *NeurIPS 2017*.
* Prokhorenkova, L., Gusev, G., Vorobev, A., Dorogush, A. V., Gulin, A. (2018). CatBoost:
  unbiased boosting with categorical features. *NeurIPS 2018*.
* Rashmi, K. V., Gilad-Bachrach, R. (2015). DART: dropouts meet multiple additive
  regression trees. *AISTATS 2015*, PMLR 38:489-497.
