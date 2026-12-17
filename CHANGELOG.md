# Changelog

All notable changes to pywhibo are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this
project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html). While the
version is below 1.0, a minor release (0.x.0) may change default behaviour; such changes are
listed under **Changed**.

## [Unreleased]

### Added

- `pywhibo.plot`, plots of fitted estimators, searches and experiments; matplotlib is an
  optional dependency (`pip install "pywhibo[plot]"`), imported only when a function is
  called. Every function draws on `ax` (a new figure when omitted) and returns it.
  - Models: `plot_tree` (WhiBo trees with binary, multiway, categorical and oblique splits,
    and the threshold tree of `WhiBoClusterExplainer`) and `plot_decision_boundary`.
  - Clustering: `plot_clusters`, `plot_dendrogram` (with the cut height),
    `plot_condensed_tree` (icicle plot of the HDBSCAN hierarchy), `plot_coassociation`,
    `plot_feature_weights` and `plot_evaluation_history`.
  - Cluster profiles, for any clusterer: `plot_cluster_lines` and `plot_cluster_radar`
    (line and radar charts of the cluster centres over the scaled features),
    `plot_cluster_heatmap` (objects or centres grouped by cluster, with the features
    clustered too) and `cluster_profiles` (the centres as a matrix).
  - Bayesian network classifiers: `plot_bayes_network`.
  - Search and experiments: `plot_search_history`, `plot_component_frequencies`,
    `plot_points` and `plot_critical_difference` (Demšar's diagram with the Friedman
    test and the Nemenyi critical difference, `nemenyi_critical_difference`).
- A visualization guide and gallery example; the `plot` extra, and matplotlib in the
  `test` extra.

## [0.8.0] - 2026-12-17

### Added

- Clustering: a *weight features* sub-problem in `WhiBoClustering`, `feature_weighting`:
  `"wkmeans"` (Huang et al. 2005), `"ewkm"` (entropy-weighted, per cluster; Jing et al.
  2007) and `"minkowski_weighted"` (MWK-means; de Amorim & Mirkin 2012), with
  `feature_weights_`.
- Clustering: a *model cluster shape* sub-problem, `cluster_shape`: Gaussian clusters with
  `"spherical"`, `"diagonal"`, `"full"` or `"tied"` covariances (classification EM with the
  hard assignment) and `"gustafson_kessel"` (also fuzzy), plus the assignment `"gaussian"`
  (EM for Gaussian mixtures, `log_likelihood_`). `predict_proba` for the soft assignments.
- Clustering: semi-supervised clustering, `constraints`: `"cop"` (COP-k-means), `"pck"`
  (PCK-means), `"seeded"` and `"seed_constrained"` (Seeded- and Constrained-KMeans), with
  `must_link` / `cannot_link` pairs and partial labels `y` passed to `fit`; `n_violations_`.
- Clustering: a *choose representation space* sub-problem, `representation`: `"kernel"`
  (kernel k-means through a Nystroem map, exact with every object a landmark) and
  `"spectral"` (Ng-Jordan-Weiss embedding, with an out-of-sample extension for `predict`).
- `WhiBoHierarchicalClustering`: agglomerative clustering with a *link clusters* sub-problem
  (Lance-Williams updates: single, complete, average, weighted, centroid, median, Ward,
  flexible beta, or a callable) and a *cut the dendrogram* sub-problem (`n_clusters`,
  `distance_threshold`, `largest_gap`, `mojena`, `evaluation`, `inconsistency`); presets for
  the classic methods.
- `WhiBoDensityClustering`: density-based clustering as a single-linkage hierarchy of a
  density-aware dissimilarity (Campello et al. 2013), with the sub-problems *estimate density*
  (`distance`, `reachability`, `snn`), *extract clusters* (`cut`, `eom`, `leaf`) and *handle
  border objects* (`noise`, `dbscan`, `nearest`). Presets `dbscan`, `dbscan_star`, `hdbscan`,
  `hdbscan_leaf`, `snn`; DBSCAN and HDBSCAN agree with scikit-learn's.
- `WhiBoConsensusClustering`: cluster ensembles with *sample instances* (`none`, `subsample`,
  `bootstrap`), *sample features* (`random_subspace`, `random_projection`), a random number
  of clusters per member (`k_range`) and *combine clusterings* (`eac` with a lifetime cut,
  `cspa`, `mcla`, `voting`).
- `WhiBoClusterExplainer`: explains any clustering by a threshold tree (*explain clusters*:
  `imm`, `exkmc`, `surrogate`), with interval rules (`rules`, `export_text`), `agreement_`
  and the price of explainability (`price_`).
- User guide pages for hierarchical, density-based, consensus and explainable clustering;
  sections on feature weighting, cluster shape, constraints and representation spaces in
  the clustering guide and deck; a new slide deck, *Beyond representatives*.

### Changed

- Overview deck: catalogue counts of 0.8.0 (400 entries), search-space sizes recomputed
  from the catalogue, 16 clustering and 7 ensemble sub-problems, gradient boosting, a
  slide on the four new clustering estimators and the new deck in the deck list. The
  clustering deck points to the new deck.
- Documentation: the concepts page lists every estimator and its catalogue family, the
  ensembles guide names the *loss* and *boost* sub-problems, and the landing page names
  the newer classic algorithms.
- README: the new clustering estimators and their deck in the families table, the
  *loss* sub-problem in the ensembles table, and notes on the limitations of the new
  clustering estimators (`predict`, memory, missing values).

## [0.7.0] - 2026-12-17

### Added

- Newton components of the regression tree, the first step towards gradient boosting:
  `criterion="newton_gain"` (XGBoost's split gain, with `reg_lambda` and `reg_alpha`) and
  `leaf_prediction="newton"`. With them one tree of XGBoost (`tree_method="exact"`) is
  reproduced to its float32 precision.
- `min_weight_leaf` stop criterion in both trees (XGBoost's `min_child_weight` for Newton
  trees).
- `pruning="critical_gain"` in both trees: critical value pruning with a fixed critical value
  `critical_gain` (XGBoost's `gamma` with exact splits).
- `apply(X)` in both trees: the leaf each sample reaches.
- `WhiBoEnsembleRegressor`: independent members (bagging, random subspace, rotation forest;
  average or median) and **gradient boosting**. The *reweight instances* sub-problem takes
  the gradient steps `"gradient"`, `"treeboost"` (leaf line search) and `"newton"`
  (second order), with the losses `squared_error`, `absolute_error`, `huber`, `quantile` and
  `poisson`, `init`, early stopping (`n_iter_no_change`) and `staged_predict`. The presets
  `gbm`, `stochastic_gbm` and `xgboost` reproduce scikit-learn's `GradientBoostingRegressor`
  and `XGBRegressor(tree_method="exact")` on continuous data.
- Gradient boosting in `WhiBoEnsembleClassifier`: the gradient steps as `reweighting`, the
  losses `log_loss`, `softprob` (XGBoost's multiclass Hessian) and `exponential`, `init`,
  early stopping, `decision_function`, `staged_predict`, `staged_predict_proba` and
  `staged_decision_function`. Members are regression trees, one per class and round. The
  presets `gbm`, `stochastic_gbm` and `xgboost` reproduce scikit-learn's
  `GradientBoostingClassifier` and `XGBClassifier(tree_method="exact")` on continuous data.
- `missing_values="learned_direction"` in both trees: XGBoost's sparsity-aware split finding,
  where every split learns the branch of the missing values. The ensembles accept missing
  values when their members do (not with `rotation`), and the `xgboost` presets use it; they
  reproduce XGBoost with missing values in training and in new data.
- `engine` parameter of `WhiBoTreeRegressor`: with numba installed, a compiled,
  multi-threaded split search for `squared_error`, `friedman_mse` and `newton_gain`
  (identical trees; gradient boosting about 5x faster).
- Components of LightGBM, CatBoost and DART:
  - `numerical_split="binned"` in both trees: global bin edges (at most `n_quantiles` bins per
    feature) and histogram split search, as XGBoost's `hist` and LightGBM;
  - `monotonic_cst` in `WhiBoTreeRegressor` (monotonic predictions; also for boosted
    ensembles of such trees);
  - `oblivious=True` in `WhiBoTreeRegressor`: CatBoost's symmetric trees;
  - `sampling="goss"` (LightGBM's gradient-based one-side sampling, with `top_rate` and
    `other_rate`) in both ensembles;
  - a *boost* sub-problem, `boosting="plain"`, `"dart"` (with `drop_rate`, `skip_drop`) or
    `"ordered"` (CatBoost's ordered boosting), in both ensembles;
  - presets `lightgbm`, `catboost` and `dart` in both ensembles.
  The search space nests `goss` and the boosting schemes under the gradient steps.
- `run_component_experiment` accepts named algorithms (a dict of estimators, each combined
  with `param_grid`), and `preset_algorithms` builds them from the presets of any WhiBo
  estimator, so presets such as `gbm` and `xgboost` can be compared with the 5x2cv design.
  Base estimators are described by their non-default parameters in the summary and rules.
- `search_space_from_catalogue` lets an estimator restructure its genes; the ensemble
  classifier nests the combination and ensemble pruning under the non-gradient
  reweighting components, so searches only build valid ensembles.
- A *Gradient boosting* user guide page (the idea and mathematics, steps, losses, boosting
  schemes, GOSS, tree components, presets and how close each is to the original), and a
  gradient boosting section in the ensembles slide deck.

### Changed

- Best-first growth (`max_leaf_nodes`) and feature importances use an absolute split gain
  (`newton_gain`) as it is, instead of scaling it by the node size.

## [0.6.0] - 2026-12-16

### Added

- `FitnessSurrogate` and `FitnessEvaluator`: cheaper fitness on a sample of the data, with
  fewer folds or a hold-out split, as a single surrogate or a schedule of growing fidelity
  (`surrogate=`, `surrogate_generations=`). Every evaluation is logged with its level,
  sample size, folds and time (`evaluations_`, `evaluation_time_`).
- `BayesianComponentSearchCV`: SMAC-style Bayesian optimization over the component space,
  with random forest, extra trees, Gaussian process or any regressor as the model; the
  `ei`, `pi`, `ucb` and `ei_per_second` acquisitions; batches by the constant-liar
  heuristic; surrogate stages with warm start; and a final re-evaluation of the best
  algorithms.
- `MultiFidelityComponentSearchCV`: successive halving, Hyperband and BOHB
  (`method="halving" | "hyperband" | "bohb"`) over samples of the data.
- `ComponentSearchCV(strategy="random", n_iter=...)`: random search.
- Racing of the cross-validation folds in all searches (`racing="friedman"` or
  `"t-test"`, `racing_alpha`, `racing_min_folds`), after F-Race: algorithms that are
  significantly worse than the best are dropped after a few folds. `n_fold_fits_` counts
  the fits.
- Ensemble selection (Caruana et al. 2004) of the best algorithms in all searches
  (`ensemble_size=`), used by `predict`, `predict_proba` and `score`
  (`ensemble_`, `ensemble_members_`, `ensemble_weights_`, `ensemble_score_`).
- Tournament selection (`selection="tournament"`, `tournament_size`) and model-guided
  offspring (`offspring_factor`) in the genetic algorithm.
- `max_time`, `callbacks` and `EarlyStopping` in all searches; `stop_reason_` says why a
  search stopped early.

### Changed

- `ComponentSearchCV(strategy="exhaustive")` evaluates the combinations in batches of
  `population_size` on the same folds; with a surrogate, every combination is screened and
  the best `final_evaluation` ones are re-checked with the full fitness.
- Samples drawn for a surrogate are never smaller than needed for the folds: the number of
  folds times the number of classes (or enough for both sides of a hold-out split).

## [0.5.2] - 2026-12-16

### Added

- Miloš Jovanović and Milan Vukićević as authors (package metadata, `CITATION.cff`, README,
  documentation and slides).

- `CHANGELOG.md`, contributing guidelines, issue and pull request templates, and a test
  workflow that runs on every push and pull request.

- Beamer lecture decks in `slides/`: an overview, plus one deck per family (trees, clustering,
  rules, ensembles, nearest neighbours, Bayesian networks). Each explains the idea, the
  components, the mathematics and worked examples.

### Fixed

- `ComponentSearchCV(WhiBoClustering())` and `search_space_from_catalogue(WhiBoClustering())`
  failed with `AttributeError` when no search space was given.

- Nearest-neighbours guide: corrected the number of metrics and the size of the default search
  space (14 normalizations, 12 distances). Also corrected the description of Samworth's
  weights, which get steeper as the dimension grows; they are not almost uniform.

## [0.5.1] - 2026-12-15

### Added

- `ivanovic_order` parameter for `WhiBoClustering`, `WhiBoKNNClassifier` and
  `WhiBoKNNRegressor`. It sets the order in which features enter the Ivanović distances:
  - `"correlation"` (default) follows Jeremić's procedure. Features are reordered by their
    absolute correlation with the distance to the referent object (the minimum of every
    feature), and the I-distance is recomputed until the order is stable.
  - `"given"` keeps the column order.
  - An array of feature indices sets the order explicitly.
- Fitted attribute `ivanovic_order_`, the order that was used.

### Changed

- By default the I-distances use the correlation order instead of the column order. Use
  `ivanovic_order="given"` to get the 0.5.0 behaviour.

## [0.5.0] - 2026-12-15

### Added

- Ivanović I-distance (`distance="ivanovic"`) and Jeremić's I²-distance
  (`distance="ivanovic_squared"`) for clustering and nearest neighbours. Standard deviations
  and partial correlations are estimated on the training data. As a result, the I-distance
  is a weighted city-block distance and the I²-distance is a weighted squared Euclidean
  distance.

### Fixed

- `merge="ward"` no longer squares a fitted distance that is already squared.

## [0.4.0] - 2026-12-14

### Added

- **Decision trees**
  - Split evaluations `"tsallis"`, `"renyi"` (parameter `entropy_order`), `"grassberger"`,
    `"asymmetric_entropy"`, `"auc"` and `"bayes"`.
  - Categorical split `"pca_ordering"` (Coppersmith, Hong & Hosking).
  - Attribute selections `"guide"` (GUIDE curvature tests) and `"permutation"` (Frank &
    Witten permutation tests, parameter `n_permutations`). `WhiBoTreeRegressor` gains
    `selection_alpha`.
  - Pruning `"mdl"` and `"optimal_size"` (OPT, Bohanec & Bratko; parameter
    `pruning_leaves`).
- **Clustering**
  - Split decisions `"duda_hart"`, `"pseudo_t2"` and `"beale"` (parameter `split_alpha`).
  - Assignments `"entropy"` (parameter `temperature`) and `"noise_cluster"` (parameters
    `noise_distance` and `noise_factor`).
  - Initializations `"greedy_kmeans++"`, `"var_part"`, `"kaufman"` and
    `"anomalous_pattern"`.
  - Evaluations `"generalized_dunn"`, `"cop"`, `"c_index"` and `"simplified_silhouette"`.
  - Merge `"ward"`.
  - Distances `"kl_divergence"` and `"itakura_saito"`.
  - Normalizations `"robust"` and `"yeo_johnson"`.
  - Update `"lp_center"`.
  - Fitted attributes `noise_distance_` and `temperature_`.

### Changed

- `attribute_selection="guide"` is now GUIDE. It was previously an alias of
  `"significance"` (QUEST); use `"significance"` for the old behaviour.

## [0.3.0] - 2026-12-14

### Added

- Oblique (multivariate) splits for `WhiBoTreeClassifier` and `WhiBoTreeRegressor`.
  - New parameters: `oblique_split`, `oblique_trials` and `max_oblique_features`.
  - Components for classification: `"cart_lc"`, `"oc1"`, `"householder"`, `"lda"`,
    `"logistic"` and `"random_projection"`.
  - Components for regression: `"cart_lc"`, `"oc1"`, `"linear"` and `"random_projection"`.
- Presets `"cart_lc"`, `"oc1"` and `"hhcart"`.

### Fixed

- `cv_cost_complexity` pruning no longer prunes a dominant root split to a single leaf.

## [0.2.1] - 2026-12-13

### Added

- Citation information: `CITATION.cff` and a "Citing pywhibo" section in the README.
- GitHub Action that publishes releases to PyPI with trusted publishing.
- Links to the source code, PyPI and the documentation.

## [0.2.0] - 2026-12-13

First public release. It includes:

- White-box, component-based estimators compatible with scikit-learn:
  - decision trees (`WhiBoTreeClassifier`, `WhiBoTreeRegressor`);
  - clustering (`WhiBoClustering`);
  - rule induction (`WhiBoRuleClassifier`);
  - ensembles (`WhiBoEnsembleClassifier`);
  - nearest neighbours (`WhiBoKNNClassifier`, `WhiBoKNNRegressor`);
  - Bayesian network classifiers (`WhiBoBayesClassifier`).
- The component catalogue, automatic algorithm design with `ComponentSearchCV`, and the
  experiments module.

[Unreleased]: https://github.com/sandroradovanovic/pywhibo/compare/v0.8.0...HEAD
[0.8.0]: https://github.com/sandroradovanovic/pywhibo/compare/v0.7.0...v0.8.0
[0.7.0]: https://github.com/sandroradovanovic/pywhibo/compare/v0.6.0...v0.7.0
[0.6.0]: https://github.com/sandroradovanovic/pywhibo/compare/v0.5.2...v0.6.0
[0.5.2]: https://github.com/sandroradovanovic/pywhibo/compare/v0.5.1...v0.5.2
[0.5.1]: https://github.com/sandroradovanovic/pywhibo/compare/v0.5.0...v0.5.1
[0.5.0]: https://github.com/sandroradovanovic/pywhibo/compare/v0.4.0...v0.5.0
[0.4.0]: https://github.com/sandroradovanovic/pywhibo/compare/v0.3.0...v0.4.0
[0.3.0]: https://github.com/sandroradovanovic/pywhibo/compare/v0.2.1...v0.3.0
[0.2.1]: https://github.com/sandroradovanovic/pywhibo/compare/v0.2.0...v0.2.1
[0.2.0]: https://github.com/sandroradovanovic/pywhibo/releases/tag/v0.2.0
