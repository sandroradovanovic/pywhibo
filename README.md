# pywhibo

[![PyPI](https://img.shields.io/pypi/v/pywhibo.svg)](https://pypi.org/project/pywhibo/)
[![Python](https://img.shields.io/pypi/pyversions/pywhibo.svg)](https://pypi.org/project/pywhibo/)
[![Tests](https://github.com/sandroradovanovic/pywhibo/actions/workflows/tests.yml/badge.svg)](https://github.com/sandroradovanovic/pywhibo/actions/workflows/tests.yml)
[![Documentation](https://readthedocs.org/projects/pywhibo/badge/?version=latest)](https://pywhibo.readthedocs.io)
[![License: GPL v3+](https://img.shields.io/badge/license-GPLv3%2B-blue.svg)](https://github.com/sandroradovanovic/pywhibo/blob/main/LICENSE)

White-box, component-based machine learning for scikit-learn: a Python port and
extension of the [WhiBo](https://whibo.fon.bg.ac.rs) framework (Faculty of
Organizational Sciences, University of Belgrade).

Authors: Sandro Radovanović, Miloš Jovanović, Milan Vukićević · [Documentation](https://pywhibo.readthedocs.io) · [Source](https://github.com/sandroradovanovic/pywhibo) · [Slides](https://github.com/sandroradovanovic/pywhibo/blob/main/slides/) · [Changelog](https://github.com/sandroradovanovic/pywhibo/blob/main/CHANGELOG.md) · [Contributing](https://github.com/sandroradovanovic/pywhibo/blob/main/CONTRIBUTING.md)

In WhiBo an algorithm is not a black box but an assembly of *reusable components*, one
per sub-problem. Classic algorithms (ID3, C4.5, CART, CHAID, k-means, X-means, Gaussian
mixtures, spectral clustering, Ward, DBSCAN, HDBSCAN, CN2, RIPPER, Random Forest, AdaBoost,
XGBoost, LightGBM, CatBoost, TAN, ...) are particular component choices, and new
algorithms are one parameter away. Every estimator is a regular scikit-learn estimator.

| Family | Estimators | Slides |
|---|---|---|
| Decision trees | `WhiBoTreeClassifier`, `WhiBoTreeRegressor` | [PDF](https://github.com/sandroradovanovic/pywhibo/blob/main/slides/01_trees.pdf) |
| Clustering | `WhiBoClustering` | [PDF](https://github.com/sandroradovanovic/pywhibo/blob/main/slides/02_clustering.pdf) |
| Hierarchical, density-based, consensus and explainable clustering | `WhiBoHierarchicalClustering`, `WhiBoDensityClustering`, `WhiBoConsensusClustering`, `WhiBoClusterExplainer` | [PDF](https://github.com/sandroradovanovic/pywhibo/blob/main/slides/07_clustering_families.pdf) |
| Rule induction (separate-and-conquer) | `WhiBoRuleClassifier` | [PDF](https://github.com/sandroradovanovic/pywhibo/blob/main/slides/03_rules.pdf) |
| Ensembles | `WhiBoEnsembleClassifier`, `WhiBoEnsembleRegressor` | [PDF](https://github.com/sandroradovanovic/pywhibo/blob/main/slides/04_ensembles.pdf) |
| Nearest neighbours | `WhiBoKNNClassifier`, `WhiBoKNNRegressor` | [PDF](https://github.com/sandroradovanovic/pywhibo/blob/main/slides/05_neighbors.pdf) |
| Bayesian network classifiers | `WhiBoBayesClassifier` | [PDF](https://github.com/sandroradovanovic/pywhibo/blob/main/slides/06_bayes.pdf) |

Each family has a slide deck that explains its idea, components and mathematics, with
figures and worked examples; the [overview deck](https://github.com/sandroradovanovic/pywhibo/blob/main/slides/00_overview.pdf) introduces the framework as a whole.

On top of the families:

* `pywhibo.catalogue` describes every component: what it does, the algorithm it comes
  from and a reference. `describe(estimator)` explains an assembled algorithm.
* `ComponentSearchCV` designs algorithms automatically with the evolutionary search of
  Jovanović et al. (2014).
* `pywhibo.experiments` reproduces the component experiments of the WhiBo papers: the
  5x2cv F test, win/draw/loss points and rules that explain which components work.
* `pywhibo.plot` draws fitted trees, clusterings, Bayesian network structures, searches
  and experiments (with matplotlib, an optional dependency).

```bash
pip install pywhibo             # from PyPI
pip install "pywhibo[fast]"     # optional: numba-compiled, multi-threaded tree and clustering kernels
pip install "pywhibo[plot]"     # optional: matplotlib for pywhibo.plot
```

For development, clone the repository and install it in editable mode with the test and
documentation dependencies (see [CONTRIBUTING.md](https://github.com/sandroradovanovic/pywhibo/blob/main/CONTRIBUTING.md)):

```bash
pip install -e ".[test,docs]"
```

Runnable examples are in [examples/](examples/); the Sphinx documentation is in
[docs/](docs/) (`make -C docs html`).

## Decision trees: `WhiBoTreeClassifier`, `WhiBoTreeRegressor`

| Sub-problem | Parameter | Components |
|---|---|---|
| Remove insignificant attributes | `remove_insignificant` | `None`, `"chi2_anova"`, `SignificanceFilter(...)` |
| Select attribute | `attribute_selection` | `None` (joint search), `"significance"` (QUEST), `"guide"` (GUIDE curvature tests), `"ctree"` (conditional inference), `"permutation"` (Frank & Witten permutation tests), `"random"` (Random Forest, `max_features`) |
| Create split (numerical) | `numerical_split` | `"binary"`, `"quantile"`, `"binned"` (global histograms, XGBoost `hist`/LightGBM), `"random"` (Extra-Trees), `"multiway_mdl"` (Fayyad-Irani), `"chaid"`, a list |
| Create split (oblique) | `oblique_split` | `None` (axis-parallel), `"oc1"` (OC1), `"cart_lc"` (CART-LC), `"householder"` (HHCART), `"lda"`, `"logistic"`, `"random_projection"` (Forest-RC/SPORF); `max_oblique_features`, `oblique_trials` |
| Create split (categorical) | `categorical_split` | `"binary"` (CART), `"multiway"` (ID3/C4.5), `"significant"` (CHAID), `"pca_ordering"` (Coppersmith et al.), `"all"`, a list |
| Evaluate split | `split_evaluation` | `"information_gain"`, `"gain_ratio"`, `"gini"`, `"chi_square"`, `"distance"` (Mantaras), `"hellinger"` (HDDT), `"ccp"`, `"ccp_gini"` (CCPDT), `"twoing"`, `"dkm"`, `"g_statistic"`, `"kolmogorov_smirnov"`, `"misclassification"`, `"tsallis"`, `"renyi"` (`entropy_order`), `"grassberger"`, `"asymmetric_entropy"`, `"auc"` (AUCsplit), `"bayes"` (Buntine) |
| Handle missing values | `missing_values` | `"error"`, `"impute"`, `"majority"`, `"c45"` (fractional cases), `"surrogate"` (CART), `"learned_direction"` (XGBoost) |
| Stop criteria | `max_depth`, `min_samples_split`, `min_samples_leaf`, `min_weight_leaf`, `min_gain`, `stop_alpha`, `max_leaf_nodes` (best-first), `max_purity` | |
| Label leaf | `leaf_label` | `"majority"`, `"laplace"`, `"m_estimate"`, `"naive_bayes"` (NBTree), `"logistic"` (LMT) |
| Prune tree | `pruning` | `None`, `"pessimistic"`, `"error_based"` (C4.5), `"reduced_error"`, `"cost_complexity"`, `"cv_cost_complexity"` (CART, 1-SE), `"minimum_error"`, `"critical_value"`, `"critical_gain"` (XGBoost gamma), `"fisher"` (CCPDT), `"mdl"`, `"optimal_size"` (OPT, `pruning_leaves`) |

Both trees accept `sample_weight`; the classifier also takes `class_weight`. The
regressor uses `criterion` (`"squared_error"`, `"friedman_mse"`, `"poisson"`,
`"anova_f"`, `"newton_gain"`) and `leaf_prediction` (`"mean"`, `"median"`, `"newton"`), with the same split, missing
value, stop and pruning components where they make sense (oblique splits: `"cart_lc"`,
`"oc1"`, `"linear"`, `"random_projection"`; attribute selection: `"guide"`, `"permutation"`;
pruning: `"optimal_size"`).

Oblique splits test a linear combination of numerical attributes, `w . x <= t`, and are
used where they beat the best axis-parallel split; they combine with every other component:

```python
clf = WhiBoTreeClassifier(oblique_split="oc1", max_oblique_features=2, random_state=0).fit(X, y)
print(clf.export_text())   # e.g. |--- 0.112*mean texture + 0.007*mean area <= 7.386
```

```python
from pywhibo import WhiBoTreeClassifier, describe

# categorical columns of a DataFrame (object / category / bool) are detected automatically
clf = WhiBoTreeClassifier(
    remove_insignificant="chi2_anova",
    categorical_split="significant",   # CHAID-style grouping of categories
    split_evaluation="ccp",            # Class Confidence Proportion, for imbalanced data
    missing_values="c45",
    pruning="fisher",
).fit(X, y)
print(clf.export_text())
print(describe(clf))

WhiBoTreeClassifier.from_preset("c45")   # id3, c45, cart, chaid, c45_missing, cart_cv, ctree,
                                         # quest, hddt, ccpdt, extra_tree, random_tree, nbtree,
                                         # and the oblique cart_lc, oc1, hhcart
WhiBoTreeClassifier.from_code("C-S-D-!") # the paper's RIA-CSC-ES-PT notation
```

`tree_component_grid()` is the 80-algorithm space of Delibašić et al. (2011) for
`GridSearchCV`.

## Clustering: `WhiBoClustering`

The generic clustering algorithm has three phases: initialization, refinement and,
optionally, hierarchical division from `n_clusters` (minK) up to `max_clusters` (maxK),
guided by a cluster evaluation measure, followed by optional merging.

| Sub-problem | Parameter | Components |
|---|---|---|
| Normalize data | `normalization` | `"z"`, `"minmax"`, `"l1"`, `"l2"`, `"linf"`, `"mean"`, `"decimal_scaling"`, `"sigmoid"`, `"softmax"`, `"non_monotonic"`, `"comprehensive"`, `"robust"`, `"yeo_johnson"`, any sklearn transformer |
| Initialize representatives | `initialization` | `"random"`, `"forgy"`, `"kmeans++"`, `"kkz"`, `"quantile"`, `"ccia"`, `"pca"`, `"xmeans"`, `"gmeans"`, `"agnes"`, `"ward"`, `"diana"`, `"greedy_kmeans++"`, `"var_part"`, `"kaufman"`, `"anomalous_pattern"` (iK-means) |
| Measure distance | `distance` | `"euclidean"`, `"squared_euclidean"`, `"manhattan"`, `"chebyshev"`, `"minkowski"` (`minkowski_p`), `"mahalanobis"`, `"canberra"`, `"cosine"`, `"correlation"`, `"sorensen"`, `"jensen_shannon"`, `"kl_divergence"`, `"itakura_saito"`, `"ivanovic"` (I-distance), `"ivanovic_squared"` (Jeremić's I²-distance; feature order `ivanovic_order`), any SciPy metric |
| Categorical / mixed data | `categorical_features`, `categorical_distance` | `"kprototypes"` (`categorical_gamma`), `"matching"`, `"gower"` |
| Assign to clusters | `assignment` | `"hard"`, `"fuzzy"` (`fuzzifier`), `"trimmed"` (`trim_fraction`), `"balanced"`, `"entropy"` (`temperature`), `"noise_cluster"` (`noise_distance`, `noise_factor`), `"gaussian"` (EM) |
| Update representatives | `update` | `"mean"`, `"median"`, `"medoid"`, `"trimmed_mean"`, `"geometric_mean"`, `"harmonic_mean"`, `"quadratic_mean"`, `"trimean"`, `"midhinge"`, `"midrange"`, `"online"`, `"spherical"`, `"geometric_median"`, `"minibatch"`, `"lp_center"` (`minkowski_p`) |
| Handle empty clusters | `empty_cluster` | `"keep"`, `"farthest"`, `"drop"` |
| Weight features | `feature_weighting` | `None`, `"wkmeans"` (`weight_exponent`), `"ewkm"` (`weight_entropy`), `"minkowski_weighted"` (MWK-means) |
| Model cluster shape | `cluster_shape` | `None`, `"spherical"`, `"diagonal"`, `"full"`, `"tied"` (Gaussian clusters: CEM, or EM with `assignment="gaussian"`), `"gustafson_kessel"` |
| Apply constraints | `constraints` | `None`, `"cop"`, `"pck"` (must-link / cannot-link pairs or partial labels in `fit`), `"seeded"`, `"seed_constrained"` |
| Choose representation space | `representation` | `None`, `"kernel"` (kernel k-means; `kernel`, `kernel_gamma`), `"spectral"` (Ng-Jordan-Weiss; `affinity`, `n_neighbors`) |
| Evaluate clusters | `evaluation` | `"aic"`, `"bic"`, `"silhouette"`, `"compact"`, `"xb"`, `"connectivity"`, `"calinski_harabasz"`, `"davies_bouldin"`, `"gap"`, `"dunn"`, `"pbm"`, `"s_dbw"`, `"stability"`, `"generalized_dunn"`, `"cop"`, `"c_index"`, `"simplified_silhouette"` |
| Choose cluster to split | `cluster_selection` | `"all"`, `"largest_sse"`, `"largest_size"`, `"largest_diameter"` |
| Decide on a split | `split_decision` | `"global"`, `"xmeans_bic"`, `"gmeans"` (Anderson-Darling), `"duda_hart"`, `"pseudo_t2"`, `"beale"` (`split_alpha`) |
| Refine after a split | `refinement` | `"local"`, `"global"` |
| Merge clusters | `merge` | `None`, `"closest"`, `"threshold"`, `"ward"` |

```python
from pywhibo import WhiBoClustering

WhiBoClustering(n_clusters=3).fit(X)        # k-means: identical partitions to sklearn KMeans

model = WhiBoClustering(                    # a divisive algorithm that finds k itself
    n_clusters=2, max_clusters=10, initialization="gmeans",
    split_decision="gmeans", cluster_selection="largest_sse", refinement="global",
).fit(X)
model.n_clusters_, model.evaluation_history_
```

`cluster_component_grid()` is the 1008-algorithm space of Vukićević et al. (2012).

## More clustering families

**Hierarchical clustering: `WhiBoHierarchicalClustering`.** Agglomerative clustering in which
the linkage is a Lance-Williams update and the dendrogram cut is a component.

| Sub-problem | Parameter | Components |
|---|---|---|
| Normalize data, measure distance | `normalization`, `distance` | as in `WhiBoClustering` |
| Link clusters | `linkage` | `"single"`, `"complete"`, `"average"` (UPGMA), `"weighted"` (WPGMA), `"centroid"` (UPGMC), `"median"` (WPGMC), `"ward"`, `"flexible"` (`flexible_beta`), a Lance-Williams callable |
| Cut the dendrogram | `cut` | `"n_clusters"`, `"distance_threshold"`, `"largest_gap"`, `"mojena"`, `"evaluation"` (any evaluation index), `"inconsistency"` |

**Density-based clustering: `WhiBoDensityClustering`.** A single-linkage hierarchy of a
density-aware dissimilarity, then an extraction (Campello et al., 2013). Presets `dbscan`
(same core objects and noise as scikit-learn's DBSCAN), `dbscan_star`, `hdbscan` (identical to
scikit-learn's HDBSCAN without ties), `hdbscan_leaf` and `snn`.

| Sub-problem | Parameter | Components |
|---|---|---|
| Estimate density | `density` | `"distance"`, `"reachability"` (mutual reachability, `min_samples`), `"snn"` (shared nearest neighbours) |
| Extract clusters | `extraction` | `"cut"` (at `eps`), `"eom"` (excess of mass, `min_cluster_size`), `"leaf"` |
| Handle border objects | `border` | `"noise"`, `"dbscan"`, `"nearest"` |

**Consensus clustering: `WhiBoConsensusClustering`.** Cluster ensembles: members of any
clusterer on perturbed data, combined into one partition.

| Sub-problem | Parameter | Components |
|---|---|---|
| Sample instances | `sampling` | `"none"`, `"subsample"` (Monti), `"bootstrap"` |
| Sample features | `feature_sampling` | `None`, `"random_subspace"`, `"random_projection"`; `k_range` varies k per member |
| Combine clusterings | `consensus` | `"eac"` (co-association + `linkage`, `n_clusters="lifetime"`), `"cspa"`, `"mcla"`, `"voting"` |

**Explainable clustering: `WhiBoClusterExplainer`.** Explains any clustering by a tree of
threshold rules on the original features, and reports the agreement and the price of
explainability.

| Sub-problem | Parameter | Components |
|---|---|---|
| Explain clusters | `method` | `"imm"` (one leaf per cluster), `"exkmc"` (up to `max_leaves`), `"surrogate"` (any tree classifier) |

```python
from pywhibo import WhiBoClusterExplainer, WhiBoClustering

explainer = WhiBoClusterExplainer(WhiBoClustering(n_clusters=3)).fit(X)
print(explainer.export_text())   # cluster 2 if petal length (cm) > 5.15 ...
```

## Rule induction: `WhiBoRuleClassifier`

Separate-and-conquer rule learners decomposed after Fürnkranz (1999).

| Sub-problem | Parameter | Components |
|---|---|---|
| Refinement | `refinement` | `"top_down"`, `"bottom_up"` |
| Search strategy | `search_strategy` | `"hill_climbing"`, `"beam"` (`beam_width`), `"exhaustive"` (`max_conditions`) |
| Search heuristic | `search_heuristic` | `"precision"`, `"laplace"`, `"m_estimate"`, `"foil_gain"`, `"wracc"`, `"correlation"`, `"entropy"`, `"ccp"`, `"accuracy"`, `"relative_cost"` |
| Rule stopping | `rule_stopping` | `None`, `"min_coverage"`, `"likelihood_ratio"` (CN2), `"mdl"`, `"purity"` |
| Rule pruning | `rule_pruning` | `None`, `"rep"`, `"irep"`, `"ripper"` |
| Theory stopping | `theory_stopping` | `None`, `"max_rules"`, `"accuracy_on_prune_set"`, `"mdl"` |
| Post-processing | `post_processing` | `None`, `"ripper_optimization"` |
| Model type | `model_type` | `"frequency_ordered"` (RIPPER), `"ordered"` (CN2 decision list), `"unordered"` (CN2 rule set) |
| Default rule | `default_rule` | `"uncovered"`, `"majority"` |

Presets: `cn2_ordered`, `cn2_unordered`, `ripper`, `irep`, `foil`, `prism`;
`rule_component_grid()` spans 540 algorithms. RIPPER's description length and
optimization phase are simplified; FOIL is propositional.

## Ensembles: `WhiBoEnsembleClassifier`

| Sub-problem | Parameter | Components |
|---|---|---|
| Sample instances | `sampling` | `"none"`, `"bootstrap"`, `"subsample"`, `"balanced_bootstrap"`, `"goss"` (LightGBM; gradient boosting) |
| Sample features | `feature_sampling` | `None`, `"random_subspace"`, `"rotation"` (Rotation Forest) |
| Reweight instances | `reweighting` | `None`, `"adaboost"` (SAMME), `"samme_r"`, gradient steps `"gradient"`, `"treeboost"`, `"newton"` |
| Combine members | `combination` | `"majority_vote"`, `"weighted_vote"`, `"average_proba"`, `"log_proba_sum"`, `"stacking"`, `"additive"` (gradient steps) |
| Prune ensemble | `ensemble_pruning` | `None`, `"accuracy_ordering"`, `"kappa"`, `"reduce_error"` |
| Loss (gradient boosting) | `loss` | `"log_loss"`, `"softprob"`, `"exponential"` |
| Boost (gradient boosting) | `boosting` | `"plain"`, `"dart"` (dropouts), `"ordered"` (CatBoost) |

Members default to `WhiBoTreeClassifier`; any scikit-learn classifier works. Presets:
`bagging`, `random_forest`, `adaboost`, `random_subspace`, `rotation_forest`,
`balanced_bagging`, `gbm`, `stochastic_gbm`, `xgboost`, `dart`, `lightgbm`, `catboost`. A true per-node Random Forest is
`WhiBoEnsembleClassifier.from_preset("bagging", base_params={"attribute_selection": "random"})`.

With a gradient step the classifier is a gradient boosting classifier of regression trees
(`loss` `"log_loss"`, `"softprob"` or `"exponential"`); its `gbm` and `xgboost` presets
reproduce scikit-learn's `GradientBoostingClassifier` and `XGBClassifier(tree_method="exact")`
on continuous data.

`WhiBoEnsembleRegressor` shares the sampling components and adds **gradient boosting**:
`reweighting="gradient"` (Friedman's gradient boosting), `"treeboost"` (with leaf line
search, as in scikit-learn) or `"newton"` (second-order, as in XGBoost), with `loss`
`"squared_error"`, `"absolute_error"`, `"huber"`, `"quantile"` or `"poisson"`. Presets
`gbm`, `stochastic_gbm` and `xgboost` reproduce scikit-learn's `GradientBoostingRegressor`
and `XGBRegressor(tree_method="exact")` on continuous data. The `dart`, `lightgbm` and
`catboost` presets assemble the components of DART, LightGBM (leaf-wise trees, histogram
splits, GOSS) and CatBoost (oblivious trees, ordered boosting); the regression tree adds
`monotonic_cst` and `oblivious=True`. Every other combination (rotated features with Newton
steps, Huber loss with random subspaces, LightGBM trees with ordered boosting, ...) is one
parameter away; see the
[gradient boosting guide](https://pywhibo.readthedocs.io/en/latest/user_guide/gradient_boosting.html):

```python
from pywhibo import WhiBoEnsembleRegressor

reg = WhiBoEnsembleRegressor.from_preset("xgboost", loss="huber",
                                         feature_sampling="rotation").fit(X, y)
```

## Nearest neighbours: `WhiBoKNNClassifier`, `WhiBoKNNRegressor`

| Sub-problem | Parameter | Components |
|---|---|---|
| Normalize data | `normalization` | the clustering normalizations |
| Weight features | `feature_weighting` | `"mutual_information"`, `"relief"` (ReliefF) |
| Measure distance | `distance` | `"euclidean"`, `"manhattan"`, `"chebyshev"`, `"minkowski"`, `"mahalanobis"`, `"cosine"`, `"ivanovic"`, `"ivanovic_squared"`, ... |
| Select prototypes | `prototype_selection` | `"enn"`, `"renn"`, `"allknn"`, `"cnn"` |
| Generate prototypes | `prototype_generation` | `"cluster_centres"`, `"lvq1"` |
| Define neighbourhood | `neighbourhood` | `"k"`, `"radius"`, `"adaptive"` |
| Weight votes | `vote_weighting` | `"uniform"`, `"inverse_distance"`, `"inverse_squared"`, kernels (`"gaussian"`, `"epanechnikov"`, `"tricube"`, ...), `"dudani"`, `"optimal"` |

With default parameters the classifier reproduces scikit-learn's `KNeighborsClassifier`.

## Bayesian network classifiers: `WhiBoBayesClassifier`

| Sub-problem | Parameter | Components |
|---|---|---|
| Discretize numerical attributes | `discretization` | `"mdl"`, `"equal_width"`, `"equal_frequency"`, `"gaussian"`, `"kde"` |
| Learn structure | `structure` | `"naive_bayes"`, `"selective_nb"`, `"tan"`, `"fan"`, `"kdb"` (`kdb_k`), `"aode"` |
| Estimate parameters | `parameter_estimation` | `"laplace"`, `"mle"`, `"dirichlet"`, `"m_estimate"`, `"backoff"` |

With `discretization="gaussian"` it reproduces `GaussianNB`; categorical naive Bayes with
Laplace estimates reproduces `CategoricalNB(alpha=1)`.

## Component catalogue

```python
import pywhibo
pywhibo.catalogue("tree")              # ComponentInfo(name, description, source, reference, ...)
pywhibo.catalogue_frame()              # every component of every family as a DataFrame
print(pywhibo.describe(WhiBoTreeClassifier.from_preset("c45"), format="markdown"))
```

## Automatic algorithm design: `ComponentSearchCV`

The evolutionary search of Jovanović et al. (2014) over the catalogued components: one
gene per sub-problem, whose allele is a component plus its parameters. It uses uniform
crossover, component or parameter mutation, roulette selection with elitism, a fitness
cache, an optional surrogate phase on a sample, and CV folds re-drawn each generation.

```python
from pywhibo import ComponentSearchCV, WhiBoTreeClassifier

search = ComponentSearchCV(WhiBoTreeClassifier(), population_size=15, n_generations=30,
                           surrogate_generations=0.3, parameter_phase=0.4, random_state=0)
search.fit(X, y)
search.best_params_, search.best_score_, search.describe()
# pandas.DataFrame(search.evaluations_) is the full evaluation log
```

`strategy="exhaustive"` tries every combination, `strategy="random"` samples `n_iter`
algorithms, and `search_space=` restricts the space. It works for every family, including
clustering (scored by ARI against `y`, or by the silhouette).

Two other searches use the same space and fitness:

- `BayesianComponentSearchCV`: SMAC-style Bayesian optimization (a random forest or
  Gaussian process model of the fitness, expected improvement, optionally per second).
- `MultiFidelityComponentSearchCV`: successive halving, Hyperband or BOHB
  (`method="halving" | "hyperband" | "bohb"`), which screen many algorithms on small
  samples of the data.

All three accept cheaper fitness (`surrogate=FitnessSurrogate(...)`), racing of the CV
folds (`racing="friedman"` or `"t-test"`), an ensemble of the best algorithms
(`ensemble_size=`), a time budget (`max_time=`) and callbacks such as `EarlyStopping`.
The genetic algorithm also offers tournament selection and model-guided offspring
(`selection="tournament"`, `offspring_factor=`).

```python
from pywhibo import EarlyStopping, MultiFidelityComponentSearchCV

search = MultiFidelityComponentSearchCV(WhiBoTreeClassifier(), method="bohb", n_iter=300,
                                        racing="friedman", ensemble_size=20,
                                        callbacks=[EarlyStopping(patience=100)],
                                        random_state=0).fit(X, y)
```

## Reproducing the component experiments

```python
from pywhibo import run_component_experiment, extract_component_rules, compare_two

res = run_component_experiment({"iris": (X1, y1), "wine": (X2, y2)})  # 80 algorithms, 5x2cv F test
res.to_frame()            # points (win 2 / draw 1 / loss 0) per algorithm, e.g. "!-B-G-!"
res.to_frame("datasets")  # share of significantly different pairs
print(extract_component_rules(res))  # which components make algorithms best or worst
compare_two(est_a, est_b, X, y)      # Alpaydin's 5x2cv F test of two algorithms
```

## Visualization: `pywhibo.plot`

Every function draws on a matplotlib `Axes` (`ax=`, a new figure when omitted) and returns
it; matplotlib is imported only when a function is called.

| What | Functions |
|---|---|
| Models | `plot_tree` (WhiBo trees, also multiway, categorical and oblique splits, and the threshold tree of `WhiBoClusterExplainer`), `plot_decision_boundary` (any model on two features) |
| Clustering | `plot_clusters` (any clusterer; noise, soft memberships, PCA for more than two features), `plot_dendrogram` (with the cut), `plot_condensed_tree` (HDBSCAN icicle plot), `plot_coassociation`, `plot_feature_weights`, `plot_evaluation_history` |
| Cluster profiles | `plot_cluster_lines` and `plot_cluster_radar` (line and radar charts of the cluster centres over the features), `plot_cluster_heatmap` (objects or centres grouped by cluster, features clustered too), for any clusterer |
| Bayesian networks | `plot_bayes_network` (TAN, KDB, selective NB, AODE structures with arc weights) |
| Search | `plot_search_history` (fitness per generation, surrogate steps marked), `plot_component_frequencies` (components of the best algorithms vs all) |
| Experiments | `plot_points` (win/draw/loss points per dataset), `plot_critical_difference` (Demšar's critical-difference diagram, Friedman + Nemenyi) |

```python
from pywhibo import WhiBoTreeClassifier, plot as wplot

tree = WhiBoTreeClassifier.from_preset("c45").fit(X, y)
wplot.plot_tree(tree, class_names=["setosa", "versicolor", "virginica"])
wplot.plot_critical_difference(res)   # results of run_component_experiment
```

See the [visualization guide](https://pywhibo.readthedocs.io/en/latest/user_guide/visualization.html).

## Custom components

Every component parameter also accepts a callable with the signature of the built-in
components (see the module docstrings of `pywhibo.<family>._components`), e.g.

```python
def purity_gain(parent, children):          # (K,), (n_candidates, n_branches, K)
    return children.max(axis=-1).sum(axis=-1) - parent.max()

WhiBoTreeClassifier(split_evaluation=purity_gain)
```

## Notes and limitations

* **Missing values:**
  * Trees support them through `missing_values`; the default `"error"` refuses them.
  * Bayesian classifiers skip them when counting.
  * Rule conditions are never satisfied by a missing value.
  * Clustering (all five clustering estimators) and kNN need complete data. Ensembles accept missing values when their
    members do (for example `missing_values="learned_direction"`, used by the `xgboost`
    presets). Ensemble members get a float matrix, so categorical columns must be
    encoded first.
* **Clustering:** with `max_clusters` set, `n_clusters` is the *minimum* and
  `n_clusters_` may be larger. `cluster_centers_` live in the normalized space, and
  `inertia_` is the sum of distances (not squared distances as in `KMeans`). With
  `representation="kernel"` or `"spectral"` the centres are points of that space.
* **Other clustering estimators:**
  * `WhiBoHierarchicalClustering.predict` gives the cluster of the nearest training
    object, and `WhiBoDensityClustering.predict` is approximate.
    `WhiBoConsensusClustering` has no `predict`, because its members saw different data.
  * Spectral clustering, density-based clustering and the co-association consensus
    methods build an n x n matrix, so they suit a few thousand objects.
  * `"cspa"` and `"mcla"` use spectral clustering and average linkage where Strehl &
    Ghosh (2002) use the METIS graph partitioner.
* **Speed:**
  * With numba installed (`pip install pywhibo[fast]`), the binary numerical split
    search of the ID3, C4.5, CART, CHAID and Mantaras evaluations, and of the
    regression tree's `squared_error`, `friedman_mse` and `newton_gain`, runs in a
    compiled, multi-threaded kernel (`engine="auto"`). Fitting 20 000 x 20 then takes
    about 0.25 s, against 0.5 s for scikit-learn and 1.3 s for the NumPy engine. The
    gradient boosting presets gain about 5x (`gbm`, 100 rounds on 20 000 x 20: 6 s,
    against 11 s for scikit-learn's `GradientBoostingRegressor`).
  * Both engines build identical trees, also with sample weights.
  * The first fit compiles the kernel (about 5 s, once; cached on disk).
  * For clustering, numba runs the `"online"` and `"medoid"` updates.
* **Ties:** split scores equal up to rounding error are ties, broken by the lowest
  feature index.
* **Class Confidence Proportion** (`split_evaluation="ccp"`) follows Liu et al. (2010):
  CCP replaces the confidence inside each branch's entropy, the parent is uniform over
  its classes, and branches are weighted by their share of the cases.
  `pruning="fisher"` prunes with Fisher's exact test.

## References

* Delibašić, Jovanović, Vukićević, Suknović, Obradović (2011). Component-based decision
  trees for classification. *Intelligent Data Analysis* 15(5).
* Vukićević, Jovanović, Delibašić, Išljamović, Suknović (2012). Reusable component-based
  architecture for decision tree algorithm design. *Int. J. on Artificial Intelligence Tools*,
  doi:10.1142/S0218213012500224.
* Delibašić, Vukićević, Jovanović, Kirchner, Ruhland, Suknović (2012). An architecture for
  component-based design of representative-based clustering algorithms. *Data & Knowledge Engineering* 75.
* Vukićević, Delibašić, Jovanović, Suknović, Obradović (2012). A method for design of
  data-tailored partitioning algorithms for optimizing the number of clusters in microarray analysis.
* Jovanović, Delibašić, Vukićević, Suknović, Martić (2014). Evolutionary approach for
  automatic generation of decision tree algorithms. *Intelligent Data Analysis* 18(1):63-77,
  doi:10.3233/IDA-130628; Jovanović (2016), PhD thesis, University of Belgrade.
* Liu, Chawla, Cieslak, Chawla (2010). A robust decision tree algorithm for imbalanced
  data sets. *SIAM SDM*, 766-777.
* Fürnkranz (1999). Separate-and-conquer rule learning. *Artificial Intelligence Review* 13:3-54.
* Alpaydın (1999). Combined 5x2 cv F test for comparing supervised classification learning
  algorithms. *Neural Computation* 11:1885-1892.
* R package [`whiboclustering`](https://cran.r-project.org/package=whiboclustering).

## Citing pywhibo

If you use pywhibo in your research, please cite it as:

> Radovanović, S., Jovanović, M., & Vukićević, M. (2026). *pywhibo: component-based (white-box) machine learning
> algorithms for Python* (Version 0.8.0) [Computer software].
> https://github.com/sandroradovanovic/pywhibo

```bibtex
@software{radovanovic_pywhibo_2026,
  author  = {Radovanović, Sandro and Jovanović, Miloš and Vukićević, Milan},
  title   = {pywhibo: component-based (white-box) machine learning algorithms for Python},
  year    = {2026},
  version = {0.8.0},
  license = {GPL-3.0-or-later},
  url     = {https://github.com/sandroradovanovic/pywhibo}
}
```

Please also cite the WhiBo papers listed under [References](#references) that describe
the approach you use. GitHub's **Cite this repository** button (from `CITATION.cff`)
gives the same citation in APA and BibTeX.
