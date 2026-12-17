# Plan: visualization module

Branch: `feature/visualization`. Each phase ends with passing tests and a local commit.

## Goal

A `pywhibo.plot` module that draws what the estimators, the search and the experiments
already store: fitted trees, clusterings, Bayesian network structures, search progress and
component experiments. Today these exist only as text (`export_text`, `describe`) or as
private figure scripts in `docs/figures/`.

## Design

* **Optional dependency.** matplotlib becomes the extra `pywhibo[plot]`. `import pywhibo`
  and `import pywhibo.plot` never import matplotlib; each function imports it when called
  and raises an `ImportError` that names the extra.
* **One convention for every function**: data first, keyword-only options, `ax=None`
  (a new figure when omitted), and the function returns the `Axes` it drew on. No
  `plt.show()`, no global style changes. Colours come from one categorical palette
  (Okabe-Ito, as in the documentation figures; tab20 beyond six labels) so that cluster
  *k* and class *k* have the same colour in every plot.
* **Layout**: a package `src/pywhibo/plot/` with `_utils.py` (matplotlib import, axes,
  palette), `_tree.py`, `_cluster.py`, `_bayes.py`, `_search.py`, `_experiments.py`;
  the public functions are re-exported by `pywhibo.plot`.
* **Only public or documented state is read**, with one exception: the density-based
  estimator does not store which condensed-tree nodes it selected, so it will keep them in
  a private attribute for `plot_condensed_tree`.

## Functions

### Phase 1: infrastructure and models

* `plot_tree(estimator, *, feature_names=None, class_names=None, max_depth=None,
  decimals=2, fontsize=None, ax=None)`:
  * `WhiBoTreeClassifier` / `WhiBoTreeRegressor`: boxes for nodes, the split on internal
    nodes, the branch conditions on the edges (binary, multiway, categorical groups and
    oblique splits), and class + counts or value + n on leaves. Classifier nodes are coloured
    by their majority class, with lightness by purity; regressor nodes by value.
  * `WhiBoClusterExplainer`: its threshold tree (IMM / ExKMC) with leaves coloured by
    cluster, or the surrogate tree.
  * Layout: leaves left to right, a parent centred over its children; `max_depth` truncates
    with a "..." node.
* `plot_decision_boundary(estimator, X, y=None, *, resolution=200, ax=None)`: regions of a
  fitted classifier on two features plus the training points; works for every WhiBo
  classifier (and any scikit-learn classifier).

### Phase 2: clustering

* `plot_clusters(estimator, X, *, features=None, ax=None)`: scatter of `labels_` on two
  features (the first two, `features=(i, j)`, or a PCA projection when `X` has more than two
  columns and `features` is None), noise (-1) as grey crosses, cluster means marked;
  soft assignments shade points by their largest membership. Works for every clustering
  estimator (anything with `labels_`).
* `plot_dendrogram(estimator, *, truncate=None, show_cut=True, ax=None)`:
  `WhiBoHierarchicalClustering`'s `linkage_matrix_` through SciPy's `dendrogram`, coloured by
  the clusters, with the cut height drawn when the partition is a horizontal cut.
* `plot_condensed_tree(estimator, *, ax=None)`: icicle plot of `WhiBoDensityClustering`'s
  `condensed_tree_` (width = objects still in the cluster, vertical axis = lambda) with the
  selected clusters outlined in their label colour.
* `plot_coassociation(estimator, *, ax=None)`: `WhiBoConsensusClustering`'s co-association
  matrix, objects sorted by the final labels, with cluster boundaries.
* `plot_feature_weights(estimator, *, feature_names=None, ax=None)`: heatmap of
  `feature_weights_` (clusters x features) with values.
* `plot_evaluation_history(estimator, *, ax=None)`: the evaluation after each division /
  merge step (or each cut of `cut="evaluation"`), the chosen number of clusters marked.

### Phase 3: Bayesian network classifiers

* `plot_bayes_network(estimator, *, ax=None)`: the class on top, the features below,
  class-to-feature arcs in grey, attribute arcs of `edges_` drawn with their weights;
  unused features (selective NB) greyed out; AODE super-parents highlighted.

### Phase 4: search and experiments

* `plot_search_history(search, *, ax=None)`: every evaluated fitness per generation
  (points), the generation best and mean, the best so far; works for `ComponentSearchCV`,
  `BayesianComponentSearchCV` and `MultiFidelityComponentSearchCV` (`generation` or
  `iteration` steps; surrogate phases marked).
* `plot_component_frequencies(search, *, top=0.1, ax=None)`: per sub-problem, how often each
  component appears among the best `top` fraction of evaluations compared with all
  evaluations.
* `plot_points(results, *, top=None, ax=None)`: heatmap of win/draw/loss points
  (algorithms x datasets) of a `ComponentExperimentResults`, sorted by total points.
* `plot_critical_difference(results, *, alpha=0.05, names=None, greater_is_better=True,
  ax=None)`: Demšar's (2006) critical-difference diagram (average ranks over datasets,
  Nemenyi critical difference from SciPy's studentized range, bars joining algorithms that
  do not differ). Accepts results or a datasets x algorithms score matrix.

### Phase 5: documentation

* User guide page `docs/user_guide/visualization.rst` with every plot (figures generated
  by the docs build or a script in `docs/figures/`), API section, a gallery example
  `examples/plot_visualization.py`.
* README section, CHANGELOG `[Unreleased]`, `plot` extra in installation docs.

## Tests

`tests/test_plot.py` with the Agg backend: every function on every estimator it supports
returns an `Axes` with the expected artists (number of node boxes = number of nodes, one
collection per cluster, cut line present, ...), rejects unsupported estimators and
unfitted estimators with clear errors, and `import pywhibo.plot` works without importing
matplotlib. The Nemenyi critical values are checked against Demšar's (2006) table
(q_0.05 = 1.960, 2.343, 2.569, 2.728 for k = 2..5).

## Out of scope

Interactive plots (plotly), animation of the search, plots of rule lists.
