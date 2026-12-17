Visualization
=============

:mod:`pywhibo.plot` draws what the estimators, the component searches and the
component experiments store: fitted trees, decision regions, clusterings,
Bayesian network structures, search progress and the comparison of algorithms
over datasets.

matplotlib is an optional dependency:

.. code-block:: bash

   pip install "pywhibo[plot]"

``import pywhibo.plot`` does not import matplotlib; each function imports it
when it is called. Every function follows the same convention: the fitted
object comes first, options are keyword-only, ``ax`` selects the matplotlib
``Axes`` to draw on (a new figure when omitted), and the function returns that
``Axes``, so the plot can be adjusted, combined with others in subplots and
saved as usual. Cluster *k* and class *k* get the same colour in every plot
(the colour-blind-friendly Okabe-Ito palette).

.. code-block:: python

   import matplotlib.pyplot as plt
   from pywhibo import plot as wplot

   fig, axes = plt.subplots(1, 2, figsize=(11, 4))
   wplot.plot_clusters(model, X, ax=axes[0])
   wplot.plot_evaluation_history(model, ax=axes[1])
   fig.savefig("clusters.png")

.. contents:: On this page
   :local:
   :depth: 1


Models
------

:func:`~pywhibo.plot.plot_tree` draws a fitted
:class:`~pywhibo.WhiBoTreeClassifier` or :class:`~pywhibo.WhiBoTreeRegressor`.
Internal nodes show the split feature and their training weight; edges show the
branch conditions, also of multiway numerical splits (intervals), categorical
splits (groups of categories) and oblique splits (the linear combination, with
"yes" / "no" edges). Classifier nodes are coloured by their majority class,
darker for purer nodes; regressor nodes by their value. ``max_depth`` draws
only the top of a large tree.

.. code-block:: python

   tree = WhiBoTreeClassifier.from_preset("c45").fit(X, y)
   wplot.plot_tree(tree, class_names=iris.target_names)

.. figure:: ../_static/figures/plot/tree.png
   :alt: A C4.5 tree on iris with coloured nodes and branch conditions on the edges.
   :width: 70%

   C4.5 on iris. Leaves show the predicted class and the number of training cases.

The same function draws the threshold tree of a
:class:`~pywhibo.WhiBoClusterExplainer` (see :doc:`explainable_clustering`),
with leaves coloured by cluster:

.. figure:: ../_static/figures/plot/explainer_tree.png
   :alt: The IMM threshold tree of a three-cluster k-means on iris.
   :width: 55%

   IMM explanation of a three-cluster k-means on iris: two thresholds on petal
   length.

:func:`~pywhibo.plot.plot_decision_boundary` shows the regions of any model
fitted on two features (every classifier, and clusterers with ``predict``),
with the points coloured by their class or cluster:

.. code-block:: python

   petals = X[["petal length (cm)", "petal width (cm)"]]
   cart = WhiBoTreeClassifier.from_preset("cart", max_depth=3).fit(petals, y)
   wplot.plot_decision_boundary(cart, petals, y)

.. figure:: ../_static/figures/plot/decision_boundary.png
   :alt: Axis-parallel decision regions of a depth-3 CART tree on the iris petals.
   :width: 60%


Clustering
----------

:func:`~pywhibo.plot.plot_clusters` is a scatter plot of the clusters of any
fitted clusterer (anything with ``labels_``) on two features, or on the first
two principal components when the data have more. Noise objects (label -1) are
grey crosses, crosses with a black edge mark the cluster means, and with soft
assignments the opacity of a point is its largest membership.

.. figure:: ../_static/figures/plot/clusters.png
   :alt: HDBSCAN clusters of blob data with uniform noise drawn as grey crosses.
   :width: 60%

   HDBSCAN (``WhiBoDensityClustering.from_preset("hdbscan", min_cluster_size=15)``)
   on four blobs with uniform noise: the two touching blobs form one cluster.

:func:`~pywhibo.plot.plot_condensed_tree` draws the condensed cluster tree of a
density-based clustering (``extraction="eom"`` or ``"leaf"``; Campello et al.,
2013) as an icicle plot: a bar per cluster whose width is the number of its
objects still in it at density level λ. The clusters chosen by the extraction
are filled with their colour, their descendants with a lighter shade, so the
plot shows why a cluster was kept rather than split.

.. figure:: ../_static/figures/plot/condensed_tree.png
   :alt: Icicle plot of the condensed tree with three selected clusters.
   :width: 65%

:func:`~pywhibo.plot.plot_dendrogram` draws the dendrogram of a
:class:`~pywhibo.WhiBoHierarchicalClustering` with SciPy, coloured by the
clusters of the fitted partition, and the cut height when the partition is a
horizontal cut (not for the inversions of centroid and median linkage).
``truncate`` shows only the last merges.

.. figure:: ../_static/figures/plot/dendrogram.png
   :alt: Ward dendrogram of four blobs with the cut line between the third and fourth merge from the top.
   :width: 75%

:func:`~pywhibo.plot.plot_evaluation_history` shows the cluster evaluation
after each step of the divisive phase or merging of
:class:`~pywhibo.WhiBoClustering`, or for each cut of
``cut="evaluation"``, with the chosen number of clusters:

.. figure:: ../_static/figures/plot/evaluation_history.png
   :alt: Silhouette per number of clusters of a Ward dendrogram, highest at five.
   :width: 60%

:func:`~pywhibo.plot.plot_coassociation` shows the co-association matrix of a
:class:`~pywhibo.WhiBoConsensusClustering` (``"eac"`` and ``"cspa"``), objects
sorted by their final cluster; clear blocks mean that the members agree.
:func:`~pywhibo.plot.plot_feature_weights` is a heatmap of the
``feature_weights_`` of a clustering with ``feature_weighting``.

.. list-table::
   :widths: 50 50

   * - .. figure:: ../_static/figures/plot/coassociation.png
          :alt: Co-association matrix of two moons with two dark diagonal blocks.

          Evidence accumulation of 30 twelve-cluster k-means runs on two moons.
     - .. figure:: ../_static/figures/plot/feature_weights.png
          :alt: Heatmap of the EWKM feature weights of three clusters of iris.

          EWKM feature weights of a three-cluster clustering of iris.


Bayesian network classifiers
----------------------------

:func:`~pywhibo.plot.plot_bayes_network` draws the structure of a fitted
:class:`~pywhibo.WhiBoBayesClassifier`: the class on top, the features in
layers below their attribute parents, the attribute arcs of ``edges_`` with
their weights (conditional mutual information). The arcs from the class to
every feature are drawn only when there are no attribute arcs (naive Bayes and
selective naive Bayes; ``class_arcs`` overrides it). Unused features of
selective naive Bayes are grey, AODE's super-parents are outlined.

.. figure:: ../_static/figures/plot/bayes_network.png
   :alt: TAN structure of eight wine features: a tree of attribute arcs with weights.
   :width: 50%

   TAN on eight wine features.


Component search
----------------

:func:`~pywhibo.plot.plot_search_history` shows the fitness of every evaluated
algorithm per generation (or iteration) of :class:`~pywhibo.ComponentSearchCV`,
:class:`~pywhibo.BayesianComponentSearchCV` or
:class:`~pywhibo.MultiFidelityComponentSearchCV`, the best and mean of each
step and the best full fitness so far. Steps evaluated by a surrogate or on a
sample of the data are grey: their fitness is not comparable with the full one.

.. figure:: ../_static/figures/plot/search_history.png
   :alt: Fitness per generation of an evolutionary tree search, best so far rising slowly.
   :width: 70%

:func:`~pywhibo.plot.plot_component_frequencies` asks which components the
search favours: for every component sub-problem, the share of each component
among all evaluated algorithms and among the best ``top`` fraction of them.

.. code-block:: python

   wplot.plot_component_frequencies(search, top=0.2,
                                    sub_problems=["split_evaluation", "pruning"])

.. figure:: ../_static/figures/plot/component_frequencies.png
   :alt: Bars of component shares for split evaluation and pruning, all evaluations versus the best fifth.
   :width: 65%


Component experiments
---------------------

For the results of :func:`~pywhibo.run_component_experiment` (see
:doc:`experiments`), :func:`~pywhibo.plot.plot_points` shows the win/draw/loss
points of every algorithm on every dataset, sorted by total points:

.. figure:: ../_static/figures/plot/points.png
   :alt: Heatmap of points of six tree algorithms on four datasets; the stump loses everywhere but on breast cancer.
   :width: 75%

:func:`~pywhibo.plot.plot_critical_difference` draws the critical-difference
diagram of Demšar (2006): the average rank of every algorithm over the datasets
(1 = best), and bars joining the algorithms whose average ranks differ by less
than the Nemenyi critical difference, i.e. that are not significantly different
at ``alpha``. The title gives the p-value of the Friedman test.
:func:`~pywhibo.plot.nemenyi_critical_difference` returns the critical
difference itself. A plain ``(n_datasets, n_algorithms)`` score matrix works as
well (``greater_is_better=False`` for errors).

.. figure:: ../_static/figures/plot/critical_difference.png
   :alt: Critical-difference diagram of six tree algorithms; two overlapping bars of non-significant groups.
   :width: 85%

   With four datasets the critical difference is large (3.77 ranks): only
   ctree and the stump differ significantly.


References
----------

* Campello, R. J. G. B., Moulavi, D., Sander, J. (2013). Density-based
  clustering based on hierarchical density estimates. *PAKDD*, LNCS 7819:160-172.
* Demšar, J. (2006). Statistical comparisons of classifiers over multiple data
  sets. *Journal of Machine Learning Research* 7:1-30.
* Fred, A. L. N., Jain, A. K. (2005). Combining multiple clusterings using
  evidence accumulation. *IEEE TPAMI* 27(6):835-850.
