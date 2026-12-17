======================
Explainable clustering
======================

A k-means cluster is described by its centre: an object belongs to the
cluster whose centre is nearest, a rule that involves every feature at once.
:class:`~pywhibo.WhiBoClusterExplainer` explains a clustering instead by a
**threshold tree**: every internal node tests one feature against a
threshold, every leaf is a cluster. Each cluster is then a union of
axis-parallel boxes with a short description on the original features, such
as "cluster 2 if petal length > 5.15". The explainer also measures how much
the explanation costs.

.. contents:: On this page
   :local:
   :depth: 1


How it works
------------

``fit(X)`` clusters ``X`` with ``clusterer`` (by default k-means with three
clusters; any scikit-learn clusterer, or a fitted one with ``prefit=True``)
and builds a tree that reproduces the partition. Objects the clusterer left
as noise (label -1) are not explained, but the tree still places them.

.. code-block:: python

   from sklearn.datasets import load_iris
   from pywhibo import WhiBoClusterExplainer, WhiBoClustering

   X = load_iris(as_frame=True).data
   explainer = WhiBoClusterExplainer(WhiBoClustering(n_clusters=3), method="imm",
                                     random_state=0).fit(X)
   print(explainer.export_text())
   # cluster 1 if petal length (cm) <= 2.45
   # cluster 0 if 2.45 < petal length (cm) <= 5.15
   # cluster 2 if petal length (cm) > 5.15
   explainer.agreement_, explainer.price_      # 0.973, 1.037

The three k-means clusters of the iris data are explained by one feature:
97.3 % of the flowers keep their cluster, at 3.7 % more k-means cost.

The rules merge the tests of a path into one interval per feature.
``rules()`` returns them as ``(cluster, [conditions])``, and ``predict``
assigns new objects by the tree.


Explain clusters
----------------

``"imm"`` (default; Iterative Mistake Minimization; Dasgupta et al., 2020)
   A tree with **exactly one leaf per cluster**. Top-down, every node splits
   the cluster means that reached it by the feature and threshold that
   separate them while misplacing the fewest objects. A *mistake* is an
   object sent to a different side than its own cluster's mean:

   .. math::

      \text{mistakes}(j, t) = \#\{x : [x_j \le t] \ne [\mu_{c(x),j} \le t]\}.

   Mistaken objects are not counted again further down. The k-means cost of
   the tree's partition is at most :math:`O(k^2)` times that of the
   clustering (:math:`O(k)` for k-medians). Each feature is scanned in
   :math:`O(n \log n)` time, using
   :math:`\#\{x_j \le t\} + \#\{\mu_j \le t\} - 2\,\#\{\max(x_j, \mu_j) \le t\}`.

``"exkmc"`` (ExKMC; Frost, Moshkovitz & Rashtchian, 2020)
   IMM, then **more leaves**: up to ``max_leaves`` (an int, or a multiple
   of the number of clusters), each step splits the leaf whose best split
   most reduces the k-means cost with the original cluster means fixed,
   each child taking the cheapest mean. Several leaves can explain one
   cluster, and the expansion stops early when no split helps. The trade-off
   is between a simpler explanation (fewer leaves) and a closer one.

``"surrogate"`` (a global surrogate model)
   A classification tree fitted to the cluster labels: by default
   :class:`~pywhibo.WhiBoTreeClassifier` with ``max_leaf_nodes=max_leaves``,
   or the ``surrogate`` you pass, with any of its components (split
   evaluation, pruning, oblique splits, ...). ``export_text`` then shows the
   tree itself.

.. figure:: ../_static/figures/clustering/explanations.png
   :alt: Three panels of five Gaussian clusters: the Voronoi regions of
         k-means, the five boxes of an IMM tree, and the boxes of an ExKMC tree
         with up to ten leaves.
   :width: 100%

   Five clusters. k-means regions are Voronoi cells with slanted borders;
   IMM explains them with five boxes (96.2 % of the objects keep their
   cluster, at 1.2 % more k-means cost); ExKMC's extra leaves follow the
   borders more closely.


How good is an explanation?
---------------------------

``agreement_``
   The share of the (non-noise) objects that the tree puts in their own
   cluster.

``price_``
   The *price of explainability*: the k-means cost of the tree's partition
   divided by that of the clustering, each with its own cluster means
   (1 means no loss). On clustered data it is usually close to 1.

``n_leaves_``, ``n_clusters_``, ``cluster_means_``, ``reference_labels_``
   The size of the explanation and the clustering it explains.

The method is a component (``method``), searched by
:class:`~pywhibo.ComponentSearchCV` together with ``max_leaves`` for
ExKMC.


References
----------

* Dasgupta, S., Frost, N., Moshkovitz, M., Rashtchian, C. (2020).
  Explainable k-means and k-medians clustering. *ICML*, PMLR 119:7055-7065.
* Frost, N., Moshkovitz, M., Rashtchian, C. (2020). ExKMC: expanding
  explainable k-means clustering. arXiv:2006.02399.
* Molnar, C. (2022). *Interpretable Machine Learning*, 2nd ed., section 8.6
  (global surrogate models).


Component reference
-------------------

.. include:: ../generated/components_explanation.rst
