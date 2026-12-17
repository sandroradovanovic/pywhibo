==========================
Density-based clustering
==========================

:class:`~pywhibo.WhiBoDensityClustering` finds clusters as dense regions
separated by sparse ones. Clusters can have any shape, the number of clusters
is not given in advance, and objects in sparse regions are **noise**
(label -1).

.. contents:: On this page
   :local:
   :depth: 1


The generic algorithm
---------------------

Campello, Moulavi & Sander (2013) showed that the classic density-based
algorithms share one structure: a **single-linkage hierarchy** of a
density-aware dissimilarity, from which flat clusters are **extracted**. The
estimator follows that structure:

1. **Normalize** and **measure distance** with the components of
   :class:`~pywhibo.WhiBoClustering` (symmetric distances).
2. **Estimate density** (``density``): turn the distance into the
   dissimilarity the hierarchy is built on. The *core distance*
   :math:`c(x)` of an object is the distance to its ``min_samples``-th
   nearest neighbour (the object itself included): small in dense regions.
3. Build the minimum spanning tree of the dissimilarity and its single-linkage
   hierarchy.
4. **Extract clusters** (``extraction``).
5. **Handle border objects** (``border``) that the extraction left as noise.

DBSCAN, DBSCAN*, HDBSCAN and shared-nearest-neighbour clustering are four
choices of these components.

.. code-block:: python

   from pywhibo import WhiBoDensityClustering

   hdbscan = WhiBoDensityClustering.from_preset("hdbscan", min_cluster_size=15).fit(X)
   dbscan = WhiBoDensityClustering.from_preset("dbscan", eps=0.5, min_samples=5).fit(X)
   hdbscan.labels_, hdbscan.n_clusters_      # -1 = noise


Estimate density
----------------

``"distance"``
   The distance itself. An object is a *core object* when at least
   ``min_samples`` objects (itself included) lie within ``eps``, i.e. when
   :math:`c(x) \le \varepsilon`: DBSCAN's definition (Ester, Kriegel,
   Sander & Xu, 1996).

``"reachability"`` (default; OPTICS, HDBSCAN)
   The mutual reachability distance

   .. math::

      d_{\mathrm{mreach}}(a, b) = \max\{c(a),\ c(b),\ d(a, b)\}.

   Within dense regions distances are unchanged; objects in sparse regions
   are pushed away from everything. ``min_samples`` (default 5; searched 3,
   5, 10, 20) smooths the density estimate.

``"snn"`` (Jarvis & Patrick, 1973; Ertoz, Steinbach & Kumar, 2003)
   The shared-nearest-neighbour distance
   :math:`1 - |N_k(a) \cap N_k(b)| / k` for objects that are each other's
   ``n_neighbors`` (:math:`k`) nearest neighbours, 1 for all other pairs, and
   then mutual reachability on it. Two objects are close when they share
   their neighbours, which adapts to clusters of different densities and
   works in high dimensions. ``eps`` is then on the scale [0, 1] and should
   shrink as ``n_neighbors`` grows.


Extract clusters
----------------

``"cut"`` (DBSCAN*)
   A horizontal cut of the hierarchy at ``eps``: core objects connected
   through dissimilarities :math:`\le \varepsilon` form the clusters, every
   other object is noise. One global density threshold: clusters of very
   different densities cannot all be found with one ``eps``.

``"eom"`` (default; HDBSCAN)
   The hierarchy is *condensed*: going down from the root, a split counts
   only when both parts have at least ``min_cluster_size`` objects (default
   5); smaller parts fall out of their cluster as single objects. With
   :math:`\lambda = 1/\text{dissimilarity}`, the stability of a cluster
   :math:`C` born at :math:`\lambda_{\mathrm{birth}}` is

   .. math::

      S(C) = \sum_{x \in C} \bigl(\lambda_x - \lambda_{\mathrm{birth}}(C)\bigr),

   where :math:`\lambda_x` is the level at which :math:`x` leaves :math:`C`.
   The *excess of mass* selection keeps the set of non-overlapping clusters
   with the largest total stability (a cluster replaces its descendants when
   it is more stable than they are together). No ``eps`` is needed, and
   clusters of different densities are found together. ``condensed_tree_``
   and ``cluster_stability_`` give the tree and the stabilities.

``"leaf"``
   The leaves of the condensed tree: many small, homogeneous clusters.

``allow_single_cluster`` lets ``"eom"`` and ``"leaf"`` return the whole data
as one cluster.


Handle border objects
---------------------

``"noise"`` (default)
   Objects outside the clusters keep label -1.

``"dbscan"``
   A noise object within ``eps`` (by the distance) of a core object joins the
   cluster of the nearest such core object: DBSCAN's border objects.
   scikit-learn's DBSCAN gives a border object the cluster that reaches it
   first, so the two can differ for border objects within ``eps`` of two
   clusters.

``"nearest"``
   Every noise object joins the cluster of its nearest clustered object: a
   partition without noise.

.. figure:: ../_static/figures/clustering/density.png
   :alt: Four scatter plots of three blobs of different densities with uniform
         noise, clustered by DBSCAN with two radii, HDBSCAN and SNN.
   :width: 100%

   Three clusters of different densities plus uniform noise (grey: noise).
   DBSCAN's single radius either splits the sparse cluster (``eps`` = 0.4)
   or must be tuned to it (``eps`` = 0.8). HDBSCAN and SNN find the three
   clusters without a radius in the space of the data (ARI on the
   non-noise objects).


Presets and agreement with other implementations
------------------------------------------------

.. list-table::
   :header-rows: 1
   :widths: 18 30 52

   * - Preset
     - Components
     - Agreement
   * - ``"dbscan"``
     - distance, cut, dbscan border
     - scikit-learn's ``DBSCAN``: the same core objects and the same noise;
       border objects reachable from two clusters may differ
   * - ``"dbscan_star"``
     - reachability, cut, noise
     - DBSCAN without border objects (Campello et al., 2013)
   * - ``"hdbscan"``
     - reachability, eom, noise
     - scikit-learn's ``HDBSCAN``: identical with ``min_samples=1``; with
       larger ``min_samples`` many mutual reachabilities are equal, and the
       order of tied merges can move a few objects (ARI > 0.99 in the tests)
   * - ``"hdbscan_leaf"``
     - reachability, leaf, noise
     - as ``"hdbscan"``, with ``cluster_selection_method="leaf"``
   * - ``"snn"``
     - snn, cut (``eps=0.7``), dbscan border
     - shared-nearest-neighbour clustering in the spirit of Ertoz et al.
       (2003)

``predict`` labels new objects approximately: with a flat cut, the cluster
of the nearest core object within ``eps`` (otherwise noise); with ``"eom"``
and ``"leaf"``, the label of the training object with the smallest mutual
reachability; with ``border="nearest"``, the cluster of the nearest clustered
object. The whole distance matrix is kept in memory: the estimator is meant
for a few thousand objects. ``density``, ``extraction``, ``border``, the
normalization and the distance are searched by
:class:`~pywhibo.ComponentSearchCV`.


References
----------

* Campello, R. J. G. B., Moulavi, D., Sander, J. (2013). Density-based
  clustering based on hierarchical density estimates. *PAKDD*, LNCS
  7819:160-172.
* Campello, R. J. G. B., Moulavi, D., Zimek, A., Sander, J. (2015).
  Hierarchical density estimates for data clustering, visualization, and
  outlier detection. *ACM Transactions on Knowledge Discovery from Data*
  10(1):5.
* Ertoz, L., Steinbach, M., Kumar, V. (2003). Finding clusters of different
  sizes, shapes, and densities in noisy, high dimensional data. *SIAM
  International Conference on Data Mining*, pp. 47-58.
* Ester, M., Kriegel, H.-P., Sander, J., Xu, X. (1996). A density-based
  algorithm for discovering clusters in large spatial databases with noise.
  *KDD*, pp. 226-231.
* Jarvis, R. A., Patrick, E. A. (1973). Clustering using a similarity measure
  based on shared near neighbors. *IEEE Transactions on Computers*
  C-22(11):1025-1034.
* McInnes, L., Healy, J., Astels, S. (2017). hdbscan: hierarchical density
  based clustering. *Journal of Open Source Software* 2(11):205.


Component reference
-------------------

.. include:: ../generated/components_density.rst
