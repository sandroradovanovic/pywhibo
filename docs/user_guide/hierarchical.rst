=======================
Hierarchical clustering
=======================

:class:`~pywhibo.WhiBoHierarchicalClustering` is agglomerative hierarchical
clustering assembled from components. Every object starts as its own cluster,
and the two closest clusters are merged until one is left. The result is a
**dendrogram**, which a cut turns into a partition.

.. contents:: On this page
   :local:
   :depth: 1


The generic algorithm
---------------------

1. **Normalize** the data (``normalization``) and compute all pairwise
   **distances** (``distance``). Both are the components of
   :class:`~pywhibo.WhiBoClustering` (see :doc:`clustering`), except the two
   asymmetric Bregman divergences.
2. **Link clusters** (``linkage``): repeatedly merge the two closest clusters
   :math:`i` and :math:`j` and update the distance of the new cluster to
   every other cluster :math:`k` by the Lance-Williams recurrence (Lance &
   Williams, 1967)

   .. math::

      d(k, i \cup j) = \alpha_i\, d(k, i) + \alpha_j\, d(k, j)
                       + \beta\, d(i, j) + \gamma\, |d(k, i) - d(k, j)| .

3. **Cut the dendrogram** (``cut``): choose how many merges to keep.

Every classic linkage is one choice of the four coefficients, so the linkage
is a component like any other.

.. code-block:: python

   from pywhibo import WhiBoHierarchicalClustering

   model = WhiBoHierarchicalClustering(linkage="ward", cut="largest_gap").fit(X)
   model.labels_, model.n_clusters_
   model.linkage_matrix_     # SciPy format: scipy.cluster.hierarchy.dendrogram(...)


Link clusters
-------------

.. list-table::
   :header-rows: 1
   :widths: 18 34 48

   * - ``linkage``
     - :math:`\alpha_i,\ \alpha_j,\ \beta,\ \gamma`
     - Clusters it favours
   * - ``"single"``
     - :math:`\tfrac12,\ \tfrac12,\ 0,\ -\tfrac12` (the minimum)
     - chains: any shape, but a few noise objects can bridge two clusters
   * - ``"complete"``
     - :math:`\tfrac12,\ \tfrac12,\ 0,\ +\tfrac12` (the maximum)
     - compact clusters of similar diameter
   * - ``"average"`` (UPGMA)
     - :math:`\tfrac{n_i}{n_i+n_j},\ \tfrac{n_j}{n_i+n_j},\ 0,\ 0`
     - between single and complete; the mean distance between the clusters
   * - ``"weighted"`` (WPGMA)
     - :math:`\tfrac12,\ \tfrac12,\ 0,\ 0`
     - as average, but every merge counts equally, whatever the sizes
   * - ``"centroid"`` (UPGMC)
     - :math:`\tfrac{n_i}{n_{ij}},\ \tfrac{n_j}{n_{ij}},\ -\tfrac{n_i n_j}{n_{ij}^2},\ 0`
     - distance of the means (squared distances; heights can decrease)
   * - ``"median"`` (WPGMC)
     - :math:`\tfrac12,\ \tfrac12,\ -\tfrac14,\ 0`
     - distance of the midpoints (squared distances)
   * - ``"ward"``
     - :math:`\tfrac{n_i+n_k}{n_{ijk}},\ \tfrac{n_j+n_k}{n_{ijk}},\ -\tfrac{n_k}{n_{ijk}},\ 0`
     - the smallest increase of the within-cluster sum of squares (squared
       Euclidean distances): spherical clusters of similar size
   * - ``"flexible"``
     - :math:`\tfrac{1-\beta}{2},\ \tfrac{1-\beta}{2},\ \beta,\ 0`
     - ``flexible_beta`` (default :math:`-0.25`): negative values dilate the
       space and give compact, well-separated clusters

:math:`n_{ij} = n_i + n_j` and :math:`n_{ijk} = n_i + n_j + n_k` are cluster
sizes. A callable ``f(n_i, n_j, n_k, d_ki, d_kj, d_ij)`` (vectorised over the
clusters :math:`k`) is a custom linkage. The seven classic linkages run
through SciPy; ``"flexible"`` and custom linkages use a generic
Lance-Williams loop (:math:`O(n^3)`; for a few thousand objects), which
reproduces SciPy's merge heights for all seven (the tests of the package).
``"single"``, ``"complete"``, ``"average"`` and ``"ward"`` give the same
partitions as scikit-learn's ``AgglomerativeClustering``.

.. figure:: ../_static/figures/clustering/linkages.png
   :alt: Four scatter plots of two moons and a compact blob clustered with
         single, complete, average and Ward linkage; only single linkage
         separates the moons.
   :width: 100%

   Two moons and a compact blob, three clusters. Single linkage follows the
   chains of the moons; complete, average and Ward linkage prefer compact
   clusters and cut the moons.


Cut the dendrogram
------------------

``"n_clusters"`` (default)
   Keep ``n_clusters`` clusters.

``"distance_threshold"``
   Merge while the merge height does not exceed ``distance_threshold``.

``"largest_gap"``
   Cut where the merge heights jump the most: the clusters below the gap are
   much tighter than the merges above it. The number of clusters stays in
   [``min_clusters``, ``max_clusters``] (default 2-10).

``"mojena"`` (Mojena, 1977)
   The upper tail rule: stop at the first merge higher than
   :math:`\bar h + c\, s_h`, the mean plus ``mojena_c`` (default 1.25;
   searched 1, 1.25, 2, 2.75) standard deviations of all merge heights.

``"evaluation"``
   Try every number of clusters in [``min_clusters``, ``max_clusters``] and
   keep the best ``evaluation``: any evaluation component of
   :class:`~pywhibo.WhiBoClustering` (``"silhouette"`` by default,
   ``"calinski_harabasz"``, ``"davies_bouldin"``, ``"dunn"``, ``"gap"``, ...).
   ``evaluation_history_`` holds the scores.

``"inconsistency"``
   SciPy's inconsistency coefficient: a link is cut when its height exceeds
   the mean of the links up to ``inconsistency_depth`` levels below by more
   than ``inconsistency_threshold`` standard deviations. The partition need
   not be a horizontal cut. When it has fewer than ``min_clusters`` or more
   than ``max_clusters`` clusters, the dendrogram is cut at the nearest of the
   two.

.. figure:: ../_static/figures/clustering/dendrogram_cuts.png
   :alt: A Ward dendrogram with two horizontal cut lines, and the three
         clusters found by the largest gap.
   :width: 100%

   A Ward dendrogram of three groups. The largest gap in the merge heights
   and Mojena's rule (:math:`c = 1.25`) both stop before the two highest
   merges and give the three clusters; Mojena's threshold lies lower, so on
   less clear data it tends to keep more clusters.


Presets and outputs
-------------------

``from_preset(name)`` gives the classic methods: ``"single"``,
``"complete"``, ``"upgma"``, ``"wpgma"``, ``"upgmc"``, ``"wpgmc"``,
``"ward"`` and ``"flexible"``.

Fitted attributes: ``labels_`` (clusters numbered by their first object),
``n_clusters_``, ``linkage_matrix_`` (SciPy's format, for
``scipy.cluster.hierarchy.dendrogram``), ``cluster_centers_`` (the means in
the normalized space) and ``evaluation_history_``. ``predict`` gives new
objects the cluster of their nearest training object, a rule that fits every
linkage.

The linkage, the cut, the normalization and the distance are searched by
:class:`~pywhibo.ComponentSearchCV`:

.. code-block:: python

   from pywhibo import ComponentSearchCV, WhiBoHierarchicalClustering

   search = ComponentSearchCV(WhiBoHierarchicalClustering(), random_state=0).fit(X)
   search.best_params_


References
----------

* Gower, J. C. (1967). A comparison of some methods of cluster analysis.
  *Biometrics* 23(4):623-637.
* Jain, A. K., Dubes, R. C. (1988). *Algorithms for Clustering Data*.
  Prentice Hall.
* Lance, G. N., Williams, W. T. (1967). A general theory of classificatory
  sorting strategies: 1. Hierarchical systems. *The Computer Journal*
  9(4):373-380.
* McQuitty, L. L. (1966). Similarity analysis by reciprocal pairs for
  discrete and continuous data. *Educational and Psychological Measurement*
  26:825-831.
* Milligan, G. W., Cooper, M. C. (1985). An examination of procedures for
  determining the number of clusters in a data set. *Psychometrika*
  50(2):159-179.
* Mojena, R. (1977). Hierarchical grouping methods and stopping rules: an
  evaluation. *The Computer Journal* 20(4):359-363.
* Sokal, R. R., Michener, C. D. (1958). A statistical method for evaluating
  systematic relationships. *University of Kansas Science Bulletin*
  38:1409-1438.
* Ward, J. H. (1963). Hierarchical grouping to optimize an objective
  function. *Journal of the American Statistical Association*
  58(301):236-244.


Component reference
-------------------

.. include:: ../generated/components_hierarchical.rst
