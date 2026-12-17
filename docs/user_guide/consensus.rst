====================
Consensus clustering
====================

:class:`~pywhibo.WhiBoConsensusClustering` is a **cluster ensemble**: many
clusterings of perturbed data are combined into one, more stable partition.
As for the classification ensembles (:doc:`ensembles`), diversity comes from
sampling objects and features, and a combination function turns the members
into one result. Unlike classifiers, cluster labels are arbitrary (cluster 1
of one member has nothing to do with cluster 1 of another), so the
combination is the core of the method.

.. contents:: On this page
   :local:
   :depth: 1


The generic algorithm
---------------------

1. For each of ``n_estimators`` members: draw the objects it sees
   (``sampling``), the features or projection it sees
   (``feature_sampling``) and, with ``k_range``, its number of clusters;
   then fit a clone of ``base_estimator`` (by default k-means,
   :class:`~pywhibo.WhiBoClustering` with one initialization).
2. **Combine clusterings** (``consensus``) into ``n_clusters`` clusters.

.. code-block:: python

   from pywhibo import WhiBoConsensusClustering

   model = WhiBoConsensusClustering(n_clusters=3, n_estimators=50, sampling="subsample",
                                    consensus="eac").fit(X)
   model.labels_, model.coassociation_, model.member_labels_

``member_labels_`` holds the labels of every member (-1 for objects a member
did not see). Any scikit-learn clusterer can be a member; its
``n_clusters`` (if it has one) and ``random_state`` are set per member.


Generate diverse members
------------------------

``sampling``
   ``"none"`` (every member sees all objects; diversity from random
   initializations or numbers of clusters), ``"subsample"`` (default;
   ``max_samples`` = 0.8 of the objects without replacement; Monti et al.,
   2003) or ``"bootstrap"`` (Dudoit & Fridlyand, 2003).

``feature_sampling``
   None (default), ``"random_subspace"`` (a random ``max_features`` share of
   the features; Topchy, Jain & Punch, 2005) or ``"random_projection"`` (a
   Gaussian random projection onto ``max_features`` dimensions; Fern &
   Brodley, 2003), useful for high-dimensional data.

``k_range``
   A pair :math:`(k_{\min}, k_{\max})`: each member gets a random number of
   clusters in that range. With many more clusters than needed, every member
   cuts the data into small, compact pieces, and the combination glues
   together the pieces that are always together: the *split-and-merge*
   strategy of Fred & Jain (2005), which finds clusters of any shape with
   k-means members.


Combine clusterings
-------------------

The **co-association matrix** counts how often two objects share a cluster,
among the members that saw both:

.. math::

   C_{ab} = \frac{\#\{m : \text{$a$ and $b$ in the same cluster of member $m$}\}}
                 {\#\{m : \text{member $m$ saw $a$ and $b$}\}} \in [0, 1].

``"eac"`` (default; evidence accumulation, Fred & Jain, 2005)
   Hierarchical clustering of the distance :math:`1 - C` with ``linkage``
   (``"average"`` by default; ``"single"`` follows chains), cut at
   ``n_clusters``. ``n_clusters="lifetime"`` cuts where the merge heights
   jump the most: the number of clusters that lives longest in the
   dendrogram.

``"cspa"`` (cluster-based similarity partitioning, Strehl & Ghosh, 2002)
   :math:`C` as a similarity graph, cut by normalized spectral clustering
   (Strehl & Ghosh use the METIS graph partitioner).

``"mcla"`` (meta-clustering, Strehl & Ghosh, 2002)
   Every cluster of every member is a *hyperedge*, a set of objects.
   Hyperedges are grouped into ``n_clusters`` meta-clusters by average
   linkage on their Jaccard distances, and each object joins the meta-cluster
   it belongs to most often. Works without an :math:`n \times n` matrix of
   objects.

``"voting"`` (Dudoit & Fridlyand, 2003)
   Each member is relabelled to the running consensus by the Hungarian
   method (the matching of its clusters to the consensus clusters with the
   largest overlap), then every object takes its majority label. Needs
   members with about ``n_clusters`` clusters.

.. figure:: ../_static/figures/clustering/consensus.png
   :alt: Two moons: k-means with two clusters cuts them wrongly; one member
         with twenty clusters; the co-association matrix of twenty members;
         and the evidence-accumulation result, which separates the moons.
   :width: 100%

   Split and merge. k-means with :math:`k = 2` cuts the moons. Each of 20
   members is k-means with a random :math:`k \in [10, 30]`; objects of the
   same moon end up together in many members (the co-association matrix,
   objects ordered along the moons), and single linkage on
   :math:`1 - C` separates the two moons.


Search and limits
-----------------

``sampling``, ``feature_sampling``, ``consensus`` (with ``linkage`` for
``"eac"``) and ``k_range`` are searched by
:class:`~pywhibo.ComponentSearchCV`. ``"eac"`` and ``"cspa"`` build the
:math:`n \times n` co-association matrix (``coassociation_``), so they are
meant for a few thousand objects. A consensus has no ``predict``: the members
saw different objects and features, and there is no single model of the
clusters.


References
----------

* Dudoit, S., Fridlyand, J. (2003). Bagging to improve the accuracy of a
  clustering procedure. *Bioinformatics* 19(9):1090-1099.
* Fern, X. Z., Brodley, C. E. (2003). Random projection for high dimensional
  data clustering: a cluster ensemble approach. *ICML*, pp. 186-193.
* Fred, A. L. N., Jain, A. K. (2005). Combining multiple clusterings using
  evidence accumulation. *IEEE Transactions on Pattern Analysis and Machine
  Intelligence* 27(6):835-850.
* Monti, S., Tamayo, P., Mesirov, J., Golub, T. (2003). Consensus
  clustering: a resampling-based method for class discovery and
  visualization of gene expression microarray data. *Machine Learning*
  52:91-118.
* Strehl, A., Ghosh, J. (2002). Cluster ensembles: a knowledge reuse
  framework for combining multiple partitions. *Journal of Machine Learning
  Research* 3:583-617.
* Topchy, A., Jain, A. K., Punch, W. (2005). Clustering ensembles: models of
  consensus and weak partitions. *IEEE Transactions on Pattern Analysis and
  Machine Intelligence* 27(12):1866-1881.


Component reference
-------------------

.. include:: ../generated/components_consensus.rst
