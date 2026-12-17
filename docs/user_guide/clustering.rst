Clustering
==========

:class:`~pywhibo.WhiBoClustering` implements the *generic representative-based
clustering algorithm* (GC) of Delibasic et al. (2012) and Vukicevic et al.
(2012). Every cluster is described by one *representative* (a centroid, median,
medoid, ...), and k-means, k-medians, k-medoids, fuzzy c-means, bisecting
k-means, X-means, G-means and many hybrids are particular choices of components
for the same sub-problems: normalize the data, measure distances, place the
initial representatives, assign objects, update representatives, divide
clusters, decide on a split, evaluate a partition and merge clusters.

This page explains every component: how it works, what you gain and lose by
using it, its parameters, and how components interact. The complete list, with
one line per component, is in the :ref:`cluster-component-reference` at the
end.

.. contents:: On this page
   :local:
   :depth: 2


Overview
--------

The generic algorithm
~~~~~~~~~~~~~~~~~~~~~

``fit`` runs these steps:

1. **Normalize** the numerical features (``normalization``) and fit the
   **distance** (``distance``; ``categorical_distance`` when there are
   categorical features). Distances with parameters, such as Mahalanobis, are
   estimated on the normalized training data.
2. **Initialize** ``n_clusters`` representatives (``initialization``).
3. **Refine** until the assignment is stable, no representative moves more
   than ``tol``, or ``max_iter`` iterations: **assign** every object to a
   representative (``assignment``) and **update** every representative from
   its objects (``update``); a representative that lost all its objects is
   handled by ``empty_cluster``. With ``feature_weighting`` or
   ``cluster_shape`` the feature weights or the covariance matrices are
   re-estimated after every update, so the distance itself adapts to the
   clusters.
4. **Divide** (only if ``max_clusters > n_clusters``). Clusters are tried in
   the order given by ``cluster_selection``; a cluster is split in two by
   running ``initialization`` with two representatives on its objects and
   refining them (``refinement`` says whether only the two children or all
   clusters are refined afterwards). ``split_decision`` accepts or rejects the
   split, by default by asking whether ``evaluation`` of the whole partition
   improves. Division repeats until ``max_clusters`` is reached or no split is
   accepted.
5. **Merge** (only if ``merge`` is set): close representatives are merged and
   the partition is refined once more.
6. The configured ``assignment`` is applied to the final representatives. The
   whole procedure is run ``n_init`` times with different seeds and the best
   run is kept: by ``evaluation`` if one is used, otherwise by the smallest
   ``inertia_``.

With the default components (no normalization, Euclidean distance, k-means++
initialization, hard assignment, mean update, no division, no merge) the
algorithm is k-means.

.. figure:: ../_static/figures/clustering/gc_flow.png
   :alt: Flow chart of the generic clustering algorithm: normalization and
         distance, initialization, refinement by assignment and update, a
         division loop with split decisions, merging and the final
         assignment.
   :width: 95%

   The generic clustering algorithm. Green: the partitional core (k-means
   and its variants). Orange: the optional divisive phase. Purple: optional
   merging and the choice of the best run. The parameters that select the
   component of each step are given in brackets.

A minimal example
~~~~~~~~~~~~~~~~~

.. code-block:: python

   from sklearn.datasets import make_blobs
   from pywhibo import WhiBoClustering

   X, _ = make_blobs(n_samples=500, centers=4, random_state=0)

   kmeans = WhiBoClustering(n_clusters=4, random_state=0).fit(X)
   print(kmeans.n_clusters_, round(kmeans.inertia_, 1), kmeans.labels_[:10])

   # k-medians: one component changed
   kmedians = WhiBoClustering(n_clusters=4, distance="manhattan", update="median",
                              random_state=0).fit(X)

   # G-means: start from 1 cluster and divide while clusters are not Gaussian
   gmeans = WhiBoClustering(n_clusters=1, max_clusters=10, initialization="gmeans",
                            split_decision="gmeans", random_state=0).fit(X)
   print(gmeans.n_clusters_)

.. important::

   ``inertia_`` is the sum of *distances* of the objects to their
   representative under the configured distance, not the sum of *squared*
   Euclidean distances that :class:`sklearn.cluster.KMeans` reports. Use
   ``distance="squared_euclidean"`` if you need the k-means objective (the
   clustering itself is then also exactly k-means; with ``"euclidean"`` the
   assignment is the same, only the reported value differs).


Normalize data
--------------

``normalization`` (default None) rescales every *numerical* feature, using
parameters estimated on the training data; categorical features are never
normalized. Distances add up differences over features, so a feature with a
large range dominates the clustering unless the data is normalized.

.. list-table::
   :header-rows: 1
   :widths: 20 40 40

   * - Component
     - Transformation of a feature :math:`x`
     - Notes
   * - ``"z"``
     - :math:`(x - \bar x)/s`
     - Standard choice; unit variance for every feature.
   * - ``"minmax"``
     - :math:`(x - \min)/(\max - \min)`
     - Values in [0, 1]; sensitive to outliers (one extreme value compresses
       the rest).
   * - ``"mean"``
     - :math:`(x - \bar x)/(\max - \min)`
     - Centred, range-scaled.
   * - ``"l1"``, ``"l2"``, ``"linf"``
     - :math:`x/\lVert x_{\cdot j}\rVert` over the feature's column
     - Per *feature*, not per object: these do not make rows unit-length.
   * - ``"decimal_scaling"``
     - :math:`x / 10^{\lceil \log_{10} \max\lvert x\rvert\rceil}`
     - Keeps the shape of the data; scales differ by powers of ten.
   * - ``"sigmoid"``
     - :math:`\tanh(z/2)`, values in (-1, 1)
     - Squashes outliers.
   * - ``"softmax"``
     - :math:`1/(1 + e^{-z})`, values in (0, 1)
     - Squashes outliers; strictly positive (for geometric / harmonic means).
   * - ``"non_monotonic"``
     - :math:`\exp(-(x - \max)^2 / s^2)`
     - Not monotone: high values map near 1, low ones near 0.
   * - ``"comprehensive"``
     - :math:`1 - \exp(-\lvert x - \min\rvert / (\max - \min))`
     - Values in [0, 1); positive except at the minimum.
   * - ``"robust"``
     - :math:`(x - \mathrm{median})/(Q_3 - Q_1)`
     - Centre and scale are not moved by outliers (the interquartile range
       is a robust scale; Rousseeuw & Croux, 1993). Outliers keep their
       large values, so combine it with a robust assignment or update.
   * - ``"yeo_johnson"`` (Yeo & Johnson, 2000)
     - Yeo-Johnson power transform :math:`\psi_\lambda(x)`, then z-scores;
       :math:`\lambda` per feature by maximum likelihood
     - Makes skewed features (incomes, counts, durations) more symmetric,
       so that a long tail does not dominate the distance. Works with
       negative values, unlike Box-Cox.

Any scikit-learn transformer (for example
:class:`~sklearn.preprocessing.RobustScaler`) can be passed instead of a name.

``"yeo_johnson"`` transforms a feature with

.. math::

   \psi_\lambda(x) = \begin{cases}
     ((x + 1)^\lambda - 1)/\lambda & x \ge 0,\ \lambda \ne 0 \\
     \log(x + 1) & x \ge 0,\ \lambda = 0 \\
     -((1 - x)^{2 - \lambda} - 1)/(2 - \lambda) & x < 0,\ \lambda \ne 2 \\
     -\log(1 - x) & x < 0,\ \lambda = 2
   \end{cases}

and chooses :math:`\lambda` by maximising the Gaussian likelihood of the
transformed training data (it uses scikit-learn's
:class:`~sklearn.preprocessing.PowerTransformer`). Like every normalization,
the :math:`\lambda` values, means and standard deviations are estimated in
``fit`` and reused unchanged by ``predict``, ``transform`` and ``score``.

.. figure:: ../_static/figures/clustering/normalization.png
   :alt: Two scatter plots of the same data clustered into two groups; without
         normalization the noisy high-variance feature splits the data
         horizontally, with z-scores the true groups along the first feature
         are found.
   :width: 85%

   Two groups that differ only in :math:`x_1`, plus a noise feature
   :math:`x_2` with a 40 times larger spread. Without normalization the
   clustering follows the noise (adjusted Rand index 0); with ``"z"`` it
   recovers the groups.

**What you gain and lose.** Normalization makes features comparable, which is
almost always what you want with features in different units. It also
decides which features matter: after ``"z"`` every feature has the same
weight, including pure noise features. If the original units are meaningful
and comparable (coordinates, pixel intensities), leave the data as it is.

.. code-block:: python

   import numpy as np
   from sklearn.metrics import adjusted_rand_score
   from sklearn.preprocessing import RobustScaler
   from pywhibo import WhiBoClustering

   rng = np.random.default_rng(4)
   X = np.c_[np.r_[rng.normal(0, 1, 150), rng.normal(4, 1, 150)], rng.normal(0, 40, 300)]
   y = np.repeat([0, 1], 150)
   for norm in [None, "z", "minmax", RobustScaler()]:
       model = WhiBoClustering(n_clusters=2, normalization=norm, random_state=0).fit(X)
       print(norm, round(adjusted_rand_score(y, model.labels_), 2))

.. note::

   ``cluster_centers_`` are expressed in the *normalized* space. ``predict``,
   ``transform`` and ``score`` normalize new data with the training
   parameters automatically.


Measure distance
----------------

``distance`` (default ``"euclidean"``) defines "close" for assignment,
initialization (k-means++, KKZ, DIANA), medoids and several evaluations.

.. list-table::
   :header-rows: 1
   :widths: 20 40 40

   * - Component
     - Definition
     - Use it for
   * - ``"euclidean"``
     - :math:`\sqrt{\sum_j (u_j - v_j)^2}`
     - Default; round clusters
   * - ``"squared_euclidean"``
     - :math:`\sum_j (u_j - v_j)^2`
     - The exact k-means objective (same assignments as Euclidean)
   * - ``"manhattan"``
     - :math:`\sum_j \lvert u_j - v_j\rvert`
     - With the median update (k-medians); less sensitive to single large
       differences
   * - ``"chebyshev"``
     - :math:`\max_j \lvert u_j - v_j\rvert`
     - Worst-case tolerance in every feature
   * - ``"minkowski"``
     - :math:`(\sum_j \lvert u_j - v_j\rvert^p)^{1/p}`, :math:`p` =
       ``minkowski_p`` (default 2; searched 1, 1.5, 2, 3, 4)
     - Between Manhattan (:math:`p=1`) and Chebyshev (:math:`p \to \infty`)
   * - ``"mahalanobis"``
     - :math:`\sqrt{(u - v)^\top S^{-1} (u - v)}`, :math:`S` the
       covariance of the training data (pseudo-inverse)
     - Correlated features; elongated clusters with a common shape
   * - ``"cosine"``
     - :math:`1 - \frac{u^\top v}{\lVert u\rVert \lVert v\rVert}`
     - Direction only (texts, profiles); with the ``spherical`` update
   * - ``"correlation"``
     - :math:`1 - \mathrm{corr}(u, v)` across features
     - Shape of profiles regardless of level and scale (gene expression)
   * - ``"canberra"``
     - :math:`\sum_j \lvert u_j - v_j\rvert/(\lvert u_j\rvert + \lvert v_j\rvert)`
     - Relative differences; very sensitive near zero
   * - ``"sorensen"``
     - Bray-Curtis: :math:`\sum_j\lvert u_j - v_j\rvert / \sum_j \lvert u_j + v_j\rvert`
     - Non-negative abundance data
   * - ``"jensen_shannon"``
     - Jensen-Shannon distance between rows read as probability
       distributions (rows normalised to sum to one)
     - Histograms, compositions; requires non-negative data
   * - ``"kl_divergence"``
     - Generalized I-divergence :math:`\sum_j x_j \log(x_j/c_j) - x_j + c_j`
       from object :math:`x` to representative :math:`c`
     - Counts, intensities, non-normalised histograms; non-negative data
   * - ``"itakura_saito"``
     - :math:`\sum_j x_j/c_j - \log(x_j/c_j) - 1`
     - Power spectra and other positive data where relative (scale-free)
       errors matter; strictly positive data
   * - ``"ivanovic"``
     - Ivanović I-distance:
       :math:`\sum_i \frac{\lvert u_i - v_i\rvert}{\sigma_i}
       \prod_{j<i} (1 - r_{ji \cdot 12 \ldots j-1})`
     - Correlated indicators (composite indices, rankings); with the
       median update
   * - ``"ivanovic_squared"``
     - Jeremić's I2-distance:
       :math:`\sum_i \frac{(u_i - v_i)^2}{\sigma_i^2}
       \prod_{j<i} (1 - r^2_{ji \cdot 12 \ldots j-1})`
     - As the I-distance, also with negative correlations; with the mean
       update

A callable ``f(u, v) -> float`` can be passed as well (it is slower, since it
is evaluated pair by pair).

**Bregman divergences.** ``"kl_divergence"`` and ``"itakura_saito"`` are
Bregman divergences (Banerjee, Merugu, Dhillon & Ghosh, 2005). For every
Bregman divergence the arithmetic mean of a cluster minimises the summed
divergence of the members to the representative, so the default ``"mean"``
update keeps k-means' guarantee that each refinement step lowers the
objective. They are not symmetric and not metrics: the divergence is always
computed from the object to the representative, :math:`d(x, c)`, as in
Banerjee et al. Zeros are allowed for the I-divergence (both arguments are
shifted by :math:`10^{-10}`); the Itakura-Saito divergence needs strictly
positive values. Data outside the domain raises ``ValueError`` in ``fit``
and ``predict``; ``normalization="softmax"`` maps any data into (0, 1).

**Ivanović distances.** The I-distance (Ivanović, 1973) was built to rank
countries on many correlated development indicators without counting the same
information twice. Features enter one at a time, in column order; the
standardized difference in feature :math:`i` is multiplied by
:math:`\prod_{j<i} (1 - r_{ji \cdot 12 \ldots j-1})`, where
:math:`r_{ji \cdot 12 \ldots j-1}` is the partial correlation of features
:math:`j` and :math:`i` given features :math:`1, \ldots, j-1`. A feature that
the earlier ones already explain adds little, and the first feature always
counts fully (see the order below). With a negative
partial correlation the factor :math:`1 - r` exceeds one and the feature is
*inflated*; the I2-distance (Jeremić, Bulajić, Martić & Radojičić, 2011)
squares both the differences and the correlations,
:math:`\sum_i d_i^2/\sigma_i^2 \prod_{j<i}(1 - r^2_{ji \cdot 12 \ldots j-1})`,
so any correlation, positive or negative, reduces the weight. Standard
deviations and partial correlations are estimated from the (normalized)
training data and then fixed, so the I-distance is a weighted city-block and
the I2-distance a weighted squared Euclidean distance: pair the I-distance
with the ``"median"`` update and the I2-distance with the ``"mean"`` update.
Both are invariant to rescaling single features, so linear normalizations do
not change them. Constant features get weight zero, and a feature that is an
exact linear combination of earlier features gets weight zero under the
I2-distance.

**Order of the features.** The I-distance depends on the order in which the
features enter. Jeremić and co-authors fix it from the data: compute every
object's distance to a referent object (the minimum of every feature), correlate
each feature with these distances, reorder the features by decreasing absolute
correlation and compute the I-distance again. This is the default,
``ivanovic_order="correlation"``. pywhibo starts from the standardized distance
without the correlation factors, which does not depend on any order, and
repeats the reordering until the order is stable, so the result does not
depend on the column order of the data. Because the feature that enters first
dominates the distance, and so correlates most with it, the reordering can
alternate between orders; it then stops at the first order that repeats.
``ivanovic_order="given"`` keeps the column order, and an array of feature
indices (most important first) sets the order from domain knowledge. The order
used is stored in ``ivanovic_order_``. The correlation order is unsupervised:
it finds the features that drive the distance, not those that predict a
target.

.. figure:: ../_static/figures/clustering/distances.png
   :alt: Regions of three fixed representatives under five distances; the
         boundaries are straight for Euclidean, staircase-like for Manhattan
         and Chebyshev, rays from the origin for cosine and tilted along the
         data correlation for Mahalanobis.
   :width: 95%

   The regions of three fixed representatives under five distances. Euclidean
   regions are bounded by perpendicular bisectors; Manhattan and Chebyshev
   bend the boundaries along the axes; cosine only looks at the direction from
   the origin, so its regions are wedges; Mahalanobis, fitted on the
   correlated grey data, stretches the regions along the correlation.

.. _cluster-distance-update:

**Distance and update belong together.** Each update minimises a particular
sum of distances: the mean minimises squared Euclidean distances, the
coordinate-wise median the Manhattan distances, the geometric median the
Euclidean distances, ``lp_center`` the Minkowski distance with the same
:math:`p`, the mean also every Bregman divergence (``kl_divergence``,
``itakura_saito``) and the I2-distance (``ivanovic_squared``), the median
also the I-distance (``ivanovic``), and the medoid any distance among the
members. Pairing a
distance with a mismatched update (for example cosine with the mean) still
works, but the refinement no longer decreases one well-defined objective, so
it may need more iterations or oscillate until ``max_iter``.

Categorical and mixed data
~~~~~~~~~~~~~~~~~~~~~~~~~~

Categorical features (see :ref:`cluster-data-preparation`) are coded as
integers and compared by matching. ``categorical_distance`` combines them with
the numerical features:

``"kprototypes"`` (default; Huang, 1998)
   Numerical ``distance`` plus :math:`\gamma` times the number of
   categorical mismatches, :math:`\gamma` = ``categorical_gamma``, by default
   half the mean standard deviation of the (normalized) numerical features.
   This is Huang's k-prototypes exactly with ``distance="squared_euclidean"``.
   :math:`\gamma` balances the two parts: large values let the categorical
   features dominate.

``"matching"``
   Numerical distance plus the number of mismatches (:math:`\gamma = 1`).
   On purely categorical data this is k-modes.

``"gower"`` (Gower, 1971)
   The mean over all features of the range-scaled absolute difference
   (numerical) or the mismatch (categorical); the ``distance`` parameter is
   ignored. Every feature contributes at most 1, so no weight needs to be
   chosen; numerical features are scaled by their training range, which makes
   it sensitive to outliers.

The representative of a categorical feature is the most frequent category of
the cluster (its mode); with ``update="medoid"`` the whole representative is
a member object.

.. code-block:: python

   import numpy as np
   import pandas as pd
   from pywhibo import WhiBoClustering

   rng = np.random.default_rng(0)
   df = pd.DataFrame({"income": np.r_[rng.normal(30, 5, 100), rng.normal(60, 5, 100)],
                      "age": rng.normal(40, 10, 200),
                      "region": np.r_[rng.choice(["north", "east"], 100),
                                      rng.choice(["south", "west"], 100)]})

   for kind in ["kprototypes", "matching", "gower"]:
       model = WhiBoClustering(n_clusters=2, normalization="z", categorical_distance=kind,
                               random_state=0).fit(df)
       print(kind, np.bincount(model.labels_), model.cluster_centers_[0].round(2))
   print(model.categorical_features_, model.categories_[2])

The centre's last coordinate is a category code; ``categories_`` maps it back
to the category.


Initialize representatives
--------------------------

``initialization`` (default ``"kmeans++"``) places the first ``n_clusters``
representatives, and it also splits a cluster in two during the divisive
phase. Refinement only finds a *local* optimum near its starting point, so
the initialization matters.

``"random"``
   Uniform random points in the bounding box of the data. Cheap, but points
   may fall in empty regions and become empty clusters.

``"forgy"`` (Forgy, 1965)
   ``n_clusters`` distinct random objects. Every representative starts in the
   data, but large clusters are likely to get several and small clusters
   none.

``"kmeans++"`` (Arthur & Vassilvitskii, 2007)
   The first representative is a random object; each next one is an object
   drawn with probability proportional to :math:`D(x)^2`, the squared distance
   (under the configured distance) to the nearest representative chosen so
   far. Spreads the representatives over the data with a provable
   approximation guarantee for k-means; the default and a good first choice.

``"kkz"`` (Katsavounidis, Kuo & Zhang, 1994)
   The object with the largest norm, then repeatedly the object farthest from
   all chosen representatives. Deterministic and well spread, but it picks
   outliers first, and the start depends on where the origin is (normalize
   first).

``"quantile"``
   Representative :math:`i` is the vector of per-feature quantiles at
   :math:`(2i - 1)/2k`. Deterministic and very cheap, but all
   representatives lie on a monotone "diagonal" through the data, which fits
   only data whose clusters are ordered that way.

``"ccia"`` (simplified; Khan & Ahmad, 2004)
   Per feature :math:`\bar x + s\,\Phi^{-1}((2i-1)/2k)`, normal quantiles
   instead of empirical ones. Same diagonal limitation as ``"quantile"``; the
   full CCIA procedure of the paper is not implemented.

``"pca"`` (PDDP; Boley, 1998)
   Points at :math:`\bar x \pm \sqrt{\lambda_j}\, v_j` along the leading
   principal axes (two representatives per axis). For two clusters this is
   the principal direction split of PDDP. Deterministic; good when the main
   structure lies along the directions of largest variance.

``"xmeans"`` (Pelleg & Moore, 2000)
   Repeated bisection: the cluster with the largest sum of squared errors is
   split by two points placed symmetrically around its mean along a random
   direction, at the cluster's root-mean-square radius. Random, so it runs
   ``n_init`` times.

``"gmeans"`` (Hamerly & Elkan, 2003)
   The same bisection, but along the cluster's first principal axis at
   :math:`\pm \sqrt{2\lambda/\pi}\, v`, the expected positions of the two
   halves of a Gaussian. Deterministic.

``"agnes"``, ``"ward"`` (Kaufman & Rousseeuw, 1990; Ward, 1963)
   Centroids of an average-linkage or Ward agglomerative clustering. Ward
   starts close to a k-means optimum and often needs only a few refinement
   steps. Both use the Euclidean distance and at most 2000 objects (a random
   sample above that); the full linkage costs :math:`O(n^2)` memory.

``"diana"`` (Kaufman & Rousseeuw, 1990)
   Centroids of the divisive DIANA clustering: the cluster with the largest
   diameter is split by moving objects into a "splinter group" while they are
   closer to it than to the rest. Uses the configured distance and at most
   2000 objects.

``"greedy_kmeans++"`` (Arthur & Vassilvitskii, 2007; Celebi et al., 2013)
   k-means++ in which every step draws :math:`2 + \lfloor\ln k\rfloor`
   candidates with probability proportional to :math:`D(x)^2` and keeps the
   one that lowers the potential :math:`\sum_i D(x_i)^2` most. This is
   scikit-learn's default seeding; it is less likely than plain k-means++ to
   place two representatives in one cluster, at a few times the cost.

``"var_part"`` (Var-Part; Su & Dy, 2007)
   Divisive and deterministic: start with one cluster and repeatedly split
   the cluster with the largest sum of squared errors by a hyperplane
   perpendicular to its highest-variance feature, through the cluster mean.
   The representatives are the means of the :math:`k` parts. Cheap
   (:math:`O(nkd)`), but it only cuts along feature axes, so normalize first.

``"kaufman"`` (BUILD of PAM; Kaufman & Rousseeuw, 1990)
   Greedy and deterministic: the first representative is the most central
   object (smallest total distance to all objects); each next one is the
   object :math:`i` with the largest gain
   :math:`\sum_j \max(D_j - d(x_j, x_i), 0)`, where :math:`D_j` is the
   distance of object :math:`j` to its nearest chosen representative. Uses
   the configured distance and at most 2000 objects (a random sample above
   that); :math:`O(n^2)` memory. A strong deterministic start, also with
   non-Euclidean distances.

``"anomalous_pattern"`` (iK-means; Chiang & Mirkin, 2010)
   Anomalous pattern clustering. The reference point is the grand mean. The
   object farthest from it seeds a tentative centre; objects closer to the
   centre than to the reference point form the "anomalous" cluster, whose mean
   becomes the new centre, until the cluster no longer changes. That cluster
   is removed and the procedure repeats on the remaining objects until none is
   left. Deterministic. The procedure finds its own number of patterns:
   iK-means takes the patterns with more than one object as the clusters.
   Here ``n_clusters`` is fixed, so the representatives are the means of the
   ``n_clusters`` *largest* patterns. Because it looks for far, anomalous
   groups first, small far-away groups get a representative, while outliers
   become small patterns that are not used. The function
   ``pywhibo.cluster._components.anomalous_patterns`` returns all the
   patterns and their sizes, if you want iK-means' estimate of the number of
   clusters.

A callable ``f(X, k, rng, metric)`` returning a ``(k, n_features)`` array can
be passed too.

``n_init="auto"`` runs the whole algorithm once for the deterministic
initializations (``kkz``, ``quantile``, ``ccia``, ``pca``, ``gmeans``,
``agnes``, ``ward``, ``diana``, ``var_part``, ``kaufman``,
``anomalous_pattern``) and for ``kmeans++`` and ``greedy_kmeans++``, and 10
times for ``random``, ``forgy`` and ``xmeans``. Set ``n_init`` explicitly to
run ``kmeans++`` several times as well.

.. figure:: ../_static/figures/clustering/initializations.png
   :alt: Nine scatter plots of the same eight-cluster data showing initial
         representatives and the representatives after refinement for nine
         initializations, with the resulting inertia.
   :width: 95%

   One run of each initialization on eight clusters of unequal size
   (crosses: initial representatives; circles: after refinement). ``kkz`` and
   ``ward`` reach the best solution (lowest inertia); all others, including
   this single run of ``kmeans++``, end in local optima in which two
   representatives share one cluster while another representative covers two
   clusters. Several runs (``n_init``) repair much of this for the random
   initializations.

.. code-block:: python

   from sklearn.datasets import make_blobs
   from pywhibo import WhiBoClustering

   X, _ = make_blobs(n_samples=[150, 150, 60, 60, 60, 60, 30, 30],
                     centers=[[0, 0], [6, 0], [0, 6], [6, 6], [12, 0], [12, 6], [3, 12],
                              [9, 12]], random_state=1)
   for init in ["random", "forgy", "kmeans++", "kkz", "pca", "ward", "diana"]:
       model = WhiBoClustering(n_clusters=8, initialization=init, random_state=0).fit(X)
       print(f"{init:9s} inertia={model.inertia_:.0f}")

**How to choose.** ``kmeans++`` (perhaps with ``n_init=10``) as the default;
``greedy_kmeans++`` when one run must be good; ``ward``, ``diana`` or
``kaufman`` for a deterministic, high-quality start on up to a few thousand
objects (``kaufman`` with any distance); ``pca``, ``gmeans`` or ``var_part``
for a cheap deterministic start and for the divisive phase;
``anomalous_pattern`` when cluster sizes and spreads differ a lot; ``kkz``
only on normalized data without outliers.


Assign objects
--------------

``assignment`` (default ``"hard"``) decides which objects a representative
"owns" during refinement. :math:`d_{ij}` is the distance of object :math:`i`
to representative :math:`j`.

``"hard"`` (k-means)
   Every object goes to its nearest representative.

``"fuzzy"`` (fuzzy c-means; Bezdek, 1981)
   Every object belongs to every cluster with a membership

   .. math::

      u_{ij} = \left[\sum_l \left(\frac{d_{ij}}{d_{il}}\right)^{2/(m-1)}\right]^{-1},
      \qquad
      c_j = \frac{\sum_i u_{ij}^m x_i}{\sum_i u_{ij}^m},

   with fuzzifier :math:`m` = ``fuzzifier`` (default 2; searched 1.5, 2, 3).
   Objects between clusters pull on several representatives, which gives
   smoother, more stable centres and a measure of ambiguity
   (``membership_``, rows sum to 1). As :math:`m \to 1` the result approaches
   k-means; large :math:`m` pulls all representatives towards the overall
   mean. Requires ``update="mean"`` or ``"spherical"``. ``labels_`` and
   ``predict`` give the nearest representative.

``"trimmed"`` (trimmed k-means; Cuesta-Albertos, Gordaliza & Matran, 1997)
   As ``"hard"``, but the :math:`\lfloor \alpha n \rfloor` objects farthest
   from their representative (:math:`\alpha` = ``trim_fraction``, default
   0.05; searched 0.01, 0.05, 0.1) get the label -1 and do not influence the
   representatives. Robust to outliers, and it flags them for you.
   ``trim_radius_`` is the largest distance of an assigned object, and
   ``predict`` returns -1 for new objects beyond it. Choose
   :math:`\alpha` close to the expected share of outliers: too small leaves
   outliers in, too large trims the edges of real clusters.

``"balanced"`` (Malinen & Franti, 2014)
   A minimum-total-distance assignment in which no cluster gets more than
   :math:`\lceil n/k \rceil` objects, solved exactly as a linear assignment
   problem for up to 2000 objects and greedily (closest pairs first) above.
   For applications that need equal group sizes (work loads, balanced
   panels); it splits natural clusters of unequal size. The exact solver is
   cubic in the number of objects.

``"entropy"`` (maximum entropy / deterministic annealing; Rose, Gurewitz & Fox, 1990)
   Soft memberships that maximise the entropy of the assignment at a given
   expected distortion,

   .. math::

      u_{ij} = \frac{\exp(-d_{ij}^2/T)}{\sum_l \exp(-d_{il}^2/T)},
      \qquad
      c_j = \frac{\sum_i u_{ij} x_i}{\sum_i u_{ij}},

   at temperature :math:`T` = ``temperature``. The default (None) is
   data-scaled: at the start of each refinement :math:`T` is the mean squared
   distance of the objects to their nearest representative divided by the
   number of features, roughly the per-feature variance within the clusters.
   :math:`T \to 0` gives k-means; large :math:`T` pulls the representatives
   together (in deterministic annealing they all coincide above a critical
   temperature). Unlike fuzzy c-means, the memberships fall off exponentially
   with the squared distance, so far objects have practically no influence.
   The temperature used is ``temperature_``; ``membership_``, ``labels_`` and
   ``predict`` are as for ``"fuzzy"``. Requires ``update="mean"`` or
   ``"spherical"``. Only a fixed temperature is implemented: the annealing
   schedule of Rose (1998), which lowers :math:`T` step by step to escape
   poor local optima, is not.

``"noise_cluster"`` (Dave, 1991)
   A virtual extra "noise" prototype lies at the same distance :math:`\delta`
   from every object. An object goes to its nearest representative unless the
   noise prototype is closer (:math:`\min_j d_{ij} > \delta`); then it gets
   the label -1 and does not move any representative. :math:`\delta` is
   ``noise_distance`` if given; by default it is ``noise_factor`` (default 3;
   searched 2, 3, 5) times the mean distance of the non-noise objects to
   their nearest representative, recomputed at every assignment by a short
   fixed-point iteration (similar to the outlier rule of KMOR, Gan & Ng,
   2017). Dave scales :math:`\delta^2` by the mean squared distance to *all*
   representatives instead; that depends on how far apart the clusters are,
   so the nearest-representative scale is used here. Unlike ``"trimmed"``,
   the number of flagged objects is not fixed: on compact clusters without
   far objects nothing or only an occasional far-tail object is flagged, and
   every far object is, however many there are.
   ``noise_distance_`` is the final :math:`\delta`; ``predict`` returns -1
   for new objects farther than it from every representative. If a too small
   ``noise_distance`` would make every object noise, the plain nearest
   representative assignment is used. As with trimmed k-means, a seed placed
   on an outlier makes it a cluster of its own, so use several runs
   (``n_init``); ``inertia_`` ignores noise, so the best run is the one that
   sets the outliers aside.

A callable ``f(D) -> labels`` on the ``(n_samples, n_clusters)`` distance
matrix (-1 for unassigned objects) can be passed as well. The divisive and
merge phases always work with hard assignments; the configured assignment is
applied again to the final representatives.

.. figure:: ../_static/figures/clustering/assignments.png
   :alt: Four scatter plots of the same data with outliers: hard assignment,
         fuzzy assignment with ambiguous points faded, trimmed assignment with
         outliers marked by crosses, and balanced assignment with four equal
         clusters.
   :width: 95%

   Four clusters of unequal size plus 20 uniform outliers. ``fuzzy``: faded
   points have no dominant membership. ``trimmed``: the 5 % farthest objects
   (crosses) are left out, and mostly they are the outliers. ``balanced``:
   all clusters have 105 objects, so the large cluster is cut into pieces.

.. figure:: ../_static/figures/clustering/noise_cluster.png
   :alt: Three scatter plots of three clusters surrounded by twelve far
         outliers: hard assignment labels every object, trimmed assignment
         labels fifteen objects -1 including three edge points of the
         clusters, the noise cluster labels exactly the twelve outliers -1 and
         shows dashed circles of radius delta around the representatives.
   :width: 95%

   Three clusters and 12 far outliers (``initialization="forgy"``,
   ``n_init=10``). ``trimmed`` removes a fixed 5 % (15 objects), so it also
   cuts three edge points of real clusters. ``noise_cluster`` flags objects
   farther than :math:`\delta` (dashed circles) from every representative:
   exactly the 12 outliers.

.. code-block:: python

   from sklearn.datasets import make_blobs
   from pywhibo import WhiBoClustering

   X, _ = make_blobs(n_samples=400, centers=4, random_state=5)

   fuzzy = WhiBoClustering(n_clusters=4, assignment="fuzzy", fuzzifier=2.0,
                           random_state=0).fit(X)
   print(fuzzy.membership_[:3].round(2))

   trimmed = WhiBoClustering(n_clusters=4, assignment="trimmed", trim_fraction=0.05,
                             random_state=0).fit(X)
   print((trimmed.labels_ == -1).sum(), round(trimmed.trim_radius_, 2))
   print(trimmed.predict([[100.0, 100.0]]))        # far away: -1

   noise = WhiBoClustering(n_clusters=4, assignment="noise_cluster", n_init=10,
                           random_state=0).fit(X)
   print((noise.labels_ == -1).sum(), round(noise.noise_distance_, 2))
   print(noise.predict([[100.0, 100.0]]))          # far away: -1

   soft = WhiBoClustering(n_clusters=4, assignment="entropy", random_state=0).fit(X)
   print(round(soft.temperature_, 3), soft.membership_[:3].round(2))


Update representatives
----------------------

``update`` (default ``"mean"``) computes a representative from the objects
of its cluster. The batch updates below are applied coordinate-wise unless
stated otherwise.

.. list-table::
   :header-rows: 1
   :widths: 20 38 42

   * - Component
     - Representative
     - Gain / pitfall
   * - ``"mean"`` (Lloyd, 1982)
     - Arithmetic mean
     - Optimal for squared Euclidean distance; pulled by outliers
   * - ``"median"`` (k-medians)
     - Coordinate-wise median
     - Optimal for Manhattan distance; robust
   * - ``"medoid"`` (Kaufman & Rousseeuw, 1990)
     - The member with the smallest total distance to the other members
     - Works with any distance and categorical data; the representative is a
       real object; :math:`O(m^2)` distances per cluster of :math:`m` objects
   * - ``"geometric_median"`` (Weiszfeld; Vardi & Zhang, 2000)
     - Point minimising the sum of Euclidean distances, by Weiszfeld
       iterations
     - Optimal for Euclidean distance; robust, rotation-invariant
   * - ``"lp_center"`` (de Amorim & Mirkin, 2012)
     - Per feature, the minimiser of :math:`\sum_i \lvert x_i - c\rvert^p`,
       :math:`p` = ``minkowski_p``
     - Optimal for ``distance="minkowski"`` with the same :math:`p`; the mean
       for :math:`p=2`, the median for :math:`p=1`, more robust as :math:`p`
       decreases
   * - ``"trimmed_mean"``
     - Mean without the 10 % lowest and highest values
     - Robust compromise between mean and median
   * - ``"trimean"``
     - :math:`(Q_1 + 2 Q_2 + Q_3)/4`
     - Robust
   * - ``"midhinge"``
     - :math:`(Q_1 + Q_3)/2`
     - Robust
   * - ``"midrange"``
     - :math:`(\min + \max)/2`
     - Extremely sensitive to outliers
   * - ``"quadratic_mean"``
     - :math:`\sqrt{\overline{x^2}}`
     - Ignores signs; for non-negative data
   * - ``"geometric_mean"``, ``"harmonic_mean"``
     - Geometric / harmonic mean
     - Strictly positive data only (``ValueError`` otherwise); for ratio
       data, for example after ``normalization="softmax"``
   * - ``"spherical"`` (Dhillon & Modha, 2001)
     - Mean projected on the unit sphere
     - With ``distance="cosine"``: spherical k-means for text and profiles
   * - ``"online"`` (MacQueen, 1967)
     - Sequential mean: :math:`c_j \leftarrow c_j + (x - c_j)/n_j` after
       every object, objects in random order
     - Representatives react immediately; can escape some poor starts; slow
       in pure Python (use the numba engine)
   * - ``"minibatch"`` (Sculley, 2010)
     - Random batches of ``batch_size`` objects; :math:`c_j \leftarrow
       (1-\eta)c_j + \eta\,\bar x_{\text{batch},j}` with a per-representative
       rate :math:`\eta`
     - Cheap steps on large data, but the learning rate decays as
       :math:`1/n_j`, so representatives creep towards their optimum and
       usually all ``max_iter`` epochs are run; the objective is worse than
       batch k-means unless enough epochs are allowed. ``max_iter`` trades
       time for quality

A callable ``f(members, metric) -> representative`` is accepted as well.

**Minkowski centre.** With ``distance="minkowski"`` none of the other updates
minimises the objective :math:`\sum_i \lVert x_i - c\rVert_p^p` for
:math:`p \ne 1, 2`. The objective separates over features, so
``"lp_center"`` finds each coordinate independently: for :math:`p \ge 1` the
1-D function is convex and is minimised by a bounded Brent search between the
smallest and largest member value (the mean and median are used directly for
:math:`p = 2` and :math:`p = 1`); for :math:`p < 1` it is concave between
consecutive member values, so the best member value is taken. This is the
centre of Minkowski k-means (de Amorim & Mirkin, 2012), without their feature
weights. It costs one 1-D search per feature and cluster in every iteration.

.. figure:: ../_static/figures/clustering/updates.png
   :alt: One cluster with six outliers and the representative of seven update
         components; the mean and especially the midrange are pulled towards
         the outliers, the robust updates stay in the bulk.
   :width: 95%

   The representative of one cluster with 6 outliers (of 66 objects). The
   mean is pulled towards the outliers and the midrange lies between the
   groups; the median, medoid, trimmed mean, trimean and geometric median stay
   in the bulk of the cluster.

.. code-block:: python

   from sklearn.datasets import make_blobs
   from pywhibo import WhiBoClustering

   X, _ = make_blobs(n_samples=600, centers=4, random_state=0)
   for distance, update in [("squared_euclidean", "mean"), ("manhattan", "median"),
                            ("euclidean", "geometric_median"), ("euclidean", "medoid"),
                            ("euclidean", "online"), ("euclidean", "minibatch")]:
       model = WhiBoClustering(n_clusters=4, distance=distance, update=update,
                               random_state=0).fit(X)
       print(f"{distance:17s} {update:16s} iterations={model.n_iter_}")

Handle empty clusters
~~~~~~~~~~~~~~~~~~~~~

A representative can lose all its objects during batch refinement (most often
after ``"random"`` initialization). ``empty_cluster`` decides what happens:

``"keep"`` (default)
   The representative stays where it is and may win objects back later; if it
   is still empty at the end of ``fit`` it is dropped, so ``n_clusters_`` can
   be smaller than ``n_clusters``.

``"farthest"`` (as in scikit-learn's KMeans; Hartigan, 1975)
   The representative jumps to the object farthest from its own
   representative. Keeps the requested number of clusters and often lowers
   the objective, at the risk of creating a cluster around an outlier.

``"drop"`` (ISODATA)
   The representative is removed immediately; the number of clusters shrinks.


Weight features
---------------

``feature_weighting`` (default None) learns how much every feature counts,
together with the representatives. The refinement then alternates three
steps: assign the objects, update the representatives, and update the
weights from the within-cluster dispersions

.. math::

   D_{kj} = \sum_{i \in C_k} |x_{ij} - c_{kj}|^p ,

the spread of feature :math:`j` in cluster :math:`k`. A feature on which the
clusters are tight gets a large weight; a feature that only adds noise gets
almost none. The cost of object :math:`x` for cluster :math:`k` becomes
:math:`\sum_j w_{kj}^\beta |x_j - c_{kj}|^p` (its :math:`p`-th root for root
distances), with :math:`p = 2` for ``"euclidean"`` and
``"squared_euclidean"``, :math:`p = 1` for ``"manhattan"`` and
:math:`p` = ``minkowski_p`` for ``"minkowski"``; other distances are refused.

``"wkmeans"`` (Huang, Ng, Rong & Li, 2005)
   One weight per feature, shared by all clusters, with exponent
   :math:`\beta` = ``weight_exponent`` (> 1; default 2; searched 1.5, 2, 3).
   Minimising the cost under :math:`\sum_j w_j = 1` gives

   .. math::

      w_j = 1 \Big/ \sum_t \left(\frac{D_j}{D_t}\right)^{1/(\beta - 1)},
      \qquad D_j = \sum_k D_{kj}.

``"ewkm"`` (Jing, Ng & Huang, 2007)
   One weight per feature **and cluster** (subspace clustering: each cluster
   lives in its own subspace), from an entropy-regularised cost:
   :math:`w_{kj} = \mathrm{softmax}_j(-\bar D_{kj} / \gamma)`, where
   :math:`\bar D_{kj}` is the dispersion averaged over the cluster and
   :math:`\gamma` = ``weight_entropy`` (default 0.1; searched 0.05, 0.1, 0.3,
   1). :math:`\gamma` is on the scale of a within-cluster variance: with
   z-normalized data, 0.05-0.3 works well; large values spread the weight
   evenly and switch the weighting off.

``"minkowski_weighted"`` (MWK-means; de Amorim & Mirkin, 2012)
   Weights per feature and cluster with the Minkowski exponent as weight
   exponent, cost :math:`\sum_j w_{kj}^p |x_j - c_{kj}|^p` and
   :math:`w_{kj} = 1 / \sum_t (D_{kj}/D_{kt})^{1/(p-1)}`. Use it with
   ``update="lp_center"`` (the Minkowski centre) and ``p > 1``.

.. figure:: ../_static/figures/clustering/feature_weighting.png
   :alt: Bar charts of the feature weights of three clusters for no weighting,
         wkmeans, ewkm and minkowski_weighted; the weighted methods put
         almost all weight on the two informative features.
   :width: 100%

   Three clusters in two features :math:`x_1, x_2`, hidden among four wide
   noise features :math:`n_1, \dots, n_4` (z-normalized). Unweighted k-means
   splits along the noise (ARI 0.50); every weighting finds the clusters and
   puts almost all the weight on the informative features.

.. code-block:: python

   model = WhiBoClustering(n_clusters=3, normalization="z",
                           feature_weighting="wkmeans").fit(X)
   model.feature_weights_          # (n_clusters_, n_features); rows sum to 1

``feature_weights_`` is also a result in itself: it says which features
define each cluster. The evaluations, initializations and split decisions
still compare objects with the unweighted ``distance``.


Model cluster shape
-------------------

The distances above give every cluster the same, round shape. ``cluster_shape``
(default None) gives each cluster :math:`k` its own covariance matrix
:math:`S_k` and proportion :math:`\pi_k`, re-estimated from its objects in
every refinement step (``reg_covar``, default :math:`10^{-6}`, is added to the
diagonal). The cost of object :math:`x` is the classification likelihood

.. math::

   c_k(x) = (x - c_k)^\top S_k^{-1} (x - c_k) + \log\det S_k - 2\log\pi_k ,

twice the negative log density of a Gaussian, up to a constant. The shapes
are those of scikit-learn's ``GaussianMixture``: ``"spherical"``
(:math:`S_k = s_k^2 I`), ``"diagonal"``, ``"full"`` and ``"tied"`` (one full
matrix for all clusters). With the ``"hard"`` assignment the algorithm is
**classification EM** (CEM; Celeux & Govaert, 1992): every object goes to the
cluster with the smallest cost. With ``assignment="gaussian"`` it is **EM for
a Gaussian mixture** (Dempster, Laird & Rubin, 1977): soft posterior
memberships :math:`\propto \pi_k\, \mathcal N(x \mid c_k, S_k)`,
membership-weighted means and covariances. ``log_likelihood_`` gives the
log-likelihood, and runs are compared by it. ``assignment="gaussian"``
without a shape uses full covariances.

``"gustafson_kessel"`` (Gustafson & Kessel, 1979) normalizes every
covariance matrix to determinant 1: clusters may differ in shape and
orientation, but not in volume, and the cost is a positive Mahalanobis-type
distance. It is therefore the shape for ``assignment="fuzzy"`` (the
Gustafson-Kessel algorithm); the likelihood shapes refuse the fuzzy and
entropy assignments, whose formulas need positive distances.

.. figure:: ../_static/figures/clustering/cluster_shapes.png
   :alt: Four scatter plots of three elongated clusters: k-means splits them
         wrongly, while CEM, EM and Gustafson-Kessel recover them, with
         ellipses showing the fitted covariances.
   :width: 100%

   Three elongated clusters. k-means cuts across them; full covariances,
   hard (CEM) or soft (EM), and fuzzy Gustafson-Kessel recover them.
   Ellipses: two standard deviations of the fitted covariances; faint points:
   low maximal membership.

.. code-block:: python

   gmm = WhiBoClustering(n_clusters=3, assignment="gaussian", cluster_shape="full").fit(X)
   gmm.predict_proba(X[:5])        # posterior memberships
   gmm.covariances_, gmm.weights_, gmm.log_likelihood_

   gk = WhiBoClustering(n_clusters=3, assignment="fuzzy",
                        cluster_shape="gustafson_kessel").fit(X)

Started at the same solution, EM here and scikit-learn's ``GaussianMixture``
stay at the same fixed point for all four covariance types (the tests of the
package). ``cluster_shape`` needs ``distance="euclidean"`` (or
``"squared_euclidean"``) and ``update="mean"``, and cannot be combined with
``feature_weighting``. ``transform`` returns the costs, which can be
negative for the likelihood shapes. ``predict_proba`` is available for every
soft assignment (``"fuzzy"``, ``"entropy"``, ``"gaussian"``).


Choose representation space
---------------------------

Representative-based clustering finds convex clusters: the boundary between
two representatives is a hyperplane (for the Euclidean distance).
``representation`` (default None) first maps the normalized objects into
another space and clusters there; every other component then works in that
space, and ``cluster_centers_`` are points of it.

``"kernel"`` (kernel k-means; Scholkopf, Smola & Muller, 1998)
   The feature space of a kernel :math:`K(x, z) = \langle \varphi(x),
   \varphi(z) \rangle`, through the Nystroem map with up to ``n_landmarks``
   (default 300) landmarks. With the Euclidean distance and mean
   representatives, the assignment step uses

   .. math::

      \|\varphi(x) - \mu_k\|^2 = K(x, x) - \frac{2}{|C_k|} \sum_{j \in C_k} K(x, x_j)
      + \frac{1}{|C_k|^2} \sum_{j, l \in C_k} K(x_j, x_l),

   kernel k-means. It is exact when every object is a landmark (at most
   ``n_landmarks`` objects) and approximate kernel k-means (Chitta, Jin,
   Havens & Jain, 2011) beyond. ``kernel`` is any scikit-learn pairwise
   kernel (``"rbf"`` by default; ``"laplacian"``, ``"polynomial"``, ...)
   and ``kernel_gamma`` its width (None: :math:`1/(d \cdot \mathrm{var}(X))`;
   searched None, 0.1, 1, 10). ``kernel="linear"`` gives k-means again.

``"spectral"`` (Ng, Jordan & Weiss, 2002)
   The leading eigenvectors of the normalized affinity
   :math:`D^{-1/2} A D^{-1/2}` (:math:`A`: the symmetrised
   ``n_neighbors``-nearest-neighbour graph with ``affinity="nearest_neighbors"``,
   the default, or the RBF kernel with ``affinity="rbf"``; :math:`D`: the
   degrees), one per cluster (``max_clusters`` or ``n_clusters``), with
   every row scaled to unit length. Objects that are connected through
   chains of neighbours end up close together, whatever the shape of their
   cluster. New objects are embedded by the Nystroem extension of the
   eigenvectors (Bengio et al., 2004),
   :math:`u_j(x) = \lambda_j^{-1} \sum_i A(x, x_i)\, u_j(x_i) / \sqrt{d_x d_i}`,
   so ``predict`` works (and reproduces ``labels_`` on the training data).

.. figure:: ../_static/figures/clustering/representations.png
   :alt: Two rows of scatter plots, moons and concentric circles, clustered by
         k-means, kernel k-means and spectral clustering.
   :width: 90%

   k-means cuts both data sets with a straight line. Kernel k-means
   separates the circles but not the moons, whose clusters are not compact
   even in the kernel's feature space. The spectral embedding separates
   both.

.. code-block:: python

   from sklearn.datasets import make_moons
   from pywhibo import WhiBoClustering

   X, _ = make_moons(400, noise=0.06, random_state=0)
   spectral = WhiBoClustering(n_clusters=2, representation="spectral").fit(X)
   kernel = WhiBoClustering(n_clusters=2, representation="kernel", kernel_gamma=5.0,
                            n_init=10).fit(X)

Both need numerical features. The spectral embedding builds an
:math:`n \times n` affinity matrix, so it is meant for a few thousand objects.


Apply constraints
-----------------

Often a little is known in advance: some objects belong together, some
certainly do not, or a few objects carry a label. ``constraints`` (default
None; not searched) uses such background knowledge, given to ``fit``:

.. code-block:: python

   model.fit(X, must_link=[[0, 5], [3, 9]], cannot_link=[[0, 3]])
   model.fit(X, y_partial)     # -1 for unlabelled objects

``must_link`` and ``cannot_link`` are pairs of object indices. Partial labels
``y`` (``-1`` or NaN for unlabelled objects) add a must-link between objects
with the same label and a cannot-link between objects with different labels.
Must-links are transitive, so must-linked objects form groups that are
always assigned together, by the sum of their costs.

``"cop"`` (COP-k-means; Wagstaff, Cardie, Rogers & Schroedl, 2001)
   Hard constraints: a group goes to the cheapest cluster that holds none of
   its cannot-link partners. Groups are visited breadth-first over the
   cannot-link graph, which avoids most dead ends of the greedy assignment;
   when no cluster is feasible, the one with the fewest violations is used
   (the original algorithm stops instead).

``"pck"`` (PCK-means; Basu, Banerjee & Mooney, 2004)
   Soft constraints: a group goes to the cluster that minimises its cost plus
   ``constraint_weight`` (default 1; searched 0.5, 1, 2) times the mean
   object-to-representative distance per violated cannot-link. Noisy or
   contradictory constraints can be overruled by the data.

``"seeded"`` (Seeded-KMeans; Basu, Banerjee & Mooney, 2002)
   The labelled objects of each class give one representative (the
   ``update`` of their objects); the remaining ``n_clusters`` minus the
   number of classes come from ``initialization``. The labels are not
   enforced afterwards, so the clustering can correct wrong labels.

``"seed_constrained"`` (Constrained-KMeans; Basu et al., 2002)
   As ``"seeded"``, and the labelled objects stay in their class's cluster.

.. figure:: ../_static/figures/clustering/constraints.png
   :alt: Three scatter plots of four blobs at the corners of a rectangle:
         k-means groups left against right, while constraints and seeds give
         the intended top against bottom grouping.
   :width: 100%

   Four blobs; the intended grouping is top against bottom, but k-means
   prefers left against right (lower within-cluster sum of squares). 100
   random pairwise constraints (green: must-link, dashed orange:
   cannot-link; 25 of each drawn), or 20 labelled objects (circled), select
   the intended grouping.

``n_violations_`` counts the violated constraints of the final partition, and
``classes_`` the classes of the partial labels (with seeds, cluster ``i`` was
seeded by ``classes_[i]``). Constraints replace the assignment, so they need
``assignment="hard"`` and a batch update, and they do not combine with
division or merging. ``y`` is ignored when ``constraints`` is None, as for
any scikit-learn clusterer. ``predict`` assigns new objects to the nearest
representative; constraints only concern the training data.


Divide clusters
---------------

Setting ``max_clusters`` (greater than ``n_clusters``) turns the partitional
algorithm into a *divisive* one: ``n_clusters`` becomes the starting (minimum)
number of clusters and the algorithm decides itself how many clusters to
use, up to ``max_clusters``. Four sub-problems control this phase.

**Choose cluster to split** (``cluster_selection``).

* ``"all"`` (default): every cluster is split tentatively and the best
  accepted split is kept. The most thorough choice; each step costs one split
  and refinement per cluster.
* ``"largest_sse"`` (bisecting k-means; Steinbach, Karypis & Kumar, 2000):
  clusters are tried in order of decreasing sum of squared distances to their
  representative, and the first accepted split is taken.
* ``"largest_size"``: largest clusters first.
* ``"largest_diameter"`` (DIANA): clusters with the largest distance between
  two members first (computed on at most 2000 members).

The ordered selections are much cheaper than ``"all"`` but can make a
different (worse) split when the largest cluster is not the one that should
be split.

**Split** (``initialization`` with two representatives, then refinement with
hard assignment on the cluster's objects) and **refine after a split**
(``refinement``):

* ``"local"`` (default): only the two children are refined, on their parent's
  objects; the rest of the partition is unchanged. Cheap and hierarchical:
  every cluster is a union of final clusters.
* ``"global"``: after the split, all representatives are refined on all the
  data. Objects can move between any clusters, which repairs earlier poor
  splits and usually gives a lower objective, at the cost of a full
  refinement per tentative split.

**Decide on a split** (``split_decision``).

``"global"`` (default)
   Accept the split if ``evaluation`` of the *whole* partition improves
   (``evaluation=None`` means ``"bic"`` here). Division stops when no split
   improves the evaluation, so the evaluation measure decides the number of
   clusters (see :ref:`cluster-evaluation`).

``"xmeans_bic"`` (X-means; Pelleg & Moore, 2000)
   A local test: the split is accepted if the BIC of the two children,
   computed on the parent's objects, is higher than the BIC of the parent
   alone. Among accepted splits, the one with the largest BIC gain is
   chosen.

``"gmeans"`` (G-means; Hamerly & Elkan, 2003)
   A local test of Gaussianity: the parent's objects are projected on the
   axis joining the two children, and the split is accepted if the
   Anderson-Darling test rejects normality of the projection at level
   ``gmeans_alpha`` (default :math:`10^{-4}`; searched :math:`10^{-4}`,
   :math:`10^{-3}`, :math:`10^{-2}`). The corrected statistic
   :math:`A^{*2} = A^2(1 + 4/n - 25/n^2)` and the p-value approximation of
   D'Agostino & Stephens (1986) are used; clusters with fewer than 8 objects
   are never split. Finds Gaussian clusters of any size and orientation; a
   smaller ``gmeans_alpha`` gives fewer clusters.

The next three are classic "stopping rules" of hierarchical clustering;
Milligan & Cooper (1985) compared 30 such rules, and Duda-Hart, Beale and the
pseudo :math:`t^2` were among the better ones. Each tests one split
locally, from :math:`J_e(1)`, the sum of squared Euclidean distances of the
parent's :math:`n` objects to their mean, and :math:`J_e(2)`, the same sum
within the two children around their own means; :math:`p` is the number of
features. They use Euclidean geometry whatever the configured distance.

``"duda_hart"`` (Duda & Hart, 1973)
   Accept the split if

   .. math::

      \frac{J_e(2)}{J_e(1)} < 1 - \frac{2}{\pi p}
        - z \sqrt{\frac{2\,(1 - 8/(\pi^2 p))}{n p}},

   the critical value of a normal approximation under the hypothesis that the
   parent is one Gaussian cluster. ``split_alpha=None`` (default) uses
   :math:`z = 3.20`, the standard score that worked best in Milligan & Cooper
   (1985) and the default of NbClust (Charrad et al., 2014); a value sets
   :math:`z = \Phi^{-1}(1 - \alpha)` (searched None, :math:`10^{-3}`,
   :math:`10^{-2}`). Among accepted splits, the one with the largest
   standardized statistic wins.

``"pseudo_t2"`` (Duda & Hart, 1973)
   The pseudo :math:`t^2 = (J_e(1) - J_e(2)) / (J_e(2)/(n - 2))`, accepted
   when it exceeds :math:`(1 - \text{crit})/\text{crit}\,(n - 2)`, where
   crit is the Duda-Hart critical value above (as in NbClust). This is an
   algebraic rewriting of the Duda-Hart rule, so the accept/reject decision is
   the same; only the priority that ranks candidate splits (with
   ``cluster_selection="all"``) differs: :math:`t^2` grows with :math:`n`, so
   it favours splitting large clusters.

``"beale"`` (Beale, 1969)
   Beale's F-type statistic

   .. math::

      F = \frac{(J_e(1) - J_e(2)) / J_e(2)}{\frac{n-1}{n-2}\, 2^{2/p} - 1},

   compared with an F distribution with :math:`p` and :math:`(n - 2)p`
   degrees of freedom; the split is accepted if the p-value is below
   ``split_alpha`` (default None = 0.1, the default of NbClust; searched
   None, 0.01, 0.05). The F reference ignores that the split was optimised,
   which makes the test conservative: it accepts only splits into clearly
   separated halves (in two dimensions roughly :math:`J_e(2)/J_e(1) < 0.3`).
   In a top-down division of data with many moderately separated clusters,
   the first split of all the data often fails, and division stops early.

A callable ``f(X_cluster, parent_center, child_centers, child_labels,
metric) -> (accept, priority)`` can be passed as well.

.. figure:: ../_static/figures/clustering/divisive.png
   :alt: Left: six Gaussian clusters found by G-means. Right: bar chart of the
         number of clusters found by seven split decision and evaluation
         settings; most find six, global division with the silhouette stops
         at three.
   :width: 95%

   Division from 2 up to at most 12 clusters on six Gaussian clusters
   (``initialization="pca"`` for the global decisions). BIC, AIC,
   Calinski-Harabasz, the gap statistic, X-means and G-means all stop at the
   true six clusters; the silhouette stops at three, because from three
   clusters on no single further split raises it.

.. code-block:: python

   from sklearn.datasets import make_blobs
   from pywhibo import WhiBoClustering

   X, _ = make_blobs(n_samples=600, centers=6, cluster_std=1.0, center_box=(-10, 10),
                     random_state=7)

   xmeans = WhiBoClustering(n_clusters=2, max_clusters=12, initialization="xmeans",
                            split_decision="xmeans_bic", random_state=0).fit(X)
   bisecting = WhiBoClustering(n_clusters=2, max_clusters=12, initialization="pca",
                               cluster_selection="largest_sse", evaluation="bic",
                               random_state=0).fit(X)
   print(xmeans.n_clusters_, bisecting.n_clusters_)
   print(bisecting.evaluation_history_)          # (number of clusters, BIC) per step

   duda = WhiBoClustering(n_clusters=1, max_clusters=12, initialization="gmeans",
                          split_decision="duda_hart", random_state=0).fit(X)
   print(duda.n_clusters_)

   # Division is greedy: on this data no single split of one cluster improves the BIC.
   print(WhiBoClustering(n_clusters=1, max_clusters=12, evaluation="bic",
                         random_state=0).fit(X).n_clusters_)    # 1

.. warning::

   Division is greedy: it stops at the first step at which no split is
   accepted. In the last line above, splitting all the data into two groups
   lowers the BIC of this two-dimensional data although six clusters would
   raise it a lot, so the division never starts. Start from ``n_clusters=2``
   or more, use a local decision such as ``"gmeans"``, or compare fixed
   numbers of clusters with an evaluation measure instead.


.. _cluster-evaluation:

Evaluate clusters
-----------------

``evaluation`` (default None) scores a whole partition; higher is better
(indices where smaller is better are negated). It is used for three things:
the ``"global"`` split decision, the ``"closest"`` and ``"ward"`` merges, and the choice of
the best of the ``n_init`` runs. If it is None, division and merging use
``"bic"`` and runs are compared by ``inertia_``. Every step of division and
merging is recorded in ``evaluation_history_``.

.. list-table::
   :header-rows: 1
   :widths: 18 40 20 22

   * - Component
     - Definition (as maximised)
     - Geometry
     - Cost
   * - ``"compact"``
     - :math:`-\sum_i d(x_i, c_{l(i)})` (squared for Euclidean)
     - configured distance
     - :math:`O(nk)`
   * - ``"bic"`` (X-means)
     - :math:`\ell - \tfrac{p}{2}\log n` of a spherical Gaussian mixture,
       :math:`p = (k - 1) + kd + 1`
     - Euclidean
     - :math:`O(nd)`
   * - ``"aic"``
     - :math:`\ell - p`
     - Euclidean
     - :math:`O(nd)`
   * - ``"silhouette"`` (Rousseeuw, 1987)
     - mean of :math:`(b_i - a_i)/\max(a_i, b_i)`
     - configured distance
     - :math:`O(n^2)`
   * - ``"calinski_harabasz"``
     - :math:`\frac{B/(k-1)}{W/(n-k)}` (between / within dispersion)
     - Euclidean
     - :math:`O(nd)`
   * - ``"davies_bouldin"``
     - :math:`-\frac1k \sum_j \max_{l \ne j} \frac{s_j + s_l}{\lVert c_j - c_l\rVert}`
     - Euclidean
     - :math:`O(nd + k^2)`
   * - ``"xb"`` (Xie & Beni, 1991)
     - :math:`-\frac{\sum_i \lVert x_i - c_{l(i)}\rVert^2}{n \min_{j \ne l}\lVert c_j - c_l\rVert^2}`
     - Euclidean
     - :math:`O(nd + k^2)`
   * - ``"connectivity"`` (Handl et al., 2005)
     - :math:`-\sum_i \sum_{j=1}^{10} \frac{[\mathrm{nn}_j(i) \text{ in another cluster}]}{j}`
     - configured distance
     - 10-nearest-neighbour search
   * - ``"dunn"`` (Dunn, 1974)
     - smallest between-cluster distance / largest diameter
     - configured distance
     - :math:`O(n^2)` memory
   * - ``"pbm"`` (Pakhira et al., 2004)
     - :math:`\left(\frac{E_1}{k E_k} D_k\right)^2`
     - configured distance
     - :math:`O(nk)`
   * - ``"s_dbw"`` (Halkidi & Vazirgiannis, 2001)
     - :math:`-(\text{scattering} + \text{density between clusters})`
     - Euclidean
     - :math:`O(nk^2)`
   * - ``"gap"`` (Tibshirani et al., 2001)
     - :math:`E^*[\log W_k] - \log W_k`, expectation over
       ``gap_references`` uniform reference sets
     - Euclidean
     - ``gap_references`` k-means runs per number of clusters (cached)
   * - ``"stability"`` (Ben-Hur et al., 2002)
     - mean adjusted Rand index against k-means on 10 subsamples of 80 %
     - configured distance
     - 10 k-means runs per evaluation
   * - ``"generalized_dunn"`` (Bezdek & Pal, 1998)
     - :math:`\min_{j \ne l} \delta_3(C_j, C_l) / \max_j \Delta_3(C_j)`
     - configured distance
     - :math:`O(n^2)` memory
   * - ``"cop"`` (Gurrutxaga et al., 2010)
     - :math:`-\frac1n \sum_j \lvert C_j\rvert \frac{\overline{d}(C_j, \bar
       x_j)}{\min_{x \notin C_j} \max_{y \in C_j} d(x, y)}`
     - configured distance
     - :math:`O(n^2)` memory
   * - ``"c_index"`` (Hubert & Levin, 1976)
     - :math:`-\frac{S_w - S_{\min}}{S_{\max} - S_{\min}}`
     - configured distance
     - :math:`O(n^2)` memory, sort of all pairs
   * - ``"simplified_silhouette"``
     - mean of :math:`(b_i - a_i)/\max(a_i, b_i)` with :math:`a_i, b_i`
       distances to representatives
     - configured distance
     - :math:`O(nk)`

"Euclidean" means that the index uses Euclidean geometry whatever the
configured distance; with a non-Euclidean distance prefer an index marked
"configured distance".

The four indices added last did well in published comparisons: the C-index in
Milligan & Cooper (1985), the generalized Dunn index and COP in Arbelaitz et
al. (2013), the simplified silhouette in Vendramin, Campello & Hruschka
(2010):

* ``"generalized_dunn"``: Bezdek & Pal (1998) defined 18 variants of the Dunn
  index from six between-cluster distances :math:`\delta_1, \dots,
  \delta_6` and three cluster diameters :math:`\Delta_1, \Delta_2,
  \Delta_3`. This is the variant :math:`\delta_3/\Delta_3` (gD33 in
  clusterCrit): :math:`\delta_3(A, B)` is the average distance between the
  members of :math:`A` and :math:`B` (average linkage) and
  :math:`\Delta_3(A) = 2\, \overline{d}(x, \bar x_A)`, twice the mean
  distance of the members to their centroid. Unlike ``dunn`` (single linkage
  over complete diameter), one stray object does not decide the value.
* ``"cop"``: for every cluster, the mean distance of its members to the
  centroid (cohesion) over the distance from the cluster to the nearest
  outside object, where that distance is measured to the cluster's
  *farthest* member (separation); averaged with the cluster sizes as weights.
  Smaller is better, so it is negated.
* ``"c_index"``: with :math:`N_w` the number of within-cluster pairs,
  :math:`S_w` is the sum of their distances and :math:`S_{\min}` /
  :math:`S_{\max}` the sums of the :math:`N_w` smallest / largest distances
  among *all* pairs. It is 0 when the within-cluster pairs are the closest
  pairs; smaller is better, so it is negated.
* ``"simplified_silhouette"``: the silhouette with :math:`a_i` the distance
  to the object's own representative and :math:`b_i` the distance to the
  nearest other representative, instead of average distances to all
  members. It costs :math:`O(nk)` instead of :math:`O(n^2)` and is natural for
  representative-based clustering; it uses the representatives as they are
  (for example medoids).

All four ignore objects labelled -1 (``"trimmed"``, ``"noise_cluster"``), so
they can be applied to ``labels_`` directly. Inside ``fit`` the division,
merge and ``n_init`` comparisons always evaluate the hard
nearest-representative labels.

**What the measures prefer.** ``compact`` always improves when a cluster is
split, so a ``"global"`` division with it always runs to ``max_clusters``;
use it to compare runs with a fixed number of clusters, not to choose the
number. ``connectivity`` is penalised by every boundary between neighbours,
so it prefers few clusters. ``bic`` and ``aic`` penalise the number of
parameters and assume spherical clusters of equal variance; AIC penalises
less and tends to find more clusters. ``silhouette`` rewards well separated
clusters and, in a greedy division, often stops early; the
``calinski_harabasz``, ``davies_bouldin`` and ``xb`` ratios balance
compactness and separation. ``gap`` and ``stability`` compare with
resampled or reference data and are the most expensive. In a greedy
``"global"`` division, ratio-type indices such as ``dunn``,
``generalized_dunn``, ``cop`` and ``silhouette`` often stop at the first
step on which a split does not improve them (see the warning above); they
are most reliable for comparing fixed numbers of clusters.

.. code-block:: python

   from sklearn.datasets import make_blobs
   from pywhibo import WhiBoClustering

   X, _ = make_blobs(n_samples=600, centers=6, cluster_std=1.0, center_box=(-10, 10),
                     random_state=7)
   for evaluation in ["compact", "bic", "aic", "silhouette", "calinski_harabasz",
                      "davies_bouldin", "connectivity", "gap"]:
       model = WhiBoClustering(n_clusters=2, max_clusters=12, evaluation=evaluation,
                               random_state=0).fit(X)
       print(f"{evaluation:18s} {model.n_clusters_:2d} clusters")


Merge clusters
--------------

``merge`` (default None) runs after the division phase (or directly after the
initial refinement) and lumps representatives together, as ISODATA does
(Ball & Hall, 1965). Merged representatives are recomputed with ``update``
(the mean for the sequential updates), and the partition is refined once more
at the end.

``"closest"``
   Repeatedly merge the two closest representatives while ``evaluation`` of
   the partition improves. Starting from too many clusters, this is a
   bottom-up way to choose the number of clusters. Greedy: it stops at the
   first merge that does not improve the evaluation.

``"ward"`` (Ward, 1963)
   As ``"closest"``, but the pair merged next is the one with the smallest
   Ward cost

   .. math::

      \Delta(a, b) = \frac{n_a n_b}{n_a + n_b}\, d(c_a, c_b)^2,

   the increase of the within-cluster sum of squares when clusters :math:`a`
   and :math:`b` (with :math:`n_a`, :math:`n_b` objects) are merged, exactly
   for the Euclidean distance and mean representatives. Merging continues
   while ``evaluation`` improves. Unlike ``"closest"``, small clusters are
   merged before large ones at the same distance, so spurious small clusters
   left by the division or the initialization disappear first.

``"threshold"``
   Merge representatives closer than ``merge_threshold`` (default 1; searched
   0.5, 1, 2) times the mean distance of the objects to their
   representative. No evaluation needed; the threshold has a geometric
   meaning ("two centres closer than a typical cluster radius belong
   together"), but it must be tuned.

.. figure:: ../_static/figures/clustering/merge.png
   :alt: Four scatter plots: twelve clusters without merging, and the results
         of closest merging with BIC (six clusters), closest merging with the
         silhouette (eight clusters) and threshold merging (six clusters).
   :width: 95%

   Starting from 12 clusters on six Gaussian clusters. Closest-pair merging
   guided by BIC and threshold merging with ``merge_threshold=2`` recover the
   six clusters; guided by the silhouette, merging stops early at eight.
   (With the default ``merge_threshold=1`` nothing is merged on this data.)

.. code-block:: python

   from sklearn.datasets import make_blobs
   from pywhibo import WhiBoClustering

   X, _ = make_blobs(n_samples=600, centers=6, cluster_std=1.0, center_box=(-10, 10),
                     random_state=7)
   lumped = WhiBoClustering(n_clusters=12, merge="closest", evaluation="bic",
                            random_state=0).fit(X)
   isodata = WhiBoClustering(n_clusters=12, merge="threshold", merge_threshold=2.0,
                             random_state=0).fit(X)
   print(lumped.n_clusters_, lumped.evaluation_history_[-1], isodata.n_clusters_)

Division and merging can be combined (``max_clusters`` and ``merge``): first
split generously, then merge what should not have been split.


Interactions between components
-------------------------------

**Assignment x update.** ``assignment="fuzzy"`` and ``"entropy"`` require
``update="mean"`` or ``"spherical"`` (``ValueError`` otherwise), because their
representative is a membership-weighted mean. The sequential updates ``"online"`` and
``"minibatch"`` support only ``assignment="hard"``.

**Distance x update.** See :ref:`the pairing of distances and updates
<cluster-distance-update>`: mean with (squared) Euclidean, median with
Manhattan, geometric median with Euclidean, spherical with cosine, medoid
with anything. ``geometric_median``, ``spherical`` and the coordinate-wise
updates do not look at the configured distance.

**Data x component.** ``update="geometric_mean"`` and ``"harmonic_mean"``
and ``distance="itakura_saito"`` need strictly positive data,
``distance="jensen_shannon"`` and ``"kl_divergence"`` non-negative data; all
raise ``ValueError`` with a hint to use a normalization such as ``"softmax"``
or ``"minmax"``. Categorical features are not supported with
``update="online"``, ``"minibatch"`` or ``assignment="fuzzy"`` /
``"entropy"``; with
``categorical_distance="gower"`` the ``distance`` parameter is ignored.

**Initialization x division.** ``initialization`` also creates the two
children of every split. Deterministic splitters (``pca``, ``gmeans``) give
reproducible hierarchies; ``"gmeans"`` with ``split_decision="gmeans"`` and
``"xmeans"`` with ``"xmeans_bic"`` reproduce the published algorithms.
``random`` and ``forgy`` splits of a small cluster can fail; failed splits are
simply skipped.

**Evaluation x distance.** Several indices use Euclidean geometry regardless
of ``distance`` (see the table above). With cosine, correlation or a
categorical distance, prefer ``silhouette``, ``simplified_silhouette``,
``connectivity``, ``dunn``, ``generalized_dunn``, ``cop``, ``c_index``,
``pbm`` or ``stability``. The split decisions ``duda_hart``, ``pseudo_t2``
and ``beale`` are Euclidean too.

**Evaluation x n_init.** With an ``evaluation``, the best of the ``n_init``
runs is the one with the best evaluation, not the lowest inertia.

**Parameters without effect.** ``evaluation``, ``refinement``,
``split_decision`` and ``cluster_selection`` only matter with ``max_clusters``
(and ``evaluation`` also with ``merge="closest"`` or ``"ward"``);
``fuzzifier``, ``trim_fraction``, ``batch_size``, ``minkowski_p``,
``gmeans_alpha``, ``split_alpha``, ``temperature``, ``noise_distance``,
``noise_factor``, ``merge_threshold``, ``gap_references`` and
``categorical_gamma`` only matter with their component (``minkowski_p`` with
the ``minkowski`` distance and the ``lp_center`` update). They are silently ignored otherwise.

**Errors you may meet.**

* Unknown component names raise ``ValueError`` listing the available
  components of the sub-problem (aliases such as ``"pam"`` for ``medoid`` or
  ``"fcm"`` for ``fuzzy`` are accepted).
* ``max_clusters`` smaller than ``n_clusters``, or fewer objects than
  ``n_clusters``, raise ``ValueError``.
* Missing values are not supported (``ValueError``); impute them first.
* ``engine="numba"`` without numba installed raises ``ImportError``.


Reproducing known algorithms
----------------------------

.. list-table::
   :header-rows: 1
   :widths: 30 70

   * - Algorithm
     - Parameters
   * - k-means (Lloyd)
     - defaults (``distance="squared_euclidean"`` for the exact objective)
   * - Sequential k-means (MacQueen)
     - ``update="online"``
   * - Mini-batch k-means
     - ``update="minibatch"``, ``batch_size``
   * - k-medians
     - ``distance="manhattan"``, ``update="median"``
   * - k-medoids (alternating)
     - ``update="medoid"`` with any distance (the alternating "Voronoi
       iteration", not PAM's swap search)
   * - Spherical k-means
     - ``distance="cosine"``, ``update="spherical"``
   * - Fuzzy c-means
     - ``assignment="fuzzy"``, ``fuzzifier``
   * - Maximum-entropy clustering (fixed temperature)
     - ``assignment="entropy"``, ``temperature``
   * - Noise clustering (hard)
     - ``assignment="noise_cluster"``, ``noise_distance`` or ``noise_factor``
   * - Minkowski k-means (without feature weights)
     - ``distance="minkowski"``, ``update="lp_center"``, ``minkowski_p``
   * - Bregman hard clustering
     - ``distance="kl_divergence"`` or ``"itakura_saito"`` (mean update)
   * - k-means with iK-means seeds
     - ``initialization="anomalous_pattern"`` (fixed ``n_clusters``)
   * - Trimmed k-means
     - ``assignment="trimmed"``, ``trim_fraction``
   * - Balanced k-means
     - ``assignment="balanced"``
   * - k-prototypes / k-modes
     - categorical features with ``categorical_distance="kprototypes"`` /
       ``"matching"``
   * - Bisecting k-means
     - ``n_clusters=1`` or 2, ``max_clusters``, ``cluster_selection="largest_sse"``,
       ``evaluation`` of your choice
   * - PDDP-like division
     - ``initialization="pca"``, ``max_clusters``
   * - X-means
     - ``initialization="xmeans"``, ``split_decision="xmeans_bic"``,
       ``max_clusters``
   * - G-means
     - ``initialization="gmeans"``, ``split_decision="gmeans"``,
       ``max_clusters``
   * - ISODATA-like
     - ``empty_cluster="drop"``, ``merge="threshold"``, ``max_clusters``
   * - W-k-means
     - ``feature_weighting="wkmeans"``, ``weight_exponent``
   * - Entropy-weighted k-means (EWKM)
     - ``feature_weighting="ewkm"``, ``weight_entropy``
   * - MWK-means
     - ``feature_weighting="minkowski_weighted"``, ``distance="minkowski"``,
       ``update="lp_center"``, ``minkowski_p``
   * - Classification EM (CEM)
     - ``cluster_shape="full"`` (or another shape), hard assignment
   * - Gaussian mixture (EM)
     - ``assignment="gaussian"``, ``cluster_shape``
   * - Gustafson-Kessel
     - ``cluster_shape="gustafson_kessel"``, ``assignment="fuzzy"``
   * - COP-k-means
     - ``constraints="cop"``, ``fit(X, must_link=..., cannot_link=...)``
   * - PCK-means
     - ``constraints="pck"``, ``constraint_weight``
   * - Seeded-KMeans / Constrained-KMeans
     - ``constraints="seeded"`` / ``"seed_constrained"``, ``fit(X, y_partial)``
   * - Kernel k-means
     - ``representation="kernel"``, ``kernel``, ``kernel_gamma``
   * - Spectral clustering (Ng-Jordan-Weiss)
     - ``representation="spectral"``, ``affinity``, ``n_neighbors``

These are reconstructions from components, not bit-for-bit copies of the
original programs: for example ``xmeans_bic`` computes the BIC of a spherical
Gaussian model with the formulas of Pelleg & Moore, and ISODATA's other
heuristics (splitting by standard deviation, iteration schedules) are not
included.

The 1008 algorithms of Vukicevic et al. (2012)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

:func:`~pywhibo.cluster_component_grid` returns the component space of
Vukicevic et al. (2012): 7 initializations x 4 distances x 3 updates x 6
evaluations x 2 refinements = 1008 divisive algorithms. Set ``max_clusters``,
otherwise the evaluation and refinement components have no effect. Running
all 1008 on a data set is affordable for small data; sample from the grid or
use :class:`~pywhibo.ComponentSearchCV` otherwise.

.. code-block:: python

   import numpy as np
   from sklearn.datasets import load_iris
   from sklearn.metrics import adjusted_rand_score
   from sklearn.model_selection import ParameterGrid
   from pywhibo import WhiBoClustering, cluster_component_grid

   grid = ParameterGrid(cluster_component_grid())
   print(len(grid))                                   # 1008

   X, y = load_iris(return_X_y=True)
   rng = np.random.default_rng(0)
   for i in rng.choice(len(grid), size=5, replace=False):
       params = grid[int(i)]
       model = WhiBoClustering(n_clusters=2, max_clusters=6, normalization="z",
                               random_state=0, **params).fit(X)
       print(params, model.n_clusters_, round(adjusted_rand_score(y, model.labels_), 2))


Practical guidance
------------------

.. _cluster-data-preparation:

Data preparation
~~~~~~~~~~~~~~~~

* **Scale.** Normalize features in different units (``normalization="z"``
  or a scikit-learn transformer). Remove or down-weight features you know to
  be irrelevant: every feature counts in the distance.
* **Categorical features.** With a pandas DataFrame, columns of dtype object,
  string, category and bool are categorical automatically
  (``categorical_features="auto"``); otherwise pass indices, names or a
  boolean mask. Do not one-hot encode them for k-prototypes: the mismatch
  count is the intended distance.
* **Missing values** are not supported; impute them.
* **Outliers** pull means and spread ``minmax`` scaling. Consider
  ``assignment="noise_cluster"`` or ``"trimmed"``, a robust update
  (``median``, ``medoid``, ``geometric_median``) or
  ``normalization="robust"`` or ``"sigmoid"``.
* **Skewed features** (incomes, counts) let their long tail dominate; try
  ``normalization="yeo_johnson"``.

Speed
~~~~~

* With numba installed (``pip install pywhibo[fast]``), ``engine="auto"``
  compiles the ``"online"`` update (a per-object loop) and the ``"medoid"``
  update (without the :math:`m \times m` distance matrix) for the built-in
  Euclidean, squared Euclidean, Manhattan, Chebyshev, Canberra, cosine,
  correlation and Sorensen distances. Custom, parametrised (Minkowski,
  Mahalanobis) and categorical distances use NumPy/SciPy.
* Quadratic components: ``silhouette``, ``dunn``, ``generalized_dunn``,
  ``cop`` and ``c_index`` evaluations, the ``agnes``, ``ward``, ``diana`` and
  ``kaufman`` initializations (capped at 2000 objects),
  the ``balanced`` assignment (cubic, exact up to 2000 objects), ``medoid``
  without numba. ``gap`` and ``stability`` run many k-means.
* ``cluster_selection="all"`` with ``refinement="global"`` refines the whole
  data set once per cluster and per division step; the ordered selections
  and local refinement are much cheaper.
* ``n_init`` multiplies everything; ``"auto"`` already avoids repetitions for
  deterministic initializations.

Inspection
~~~~~~~~~~

.. code-block:: python

   from sklearn.datasets import load_iris
   from pywhibo import WhiBoClustering, describe

   X, _ = load_iris(return_X_y=True)
   model = WhiBoClustering(n_clusters=2, max_clusters=8, normalization="z",
                           initialization="gmeans", split_decision="gmeans",
                           random_state=0).fit(X)

   print(describe(model))
   print(model.n_clusters_, model.n_iter_, round(model.inertia_, 2))
   print(model.cluster_centers_.round(2))            # in the normalized space
   print(model.evaluation_history_)                  # (k, evaluation) per division step
   print(model.predict(X[:3]), model.transform(X[:3]).round(2), round(model.score(X), 2))

* :func:`~pywhibo.describe` lists the component of every sub-problem with its
  source.
* ``labels_``, ``cluster_centers_``, ``n_clusters_``, ``inertia_``,
  ``n_iter_`` and ``evaluation_history_`` describe the result;
  ``membership_`` (fuzzy, entropy), ``temperature_`` (entropy),
  ``trim_radius_`` (trimmed) and ``noise_distance_`` (noise cluster) exist
  only with their assignment.
* ``predict`` gives the nearest representative (-1 beyond ``trim_radius_``
  or ``noise_distance_``),
  ``transform`` the distances to all representatives, ``score`` the negative
  sum of distances to the nearest representative; ``fit_predict`` and
  ``fit_transform`` work as in scikit-learn.

Searching the component space
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

:class:`~pywhibo.ComponentSearchCV` also searches clustering algorithms (see
:doc:`search`). Clusterers are scored on the whole data: by the adjusted Rand
index if you pass ``y`` (known classes), otherwise by the silhouette; pass
``scoring`` to use another criterion.

.. code-block:: python

   from sklearn.datasets import make_blobs
   from pywhibo import ComponentSearchCV, WhiBoClustering

   X, y = make_blobs(n_samples=500, centers=4, random_state=0)
   space = {"initialization": ["kmeans++", "pca", "ward"],
            "distance": ["euclidean", "manhattan", "cosine"],
            "update": ["mean", "median"]}
   search = ComponentSearchCV(WhiBoClustering(n_clusters=4), search_space=space,
                              population_size=6, n_generations=3, random_state=0).fit(X)
   print(search.best_params_, round(search.best_score_, 3))   # best silhouette


References
----------

* Arthur, D., Vassilvitskii, S. (2007). k-means++: the advantages of careful
  seeding. *SODA*, pp. 1027-1035.
* Arbelaitz, O., Gurrutxaga, I., Muguerza, J., Perez, J. M., Perona, I.
  (2013). An extensive comparative study of cluster validity indices.
  *Pattern Recognition* 46(1):243-256.
* Ball, G. H., Hall, D. J. (1965). *ISODATA, a novel method of data analysis
  and pattern classification*. Stanford Research Institute.
* Banerjee, A., Merugu, S., Dhillon, I. S., Ghosh, J. (2005). Clustering with
  Bregman divergences. *Journal of Machine Learning Research* 6:1705-1749.
* Basu, S., Banerjee, A., Mooney, R. J. (2002). Semi-supervised clustering by
  seeding. *ICML*, pp. 27-34.
* Basu, S., Banerjee, A., Mooney, R. J. (2004). Active semi-supervision for
  pairwise constrained clustering. *SIAM International Conference on Data
  Mining*, pp. 333-344.
* Beale, E. M. L. (1969). Cited after Milligan & Cooper (1985), who describe
  and evaluate the statistic.
* Ben-Hur, A., Elisseeff, A., Guyon, I. (2002). A stability based method for
  discovering structure in clustered data. *Pacific Symposium on
  Biocomputing*, pp. 6-17.
* Bengio, Y., Paiement, J.-F., Vincent, P., Delalleau, O., Le Roux, N.,
  Ouimet, M. (2004). Out-of-sample extensions for LLE, Isomap, MDS,
  eigenmaps, and spectral clustering. *NIPS* 16, pp. 177-184.
* Bezdek, J. C. (1981). *Pattern Recognition with Fuzzy Objective Function
  Algorithms*. Plenum.
* Bezdek, J. C., Pal, N. R. (1998). Some new indexes of cluster validity.
  *IEEE Transactions on Systems, Man, and Cybernetics B* 28(3):301-315.
* Boley, D. (1998). Principal direction divisive partitioning. *Data Mining
  and Knowledge Discovery* 2(4):325-344.
* Calinski, T., Harabasz, J. (1974). A dendrite method for cluster analysis.
  *Communications in Statistics* 3(1):1-27.
* Celebi, M. E., Kingravi, H. A., Vela, P. A. (2013). A comparative study of
  efficient initialization methods for the k-means clustering algorithm.
  *Expert Systems with Applications* 40(1):200-210.
* Celeux, G., Govaert, G. (1992). A classification EM algorithm for
  clustering and two stochastic versions. *Computational Statistics & Data
  Analysis* 14(3):315-332.
* Charrad, M., Ghazzali, N., Boiteau, V., Niknafs, A. (2014). NbClust: an R
  package for determining the relevant number of clusters in a data set.
  *Journal of Statistical Software* 61(6).
* Chiang, M. M.-T., Mirkin, B. (2010). Intelligent choice of the number of
  clusters in K-Means clustering: an experimental study with different
  cluster spreads. *Journal of Classification* 27(1):3-40.
* Chitta, R., Jin, R., Havens, T. C., Jain, A. K. (2011). Approximate kernel
  k-means: solution to large scale kernel clustering. *KDD*, pp. 895-903.
* Cuesta-Albertos, J. A., Gordaliza, A., Matran, C. (1997). Trimmed k-means:
  an attempt to robustify quantizers. *Annals of Statistics* 25(2):553-576.
* D'Agostino, R. B., Stephens, M. A. (1986). *Goodness-of-Fit Techniques*.
  Marcel Dekker.
* Dave, R. N. (1991). Characterization and detection of noise in clustering.
  *Pattern Recognition Letters* 12(11):657-664.
* Davies, D. L., Bouldin, D. W. (1979). A cluster separation measure. *IEEE
  TPAMI* 1(2):224-227.
* de Amorim, R. C., Mirkin, B. (2012). Minkowski metric, feature weighting
  and anomalous cluster initializing in K-Means clustering. *Pattern
  Recognition* 45(3):1061-1075.
* Delibasic, B., Vukicevic, M., Jovanovic, M., Kirchner, K., Ruhland, J.,
  Suknovic, M. (2012). An architecture for component-based design of
  representative-based clustering algorithms. *Data & Knowledge Engineering*
  75:78-98.
* Dempster, A. P., Laird, N. M., Rubin, D. B. (1977). Maximum likelihood from
  incomplete data via the EM algorithm. *Journal of the Royal Statistical
  Society B* 39(1):1-38.
* Dhillon, I. S., Modha, D. S. (2001). Concept decompositions for large sparse
  text data using clustering. *Machine Learning* 42:143-175.
* Duda, R. O., Hart, P. E. (1973). *Pattern Classification and Scene
  Analysis*. Wiley.
* Dunn, J. C. (1974). Well-separated clusters and optimal fuzzy partitions.
  *Journal of Cybernetics* 4(1):95-104.
* Forgy, E. W. (1965). Cluster analysis of multivariate data. *Biometrics*
  21:768-769.
* Gan, G., Ng, M. K.-P. (2017). k-means clustering with outlier removal.
  *Pattern Recognition Letters* 90:8-14.
* Gower, J. C. (1971). A general coefficient of similarity and some of its
  properties. *Biometrics* 27(4):857-871.
* Gurrutxaga, I., Albisua, I., Arbelaitz, O., Martin, J. I., Muguerza, J.,
  Perez, J. M., Perona, I. (2010). SEP/COP: an efficient method to find the
  best partition in hierarchical clustering based on a new cluster validity
  index. *Pattern Recognition* 43(10):3364-3373.
* Gustafson, D. E., Kessel, W. C. (1979). Fuzzy clustering with a fuzzy
  covariance matrix. *IEEE Conference on Decision and Control*, pp. 761-766.
* Halkidi, M., Vazirgiannis, M. (2001). Clustering validity assessment:
  finding the optimal partitioning of a data set. *ICDM*, pp. 187-194.
* Hamerly, G., Elkan, C. (2003). Learning the k in k-means. *NIPS* 16.
* Handl, J., Knowles, J., Kell, D. B. (2005). Computational cluster
  validation in post-genomic data analysis. *Bioinformatics*
  21(15):3201-3212.
* Hartigan, J. A. (1975). *Clustering Algorithms*. Wiley.
* Huang, J. Z., Ng, M. K., Rong, H., Li, Z. (2005). Automated variable
  weighting in k-means type clustering. *IEEE Transactions on Pattern
  Analysis and Machine Intelligence* 27(5):657-668.
* Huang, Z. (1998). Extensions to the k-means algorithm for clustering large
  data sets with categorical values. *Data Mining and Knowledge Discovery*
  2:283-304.
* Hubert, L. J., Levin, J. R. (1976). A general statistical framework for
  assessing categorical clustering in free recall. *Psychological Bulletin*
  83(6):1072-1080.
* Ivanović, B. (1973). *A method of establishing a list of development
  indicators*. UNESCO, Paris.
* Ivanović, B. (1977). *Classification theory*. Institute for Industrial
  Economics, Belgrade.
* Jeremić, V., Bulajić, M., Martić, M., Radojičić, Z. (2011). A fresh approach
  to evaluating the academic ranking of world universities. *Scientometrics*
  87(3):587-596.
* Jing, L., Ng, M. K., Huang, J. Z. (2007). An entropy weighting k-means
  algorithm for subspace clustering of high-dimensional sparse data. *IEEE
  Transactions on Knowledge and Data Engineering* 19(8):1026-1041.
* Katsavounidis, I., Kuo, C.-C. J., Zhang, Z. (1994). A new initialization
  technique for generalized Lloyd iteration. *IEEE Signal Processing Letters*
  1(10).
* Kaufman, L., Rousseeuw, P. J. (1990). *Finding Groups in Data*. Wiley.
* Khan, S. S., Ahmad, A. (2004). Cluster center initialization algorithm for
  K-means clustering. *Pattern Recognition Letters* 25(11):1293-1302.
* Lloyd, S. (1982). Least squares quantization in PCM. *IEEE Transactions on
  Information Theory* 28(2):129-137.
* MacQueen, J. (1967). Some methods for classification and analysis of
  multivariate observations. *Proc. 5th Berkeley Symposium* 1:281-297.
* Malinen, M. I., Franti, P. (2014). Balanced k-means for clustering.
  *S+SSPR*, LNCS 8621:32-41.
* Milligan, G. W., Cooper, M. C. (1985). An examination of procedures for
  determining the number of clusters in a data set. *Psychometrika*
  50(2):159-179.
* Ng, A. Y., Jordan, M. I., Weiss, Y. (2002). On spectral clustering:
  analysis and an algorithm. *NIPS* 14, pp. 849-856.
* Pakhira, M. K., Bandyopadhyay, S., Maulik, U. (2004). Validity index for
  crisp and fuzzy clusters. *Pattern Recognition* 37(3):487-501.
* Pelleg, D., Moore, A. (2000). X-means: extending k-means with efficient
  estimation of the number of clusters. *ICML*, pp. 727-734.
* Rose, K. (1998). Deterministic annealing for clustering, compression,
  classification, regression, and related optimization problems.
  *Proceedings of the IEEE* 86(11):2210-2239.
* Rose, K., Gurewitz, E., Fox, G. C. (1990). Statistical mechanics and phase
  transitions in clustering. *Physical Review Letters* 65(8):945-948.
* Rousseeuw, P. J. (1987). Silhouettes: a graphical aid to the interpretation
  and validation of cluster analysis. *Journal of Computational and Applied
  Mathematics* 20:53-65.
* Rousseeuw, P. J., Croux, C. (1993). Alternatives to the median absolute
  deviation. *Journal of the American Statistical Association*
  88(424):1273-1283.
* Scholkopf, B., Smola, A., Muller, K.-R. (1998). Nonlinear component
  analysis as a kernel eigenvalue problem. *Neural Computation*
  10(5):1299-1319.
* Sculley, D. (2010). Web-scale k-means clustering. *WWW*, pp. 1177-1178.
* Steinbach, M., Karypis, G., Kumar, V. (2000). A comparison of document
  clustering techniques. *KDD Workshop on Text Mining*.
* Su, T., Dy, J. G. (2007). In search of deterministic methods for
  initializing K-means and Gaussian mixture clustering. *Intelligent Data
  Analysis* 11(4):319-338.
* Tibshirani, R., Walther, G., Hastie, T. (2001). Estimating the number of
  clusters in a data set via the gap statistic. *Journal of the Royal
  Statistical Society B* 63(2):411-423.
* Vardi, Y., Zhang, C.-H. (2000). The multivariate L1-median and associated
  data depth. *PNAS* 97(4):1423-1426.
* Vendramin, L., Campello, R. J. G. B., Hruschka, E. R. (2010). Relative
  clustering validity criteria: a comparative overview. *Statistical Analysis
  and Data Mining* 3(4):209-235.
* Vukicevic, M., Delibasic, B., Jovanovic, M., Suknovic, M., Obradovic, Z.
  (2012). A method for design of data-tailored partitioning algorithms for
  optimizing the number of clusters in microarray analysis. *IEEE CIBCB*.
* Wagstaff, K., Cardie, C., Rogers, S., Schroedl, S. (2001). Constrained
  k-means clustering with background knowledge. *ICML*, pp. 577-584.
* Ward, J. H. (1963). Hierarchical grouping to optimize an objective
  function. *Journal of the American Statistical Association* 58:236-244.
* Xie, X. L., Beni, G. (1991). A validity measure for fuzzy clustering.
  *IEEE TPAMI* 13(8):841-847.
* Yeo, I.-K., Johnson, R. A. (2000). A new family of power transformations to
  improve normality or symmetry. *Biometrika* 87(4):954-959.


.. _cluster-component-reference:

Component reference
-------------------

Generated from the catalogue (:func:`~pywhibo.catalogue`).

.. include:: ../generated/components_cluster.rst
