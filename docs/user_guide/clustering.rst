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
   handled by ``empty_cluster``.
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

Any scikit-learn transformer (for example
:class:`~sklearn.preprocessing.RobustScaler`) can be passed instead of a name.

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

A callable ``f(u, v) -> float`` can be passed as well (it is slower, since it
is evaluated pair by pair).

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
Euclidean distances, and the medoid any distance among the members. Pairing a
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

A callable ``f(X, k, rng, metric)`` returning a ``(k, n_features)`` array can
be passed too.

``n_init="auto"`` runs the whole algorithm once for the deterministic
initializations (``kkz``, ``quantile``, ``ccia``, ``pca``, ``gmeans``,
``agnes``, ``ward``, ``diana``) and for ``kmeans++``, and 10 times for
``random``, ``forgy`` and ``xmeans``. Set ``n_init`` explicitly to run
``kmeans++`` several times as well.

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
``ward`` or ``diana`` for a deterministic, high-quality start on up to a few
thousand objects; ``pca`` or ``gmeans`` for a cheap deterministic start and
for the divisive phase; ``kkz`` only on normalized data without outliers.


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
the ``"global"`` split decision, the ``"closest"`` merge, and the choice of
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

"Euclidean" means that the index uses Euclidean geometry whatever the
configured distance; with a non-Euclidean distance prefer an index marked
"configured distance".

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
resampled or reference data and are the most expensive.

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

**Assignment x update.** ``assignment="fuzzy"`` requires ``update="mean"`` or
``"spherical"`` (``ValueError`` otherwise), because the fuzzy representative
is a membership-weighted mean. The sequential updates ``"online"`` and
``"minibatch"`` support only ``assignment="hard"``.

**Distance x update.** See :ref:`the pairing of distances and updates
<cluster-distance-update>`: mean with (squared) Euclidean, median with
Manhattan, geometric median with Euclidean, spherical with cosine, medoid
with anything. ``geometric_median``, ``spherical`` and the coordinate-wise
updates do not look at the configured distance.

**Data x component.** ``update="geometric_mean"`` and ``"harmonic_mean"``
need strictly positive data and ``distance="jensen_shannon"`` non-negative
data; both raise ``ValueError`` with a hint to use a normalization such as
``"softmax"`` or ``"minmax"``. Categorical features are not supported with
``update="online"``, ``"minibatch"`` or ``assignment="fuzzy"``; with
``categorical_distance="gower"`` the ``distance`` parameter is ignored.

**Initialization x division.** ``initialization`` also creates the two
children of every split. Deterministic splitters (``pca``, ``gmeans``) give
reproducible hierarchies; ``"gmeans"`` with ``split_decision="gmeans"`` and
``"xmeans"`` with ``"xmeans_bic"`` reproduce the published algorithms.
``random`` and ``forgy`` splits of a small cluster can fail; failed splits are
simply skipped.

**Evaluation x distance.** Several indices use Euclidean geometry regardless
of ``distance`` (see the table above). With cosine, correlation or a
categorical distance, prefer ``silhouette``, ``connectivity``, ``dunn``,
``pbm`` or ``stability``.

**Evaluation x n_init.** With an ``evaluation``, the best of the ``n_init``
runs is the one with the best evaluation, not the lowest inertia.

**Parameters without effect.** ``evaluation``, ``refinement``,
``split_decision`` and ``cluster_selection`` only matter with ``max_clusters``
(and ``evaluation`` also with ``merge="closest"``); ``fuzzifier``,
``trim_fraction``, ``batch_size``, ``minkowski_p``, ``gmeans_alpha``,
``merge_threshold``, ``gap_references`` and ``categorical_gamma`` only matter
with their component. They are silently ignored otherwise.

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
  ``assignment="trimmed"``, a robust update (``median``, ``medoid``,
  ``geometric_median``) or ``normalization="sigmoid"``.

Speed
~~~~~

* With numba installed (``pip install pywhibo[fast]``), ``engine="auto"``
  compiles the ``"online"`` update (a per-object loop) and the ``"medoid"``
  update (without the :math:`m \times m` distance matrix) for the built-in
  Euclidean, squared Euclidean, Manhattan, Chebyshev, Canberra, cosine,
  correlation and Sorensen distances. Custom, parametrised (Minkowski,
  Mahalanobis) and categorical distances use NumPy/SciPy.
* Quadratic components: ``silhouette`` and ``dunn`` evaluations, the
  ``agnes``, ``ward`` and ``diana`` initializations (capped at 2000 objects),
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
  ``membership_`` (fuzzy) and ``trim_radius_`` (trimmed) exist only with
  their assignment.
* ``predict`` gives the nearest representative (-1 beyond ``trim_radius_``),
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
* Ball, G. H., Hall, D. J. (1965). *ISODATA, a novel method of data analysis
  and pattern classification*. Stanford Research Institute.
* Ben-Hur, A., Elisseeff, A., Guyon, I. (2002). A stability based method for
  discovering structure in clustered data. *Pacific Symposium on
  Biocomputing*, pp. 6-17.
* Bezdek, J. C. (1981). *Pattern Recognition with Fuzzy Objective Function
  Algorithms*. Plenum.
* Boley, D. (1998). Principal direction divisive partitioning. *Data Mining
  and Knowledge Discovery* 2(4):325-344.
* Calinski, T., Harabasz, J. (1974). A dendrite method for cluster analysis.
  *Communications in Statistics* 3(1):1-27.
* Cuesta-Albertos, J. A., Gordaliza, A., Matran, C. (1997). Trimmed k-means:
  an attempt to robustify quantizers. *Annals of Statistics* 25(2):553-576.
* D'Agostino, R. B., Stephens, M. A. (1986). *Goodness-of-Fit Techniques*.
  Marcel Dekker.
* Davies, D. L., Bouldin, D. W. (1979). A cluster separation measure. *IEEE
  TPAMI* 1(2):224-227.
* Delibasic, B., Vukicevic, M., Jovanovic, M., Kirchner, K., Ruhland, J.,
  Suknovic, M. (2012). An architecture for component-based design of
  representative-based clustering algorithms. *Data & Knowledge Engineering*
  75:78-98.
* Dhillon, I. S., Modha, D. S. (2001). Concept decompositions for large sparse
  text data using clustering. *Machine Learning* 42:143-175.
* Dunn, J. C. (1974). Well-separated clusters and optimal fuzzy partitions.
  *Journal of Cybernetics* 4(1):95-104.
* Forgy, E. W. (1965). Cluster analysis of multivariate data. *Biometrics*
  21:768-769.
* Gower, J. C. (1971). A general coefficient of similarity and some of its
  properties. *Biometrics* 27(4):857-871.
* Halkidi, M., Vazirgiannis, M. (2001). Clustering validity assessment:
  finding the optimal partitioning of a data set. *ICDM*, pp. 187-194.
* Hamerly, G., Elkan, C. (2003). Learning the k in k-means. *NIPS* 16.
* Handl, J., Knowles, J., Kell, D. B. (2005). Computational cluster
  validation in post-genomic data analysis. *Bioinformatics*
  21(15):3201-3212.
* Hartigan, J. A. (1975). *Clustering Algorithms*. Wiley.
* Huang, Z. (1998). Extensions to the k-means algorithm for clustering large
  data sets with categorical values. *Data Mining and Knowledge Discovery*
  2:283-304.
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
* Pakhira, M. K., Bandyopadhyay, S., Maulik, U. (2004). Validity index for
  crisp and fuzzy clusters. *Pattern Recognition* 37(3):487-501.
* Pelleg, D., Moore, A. (2000). X-means: extending k-means with efficient
  estimation of the number of clusters. *ICML*, pp. 727-734.
* Rousseeuw, P. J. (1987). Silhouettes: a graphical aid to the interpretation
  and validation of cluster analysis. *Journal of Computational and Applied
  Mathematics* 20:53-65.
* Sculley, D. (2010). Web-scale k-means clustering. *WWW*, pp. 1177-1178.
* Steinbach, M., Karypis, G., Kumar, V. (2000). A comparison of document
  clustering techniques. *KDD Workshop on Text Mining*.
* Tibshirani, R., Walther, G., Hastie, T. (2001). Estimating the number of
  clusters in a data set via the gap statistic. *Journal of the Royal
  Statistical Society B* 63(2):411-423.
* Vardi, Y., Zhang, C.-H. (2000). The multivariate L1-median and associated
  data depth. *PNAS* 97(4):1423-1426.
* Vukicevic, M., Delibasic, B., Jovanovic, M., Suknovic, M., Obradovic, Z.
  (2012). A method for design of data-tailored partitioning algorithms for
  optimizing the number of clusters in microarray analysis. *IEEE CIBCB*.
* Ward, J. H. (1963). Hierarchical grouping to optimize an objective
  function. *Journal of the American Statistical Association* 58:236-244.
* Xie, X. L., Beni, G. (1991). A validity measure for fuzzy clustering.
  *IEEE TPAMI* 13(8):841-847.


.. _cluster-component-reference:

Component reference
-------------------

Generated from the catalogue (:func:`~pywhibo.catalogue`).

.. include:: ../generated/components_cluster.rst
