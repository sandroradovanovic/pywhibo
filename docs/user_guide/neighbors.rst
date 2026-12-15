Nearest neighbours
==================

:class:`~pywhibo.WhiBoKNNClassifier` and :class:`~pywhibo.WhiBoKNNRegressor`
assemble the k-nearest-neighbour method from seven sub-problems: how the data
are **normalized**, how **features are weighted**, how **distance** is measured,
which training rows are kept (**prototype selection**: editing and condensing),
whether they are replaced by new points (**prototype generation**), which
prototypes vote (the **neighbourhood**) and how much each vote counts (**vote
weighting**). With the defaults the estimators reproduce scikit-learn's
:class:`~sklearn.neighbors.KNeighborsClassifier` and
:class:`~sklearn.neighbors.KNeighborsRegressor`, so every component can be
studied as one change to a familiar baseline.

.. contents:: On this page
   :local:
   :depth: 2


Overview
--------

The generic algorithm
~~~~~~~~~~~~~~~~~~~~~

.. code-block:: text

   fit(X, y):
       Z = normalize(X)                                   [normalization]
       Z = Z * feature weights learned from (Z, y)        [feature_weighting]
       build the metric on Z                              [distance, p]
       keep a subset of the rows (edit / condense)        [prototype_selection]
       replace the rows by generated prototypes           [prototype_generation]
       (adaptive neighbourhood: choose a k per prototype) [neighbourhood]

   predict(x):
       z = normalize(x) * feature weights
       find the prototypes in z's neighbourhood           [neighbourhood, n_neighbors, radius]
       weight their votes by distance or rank             [vote_weighting]
       classifier: weighted class shares; regressor: weighted mean target

All steps after normalization work in the normalized, feature-weighted space:
the distance, the editing rules, the generated prototypes, the radius and the
kernels.

The figure shows the effect of the most important parameter, the number of
neighbours: k = 1 follows every training point (low bias, high variance), large
k smooths the boundary.

.. figure:: ../_static/figures/neighbors/k_boundaries.png
   :alt: Decision boundaries of k-NN for k = 1, 5 and 15.
   :width: 90%

   Decision regions of uniform-vote k-NN on noisy two-moons data.

A minimal example
~~~~~~~~~~~~~~~~~

.. code-block:: python

   from sklearn.datasets import load_wine
   from sklearn.model_selection import cross_val_score
   from pywhibo import WhiBoKNNClassifier

   X, y = load_wine(return_X_y=True)
   plain = WhiBoKNNClassifier()                      # = KNeighborsClassifier()
   tuned = WhiBoKNNClassifier(normalization="z", n_neighbors=7, vote_weighting="optimal")
   print(cross_val_score(plain, X, y, cv=5).mean())  # 0.691
   print(cross_val_score(tuned, X, y, cv=5).mean())  # 0.950

The jump from 0.69 to 0.95 comes almost entirely from normalization: the wine
features are measured on very different scales.

Defaults: ``n_neighbors=5``, ``neighbourhood="k"``, ``normalization="none"``,
``distance="euclidean"``, ``vote_weighting="uniform"``, no feature weighting, no
prototype selection or generation. The regressor has the same parameters except
prototype selection and generation.


Normalization (``normalization``)
---------------------------------

Distances add up differences over features, so a feature measured in larger
units dominates. Normalization puts features on comparable scales. The
parameters are learnt on the training data (``normalization_params_``) and
applied to every query. The components are shared with
:class:`~pywhibo.WhiBoClustering` (Delibasic et al., 2012; Jain et al., 2005).

``none`` (default)
   Raw values; reproduces scikit-learn. Right only when all features share a
   unit and their spread reflects their importance.

``z`` (standardization)
   .. math:: z_j = \frac{x_j - \bar{x}_j}{s_j}

   Each feature gets mean 0 and standard deviation 1. *Gains*: the standard
   choice; robust to the occasional large value. *Drawbacks*: heavy-tailed
   features still produce some large ``z``.

``minmax``
   .. math:: z_j = \frac{x_j - \min_j}{\max_j - \min_j}

   Each feature in [0, 1]. *Gains*: bounded, interpretable; matches the scaling
   of ReliefF. *Drawbacks*: one outlier compresses all other values; queries
   outside the training range leave [0, 1].

``mean``
   Subtract the mean, divide by the range. Same trade-off as ``minmax``.

``l1``, ``l2``, ``linf``, ``decimal_scaling``
   Divide each feature by its L1 norm, L2 norm, maximal absolute value, or the
   power of ten above it. No centring. *Gains*: keep zeros at zero (sparse or
   ratio-scaled data). *Drawbacks*: ``l1`` and ``l2`` depend on the number of
   rows.

``sigmoid``, ``softmax``
   Squash the z-score into (-1, 1) (``tanh(z/2)``) or (0, 1) (logistic).
   *Gains*: bound the influence of outliers while keeping the order of values.
   *Drawbacks*: compress differences in the tails, where they may matter.

``non_monotonic``, ``comprehensive``
   A Gaussian of the distance to the column maximum, and ``1 - exp(-|x - min| /
   range)``. Non-linear transforms from the WhiBo clustering framework; they
   change the order or spacing of values and are mainly of interest in automated
   component search.

.. figure:: ../_static/figures/neighbors/normalization.png
   :alt: k-NN with and without z normalization on data with a rescaled feature.
   :width: 90%

   Feature 2 is measured in units 1000 times smaller. Without normalization it
   decides every distance and k-NN ignores feature 1 (horizontal bands, 0.57
   accuracy); after ``z`` normalization both features count (0.94).

**How to choose**: ``z`` by default, ``minmax`` for bounded features, ``sigmoid``
when there are outliers, ``none`` only for commensurable features. With
``distance="mahalanobis"`` linear normalizations have no effect (the
Mahalanobis distance is invariant to rescaling features).


Feature weighting (``feature_weighting``)
-----------------------------------------

After normalization every feature counts equally. Feature weighting multiplies
each (normalized) feature by a learnt relevance weight, rescaled to mean 1
(``feature_weights_``), so irrelevant features contribute less to distances.
``None`` (default) gives all features weight 1.

``mutual_information`` (filter weighting; Wettschereck, Aha & Mohri, 1997)
   Weight ``w_j`` proportional to the estimated mutual information ``I(x_j; y)``
   (scikit-learn's k-NN-based estimator, with ``mutual_info_regression`` for the
   regressor). *Gains*: cheap; works for classification and regression;
   detects non-linear relevance. *Drawbacks*: univariate, so features relevant
   only in interaction with others get low weights; the estimate is random
   (set ``random_state``).

``relief`` (ReliefF; Kononenko, 1994)
   On min-max scaled features, for up to 500 random rows the weight of a
   feature decreases by its average difference to the 10 nearest *hits* (same
   class) and increases by its prior-weighted difference to the 10 nearest
   *misses* of every other class:

   .. math::

      w_j \mathrel{-}= \overline{|x_j - h_j|}, \qquad
      w_j \mathrel{+}= \sum_{c \neq y} \frac{P(c)}{1 - P(y)}\, \overline{|x_j - m_{c,j}|}

   Negative weights are clipped to 0. *Gains*: sensitive to feature
   interactions, because hits and misses are found in the full feature space;
   the classic weighting for nearest-neighbour methods. *Drawbacks*:
   classification only (``ValueError`` in the regressor); cost grows with rows
   x rows sampled; irrelevant features in the initial distance blur the hits
   and misses when there are many of them.

**How to choose**: try weighting when there are many features of mixed
relevance. ``relief`` for classification with interactions,
``mutual_information`` for regression or very large data. Normalize first: the
weights rescale the normalized features.


Distance (``distance``)
-----------------------

The distance decides which training rows are "near". Twelve metrics are
registered; any callable ``f(u, v) -> float`` works too (computed through
:func:`scipy.spatial.distance.cdist`).

.. figure:: ../_static/figures/neighbors/unit_balls.png
   :alt: Unit balls of Manhattan, Euclidean, Minkowski p=4 and Chebyshev distances.
   :width: 90%

   Points at distance at most 1 from the origin under four Minkowski distances.

``euclidean`` (default), ``manhattan``, ``chebyshev``, ``minkowski``
   .. math:: d_p(u, v) = \Big( \sum_j |u_j - v_j|^p \Big)^{1/p}

   with ``p = 2`` (Euclidean), ``p = 1`` (Manhattan), ``p -> infinity``
   (Chebyshev, the largest difference) or any ``p`` (parameter ``p``, default 2;
   searched over 1, 1.5, 3). *Gains*: fast (scikit-learn's tree-based search).
   Manhattan is less dominated by one large difference and often better in high
   dimensions; Chebyshev cares only about the worst feature. *Drawbacks*: all
   need normalized features.

``squared_euclidean``
   Same neighbours as Euclidean, but distances are squared, which changes
   distance-based vote weights and kernel scales (and the meaning of
   ``radius``).

``mahalanobis`` (Mahalanobis, 1936)
   .. math:: d(u, v) = \sqrt{(u - v)^\top S^{+} (u - v)}

   with ``S^+`` the pseudo-inverse of the training covariance. *Gains*: accounts
   for correlated features and different scales at once; invariant to linear
   rescaling. *Drawbacks*: a full matrix-vector product per pair, so slower; the
   covariance is poorly estimated with few rows or many features; one global
   metric for all classes.

``ivanovic`` (Ivanović, 1973), ``ivanovic_squared`` (Jeremić et al., 2011)
   .. math:: d_I(u, v) = \sum_i \frac{|u_i - v_i|}{\sigma_i}
             \prod_{j<i} (1 - r_{ji \cdot 12 \ldots j-1}), \qquad
             d_{I^2}(u, v) = \sum_i \frac{(u_i - v_i)^2}{\sigma_i^2}
             \prod_{j<i} (1 - r^2_{ji \cdot 12 \ldots j-1})

   with :math:`\sigma_i` the standard deviation of feature :math:`i` and
   :math:`r_{ji \cdot 12 \ldots j-1}` the partial correlation of features
   :math:`j` and :math:`i` given features :math:`1, \ldots, j-1`, all estimated
   on the training data. Each feature counts only with the part of its
   information that the features *before it* do not already carry.
   *Gains*: correlated features are not counted twice, like Mahalanobis, but
   with a transparent per-feature weight and a fast weighted L1 / squared L2
   computation. The I2-distance also handles negative correlations, which
   the original I-distance turns into *larger* weights (:math:`1 - r > 1`).
   *Drawbacks*: the distance depends on the order in which the features
   enter, and the first feature always counts fully.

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
   5-fold cross-validated accuracy of 5-NN with the default order (Euclidean
   on z-scores in brackets): iris 0.81 (I) and 0.91 (I2) (0.96), wine 0.93
   and 0.95 (0.95), breast cancer 0.95 and 0.95 (0.97).

``canberra`` (Lance & Williams, 1966)
   .. math:: d(u, v) = \sum_j \frac{|u_j - v_j|}{|u_j| + |v_j|}

   A relative L1 distance. *Gains*: differences near zero count more; suits
   non-negative counts. *Drawbacks*: unstable when values change sign; apply it
   to raw or ``l1``/``linf``-scaled data, not to z-scores.

``cosine`` (Salton & McGill, 1983), ``correlation`` (Eisen et al., 1998)
   One minus the cosine of the angle between ``u`` and ``v`` (``correlation``:
   between the centred vectors). *Gains*: compare *profiles* and ignore their
   overall magnitude: text term vectors, gene expression profiles, spectra.
   *Drawbacks*: not meaningful for a few heterogeneous features; zero vectors
   are undefined.

``sorensen`` (Bray-Curtis; Bray & Curtis, 1957)
   .. math:: d(u, v) = \frac{\sum_j |u_j - v_j|}{\sum_j |u_j + v_j|}

   *Gains*: the ecology standard for abundance data. *Drawbacks*: for
   non-negative data only.

.. list-table:: Distances
   :header-rows: 1
   :widths: 22 20 58

   * - Distance
     - Speed
     - Use it for
   * - ``euclidean`` / ``minkowski``
     - fast
     - normalized numerical data (default)
   * - ``manhattan``
     - fast
     - many features, robustness to single large differences
   * - ``chebyshev``
     - fast
     - "all features must be close" problems
   * - ``mahalanobis``
     - slower
     - correlated features, few features relative to rows
   * - ``ivanovic`` / ``ivanovic_squared``
     - slower
     - correlated features (indicators); order set by ``ivanovic_order``
   * - ``cosine`` / ``correlation``
     - slower
     - profiles: text, expression data, spectra
   * - ``canberra`` / ``sorensen``
     - slower
     - non-negative counts and abundances

Minkowski-type distances (Euclidean, Manhattan, Chebyshev, Minkowski and squared
Euclidean) use scikit-learn's :class:`~sklearn.neighbors.NearestNeighbors`; the
others compute distance blocks with SciPy, which is slower for large data.


Prototype selection (``prototype_selection``)
---------------------------------------------

Prototype selection keeps a subset of the training rows as *prototypes*
(``prototypes_``). *Editing* removes noisy rows to smooth the decision boundary;
*condensing* removes redundant rows to make prediction faster. ``None``
(default) keeps all rows. Editing uses ``editing_neighbors`` (default 3;
searched over 3, 5, 7) leave-one-out neighbours. Classifier only.

``enn`` (Edited Nearest Neighbour; Wilson, 1972)
   Remove every row that is misclassified by the majority of its
   ``editing_neighbors`` nearest other rows. *Gains*: removes label noise and
   overlapping points, which makes 1-NN behave like a larger k and gives
   smoother boundaries. *Drawbacks*: also removes correct rows of small classes
   and narrow regions; one pass over all rows (leave-one-out search).

``renn`` (Repeated ENN; Tomek, 1976)
   Repeat ENN until no row is removed (at most 100 passes). *Gains*: cleaner
   class regions. *Drawbacks*: removes more, including minority classes.

``allknn`` (All-k-NN; Tomek, 1976)
   Remove a row if it is misclassified for *any* k from 1 to
   ``editing_neighbors``. *Gains*: the strongest editing in one pass.
   *Drawbacks*: the most aggressive.

``cnn`` (Condensed Nearest Neighbour; Hart, 1968)
   Start from one random row per class, then pass over the rows in random order
   and add every row that the current store misclassifies with 1-NN, until a
   full pass adds nothing. The result is *consistent*: 1-NN on the store
   classifies all training rows correctly. *Gains*: large reduction (often
   60-90 %) and faster prediction. *Drawbacks*: keeps noisy rows and rows near
   the boundary, so it is sensitive to noise (edit first, condense afterwards by
   chaining, or use generation); depends on ``random_state``; designed for
   1-NN.

.. figure:: ../_static/figures/neighbors/prototypes.png
   :alt: Prototypes and 1-NN decision regions for selection and generation methods.
   :width: 100%

   Prototypes (large markers) and the resulting 1-NN regions. Editing (ENN,
   AllKNN) removes the points in the overlap and smooths the boundary.
   Condensing (CNN) keeps the points near the boundary. Generation replaces 300
   rows by 10 prototypes.

**How to choose**: ``enn`` for noisy labels with small k; ``cnn`` when prediction
speed matters and the data are clean; ``allknn``/``renn`` for very noisy data,
watching minority-class recall.


Prototype generation (``prototype_generation``)
-----------------------------------------------

Prototype generation replaces the (selected) rows by ``n_prototypes`` new points
per class (default 5; searched over 1, 3, 5, 10). ``None`` (default) keeps the
rows. Classifier only.

``cluster_centres`` (prototype nearest neighbour; Hastie et al., 2009)
   Run k-means within every class and use the centres. *Gains*: a tiny model
   (``n_prototypes * n_classes`` points), very fast prediction, robust to noise,
   and prototypes that can be inspected as "typical cases" of each class.
   *Drawbacks*: centres are placed to summarise each class, not to separate the
   classes, so boundaries between close classes are poor; too few prototypes
   underfit classes with several modes.

``lvq1`` (Learning Vector Quantization; Kohonen, 1990)
   Start from the per-class k-means centres, then for 30 passes over the rows
   (in random order) move the nearest prototype ``p`` of each row ``x``:

   .. math:: p \leftarrow p \pm \eta_t (x - p)

   towards ``x`` when the labels agree and away otherwise; ``eta`` decays
   linearly from 0.3 to 0. *Gains*: prototypes move towards the class boundary,
   so the same budget gives better boundaries than ``cluster_centres``.
   *Drawbacks*: slower (a Python loop over rows and passes); nearest prototypes
   are found with the Euclidean distance whatever ``distance`` says; may be
   unstable with very noisy data.

Use ``n_neighbors=1`` with generated prototypes: with 5 prototypes per class,
k = 5 votes span several prototypes of every class.

**How to choose**: generation when the model must be small or fast, or when
"typical cases" are wanted for interpretation. ``lvq1`` for accuracy,
``cluster_centres`` for simplicity. Increase ``n_prototypes`` for multi-modal
classes.


Neighbourhood (``neighbourhood``)
---------------------------------

The neighbourhood decides which prototypes vote for a query.

``k`` (default)
   The ``n_neighbors`` nearest prototypes (default 5; searched over 1, 3, 5, 7,
   9, 15). *Gains*: predictable; every query gets the same number of votes.
   *Drawbacks*: one k for the whole space: in dense regions the neighbours are
   very close, in sparse regions they come from far away.

``radius`` (Fix & Hodges, 1951)
   Every prototype within ``radius`` (default 1.0, in the normalized space;
   searched over 0.5, 1, 2, 4) votes; a query with none inside falls back to its
   ``n_neighbors`` nearest. *Gains*: adapts the number of voters to the local
   density; in dense regions many votes average out noise. *Drawbacks*: the
   radius depends on normalization, distance and dimension; in high dimensions
   most queries have either no or very many neighbours; slower (all distances
   are computed).

``adaptive`` (locally adaptive k-NN; Wettschereck & Dietterich, 1994)
   At fit time each prototype gets its own k between 1 and ``n_neighbors``
   (searched over 5, 10, 20): the k with the smallest leave-one-out error
   (squared error for the regressor), summed over the prototype and its
   neighbours (ties go to the smaller k). A query uses the k of its nearest
   prototype (``prototype_k_``). *Gains*: small k near class boundaries and in
   sparse regions, large k in noisy homogeneous regions. *Drawbacks*: fit
   needs a leave-one-out search; with clean, separable data most prototypes get
   k = 1, so it behaves like 1-NN.

.. figure:: ../_static/figures/neighbors/neighbourhoods.png
   :alt: k neighbourhood versus radius neighbourhood in a dense and a sparse region.
   :width: 90%

   The same two queries with a k = 7 neighbourhood (left) and a radius of 0.8
   (right). The k neighbourhood is tiny in the dense cluster and wide in the
   sparse region; the radius neighbourhood has 48 voters in the dense cluster
   and 5 in the sparse region.

**How to choose**: ``k`` with a tuned ``n_neighbors`` (odd values avoid
two-class ties); ``radius`` for low-dimensional data with strongly varying
density; ``adaptive`` when the noise level varies across the space.


Vote weighting (``vote_weighting``)
-----------------------------------

The vote weighting decides how much each voting neighbour counts. The
classifier predicts the weighted share of each class, the regressor the
weighted mean target.

``uniform`` (default)
   One vote each (Cover & Hart, 1967); reproduces scikit-learn's default.

``inverse_distance`` (Dudani, 1976), ``inverse_squared`` (Shepard, 1968)
   Weights ``1/d`` and ``1/d^2``. A neighbour at distance 0 takes the whole vote
   (as in scikit-learn's ``weights="distance"``). *Gains*: nearer neighbours
   count more, so larger k is safe. *Drawbacks*: duplicates and near-duplicates
   dominate; ``1/d^2`` is close to 1-NN.

Kernels: ``gaussian``, ``epanechnikov``, ``tricube``, ``triangular``, ``biweight``, ``cosine_kernel`` (Hechenbichler & Schliep, 2004)
   Distances are scaled by the distance to the (k+1)-th neighbour (or the
   radius), ``u = d / d_(k+1)`` clipped to (0, 1), and weighted by a kernel
   ``K(u)``, for example

   .. math::

      K_{\mathrm{epa}}(u) = \tfrac{3}{4}(1 - u^2), \qquad
      K_{\mathrm{gauss}}(u) = \tfrac{1}{\sqrt{2\pi}} e^{-u^2/2}, \qquad
      K_{\mathrm{tri}}(u) = 1 - u

   as in the R package ``kknn``. *Gains*: smooth weights that adapt to the local
   scale (the bandwidth is set by the (k+1)-th neighbour); the Gaussian is the
   gentlest, the triangular and Epanechnikov kernels the strongest.
   *Drawbacks*: the farthest voters get almost no weight, so the effective k is
   smaller than ``n_neighbors``: increase ``n_neighbors`` with kernels.

``dudani`` (Dudani, 1976)
   .. math:: w_i = \frac{d_k - d_i}{d_k - d_1}

   Linear from 1 for the nearest to 0 for the farthest voter (1 when all
   distances are equal). *Gains*: parameter-free, scale-free. *Drawbacks*: the
   k-th voter is ignored.

``optimal`` (Samworth, 2012)
   Rank weights that are asymptotically optimal for the excess risk, kknn's
   default: for the ``i``-th nearest of ``k`` voters in ``d`` dimensions

   .. math::

      w_i = \frac{1}{k}\left[1 + \frac{d}{2} - \frac{d}{2 k^{2/d}}
            \left(i^{1 + 2/d} - (i - 1)^{1 + 2/d}\right)\right]_+

   *Gains*: theoretically motivated, depends only on ranks (robust to the
   distance scale); a strong default with a moderate to large k. *Drawbacks*:
   the weights are derived under smoothness assumptions on the class
   probabilities and depend on the dimension
   :math:`d` (for fixed k they get steeper as :math:`d` grows and approach a
   fixed profile, e.g. for k = 10 the nearest neighbour's weight rises from
   0.15 at :math:`d = 1` to about 0.33 for large :math:`d`).

.. figure:: ../_static/figures/neighbors/vote_weights.png
   :alt: Kernel weights as a function of scaled distance and vote shares by rank.
   :width: 100%

   Left: kernel weights as a function of the scaled distance. Right: share of
   the vote of each of 10 neighbours under the distance- and rank-based
   weightings (2 features).

A callable ``w(distances, mask, bandwidth, n_features)`` returning one weight per
neighbour is accepted too. If all weights of a query are zero, the votes fall
back to uniform.

**How to choose**: ``uniform`` for a scikit-learn baseline, ``inverse_distance``
or ``optimal`` with k around 7-15 for accuracy, a kernel when you tune k anyway
and want smooth probabilities.


Interactions between components
-------------------------------

* **Normalization comes first.** Everything else (distances, ReliefF hits and
  misses, editing, k-means prototypes, the radius and kernel bandwidths) is
  computed in the normalized space. Tune ``radius`` after choosing the
  normalization.
* **Mahalanobis absorbs linear scaling.** Linear normalizations and feature
  weights have no effect with ``distance="mahalanobis"``; non-linear ones
  (``sigmoid``, ``softmax``, ...) still do. The same holds for
  ``distance="ivanovic"`` and ``"ivanovic_squared"``, which standardize each
  feature by its own standard deviation.
* **Selection, then generation.** Both can be combined: generation runs on the
  rows kept by selection (for example ``enn`` then ``lvq1``).
* **Generated prototypes need small k.** With ``n_prototypes`` per class, use
  ``n_neighbors=1`` (or at most ``n_prototypes``).
* **Condensing is a 1-NN method.** CNN guarantees consistency for 1-NN only.
* **Kernels and k.** Kernels down-weight the far voters; use a larger
  ``n_neighbors`` than with uniform votes.
* **Adaptive k and editing.** Editing removes the noisy points that make larger
  k useful, so after ``enn`` the adaptive neighbourhood mostly picks k = 1.
* **Regressor restrictions.** :class:`~pywhibo.WhiBoKNNRegressor` has no
  prototype selection or generation, and ``feature_weighting="relief"`` raises
  ``ValueError`` (use ``mutual_information``).
* **Errors.** Unknown component names raise ``ValueError`` listing the available
  components; ``n_neighbors``, ``editing_neighbors`` and ``n_prototypes`` must
  be integers >= 1, ``radius`` and ``p`` positive.


Reproducing known algorithms
----------------------------

**scikit-learn.** The defaults give exactly the predictions and probabilities of
:class:`~sklearn.neighbors.KNeighborsClassifier` and
:class:`~sklearn.neighbors.KNeighborsRegressor`. Equivalences:

.. list-table::
   :header-rows: 1
   :widths: 50 50

   * - scikit-learn
     - pywhibo
   * - ``KNeighborsClassifier(n_neighbors=k)``
     - ``WhiBoKNNClassifier(n_neighbors=k)``
   * - ``weights="distance"``
     - ``vote_weighting="inverse_distance"``
   * - ``metric="manhattan"`` / ``"chebyshev"``
     - ``distance="manhattan"`` / ``"chebyshev"``
   * - ``metric="minkowski", p=p``
     - ``distance="minkowski", p=p``
   * - ``make_pipeline(StandardScaler(), KNeighborsClassifier())``
     - ``normalization="z"`` (sample instead of population standard deviation,
       so not bit-identical)
   * - ``RadiusNeighborsClassifier(radius=r)``
     - ``neighbourhood="radius", radius=r`` (falls back to the k nearest
       instead of raising or labelling outliers)

.. code-block:: python

   import numpy as np
   from sklearn.neighbors import KNeighborsClassifier

   a = WhiBoKNNClassifier(vote_weighting="inverse_distance").fit(X, y).predict_proba(X)
   b = KNeighborsClassifier(weights="distance").fit(X, y).predict_proba(X)
   print(np.allclose(a, b))   # True

**Presets.** :meth:`~pywhibo.WhiBoKNNClassifier.from_preset` gives five classic
variants (keyword arguments override):

.. list-table:: Presets (wine data, 5-fold CV, no normalization unless stated)
   :header-rows: 1
   :widths: 18 52 15 15

   * - Preset
     - Components
     - Accuracy
     - Prototypes
   * - ``knn``
     - the defaults (scikit-learn's k-NN)
     - 0.691
     - 178
   * - ``weighted_knn``
     - k = 7, ``z``, Minkowski p = 2, ``optimal`` votes (kknn's defaults)
     - 0.950
     - 178
   * - ``enn_knn``
     - ``prototype_selection="enn"``
     - 0.686
     - 135
   * - ``cnn_1nn``
     - k = 1, ``prototype_selection="cnn"``
     - 0.714
     - 67
   * - ``prototype_nn``
     - k = 1, ``prototype_generation="cluster_centres"``
     - 0.612
     - 15

The presets other than ``weighted_knn`` do not normalize; on wine they are held
back by the feature scales. Add ``normalization="z"``:
``WhiBoKNNClassifier.from_preset("cnn_1nn", normalization="z")``.

**Approximations.** ``relief`` samples at most 500 rows with 10 hits and misses;
``lvq1`` uses 30 passes and a learning rate of 0.3 and finds the nearest
prototype by Euclidean distance; ``adaptive`` chooses k by a smoothed
leave-one-out criterion.


Practical guidance
------------------

Data preparation
~~~~~~~~~~~~~~~~

* Data must be numerical without missing values: impute and encode
  categorical features first (one-hot encoding with ``normalization="none"`` or
  ``minmax`` keeps categorical differences at 1).
* Choose a normalization unless the features share a unit.
* Remove or down-weight irrelevant features: every irrelevant feature adds
  noise to every distance (the "curse of dimensionality").

Speed and memory
~~~~~~~~~~~~~~~~

* k-NN stores the prototypes; prediction cost grows with their number.
  Condensing and generation shrink the model.
* Minkowski-type distances use scikit-learn's tree-based search; other metrics
  and the radius neighbourhood compute blocks of distances (bounded to two
  million entries per block).
* Editing, the adaptive neighbourhood and ReliefF need a leave-one-out search
  at fit time; ``lvq1`` loops over rows in Python. Keep them for data up to a few
  tens of thousands of rows.

Inspecting the model
~~~~~~~~~~~~~~~~~~~~

* ``prototypes_`` and ``prototype_labels_``: the reference set, in the
  normalized, feature-weighted space.
* ``feature_weights_``: the learnt feature weights (all 1 without weighting).
* ``normalization_params_``: the learnt normalization parameters.
* ``prototype_k_``: the per-prototype k of the adaptive neighbourhood.
* :meth:`~pywhibo.WhiBoKNNClassifier.kneighbors`: distances to and indices of
  the nearest prototypes of a query, for explaining a prediction by its
  neighbours.
* :func:`~pywhibo.describe` lists the components in use.

.. code-block:: python

   from pywhibo import describe

   clf = WhiBoKNNClassifier(normalization="z", feature_weighting="relief",
                            neighbourhood="adaptive", n_neighbors=15,
                            vote_weighting="optimal", prototype_selection="enn",
                            random_state=0).fit(X, y)
   print(clf.feature_weights_.round(2))
   print(clf.prototypes_.shape)                     # (175, 13): ENN removed 3 rows
   distances, indices = clf.kneighbors(X[:2], n_neighbors=3)
   print(clf.prototype_labels_[indices])            # the classes of the neighbours
   print(describe(clf))

Regression
~~~~~~~~~~

:class:`~pywhibo.WhiBoKNNRegressor` predicts the vote-weighted mean target. It
shares normalization, ``mutual_information`` feature weighting, distances,
neighbourhoods (the adaptive k minimises the leave-one-out squared error) and
vote weightings.

.. code-block:: python

   from sklearn.datasets import load_diabetes
   from pywhibo import WhiBoKNNRegressor

   Xr, yr = load_diabetes(return_X_y=True)
   reg = WhiBoKNNRegressor(normalization="z", feature_weighting="mutual_information",
                           vote_weighting="gaussian", random_state=0)
   print(cross_val_score(reg, Xr, yr, cv=5).mean())   # R^2 0.38

Custom components
~~~~~~~~~~~~~~~~~

``distance`` and ``vote_weighting`` accept callables directly, for example a
distance:

.. code-block:: python

   import numpy as np

   def log_l1(u, v):
       return np.log1p(np.abs(u - v)).sum()

   WhiBoKNNClassifier(normalization="z", distance=log_l1)

Searching the component space
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

:func:`~pywhibo.neighbors_component_grid` returns 3 normalizations x 4 distances x
2 neighbourhoods x 4 vote weightings x 4 prototype selections x 3 feature
weightings = 1152 algorithms. Narrow it for a grid search:

.. code-block:: python

   from sklearn.model_selection import GridSearchCV
   from pywhibo import neighbors_component_grid

   grid = neighbors_component_grid()
   grid.update(prototype_selection=[None], feature_weighting=[None])    # 96 combinations
   search = GridSearchCV(WhiBoKNNClassifier(), grid, cv=5).fit(X, y)
   print(search.best_params_)

:class:`~pywhibo.ComponentSearchCV` explores the whole catalogue (14
normalizations, 12 distances, 11 vote weightings, generation, and component
parameters such as ``n_neighbors``, ``p`` or ``editing_neighbors``):

.. code-block:: python

   from pywhibo import ComponentSearchCV

   search = ComponentSearchCV(WhiBoKNNClassifier(random_state=0), population_size=8,
                              n_generations=4, cv=5, random_state=0).fit(X, y)
   print(search.best_params_)

Common errors and surprises
~~~~~~~~~~~~~~~~~~~~~~~~~~~

* *Accuracy far below other methods*: the features are not normalized.
* ``ValueError: Input X contains NaN``: impute first.
* *Kernel weights make k irrelevant*: the far voters get almost no weight;
  increase ``n_neighbors``.
* *Radius neighbourhood behaves like k-NN*: the radius is too small for the
  normalized scale, so every query falls back to its k nearest.
* *Generated prototypes give poor accuracy*: too few ``n_prototypes`` for
  multi-modal classes, or k larger than 1.


References
----------

* Bray, J. R., Curtis, J. T. (1957). An ordination of the upland forest
  communities of southern Wisconsin. *Ecological Monographs* 27:325-349.
* Cover, T., Hart, P. (1967). Nearest neighbor pattern classification. *IEEE
  Transactions on Information Theory* 13:21-27.
* Delibasic, B., Vukicevic, M., Jovanovic, M., Kirchner, K., Ruhland, J.,
  Suknovic, M. (2012). An architecture for component-based design of
  representative-based clustering algorithms. *Data & Knowledge Engineering*
  75:78-98.
* Dudani, S. A. (1976). The distance-weighted k-nearest-neighbor rule. *IEEE
  Transactions on Systems, Man, and Cybernetics* 6:325-327.
* Eisen, M. B., Spellman, P. T., Brown, P. O., Botstein, D. (1998). Cluster
  analysis and display of genome-wide expression patterns. *PNAS*
  95:14863-14868.
* Fix, E., Hodges, J. L. (1951). Discriminatory analysis: nonparametric
  discrimination. USAF School of Aviation Medicine, Report 4.
* Hart, P. (1968). The condensed nearest neighbor rule. *IEEE Transactions on
  Information Theory* 14:515-516.
* Hastie, T., Tibshirani, R., Friedman, J. (2009). *The Elements of Statistical
  Learning*, 2nd ed., Springer, section 13.2.
* Hechenbichler, K., Schliep, K. (2004). Weighted k-nearest-neighbor techniques
  and ordinal classification. LMU, SFB 386 Discussion Paper 399.
* Ivanović, B. (1973). *A method of establishing a list of development
  indicators*. UNESCO, Paris.
* Jain, A., Nandakumar, K., Ross, A. (2005). Score normalization in multimodal
  biometric systems. *Pattern Recognition* 38:2270-2285.
* Jeremić, V., Bulajić, M., Martić, M., Radojičić, Z. (2011). A fresh approach
  to evaluating the academic ranking of world universities. *Scientometrics*
  87(3):587-596.
* Kohonen, T. (1990). The self-organizing map. *Proceedings of the IEEE*
  78:1464-1480.
* Kononenko, I. (1994). Estimating attributes: analysis and extensions of
  RELIEF. *ECML*, LNCS 784:171-182.
* Lance, G. N., Williams, W. T. (1966). Computer programs for hierarchical
  polythetic classification. *Computer Journal* 9:60-64.
* Mahalanobis, P. C. (1936). On the generalised distance in statistics.
  *Proceedings of the National Institute of Sciences of India* 2:49-55.
* Salton, G., McGill, M. J. (1983). *Introduction to Modern Information
  Retrieval*. McGraw-Hill.
* Samworth, R. J. (2012). Optimal weighted nearest neighbour classifiers.
  *Annals of Statistics* 40:2733-2763.
* Shepard, D. (1968). A two-dimensional interpolation function for
  irregularly-spaced data. *Proceedings of the ACM National Conference*,
  pp. 517-524.
* Tomek, I. (1976). An experiment with the edited nearest-neighbor rule. *IEEE
  Transactions on Systems, Man, and Cybernetics* 6:448-452.
* Wettschereck, D., Aha, D. W., Mohri, T. (1997). A review and empirical
  evaluation of feature weighting methods for a class of lazy learning
  algorithms. *Artificial Intelligence Review* 11:273-314.
* Wettschereck, D., Dietterich, T. G. (1994). Locally adaptive nearest neighbor
  algorithms. *NIPS* 6:184-191.
* Wilson, D. L. (1972). Asymptotic properties of nearest neighbor rules using
  edited data. *IEEE Transactions on Systems, Man, and Cybernetics* 2:408-421.


Component reference
-------------------

.. include:: ../generated/components_neighbors.rst
