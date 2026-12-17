"""Reusable components (RCs) for the generic representative-based clustering algorithm.

Sub-problems, following Delibasic et al. (2012), "An architecture for
component-based design of representative-based clustering algorithms", Data &
Knowledge Engineering 75, and the R package ``whiboclustering``, extended with
sub-problems of later representative-based algorithms (X-means, G-means,
fuzzy c-means, trimmed k-means, ISODATA, k-prototypes, ...):

* Normalize data                  - ``NORMALIZATION``
* Initialize representatives (IR) - ``INITIALIZATION``
* Measure distance (MD)           - ``DISTANCE``
* Measure distance (categorical)  - ``CATEGORICAL_DISTANCE``
* Assign objects                  - ``ASSIGNMENT``
* Update representatives (UR)     - ``UPDATE``
* Handle empty clusters           - ``EMPTY_CLUSTER``
* Refine after a split            - ``REFINEMENT``
* Choose cluster to split         - ``CLUSTER_SELECTION``
* Decide on a split               - ``SPLIT_DECISION``
* Merge clusters                  - ``MERGE``
* Evaluate clusters (EC)          - ``EVALUATION``

Component signatures (any callable with the same signature can be used):

* initialization: ``init(X, k, random_state, metric) -> (k, n_features) array``
* distance: a registered name, or ``f(u, v) -> float``
* assignment: ``assign(D) -> labels`` where ``D`` is the ``(n_samples,
  n_clusters)`` distance matrix and ``-1`` marks unassigned objects; the
  special name ``"fuzzy"`` selects fuzzy c-means memberships
* update: ``update(members, metric) -> (n_features,) array``; the special
  names ``"online"`` (MacQueen) and ``"minibatch"`` (Sculley) select
  sequential refinement procedures
* cluster selection: ``order(X, labels, centers, metric) -> cluster indices``
  in the order in which their splits are tried
* split decision: ``decide(X_cluster, parent_center, child_centers,
  child_labels, metric) -> (accept, priority)``
* evaluation: ``evaluate(X, labels, centers, metric, cache) -> float``
  (higher is better; ``cache`` is a dict that lives for one ``fit``)

The distance ``metric`` handed to components is a SciPy metric name, a user
callable, or a :class:`FittedMetric` (a distance with parameters estimated
from the training data, e.g. Mahalanobis or mixed numerical/categorical
distances). Use :func:`pairwise` to compute distances with any of them.
"""

from __future__ import annotations

import functools

import numpy as np
from scipy import stats
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist, pdist, squareform
from sklearn.metrics import (
    adjusted_rand_score,
    calinski_harabasz_score,
    davies_bouldin_score,
    silhouette_score,
)
from sklearn.neighbors import NearestNeighbors

from .._registry import Registry

_DKE = ("Delibasic, Vukicevic, Jovanovic, Kirchner, Ruhland & Suknovic (2012), An architecture "
        "for component-based design of representative-based clustering algorithms, Data & "
        "Knowledge Engineering 75:78-98.")
_WHIBO = "WhiBo (Delibasic et al., 2012)"

# ---------------------------------------------------------------------------
# Measure distance (MD)
# ---------------------------------------------------------------------------


class FittedMetric:
    """A distance whose parameters were estimated from the training data.

    Subclasses implement :meth:`pairwise`; calling the object on two vectors
    gives their distance, so it can also be handed to SciPy as a callable.
    """

    def pairwise(self, X, C):  # pragma: no cover - interface
        raise NotImplementedError

    def __call__(self, u, v):
        return float(self.pairwise(np.atleast_2d(u), np.atleast_2d(v))[0, 0])


class ScipyMetric(FittedMetric):
    """SciPy ``cdist`` metric with keyword parameters (e.g. Minkowski ``p``, Mahalanobis ``VI``)."""

    def __init__(self, name, **kwargs):
        self.name = name
        self.kwargs = kwargs

    def pairwise(self, X, C):
        return cdist(X, C, metric=self.name, **self.kwargs)

    def __repr__(self):
        return f"ScipyMetric({self.name!r})"


class MixedMetric(FittedMetric):
    """Distance for mixed numerical and categorical (integer-coded) features.

    ``kind`` is ``"matching"`` (numerical distance + number of mismatches),
    ``"kprototypes"`` (numerical distance + ``gamma`` x mismatches) or
    ``"gower"`` (mean of range-scaled absolute differences and mismatches).
    """

    def __init__(self, numeric, num_idx, cat_idx, kind="kprototypes", gamma=1.0, ranges=None):
        self.numeric = numeric
        self.num_idx = np.asarray(num_idx, dtype=np.intp)
        self.cat_idx = np.asarray(cat_idx, dtype=np.intp)
        self.kind = kind
        self.gamma = float(gamma)
        self.ranges = None if ranges is None else np.asarray(ranges, dtype=np.float64)

    def mismatches(self, X, C):
        Xc, Cc = X[:, self.cat_idx], C[:, self.cat_idx]
        out = np.zeros((len(X), len(C)))
        for j in range(Xc.shape[1]):
            out += Xc[:, j][:, None] != Cc[:, j][None, :]
        return out

    def pairwise(self, X, C):
        X = np.asarray(X, dtype=np.float64)
        C = np.asarray(C, dtype=np.float64)
        M = self.mismatches(X, C)
        if self.kind == "gower":
            num = 0.0
            if self.num_idx.size:
                num = cdist(X[:, self.num_idx] / self.ranges, C[:, self.num_idx] / self.ranges,
                            metric="cityblock")
            return (num + M) / (self.num_idx.size + self.cat_idx.size)
        num = 0.0
        if self.num_idx.size:
            num = raw_distances(X[:, self.num_idx], C[:, self.num_idx], self.numeric)
        weight = 1.0 if self.kind == "matching" else self.gamma
        return num + weight * M

    def __repr__(self):
        return f"MixedMetric({self.kind!r}, numeric={self.numeric!r})"


DISTANCE = Registry("measure distance", family="cluster", parameter="distance")
for _name, _metric, _aliases, _desc, _src in [
    ("euclidean", "euclidean", (), "Euclidean (L2) distance.", _WHIBO),
    ("squared_euclidean", "sqeuclidean", ("sqeuclidean",),
     "Squared Euclidean distance (the k-means objective).", _WHIBO),
    ("manhattan", "cityblock", ("city", "cityblock", "city_block", "l1"),
     "City-block (L1) distance.", _WHIBO),
    ("chebyshev", "chebyshev", ("linf", "maximum"), "Maximum coordinate difference (L-infinity).",
     _WHIBO),
    ("canberra", "canberra", (), "Canberra distance: sum of |u - v| / (|u| + |v|).", _WHIBO),
    ("cosine", "cosine", (), "One minus the cosine of the angle between the vectors.", _WHIBO),
    ("correlation", "correlation", ("correl", "pearson"), "One minus the Pearson correlation.",
     _WHIBO),
    ("sorensen", "braycurtis", ("braycurtis", "bray_curtis"), "Sorensen / Bray-Curtis distance.",
     _WHIBO),
]:
    DISTANCE.add(_name, _metric, _aliases, description=_desc, source=_src, reference=_DKE)
DISTANCE.add(
    "minkowski", "minkowski", ("minkowski_p", "lp"),
    description="Minkowski (Lp) distance with p = minkowski_p (p=1 Manhattan, p=2 Euclidean).",
    source="Minkowski distance", reference="Standard Lp metric.",
    search={"minkowski_p": [1.0, 1.5, 2.0, 3.0, 4.0]},
)
DISTANCE.add(
    "mahalanobis", "mahalanobis", ("maha",),
    description="Mahalanobis distance with the (pseudo-)inverse covariance of the training data.",
    source="Mahalanobis (1936)",
    reference="Mahalanobis (1936), On the generalised distance in statistics, Proc. Natl. Inst. "
              "Sci. India 2:49-55.",
)
DISTANCE.add(
    "jensen_shannon", "jensenshannon", ("jensenshannon", "js"),
    description="Jensen-Shannon distance between rows read as probability distributions "
                "(non-negative data; rows are normalised to sum to one).",
    source="Lin (1991)",
    reference="Lin (1991), Divergence measures based on the Shannon entropy, IEEE Trans. Inf. "
              "Theory 37(1):145-151.",
)



class BregmanMetric(FittedMetric):
    """Bregman divergence ``d(x, c)`` with the data point first (Banerjee et al., 2005).

    ``kind="kl"`` is the generalized I-divergence
    ``sum_j x_j log(x_j / c_j) - x_j + c_j`` of non-negative data (both
    arguments shifted by ``epsilon`` so that zeros are allowed);
    ``kind="itakura_saito"`` is ``sum_j x_j / c_j - log(x_j / c_j) - 1`` of
    strictly positive data. For every Bregman divergence the arithmetic mean
    of a cluster minimises the summed divergence to its members, so the
    ``"mean"`` update stays optimal. The divergences are not symmetric.
    """

    def __init__(self, kind, epsilon=1e-10):
        self.kind = kind
        self.epsilon = float(epsilon)

    def check(self, X):
        """Raise ``ValueError`` if ``X`` is outside the domain of the divergence."""
        X = np.asarray(X, dtype=np.float64)
        if self.kind == "kl" and np.any(X < 0):
            raise ValueError(
                "The 'kl_divergence' distance needs non-negative data; use a normalization "
                "such as 'minmax' or 'softmax'."
            )
        if self.kind == "itakura_saito" and np.any(X <= 0):
            raise ValueError(
                "The 'itakura_saito' distance needs strictly positive data; use a "
                "normalization such as 'softmax'."
            )

    def pairwise(self, X, C):
        X = np.asarray(X, dtype=np.float64)
        C = np.asarray(C, dtype=np.float64)
        self.check(X)
        with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
            if self.kind == "kl":
                Xs, Cs = X + self.epsilon, C + self.epsilon
                logC = np.log(Cs)
                D = ((Xs * np.log(Xs) - Xs).sum(axis=1)[:, None] - Xs @ logC.T
                     + Cs.sum(axis=1)[None, :])
            else:
                logC = np.log(C)
                D = (X @ (1.0 / C).T - np.log(X).sum(axis=1)[:, None]
                     + logC.sum(axis=1)[None, :] - X.shape[1])
        invalid = ~np.all(C > (-self.epsilon if self.kind == "kl" else 0.0), axis=1)
        D = np.maximum(D, 0.0)  # rounding error only: Bregman divergences are >= 0
        D[:, invalid] = np.inf  # representatives outside the domain attract no object
        return D

    def __repr__(self):
        return f"BregmanMetric({self.kind!r})"


_BANERJEE = ("Banerjee, Merugu, Dhillon & Ghosh (2005), Clustering with Bregman divergences, "
             "J. Mach. Learn. Res. 6:1705-1749.")
DISTANCE.add(
    "kl_divergence", BregmanMetric("kl"), ("kl", "i_divergence", "generalized_kl"),
    description="Generalized I-divergence (Kullback-Leibler) sum x log(x / c) - x + c from the "
                "object x to the representative c (non-negative data); a Bregman divergence, so "
                "the mean update stays optimal.",
    source="Bregman k-means", reference=_BANERJEE,
)
DISTANCE.add(
    "itakura_saito", BregmanMetric("itakura_saito"), ("is", "itakura"),
    description="Itakura-Saito divergence sum x / c - log(x / c) - 1 from the object x to the "
                "representative c (strictly positive data, e.g. power spectra); a Bregman "
                "divergence, so the mean update stays optimal.",
    source="Bregman k-means", reference=_BANERJEE,
)


def ivanovic_coefficients(X, squared=False, tol=1e-10, order=None):
    """Per-feature coefficients of the Ivanovic I-distance (or the I2-distance).

    The I-distance between objects ``r`` and ``s`` (Ivanovic, 1973) is

    ``D(r, s) = sum_i |d_i| / sigma_i * prod_{j<i} (1 - r_{ji.12...j-1})``

    and the I2-distance (Jeremic et al., 2011) is

    ``D2(r, s) = sum_i d_i**2 / sigma_i**2 * prod_{j<i} (1 - r_{ji.12...j-1}**2)``

    with ``d_i = x_ir - x_is``, ``sigma_i`` the standard deviation of feature
    ``i`` and ``r_{ji.12...j-1}`` the partial correlation of features ``j`` and
    ``i`` given the features ``1, ..., j-1``. Features enter in column order:
    the first feature counts fully, every later one only with the share of its
    information that the earlier features do not already carry. Put the most
    important feature first.

    Since the weights depend only on the training data, the I-distance is a
    weighted city-block distance and the I2-distance a weighted squared
    Euclidean distance; this function returns the weights, ``prod / sigma``
    (or ``prod / sigma**2``). Constant features get weight 0. A partial
    correlation that is undefined because a feature is (almost) a linear
    combination of the earlier ones is taken as 0.

    ``order`` (a permutation of the feature indices, most important first)
    sets the order in which the features enter; the default is the column
    order. The weights are returned in column order either way.
    """
    X = np.asarray(X, dtype=np.float64)
    k = X.shape[1]
    if order is not None:
        order = np.asarray(order, dtype=np.intp)
        weights = np.empty(k)
        weights[order] = ivanovic_coefficients(X[:, order], squared=squared, tol=tol)
        return weights
    if len(X) < 2:
        return np.ones(k)
    S = np.atleast_2d(np.cov(X, rowvar=False))
    var = np.diag(S).copy()
    constant = ~(var > 0)
    factor = np.ones(k)
    for j in range(k - 1):
        if constant[j] or S[j, j] <= tol * var[j]:
            continue  # no information left in feature j: no partial correlations
        rest = np.arange(j + 1, k)
        rii = np.diag(S)[rest]
        ok = (rii > tol * var[rest]) & ~constant[rest]
        r = np.zeros(rest.size)
        r[ok] = S[j, rest[ok]] / np.sqrt(S[j, j] * rii[ok])
        r = np.clip(r, -1.0, 1.0)
        factor[rest] *= (1.0 - r**2) if squared else (1.0 - r)
        # Condition on feature j: Schur complement of the residual covariance.
        S = S - np.outer(S[:, j], S[j, :]) / S[j, j]
    scale = np.where(constant, 1.0, var if squared else np.sqrt(np.where(constant, 1.0, var)))
    return np.where(constant, 0.0, factor / scale)


def ivanovic_order(X, squared=False, max_iter=20):
    """Order the features by their correlation with the I-distance (Jeremic).

    The I-distance depends on the order in which the features enter. Following
    Jeremic and co-authors, every object's distance to a referent object (the
    minimum of every feature, the "worst" object of a ranking) is computed, each
    feature is correlated with these distances, the features are reordered by
    decreasing absolute Pearson correlation, and the I-distance is computed
    again in the new order. The step is repeated until the order no longer
    changes.

    The first pass uses the standardized distance without the correlation
    factors, which does not depend on any order, so the result does not depend
    on the column order of ``X``. The iteration can cycle between orders (the
    feature that enters first dominates the distance and so correlates most
    with it); it then stops at the first order that repeats. Returns the
    order, most important feature first.
    """
    X = np.asarray(X, dtype=np.float64)
    k = X.shape[1]
    if len(X) < 3 or k < 2:
        return np.arange(k)
    diff = X - X.min(axis=0)
    if squared:
        diff = diff**2
    centred = X - X.mean(axis=0)
    norms = np.sqrt((centred**2).sum(axis=0))

    def by_correlation(D, previous):
        Dc = D - D.mean()
        denom = norms * np.sqrt(Dc @ Dc)
        corr = np.zeros(k)
        np.divide(centred.T @ Dc, denom, out=corr, where=denom > 0)
        rank = np.empty(k, dtype=np.intp)
        rank[previous] = np.arange(k)  # ties keep the previous order
        return np.lexsort((rank, -np.round(np.abs(corr), 12)))

    var = X.var(axis=0, ddof=1)
    scale = np.where(var > 0, var if squared else np.sqrt(np.where(var > 0, var, 1.0)), np.inf)
    order = by_correlation(diff @ (1.0 / scale), np.arange(k))
    seen = {tuple(order)}
    for _ in range(max_iter):
        w = ivanovic_coefficients(X, squared=squared, order=order)
        new = by_correlation(diff @ w, order)
        if np.array_equal(new, order):
            break
        order = new
        if tuple(order) in seen:
            break
        seen.add(tuple(order))
    return order


def resolve_ivanovic_order(X, squared, ivanovic_order_param):
    """Feature order of an I-distance from the ``ivanovic_order`` parameter."""
    k = X.shape[1]
    if isinstance(ivanovic_order_param, str):
        if ivanovic_order_param == "correlation":
            return ivanovic_order(X, squared=squared)
        if ivanovic_order_param == "given":
            return np.arange(k)
        raise ValueError("ivanovic_order must be 'correlation', 'given' or a permutation of "
                         "the feature indices.")
    order = np.asarray(ivanovic_order_param)
    if order.ndim != 1 or order.dtype.kind not in "iu" or not np.array_equal(
            np.sort(order), np.arange(k)):
        raise ValueError(f"ivanovic_order must be a permutation of range({k}) (the feature "
                         "indices, most important first), 'correlation' or 'given'.")
    return order.astype(np.intp)


class IvanovicMetric(ScipyMetric):
    """Ivanovic I-distance or Jeremic's I2-distance, fitted on the training data.

    ``coefficients`` are the per-feature weights of :func:`ivanovic_coefficients`;
    the I-distance is ``sum_i w_i |x_i - c_i|`` and the I2-distance
    ``sum_i w_i (x_i - c_i)**2``.
    """

    def __init__(self, coefficients, squared=False, order=None):
        self.coefficients = np.asarray(coefficients, dtype=np.float64)
        self.squared = bool(squared)
        self.order = None if order is None else np.asarray(order, dtype=np.intp)
        super().__init__("sqeuclidean" if squared else "cityblock", w=self.coefficients)

    @classmethod
    def fit(cls, X, squared=False, order="correlation"):
        """Fit on ``X``; ``order`` as the ``ivanovic_order`` estimator parameter."""
        order = resolve_ivanovic_order(X, squared, order)
        return cls(ivanovic_coefficients(X, squared=squared, order=order), squared=squared,
                   order=order)

    def __repr__(self):
        return f"IvanovicMetric(squared={self.squared})"


_IVANOVIC = ("Ivanovic (1973), A method of establishing a list of development indicators, "
             "UNESCO, Paris; Ivanovic (1977), Classification theory, Institute for Industrial "
             "Economics, Belgrade.")
_JEREMIC = ("Jeremic, Bulajic, Martic & Radojicic (2011), A fresh approach to evaluating the "
            "academic ranking of world universities, Scientometrics 87(3):587-596.")
DISTANCE.add(
    "ivanovic", "ivanovic", ("i_distance", "idistance"),
    description="Ivanovic I-distance: standardized absolute differences, each feature weighted "
                "by prod (1 - r) of its partial correlations with the features before it, so "
                "information already carried by earlier features is not counted twice. "
                "Features enter in the order of ivanovic_order (by default ordered by their "
                "correlation with the I-distance, as in Jeremic et al.).",
    source="Ivanovic (1973)", reference=_IVANOVIC,
)
DISTANCE.add(
    "ivanovic_squared", "ivanovic_squared", ("i2_distance", "i2distance", "squared_i_distance"),
    description="Jeremic's I2-distance: squared standardized differences weighted by "
                "prod (1 - r**2) of the partial correlations, which also handles negative "
                "correlations (they reduce the weight instead of increasing it). A weighted "
                "squared Euclidean distance, so the mean update stays optimal.",
    source="Jeremic et al. (2011)", reference=_JEREMIC + " " + _IVANOVIC,
)

#: Distances whose parameters are estimated from the training data.
IVANOVIC_DISTANCES = {"ivanovic": False, "ivanovic_squared": True}


def resolve_metric(distance):
    """SciPy metric name (or the callable) for a distance component."""
    if callable(distance):
        return distance
    return DISTANCE.get(distance)


def raw_distances(X, C, metric):
    """Distances between rows of ``X`` and rows of ``C``, undefined values kept as NaN."""
    if isinstance(metric, FittedMetric):
        return metric.pairwise(X, C)
    return cdist(X, C, metric=metric)


def pairwise(X, C, metric):
    """Distances between rows of ``X`` and rows of ``C`` (undefined values become inf)."""
    D = raw_distances(X, C, metric)
    D[~np.isfinite(D)] = np.inf
    return D


def _square_distances(X, metric):
    """Full distance matrix of the rows of ``X``."""
    if isinstance(metric, FittedMetric):
        D = metric.pairwise(X, X)
        np.fill_diagonal(D, 0.0)
        return D
    return squareform(pdist(X, metric=metric))


# Not searched by default: it only matters for data with categorical features.
CATEGORICAL_DISTANCE = Registry("measure distance (categorical)", family="cluster",
                                parameter="categorical_distance", searchable=False)
CATEGORICAL_DISTANCE.add(
    "kprototypes", "kprototypes", ("k_prototypes", "huang"),
    description="Numerical distance plus gamma times the number of categorical mismatches; the "
                "representative of a categorical feature is its mode. gamma defaults to half the "
                "mean standard deviation of the numerical features.",
    source="k-prototypes",
    reference="Huang (1998), Extensions to the k-means algorithm for clustering large data sets "
              "with categorical values, Data Min. Knowl. Discov. 2:283-304.",
    search={"categorical_gamma": [None, 0.5, 1.0, 2.0]},
)
CATEGORICAL_DISTANCE.add(
    "matching", "matching", ("simple_matching", "kmodes", "hamming"),
    description="Numerical distance plus the number of categorical mismatches (simple matching, "
                "k-modes on purely categorical data).",
    source="k-modes",
    reference="Huang (1998), Data Min. Knowl. Discov. 2:283-304.",
)
CATEGORICAL_DISTANCE.add(
    "gower", "gower", (),
    description="Gower distance: mean over features of range-scaled absolute differences "
                "(numerical) and mismatches (categorical); ignores the distance component.",
    source="Gower (1971)",
    reference="Gower (1971), A general coefficient of similarity and some of its properties, "
              "Biometrics 27(4):857-871.",
)

# ---------------------------------------------------------------------------
# Normalize data
# ---------------------------------------------------------------------------


def _nonzero(scale):
    scale = np.asarray(scale, dtype=float)
    return np.where(np.abs(scale) > 1e-12, scale, 1.0)


def _z_params(X):
    std = X.std(axis=0, ddof=1) if len(X) > 1 else np.ones(X.shape[1])
    return {"center": X.mean(axis=0), "scale": _nonzero(std)}


def _z(X, p):
    return (X - p["center"]) / p["scale"]


def _norm_params(center, scale):
    return lambda X: {"center": center(X), "scale": _nonzero(scale(X))}


_JAIN = ("Jain, Nandakumar & Ross (2005), Score normalization in multimodal biometric systems, "
         "Pattern Recognition 38(12):2270-2285.")

NORMALIZATION = Registry("normalize data", family="cluster", parameter="normalization",
                         optional=True)
NORMALIZATION.add("none", (lambda X: {}, None), ("no",),
                  description="No normalization.", source=_WHIBO, reference=_DKE)
NORMALIZATION.add("z", (_z_params, "z"), ("avgstd", "standard", "zscore", "z_score"),
                  description="Standardize every feature to zero mean and unit variance.",
                  source=_WHIBO, reference=_DKE)
NORMALIZATION.add(
    "minmax",
    (lambda X: {"center": X.min(axis=0), "scale": _nonzero(np.ptp(X, axis=0))}, "affine"),
    ("max_min", "maxmin", "min_max"),
    description="Rescale every feature to [0, 1].", source=_WHIBO, reference=_DKE,
)
NORMALIZATION.add(
    "l1",
    (lambda X: {"center": np.zeros(X.shape[1]), "scale": _nonzero(np.abs(X).sum(axis=0))}, "affine"),
    description="Divide every feature by its L1 norm.", source=_WHIBO, reference=_DKE,
)
NORMALIZATION.add(
    "l2",
    (lambda X: {"center": np.zeros(X.shape[1]),
                "scale": _nonzero(np.sqrt((X**2).sum(axis=0)))}, "affine"),
    description="Divide every feature by its L2 norm.", source=_WHIBO, reference=_DKE,
)
NORMALIZATION.add(
    "linf",
    (lambda X: {"center": np.zeros(X.shape[1]), "scale": _nonzero(np.abs(X).max(axis=0))}, "affine"),
    description="Divide every feature by its maximal absolute value.", source=_WHIBO,
    reference=_DKE,
)
NORMALIZATION.add(
    "mean",
    (lambda X: {"center": X.mean(axis=0), "scale": _nonzero(np.ptp(X, axis=0))}, "affine"),
    description="Subtract the mean and divide by the range.", source=_WHIBO, reference=_DKE,
)
NORMALIZATION.add(
    "decimal_scaling",
    (lambda X: {"center": np.zeros(X.shape[1]),
                "scale": 10.0 ** np.ceil(np.log10(_nonzero(np.abs(X).max(axis=0))))}, "affine"),
    ("decimal",),
    description="Divide every feature by the power of ten above its maximal absolute value.",
    source=_WHIBO, reference=_JAIN,
)
NORMALIZATION.add("sigmoid", (_z_params, "sigmoid"),
                  description="tanh(z / 2) of the z-score, i.e. a sigmoid squashed to (-1, 1).",
                  source=_WHIBO, reference=_JAIN)
NORMALIZATION.add("softmax", (_z_params, "softmax"),
                  description="Logistic function of the z-score, values in (0, 1).",
                  source=_WHIBO, reference=_JAIN)
NORMALIZATION.add(
    "non_monotonic",
    (lambda X: {"center": X.max(axis=0),
                "scale": _nonzero(X.var(axis=0, ddof=1) if len(X) > 1 else np.ones(X.shape[1]))},
     "non_monotonic"),
    description="Gaussian kernel exp(-(x - max)^2 / variance).", source=_WHIBO, reference=_DKE,
)
NORMALIZATION.add(
    "comprehensive",
    (lambda X: {"center": X.min(axis=0), "scale": _nonzero(np.ptp(X, axis=0))}, "comprehensive"),
    description="1 - exp(-|x - min| / range).", source=_WHIBO, reference=_DKE,
)

NORMALIZATION.add(
    "robust",
    (lambda X: {"center": np.median(X, axis=0),
                "scale": _nonzero(np.subtract(*np.percentile(X, [75, 25], axis=0)))}, "affine"),
    ("median_iqr", "iqr"),
    description="Subtract the median and divide by the interquartile range (robust to "
                "outliers).",
    source="Robust scaling",
    reference="Rousseeuw & Croux (1993), Alternatives to the median absolute deviation, J. Am. "
              "Stat. Assoc. 88(424):1273-1283.",
)


def _yeo_johnson_params(X):
    from sklearn.preprocessing import PowerTransformer

    return {"transformer": PowerTransformer(method="yeo-johnson", standardize=True).fit(X)}


NORMALIZATION.add(
    "yeo_johnson", (_yeo_johnson_params, "power"), ("yeojohnson", "power"),
    description="Yeo-Johnson power transform with a per-feature lambda estimated by maximum "
                "likelihood, followed by z-scores (reduces skewness).",
    source="Yeo & Johnson (2000)",
    reference="Yeo & Johnson (2000), A new family of power transformations to improve normality "
              "or symmetry, Biometrika 87(4):954-959.",
)


def normalization_fit(name, X):
    fit_fn, kind = NORMALIZATION.get(name)
    params = fit_fn(X)
    params["kind"] = kind
    return params


def normalization_transform(X, params):
    kind = params.get("kind")
    if kind is None:
        return X
    if kind == "affine":
        return (X - params["center"]) / params["scale"]
    if kind == "power":
        return np.asarray(params["transformer"].transform(X), dtype=np.float64)
    z = _z(X, params) if kind in ("z", "sigmoid", "softmax") else None
    if kind == "z":
        return z
    if kind == "sigmoid":
        return np.tanh(z / 2.0)  # == (1 - e^-z) / (1 + e^-z)
    if kind == "softmax":
        return 1.0 / (1.0 + np.exp(-z))
    if kind == "non_monotonic":
        return np.exp(-((X - params["center"]) ** 2) / params["scale"])
    if kind == "comprehensive":
        return 1.0 - np.exp(-np.abs(X - params["center"]) / params["scale"])
    raise ValueError(f"Unknown normalization kind {kind!r}.")


# ---------------------------------------------------------------------------
# Update representatives (UR)
# ---------------------------------------------------------------------------


def pick_medoid(costs):
    """Index of the lowest cost; costs equal up to rounding error go to the first member."""
    best = costs.min()
    if not np.isfinite(best):
        return int(np.argmin(costs))
    return int(np.argmax(costs <= best + 1e-9 * max(1.0, abs(best))))


def _medoid(members, metric):
    if len(members) == 1:
        return members[0]
    return members[pick_medoid(pairwise(members, members, metric).sum(axis=1))]


def _trimean(members, metric):
    q1, q2, q3 = np.percentile(members, [25, 50, 75], axis=0)
    return (q1 + 2 * q2 + q3) / 4


def _midhinge(members, metric):
    q1, q3 = np.percentile(members, [25, 75], axis=0)
    return (q1 + q3) / 2


def _positive(members, name):
    if np.any(members <= 0):
        raise ValueError(
            f"The '{name}' update needs strictly positive data; choose another update "
            "or a normalization such as 'softmax' or 'comprehensive'."
        )
    return members


def _spherical(members, metric):
    """Mean direction: the mean projected on the unit sphere (spherical k-means)."""
    mean = members.mean(axis=0)
    norm = np.linalg.norm(mean)
    return mean / norm if norm > 0 else mean


def _geometric_median(members, metric, max_iter=200):
    """Point minimising the sum of Euclidean distances (Weiszfeld / Vardi-Zhang iteration)."""
    y = members.mean(axis=0)
    if len(members) <= 2:
        return y
    for _ in range(max_iter):
        d = np.linalg.norm(members - y, axis=1)
        nonzero = d > 1e-12
        w = 1.0 / d[nonzero]
        T = (members[nonzero] * w[:, None]).sum(axis=0) / w.sum()
        n_zero = len(members) - int(nonzero.sum())
        if n_zero == 0:
            y_new = T
        else:
            r = np.linalg.norm(((members[nonzero] - y) * w[:, None]).sum(axis=0))
            gamma = min(1.0, n_zero / r) if r > 0 else 1.0
            y_new = (1 - gamma) * T + gamma * y
        if np.linalg.norm(y_new - y) <= 1e-10 * (1.0 + np.linalg.norm(y)):
            return y_new
        y = y_new
    return y



def lp_center_1d(values, p):
    """Point ``c`` minimising ``sum_i |values_i - c|^p`` (one feature).

    For ``p >= 1`` the objective is convex and is minimised by bounded Brent
    search between the smallest and largest value; for ``p < 1`` it is concave
    between consecutive values, so the minimum is attained at one of them.
    """
    values = np.asarray(values, dtype=np.float64)
    lo, hi = float(values.min()), float(values.max())
    if hi <= lo:
        return lo
    if p < 1:
        uniq = np.unique(values)
        costs = (np.abs(values[None, :] - uniq[:, None]) ** p).sum(axis=1)
        return float(uniq[int(np.argmin(costs))])
    from scipy.optimize import minimize_scalar

    scale = hi - lo

    def cost(c):
        return float((np.abs(values - c) ** p).sum())

    res = minimize_scalar(cost, bounds=(lo, hi), method="bounded",
                          options={"xatol": 1e-10 * scale, "maxiter": 500})
    best = float(res.x)
    # The bounded search never evaluates the end points; check them too.
    for edge in (lo, hi):
        if cost(edge) < cost(best):
            best = edge
    return best


def lp_center(members, metric, p=2.0):
    """Minkowski centre: per feature, the minimiser of ``sum |x - c|^p`` (de Amorim & Mirkin, 2012)."""
    members = np.asarray(members, dtype=np.float64)
    if p == 2:
        return members.mean(axis=0)
    if p == 1:
        return np.median(members, axis=0)
    return np.array([lp_center_1d(members[:, j], p) for j in range(members.shape[1])])


UPDATE = Registry("update representatives", family="cluster", parameter="update")
UPDATE.add("mean", lambda m, metric: m.mean(axis=0), ("average", "centroid"),
           description="Coordinate-wise mean (k-means).", source="k-means (Lloyd)",
           reference="Lloyd (1982), Least squares quantization in PCM, IEEE Trans. Inf. Theory "
                     "28(2):129-137.")
UPDATE.add("median", lambda m, metric: np.median(m, axis=0),
           description="Coordinate-wise median (k-medians).", source="k-medians", reference=_DKE)
UPDATE.add("medoid", _medoid, ("pam",),
           description="Member with the smallest total distance to the other members.",
           source="PAM / k-medoids",
           reference="Kaufman & Rousseeuw (1990), Finding Groups in Data.")
UPDATE.add("trimmed_mean", lambda m, metric: stats.trim_mean(m, 0.1, axis=0), ("trimmed",),
           description="Coordinate-wise mean without the 10% lowest and highest values.",
           source=_WHIBO, reference=_DKE)
UPDATE.add(
    "geometric_mean",
    lambda m, metric: stats.gmean(_positive(m, "geometric_mean"), axis=0),
    ("geometric",),
    description="Coordinate-wise geometric mean (strictly positive data).", source=_WHIBO,
    reference=_DKE,
)
UPDATE.add(
    "harmonic_mean",
    lambda m, metric: stats.hmean(_positive(m, "harmonic_mean"), axis=0),
    ("harmonic",),
    description="Coordinate-wise harmonic mean (strictly positive data).", source=_WHIBO,
    reference=_DKE,
)
UPDATE.add("quadratic_mean", lambda m, metric: np.sqrt((m**2).mean(axis=0)), ("rms", "quadratic"),
           description="Coordinate-wise root mean square.", source=_WHIBO, reference=_DKE)
UPDATE.add("trimean", _trimean, description="Tukey's trimean (Q1 + 2 Q2 + Q3) / 4.",
           source=_WHIBO, reference=_DKE)
UPDATE.add("midhinge", _midhinge, description="Midhinge (Q1 + Q3) / 2.", source=_WHIBO,
           reference=_DKE)
UPDATE.add("midrange", lambda m, metric: (m.min(axis=0) + m.max(axis=0)) / 2,
           description="Midrange (min + max) / 2.", source=_WHIBO, reference=_DKE)
UPDATE.add("online", "online", ("online_mean", "macqueen"),
           description="Sequential mean: the representative moves after every object.",
           source="MacQueen (1967)",
           reference="MacQueen (1967), Some methods for classification and analysis of "
                     "multivariate observations, Proc. 5th Berkeley Symp. 1:281-297.")
UPDATE.add("spherical", _spherical, ("spherical_mean", "mean_direction"),
           description="Mean projected on the unit sphere (use with the cosine distance).",
           source="Spherical k-means",
           reference="Dhillon & Modha (2001), Concept decompositions for large sparse text data "
                     "using clustering, Machine Learning 42:143-175.")
UPDATE.add("geometric_median", _geometric_median, ("spatial_median", "weiszfeld", "l1_median"),
           description="Geometric (spatial) median, robust to outliers; Weiszfeld iteration.",
           source="Weiszfeld (1937)",
           reference="Vardi & Zhang (2000), The multivariate L1-median and associated data "
                     "depth, PNAS 97(4):1423-1426.")
UPDATE.add("minibatch", "minibatch", ("mini_batch", "sculley"),
           description="Mini-batch k-means: random batches of batch_size objects move the "
                       "representatives with per-representative learning rates.",
           source="Mini-batch k-means",
           reference="Sculley (2010), Web-scale k-means clustering, WWW 2010:1177-1178.",
           search={"batch_size": [256, 1024]})
UPDATE.add("lp_center", lp_center, ("minkowski_center", "minkowski_centre", "lp_centre"),
           description="Minkowski centre: per feature, the point minimising the sum of "
                       "|x - c|^p with p = minkowski_p (the mean for p = 2, the median for "
                       "p = 1); the matching update of the minkowski distance.",
           source="Minkowski k-means",
           reference="de Amorim & Mirkin (2012), Minkowski metric, feature weighting and "
                     "anomalous cluster initializing in K-Means clustering, Pattern Recognit. "
                     "45(3):1061-1075.",
           search={"minkowski_p": [1.0, 1.5, 2.0, 3.0, 4.0]})


#: Update names that are refinement procedures rather than functions.
SEQUENTIAL_UPDATES = ("online", "minibatch")


def mode_codes(columns):
    """Most frequent integer code of every column (smallest code on ties)."""
    out = np.empty(columns.shape[1])
    for j in range(columns.shape[1]):
        codes = columns[:, j].astype(np.int64)
        offset = codes.min()
        out[j] = np.argmax(np.bincount(codes - offset)) + offset
    return out


class MixedUpdate:
    """Update numerical features with ``base`` and categorical features with the mode."""

    def __init__(self, base, num_idx, cat_idx, numeric_metric):
        self.base = base
        self.num_idx = np.asarray(num_idx, dtype=np.intp)
        self.cat_idx = np.asarray(cat_idx, dtype=np.intp)
        self.numeric_metric = numeric_metric

    def __call__(self, members, metric):
        out = np.empty(members.shape[1])
        if self.num_idx.size:
            out[self.num_idx] = self.base(members[:, self.num_idx], self.numeric_metric)
        out[self.cat_idx] = mode_codes(members[:, self.cat_idx])
        return out


# ---------------------------------------------------------------------------
# Assign objects
# ---------------------------------------------------------------------------


def assign_hard(D):
    """Every object goes to its nearest representative."""
    return np.argmin(D, axis=1)


def assign_trimmed(D, trim_fraction=0.05):
    """Nearest representative; the ``floor(trim_fraction * n)`` farthest objects get -1."""
    labels = np.argmin(D, axis=1)
    n_trim = int(np.floor(trim_fraction * len(D)))
    if n_trim > 0:
        nearest = D[np.arange(len(D)), labels]
        labels[np.argsort(-nearest, kind="stable")[:n_trim]] = -1
    return labels


_MAX_EXACT_BALANCED = 2000


def assign_balanced(D):
    """Minimum-cost assignment in which no cluster has more than ``ceil(n / k)`` objects.

    Solved exactly as a linear assignment problem for up to 2000 objects and
    greedily (closest pairs first) above that.
    """
    n, k = D.shape
    cap = -(-n // k)
    finite = np.where(np.isfinite(D), D, np.nanmax(np.where(np.isfinite(D), D, 0)) * 10 + 1)
    if n <= _MAX_EXACT_BALANCED:
        rows, cols = linear_sum_assignment(np.repeat(finite, cap, axis=1))
        labels = np.empty(n, dtype=np.intp)
        labels[rows] = cols // cap
        return labels
    labels = np.full(n, -1, dtype=np.intp)
    room = np.full(k, cap)
    for flat in np.argsort(finite, axis=None, kind="stable"):
        i, j = divmod(int(flat), k)
        if labels[i] < 0 and room[j] > 0:
            labels[i] = j
            room[j] -= 1
    return labels


def fuzzy_memberships(D, fuzzifier=2.0):
    """Fuzzy c-means memberships ``u_ij = 1 / sum_l (d_ij / d_il)^(2 / (m - 1))``."""
    D = np.asarray(D, dtype=np.float64)
    with np.errstate(divide="ignore", over="ignore"):
        inv = np.where(np.isfinite(D), D, np.inf) ** (-2.0 / (fuzzifier - 1.0))
    exact = D <= 0
    rows = exact.any(axis=1)
    inv[rows] = exact[rows]
    inv[~np.isfinite(inv)] = 0.0
    total = inv.sum(axis=1, keepdims=True)
    empty = total[:, 0] <= 0
    inv[empty] = 1.0
    total[empty] = D.shape[1]
    return inv / total



def entropy_memberships(D, temperature):
    """Maximum-entropy memberships ``u_ij = exp(-d_ij^2 / T) / sum_l exp(-d_il^2 / T)``.

    The soft assignment of deterministic annealing (Rose, Gurewitz & Fox,
    1990) at a fixed temperature ``T``.
    """
    D = np.asarray(D, dtype=np.float64)
    E = np.where(np.isfinite(D), D, np.inf) ** 2 / float(temperature)
    best = E.min(axis=1, keepdims=True)
    best = np.where(np.isfinite(best), best, 0.0)
    with np.errstate(invalid="ignore"):
        W = np.exp(-(E - best))
    W[~np.isfinite(W)] = 0.0
    total = W.sum(axis=1, keepdims=True)
    empty = total[:, 0] <= 0
    W[empty] = 1.0
    total[empty] = D.shape[1]
    return W / total


def default_temperature(D):
    """Data-scaled temperature: mean squared distance to the nearest representative per feature.

    ``D`` is the distance matrix; the result is divided by the number of
    features by the caller (see :class:`~pywhibo.WhiBoClustering`).
    """
    nearest = np.min(np.where(np.isfinite(D), D, np.nan), axis=1)
    value = float(np.nanmean(nearest**2)) if np.isfinite(nearest).any() else 0.0
    return value


def noise_threshold(D, delta=None, factor=3.0, max_iter=20):
    """Noise distance of the ``"noise_cluster"`` assignment.

    A fixed ``delta`` is returned unchanged. Otherwise ``delta = factor x``
    the mean distance of the non-noise objects to their nearest
    representative, found by a short fixed-point iteration that starts from
    all objects (with ``factor >= 1`` at least one object is never noise).
    """
    if delta is not None:
        return float(delta)
    nearest = np.min(D, axis=1)
    finite = np.isfinite(nearest)
    if not finite.any():
        return np.inf
    inliers = finite
    value = np.inf
    for _ in range(max_iter):
        value = float(factor * nearest[inliers].mean())
        new = finite & (nearest <= value)
        if not new.any() or np.array_equal(new, inliers):
            break
        inliers = new
    return value


def assign_noise_cluster(D, delta=None, factor=3.0):
    """Nearest representative, or -1 when the noise prototype at distance ``delta`` is closer.

    Davé's noise cluster: a virtual extra prototype at the same distance
    ``delta`` from every object. If every object would be noise (a too small
    fixed ``delta``), the plain nearest-representative assignment is returned.
    """
    labels = np.argmin(D, axis=1)
    nearest = D[np.arange(len(D)), labels]
    noise = ~(nearest <= noise_threshold(D, delta, factor))
    if noise.all():
        return labels
    labels[noise] = -1
    return labels


ASSIGNMENT = Registry("assign objects", family="cluster", parameter="assignment")
ASSIGNMENT.add("hard", assign_hard, ("nearest", "crisp"),
               description="Every object goes to its nearest representative.",
               source="k-means", reference=_DKE)
ASSIGNMENT.add("fuzzy", "fuzzy", ("fcm", "fuzzy_cmeans", "soft"),
               description="Fuzzy memberships with fuzzifier m; representatives are "
                           "membership^m weighted means (mean or spherical update).",
               source="Fuzzy c-means",
               reference="Bezdek (1981), Pattern Recognition with Fuzzy Objective Function "
                         "Algorithms.",
               search={"fuzzifier": [1.5, 2.0, 3.0]})
ASSIGNMENT.add("trimmed", assign_trimmed, ("trimmed_kmeans", "tkmeans"),
               description="Nearest representative, but the trim_fraction farthest objects are "
                           "left unassigned (label -1) and do not move the representatives.",
               source="Trimmed k-means",
               reference="Cuesta-Albertos, Gordaliza & Matran (1997), Trimmed k-means: an "
                         "attempt to robustify quantizers, Ann. Statist. 25(2):553-576.",
               search={"trim_fraction": [0.01, 0.05, 0.1]})
ASSIGNMENT.add("balanced", assign_balanced, ("size_constrained",),
               description="Minimum-cost assignment with at most ceil(n / k) objects per cluster.",
               source="Balanced k-means",
               reference="Malinen & Franti (2014), Balanced k-means for clustering, S+SSPR, "
                         "LNCS 8621:32-41.")
ASSIGNMENT.add("entropy", "entropy", ("deterministic_annealing", "maximum_entropy", "da"),
               description="Soft maximum-entropy memberships proportional to exp(-d^2 / T) at "
                           "temperature T (data-scaled by default); representatives are "
                           "membership-weighted means (mean or spherical update).",
               source="Deterministic annealing",
               reference="Rose, Gurewitz & Fox (1990), Statistical mechanics and phase "
                         "transitions in clustering, Phys. Rev. Lett. 65(8):945-948.")
ASSIGNMENT.add("noise_cluster", assign_noise_cluster, ("noise", "dave"),
               description="Nearest representative, unless a virtual noise prototype at "
                           "distance delta from every object is closer: such objects get label "
                           "-1 and do not move the representatives. delta = noise_distance, or "
                           "noise_factor times the mean distance of the non-noise objects to "
                           "their representative.",
               source="Noise clustering",
               reference="Dave (1991), Characterization and detection of noise in clustering, "
                         "Pattern Recognit. Lett. 12(11):657-664.",
               search={"noise_factor": [2.0, 3.0, 5.0]})

ASSIGNMENT.add("gaussian", "gaussian", ("em", "gmm", "posterior"),
               description="Posterior memberships of a Gaussian mixture, softmax(-c / 2) of the "
                           "classification likelihood costs of cluster_shape (spherical, "
                           "diagonal, full or tied); representatives are membership-weighted "
                           "means and the covariances and proportions are re-estimated: the EM "
                           "algorithm. Full covariances unless cluster_shape says otherwise.",
               source="EM for Gaussian mixtures",
               reference="Dempster, Laird & Rubin (1977), Maximum likelihood from incomplete "
                         "data via the EM algorithm, J. R. Stat. Soc. B 39(1):1-38.")

#: Assignments with soft memberships and membership-weighted mean updates.
SOFT_ASSIGNMENTS = ("fuzzy", "entropy", "gaussian")


# ---------------------------------------------------------------------------
# Handle empty clusters
# ---------------------------------------------------------------------------

EMPTY_CLUSTER = Registry("handle empty clusters", family="cluster", parameter="empty_cluster")
EMPTY_CLUSTER.add("keep", "keep", ("none", "stay"),
                  description="An empty cluster keeps its representative (it is dropped at the "
                              "end of fit if still empty).", source=_WHIBO, reference=_DKE)
EMPTY_CLUSTER.add("farthest", "farthest", ("relocate", "farthest_point"),
                  description="Move the representative of an empty cluster to the object "
                              "farthest from its own representative.",
                  source="scikit-learn KMeans / Hartigan",
                  reference="Hartigan (1975), Clustering Algorithms.")
EMPTY_CLUSTER.add("drop", "drop", ("remove", "delete"),
                  description="Remove the representative of an empty cluster immediately.",
                  source="ISODATA",
                  reference="Ball & Hall (1965), ISODATA, a novel method of data analysis and "
                            "pattern classification, Stanford Research Institute.")

# ---------------------------------------------------------------------------
# Initialize representatives (IR)
# ---------------------------------------------------------------------------


def init_random(X, k, rng, metric):
    """Uniform random points in the bounding box of the data."""
    return rng.uniform(X.min(axis=0), X.max(axis=0), size=(k, X.shape[1]))


def init_forgy(X, k, rng, metric):
    """``k`` distinct random data points (Forgy)."""
    return X[rng.choice(len(X), size=k, replace=False)].copy()


def init_kmeans_plus_plus(X, k, rng, metric):
    """k-means++ seeding (Arthur & Vassilvitskii, 2007) with the chosen distance."""
    centers = [X[rng.integers(len(X))]]
    closest = pairwise(X, centers[0][None, :], metric)[:, 0] ** 2
    for _ in range(1, k):
        weights = np.where(np.isfinite(closest), closest, 0.0)
        total = weights.sum()
        idx = rng.choice(len(X), p=weights / total) if total > 0 else rng.integers(len(X))
        centers.append(X[idx])
        closest = np.minimum(closest, pairwise(X, X[idx][None, :], metric)[:, 0] ** 2)
    return np.array(centers)


def init_kkz(X, k, rng, metric):
    """Katsavounidis-Kuo-Zhang: start from the largest-norm point, then farthest points."""
    chosen = [int(np.argmax(np.linalg.norm(X, axis=1)))]
    closest = pairwise(X, X[chosen], metric)[:, 0]
    for _ in range(1, k):
        idx = int(np.argmax(np.where(np.isfinite(closest), closest, -np.inf)))
        chosen.append(idx)
        closest = np.minimum(closest, pairwise(X, X[idx][None, :], metric)[:, 0])
    return X[chosen].copy()


def init_quantile(X, k, rng, metric):
    """Per-feature quantiles at ``(2i - 1) / 2k``."""
    return np.quantile(X, (2 * np.arange(1, k + 1) - 1) / (2 * k), axis=0)


def init_ccia(X, k, rng, metric):
    """Per-feature normal quantiles ``mean + sd * Phi^-1((2i - 1) / 2k)`` (simplified CCIA)."""
    q = stats.norm.ppf((2 * np.arange(1, k + 1) - 1) / (2 * k))
    sd = X.std(axis=0, ddof=1) if len(X) > 1 else np.zeros(X.shape[1])
    return X.mean(axis=0) + np.outer(q, sd)


def _principal_axes(X):
    centered = X - X.mean(axis=0)
    _, s, vt = np.linalg.svd(centered, full_matrices=False)
    variances = s**2 / max(len(X) - 1, 1)
    return vt, variances


def init_pca(X, k, rng, metric):
    """Points at ``mean +/- sqrt(lambda_j) v_j`` along the leading principal axes.

    For ``k = 2`` this is the PDDP-style split along the first principal axis.
    """
    vt, var = _principal_axes(X)
    mean = X.mean(axis=0)
    centers = []
    for i in range(k):
        j = (i // 2) % len(var)
        sign = 1.0 if i % 2 == 0 else -1.0
        centers.append(mean + sign * np.sqrt(var[j]) * vt[j])
    return np.array(centers)


def _bisect(X, k, rng, split_two):
    """Repeatedly split the cluster with the largest SSE until there are ``k``."""
    labels = np.zeros(len(X), dtype=np.intp)
    for new_label in range(1, k):
        sse = np.array([
            ((X[labels == c] - X[labels == c].mean(axis=0)) ** 2).sum() if np.any(labels == c)
            else -1.0
            for c in range(new_label)
        ])
        target = int(np.argmax(sse))
        idx = np.flatnonzero(labels == target)
        if len(idx) < 2:
            break
        seeds = split_two(X[idx], rng)
        side = np.argmin(cdist(X[idx], seeds), axis=1)
        if side.min() == side.max():  # degenerate split: cut along the first coordinate order
            side = (np.argsort(np.argsort(X[idx, 0])) >= len(idx) // 2).astype(np.intp)
        labels[idx[side == 1]] = new_label
    centers = np.array([
        X[labels == c].mean(axis=0) if np.any(labels == c) else X[rng.integers(len(X))]
        for c in range(k)
    ])
    return centers


def _xmeans_two(X, rng):
    mean = X.mean(axis=0)
    direction = rng.normal(size=X.shape[1])
    direction /= np.linalg.norm(direction) or 1.0
    radius = np.sqrt(((X - mean) ** 2).sum(axis=1).mean())
    return np.array([mean + radius * direction, mean - radius * direction])


def _gmeans_two(X, rng):
    vt, var = _principal_axes(X)
    offset = vt[0] * np.sqrt(2.0 * var[0] / np.pi)
    mean = X.mean(axis=0)
    return np.array([mean + offset, mean - offset])


def init_xmeans(X, k, rng, metric):
    """X-means style bisection: split along a random direction (Pelleg & Moore, 2000)."""
    return _bisect(X, k, rng, _xmeans_two)


def init_gmeans(X, k, rng, metric):
    """G-means style bisection along the principal axis, +/- sqrt(2 lambda / pi) (Hamerly & Elkan, 2003)."""
    return _bisect(X, k, rng, _gmeans_two)


_MAX_HIERARCHICAL = 2000


def _hierarchical(X, k, rng, method):
    sample = X
    if len(X) > _MAX_HIERARCHICAL:
        sample = X[rng.choice(len(X), size=_MAX_HIERARCHICAL, replace=False)]
    labels = fcluster(linkage(sample, method=method), t=k, criterion="maxclust")
    centers = [sample[labels == c].mean(axis=0) for c in np.unique(labels)]
    while len(centers) < k:  # ties in the dendrogram can yield fewer clusters
        centers.append(sample[rng.integers(len(sample))])
    return np.array(centers)


def init_agnes(X, k, rng, metric):
    """Centroids of an average-linkage agglomerative clustering (AGNES)."""
    return _hierarchical(X, k, rng, "average")


def init_ward(X, k, rng, metric):
    """Centroids of a Ward agglomerative clustering."""
    return _hierarchical(X, k, rng, "ward")


def _diana_split(D):
    """One DIANA division of the points of distance matrix ``D`` (splinter group)."""
    n = len(D)
    splinter = np.zeros(n, dtype=bool)
    first = int(np.argmax(D.mean(axis=1)))
    splinter[first] = True
    # Row sums of distances to the splinter group and to the rest, updated after each move
    # (O(n) per move instead of re-summing the matrix).
    to_splinter = D[:, first].copy()
    to_rest = D.sum(axis=1) - to_splinter
    n_splinter = 1
    while n_splinter < n - 1:
        gain = np.where(
            splinter, -np.inf, to_rest / max(n - n_splinter - 1, 1) - to_splinter / n_splinter
        )
        best = int(np.argmax(gain))
        if gain[best] <= 0:
            break
        splinter[best] = True
        n_splinter += 1
        to_splinter += D[:, best]
        to_rest -= D[:, best]
    return splinter


def init_diana(X, k, rng, metric):
    """Centroids of a divisive DIANA clustering (Kaufman & Rousseeuw, 1990)."""
    sample = X
    if len(X) > _MAX_HIERARCHICAL:
        sample = X[rng.choice(len(X), size=_MAX_HIERARCHICAL, replace=False)]
    D = _square_distances(sample, metric)
    D[~np.isfinite(D)] = 0.0
    clusters = [np.arange(len(sample))]
    while len(clusters) < k:
        diameters = [D[np.ix_(c, c)].max() if len(c) > 1 else -1.0 for c in clusters]
        target = int(np.argmax(diameters))
        if diameters[target] <= 0:
            break
        members = clusters.pop(target)
        splinter = _diana_split(D[np.ix_(members, members)])
        clusters += [members[splinter], members[~splinter]]
    centers = [sample[c].mean(axis=0) for c in clusters]
    while len(centers) < k:
        centers.append(sample[rng.integers(len(sample))])
    return np.array(centers)



def init_greedy_kmeans_plus_plus(X, k, rng, metric, n_trials=None):
    """Greedy k-means++: of ``2 + floor(ln k)`` D^2-sampled candidates keep the one that most
    reduces the potential (sum of squared distances to the nearest representative)."""
    n_trials = 2 + int(np.log(k)) if n_trials is None else int(n_trials)
    first = int(rng.integers(len(X)))
    chosen = [first]
    closest = pairwise(X, X[first][None, :], metric)[:, 0] ** 2
    for _ in range(1, k):
        weights = np.where(np.isfinite(closest), closest, 0.0)
        total = weights.sum()
        if total > 0:
            candidates = rng.choice(len(X), size=n_trials, p=weights / total)
        else:
            candidates = rng.integers(len(X), size=n_trials)
        cand_d = pairwise(X, X[candidates], metric) ** 2
        potentials = np.minimum(closest[:, None], cand_d)
        potentials = np.where(np.isfinite(potentials), potentials, 0.0).sum(axis=0)
        best = int(np.argmin(potentials))
        chosen.append(int(candidates[best]))
        closest = np.minimum(closest, cand_d[:, best])
    return X[chosen].copy()


def init_var_part(X, k, rng, metric):
    """Variance partitioning (Su & Dy, 2007): split the largest-SSE cluster at the mean of its
    highest-variance feature until there are ``k`` clusters."""
    clusters = [np.arange(len(X))]
    while len(clusters) < k:
        sse = [((X[c] - X[c].mean(axis=0)) ** 2).sum() if len(c) > 1 else -1.0
               for c in clusters]
        target = int(np.argmax(sse))
        if sse[target] <= 0:
            break
        members = clusters.pop(target)
        feature = int(np.argmax(X[members].var(axis=0)))
        left = X[members, feature] <= X[members, feature].mean()
        clusters += [members[left], members[~left]]
    centers = [X[c].mean(axis=0) for c in clusters]
    while len(centers) < k:  # fewer distinct objects than k
        centers.append(X[rng.integers(len(X))])
    return np.array(centers)


def init_kaufman(X, k, rng, metric):
    """BUILD phase of PAM (Kaufman & Rousseeuw, 1990): the most central object, then repeatedly
    the object that most reduces the total distance to the nearest chosen object.

    Uses the configured distance and at most 2000 objects (a random sample above that).
    """
    sample = X
    if len(X) > _MAX_HIERARCHICAL:
        sample = X[rng.choice(len(X), size=_MAX_HIERARCHICAL, replace=False)]
    D = _square_distances(sample, metric)
    finite = np.isfinite(D)
    D[~finite] = np.max(D[finite]) if finite.any() else 0.0
    chosen = [pick_medoid(D.sum(axis=0))]  # total distance of all objects to the candidate
    nearest = D[:, chosen[0]].copy()
    for _ in range(1, k):
        gain = np.maximum(nearest[:, None] - D, 0.0).sum(axis=0)
        gain[chosen] = -np.inf
        best = int(np.argmax(gain))
        chosen.append(best)
        nearest = np.minimum(nearest, D[:, best])
    return sample[chosen].copy()


def anomalous_patterns(X, metric="sqeuclidean", max_iter=100):
    """Anomalous pattern clusters of iK-means (Chiang & Mirkin, 2010).

    The reference point is the grand mean of ``X``. Repeatedly, the object
    farthest from it seeds a tentative centre; objects closer to that centre
    than to the reference point form the anomalous cluster, whose mean becomes
    the new centre, until the cluster is stable. Its objects are then removed
    and the procedure repeats on the remaining objects.

    Returns
    -------
    centers : ndarray of shape (n_patterns, n_features)
    sizes : ndarray of shape (n_patterns,)
        Number of objects of each pattern, in extraction order. iK-means
        estimates the number of clusters as the number of patterns with more
        than one object.
    """
    X = np.asarray(X, dtype=np.float64)
    reference = X.mean(axis=0)[None, :]
    to_reference = pairwise(X, reference, metric)[:, 0]
    remaining = np.arange(len(X))
    centers, sizes = [], []
    while len(remaining):
        Xr = X[remaining]
        dr = to_reference[remaining]
        start = int(np.argmax(np.where(np.isfinite(dr), dr, -np.inf)))
        center = Xr[start].copy()
        members = np.zeros(len(Xr), dtype=bool)
        members[start] = True
        for _ in range(max_iter):
            new = pairwise(Xr, center[None, :], metric)[:, 0] < dr
            new[start] = True  # the seed always belongs to its pattern
            if np.array_equal(new, members):
                break
            members = new
            center = Xr[members].mean(axis=0)
        centers.append(center)
        sizes.append(int(members.sum()))
        remaining = remaining[~members]
    return np.array(centers), np.array(sizes)


def init_anomalous_pattern(X, k, rng, metric):
    """Centres of the ``k`` largest anomalous patterns (iK-means, Chiang & Mirkin, 2010)."""
    centers, sizes = anomalous_patterns(X, metric)
    order = np.argsort(-sizes, kind="stable")[:k]
    out = list(centers[order])
    while len(out) < k:  # fewer patterns than k (many equal objects): add random objects
        out.append(X[rng.integers(len(X))])
    return np.array(out)


INITIALIZATION = Registry("initialize representatives", family="cluster",
                          parameter="initialization")
INITIALIZATION.add("random", init_random,
                   description="Uniform random points in the bounding box of the data.",
                   source=_WHIBO, reference=_DKE)
INITIALIZATION.add("forgy", init_forgy, ("random_points", "sample"),
                   description="k distinct random objects.", source="Forgy (1965)",
                   reference="Forgy (1965), Cluster analysis of multivariate data, Biometrics "
                             "21:768-769.")
INITIALIZATION.add("kmeans++", init_kmeans_plus_plus,
                   ("kmeanspp", "k_means++", "kmeans_plus_plus"),
                   description="Objects drawn with probability proportional to the squared "
                               "distance to the nearest chosen representative.",
                   source="k-means++",
                   reference="Arthur & Vassilvitskii (2007), k-means++: the advantages of "
                             "careful seeding, SODA 2007:1027-1035.")
INITIALIZATION.add("kkz", init_kkz,
                   description="Largest-norm object, then repeatedly the farthest object.",
                   source="KKZ",
                   reference="Katsavounidis, Kuo & Zhang (1994), A new initialization technique "
                             "for generalized Lloyd iteration, IEEE Signal Process. Lett. 1(10).")
INITIALIZATION.add("quantile", init_quantile,
                   description="Per-feature quantiles at (2i - 1) / 2k.", source=_WHIBO,
                   reference=_DKE)
INITIALIZATION.add("ccia", init_ccia,
                   description="Per-feature normal quantiles mean + sd * Phi^-1((2i - 1) / 2k) "
                               "(simplified CCIA).",
                   source="CCIA",
                   reference="Khan & Ahmad (2004), Cluster center initialization algorithm for "
                             "K-means clustering, Pattern Recognit. Lett. 25(11):1293-1302.")
INITIALIZATION.add("pca", init_pca, ("pddp",),
                   description="Points at mean +/- sqrt(lambda) v along the leading principal "
                               "axes (PDDP split for k = 2).",
                   source="PDDP",
                   reference="Boley (1998), Principal direction divisive partitioning, Data Min. "
                             "Knowl. Discov. 2(4):325-344.")
INITIALIZATION.add("xmeans", init_xmeans, ("x_means",),
                   description="Bisect the largest-SSE cluster along a random direction.",
                   source="X-means",
                   reference="Pelleg & Moore (2000), X-means: extending k-means with efficient "
                             "estimation of the number of clusters, ICML 2000:727-734.")
INITIALIZATION.add("gmeans", init_gmeans, ("g_means",),
                   description="Bisect the largest-SSE cluster along its principal axis at "
                               "+/- sqrt(2 lambda / pi).",
                   source="G-means",
                   reference="Hamerly & Elkan (2003), Learning the k in k-means, NIPS 16.")
INITIALIZATION.add("agnes", init_agnes, ("average_linkage",),
                   description="Centroids of an average-linkage agglomerative clustering "
                               "(on at most 2000 objects).",
                   source="AGNES", reference="Kaufman & Rousseeuw (1990), Finding Groups in Data.")
INITIALIZATION.add("ward", init_ward,
                   description="Centroids of a Ward agglomerative clustering (on at most 2000 "
                               "objects).",
                   source="Ward (1963)",
                   reference="Ward (1963), Hierarchical grouping to optimize an objective "
                             "function, J. Am. Stat. Assoc. 58:236-244.")
INITIALIZATION.add("diana", init_diana,
                   description="Centroids of a divisive DIANA clustering (on at most 2000 "
                               "objects).",
                   source="DIANA", reference="Kaufman & Rousseeuw (1990), Finding Groups in Data.")
INITIALIZATION.add("greedy_kmeans++", init_greedy_kmeans_plus_plus,
                   ("greedy_kmeanspp", "greedy_k_means++", "greedy_kmeans_plus_plus"),
                   description="k-means++ that draws 2 + ln k candidates per step and keeps the "
                               "one that most reduces the sum of squared distances to the "
                               "nearest representative (scikit-learn's default seeding).",
                   source="Greedy k-means++",
                   reference="Arthur & Vassilvitskii (2007), k-means++: the advantages of "
                             "careful seeding, SODA 2007; Celebi, Kingravi & Vela (2013), A "
                             "comparative study of efficient initialization methods for the "
                             "k-means clustering algorithm, Expert Syst. Appl. 40(1):200-210.")
INITIALIZATION.add("var_part", init_var_part, ("variance_partitioning", "varpart"),
                   description="Repeatedly split the cluster with the largest SSE at the mean "
                               "of its highest-variance feature; the centroids of the k parts.",
                   source="Var-Part",
                   reference="Su & Dy (2007), In search of deterministic methods for "
                             "initializing K-means and Gaussian mixture clustering, Intell. "
                             "Data Anal. 11(4):319-338.")
INITIALIZATION.add("kaufman", init_kaufman, ("build", "pam_build"),
                   description="PAM's BUILD: the most central object, then repeatedly the "
                               "object that most reduces the total distance to the nearest "
                               "chosen object (on at most 2000 objects).",
                   source="PAM (BUILD)",
                   reference="Kaufman & Rousseeuw (1990), Finding Groups in Data, Wiley.")
INITIALIZATION.add("anomalous_pattern", init_anomalous_pattern,
                   ("ik_means", "ikmeans", "anomalous"),
                   description="Centres of the k largest anomalous patterns: clusters extracted "
                               "one by one, each seeded at the object farthest from the grand "
                               "mean (iK-means).",
                   source="iK-means",
                   reference="Chiang & Mirkin (2010), Intelligent choice of the number of "
                             "clusters in K-Means clustering: an experimental study with "
                             "different cluster spreads, J. Classif. 27(1):3-40.")


#: Initializations that do not use the random state (one run is enough).
DETERMINISTIC_INITIALIZATIONS = {"kkz", "quantile", "ccia", "pca", "gmeans", "agnes", "ward", "diana",
                                 "var_part", "kaufman", "anomalous_pattern"}
#: Randomised initializations that are good enough to run once with n_init="auto".
SINGLE_RUN_INITIALIZATIONS = {"kmeans++", "greedy_kmeans++"}

# ---------------------------------------------------------------------------
# Refinement after a split, cluster selection, split decision, merge
# ---------------------------------------------------------------------------

REFINEMENT = Registry("refine after a split", family="cluster", parameter="refinement")
REFINEMENT.add("local", "local",
               description="Only the two children are refined, on the data of their parent.",
               source=_WHIBO, reference=_DKE)
REFINEMENT.add("global", "global",
               description="After a split all representatives are refined on all the data.",
               source=_WHIBO, reference=_DKE)


def _cluster_members(X, labels, j):
    return X[labels == j]


def select_largest_sse(X, labels, centers, metric):
    """Clusters ordered by decreasing sum of squared distances to their representative."""
    values = np.array([
        (pairwise(_cluster_members(X, labels, j), centers[j][None, :], metric) ** 2).sum()
        if np.any(labels == j) else -1.0
        for j in range(len(centers))
    ])
    return np.argsort(-values, kind="stable")


def select_largest_size(X, labels, centers, metric):
    """Clusters ordered by decreasing number of objects."""
    sizes = np.bincount(labels[labels >= 0], minlength=len(centers))
    return np.argsort(-sizes, kind="stable")


_MAX_DIAMETER_SAMPLE = 2000


def select_largest_diameter(X, labels, centers, metric):
    """Clusters ordered by decreasing diameter (largest distance between two members).

    Clusters with more than 2000 objects use an evenly spaced subsample.
    """
    values = []
    for j in range(len(centers)):
        members = _cluster_members(X, labels, j)
        if len(members) > _MAX_DIAMETER_SAMPLE:
            members = members[np.linspace(0, len(members) - 1, _MAX_DIAMETER_SAMPLE).astype(int)]
        if len(members) < 2:
            values.append(-1.0)
            continue
        D = _square_distances(members, metric)
        values.append(float(np.max(np.where(np.isfinite(D), D, 0.0))))
    return np.argsort(-np.array(values), kind="stable")


CLUSTER_SELECTION = Registry("choose cluster to split", family="cluster",
                             parameter="cluster_selection")
CLUSTER_SELECTION.add("all", "all", ("every", "best"),
                      description="Try to split every cluster and keep the best split.",
                      source=_WHIBO, reference=_DKE)
CLUSTER_SELECTION.add("largest_sse", select_largest_sse, ("sse", "worst"),
                      description="Split the cluster with the largest within-cluster sum of "
                                  "squared distances; the next one if its split is rejected.",
                      source="Bisecting k-means",
                      reference="Steinbach, Karypis & Kumar (2000), A comparison of document "
                                "clustering techniques, KDD Workshop on Text Mining.")
CLUSTER_SELECTION.add("largest_size", select_largest_size, ("size", "largest"),
                      description="Split the cluster with the most objects first.",
                      source="Bisecting k-means",
                      reference="Steinbach, Karypis & Kumar (2000), KDD Workshop on Text Mining.")
CLUSTER_SELECTION.add("largest_diameter", select_largest_diameter, ("diameter",),
                      description="Split the cluster with the largest diameter first.",
                      source="DIANA",
                      reference="Kaufman & Rousseeuw (1990), Finding Groups in Data.")


def decide_xmeans_bic(X_cluster, parent_center, child_centers, child_labels, metric):
    """Accept the split if the BIC of the two children beats that of the parent (X-means)."""
    one = eval_bic(X_cluster, np.zeros(len(X_cluster), dtype=np.intp), parent_center[None, :],
                   metric, {})
    two = eval_bic(X_cluster, child_labels, child_centers, metric, {})
    return bool(two > one), float(two - one)


def anderson_darling_pvalue(values):
    """Anderson-Darling normality test with estimated mean and variance: (A*^2, p-value).

    Uses the corrected statistic ``A*^2 = A^2 (1 + 4/n - 25/n^2)`` and the
    p-value approximation of D'Agostino & Stephens (1986).
    """
    n = len(values)
    sd = values.std(ddof=1) if n > 1 else 0.0
    if n < 8 or sd <= 0:
        return 0.0, 1.0
    z = np.sort((values - values.mean()) / sd)
    cdf = np.clip(stats.norm.cdf(z), 1e-300, 1 - 1e-16)
    i = np.arange(1, n + 1)
    a2 = -n - np.mean((2 * i - 1) * (np.log(cdf) + np.log1p(-cdf[::-1])))
    a = a2 * (1 + 4.0 / n - 25.0 / n**2)
    if a >= 0.6:
        p = np.exp(1.2937 - 5.709 * a + 0.0186 * a**2)
    elif a >= 0.34:
        p = np.exp(0.9177 - 4.279 * a - 1.38 * a**2)
    elif a >= 0.2:
        p = 1 - np.exp(-8.318 + 42.796 * a - 59.938 * a**2)
    else:
        p = 1 - np.exp(-13.436 + 101.14 * a - 223.73 * a**2)
    return float(a), float(min(max(p, 0.0), 1.0))


def decide_gmeans(X_cluster, parent_center, child_centers, child_labels, metric, alpha=1e-4):
    """Accept the split if the data projected on the child axis is not Gaussian (G-means)."""
    v = child_centers[0] - child_centers[1]
    vv = float(v @ v)
    if vv <= 0:
        return False, 0.0
    statistic, p_value = anderson_darling_pvalue(X_cluster @ v / vv)
    return bool(p_value < alpha), statistic


#: Critical standard score of the Duda-Hart rule recommended by Milligan & Cooper (1985).
DUDA_HART_Z = 3.20
#: Default significance level of Beale's F test (as in the R package NbClust).
BEALE_ALPHA = 0.1


def _split_sums(X_cluster, child_labels):
    """``(Je(1), Je(2), n, p)``: SSE around the parent mean and summed SSE of the two children."""
    X = np.asarray(X_cluster, dtype=np.float64)
    je1 = float(((X - X.mean(axis=0)) ** 2).sum())
    je2 = 0.0
    for c in (0, 1):
        part = X[child_labels == c]
        if len(part):
            je2 += float(((part - part.mean(axis=0)) ** 2).sum())
    return je1, je2, X.shape[0], X.shape[1]


def _duda_hart_critical(n, p, alpha):
    z = DUDA_HART_Z if alpha is None else float(stats.norm.isf(alpha))
    spread = np.sqrt(2.0 * (1.0 - 8.0 / (np.pi**2 * p)) / (n * p))
    return 1.0 - 2.0 / (np.pi * p) - z * spread, spread


def decide_duda_hart(X_cluster, parent_center, child_centers, child_labels, metric, alpha=None):
    """Duda & Hart's Je(2)/Je(1) rule: accept the split if the ratio is below its critical value.

    The critical value is ``1 - 2/(pi p) - z sqrt(2 (1 - 8/(pi^2 p)) / (n p))``
    with ``z = 3.20`` (Milligan & Cooper, 1985) or ``z = Phi^-1(1 - alpha)``.
    The priority is the standardized statistic.
    """
    je1, je2, n, p = _split_sums(X_cluster, child_labels)
    if n < 3 or je1 <= 0:
        return False, 0.0
    critical, spread = _duda_hart_critical(n, p, alpha)
    ratio = je2 / je1
    z_obs = (1.0 - 2.0 / (np.pi * p) - ratio) / spread
    return bool(ratio < critical), float(z_obs)


def decide_pseudo_t2(X_cluster, parent_center, child_centers, child_labels, metric, alpha=None):
    """Pseudo t^2 ``(Je(1) - Je(2)) / (Je(2) / (n - 2))`` against the critical value implied by
    the Duda-Hart rule, ``(1 - crit) / crit (n - 2)`` (as in NbClust; the decision is the same
    as ``duda_hart``, only the priority differs)."""
    je1, je2, n, p = _split_sums(X_cluster, child_labels)
    if n < 3 or je1 <= 0:
        return False, 0.0
    critical, _ = _duda_hart_critical(n, p, alpha)
    if critical <= 0:  # too few objects for the test
        return False, 0.0
    if je2 <= 0:
        return True, np.inf
    t2 = (je1 - je2) / (je2 / (n - 2))
    return bool(t2 > (1.0 - critical) / critical * (n - 2)), float(t2)


def decide_beale(X_cluster, parent_center, child_centers, child_labels, metric, alpha=None):
    """Beale's F test ``((Je1 - Je2) / Je2) / ((n - 1)/(n - 2) 2^(2/p) - 1)`` on ``F(p, (n-2) p)``.

    The split is accepted if the p-value is below ``alpha`` (default 0.1).
    """
    je1, je2, n, p = _split_sums(X_cluster, child_labels)
    if n < 3 or je1 <= 0:
        return False, 0.0
    if je2 <= 0:
        return True, np.inf
    F = ((je1 - je2) / je2) / ((n - 1) / (n - 2) * 2.0 ** (2.0 / p) - 1.0)
    p_value = float(stats.f.sf(F, p, (n - 2) * p))
    return bool(p_value < (BEALE_ALPHA if alpha is None else alpha)), float(F)


SPLIT_DECISION = Registry("decide on a split", family="cluster", parameter="split_decision")
SPLIT_DECISION.add("global", "global", ("evaluation", "global_evaluation"),
                   description="Accept the best split that improves the evaluation of the whole "
                               "partition.", source=_WHIBO, reference=_DKE)
SPLIT_DECISION.add("xmeans_bic", decide_xmeans_bic, ("xmeans", "local_bic", "bic"),
                   description="Accept a split if the BIC of the two children, computed on the "
                               "parent's data, exceeds the BIC of the parent.",
                   source="X-means",
                   reference="Pelleg & Moore (2000), ICML 2000:727-734.")
SPLIT_DECISION.add("gmeans", decide_gmeans, ("g_means", "anderson_darling"),
                   description="Accept a split if the parent's data projected on the axis "
                               "joining the children fails the Anderson-Darling normality test "
                               "at level gmeans_alpha.",
                   source="G-means", reference="Hamerly & Elkan (2003), NIPS 16.",
                   search={"gmeans_alpha": [1e-4, 1e-3, 1e-2]})
_MILLIGAN = ("Milligan & Cooper (1985), An examination of procedures for determining the number "
             "of clusters in a data set, Psychometrika 50(2):159-179.")
SPLIT_DECISION.add("duda_hart", decide_duda_hart, ("je2_je1", "duda"),
                   description="Accept a split if Je(2)/Je(1), the children's over the parent's "
                               "sum of squared errors, is below the Duda-Hart critical value "
                               "(z = 3.20, or the normal quantile of split_alpha).",
                   source="Duda & Hart (1973)",
                   reference="Duda & Hart (1973), Pattern Classification and Scene Analysis, "
                             "Wiley; critical value z = 3.20 from " + _MILLIGAN,
                   search={"split_alpha": [None, 1e-3, 1e-2]})
SPLIT_DECISION.add("pseudo_t2", decide_pseudo_t2, ("pseudot2", "pseudo_t_squared"),
                   description="Accept a split if the pseudo t^2 (Je(1) - Je(2)) / (Je(2) / "
                               "(n - 2)) exceeds the critical value implied by the Duda-Hart "
                               "rule; ranks candidate splits by t^2.",
                   source="Duda & Hart (1973)",
                   reference="Duda & Hart (1973), Pattern Classification and Scene Analysis, "
                             "Wiley; Charrad, Ghazzali, Boiteau & Niknafs (2014), NbClust, "
                             "J. Stat. Softw. 61(6).",
                   search={"split_alpha": [None, 1e-3, 1e-2]})
SPLIT_DECISION.add("beale", decide_beale, ("beale_f",),
                   description="Accept a split if Beale's F statistic of the sum-of-squares "
                               "increase from merging the children is significant at "
                               "split_alpha (default 0.1).",
                   source="Beale (1969)",
                   reference="Beale (1969), as described and evaluated in " + _MILLIGAN,
                   search={"split_alpha": [None, 0.01, 0.05]})


MERGE = Registry("merge clusters", family="cluster", parameter="merge", optional=True)
MERGE.add("closest", "closest", ("closest_pair", "agglomerate"),
          description="Repeatedly merge the two closest representatives while the evaluation "
                      "of the partition improves.",
          source="ISODATA (lumping)",
          reference="Ball & Hall (1965), Stanford Research Institute technical report.")
MERGE.add("threshold", "threshold", ("isodata", "lump"),
          description="Merge representatives closer than merge_threshold times the mean "
                      "distance of objects to their representative.",
          source="ISODATA (lumping)",
          reference="Ball & Hall (1965), Stanford Research Institute technical report.",
          search={"merge_threshold": [0.5, 1.0, 2.0]})
MERGE.add("ward", "ward", ("ward_cost", "min_sse_increase"),
          description="Repeatedly merge the pair with the smallest Ward cost n_a n_b / (n_a + "
                      "n_b) d(c_a, c_b)^2 (the increase of the within-cluster sum of squares) "
                      "while the evaluation of the partition improves.",
          source="Ward (1963)",
          reference="Ward (1963), Hierarchical grouping to optimize an objective function, J. "
                    "Am. Stat. Assoc. 58(301):236-244.")


# ---------------------------------------------------------------------------
# Evaluate clusters (EC)
# ---------------------------------------------------------------------------


def _n_clusters(labels):
    return len(np.unique(labels))


def eval_compact(X, labels, centers, metric, cache):
    """Negative within-cluster sum of distances to the representatives (K-means objective)."""
    d = raw_distances(X, centers, metric)[np.arange(len(X)), labels]
    if isinstance(metric, str) and metric == "euclidean":
        d = d**2
    return -float(np.nansum(d))


def eval_silhouette(X, labels, centers, metric, cache):
    """Mean silhouette width (Rousseeuw, 1987)."""
    k = _n_clusters(labels)
    if not 2 <= k <= len(X) - 1:
        return -np.inf
    if isinstance(metric, str) or (callable(metric) and not isinstance(metric, FittedMetric)):
        try:
            return float(silhouette_score(X, labels, metric=metric))
        except ValueError:
            if not isinstance(metric, str):
                raise
    D = _square_distances(X, metric)
    D[~np.isfinite(D)] = np.nanmax(np.where(np.isfinite(D), D, 0.0)) if D.size else 0.0
    return float(silhouette_score(D, labels, metric="precomputed"))


def eval_xie_beni(X, labels, centers, metric, cache):
    """Negative Xie-Beni index (compactness over minimal representative separation)."""
    used = np.unique(labels)
    if len(used) < 2:
        return -np.inf
    sse = ((X - centers[labels]) ** 2).sum()
    sep = pdist(centers[used], "sqeuclidean").min()
    if sep <= 0:
        return -np.inf
    return -float(sse / (len(X) * sep))


def _knn_brute(X, L, metric, chunk=512):
    out = np.empty((len(X), L), dtype=np.intp)
    for start in range(0, len(X), chunk):
        D = pairwise(X[start:start + chunk], X, metric)
        rows = np.arange(len(D))
        D[rows, start + rows] = -np.inf  # self first, then removed
        out[start:start + chunk] = np.argsort(D, axis=1, kind="stable")[:, 1:L + 1]
    return out


def eval_connectivity(X, labels, centers, metric, cache, n_neighbors=10):
    """Negative connectivity (Handl et al., 2005): penalty for neighbours in other clusters."""
    L = min(n_neighbors, len(X) - 1)
    if L < 1:
        return 0.0
    key = ("knn", L)
    if key not in cache:
        neighbors = None
        if not isinstance(metric, FittedMetric):
            try:
                nn = NearestNeighbors(n_neighbors=L + 1, metric=metric).fit(X)
                neighbors = nn.kneighbors(X, return_distance=False)[:, 1:]
            except ValueError:
                if not isinstance(metric, str):
                    raise
        cache[key] = neighbors if neighbors is not None else _knn_brute(X, L, metric)
    neighbors = cache[key]
    penalty = (labels[neighbors] != labels[:, None]) / np.arange(1, L + 1)
    return -float(penalty.sum())


def _gaussian_log_likelihood(X, labels, centers):
    n, d = X.shape
    used, sizes = np.unique(labels, return_counts=True)
    k = len(used)
    if n <= k:
        return -np.inf, k
    sse = ((X - centers[labels]) ** 2).sum()
    variance = max(sse / (d * (n - k)), 1e-12)
    ll = (sizes * np.log(sizes / n)).sum() - n * d / 2 * np.log(2 * np.pi * variance) - d * (n - k) / 2
    return float(ll), k


def eval_bic(X, labels, centers, metric, cache):
    """Bayesian information criterion of a spherical Gaussian model (as in X-means)."""
    ll, k = _gaussian_log_likelihood(X, labels, centers)
    n_params = (k - 1) + k * X.shape[1] + 1
    return ll - n_params / 2 * np.log(len(X))


def eval_aic(X, labels, centers, metric, cache):
    """Akaike information criterion of a spherical Gaussian model."""
    ll, k = _gaussian_log_likelihood(X, labels, centers)
    n_params = (k - 1) + k * X.shape[1] + 1
    return ll - n_params


def eval_calinski_harabasz(X, labels, centers, metric, cache):
    """Calinski-Harabasz variance ratio."""
    if not 2 <= _n_clusters(labels) <= len(X) - 1:
        return -np.inf
    return float(calinski_harabasz_score(X, labels))


def eval_davies_bouldin(X, labels, centers, metric, cache):
    """Negative Davies-Bouldin index."""
    if not 2 <= _n_clusters(labels) <= len(X) - 1:
        return -np.inf
    return -float(davies_bouldin_score(X, labels))


def _lloyd(X, k, rng, metric="euclidean", max_iter=50):
    """Plain k-means (k-means++ seeding, mean update) used by the gap and stability indices."""
    centers = init_kmeans_plus_plus(X, k, rng, metric)
    labels = np.argmin(pairwise(X, centers, metric), axis=1)
    for _ in range(max_iter):
        for j in range(k):
            if np.any(labels == j):
                centers[j] = X[labels == j].mean(axis=0)
        new = np.argmin(pairwise(X, centers, metric), axis=1)
        if np.array_equal(new, labels):
            break
        labels = new
    return labels, centers


def _log_within_dispersion(X, labels):
    W = sum(((X[labels == c] - X[labels == c].mean(axis=0)) ** 2).sum() for c in np.unique(labels))
    return float(np.log(max(W, 1e-300)))


def eval_gap(X, labels, centers, metric, cache, n_references=10):
    """Gap statistic: expected minus observed log within-cluster dispersion.

    The expectation is over ``n_references`` uniform data sets in the bounding
    box of ``X``, each clustered by k-means with the same number of clusters
    (cached per number of clusters for one ``fit``).
    """
    k = _n_clusters(labels)
    key = ("gap", k, n_references)
    if key not in cache:
        lo, hi = X.min(axis=0), X.max(axis=0)
        values = []
        for b in range(n_references):
            rng = np.random.default_rng(b)
            Z = rng.uniform(lo, hi, size=X.shape)
            ref_labels, _ = _lloyd(Z, k, rng)
            values.append(_log_within_dispersion(Z, ref_labels))
        cache[key] = float(np.mean(values))
    return cache[key] - _log_within_dispersion(X, labels)


def _distance_matrix(X, metric, cache):
    if "distance_matrix" not in cache:
        D = _square_distances(X, metric)
        D[~np.isfinite(D)] = np.inf
        cache["distance_matrix"] = D
    return cache["distance_matrix"]


def eval_dunn(X, labels, centers, metric, cache):
    """Dunn index: smallest between-cluster distance over the largest cluster diameter.

    Needs the full ``n x n`` distance matrix (cached for one ``fit``).
    """
    used = np.unique(labels)
    if len(used) < 2:
        return -np.inf
    D = _distance_matrix(X, metric, cache)
    groups = [np.flatnonzero(labels == c) for c in used]
    diameter = max(D[np.ix_(g, g)].max() for g in groups)
    separation = min(D[np.ix_(a, b)].min() for i, a in enumerate(groups) for b in groups[i + 1:])
    if diameter <= 0:
        return np.inf if separation > 0 else -np.inf
    return float(separation / diameter)


def eval_pbm(X, labels, centers, metric, cache):
    """PBM index ``(E_1 / (K E_K) * D_K)^2`` (Pakhira, Bandyopadhyay & Maulik, 2004)."""
    used = np.unique(labels)
    K = len(used)
    if K < 2:
        return -np.inf
    e1 = float(pairwise(X, X.mean(axis=0)[None, :], metric).sum())
    ek = float(pairwise(X, centers, metric)[np.arange(len(X)), labels].sum())
    dk = float(np.max(pairwise(centers[used], centers[used], metric)))
    if ek <= 0:
        return np.inf
    return float((e1 / (K * ek) * dk) ** 2)


def eval_s_dbw(X, labels, centers, metric, cache):
    """Negative S_Dbw: scattering plus between-cluster density (Halkidi & Vazirgiannis, 2001)."""
    used = np.unique(labels)
    K = len(used)
    if K < 2:
        return -np.inf
    norm_total = np.linalg.norm(X.var(axis=0))
    sigma = [np.linalg.norm(X[labels == c].var(axis=0)) for c in used]
    scat = float(np.mean(sigma) / norm_total) if norm_total > 0 else 0.0
    stdev = np.sqrt(np.sum(sigma)) / K
    reps = centers[used]

    def density(point, members):
        return int((np.linalg.norm(members - point, axis=1) <= stdev).sum())

    dens = 0.0
    for a in range(K):
        for b in range(a + 1, K):
            members = X[(labels == used[a]) | (labels == used[b])]
            top = max(density(reps[a], members), density(reps[b], members))
            if top > 0:
                dens += 2 * density((reps[a] + reps[b]) / 2, members) / top
    dens /= K * (K - 1)
    return -(scat + dens)


def eval_stability(X, labels, centers, metric, cache, n_resamples=10, fraction=0.8):
    """Mean adjusted Rand index between the partition and k-means partitions of subsamples.

    Each of ``n_resamples`` subsamples (``fraction`` of the objects) is
    clustered by k-means with the same number of clusters and distance; all
    objects are then assigned to the nearest subsample representative.
    """
    used = np.unique(labels)
    k = len(used)
    if k < 2:
        return -np.inf
    m = max(k, int(round(fraction * len(X))))
    scores = []
    for b in range(n_resamples):
        rng = np.random.default_rng(b)
        idx = rng.choice(len(X), size=m, replace=False)
        _, sub_centers = _lloyd(X[idx], k, rng, metric)
        other = np.argmin(pairwise(X, sub_centers, metric), axis=1)
        scores.append(adjusted_rand_score(labels, other))
    return float(np.mean(scores))



def _assigned_view(X, labels, cache):
    """Objects with a cluster label (>= 0), their labels and their distance matrix."""
    labels = np.asarray(labels)
    keep = labels >= 0
    if keep.all():
        return X, labels, lambda metric: _distance_matrix(X, metric, cache), None
    idx = np.flatnonzero(keep)
    return (X[idx], labels[idx],
            lambda metric: _distance_matrix(X, metric, cache)[np.ix_(idx, idx)], idx)


def _indicator(labels, used):
    return (labels[:, None] == used[None, :]).astype(np.float64)


def eval_generalized_dunn(X, labels, centers, metric, cache):
    """Generalized Dunn index gD33 of Bezdek & Pal (1998): min average linkage / max Delta_3.

    ``delta_3(A, B)`` is the mean distance between the members of ``A`` and
    ``B``; ``Delta_3(A) = 2 mean_{x in A} d(x, mean(A))``. Objects labelled -1
    are ignored. Needs the full distance matrix (cached for one ``fit``).
    """
    X, labels, matrix, _ = _assigned_view(X, labels, cache)
    used = np.unique(labels)
    if len(used) < 2:
        return -np.inf
    D = matrix(metric)
    M = _indicator(labels, used)
    sizes = M.sum(axis=0)
    with np.errstate(invalid="ignore"):
        linkage_mean = (M.T @ np.where(np.isfinite(D), D, 0.0) @ M) / np.outer(sizes, sizes)
    np.fill_diagonal(linkage_mean, np.inf)
    separation = float(linkage_mean.min())
    diameter = max(
        2.0 * float(np.mean(pairwise(X[labels == c], X[labels == c].mean(axis=0)[None, :],
                                     metric)))
        for c in used
    )
    if diameter <= 0:
        return np.inf if separation > 0 else -np.inf
    return separation / diameter


def eval_cop(X, labels, centers, metric, cache):
    """Negative COP index (Gurrutxaga et al., 2010).

    ``COP = 1/n sum_k |C_k| intra_k / inter_k`` with ``intra_k`` the mean
    distance of the members to their centroid and ``inter_k`` the smallest,
    over objects outside ``C_k``, of their largest distance to a member of
    ``C_k``. Objects labelled -1 are ignored.
    """
    X, labels, matrix, _ = _assigned_view(X, labels, cache)
    used = np.unique(labels)
    if len(used) < 2:
        return -np.inf
    D = matrix(metric)
    total = 0.0
    for c in used:
        inside = labels == c
        intra = float(np.mean(pairwise(X[inside], X[inside].mean(axis=0)[None, :], metric)))
        inter = float(D[np.ix_(~inside, inside)].max(axis=1).min())
        if inter <= 0:
            return -np.inf
        total += inside.sum() * intra / inter
    return -total / len(X)


def eval_c_index(X, labels, centers, metric, cache):
    """Negative C-index (Hubert & Levin, 1976): ``(S_w - S_min) / (S_max - S_min)``.

    ``S_w`` is the sum of the ``N_w`` within-cluster pair distances and
    ``S_min`` / ``S_max`` the sums of the ``N_w`` smallest / largest of all pair
    distances. Objects labelled -1 are ignored. Needs the full distance matrix.
    """
    X, labels, matrix, idx = _assigned_view(X, labels, cache)
    used, sizes = np.unique(labels, return_counts=True)
    n_within = int((sizes * (sizes - 1) // 2).sum())
    if len(used) < 2 or n_within == 0:
        return -np.inf
    D = matrix(metric)
    iu = np.triu_indices(len(X), k=1)
    pairs = D[iu]
    key = ("c_index_sorted",) if idx is None else None
    if key is not None and key in cache:
        cumulative = cache[key]
    else:
        cumulative = np.cumsum(np.sort(np.where(np.isfinite(pairs), pairs, np.finfo(float).max)))
        if key is not None:
            cache[key] = cumulative
    same = labels[iu[0]] == labels[iu[1]]
    s_w = float(pairs[same].sum())
    s_min = float(cumulative[n_within - 1])
    s_max = float(cumulative[-1] - (cumulative[-n_within - 1] if n_within < len(pairs) else 0.0))
    if s_max <= s_min:
        return 0.0
    return -(s_w - s_min) / (s_max - s_min)


def eval_simplified_silhouette(X, labels, centers, metric, cache):
    """Mean simplified silhouette: ``a`` and ``b`` are distances to representatives.

    ``a_i = d(x_i, c_{l(i)})`` and ``b_i`` the distance to the nearest other
    representative; costs ``O(nk)``. Objects labelled -1 are ignored.
    """
    labels = np.asarray(labels)
    keep = labels >= 0
    X, labels = X[keep], labels[keep]
    used = np.unique(labels)
    if not 2 <= len(used) <= len(X) - 1:
        return -np.inf
    D = pairwise(X, centers[used], metric)
    own = np.searchsorted(used, labels)
    rows = np.arange(len(X))
    a = D[rows, own]
    D[rows, own] = np.inf
    b = D.min(axis=1)
    top = np.maximum(a, b)
    with np.errstate(invalid="ignore", divide="ignore"):
        s = np.where(top > 0, (b - a) / top, 0.0)
    s = np.where(np.isfinite(s), s, 0.0)
    return float(s.mean())


EVALUATION = Registry("evaluate clusters", family="cluster", parameter="evaluation", optional=True)
EVALUATION.add("compact", eval_compact, ("compactness", "sse", "inertia"),
               description="Negative within-cluster sum of (squared Euclidean) distances.",
               source="k-means objective", reference=_DKE)
EVALUATION.add("silhouette", eval_silhouette, ("silhou",),
               description="Mean silhouette width.", source="Rousseeuw (1987)",
               reference="Rousseeuw (1987), Silhouettes, J. Comput. Appl. Math. 20:53-65.")
EVALUATION.add("xb", eval_xie_beni, ("xie_beni",),
               description="Negative Xie-Beni index: compactness over minimal separation of "
                           "representatives.", source="Xie & Beni (1991)",
               reference="Xie & Beni (1991), A validity measure for fuzzy clustering, IEEE "
                         "TPAMI 13(8):841-847.")
EVALUATION.add("connectivity", eval_connectivity, ("conn",),
               description="Negative connectivity: penalty for the 10 nearest neighbours that "
                           "fall in other clusters.", source="Handl et al. (2005)",
               reference="Handl, Knowles & Kell (2005), Computational cluster validation in "
                         "post-genomic data analysis, Bioinformatics 21(15):3201-3212.")
EVALUATION.add("bic", eval_bic,
               description="Bayesian information criterion of a spherical Gaussian mixture.",
               source="X-means", reference="Pelleg & Moore (2000), ICML 2000:727-734.")
EVALUATION.add("aic", eval_aic,
               description="Akaike information criterion of a spherical Gaussian mixture.",
               source="Akaike (1974)",
               reference="Akaike (1974), A new look at the statistical model identification, "
                         "IEEE Trans. Autom. Control 19(6):716-723.")
EVALUATION.add("calinski_harabasz", eval_calinski_harabasz, ("ch",),
               description="Ratio of between- to within-cluster dispersion.",
               source="Calinski & Harabasz (1974)",
               reference="Calinski & Harabasz (1974), A dendrite method for cluster analysis, "
                         "Commun. Stat. 3(1):1-27.")
EVALUATION.add("davies_bouldin", eval_davies_bouldin, ("db",),
               description="Negative Davies-Bouldin index.", source="Davies & Bouldin (1979)",
               reference="Davies & Bouldin (1979), A cluster separation measure, IEEE TPAMI "
                         "1(2):224-227.")
EVALUATION.add("gap", eval_gap, ("gap_statistic",),
               description="Gap statistic against uniform reference data (gap_references "
                           "k-means runs per number of clusters).",
               source="Tibshirani et al. (2001)",
               reference="Tibshirani, Walther & Hastie (2001), Estimating the number of "
                         "clusters in a data set via the gap statistic, JRSS B 63(2):411-423.",
               search={"gap_references": [5, 10, 20]})
EVALUATION.add("dunn", eval_dunn,
               description="Smallest between-cluster distance over largest diameter "
                           "(O(n^2) memory).", source="Dunn (1974)",
               reference="Dunn (1974), Well-separated clusters and optimal fuzzy partitions, J. "
                         "Cybernetics 4(1):95-104.")
EVALUATION.add("pbm", eval_pbm, ("i_index",),
               description="PBM index (E1 / (K EK) * DK)^2.", source="PBM",
               reference="Pakhira, Bandyopadhyay & Maulik (2004), Validity index for crisp and "
                         "fuzzy clusters, Pattern Recognit. 37(3):487-501.")
EVALUATION.add("s_dbw", eval_s_dbw, ("sdbw",),
               description="Negative S_Dbw: within-cluster scattering plus between-cluster "
                           "density.", source="Halkidi & Vazirgiannis (2001)",
               reference="Halkidi & Vazirgiannis (2001), Clustering validity assessment: "
                         "finding the optimal partitioning of a data set, ICDM 2001:187-194.")
EVALUATION.add("stability", eval_stability, ("bootstrap_stability",),
               description="Mean adjusted Rand index against k-means partitions of 10 "
                           "subsamples of 80% of the objects.",
               source="Ben-Hur et al. (2002)",
               reference="Ben-Hur, Elisseeff & Guyon (2002), A stability based method for "
                         "discovering structure in clustered data, PSB 2002:6-17.")
EVALUATION.add("generalized_dunn", eval_generalized_dunn, ("gdunn", "gd33", "dunn33"),
               description="Generalized Dunn index gD33: smallest average-linkage distance "
                           "between clusters over the largest doubled mean distance to the "
                           "centroid (O(n^2) memory).",
               source="Bezdek & Pal (1998)",
               reference="Bezdek & Pal (1998), Some new indexes of cluster validity, IEEE Trans. "
                         "Syst. Man Cybern. B 28(3):301-315.")
EVALUATION.add("cop", eval_cop, ("cop_index",),
               description="Negative COP index: mean distance to the centroid over the "
                           "farthest-neighbour distance to the nearest other object, weighted "
                           "by cluster size (O(n^2) memory).",
               source="Gurrutxaga et al. (2010)",
               reference="Gurrutxaga, Albisua, Arbelaitz, Martin, Muguerza, Perez & Perona "
                         "(2010), SEP/COP: an efficient method to find the best partition in "
                         "hierarchical clustering based on a new cluster validity index, "
                         "Pattern Recognit. 43(10):3364-3373.")
EVALUATION.add("c_index", eval_c_index, ("cindex",),
               description="Negative C-index: within-cluster pair distances relative to the "
                           "smallest and largest possible sums (O(n^2) memory).",
               source="Hubert & Levin (1976)",
               reference="Hubert & Levin (1976), A general statistical framework for assessing "
                         "categorical clustering in free recall, Psychol. Bull. "
                         "83(6):1072-1080.")
EVALUATION.add("simplified_silhouette", eval_simplified_silhouette,
               ("simple_silhouette", "centroid_silhouette"),
               description="Mean silhouette with distances to the representatives instead of "
                           "average distances to the members (O(nk)).",
               source="Simplified silhouette",
               reference="Vendramin, Campello & Hruschka (2010), Relative clustering validity "
                         "criteria: a comparative overview, Stat. Anal. Data Min. "
                         "3(4):209-235.")


#: Estimator parameters forwarded to parametrised components, by component.
COMPONENT_PARAMETERS = {
    ("evaluation", "gap"): {"gap_references": "n_references"},
    ("assignment", "trimmed"): {"trim_fraction": "trim_fraction"},
    ("split_decision", "gmeans"): {"gmeans_alpha": "alpha"},
    ("split_decision", "duda_hart"): {"split_alpha": "alpha"},
    ("split_decision", "pseudo_t2"): {"split_alpha": "alpha"},
    ("split_decision", "beale"): {"split_alpha": "alpha"},
    ("assignment", "noise_cluster"): {"noise_distance": "delta", "noise_factor": "factor"},
    ("update", "lp_center"): {"minkowski_p": "p"},
}


def bind(component, registry_parameter, name, estimator):
    """Bind estimator parameters (e.g. ``gap_references``) to a parametrised component."""
    params = COMPONENT_PARAMETERS.get((registry_parameter, name))
    if not params:
        return component
    return functools.partial(component, **{kw: getattr(estimator, p) for p, kw in params.items()})
