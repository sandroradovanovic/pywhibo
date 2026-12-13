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

#: Initializations that do not use the random state (one run is enough).
DETERMINISTIC_INITIALIZATIONS = {"kkz", "quantile", "ccia", "pca", "gmeans", "agnes", "ward", "diana"}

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

#: Estimator parameters forwarded to parametrised components, by component.
COMPONENT_PARAMETERS = {
    ("evaluation", "gap"): {"gap_references": "n_references"},
    ("assignment", "trimmed"): {"trim_fraction": "trim_fraction"},
    ("split_decision", "gmeans"): {"gmeans_alpha": "alpha"},
}


def bind(component, registry_parameter, name, estimator):
    """Bind estimator parameters (e.g. ``gap_references``) to a parametrised component."""
    params = COMPONENT_PARAMETERS.get((registry_parameter, name))
    if not params:
        return component
    return functools.partial(component, **{kw: getattr(estimator, p) for p, kw in params.items()})
