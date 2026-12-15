"""Reusable components (RCs) for the generic nearest-neighbour algorithm.

Sub-problems of the generic k-NN:

* Normalize data           - the clustering normalizations (``none``, ``z``, ``minmax``, ...)
* Weight features          - ``mutual_information``, ``relief``
* Measure distance         - ``euclidean``, ``manhattan``, ``chebyshev``, ``minkowski``,
                             ``mahalanobis``, ``cosine``, ``ivanovic``,
                             ``ivanovic_squared``, ...
* Select prototypes        - ``enn``, ``renn``, ``allknn`` (editing), ``cnn`` (condensing)
* Generate prototypes      - ``cluster_centres``, ``lvq1``
* Define neighbourhood     - ``k``, ``radius``, ``adaptive``
* Weight votes             - ``uniform``, ``inverse_distance``, kernels, ``dudani``, ``optimal``

Component signatures (all can be replaced by a user callable)::

    weights = vote_weighting(distances, mask, bandwidth, n_features)
    keep = prototype_selection(X, y, space, n_neighbors, rng)        # indices to keep
    prototypes, labels = prototype_generation(X, y, n_prototypes, rng)
    feature_weights = feature_weighting(X, y, is_classifier, rng)

``distances`` and ``mask`` have shape ``(n_queries, n_neighbours)``; each row
is sorted by distance and ``mask`` marks the neighbours that vote.
``bandwidth`` has shape ``(n_queries,)``: the distance to the (k+1)-th
neighbour (or the radius) that kernels use to scale distances.
"""

from __future__ import annotations

import numpy as np
from scipy.spatial.distance import cdist

from .._registry import Registry

# ---------------------------------------------------------------------------
# Normalize data (reuses the clustering components)
# ---------------------------------------------------------------------------

try:  # the clustering normalizations, shared by both families
    from ..cluster._components import NORMALIZATION as _CLUSTER_NORMALIZATION
    from ..cluster._components import normalization_fit as _cluster_fit
    from ..cluster._components import normalization_transform as _cluster_transform
except ImportError:  # pragma: no cover - defensive
    _CLUSTER_NORMALIZATION = None

_NORMALIZATION_TEXT = {
    "none": "Raw attribute values.",
    "z": "Standardize to zero mean and unit standard deviation.",
    "minmax": "Rescale to [0, 1] by minimum and range.",
    "l1": "Divide by the column L1 norm.",
    "l2": "Divide by the column L2 norm.",
    "linf": "Divide by the column maximal absolute value.",
    "mean": "Center on the mean and divide by the range.",
    "decimal_scaling": "Divide by the smallest power of ten above the maximal absolute value.",
    "sigmoid": "Squash z-scores with a sigmoid into (-1, 1).",
    "softmax": "Squash z-scores with the logistic function into (0, 1).",
    "non_monotonic": "Gaussian of the distance to the column maximum.",
    "comprehensive": "1 - exp(-|x - min| / range).",
}


class _Normalizer:
    """Fit/transform pair of a normalization component."""

    def __init__(self, name):
        self.name = name

    def fit(self, X):
        if _CLUSTER_NORMALIZATION is not None:
            return _cluster_fit(self.name, X)
        if self.name == "z":  # pragma: no cover - fallback only
            std = X.std(axis=0, ddof=1) if len(X) > 1 else np.ones(X.shape[1])
            return {"center": X.mean(axis=0), "scale": np.where(std > 1e-12, std, 1.0)}
        return {}  # pragma: no cover

    def transform(self, X, params):
        if _CLUSTER_NORMALIZATION is not None:
            return _cluster_transform(X, params)
        if "center" in params:  # pragma: no cover
            return (X - params["center"]) / params["scale"]
        return X  # pragma: no cover


NORMALIZATION = Registry("normalize data", family="neighbors", parameter="normalization")
if _CLUSTER_NORMALIZATION is not None:
    for _info in _CLUSTER_NORMALIZATION:
        _key = _CLUSTER_NORMALIZATION.canonical(_info.name)
        NORMALIZATION.add(
            _key, _Normalizer(_key), _info.aliases,
            description=_info.description or _NORMALIZATION_TEXT.get(_key, ""),
            source=_info.source or "WhiBo clustering",
            reference=_info.reference or "Vukicevic et al. (2012), IEEE CIBCB.",
        )
else:  # pragma: no cover
    NORMALIZATION.add("none", _Normalizer("none"), description="Raw attribute values.")
    NORMALIZATION.add("z", _Normalizer("z"), description=_NORMALIZATION_TEXT["z"])


# ---------------------------------------------------------------------------
# Measure distance
# ---------------------------------------------------------------------------

DISTANCE = Registry("measure distance", family="neighbors", parameter="distance")
_DISTANCES = [
    ("euclidean", "euclidean", (), "Euclidean (L2) distance.", "k-NN",
     "Cover & Hart (1967), IEEE Trans. Inf. Theory 13:21-27.", {}),
    ("squared_euclidean", "sqeuclidean", ("sqeuclidean",),
     "Squared Euclidean distance (same neighbours as Euclidean, different kernel scale).",
     "k-NN", "Cover & Hart (1967), IEEE Trans. Inf. Theory 13:21-27.", {}),
    ("manhattan", "cityblock", ("cityblock", "city_block", "l1"), "Manhattan (L1) distance.",
     "k-NN", "Cover & Hart (1967), IEEE Trans. Inf. Theory 13:21-27.", {}),
    ("chebyshev", "chebyshev", ("linf", "maximum"), "Chebyshev (L-infinity) distance.",
     "k-NN", "Cover & Hart (1967), IEEE Trans. Inf. Theory 13:21-27.", {}),
    ("minkowski", "minkowski", (), "Minkowski distance of order p.", "kknn",
     "Hechenbichler & Schliep (2004), LMU SFB 386 Discussion Paper 399.", {"p": [1, 1.5, 3]}),
    ("mahalanobis", "mahalanobis", ("maha",),
     "Mahalanobis distance with the training covariance (pseudo-inverse).", "Mahalanobis (1936)",
     "Mahalanobis (1936), Proc. Natl. Inst. Sci. India 2:49-55.", {}),
    ("canberra", "canberra", (), "Canberra distance (weighted L1).", "Lance & Williams (1966)",
     "Lance & Williams (1966), Computer Journal 9:60-64.", {}),
    ("cosine", "cosine", (), "One minus the cosine similarity.", "Information retrieval",
     "Salton & McGill (1983), Introduction to Modern Information Retrieval.", {}),
    ("correlation", "correlation", ("pearson",), "One minus the Pearson correlation.",
     "Gene expression", "Eisen et al. (1998), PNAS 95:14863-14868.", {}),
    ("sorensen", "braycurtis", ("braycurtis", "bray_curtis"), "Bray-Curtis (Sorensen) distance.",
     "Ecology", "Bray & Curtis (1957), Ecological Monographs 27:325-349.", {}),
]
for _name, _metric, _aliases, _desc, _src, _ref, _search in _DISTANCES:
    DISTANCE.add(_name, _metric, _aliases, description=_desc, source=_src, reference=_ref,
                 search=_search)

from ..cluster._components import DISTANCE as _CLUSTER_DISTANCE  # noqa: E402
from ..cluster._components import (  # noqa: E402,F401
    IVANOVIC_DISTANCES,
    ivanovic_coefficients,
    resolve_ivanovic_order,
)

for _name in IVANOVIC_DISTANCES:
    _info = _CLUSTER_DISTANCE.info(_name)
    DISTANCE.add(_name, _name, _info.aliases, description=_info.description,
                 source=_info.source, reference=_info.reference)

#: Metrics that scikit-learn's tree-based NearestNeighbors handles natively.
_SKLEARN_METRICS = {"euclidean", "cityblock", "chebyshev", "minkowski"}

#: Cap on the number of entries of one distance block.
_BLOCK = 2_000_000


class Space:
    """Distance computations of a fitted metric (scipy name or callable)."""

    def __init__(self, metric, p=2.0, VI=None, w=None):
        self.metric = metric
        self.kwargs = {}
        if isinstance(metric, str) and metric in IVANOVIC_DISTANCES:
            # weighted city-block (I-distance) or squared Euclidean (I2-distance)
            self.metric = "sqeuclidean" if IVANOVIC_DISTANCES[metric] else "cityblock"
            self.kwargs["w"] = np.asarray(w, dtype=float)
        elif metric == "minkowski":
            self.kwargs["p"] = p
        elif metric == "mahalanobis":
            self.kwargs["VI"] = VI

    def cdist(self, A, B):
        D = cdist(A, B, metric=self.metric, **self.kwargs)
        D[~np.isfinite(D)] = np.inf
        return D

    def _sklearn_name(self):
        if isinstance(self.metric, str) and "w" not in self.kwargs:
            if self.metric in _SKLEARN_METRICS:
                return self.metric
            if self.metric == "sqeuclidean":
                return "euclidean"
        return None

    def kneighbors(self, Q, R, k, exclude_self=False):
        """``(distances, indices)`` of the ``k`` nearest rows of ``R`` for each row of ``Q``.

        With ``exclude_self``, ``Q`` is ``R`` and each row's own index is skipped
        (leave-one-out). Rows are sorted by distance, ties by index.
        """
        n_ref = R.shape[0] - (1 if exclude_self else 0)
        k = int(min(k, n_ref))
        if k <= 0:
            return np.zeros((len(Q), 0)), np.zeros((len(Q), 0), dtype=np.intp)
        name = self._sklearn_name()
        if name is not None:
            from sklearn.neighbors import NearestNeighbors

            p = self.kwargs.get("p", 2)
            nn = NearestNeighbors(n_neighbors=k, metric=name, p=p).fit(R)
            D, I = nn.kneighbors(None if exclude_self else Q, n_neighbors=k)
            if self.metric == "sqeuclidean":
                D = D**2
            return D, I.astype(np.intp)
        D_out = np.empty((len(Q), k))
        I_out = np.empty((len(Q), k), dtype=np.intp)
        step = max(1, _BLOCK // max(R.shape[0], 1))
        for start in range(0, len(Q), step):
            D = self.cdist(Q[start:start + step], R)
            rows = np.arange(D.shape[0])
            if exclude_self:
                D[rows, start + rows] = np.inf
            if k < D.shape[1]:
                part = np.argpartition(D, k - 1, axis=1)[:, :k]
            else:
                part = np.broadcast_to(np.arange(D.shape[1]), D.shape).copy()
            dist = np.take_along_axis(D, part, axis=1)
            order = np.lexsort((part, dist), axis=1)
            I_out[start:start + step] = np.take_along_axis(part, order, axis=1)
            D_out[start:start + step] = np.take_along_axis(dist, order, axis=1)
        return D_out, I_out


# ---------------------------------------------------------------------------
# Define neighbourhood (implemented by the estimator; the registry names the options)
# ---------------------------------------------------------------------------

NEIGHBOURHOOD = Registry("define neighbourhood", family="neighbors", parameter="neighbourhood")
NEIGHBOURHOOD.add(
    "k", "k", ("knn", "k_nearest", "fixed"),
    description="The n_neighbors nearest prototypes vote.",
    source="k-NN", reference="Cover & Hart (1967), IEEE Trans. Inf. Theory 13:21-27.",
    search={"n_neighbors": [1, 3, 5, 7, 9, 15]},
)
NEIGHBOURHOOD.add(
    "radius", "radius", ("fixed_radius", "parzen"),
    description="All prototypes within the radius vote; a query with none inside falls back "
                "to its n_neighbors nearest.",
    source="Radius neighbours", reference="Fix & Hodges (1951), USAF School of Aviation "
                                          "Medicine, Report 4.",
    search={"radius": [0.5, 1.0, 2.0, 4.0]},
)
NEIGHBOURHOOD.add(
    "adaptive", "adaptive", ("local_k", "locally_adaptive"),
    description="Each prototype gets its own k (1..n_neighbors), the one with the best "
                "leave-one-out accuracy around it; a query uses the k of its nearest "
                "prototype.",
    source="Locally adaptive k-NN",
    reference="Wettschereck & Dietterich (1994), NIPS 6:184-191.",
    search={"n_neighbors": [5, 10, 20]},
)


# ---------------------------------------------------------------------------
# Weight votes
# ---------------------------------------------------------------------------


def _inverse(distances, mask, power):
    with np.errstate(divide="ignore"):
        w = 1.0 / distances**power
    zero = (distances == 0) & mask
    exact = zero.any(axis=1)
    w[exact] = zero[exact].astype(float)  # exact matches take all the vote (as scikit-learn)
    return w


def uniform_weights(distances, mask, bandwidth, n_features):
    """Every neighbour has one vote."""
    return np.ones_like(distances)


def inverse_distance_weights(distances, mask, bandwidth, n_features):
    """Vote ``1 / d``; exact matches take the whole vote."""
    return _inverse(distances, mask, 1.0)


def inverse_squared_weights(distances, mask, bandwidth, n_features):
    """Vote ``1 / d^2`` (Shepard); exact matches take the whole vote."""
    return _inverse(distances, mask, 2.0)


def _scaled(distances, bandwidth):
    # As kknn: scale by the (k+1)-th distance and keep every weight positive.
    u = distances / np.maximum(bandwidth, 1e-6)[:, None]
    return np.clip(u, 1e-6, 1.0 - 1e-6)


def _kernel(fn):
    def weights(distances, mask, bandwidth, n_features):
        return fn(_scaled(distances, bandwidth))

    weights.needs_bandwidth = True
    weights.__doc__ = f"Kernel vote; distances scaled by the (k+1)-th neighbour ({fn.__name__})."
    return weights


def _gaussian(u):
    return np.exp(-0.5 * u**2) / np.sqrt(2 * np.pi)


def _epanechnikov(u):
    return 0.75 * (1 - u**2)


def _tricube(u):
    return 70.0 / 81.0 * (1 - u**3) ** 3


def _triangular(u):
    return 1 - u


def _biweight(u):
    return 15.0 / 16.0 * (1 - u**2) ** 2


def _cosine_kernel(u):
    return np.pi / 4 * np.cos(np.pi * u / 2)


def dudani_weights(distances, mask, bandwidth, n_features):
    """Dudani (1976): ``(d_k - d_i) / (d_k - d_1)``, 1 when all distances are equal."""
    d = np.where(mask, distances, np.nan)
    d1 = np.nanmin(d, axis=1, keepdims=True)
    dk = np.nanmax(d, axis=1, keepdims=True)
    span = dk - d1
    with np.errstate(invalid="ignore", divide="ignore"):
        w = np.where(span > 0, (dk - distances) / np.where(span > 0, span, 1.0), 1.0)
    return np.nan_to_num(w, nan=0.0)


def optimal_weights(distances, mask, bandwidth, n_features):
    """Samworth's (2012) asymptotically optimal rank weights, as kknn's "optimal" kernel.

    ``w_i = 1/k [1 + d/2 - d/(2 k^(2/d)) (i^(1+2/d) - (i-1)^(1+2/d))]`` for the
    i-th nearest of ``k`` voting neighbours in ``d`` dimensions.
    """
    k = np.maximum(mask.sum(axis=1, keepdims=True), 1).astype(float)
    i = np.arange(1, distances.shape[1] + 1, dtype=float)[None, :]
    d = float(max(n_features, 1))
    a = 1 + 2 / d
    w = (1 + d / 2 - d / (2 * k ** (2 / d)) * (i**a - (i - 1) ** a)) / k
    return np.maximum(w, 0.0)


VOTE_WEIGHTING = Registry("weight votes", family="neighbors", parameter="vote_weighting")
VOTE_WEIGHTING.add(
    "uniform", uniform_weights, ("majority", "rectangular"),
    description="Every neighbour has one vote.",
    source="k-NN", reference="Cover & Hart (1967), IEEE Trans. Inf. Theory 13:21-27.",
)
VOTE_WEIGHTING.add(
    "inverse_distance", inverse_distance_weights, ("distance", "inv"),
    description="Vote 1/d; exact matches take the whole vote.",
    source="Weighted k-NN", reference="Dudani (1976), IEEE Trans. SMC 6:325-327.",
)
VOTE_WEIGHTING.add(
    "inverse_squared", inverse_squared_weights, ("shepard",),
    description="Vote 1/d^2 (inverse distance weighting); exact matches take the whole vote.",
    source="Shepard (1968)", reference="Shepard (1968), Proc. ACM National Conference, 517-524.",
)
for _name, _fn, _aliases, _desc in [
    ("gaussian", _gaussian, ("gauss",), "Gaussian kernel"),
    ("epanechnikov", _epanechnikov, (), "Epanechnikov kernel"),
    ("tricube", _tricube, (), "Tricube kernel"),
    ("triangular", _triangular, (), "Triangular kernel"),
    ("biweight", _biweight, ("quartic",), "Biweight kernel"),
    ("cosine_kernel", _cosine_kernel, ("cos",), "Cosine kernel"),
]:
    VOTE_WEIGHTING.add(
        _name, _kernel(_fn), _aliases,
        description=f"{_desc} of the distance scaled by the (k+1)-th neighbour's distance "
                    "(or the radius).",
        source="kknn", reference="Hechenbichler & Schliep (2004), LMU SFB 386 Discussion "
                                 "Paper 399.",
    )
VOTE_WEIGHTING.add(
    "dudani", dudani_weights, ("linear",),
    description="(d_k - d_i) / (d_k - d_1): linear from 1 (nearest) to 0 (farthest voter).",
    source="Dudani (1976)", reference="Dudani (1976), IEEE Trans. SMC 6:325-327.",
)
VOTE_WEIGHTING.add(
    "optimal", optimal_weights, ("samworth",),
    description="Asymptotically optimal rank weights of Samworth (2012), kknn's default.",
    source="kknn", reference="Samworth (2012), Annals of Statistics 40:2733-2763.",
)


def needs_bandwidth(fn):
    """Whether a vote weighting needs the (k+1)-th neighbour's distance."""
    return getattr(fn, "needs_bandwidth", fn not in (
        uniform_weights, inverse_distance_weights, inverse_squared_weights, dudani_weights,
        optimal_weights,
    ))


# ---------------------------------------------------------------------------
# Select prototypes (editing and condensing)
# ---------------------------------------------------------------------------


def _loo_vote_counts(X, y, space, k):
    """Leave-one-out class vote counts of each training row among its k nearest."""
    n_classes = int(y.max()) + 1
    _, I = space.kneighbors(X, X, k, exclude_self=True)
    counts = np.zeros((len(X), n_classes))
    for c in range(I.shape[1]):
        np.add.at(counts, (np.arange(len(X)), y[I[:, c]]), 1)
    return counts


def _misclassified(X, y, space, k):
    counts = _loo_vote_counts(X, y, space, k)
    own = counts[np.arange(len(y)), y]
    return own < counts.max(axis=1)


def enn_selection(X, y, space, n_neighbors=3, rng=None):
    """Wilson's edited nearest neighbour: drop rows their k leave-one-out neighbours outvote."""
    if len(X) < 2:
        return np.arange(len(X))
    return np.flatnonzero(~_misclassified(X, y, space, n_neighbors))


def renn_selection(X, y, space, n_neighbors=3, rng=None):
    """Repeated ENN: edit until no row is removed."""
    keep = np.arange(len(X))
    for _ in range(100):
        sub = enn_selection(X[keep], y[keep], space, n_neighbors)
        if len(sub) == len(keep) or len(sub) == 0:
            break
        keep = keep[sub]
    return keep


def allknn_selection(X, y, space, n_neighbors=3, rng=None):
    """All-k-NN (Tomek, 1976): drop rows misclassified by any k from 1 to n_neighbors."""
    if len(X) < 2:
        return np.arange(len(X))
    drop = np.zeros(len(X), dtype=bool)
    for k in range(1, n_neighbors + 1):
        drop |= _misclassified(X, y, space, k)
    return np.flatnonzero(~drop)


def cnn_selection(X, y, space, n_neighbors=1, rng=None):
    """Hart's condensed nearest neighbour.

    Starts from one random row per class and passes over the data in random
    order, adding every row the current store misclassifies with 1-NN, until
    a full pass adds nothing.
    """
    rng = np.random.default_rng(rng) if not isinstance(rng, np.random.RandomState) else rng
    n = len(X)
    order = rng.permutation(n)
    in_store = np.zeros(n, dtype=bool)
    nearest = np.full(n, np.inf)
    nearest_label = np.full(n, -1)

    def add(i):
        in_store[i] = True
        d = space.cdist(X, X[i:i + 1]).ravel()
        closer = d < nearest
        nearest[closer] = d[closer]
        nearest_label[closer] = y[i]

    for c in np.unique(y):
        add(order[np.flatnonzero(y[order] == c)[0]])
    changed = True
    while changed:
        changed = False
        for i in order:
            if not in_store[i] and nearest_label[i] != y[i]:
                add(i)
                changed = True
    return np.flatnonzero(in_store)


PROTOTYPE_SELECTION = Registry("select prototypes", family="neighbors",
                               parameter="prototype_selection", optional=True)
PROTOTYPE_SELECTION.add(
    "enn", enn_selection, ("wilson", "edited"),
    description="Removes rows misclassified by their leave-one-out k nearest neighbours "
                "(noise filter).",
    source="ENN", reference="Wilson (1972), IEEE Trans. SMC 2:408-421.",
    search={"editing_neighbors": [3, 5, 7]},
)
PROTOTYPE_SELECTION.add(
    "renn", renn_selection, ("repeated_enn",),
    description="Repeats ENN until no row is removed.",
    source="RENN", reference="Tomek (1976), IEEE Trans. SMC 6:448-452.",
    search={"editing_neighbors": [3, 5, 7]},
)
PROTOTYPE_SELECTION.add(
    "allknn", allknn_selection, ("all_knn",),
    description="Removes rows misclassified by k-NN for any k from 1 to editing_neighbors.",
    source="All-k-NN", reference="Tomek (1976), IEEE Trans. SMC 6:448-452.",
    search={"editing_neighbors": [3, 5, 7]},
)
PROTOTYPE_SELECTION.add(
    "cnn", cnn_selection, ("hart", "condensed"),
    description="Keeps a consistent subset: rows the growing store misclassifies with 1-NN "
                "(condensing).",
    source="CNN", reference="Hart (1968), IEEE Trans. Inf. Theory 14:515-516.",
)


# ---------------------------------------------------------------------------
# Generate prototypes
# ---------------------------------------------------------------------------


def _seed(rng):
    return int(rng.integers(2**31 - 1)) if hasattr(rng, "integers") else int(
        rng.randint(2**31 - 1))


def cluster_centres_generation(X, y, n_prototypes=5, rng=None):
    """k-means centres of every class (``n_prototypes`` per class)."""
    from sklearn.cluster import KMeans

    rng = rng if rng is not None else np.random.default_rng()
    prototypes, labels = [], []
    for c in np.unique(y):
        Xc = X[y == c]
        k = int(min(n_prototypes, len(np.unique(Xc, axis=0))))
        if k <= 1:
            centres = Xc.mean(axis=0, keepdims=True)
        else:
            km = KMeans(n_clusters=k, n_init=3, random_state=_seed(rng)).fit(Xc)
            centres = km.cluster_centers_
        prototypes.append(centres)
        labels.append(np.full(len(centres), c))
    return np.vstack(prototypes), np.concatenate(labels)


def lvq1_generation(X, y, n_prototypes=5, rng=None, epochs=30, learning_rate=0.3):
    """LVQ1: per-class k-means centres moved toward same-class and away from other rows.

    The learning rate decays linearly to zero over ``epochs`` passes in random
    order; the nearest prototype is found with the Euclidean distance.
    """
    rng = rng if rng is not None else np.random.default_rng()
    P, labels = cluster_centres_generation(X, y, n_prototypes, rng)
    P = P.copy()
    total = epochs * len(X)
    step = 0
    for _ in range(epochs):
        for i in rng.permutation(len(X)):
            lr = learning_rate * (1 - step / total)
            step += 1
            j = int(np.argmin(((P - X[i]) ** 2).sum(axis=1)))
            sign = 1.0 if labels[j] == y[i] else -1.0
            P[j] += sign * lr * (X[i] - P[j])
    return P, labels


PROTOTYPE_GENERATION = Registry("generate prototypes", family="neighbors",
                                parameter="prototype_generation", optional=True)
PROTOTYPE_GENERATION.add(
    "cluster_centres", cluster_centres_generation, ("cluster_centers", "kmeans", "centroids"),
    description="Replaces each class by the centres of a k-means clustering of its rows.",
    source="Prototype NN", reference="Hastie, Tibshirani & Friedman (2009), Elements of "
                                     "Statistical Learning, sec. 13.2.1.",
    search={"n_prototypes": [1, 3, 5, 10]},
)
PROTOTYPE_GENERATION.add(
    "lvq1", lvq1_generation, ("lvq",),
    description="Learning vector quantization 1 started from the per-class k-means centres.",
    source="LVQ1", reference="Kohonen (1990), Proc. IEEE 78:1464-1480.",
    search={"n_prototypes": [1, 3, 5, 10]},
)


# ---------------------------------------------------------------------------
# Weight features
# ---------------------------------------------------------------------------


def _normalise_weights(w):
    w = np.clip(np.nan_to_num(np.asarray(w, dtype=float)), 0.0, None)
    if w.sum() <= 0:
        return np.ones_like(w)
    return w / w.mean()


def mutual_information_weights(X, y, is_classifier=True, rng=None):
    """Mutual information of every feature with the target, rescaled to mean 1."""
    from sklearn.feature_selection import mutual_info_classif, mutual_info_regression

    fn = mutual_info_classif if is_classifier else mutual_info_regression
    n_neighbors = int(max(1, min(3, len(X) - 1)))
    return _normalise_weights(fn(X, y, n_neighbors=n_neighbors, random_state=_seed(rng)))


def relief_weights(X, y, is_classifier=True, rng=None, n_neighbors=10, max_samples=500):
    """ReliefF (Kononenko, 1994) on min-max scaled features, rescaled to mean 1.

    Uses up to ``max_samples`` random rows, their ``n_neighbors`` nearest hits
    and nearest misses of every other class (Manhattan distance), weighted by
    the class priors. Classification only.
    """
    if not is_classifier:
        raise ValueError("feature_weighting='relief' needs class labels; use "
                         "'mutual_information' for regression.")
    span = np.ptp(X, axis=0)
    Xs = (X - X.min(axis=0)) / np.where(span > 0, span, 1.0)
    classes, y_enc = np.unique(y, return_inverse=True)
    prior = np.bincount(y_enc) / len(y_enc)
    m = min(len(X), max_samples)
    sample = rng.choice(len(X), m, replace=False) if m < len(X) else np.arange(len(X))
    W = np.zeros(X.shape[1])
    for i in sample:
        diff = np.abs(Xs - Xs[i])
        dist = diff.sum(axis=1)
        dist[i] = np.inf
        for c in range(len(classes)):
            rows = np.flatnonzero((y_enc == c) & np.isfinite(dist))
            if len(rows) == 0:
                continue
            near = rows[np.argsort(dist[rows], kind="stable")[:n_neighbors]]
            contribution = diff[near].mean(axis=0)
            if c == y_enc[i]:
                W -= contribution
            elif prior[y_enc[i]] < 1:
                W += prior[c] / (1 - prior[y_enc[i]]) * contribution
    return _normalise_weights(W / m)


FEATURE_WEIGHTING = Registry("weight features", family="neighbors",
                             parameter="feature_weighting", optional=True)
FEATURE_WEIGHTING.add(
    "mutual_information", mutual_information_weights, ("mi", "information"),
    description="Scales each feature by its mutual information with the target.",
    source="Filter feature weighting", reference="Wettschereck, Aha & Mohri (1997), AI Review "
                                                 "11:273-314.",
)
FEATURE_WEIGHTING.add(
    "relief", relief_weights, ("relieff",),
    description="Scales each feature by its ReliefF relevance (nearest hits vs misses).",
    source="ReliefF", reference="Kononenko (1994), ECML, LNCS 784:171-182.",
)
