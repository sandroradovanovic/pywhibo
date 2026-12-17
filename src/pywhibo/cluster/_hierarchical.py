"""WhiBo agglomerative hierarchical clustering built from reusable components.

Sub-problems:

* Normalize data      - ``normalization`` (the clustering components)
* Measure distance    - ``distance`` (the clustering components)
* Link clusters       - ``linkage``: the Lance-Williams update of the distance
  between a merged cluster and the others
* Cut the dendrogram  - ``cut``: how many clusters, or at which height

Every linkage is a Lance-Williams recurrence (Lance & Williams, 1967): after
merging clusters ``i`` and ``j``, the distance to every other cluster ``k`` is

    d(k, i+j) = a_i d(k, i) + a_j d(k, j) + b d(i, j) + c |d(k, i) - d(k, j)|

A custom linkage is a callable ``f(n_i, n_j, n_k, d_ki, d_kj, d_ij) -> d(k, i+j)``
(vectorised over the clusters ``k``).
"""

from __future__ import annotations

import numbers
from typing import ClassVar

import numpy as np
from scipy.cluster.hierarchy import fcluster
from scipy.cluster.hierarchy import linkage as scipy_linkage
from scipy.spatial.distance import squareform
from sklearn.base import BaseEstimator, ClusterMixin
from sklearn.utils.validation import check_is_fitted

from .._registry import Registry
from ._common import (
    DISTANCE_SEARCH,
    NORMALIZATION_SEARCH,
    Normalizer,
    distance_matrix,
    fit_metric,
    validate_numeric,
)
from ._components import COMPONENT_PARAMETERS, EVALUATION, bind, pairwise

# ---------------------------------------------------------------------------
# Link clusters: Lance-Williams coefficients
# ---------------------------------------------------------------------------


def _lw(a_i, a_j, b, c):
    def update(n_i, n_j, n_k, d_ki, d_kj, d_ij):
        return a_i(n_i, n_j, n_k) * d_ki + a_j(n_i, n_j, n_k) * d_kj + \
            b(n_i, n_j, n_k) * d_ij + c * np.abs(d_ki - d_kj)
    return update


def _half(*_):
    return 0.5


def _zero(*_):
    return 0.0


def _size_i(n_i, n_j, n_k):
    return n_i / (n_i + n_j)


def _size_j(n_i, n_j, n_k):
    return n_j / (n_i + n_j)


def _centroid_b(n_i, n_j, n_k):
    return -n_i * n_j / (n_i + n_j) ** 2


def _ward_i(n_i, n_j, n_k):
    return (n_i + n_k) / (n_i + n_j + n_k)


def _ward_j(n_i, n_j, n_k):
    return (n_j + n_k) / (n_i + n_j + n_k)


def _ward_b(n_i, n_j, n_k):
    return -n_k / (n_i + n_j + n_k)


def _flexible(beta):
    def a(*_):
        return (1.0 - beta) / 2.0

    def b(*_):
        return beta
    return _lw(a, a, b, 0.0)


#: Lance-Williams updates of the built-in linkages, and whether they work on squared
#: distances (centroid, median and Ward are defined for squared Euclidean distances).
LANCE_WILLIAMS = {
    "single": (_lw(_half, _half, _zero, -0.5), False),
    "complete": (_lw(_half, _half, _zero, 0.5), False),
    "average": (_lw(_size_i, _size_j, _zero, 0.0), False),
    "weighted": (_lw(_half, _half, _zero, 0.0), False),
    "centroid": (_lw(_size_i, _size_j, _centroid_b, 0.0), True),
    "median": (_lw(_half, _half, lambda *_: -0.25, 0.0), True),
    "ward": (_lw(_ward_i, _ward_j, _ward_b, 0.0), True),
}


def lance_williams_linkage(D, update, squared=False):
    """Agglomerative clustering of the ``(n, n)`` distance matrix ``D`` by a Lance-Williams update.

    Returns a SciPy linkage matrix ``(n - 1, 4)``. With ``squared``, the recurrence
    runs on squared distances and the heights are their square roots (SciPy's
    convention for centroid, median and Ward). The generic O(n^3) algorithm: meant
    for the linkages SciPy does not have.
    """
    n = len(D)
    W = np.array(D, dtype=np.float64)
    if squared:
        W = W**2
    np.fill_diagonal(W, np.inf)
    active = np.ones(n, dtype=bool)
    size = np.ones(n)
    ids = np.arange(n)
    Z = np.empty((max(n - 1, 0), 4))
    for step in range(n - 1):
        flat = int(np.argmin(W))
        i, j = divmod(flat, n)
        if i > j:
            i, j = j, i
        d_ij = W[i, j]
        others = active.copy()
        others[[i, j]] = False
        k = np.flatnonzero(others)
        new = update(size[i], size[j], size[k], W[i, k], W[j, k], d_ij)
        height = np.sqrt(max(d_ij, 0.0)) if squared else d_ij
        Z[step] = (min(ids[i], ids[j]), max(ids[i], ids[j]), height, size[i] + size[j])
        W[i, k] = W[k, i] = new
        W[j, :] = W[:, j] = np.inf
        active[j] = False
        size[i] += size[j]
        ids[i] = n + step
    return Z


LINKAGE = Registry("link clusters", family="hierarchical", parameter="linkage")
_LW67 = ("Lance & Williams (1967), A general theory of classificatory sorting strategies: "
         "1. Hierarchical systems, The Computer Journal 9(4):373-380.")
_SOKAL = ("Sokal & Michener (1958), A statistical method for evaluating systematic "
          "relationships, University of Kansas Science Bulletin 38:1409-1438.")
_LINKAGES = [
    ("single", ("nearest_neighbor", "slink"),
     ("Distance of the closest pair of objects (a_i = a_j = 1/2, c = -1/2): chains of "
      "objects, clusters of any shape, sensitive to noise bridges."),
     "Single linkage", f"Florek et al. (1951); Sneath (1957). {_LW67}"),
    ("complete", ("farthest_neighbor", "clink"),
     ("Distance of the farthest pair (a_i = a_j = 1/2, c = +1/2): compact clusters of similar "
      "diameter."),
     "Complete linkage", f"Sorensen (1948). {_LW67}"),
    ("average", ("upgma", "group_average"),
     "Mean distance between the objects of the two clusters (a_i = n_i / (n_i + n_j)).",
     "UPGMA", _SOKAL),
    ("weighted", ("wpgma", "mcquitty"),
     "Mean of the two merged clusters' distances (a_i = a_j = 1/2), whatever their sizes.",
     "WPGMA", ("McQuitty (1966), Similarity analysis by reciprocal pairs for discrete and "
               "continuous data, Educational and Psychological Measurement 26:825-831.")),
    ("centroid", ("upgmc",),
     ("Distance between the cluster means (on squared Euclidean distances; the merge heights "
      "can decrease)."),
     "UPGMC", _SOKAL),
    ("median", ("wpgmc", "gower"),
     ("Distance between the midpoints of the merged clusters (a_i = a_j = 1/2, b = -1/4, "
      "squared distances)."),
     "WPGMC", ("Gower (1967), A comparison of some methods of cluster analysis, Biometrics "
               "23(4):623-637.")),
    ("ward", ("minimum_variance",),
     ("Merge with the smallest increase of the within-cluster sum of squares (squared "
      "Euclidean distances)."),
     "Ward", ("Ward (1963), Hierarchical grouping to optimize an objective function, JASA "
              "58(301):236-244.")),
]
for _name, _aliases, _desc, _source, _ref in _LINKAGES:
    LINKAGE.add(_name, _name, _aliases, description=_desc, source=_source, reference=_ref)
LINKAGE.add("flexible", "flexible", ("flexible_beta", "beta_flexible"),
            description="Lance and Williams' flexible strategy: a_i = a_j = (1 - beta) / 2, "
                        "b = beta (flexible_beta, usually -0.25): space-dilating for beta < 0.",
            source="Flexible beta", reference=_LW67,
            search={"flexible_beta": [-0.5, -0.25, 0.0]})

# ---------------------------------------------------------------------------
# Cut the dendrogram
# ---------------------------------------------------------------------------


def labels_after(Z, n, n_merges):
    """Labels after the first ``n_merges`` merges of the linkage matrix ``Z``."""
    parent = np.arange(2 * n - 1)

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    for step in range(n_merges):
        a, b = int(Z[step, 0]), int(Z[step, 1])
        parent[find(a)] = n + step
        parent[find(b)] = n + step
    roots = np.array([find(i) for i in range(n)])
    _, labels = np.unique(roots, return_inverse=True)
    # number the clusters by their first object
    order = np.argsort([np.flatnonzero(labels == c)[0] for c in range(labels.max() + 1)])
    rank = np.empty_like(order)
    rank[order] = np.arange(len(order))
    return rank[labels].astype(np.intp)


CUT = Registry("cut the dendrogram", family="hierarchical", parameter="cut")
CUT.add("n_clusters", "n_clusters", ("k", "maxclust"),
        description="Stop when n_clusters clusters are left.", source="Fixed k",
        reference="")
CUT.add("distance_threshold", "distance_threshold", ("height", "threshold"),
        description="Merge while the merge height does not exceed distance_threshold.",
        source="Height cut", reference="")
CUT.add("largest_gap", "largest_gap", ("elbow", "gap_in_heights"),
        description="Cut where the merge height jumps the most, keeping between min_clusters "
                    "and max_clusters clusters.",
        source="Largest gap", reference="Everitt, Landau, Leese & Stahl (2011), Cluster "
                                        "Analysis, 5th ed., Wiley, section 4.4.4.")
CUT.add("mojena", "mojena", ("upper_tail", "mojena_rule"),
        description="Mojena's upper tail rule: stop at the first merge higher than mean + "
                    "mojena_c x standard deviation of all merge heights (number of clusters "
                    "clipped to [min_clusters, max_clusters]).",
        source="Mojena (1977)",
        reference="Mojena (1977), Hierarchical grouping methods and stopping rules: an "
                  "evaluation, The Computer Journal 20(4):359-363.",
        search={"mojena_c": [1.0, 1.25, 2.0, 2.75]})
CUT.add("evaluation", "evaluation", ("index", "validity_index"),
        description="Number of clusters in [min_clusters, max_clusters] with the best "
                    "evaluation (any clustering evaluation component).",
        source="Validity index", reference="Milligan & Cooper (1985), An examination of "
                                           "procedures for determining the number of clusters "
                                           "in a data set, Psychometrika 50(2):159-179.",
        search={"evaluation": ["silhouette", "calinski_harabasz", "davies_bouldin", "dunn"]})
CUT.add("inconsistency", "inconsistency", ("inconsistent",),
        description="Cut links whose inconsistency coefficient (height relative to the mean and "
                    "standard deviation of the links up to inconsistency_depth levels below) "
                    "exceeds inconsistency_threshold; when that leaves fewer than min_clusters "
                    "or more than max_clusters clusters, the dendrogram is cut at the nearest "
                    "of the two.",
        source="Inconsistency coefficient",
        reference="Jain & Dubes (1988), Algorithms for Clustering Data, Prentice Hall.",
        search={"inconsistency_threshold": [0.8, 1.0, 1.5]})


HIERARCHICAL_PRESETS = {
    "single": {"linkage": "single"},
    "complete": {"linkage": "complete"},
    "upgma": {"linkage": "average"},
    "wpgma": {"linkage": "weighted"},
    "upgmc": {"linkage": "centroid"},
    "wpgmc": {"linkage": "median"},
    "ward": {"linkage": "ward"},
    "flexible": {"linkage": "flexible", "flexible_beta": -0.25},
}


class WhiBoHierarchicalClustering(ClusterMixin, BaseEstimator):
    """Agglomerative hierarchical clustering built from reusable components.

    Objects are normalized (``normalization``), their pairwise distances
    computed (``distance``), clusters merged bottom-up by the Lance-Williams
    update of ``linkage``, and the dendrogram cut by ``cut``.

    Parameters
    ----------
    n_clusters : int, default=2
        Number of clusters of ``cut="n_clusters"``.
    linkage : str or callable, default="average"
        Sub-problem *Link clusters*: ``"single"``, ``"complete"``,
        ``"average"`` (UPGMA), ``"weighted"`` (WPGMA), ``"centroid"``
        (UPGMC), ``"median"`` (WPGMC), ``"ward"``, ``"flexible"`` (with
        ``flexible_beta``), or a Lance-Williams update
        ``f(n_i, n_j, n_k, d_ki, d_kj, d_ij) -> d(k, i+j)``. ``"centroid"``,
        ``"median"`` and ``"ward"`` work on squared distances and are meant
        for the Euclidean distance.
    cut : str, default="n_clusters"
        Sub-problem *Cut the dendrogram*: ``"n_clusters"``,
        ``"distance_threshold"``, ``"largest_gap"``, ``"mojena"``,
        ``"evaluation"`` or ``"inconsistency"``.
    normalization : str or transformer, default=None
        As in :class:`~pywhibo.WhiBoClustering`.
    distance : str or callable, default="euclidean"
        As in :class:`~pywhibo.WhiBoClustering` (symmetric distances only).
    minkowski_p : float, default=2.0
    ivanovic_order : {"correlation", "given"} or array-like, default="correlation"
    flexible_beta : float, default=-0.25
        ``beta`` of the flexible linkage, in [-1, 1).
    distance_threshold : float, default=None
        Height of ``cut="distance_threshold"``.
    min_clusters, max_clusters : int, default=2, 10
        Range of the number of clusters for ``"largest_gap"``, ``"mojena"`` and
        ``"evaluation"``.
    mojena_c : float, default=1.25
        Constant of Mojena's rule.
    evaluation : str or callable, default="silhouette"
        Evaluation of ``cut="evaluation"`` (a clustering evaluation component;
        higher is better).
    inconsistency_threshold : float, default=1.0
    inconsistency_depth : int, default=2
    gap_references : int, default=10
        Reference data sets of ``evaluation="gap"``.

    Attributes
    ----------
    labels_ : ndarray of shape (n_samples,)
        Clusters, numbered by their first object.
    n_clusters_ : int
    linkage_matrix_ : ndarray of shape (n_samples - 1, 4)
        The dendrogram in SciPy's format (usable with
        ``scipy.cluster.hierarchy.dendrogram``).
    cluster_centers_ : ndarray of shape (n_clusters_, n_features)
        Means of the clusters in the normalized space.
    evaluation_history_ : list of (int, float)
        ``(number of clusters, evaluation)`` for ``cut="evaluation"``.
    n_features_in_ : int

    Examples
    --------
    >>> from sklearn.datasets import make_blobs
    >>> from pywhibo import WhiBoHierarchicalClustering
    >>> X, _ = make_blobs(n_samples=200, centers=4, random_state=0)
    >>> model = WhiBoHierarchicalClustering(linkage="ward", cut="evaluation").fit(X)
    >>> model.n_clusters_
    4
    """

    _whibo_family = "hierarchical"

    def __init__(self, n_clusters=2, linkage="average", cut="n_clusters", normalization=None,
                 distance="euclidean", minkowski_p=2.0, ivanovic_order="correlation",
                 flexible_beta=-0.25, distance_threshold=None, min_clusters=2, max_clusters=10,
                 mojena_c=1.25, evaluation="silhouette", inconsistency_threshold=1.0,
                 inconsistency_depth=2, gap_references=10):
        self.n_clusters = n_clusters
        self.linkage = linkage
        self.cut = cut
        self.normalization = normalization
        self.distance = distance
        self.minkowski_p = minkowski_p
        self.ivanovic_order = ivanovic_order
        self.flexible_beta = flexible_beta
        self.distance_threshold = distance_threshold
        self.min_clusters = min_clusters
        self.max_clusters = max_clusters
        self.mojena_c = mojena_c
        self.evaluation = evaluation
        self.inconsistency_threshold = inconsistency_threshold
        self.inconsistency_depth = inconsistency_depth
        self.gap_references = gap_references

    _search_parameters: ClassVar[dict] = {"normalization": NORMALIZATION_SEARCH, "distance": DISTANCE_SEARCH}


    @classmethod
    def from_preset(cls, name, **overrides):
        """A classic agglomerative method: ``single``, ``complete``, ``upgma``, ``wpgma``,
        ``upgmc``, ``wpgmc``, ``ward`` or ``flexible``."""
        key = name.strip().lower()
        if key not in HIERARCHICAL_PRESETS:
            raise ValueError(f"Unknown preset {name!r}. "
                             f"Available: {sorted(HIERARCHICAL_PRESETS)}.")
        return cls(**{**HIERARCHICAL_PRESETS[key], **overrides})

    def _check_params(self, n):
        def integer(name, value, low):
            if not isinstance(value, numbers.Integral) or isinstance(value, bool) or value < low:
                raise ValueError(f"{name} must be an integer >= {low}, got {value!r}.")

        integer("n_clusters", self.n_clusters, 1)
        integer("min_clusters", self.min_clusters, 1)
        integer("max_clusters", self.max_clusters, self.min_clusters)
        integer("inconsistency_depth", self.inconsistency_depth, 1)
        integer("gap_references", self.gap_references, 1)
        if not -1.0 <= self.flexible_beta < 1.0:
            raise ValueError("flexible_beta must be in [-1, 1).")
        if self.mojena_c < 0:
            raise ValueError("mojena_c must be >= 0.")
        if self.n_clusters > n:
            raise ValueError(f"n_samples={n} should be >= n_clusters={self.n_clusters}.")

    def _update(self):
        if callable(self.linkage) and not isinstance(self.linkage, str):
            return self.linkage, False, None
        name = LINKAGE.canonical(self.linkage)
        if name == "flexible":
            return _flexible(float(self.flexible_beta)), False, None
        update, squared = LANCE_WILLIAMS[name]
        return update, squared, name

    def _linkage_matrix(self, D):
        update, squared, scipy_name = self._update()
        if scipy_name is not None:
            return scipy_linkage(squareform(D, checks=False), method=scipy_name)
        return lance_williams_linkage(D, update, squared)

    def _n_merges(self, X, Z, metric):
        n = len(Z) + 1
        kind = CUT.canonical(self.cut)
        heights = Z[:, 2]
        low = min(self.min_clusters, n)
        high = min(self.max_clusters, n)
        self.evaluation_history_ = []
        if kind == "n_clusters":
            return n - self.n_clusters
        if kind == "distance_threshold":
            if self.distance_threshold is None:
                raise ValueError("cut='distance_threshold' needs distance_threshold.")
            above = np.flatnonzero(heights > self.distance_threshold)
            return int(above[0]) if above.size else n - 1
        if kind == "largest_gap":
            # k clusters remain after n - k merges; the next merge has height heights[n - k]
            ks = np.arange(low, high + 1)
            ks = ks[(ks >= 2) & (ks <= n)] if n > 1 else ks
            if not ks.size:
                return n - low
            gaps = [heights[n - k] - heights[n - k - 1] if n - k - 1 >= 0 else -np.inf
                    for k in ks]
            return int(n - ks[int(np.argmax(gaps))])
        if kind == "mojena":
            threshold = heights.mean() + self.mojena_c * heights.std(ddof=1) \
                if len(heights) > 1 else np.inf
            above = np.flatnonzero(heights > threshold)
            merges = int(above[0]) if above.size else n - 1
            return int(np.clip(merges, n - high, n - low))
        if kind == "evaluation":
            name = self.evaluation if isinstance(self.evaluation, str) else None
            evaluate = EVALUATION.get(self.evaluation)
            if name is not None and ("evaluation", EVALUATION.canonical(name)) in \
                    COMPONENT_PARAMETERS:
                evaluate = bind(evaluate, "evaluation", EVALUATION.canonical(name), self)
            best, best_score, cache = None, -np.inf, {}
            for k in range(max(low, 1), high + 1):
                labels = labels_after(Z, n, n - k)
                centers = np.array([X[labels == c].mean(axis=0) for c in range(k)])
                score = float(evaluate(X, labels, centers, metric, cache))
                self.evaluation_history_.append((k, score))
                if best is None or score > best_score:
                    best, best_score = k, score
            return n - best
        # inconsistency: SciPy's partition, unless it leaves [min_clusters, max_clusters]
        labels = fcluster(Z, t=self.inconsistency_threshold, criterion="inconsistent",
                          depth=self.inconsistency_depth)
        k = len(np.unique(labels))
        if low <= k <= high:
            _, labels = np.unique(labels, return_inverse=True)
            return labels
        return n - int(np.clip(k, low, high))

    def fit(self, X, y=None):
        """Cluster ``X``."""
        X = validate_numeric(self, X)
        n = len(X)
        self._check_params(n)
        self._normalizer = Normalizer(self.normalization).fit(X)
        Xn = self._normalizer.transform(X)
        self._metric = metric = fit_metric(self.distance, Xn, self.minkowski_p,
                                           self.ivanovic_order)
        if n == 1:
            Z = np.empty((0, 4))
        else:
            Z = self._linkage_matrix(distance_matrix(Xn, metric))
        self.linkage_matrix_ = Z
        cut = self._n_merges(Xn, Z, metric) if n > 1 else 0
        if isinstance(cut, np.ndarray):  # a partition that is not a horizontal cut
            order = np.argsort([np.flatnonzero(cut == c)[0] for c in range(cut.max() + 1)])
            rank = np.empty_like(order)
            rank[order] = np.arange(len(order))
            self.labels_ = rank[cut].astype(np.intp)
        else:
            self.labels_ = labels_after(Z, n, cut)
        self.n_clusters_ = int(self.labels_.max()) + 1
        self.cluster_centers_ = np.array([Xn[self.labels_ == c].mean(axis=0)
                                          for c in range(self.n_clusters_)])
        self._X_train = Xn
        return self

    def predict(self, X):
        """Cluster of the nearest training object (a 1-nearest-neighbour rule)."""
        check_is_fitted(self)
        X = validate_numeric(self, X, reset=False)
        D = pairwise(self._normalizer.transform(X), self._X_train, self._metric)
        return self.labels_[np.argmin(D, axis=1)]
