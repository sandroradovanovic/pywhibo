"""WhiBo density-based clustering built from reusable components.

Density-based clustering as Campello, Moulavi & Sander (2013) describe it:
a single-linkage hierarchy of a density-aware dissimilarity, from which flat
clusters are extracted. Sub-problems:

* Normalize data, Measure distance - the clustering components
* Estimate density (``density``) - the dissimilarity the hierarchy is built on:
  the distance itself, the mutual reachability distance
  ``max(core(a), core(b), d(a, b))`` with the core distance to the
  ``min_samples``-th nearest neighbour (OPTICS, HDBSCAN), or a shared
  nearest-neighbour distance (Jarvis & Patrick, 1973; Ertoz et al., 2003)
* Extract clusters (``extraction``) - a flat cut at ``eps`` (DBSCAN*), the
  excess-of-mass selection of HDBSCAN, or the leaves of the condensed tree
* Handle border objects (``border``) - leave non-core objects as noise, attach
  them to a core object within ``eps`` (DBSCAN), or to the nearest cluster

DBSCAN is ``density="distance", extraction="cut", border="dbscan"``, HDBSCAN
``density="reachability", extraction="eom", border="noise"``.
"""

from __future__ import annotations

import numbers
from typing import ClassVar

import numpy as np
from scipy import sparse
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
from ._components import pairwise

# ---------------------------------------------------------------------------
# Estimate density
# ---------------------------------------------------------------------------


def core_distances(D, min_samples):
    """Distance to the ``min_samples``-th nearest neighbour, the object itself included."""
    k = min(max(int(min_samples), 1), len(D)) - 1
    return np.partition(D, k, axis=1)[:, k]


def mutual_reachability(D, core):
    return np.maximum(D, np.maximum.outer(core, core))


def snn_distance(D, n_neighbors):
    """``1 - shared / k`` for mutual k-nearest neighbours, 1 for all other pairs."""
    n = len(D)
    k = max(1, min(int(n_neighbors), n - 1))
    W = D.copy()
    np.fill_diagonal(W, np.inf)
    nearest = np.argpartition(W, k - 1, axis=1)[:, :k]
    rows = np.repeat(np.arange(n), k)
    B = sparse.csr_matrix((np.ones(n * k), (rows, nearest.ravel())), shape=(n, n))
    shared = (B @ B.T).toarray()
    mutual = (B.multiply(B.T)).toarray() > 0
    S = np.where(mutual, 1.0 - shared / k, 1.0)
    np.fill_diagonal(S, 0.0)
    return S


DENSITY = Registry("estimate density", family="density", parameter="density")
DENSITY.add("distance", "distance", ("none", "plain"),
            description="The distance itself; core objects have at least min_samples objects "
                        "(themselves included) within eps.",
            source="DBSCAN",
            reference="Ester, Kriegel, Sander & Xu (1996), A density-based algorithm for "
                      "discovering clusters in large spatial databases with noise, KDD, "
                      "226-231.")
DENSITY.add("reachability", "reachability", ("mutual_reachability", "hdbscan"),
            description="Mutual reachability max(core(a), core(b), d(a, b)), with the core "
                        "distance to the min_samples-th nearest neighbour: dense regions keep "
                        "their distances, sparse objects are pushed away.",
            source="OPTICS / HDBSCAN",
            reference="Campello, Moulavi & Sander (2013), Density-based clustering based on "
                      "hierarchical density estimates, PAKDD, LNCS 7819:160-172.",
            search={"min_samples": [3, 5, 10, 20]})
DENSITY.add("snn", "snn", ("shared_nearest_neighbors", "jarvis_patrick"),
            description="Shared nearest-neighbour distance 1 - |N_k(a) & N_k(b)| / k for mutual "
                        "k-nearest neighbours (k = n_neighbors), 1 otherwise, then mutual "
                        "reachability: robust to clusters of different densities and to high "
                        "dimensions. eps is on the scale [0, 1].",
            source="SNN clustering",
            reference="Jarvis & Patrick (1973), Clustering using a similarity measure based on "
                      "shared near neighbors, IEEE Trans. Computers C-22(11):1025-1034; Ertoz, "
                      "Steinbach & Kumar (2003), Finding clusters of different sizes, shapes, "
                      "and densities in noisy, high dimensional data, SIAM SDM, 47-58.",
            search={"n_neighbors": [10, 20, 30]})

# ---------------------------------------------------------------------------
# Hierarchy: minimum spanning tree, single linkage and condensed tree
# ---------------------------------------------------------------------------


def minimum_spanning_tree(M):
    """Prim's algorithm on a dense dissimilarity matrix: ``(n - 1, 3)`` edges (a, b, weight)."""
    n = len(M)
    in_tree = np.zeros(n, dtype=bool)
    best = np.full(n, np.inf)
    parent = np.full(n, -1)
    edges = np.empty((max(n - 1, 0), 3))
    current = 0
    for step in range(n - 1):
        in_tree[current] = True
        closer = ~in_tree & (M[current] < best)
        best[closer] = M[current][closer]
        parent[closer] = current
        candidates = np.where(in_tree, np.inf, best)
        nxt = int(np.argmin(candidates))
        edges[step] = (parent[nxt], nxt, best[nxt])
        current = nxt
    return edges


def single_linkage(edges, n):
    """SciPy-style linkage matrix from MST edges."""
    order = np.argsort(edges[:, 2], kind="mergesort")
    parent = np.arange(2 * n - 1)
    size = np.ones(2 * n - 1)

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    Z = np.empty((max(n - 1, 0), 4))
    for step, e in enumerate(order):
        a, b = find(int(edges[e, 0])), find(int(edges[e, 1]))
        node = n + step
        parent[a] = parent[b] = node
        size[node] = size[a] + size[b]
        Z[step] = (min(a, b), max(a, b), edges[e, 2], size[node])
    return Z


def condense_tree(Z, n, min_cluster_size):
    """HDBSCAN's condensed tree: rows (parent, child, lambda, child_size).

    Clusters are numbered from ``n`` (the root); children below
    ``min_cluster_size`` objects fall out of their parent as single objects.
    """
    if n < 2:
        return np.empty((0, 4))

    def size(node):
        return 1 if node < n else int(Z[node - n, 3])

    def leaves(node):
        out, stack = [], [node]
        while stack:
            x = stack.pop()
            if x < n:
                out.append(x)
            else:
                stack.extend((int(Z[x - n, 0]), int(Z[x - n, 1])))
        return out

    root = 2 * n - 2
    relabel = {root: n}
    next_label = n + 1
    rows = []
    stack = [root]
    while stack:
        node = stack.pop()
        if node < n:
            continue
        left, right, dist = int(Z[node - n, 0]), int(Z[node - n, 1]), Z[node - n, 2]
        lam = 1.0 / dist if dist > 0 else np.finfo(np.float64).max
        nl, nr = size(left), size(right)
        parent = relabel[node]
        if nl >= min_cluster_size and nr >= min_cluster_size:
            for child, count in ((left, nl), (right, nr)):
                relabel[child] = next_label
                rows.append((parent, next_label, lam, count))
                next_label += 1
                stack.append(child)
        else:
            for child, count in ((left, nl), (right, nr)):
                if count >= min_cluster_size:
                    relabel[child] = parent  # the cluster goes on under its old label
                    stack.append(child)
                else:
                    rows.extend((parent, p, lam, 1) for p in leaves(child))
    return np.array(rows, dtype=np.float64)


def _stabilities(tree, n):
    parents = tree[:, 0].astype(np.intp)
    children = tree[:, 1].astype(np.intp)
    clusters = np.unique(np.r_[parents, children[children >= n]])
    birth = {n: 0.0}
    for p, c, lam in zip(parents, children, tree[:, 2]):
        if c >= n:
            birth[c] = lam
    stability = {c: 0.0 for c in clusters}
    for p, lam, count in zip(parents, tree[:, 2], tree[:, 3]):
        stability[p] += (lam - birth[p]) * count
    child_clusters = {c: [] for c in clusters}
    for p, c in zip(parents, children):
        if c >= n:
            child_clusters[p].append(c)
    return clusters, stability, child_clusters, birth


def select_clusters(tree, n, method="eom", allow_single_cluster=False):
    """Selected clusters of the condensed tree by excess of mass or as leaves."""
    clusters, stability, child_clusters, _ = _stabilities(tree, n)
    if method == "leaf":
        leaves = [c for c in clusters if not child_clusters[c]]
        if leaves == [n] and not allow_single_cluster:
            return [], stability
        return [c for c in leaves if c != n or allow_single_cluster], stability
    selected = {c: True for c in clusters}
    nodes = sorted(clusters, reverse=True)
    if not allow_single_cluster:
        nodes = [c for c in nodes if c != n]
        selected[n] = False
    total = dict(stability)
    for c in nodes:
        sub = sum(total[k] for k in child_clusters[c])
        if child_clusters[c] and sub > total[c]:
            selected[c] = False
            total[c] = sub
        else:
            stack = list(child_clusters[c])
            while stack:
                k = stack.pop()
                selected[k] = False
                stack.extend(child_clusters[k])
    return [c for c in clusters if selected[c]], stability


def label_points(tree, n, selected):
    """Labels from the selected clusters: an object belongs to the selected cluster it lies in."""
    labels = np.full(n, -1, dtype=np.intp)
    if not len(selected):
        return labels
    parents = tree[:, 0].astype(np.intp)
    children = tree[:, 1].astype(np.intp)
    up = {c: p for p, c in zip(parents, children) if c >= n}
    index = {c: i for i, c in enumerate(sorted(selected))}
    for p, c in zip(parents, children):
        if c >= n:
            continue
        node = p
        while node is not None and node not in index:
            node = up.get(node)
        if node is not None:
            labels[c] = index[node]
    return labels


# ---------------------------------------------------------------------------
# Extract clusters and handle border objects
# ---------------------------------------------------------------------------

EXTRACTION = Registry("extract clusters", family="density", parameter="extraction")
EXTRACTION.add("cut", "cut", ("dbscan", "flat", "eps"),
               description="A flat cut of the hierarchy at eps: core objects (core distance <= "
                           "eps) connected through dissimilarities <= eps form the clusters, the "
                           "other objects are noise (DBSCAN*).",
               source="DBSCAN*",
               reference="Campello, Moulavi & Sander (2013), Density-based clustering based on "
                         "hierarchical density estimates, PAKDD, LNCS 7819:160-172.",
               search={"eps": [0.1, 0.25, 0.5, 1.0]})
EXTRACTION.add("eom", "eom", ("excess_of_mass", "hdbscan"),
               description="The non-overlapping clusters of the condensed tree (clusters of at "
                           "least min_cluster_size objects) with the largest total stability "
                           "sum (lambda_p - lambda_birth): no eps needed, clusters of different "
                           "densities.",
               source="HDBSCAN",
               reference="Campello, Moulavi & Sander (2013), PAKDD; Campello, Moulavi, Zimek & "
                         "Sander (2015), Hierarchical density estimates for data clustering, "
                         "visualization, and outlier detection, ACM TKDD 10(1):5.",
               search={"min_cluster_size": [5, 10, 20]})
EXTRACTION.add("leaf", "leaf", ("leaves",),
               description="The leaves of the condensed tree: many small, homogeneous clusters.",
               source="HDBSCAN (leaf)",
               reference="McInnes, Healy & Astels (2017), hdbscan: hierarchical density based "
                         "clustering, Journal of Open Source Software 2(11):205.",
               search={"min_cluster_size": [5, 10, 20]})

BORDER = Registry("handle border objects", family="density", parameter="border")
BORDER.add("noise", "noise", ("none",),
           description="Objects outside the extracted clusters are noise (label -1).",
           source="DBSCAN* / HDBSCAN", reference="Campello, Moulavi & Sander (2013), PAKDD.")
BORDER.add("dbscan", "dbscan", ("border", "reachable"),
           description="A noise object within eps (by the distance) of a core object joins the "
                       "cluster of the nearest such core object: DBSCAN's border objects.",
           source="DBSCAN",
           reference="Ester, Kriegel, Sander & Xu (1996), KDD, 226-231.")
BORDER.add("nearest", "nearest", ("all", "nearest_cluster"),
           description="Every noise object joins the cluster of its nearest clustered object: "
                       "a partition without noise.",
           source="Noise reassignment", reference="")

DENSITY_PRESETS = {
    "dbscan": {"density": "distance", "extraction": "cut", "border": "dbscan"},
    "dbscan_star": {"density": "reachability", "extraction": "cut", "border": "noise"},
    "hdbscan": {"density": "reachability", "extraction": "eom", "border": "noise"},
    "hdbscan_leaf": {"density": "reachability", "extraction": "leaf", "border": "noise"},
    "snn": {"density": "snn", "extraction": "cut", "border": "dbscan", "eps": 0.7},
}


class WhiBoDensityClustering(ClusterMixin, BaseEstimator):
    """Density-based clustering built from reusable components.

    A single-linkage hierarchy of a density-aware dissimilarity (``density``),
    from which clusters are extracted (``extraction``); objects outside them
    are noise or are attached to a cluster (``border``). DBSCAN, DBSCAN*,
    HDBSCAN and shared-nearest-neighbour clustering are presets.

    Parameters
    ----------
    density : {"distance", "reachability", "snn"}, default="reachability"
        Sub-problem *Estimate density*.
    extraction : {"cut", "eom", "leaf"}, default="eom"
        Sub-problem *Extract clusters*.
    border : {"noise", "dbscan", "nearest"}, default="noise"
        Sub-problem *Handle border objects*. ``"dbscan"`` needs ``eps``.
    eps : float, default=None
        Radius of the flat cut and of the DBSCAN border rule (in units of the
        dissimilarity; ``"snn"`` dissimilarities lie in [0, 1]). Needed by
        ``extraction="cut"`` and ``border="dbscan"``.
    min_samples : int, default=5
        Objects (the object itself included) within the core distance.
    min_cluster_size : int, default=5
        Smallest cluster of the condensed tree (``"eom"`` and ``"leaf"``).
    n_neighbors : int, default=10
        Neighbours of the ``"snn"`` density.
    allow_single_cluster : bool, default=False
        Whether ``"eom"`` and ``"leaf"`` may return the whole data as one cluster.
    normalization, distance, minkowski_p, ivanovic_order
        As in :class:`~pywhibo.WhiBoClustering` (symmetric distances only).

    Attributes
    ----------
    labels_ : ndarray of shape (n_samples,)
        Clusters, -1 for noise.
    n_clusters_ : int
        Number of clusters (noise excluded).
    core_distances_ : ndarray of shape (n_samples,)
    core_sample_indices_ : ndarray
        Core objects (core distance <= ``eps``); only with ``eps``.
    condensed_tree_ : ndarray of shape (n_rows, 4)
        ``(parent, child, lambda, child_size)`` rows; only with ``"eom"`` and ``"leaf"``.
    cluster_stability_ : ndarray of shape (n_clusters_,)
        Stability of each selected cluster; only with ``"eom"`` and ``"leaf"``.
    n_features_in_ : int

    Examples
    --------
    >>> from sklearn.datasets import make_blobs
    >>> from pywhibo import WhiBoDensityClustering
    >>> X, _ = make_blobs(n_samples=300, centers=3, cluster_std=0.5, random_state=0)
    >>> WhiBoDensityClustering.from_preset("hdbscan").fit(X).n_clusters_
    3
    """

    _whibo_family = "density"
    _search_parameters: ClassVar[dict] = {"normalization": NORMALIZATION_SEARCH,
                                          "distance": DISTANCE_SEARCH}

    def __init__(self, density="reachability", extraction="eom", border="noise", eps=None,
                 min_samples=5, min_cluster_size=5, n_neighbors=10, allow_single_cluster=False,
                 normalization=None, distance="euclidean", minkowski_p=2.0,
                 ivanovic_order="correlation"):
        self.density = density
        self.extraction = extraction
        self.border = border
        self.eps = eps
        self.min_samples = min_samples
        self.min_cluster_size = min_cluster_size
        self.n_neighbors = n_neighbors
        self.allow_single_cluster = allow_single_cluster
        self.normalization = normalization
        self.distance = distance
        self.minkowski_p = minkowski_p
        self.ivanovic_order = ivanovic_order

    @classmethod
    def from_preset(cls, name, **overrides):
        """``dbscan``, ``dbscan_star``, ``hdbscan``, ``hdbscan_leaf`` or ``snn``.

        The DBSCAN presets need ``eps`` (default 0.5 when not given).
        """
        key = name.strip().lower()
        if key not in DENSITY_PRESETS:
            raise ValueError(f"Unknown preset {name!r}. Available: {sorted(DENSITY_PRESETS)}.")
        params = dict(DENSITY_PRESETS[key])
        if params["extraction"] == "cut":
            params.setdefault("eps", 0.5)
        return cls(**{**params, **overrides})

    def _check_params(self):
        def integer(name, value, low):
            if not isinstance(value, numbers.Integral) or isinstance(value, bool) or value < low:
                raise ValueError(f"{name} must be an integer >= {low}, got {value!r}.")

        integer("min_samples", self.min_samples, 1)
        integer("min_cluster_size", self.min_cluster_size, 2)
        integer("n_neighbors", self.n_neighbors, 1)
        if self.eps is not None and not (isinstance(self.eps, numbers.Real) and self.eps > 0):
            raise ValueError(f"eps must be a positive number, got {self.eps!r}.")
        self._density = DENSITY.canonical(self.density)
        self._extraction = EXTRACTION.canonical(self.extraction)
        self._border = BORDER.canonical(self.border)
        if self.eps is None and (self._extraction == "cut" or self._border == "dbscan"):
            raise ValueError("extraction='cut' and border='dbscan' need eps.")

    def _dissimilarity(self, D):
        if self._density == "snn":
            D = snn_distance(D, self.n_neighbors)
        core = core_distances(D, self.min_samples)
        if self._density == "distance":
            return D, core
        return mutual_reachability(D, core), core

    def fit(self, X, y=None):
        """Cluster ``X``."""
        X = validate_numeric(self, X)
        self._check_params()
        n = len(X)
        self._normalizer = Normalizer(self.normalization).fit(X)
        Xn = self._normalizer.transform(X)
        self._metric = fit_metric(self.distance, Xn, self.minkowski_p, self.ivanovic_order)
        D = distance_matrix(Xn, self._metric)
        M, core = self._dissimilarity(D)
        self.core_distances_ = core
        for name in ("condensed_tree_", "cluster_stability_", "core_sample_indices_",
                     "_selected_clusters"):
            if hasattr(self, name):
                delattr(self, name)
        if self.eps is not None:
            self.core_sample_indices_ = np.flatnonzero(core <= self.eps)
        if self._extraction == "cut":
            labels = self._cut(M, core, n)
        else:
            Z = single_linkage(minimum_spanning_tree(M), n)
            tree = condense_tree(Z, n, self.min_cluster_size)
            selected, stability = select_clusters(tree, n, self._extraction,
                                                  self.allow_single_cluster)
            labels = label_points(tree, n, selected)
            self.condensed_tree_ = tree
            self.cluster_stability_ = np.array([stability[c] for c in sorted(selected)])
            # condensed-tree node of each label, for pywhibo.plot.plot_condensed_tree
            self._selected_clusters = np.array(sorted(selected), dtype=np.intp)
        labels = self._attach_border(labels, D, core)
        self.labels_ = labels
        self.n_clusters_ = int(labels.max()) + 1 if (labels >= 0).any() else 0
        self._X_train = Xn
        self._M_core = core
        return self

    def _cut(self, M, core, n):
        """Connected components of the core objects linked by dissimilarities <= eps."""
        is_core = core <= self.eps
        idx = np.flatnonzero(is_core)
        labels = np.full(n, -1, dtype=np.intp)
        if not idx.size:
            return labels
        A = sparse.csr_matrix(M[np.ix_(idx, idx)] <= self.eps)
        _, comp = sparse.csgraph.connected_components(A, directed=False)
        # number the clusters by their first object
        _, first = np.unique(comp, return_index=True)
        rank = np.empty(len(first), dtype=np.intp)
        rank[np.argsort(first)] = np.arange(len(first))
        labels[idx] = rank[comp]
        return labels

    def _attach_border(self, labels, D, core):
        noise = labels < 0
        if self._border == "noise" or not noise.any() or not (labels >= 0).any():
            return labels
        labels = labels.copy()
        if self._border == "dbscan":
            anchors = np.flatnonzero((labels >= 0) & (core <= self.eps))
            if not anchors.size:
                return labels
            sub = D[np.ix_(np.flatnonzero(noise), anchors)]
            nearest = np.argmin(sub, axis=1)
            close = sub[np.arange(len(sub)), nearest] <= self.eps
            rows = np.flatnonzero(noise)[close]
            labels[rows] = labels[anchors[nearest[close]]]
            return labels
        clustered = np.flatnonzero(labels >= 0)
        nearest = np.argmin(D[np.ix_(np.flatnonzero(noise), clustered)], axis=1)
        labels[noise] = labels[clustered[nearest]]
        return labels

    def predict(self, X):
        """Approximate clusters of new objects.

        ``border="nearest"``: the cluster of the nearest clustered training
        object. Flat cut: the cluster of the nearest core object within
        ``eps``, otherwise noise. ``"eom"``/``"leaf"``: the label of the
        training object with the smallest mutual reachability (the new
        object's core distance from its training neighbours). ``"snn"``: the
        label of the nearest training object.
        """
        check_is_fitted(self)
        X = validate_numeric(self, X, reset=False)
        D = pairwise(self._normalizer.transform(X), self._X_train, self._metric)
        labels = self.labels_
        clustered = np.flatnonzero(labels >= 0)
        if not clustered.size:
            return np.full(len(X), -1, dtype=np.intp)
        if self._border == "nearest":
            return labels[clustered[np.argmin(D[:, clustered], axis=1)]]
        if self._density == "snn":  # SNN distances of new objects are not defined
            return labels[np.argmin(D, axis=1)]
        if self._extraction == "cut":
            anchors = np.flatnonzero((labels >= 0) & (self._M_core <= self.eps))
            if not anchors.size:
                return np.full(len(X), -1, dtype=np.intp)
            sub = D[:, anchors]
            nearest = np.argmin(sub, axis=1)
            out = labels[anchors[nearest]].copy()
            out[sub[np.arange(len(X)), nearest] > self.eps] = -1
            return out
        k = min(max(int(self.min_samples) - 1, 1), D.shape[1]) - 1
        core_new = np.partition(D, k, axis=1)[:, k]
        M = np.maximum(D, np.maximum(core_new[:, None], self._M_core[None, :]))
        return labels[np.argmin(M, axis=1)]
