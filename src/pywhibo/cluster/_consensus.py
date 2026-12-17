"""WhiBo consensus clustering (cluster ensembles) built from reusable components.

Many clusterings of perturbed data are combined into one. Sub-problems:

* Sample instances (``sampling``) and Sample features (``feature_sampling``):
  how the members see the data;
* the number of clusters of each member (``k_range``);
* Combine clusterings (``consensus``): co-association with a hierarchical
  cut (EAC), a graph cut of the co-association (CSPA), meta-clustering of
  the clusters (MCLA) or voting after relabelling.
"""

from __future__ import annotations

import numbers
from typing import ClassVar

import numpy as np
from scipy.cluster.hierarchy import linkage as scipy_linkage
from scipy.linalg import eigh
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import squareform
from sklearn.base import BaseEstimator, ClusterMixin, clone
from sklearn.utils import check_random_state

from .._registry import Registry
from ._hierarchical import labels_after

# ---------------------------------------------------------------------------
# Sample instances and features
# ---------------------------------------------------------------------------


def sample_none(n, rng, max_samples):
    return np.arange(n)


def sample_subsample(n, rng, max_samples):
    m = max(2, min(n, round(max_samples * n) if max_samples <= 1 else int(max_samples)))
    return np.sort(rng.choice(n, m, replace=False))


def sample_bootstrap(n, rng, max_samples):
    m = max(2, round(max_samples * n) if max_samples <= 1 else int(max_samples))
    return np.unique(rng.choice(n, m, replace=True))


SAMPLING = Registry("sample instances", family="consensus", parameter="sampling")
SAMPLING.add("none", sample_none, ("all",),
             description="Every member sees all objects (diversity from the members' random "
                         "initializations or numbers of clusters).",
             source="Evidence accumulation",
             reference="Fred & Jain (2005), Combining multiple clusterings using evidence "
                       "accumulation, IEEE TPAMI 27(6):835-850.")
SAMPLING.add("subsample", sample_subsample, ("resampling", "monti"),
             description="Each member clusters a random max_samples fraction drawn without "
                         "replacement; co-associations count only pairs sampled together.",
             source="Consensus clustering",
             reference="Monti, Tamayo, Mesirov & Golub (2003), Consensus clustering: a "
                       "resampling-based method for class discovery and visualization of gene "
                       "expression microarray data, Machine Learning 52:91-118.",
             search={"max_samples": [0.5, 0.7, 0.9]})
SAMPLING.add("bootstrap", sample_bootstrap, ("bagging", "bagged"),
             description="Each member clusters a bootstrap sample (the distinct objects drawn).",
             source="Bagged clustering",
             reference="Dudoit & Fridlyand (2003), Bagging to improve the accuracy of a "
                       "clustering procedure, Bioinformatics 19(9):1090-1099.")


class FeatureMap:
    """Columns or a random projection applied to the data of one member."""

    def __init__(self, columns=None, projection=None):
        self.columns = columns
        self.projection = projection

    def transform(self, X):
        if self.columns is not None:
            return X[:, self.columns]
        if self.projection is not None:
            return X @ self.projection
        return X


def _n_features(d, max_features):
    if isinstance(max_features, numbers.Integral):
        return int(min(max(max_features, 1), d))
    return int(min(max(round(max_features * d), 1), d))


def features_none(d, rng, max_features):
    return FeatureMap()


def features_subspace(d, rng, max_features):
    return FeatureMap(columns=np.sort(rng.choice(d, _n_features(d, max_features), replace=False)))


def features_projection(d, rng, max_features):
    m = _n_features(d, max_features)
    return FeatureMap(projection=rng.normal(0.0, 1.0 / np.sqrt(m), size=(d, m)))


FEATURE_SAMPLING = Registry("sample features", family="consensus",
                            parameter="feature_sampling", optional=True)
FEATURE_SAMPLING.add("random_subspace", features_subspace, ("subspace",),
                     description="Each member clusters a random subset of max_features features.",
                     source="Random subspaces",
                     reference="Topchy, Jain & Punch (2005), Clustering ensembles: models of "
                               "consensus and weak partitions, IEEE TPAMI 27(12):1866-1881.",
                     search={"max_features": [0.3, 0.5, 0.7]})
FEATURE_SAMPLING.add("random_projection", features_projection, ("projection",),
                     description="Each member clusters a Gaussian random projection onto "
                                 "max_features dimensions.",
                     source="Random projection ensembles",
                     reference="Fern & Brodley (2003), Random projection for high dimensional "
                               "data clustering: a cluster ensemble approach, ICML, 186-193.",
                     search={"max_features": [0.3, 0.5, 0.7]})

# ---------------------------------------------------------------------------
# Combine clusterings
# ---------------------------------------------------------------------------


def coassociation(member_labels):
    """Fraction of the members that put two objects together, among those that saw both."""
    n = member_labels.shape[1]
    together = np.zeros((n, n))
    seen = np.zeros((n, n))
    for labels in member_labels:
        s = (labels >= 0).astype(float)
        seen += np.outer(s, s)
        for c in np.unique(labels[labels >= 0]):
            v = (labels == c).astype(float)
            together += np.outer(v, v)
    C = np.divide(together, seen, out=np.zeros_like(together), where=seen > 0)
    np.fill_diagonal(C, 1.0)
    return C


def _largest_lifetime(Z, n, low=2):
    """Number of clusters with the longest lifetime (largest gap in merge heights)."""
    heights = Z[:, 2]
    best, best_gap = low, -np.inf
    for k in range(low, n):
        gap = heights[n - k] - heights[n - k - 1]
        if gap > best_gap:
            best, best_gap = k, gap
    return best


def consensus_eac(member_labels, k, linkage="average", **_):
    C = coassociation(member_labels)
    n = len(C)
    Z = scipy_linkage(squareform(1.0 - C, checks=False), method=linkage)
    if k == "lifetime":
        k = _largest_lifetime(Z, n)
    return labels_after(Z, n, n - k), C


def _spectral_partition(A, k, rng):
    """Normalized spectral embedding of an affinity matrix, then k-means."""
    from ._clustering import WhiBoClustering

    d = np.maximum(A.sum(axis=1), 1e-12)
    s = 1.0 / np.sqrt(d)
    L = s[:, None] * A * s[None, :]
    n = len(A)
    _, U = eigh(L, subset_by_index=[n - k, n - 1])
    norms = np.linalg.norm(U, axis=1, keepdims=True)
    U = U / np.where(norms > 0, norms, 1.0)
    return WhiBoClustering(k, n_init=10, random_state=rng.randint(2**31 - 1)).fit(U).labels_


def consensus_cspa(member_labels, k, rng=None, **_):
    C = coassociation(member_labels)
    return _spectral_partition(C, k, rng or np.random.RandomState(0)), C


def consensus_mcla(member_labels, k, **_):
    """Meta-clustering of the clusters (hyperedges) by Jaccard similarity."""
    edges = []
    for labels in member_labels:
        for c in np.unique(labels[labels >= 0]):
            edges.append(labels == c)
    H = np.array(edges, dtype=float)
    inter = H @ H.T
    sizes = H.sum(axis=1)
    union = sizes[:, None] + sizes[None, :] - inter
    J = np.divide(inter, union, out=np.zeros_like(inter), where=union > 0)
    m = len(H)
    if m <= k:
        meta = np.arange(m)
    else:
        Z = scipy_linkage(squareform(1.0 - J, checks=False), method="average")
        meta = labels_after(Z, m, m - k)
    association = np.array([H[meta == c].mean(axis=0) for c in range(meta.max() + 1)])
    labels = np.argmax(association, axis=0).astype(np.intp)
    labels[association.max(axis=0) <= 0] = -1
    return labels, None


def consensus_voting(member_labels, k, **_):
    """Relabel every member to the running consensus (Hungarian method), then majority vote."""
    n = member_labels.shape[1]
    votes = np.zeros((n, k))
    for labels in member_labels:
        seen = labels >= 0
        if votes.sum() == 0:
            current = labels
        else:
            reference = np.argmax(votes, axis=1)
            both = seen & (votes.sum(axis=1) > 0)
            mine = np.unique(labels[seen])
            table = np.zeros((len(mine), k))
            for a, c in enumerate(mine):
                table[a] = np.bincount(reference[both & (labels == c)], minlength=k)[:k]
            rows, cols = linear_sum_assignment(-table)
            mapping = dict(zip(mine[rows], cols))
            free = iter(c for c in range(k) if c not in set(cols))
            current = np.full(n, -1)
            for c in mine:
                target = mapping.get(c)
                if target is None:
                    target = next(free, None)
                if target is not None:
                    current[labels == c] = target
        ok = current >= 0
        votes[np.flatnonzero(ok), current[ok]] += 1
    labels = np.argmax(votes, axis=1).astype(np.intp)
    labels[votes.sum(axis=1) == 0] = -1
    return labels, None


CONSENSUS = Registry("combine clusterings", family="consensus", parameter="consensus")
CONSENSUS.add("eac", consensus_eac, ("evidence_accumulation", "coassociation"),
              description="Co-association matrix (how often two objects share a cluster), "
                          "then hierarchical clustering of 1 - co-association with linkage; "
                          "n_clusters='lifetime' cuts at the largest gap.",
              source="Evidence accumulation (EAC)",
              reference="Fred & Jain (2005), Combining multiple clusterings using evidence "
                        "accumulation, IEEE TPAMI 27(6):835-850.",
              search={"linkage": ["average", "single", "complete"]})
CONSENSUS.add("cspa", consensus_cspa, ("graph", "spectral"),
              description="The co-association matrix as a similarity graph, partitioned by "
                          "normalized spectral clustering (Strehl & Ghosh use METIS).",
              source="CSPA",
              reference="Strehl & Ghosh (2002), Cluster ensembles: a knowledge reuse framework "
                        "for combining multiple partitions, JMLR 3:583-617.")
CONSENSUS.add("mcla", consensus_mcla, ("meta_clustering", "hyperedges"),
              description="Every cluster of every member is a hyperedge; hyperedges are grouped "
                          "into n_clusters meta-clusters by average linkage on Jaccard "
                          "distances, and each object joins the meta-cluster it belongs to most "
                          "often.",
              source="MCLA",
              reference="Strehl & Ghosh (2002), JMLR 3:583-617.")
CONSENSUS.add("voting", consensus_voting, ("vote", "relabel"),
              description="Members are relabelled to the running consensus by the Hungarian "
                          "method, then every object takes its majority label.",
              source="Voting / BagClust",
              reference="Dudoit & Fridlyand (2003), Bagging to improve the accuracy of a "
                        "clustering procedure, Bioinformatics 19(9):1090-1099.")


class WhiBoConsensusClustering(ClusterMixin, BaseEstimator):
    """Consensus clustering (cluster ensemble) built from reusable components.

    ``n_estimators`` clusterings of perturbed data (``sampling``,
    ``feature_sampling``, ``k_range``) are combined by ``consensus``.

    Parameters
    ----------
    base_estimator : clusterer, default=None
        Cloned for every member; ``None`` means
        ``WhiBoClustering(n_init=1)`` (k-means). Its ``n_clusters`` (if it has
        one) is set to ``n_clusters`` or drawn from ``k_range``, and its
        ``random_state`` per member.
    n_estimators : int, default=20
    n_clusters : int or "lifetime", default=3
        Clusters of the consensus. ``"lifetime"`` (``consensus="eac"`` only)
        takes the number with the longest lifetime in the co-association
        dendrogram (Fred & Jain, 2005).
    sampling : {"none", "subsample", "bootstrap"}, default="subsample"
    max_samples : float or int, default=0.8
    feature_sampling : {"random_subspace", "random_projection"} or None, default=None
    max_features : float or int, default=0.5
    k_range : tuple of two ints, default=None
        Members get a random number of clusters in ``[k_min, k_max]``
        (Fred & Jain's split-and-merge ensembles); None uses ``n_clusters``.
    consensus : {"eac", "cspa", "mcla", "voting"}, default="eac"
    linkage : str, default="average"
        SciPy linkage of ``"eac"``.
    random_state : int, RandomState instance or None, default=None

    Attributes
    ----------
    labels_ : ndarray of shape (n_samples,)
    n_clusters_ : int
    member_labels_ : ndarray of shape (n_estimators, n_samples)
        Labels of every member, -1 for objects it did not see.
    coassociation_ : ndarray of shape (n_samples, n_samples)
        Co-association matrix (``"eac"`` and ``"cspa"``).
    estimators_ : list of clusterers
    n_features_in_ : int

    Examples
    --------
    >>> from sklearn.datasets import make_blobs
    >>> from pywhibo import WhiBoConsensusClustering
    >>> X, _ = make_blobs(n_samples=200, centers=3, random_state=0)
    >>> WhiBoConsensusClustering(n_clusters=3, random_state=0).fit(X).n_clusters_
    3
    """

    _whibo_family = "consensus"
    _search_parameters: ClassVar[dict] = {"k_range": [None, (2, 10), (5, 20)]}

    def __init__(self, base_estimator=None, n_estimators=20, n_clusters=3,
                 sampling="subsample", max_samples=0.8, feature_sampling=None, max_features=0.5,
                 k_range=None, consensus="eac", linkage="average", random_state=None):
        self.base_estimator = base_estimator
        self.n_estimators = n_estimators
        self.n_clusters = n_clusters
        self.sampling = sampling
        self.max_samples = max_samples
        self.feature_sampling = feature_sampling
        self.max_features = max_features
        self.k_range = k_range
        self.consensus = consensus
        self.linkage = linkage
        self.random_state = random_state

    def _check_params(self, n):
        if n < 2:
            raise ValueError(f"n_samples={n}: consensus clustering needs at least 2 objects.")
        if not isinstance(self.n_estimators, numbers.Integral) or self.n_estimators < 1:
            raise ValueError("n_estimators must be an integer >= 1.")
        consensus = CONSENSUS.canonical(self.consensus)
        if isinstance(self.n_clusters, str):
            if self.n_clusters != "lifetime":
                raise ValueError("n_clusters must be an integer or 'lifetime'.")
            if consensus != "eac":
                raise ValueError("n_clusters='lifetime' needs consensus='eac'.")
        elif not isinstance(self.n_clusters, numbers.Integral) or not 1 <= self.n_clusters <= n:
            raise ValueError(f"n_clusters must be an integer in [1, {n}], got "
                             f"{self.n_clusters!r}.")
        if self.k_range is not None:
            lo, hi = self.k_range
            if not (isinstance(lo, numbers.Integral) and isinstance(hi, numbers.Integral)
                    and 1 <= lo <= hi):
                raise ValueError("k_range must be a pair of integers 1 <= k_min <= k_max.")
        if not (isinstance(self.max_samples, numbers.Real) and self.max_samples > 0):
            raise ValueError("max_samples must be positive.")
        if not (isinstance(self.max_features, numbers.Real) and self.max_features > 0):
            raise ValueError("max_features must be positive.")
        return consensus

    def _base(self):
        if self.base_estimator is not None:
            return self.base_estimator
        from ._clustering import WhiBoClustering

        return WhiBoClustering(n_init=1)

    def fit(self, X, y=None):
        """Cluster ``X``."""
        from sklearn.utils.validation import validate_data

        X = validate_data(self, X, dtype=np.float64)
        n, d = X.shape
        self._check_params(n)
        rng = check_random_state(self.random_state)
        sample = SAMPLING.get(self.sampling)
        features = FEATURE_SAMPLING.get(self.feature_sampling) \
            if self.feature_sampling is not None else features_none
        base = self._base()
        params = base.get_params()
        member_labels = np.full((self.n_estimators, n), -1, dtype=np.intp)
        self.estimators_ = []
        for m in range(self.n_estimators):
            idx = sample(n, rng, self.max_samples)
            fmap = features(d, rng, self.max_features)
            est = clone(base)
            settings = {}
            if "n_clusters" in params:
                k = self.n_clusters if isinstance(self.n_clusters, numbers.Integral) else 2
                if self.k_range is not None:
                    k = int(rng.randint(self.k_range[0], self.k_range[1] + 1))
                settings["n_clusters"] = int(min(k, len(idx)))
            if "random_state" in params:
                settings["random_state"] = int(rng.randint(2**31 - 1))
            est.set_params(**settings)
            labels = est.fit(fmap.transform(X[idx])).labels_
            member_labels[m, idx] = np.asarray(labels, dtype=np.intp)
            self.estimators_.append(est)
        combine = CONSENSUS.get(self.consensus)
        labels, C = combine(member_labels, self.n_clusters, linkage=self.linkage,
                            rng=np.random.RandomState(rng.randint(2**31 - 1)))
        self.member_labels_ = member_labels
        if C is not None:
            self.coassociation_ = C
        elif hasattr(self, "coassociation_"):
            del self.coassociation_
        used = np.unique(labels[labels >= 0])
        out = np.full(n, -1, dtype=np.intp)
        out[labels >= 0] = np.searchsorted(used, labels[labels >= 0])
        self.labels_ = out
        self.n_clusters_ = len(used)
        return self
