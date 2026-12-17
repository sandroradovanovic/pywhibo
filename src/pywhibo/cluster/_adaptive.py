"""Per-cluster (adaptive) distances: feature weighting and cluster shape.

Both sub-problems make the cost of an object depend on the cluster, through
parameters estimated from the current partition. An adaptive metric has two
methods:

* ``fit(X, centers, W) -> params``: parameters from the data, the
  representatives and an ``(n_samples, n_clusters)`` membership matrix ``W``
  (one-hot for hard assignments);
* ``cross(X, centers, params) -> (n_samples, n_clusters)`` costs;
  ``params=None`` gives the starting form (uniform weights, identity
  covariances).

:class:`~pywhibo.WhiBoClustering` alternates assignment, update of the
representatives and ``fit`` of the parameters in its refinement loop.
"""

from __future__ import annotations

import numpy as np
from scipy.linalg import solve_triangular
from scipy.special import logsumexp

from .._registry import Registry

# ---------------------------------------------------------------------------
# Feature weighting
# ---------------------------------------------------------------------------

#: Exponent p of the per-feature dissimilarity |x_j - c_j|^p, and whether the cost is
#: returned as a p-th root (a distance) rather than a sum of powers, per distance name.
WEIGHTABLE_DISTANCES = {
    "euclidean": (2.0, True),
    "squared_euclidean": (2.0, False),
    "manhattan": (1.0, True),
    "minkowski": (None, True),  # p = minkowski_p
}


def _onehot(labels, k):
    W = np.zeros((len(labels), k))
    assigned = labels >= 0
    W[np.flatnonzero(assigned), labels[assigned]] = 1.0
    return W


def _dispersions(X, centers, W, p):
    """``D[k, j] = sum_i W[i, k] |x_ij - c_kj|^p``."""
    D = np.empty((len(centers), X.shape[1]))
    for k, c in enumerate(centers):
        D[k] = W[:, k] @ np.abs(X - c) ** p
    return D


def _inverse_ratio_weights(D, exponent):
    """``w_j = 1 / sum_t (D_j / D_t)^(1 / (exponent - 1))`` along the last axis.

    The optimal weights of a cost ``sum_j w_j^exponent D_j`` under ``sum_j w_j = 1``
    (Huang et al., 2005). A tiny relative constant keeps features of zero dispersion
    finite; they then get (almost) all the weight, as in the papers.
    """
    D = np.asarray(D, dtype=np.float64)
    scale = D.mean(axis=-1, keepdims=True)
    D = D + 1e-9 * np.where(scale > 0, scale, 1.0) + 1e-300
    inv = D ** (-1.0 / (exponent - 1.0))
    return inv / inv.sum(axis=-1, keepdims=True)


class FeatureWeighting:
    """Weighted per-feature dissimilarities ``sum_j w_kj^beta |x_j - c_kj|^p``.

    ``kind`` is ``"wkmeans"`` (one weight per feature, exponent ``beta``),
    ``"ewkm"`` (one weight per feature and cluster, entropy-regularised, exponent
    1) or ``"minkowski_weighted"`` (per feature and cluster, exponent ``p``).
    """

    shape_based = False

    def __init__(self, kind, p, root, beta=2.0, gamma=0.1):
        self.kind = kind
        self.p = float(p)
        self.root = bool(root)
        self.beta = {"wkmeans": float(beta), "ewkm": 1.0, "minkowski_weighted": self.p}[kind]
        self.gamma = float(gamma)

    def fit(self, X, centers, W):
        D = _dispersions(X, centers, W, self.p)
        if self.kind == "wkmeans":
            weights = np.broadcast_to(_inverse_ratio_weights(D.sum(axis=0), self.beta),
                                      D.shape).copy()
        elif self.kind == "ewkm":
            sizes = W.sum(axis=0)[:, None]
            mean = D / np.where(sizes > 0, sizes, 1.0)
            E = -mean / self.gamma
            weights = np.exp(E - E.max(axis=1, keepdims=True))
            weights /= weights.sum(axis=1, keepdims=True)
        else:
            weights = _inverse_ratio_weights(D, self.p)
        return {"weights": weights}

    def cross(self, X, centers, params):
        k, d = centers.shape
        weights = np.full((k, d), 1.0 / max(d, 1)) if params is None else params["weights"]
        factors = weights ** self.beta
        S = np.empty((len(X), k))
        for j, c in enumerate(centers):
            S[:, j] = (np.abs(X - c) ** self.p) @ factors[j]
        return S ** (1.0 / self.p) if self.root else S

    @staticmethod
    def subset(params, idx):
        return {"weights": params["weights"][idx]}

    @staticmethod
    def attributes(params):
        return {"feature_weights": params["weights"].copy()}


# ---------------------------------------------------------------------------
# Cluster shape (Gaussian clusters)
# ---------------------------------------------------------------------------

#: Shapes whose cost is the classification likelihood (can be negative).
LIKELIHOOD_SHAPES = ("spherical", "diagonal", "full", "tied")


class ClusterShape:
    """Gaussian clusters: per-cluster covariances and mixing proportions.

    For ``spherical``, ``diagonal``, ``full`` and ``tied`` covariances the cost of
    object ``x`` for cluster ``k`` is the classification likelihood cost
    ``(x - c_k)' S_k^-1 (x - c_k) + log det S_k - 2 log pi_k`` (twice the
    negative log density, without the constant). For ``gustafson_kessel`` it is
    the Mahalanobis distance with ``S_k`` scaled to determinant 1 (shape, not
    volume) and equal proportions: a positive distance, returned as a root when
    ``root``.
    """

    shape_based = True

    def __init__(self, kind, reg_covar=1e-6, root=True):
        self.kind = kind
        self.reg = float(reg_covar)
        self.root = bool(root)

    @property
    def likelihood(self):
        return self.kind in LIKELIHOOD_SHAPES

    def fit(self, X, centers, W):
        d = X.shape[1]
        k = len(centers)
        sizes = W.sum(axis=0)
        safe = np.where(sizes > 0, sizes, 1.0)
        proportions = sizes / max(sizes.sum(), 1e-300)
        cov = np.empty((k, d, d))
        for j, c in enumerate(centers):
            R = X - c
            if self.kind in ("full", "gustafson_kessel", "tied"):
                cov[j] = (W[:, j, None] * R).T @ R / safe[j]
            elif self.kind == "diagonal":
                cov[j] = np.diag(W[:, j] @ R**2 / safe[j])
            else:  # spherical
                cov[j] = np.eye(d) * (W[:, j] @ (R**2).sum(axis=1) / (safe[j] * d))
        if self.kind == "tied":
            pooled = np.tensordot(sizes, cov, axes=1) / max(sizes.sum(), 1e-300)
            cov[:] = pooled
        cov += self.reg * np.eye(d)
        return {"covariances": cov, "proportions": proportions}

    def cross(self, X, centers, params):
        n, d = X.shape
        k = len(centers)
        out = np.empty((n, k))
        if params is None:
            for j, c in enumerate(centers):
                out[:, j] = ((X - c) ** 2).sum(axis=1)
            if self.likelihood:
                out += 2.0 * np.log(k)
            elif self.root:
                out = np.sqrt(out)
            return out
        cov, proportions = params["covariances"], params["proportions"]
        for j, c in enumerate(centers):
            L = np.linalg.cholesky(cov[j])
            z = solve_triangular(L, (X - c).T, lower=True)
            maha = (z**2).sum(axis=0)
            logdet = 2.0 * np.log(np.diag(L)).sum()
            if self.likelihood:
                out[:, j] = maha + logdet - 2.0 * np.log(max(proportions[j], 1e-300))
            else:  # unit determinant: maha * det(S)^(1/d)
                out[:, j] = maha * np.exp(logdet / d)
        if not self.likelihood and self.root:
            out = np.sqrt(np.maximum(out, 0.0))
        return out

    @staticmethod
    def subset(params, idx):
        p = params["proportions"][idx]
        return {"covariances": params["covariances"][idx],
                "proportions": p / max(p.sum(), 1e-300)}

    def attributes(self, params):
        cov = params["covariances"]
        if self.kind == "spherical":
            cov = cov[:, 0, 0].copy()
        elif self.kind == "diagonal":
            cov = np.diagonal(cov, axis1=1, axis2=2).copy()
        elif self.kind == "tied":
            cov = cov[0].copy()
        else:
            cov = cov.copy()
        return {"covariances": cov, "weights": params["proportions"].copy()}


def gaussian_memberships(C):
    """Posterior memberships ``softmax(-c / 2)`` of the classification likelihood costs."""
    E = -0.5 * np.where(np.isfinite(C), C, np.inf)
    E = E - np.max(np.where(np.isfinite(E), E, -np.inf), axis=1, keepdims=True)
    W = np.exp(E)
    W[~np.isfinite(W)] = 0.0
    total = W.sum(axis=1, keepdims=True)
    empty = total[:, 0] <= 0
    W[empty] = 1.0
    total[empty] = C.shape[1]
    return W / total


def gaussian_log_likelihood(C, n_features):
    """Log-likelihood ``sum_i log sum_k pi_k N(x_i | c_k, S_k)`` from the costs."""
    return float(logsumexp(-0.5 * C, axis=1).sum()
                 - 0.5 * len(C) * n_features * np.log(2 * np.pi))


# ---------------------------------------------------------------------------
# Registries
# ---------------------------------------------------------------------------

FEATURE_WEIGHTING = Registry("weight features", family="cluster",
                             parameter="feature_weighting", optional=True)
FEATURE_WEIGHTING.add(
    "wkmeans", "wkmeans", ("w_kmeans", "weighted_kmeans", "huang"),
    description="One weight per feature, learned with the representatives: the cost is "
                "sum_j w_j^beta |x_j - c_j|^p and w_j = 1 / sum_t (D_j / D_t)^(1 / (beta - 1)) "
                "for the within-cluster dispersions D_j (beta = weight_exponent > 1).",
    source="W-k-means",
    reference="Huang, Ng, Rong & Li (2005), Automated variable weighting in k-means type "
              "clustering, IEEE TPAMI 27(5):657-668.",
    search={"weight_exponent": [1.5, 2.0, 3.0]})
FEATURE_WEIGHTING.add(
    "ewkm", "ewkm", ("entropy_weighting", "entropy_weighted"),
    description="One weight per feature and cluster (subspace clustering): w_kj = "
                "softmax_j(-D_kj / weight_entropy) for the mean dispersion D_kj of feature j in "
                "cluster k; cost sum_j w_kj |x_j - c_kj|^p.",
    source="Entropy-weighted k-means",
    reference="Jing, Ng & Huang (2007), An entropy weighting k-means algorithm for subspace "
              "clustering of high-dimensional sparse data, IEEE TKDE 19(8):1026-1041.",
    search={"weight_entropy": [0.05, 0.1, 0.3, 1.0]})
FEATURE_WEIGHTING.add(
    "minkowski_weighted", "minkowski_weighted", ("mwk", "mwk_means", "minkowski_weighting"),
    description="One weight per feature and cluster with the Minkowski exponent p as weight "
                "exponent: cost sum_j w_kj^p |x_j - c_kj|^p, w_kj = 1 / sum_t (D_kj / "
                "D_kt)^(1 / (p - 1)); use with update='lp_center' (p > 1).",
    source="MWK-means",
    reference="de Amorim & Mirkin (2012), Minkowski metric, feature weighting and anomalous "
              "cluster initializing in K-Means clustering, Pattern Recognition 45(3):1061-1075.")

CLUSTER_SHAPE = Registry("model cluster shape", family="cluster", parameter="cluster_shape",
                         optional=True)
_CELEUX = ("Celeux & Govaert (1992), A classification EM algorithm for clustering and two "
           "stochastic versions, Computational Statistics & Data Analysis 14(3):315-332.")
for _name, _desc in [
    ("spherical", "One variance per cluster (S_k = s_k^2 I)."),
    ("diagonal", "One variance per feature and cluster (axis-aligned ellipsoids)."),
    ("full", "A full covariance matrix per cluster (any ellipsoid)."),
    ("tied", "One full covariance matrix shared by all clusters."),
]:
    CLUSTER_SHAPE.add(
        _name, _name, (),
        description=_desc + " Cost (x - c_k)' S_k^-1 (x - c_k) + log det S_k - 2 log pi_k, the "
                            "classification likelihood: hard assignment is classification EM, "
                            "assignment='gaussian' is EM for a Gaussian mixture.",
        source="Gaussian mixture / CEM", reference=_CELEUX,
        search={"reg_covar": [1e-6, 1e-3]})
CLUSTER_SHAPE.add(
    "gustafson_kessel", "gustafson_kessel", ("gk", "gustafson"),
    description="Full covariance per cluster scaled to determinant 1: clusters may differ in "
                "shape and orientation but not in volume. A positive distance, so it also "
                "works with the fuzzy assignment (the Gustafson-Kessel algorithm).",
    source="Gustafson-Kessel",
    reference="Gustafson & Kessel (1979), Fuzzy clustering with a fuzzy covariance matrix, "
              "IEEE Conference on Decision and Control, 761-766.")
