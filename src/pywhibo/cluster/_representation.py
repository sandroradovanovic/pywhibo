"""Representation space: the space in which the representatives live.

* ``"kernel"``: an explicit kernel feature map (Nystroem). Clustering the mapped
  objects with the Euclidean distance and mean representatives is kernel
  k-means: exact when every object is a landmark (``n_landmarks >= n``),
  approximate kernel k-means (Chitta et al., 2011) otherwise.
* ``"spectral"``: the embedding of Ng, Jordan & Weiss (2002): the leading
  eigenvectors of the normalized affinity ``D^-1/2 A D^-1/2``, rows scaled to
  unit length. New objects are embedded by the Nystroem extension of the
  eigenvectors (Bengio et al., 2004).
"""

from __future__ import annotations

import numpy as np
from scipy.linalg import eigh
from scipy.spatial.distance import cdist
from sklearn.kernel_approximation import Nystroem
from sklearn.metrics.pairwise import PAIRWISE_KERNEL_FUNCTIONS

from .._registry import Registry

KERNELS = tuple(sorted(k for k in PAIRWISE_KERNEL_FUNCTIONS if k != "precomputed"))
AFFINITIES = ("nearest_neighbors", "rbf")


def scale_gamma(X):
    """``1 / (n_features * var(X))``, scikit-learn's ``"scale"`` choice."""
    var = float(X.var()) if X.size else 0.0
    return 1.0 / (X.shape[1] * var) if var > 0 else 1.0


class KernelMap:
    """Nystroem feature map of a kernel with up to ``n_landmarks`` landmarks."""

    def __init__(self, kernel="rbf", gamma=None, n_landmarks=300, random_state=None):
        self.kernel = kernel
        self.gamma = gamma
        self.n_landmarks = n_landmarks
        self.random_state = random_state

    def fit_transform(self, X):
        gamma = scale_gamma(X) if self.gamma is None else self.gamma
        params = {} if self.kernel in ("linear", "cosine") else {"gamma": gamma}
        self.gamma_ = gamma
        self.map_ = Nystroem(kernel=self.kernel, n_components=min(len(X), self.n_landmarks),
                             random_state=self.random_state, **params)
        return self.map_.fit_transform(X)

    def transform(self, X):
        return self.map_.transform(X)


class SpectralMap:
    """Normalized spectral embedding (Ng, Jordan & Weiss) with out-of-sample extension."""

    def __init__(self, n_components, affinity="nearest_neighbors", n_neighbors=10, gamma=None):
        self.n_components = n_components
        self.affinity = affinity
        self.n_neighbors = n_neighbors
        self.gamma = gamma

    def _affinity(self, X):
        """Affinities between the rows of ``X`` and the training objects."""
        D = cdist(X, self.X_, "sqeuclidean")
        same = D <= 0  # a training object itself: no self-affinity, as in training
        if self.affinity == "rbf":
            A = np.exp(-self.gamma_ * D)
            A[same] = 0.0
            return A
        k = self.k_
        D = np.where(same, np.inf, D)
        own = np.zeros_like(D)
        nearest = np.argpartition(D, k - 1, axis=1)[:, :k]
        np.put_along_axis(own, nearest, 1.0, axis=1)
        # x is among the k nearest neighbours of training object i
        theirs = (D <= self.radius_[None, :]).astype(float)
        return 0.5 * (own + theirs)

    def fit_transform(self, X):
        X = np.asarray(X, dtype=np.float64)
        n = len(X)
        self.X_ = X
        self.gamma_ = scale_gamma(X) if self.gamma is None else self.gamma
        if self.affinity == "rbf":
            A = np.exp(-self.gamma_ * cdist(X, X, "sqeuclidean"))
        else:
            self.k_ = max(1, min(self.n_neighbors, n - 1))
            D = cdist(X, X, "sqeuclidean")
            np.fill_diagonal(D, np.inf)
            nearest = np.argpartition(D, self.k_ - 1, axis=1)[:, :self.k_]
            C = np.zeros((n, n))
            np.put_along_axis(C, nearest, 1.0, axis=1)
            self.radius_ = np.take_along_axis(D, nearest, axis=1).max(axis=1)
            A = 0.5 * (C + C.T)
        np.fill_diagonal(A, 0.0)
        self.degree_ = np.maximum(A.sum(axis=1), 1e-12)
        s = 1.0 / np.sqrt(self.degree_)
        L = s[:, None] * A * s[None, :]
        m = min(self.n_components, n)
        values, vectors = eigh(L, subset_by_index=[n - m, n - 1])
        order = np.argsort(-values)
        self.eigenvalues_ = values[order]
        self.vectors_ = vectors[:, order]
        return self._normalize(self.vectors_)

    @staticmethod
    def _normalize(U):
        norms = np.linalg.norm(U, axis=1, keepdims=True)
        return U / np.where(norms > 0, norms, 1.0)

    def transform(self, X):
        A = self._affinity(np.asarray(X, dtype=np.float64))
        d = np.maximum(A.sum(axis=1), 1e-12)
        L = A / np.sqrt(d)[:, None] / np.sqrt(self.degree_)[None, :]
        values = np.where(np.abs(self.eigenvalues_) > 1e-12, self.eigenvalues_, 1e-12)
        return self._normalize(L @ self.vectors_ / values[None, :])


REPRESENTATION = Registry("choose representation space", family="cluster",
                          parameter="representation", optional=True)
REPRESENTATION.add(
    "kernel", "kernel", ("kernel_kmeans", "nystroem"),
    description="Cluster in the feature space of a kernel (kernel, kernel_gamma) through a "
                "Nystroem feature map with up to n_landmarks landmarks: kernel k-means, exact "
                "when every object is a landmark and approximate beyond. Non-convex clusters "
                "become separable.",
    source="Kernel k-means",
    reference="Scholkopf, Smola & Muller (1998), Nonlinear component analysis as a kernel "
              "eigenvalue problem, Neural Computation 10(5):1299-1319; Chitta, Jin, Havens & "
              "Jain (2011), Approximate kernel k-means, KDD, 895-903.",
    search={"kernel_gamma": [None, 0.1, 1.0, 10.0]})
REPRESENTATION.add(
    "spectral", "spectral", ("spectral_embedding", "njw"),
    description="Cluster the spectral embedding: the leading eigenvectors of the normalized "
                "affinity D^-1/2 A D^-1/2 (affinity: nearest_neighbors with n_neighbors, or "
                "rbf with kernel_gamma), rows scaled to unit length; one dimension per cluster. "
                "New objects through the Nystroem extension of the eigenvectors.",
    source="Spectral clustering",
    reference="Ng, Jordan & Weiss (2002), On spectral clustering: analysis and an algorithm, "
              "NIPS 14:849-856; Bengio et al. (2004), Out-of-sample extensions for LLE, Isomap, "
              "MDS, eigenmaps, and spectral clustering, NIPS 16.",
    search={"n_neighbors": [5, 10, 20]})
