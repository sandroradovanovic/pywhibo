"""WhiBo generic nearest-neighbour algorithm as scikit-learn estimators."""

from __future__ import annotations

import numbers

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin, RegressorMixin
from sklearn.utils import check_random_state
from sklearn.utils.multiclass import check_classification_targets
from sklearn.utils.validation import check_is_fitted, validate_data

from ._components import (
    DISTANCE,
    FEATURE_WEIGHTING,
    NEIGHBOURHOOD,
    NORMALIZATION,
    PROTOTYPE_GENERATION,
    PROTOTYPE_SELECTION,
    VOTE_WEIGHTING,
    IVANOVIC_DISTANCES,
    Space,
    ivanovic_coefficients,
    needs_bandwidth,
    resolve_ivanovic_order,
)

NEIGHBORS_PRESETS = {
    "knn": dict(),
    "weighted_knn": dict(n_neighbors=7, normalization="z", distance="minkowski", p=2,
                         vote_weighting="optimal"),
    "enn_knn": dict(prototype_selection="enn"),
    "cnn_1nn": dict(n_neighbors=1, prototype_selection="cnn"),
    "prototype_nn": dict(n_neighbors=1, prototype_generation="cluster_centres"),
}


def neighbors_component_grid():
    """Parameter grid over the main nearest-neighbour components (1152 algorithms)."""
    return {
        "normalization": ["none", "z", "minmax"],
        "distance": ["euclidean", "manhattan", "chebyshev", "cosine"],
        "neighbourhood": ["k", "adaptive"],
        "vote_weighting": ["uniform", "inverse_distance", "gaussian", "optimal"],
        "prototype_selection": [None, "enn", "allknn", "cnn"],
        "feature_weighting": [None, "mutual_information", "relief"],
    }


class _BaseWhiBoKNN(BaseEstimator):
    _whibo_family = "neighbors"
    _is_classifier = True

    # ------------------------------------------------------------------
    # Parameters and the metric space
    # ------------------------------------------------------------------

    def _check_common(self):
        if not isinstance(self.n_neighbors, numbers.Integral) or self.n_neighbors < 1:
            raise ValueError(f"n_neighbors must be an integer >= 1, got {self.n_neighbors!r}.")
        if not isinstance(self.neighbourhood, str):
            raise ValueError("neighbourhood must be 'k', 'radius' or 'adaptive'.")
        self._mode = NEIGHBOURHOOD.get(self.neighbourhood)
        if not self.radius > 0:
            raise ValueError("radius must be > 0.")
        if not self.p > 0:
            raise ValueError("p must be > 0.")
        self._weights_fn()  # fail early on an unknown vote weighting

    def _fit_space(self, X, y):
        """Normalize, weight features and build the metric on the training data."""
        if isinstance(self.normalization, str):
            self._normalizer = NORMALIZATION.get(self.normalization)
            self.normalization_params_ = self._normalizer.fit(X)
            Z = self._normalizer.transform(X, self.normalization_params_)
        elif self.normalization is None:
            self._normalizer, self.normalization_params_ = None, None
            Z = X
        else:
            raise ValueError("normalization must be a component name or None.")
        Z = np.asarray(Z, dtype=float)
        rng = np.random.default_rng(check_random_state(self.random_state).randint(2**31 - 1))
        if self.feature_weighting is None:
            self.feature_weights_ = np.ones(X.shape[1])
        else:
            fn = FEATURE_WEIGHTING.get(self.feature_weighting)
            self.feature_weights_ = np.asarray(fn(Z, y, self._is_classifier, rng), dtype=float)
        Z = Z * self.feature_weights_
        metric = self.distance if callable(self.distance) else DISTANCE.get(self.distance)
        VI = w = None
        if metric == "mahalanobis":
            cov = np.cov(Z, rowvar=False) if len(Z) > 1 else np.eye(Z.shape[1])
            VI = np.linalg.pinv(np.atleast_2d(cov))
        elif isinstance(metric, str) and metric in IVANOVIC_DISTANCES:
            squared = IVANOVIC_DISTANCES[metric]
            self.ivanovic_order_ = resolve_ivanovic_order(Z, squared, self.ivanovic_order)
            w = ivanovic_coefficients(Z, squared=squared, order=self.ivanovic_order_)
        self._space = Space(metric, p=float(self.p), VI=VI, w=w)
        return Z, rng

    def _transform(self, X):
        Z = X if self._normalizer is None else self._normalizer.transform(
            X, self.normalization_params_)
        return np.asarray(Z, dtype=float) * self.feature_weights_

    # ------------------------------------------------------------------
    # Neighbourhoods
    # ------------------------------------------------------------------

    def _weights_fn(self):
        return VOTE_WEIGHTING.get(self.vote_weighting)

    def _neighbourhood(self, Q):
        """Padded ``(distances, indices, mask, bandwidth)`` of the voting prototypes."""
        R = self.prototypes_
        n_ref = len(R)
        k = int(min(self.n_neighbors, n_ref))
        bandwidth_needed = needs_bandwidth(self._weights_fn())
        if self._mode == "k":
            D, I = self._space.kneighbors(Q, R, k + 1 if bandwidth_needed else k)
            if D.shape[1] > k:
                bandwidth = D[:, k]
                D, I = D[:, :k], I[:, :k]
            else:
                bandwidth = D[:, -1] if D.shape[1] else np.ones(len(Q))
            return D, I, np.ones(D.shape, dtype=bool), bandwidth
        if self._mode == "adaptive":
            k_max = int(min(self.prototype_k_.max(), n_ref))
            D, I = self._space.kneighbors(Q, R, min(k_max + 1, n_ref))
            k_q = np.minimum(self.prototype_k_[I[:, 0]], D.shape[1])
            mask = np.arange(D.shape[1])[None, :] < k_q[:, None]
            nxt = np.minimum(k_q, D.shape[1] - 1)
            bandwidth = D[np.arange(len(Q)), nxt]
            return D, I, mask, bandwidth
        # radius: every prototype within the radius, else the k nearest
        D = self._space.cdist(Q, R)
        order = np.argsort(D, axis=1, kind="stable")
        D = np.take_along_axis(D, order, axis=1)
        mask = D <= self.radius
        empty = ~mask.any(axis=1)
        mask[empty, :k] = True
        width = max(int(mask.sum(axis=1).max()), 1)
        D, I, mask = D[:, :width], order[:, :width], mask[:, :width]
        far = np.where(mask, D, -np.inf).max(axis=1)
        bandwidth = np.where(empty, far, self.radius)
        bandwidth = np.maximum(bandwidth, far)
        return D, I, mask, bandwidth

    def _vote_weights(self, D, mask, bandwidth):
        w = np.asarray(self._weights_fn()(D, mask, bandwidth, self.n_features_in_), dtype=float)
        w = np.where(mask, np.nan_to_num(w, nan=0.0, posinf=0.0), 0.0)
        dead = w.sum(axis=1) <= 0
        w[dead] = mask[dead]  # fall back to uniform votes
        return w

    def _chunks(self, n):
        n_ref = max(len(self.prototypes_), 1)
        step = n if self._mode != "radius" else max(1, 2_000_000 // n_ref)
        for start in range(0, n, max(step, 1)):
            yield slice(start, start + step)

    # ------------------------------------------------------------------
    # Adaptive k
    # ------------------------------------------------------------------

    def _adaptive_k(self, Z, y):
        """k of each prototype: best smoothed leave-one-out loss over k = 1..n_neighbors."""
        n = len(Z)
        k_max = int(min(self.n_neighbors, n - 1))
        if k_max < 1:
            return np.ones(n, dtype=np.intp)
        _, I = self._space.kneighbors(Z, Z, k_max, exclude_self=True)
        loss = self._loo_loss(y, I)  # (n, k_max)
        smoothed = loss + loss[I].sum(axis=1)  # the row and its neighbours
        return (np.argmin(smoothed, axis=1) + 1).astype(np.intp)

    # ------------------------------------------------------------------
    # Inspection
    # ------------------------------------------------------------------

    def kneighbors(self, X, n_neighbors=None):
        """Distances to and indices of the nearest prototypes (in ``prototypes_``)."""
        check_is_fitted(self)
        X = validate_data(self, X, reset=False, dtype=np.float64)
        k = self.n_neighbors if n_neighbors is None else n_neighbors
        return self._space.kneighbors(self._transform(X), self.prototypes_, k)

    @classmethod
    def from_preset(cls, name, **overrides):
        """A classic nearest-neighbour algorithm: see ``NEIGHBORS_PRESETS``."""
        key = name.strip().lower().replace("-", "_")
        if key not in NEIGHBORS_PRESETS:
            raise ValueError(f"Unknown preset {name!r}. Available: {sorted(NEIGHBORS_PRESETS)}.")
        return cls(**{**NEIGHBORS_PRESETS[key], **overrides})


class WhiBoKNNClassifier(ClassifierMixin, _BaseWhiBoKNN):
    """White-box nearest-neighbour classifier built from reusable components.

    The generic algorithm normalizes the data, weights the features, edits or
    condenses the training set (prototype selection), optionally replaces it
    by generated prototypes, and classifies a query by a weighted vote of the
    prototypes in its neighbourhood. Each step is a parameter that takes a
    component name or a callable (see :mod:`pywhibo.neighbors._components`).

    Parameters
    ----------
    n_neighbors : int, default=5
        k of the ``"k"`` neighbourhood; the largest k of ``"adaptive"``; the
        fallback of ``"radius"``.
    neighbourhood : {"k", "radius", "adaptive"}, default="k"
        Sub-problem *Define neighbourhood*.
    radius : float, default=1.0
        Radius of the ``"radius"`` neighbourhood (in the normalized space).
    normalization : str or None, default="none"
        Sub-problem *Normalize data* (the clustering normalizations).
    distance : str or callable, default="euclidean"
        Sub-problem *Measure distance*: ``"euclidean"``,
        ``"squared_euclidean"``, ``"manhattan"``, ``"chebyshev"``,
        ``"minkowski"``, ``"mahalanobis"``, ``"canberra"``, ``"cosine"``,
        ``"correlation"``, ``"sorensen"``, ``"ivanovic"`` (Ivanovic
        I-distance), ``"ivanovic_squared"`` (Jeremic's I2-distance) or a
        callable. The I-distances weight the features by standard deviations
        and partial correlations of the (normalized, feature-weighted)
        training data, in the order set by ``ivanovic_order``.
    p : float, default=2
        Order of the ``"minkowski"`` distance.
    ivanovic_order : {"correlation", "given"} or array-like, default="correlation"
        Order in which the features enter the ``"ivanovic"`` and
        ``"ivanovic_squared"`` distances. ``"correlation"`` orders them by
        decreasing absolute correlation with the I-distance, repeated until
        the order is stable (Jeremic et al.); ``"given"`` keeps the column
        order; an array gives the feature indices, most important first. The
        order used is stored in ``ivanovic_order_``.
    vote_weighting : str or callable, default="uniform"
        Sub-problem *Weight votes*: ``"uniform"``, ``"inverse_distance"``,
        ``"inverse_squared"``, kernels (``"gaussian"``, ``"epanechnikov"``,
        ``"tricube"``, ``"triangular"``, ``"biweight"``, ``"cosine_kernel"``),
        ``"dudani"`` or ``"optimal"``.
    prototype_selection : str, callable or None, default=None
        Sub-problem *Select prototypes*: ``"enn"``, ``"renn"``, ``"allknn"`` or
        ``"cnn"``.
    editing_neighbors : int, default=3
        k used by the editing components.
    prototype_generation : str, callable or None, default=None
        Sub-problem *Generate prototypes*: ``"cluster_centres"`` or ``"lvq1"``.
    n_prototypes : int, default=5
        Prototypes generated per class.
    feature_weighting : str, callable or None, default=None
        Sub-problem *Weight features*: ``"mutual_information"`` or ``"relief"``.
    random_state : int, RandomState instance or None, default=None

    Attributes
    ----------
    classes_ : ndarray of shape (n_classes,)
    prototypes_ : ndarray of shape (n_prototypes, n_features)
        Reference set in the normalized, feature-weighted space.
    prototype_labels_ : ndarray of shape (n_prototypes,)
    prototype_k_ : ndarray of shape (n_prototypes,)
        Per-prototype k (``neighbourhood="adaptive"`` only).
    feature_weights_ : ndarray of shape (n_features,)

    Examples
    --------
    >>> from sklearn.datasets import load_iris
    >>> from pywhibo.neighbors import WhiBoKNNClassifier
    >>> X, y = load_iris(return_X_y=True)
    >>> clf = WhiBoKNNClassifier(normalization="z", vote_weighting="optimal").fit(X, y)
    >>> clf.score(X, y) > 0.9
    True
    """

    _is_classifier = True

    def __init__(
        self,
        n_neighbors=5,
        neighbourhood="k",
        radius=1.0,
        normalization="none",
        distance="euclidean",
        p=2,
        ivanovic_order="correlation",
        vote_weighting="uniform",
        prototype_selection=None,
        editing_neighbors=3,
        prototype_generation=None,
        n_prototypes=5,
        feature_weighting=None,
        random_state=None,
    ):
        self.n_neighbors = n_neighbors
        self.neighbourhood = neighbourhood
        self.radius = radius
        self.normalization = normalization
        self.distance = distance
        self.p = p
        self.ivanovic_order = ivanovic_order
        self.vote_weighting = vote_weighting
        self.prototype_selection = prototype_selection
        self.editing_neighbors = editing_neighbors
        self.prototype_generation = prototype_generation
        self.n_prototypes = n_prototypes
        self.feature_weighting = feature_weighting
        self.random_state = random_state

    def fit(self, X, y):
        """Build the prototype set from ``X`` and ``y``."""
        self._check_common()
        for name in ("editing_neighbors", "n_prototypes"):
            value = getattr(self, name)
            if not isinstance(value, numbers.Integral) or value < 1:
                raise ValueError(f"{name} must be an integer >= 1, got {value!r}.")
        X, y = validate_data(self, X, y, dtype=np.float64)
        check_classification_targets(y)
        self.classes_, y_enc = np.unique(y, return_inverse=True)
        Z, rng = self._fit_space(X, y_enc)

        if self.prototype_selection is not None:
            keep = np.asarray(
                PROTOTYPE_SELECTION.get(self.prototype_selection)(
                    Z, y_enc, self._space, self.editing_neighbors, rng),
                dtype=np.intp,
            )
            if len(keep):
                Z, y_enc = Z[keep], y_enc[keep]
        if self.prototype_generation is not None:
            Z, y_enc = PROTOTYPE_GENERATION.get(self.prototype_generation)(
                Z, y_enc, self.n_prototypes, rng)
            Z, y_enc = np.asarray(Z, dtype=float), np.asarray(y_enc, dtype=np.intp)
        self.prototypes_ = Z
        self._y_proto = y_enc
        self.prototype_labels_ = self.classes_[y_enc]
        if self._mode == "adaptive":
            self.prototype_k_ = self._adaptive_k(Z, y_enc)
        return self

    def _loo_loss(self, y, I):
        n_classes = len(self.classes_)
        n, k_max = I.shape
        votes = np.zeros((n, n_classes))
        loss = np.empty((n, k_max))
        rows = np.arange(n)
        for k in range(k_max):
            np.add.at(votes, (rows, y[I[:, k]]), 1)
            loss[:, k] = np.argmax(votes, axis=1) != y
        return loss

    def predict_proba(self, X):
        """Weighted class votes of each sample's neighbourhood, normalized."""
        check_is_fitted(self)
        X = validate_data(self, X, reset=False, dtype=np.float64)
        Q = self._transform(X)
        n_classes = len(self.classes_)
        proba = np.zeros((len(Q), n_classes))
        for sl in self._chunks(len(Q)):
            D, I, mask, bandwidth = self._neighbourhood(Q[sl])
            w = self._vote_weights(D, mask, bandwidth)
            labels = self._y_proto[I]
            block = np.zeros((len(D), n_classes))
            for c in range(n_classes):
                block[:, c] = (w * (labels == c)).sum(axis=1)
            proba[sl] = block
        total = proba.sum(axis=1, keepdims=True)
        return proba / np.where(total > 0, total, 1.0)

    def predict(self, X):
        """Class with the largest weighted vote (ties: the first class)."""
        proba = self.predict_proba(X)
        return self.classes_[np.argmax(proba, axis=1)]


class WhiBoKNNRegressor(RegressorMixin, _BaseWhiBoKNN):
    """White-box nearest-neighbour regressor built from reusable components.

    Predicts the vote-weighted mean target of the neighbourhood. Shares the
    normalization, feature weighting (``"mutual_information"``), distance,
    neighbourhood and vote weighting components of
    :class:`WhiBoKNNClassifier`; the ``"adaptive"`` neighbourhood picks the k
    with the smallest smoothed leave-one-out squared error.
    """

    _is_classifier = False

    def __init__(
        self,
        n_neighbors=5,
        neighbourhood="k",
        radius=1.0,
        normalization="none",
        distance="euclidean",
        p=2,
        ivanovic_order="correlation",
        vote_weighting="uniform",
        feature_weighting=None,
        random_state=None,
    ):
        self.n_neighbors = n_neighbors
        self.neighbourhood = neighbourhood
        self.radius = radius
        self.normalization = normalization
        self.distance = distance
        self.p = p
        self.ivanovic_order = ivanovic_order
        self.vote_weighting = vote_weighting
        self.feature_weighting = feature_weighting
        self.random_state = random_state

    def fit(self, X, y):
        """Store the (normalized, weighted) training set."""
        self._check_common()
        X, y = validate_data(self, X, y, dtype=np.float64, y_numeric=True)
        Z, _ = self._fit_space(X, y)
        self.prototypes_ = Z
        self._y_proto = np.asarray(y, dtype=float)
        if self._mode == "adaptive":
            self.prototype_k_ = self._adaptive_k(Z, self._y_proto)
        return self

    def _loo_loss(self, y, I):
        cumulative = np.cumsum(y[I], axis=1) / np.arange(1, I.shape[1] + 1)
        return (cumulative - y[:, None]) ** 2

    def predict(self, X):
        """Vote-weighted mean target of each sample's neighbourhood."""
        check_is_fitted(self)
        X = validate_data(self, X, reset=False, dtype=np.float64)
        Q = self._transform(X)
        out = np.empty(len(Q))
        for sl in self._chunks(len(Q)):
            D, I, mask, bandwidth = self._neighbourhood(Q[sl])
            w = self._vote_weights(D, mask, bandwidth)
            out[sl] = (w * self._y_proto[I]).sum(axis=1) / w.sum(axis=1)
        return out
