"""Normalization and distance components shared by the clustering estimators."""

from __future__ import annotations

import numpy as np
from sklearn.base import clone

from .._registry import normalize_name
from ._components import (
    DISTANCE,
    IVANOVIC_DISTANCES,
    NORMALIZATION,
    BregmanMetric,
    IvanovicMetric,
    ScipyMetric,
    _square_distances,
    normalization_fit,
    normalization_transform,
    resolve_metric,
)

#: Distances that are not symmetric and cannot build a dissimilarity matrix.
ASYMMETRIC = ("kl_divergence", "itakura_saito")

#: Search values of normalization and distance for the estimators that reuse them.
NORMALIZATION_SEARCH = [None, "z", "minmax", "robust"]
DISTANCE_SEARCH = ["euclidean", "manhattan", "chebyshev", "cosine", "correlation", "mahalanobis"]


class Normalizer:
    """The *normalize data* sub-problem: a component name or a scikit-learn transformer."""

    def __init__(self, spec):
        self.spec = spec

    def fit(self, X):
        spec = self.spec
        if spec is None or (isinstance(spec, str) and normalize_name(spec) in ("none", "no")):
            self.params_ = None
        elif isinstance(spec, str):
            NORMALIZATION.canonical(spec)
            self.params_ = normalization_fit(spec, X)
        elif hasattr(spec, "fit") and hasattr(spec, "transform"):
            self.params_ = clone(spec).fit(X)
        else:
            raise TypeError("normalization must be None, a name, or a scikit-learn transformer.")
        return self

    def transform(self, X):
        if self.params_ is None:
            return X
        if isinstance(self.params_, dict):
            return normalization_transform(X, self.params_)
        return np.asarray(self.params_.transform(X), dtype=np.float64)


def fit_metric(distance, X, minkowski_p=2.0, ivanovic_order="correlation", symmetric=True):
    """The *measure distance* component, with parameters estimated from ``X``."""
    if symmetric and isinstance(distance, str) and distance in DISTANCE and \
            DISTANCE.canonical(distance) in ASYMMETRIC:
        raise ValueError(f"distance={distance!r} is not symmetric; choose another distance.")
    metric = resolve_metric(distance)
    if isinstance(metric, str) and metric == "minkowski":
        return ScipyMetric("minkowski", p=float(minkowski_p))
    if isinstance(metric, str) and metric == "mahalanobis":
        VI = np.linalg.pinv(np.atleast_2d(np.cov(X, rowvar=False))) if len(X) > 1 \
            else np.eye(X.shape[1])
        return ScipyMetric("mahalanobis", VI=VI)
    if isinstance(metric, str) and metric in IVANOVIC_DISTANCES:
        return IvanovicMetric.fit(X, squared=IVANOVIC_DISTANCES[metric], order=ivanovic_order)
    if isinstance(metric, str) and metric == "jensenshannon" and np.any(X < 0):
        raise ValueError("The 'jensen_shannon' distance needs non-negative data; use a "
                         "normalization such as 'minmax' or 'softmax'.")
    if isinstance(metric, BregmanMetric):
        metric.check(X)
    return metric


def distance_matrix(X, metric):
    """Symmetric ``(n, n)`` distance matrix with a zero diagonal and finite entries."""
    D = np.asarray(_square_distances(X, metric), dtype=np.float64)
    D = 0.5 * (D + D.T)
    np.fill_diagonal(D, 0.0)
    if not np.isfinite(D).all():
        finite = D[np.isfinite(D)]
        D[~np.isfinite(D)] = (finite.max() if finite.size else 1.0) * 2 + 1
    return D


def validate_numeric(estimator, X, reset=True):
    from sklearn.utils.validation import validate_data

    return validate_data(estimator, X, reset=reset, dtype=np.float64)
