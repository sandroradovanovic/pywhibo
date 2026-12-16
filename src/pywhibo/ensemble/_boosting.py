"""Gradient boosting engine shared by the WhiBo ensemble classifier and regressor.

The engine fits ``K`` raw outputs per case (``K = 1`` for regression and binary
classification, one per class for multiclass log loss). Each round computes the
loss derivatives ``g`` and ``h`` at the current raw predictions, draws the
round's cases and feature view, and fits one regression tree per output with
the round's boosting step (:class:`~pywhibo.ensemble.GradientStep`).

The classification losses follow scikit-learn's conventions (initial raw value
from the class prior, symmetric multinomial link, Friedman's leaf updates) so
that the ``gbm`` preset reproduces ``GradientBoostingClassifier``; ``softprob``
uses XGBoost's doubled multiclass Hessian ``2 p (1 - p)``.
"""

from __future__ import annotations

import numpy as np
from scipy.special import expit, logsumexp, softmax
from sklearn.base import clone
from sklearn.model_selection import train_test_split
from sklearn.utils import get_tags
from sklearn.utils.validation import has_fit_parameter

from .._registry import Registry
from ._components import REWEIGHTING, rotation
from ._gradient import GRADIENT, NEWTON, TREEBOOST

_MAX_SEED = np.iinfo(np.int32).max
_EPS = np.finfo(np.float64).eps
#: Floor of the Hessian of the log losses (XGBoost's ``kRtEps``).
_MIN_HESSIAN = 1e-16


def _with_seed(estimator, seed):
    if "random_state" in estimator.get_params(deep=False):
        estimator.set_params(random_state=int(seed))
    return estimator


def _safe_divide(numerator, denominator):
    """``numerator / denominator``, or 0 when the denominator vanishes (scikit-learn)."""
    return 0.0 if abs(denominator) < 1e-150 else float(numerator) / float(denominator)


def _prior(y, w, n_classes):
    """Class prior, clipped away from 0 and 1 as scikit-learn does."""
    counts = np.bincount(y, weights=w, minlength=n_classes)
    return np.clip(counts / counts.sum(), _EPS, 1 - _EPS)


# ----------------------------------------------------------------------
# Boosting losses (K raw outputs)
# ----------------------------------------------------------------------


class ScalarLoss:
    """A regression loss (``_gradient.RegressionLoss``) seen by the engine: one output."""

    n_outputs = 1

    def __init__(self, loss):
        self.loss_function = loss
        self.has_hessian = loss.has_hessian
        self.name = loss.name

    def init_raw(self, y, w):
        return np.array([self.loss_function.init_raw(y, w)])

    def prepare(self, y, raw, w):
        self.loss_function.prepare(y, raw[:, 0], w)

    def derivatives(self, y, raw):
        g = self.loss_function.gradient(y, raw[:, 0])[:, None]
        h = self.loss_function.hessian(y, raw[:, 0])[:, None] if self.has_hessian else None
        return g, h

    def leaf_value(self, y, raw, w, g, k):
        return self.loss_function.leaf_value(y, raw[:, 0], w)

    def loss(self, y, raw, w):
        return self.loss_function.loss(y, raw[:, 0], w)


class ClassificationLoss:
    """A loss of gradient boosting for classification, on ``K`` raw outputs."""

    has_hessian = True

    def __init__(self, n_classes):
        self.n_classes = n_classes

    def prepare(self, y, raw, w):
        """No per-round state."""


class BinomialLogLoss(ClassificationLoss):
    """Binary log loss on the log-odds of the second class (logistic regression)."""

    name = "log_loss"
    n_outputs = 1

    def init_raw(self, y, w):
        p = _prior(y, w, 2)[1]
        return np.array([np.log(p / (1 - p))])

    def derivatives(self, y, raw):
        p = expit(raw[:, 0])
        return (p - y)[:, None], np.maximum(p * (1 - p), _MIN_HESSIAN)[:, None]

    def leaf_value(self, y, raw, w, g, k):
        # One Newton step: sum w (y - p) / sum w p (1 - p) (Friedman, Hastie & Tibshirani, 2000).
        p = expit(raw[:, 0])
        return _safe_divide(np.average(-g, weights=w), np.average(p * (1 - p), weights=w))

    def loss(self, y, raw, w):
        r = raw[:, 0]
        return float(np.average(np.logaddexp(0.0, r) - y * r, weights=w))

    def proba(self, raw):
        p = expit(raw[:, 0])
        return np.column_stack([1 - p, p])


class MultinomialLogLoss(ClassificationLoss):
    """Multiclass log loss on ``K`` raw scores with a softmax (one tree per class and round).

    ``hessian_factor`` scales the diagonal Hessian ``p_k (1 - p_k)``: 1 is the exact
    diagonal, 2 is XGBoost's ``multi:softprob``.
    """

    name = "log_loss"

    def __init__(self, n_classes, hessian_factor=1.0):
        super().__init__(n_classes)
        self.n_outputs = n_classes
        self.hessian_factor = hessian_factor

    def init_raw(self, y, w):
        log_p = np.log(_prior(y, w, self.n_classes))
        return log_p - log_p.mean()  # symmetric multinomial logit

    def _onehot(self, y):
        return np.eye(self.n_classes)[y]

    def derivatives(self, y, raw):
        p = softmax(raw, axis=1)
        h = np.maximum(self.hessian_factor * p * (1 - p), _MIN_HESSIAN)
        return p - self._onehot(y), h

    def leaf_value(self, y, raw, w, g, k):
        # Friedman's (2001) multiclass update, with the factor (K - 1) / K kept by scikit-learn.
        p = softmax(raw, axis=1)[:, k]
        K = self.n_classes
        numerator = np.average(-g, weights=w) * (K - 1) / K
        return _safe_divide(numerator,
                            np.average(self.hessian_factor * p * (1 - p), weights=w))

    def loss(self, y, raw, w):
        return float(np.average(logsumexp(raw, axis=1) - raw[np.arange(len(y)), y], weights=w))

    def proba(self, raw):
        return softmax(raw, axis=1)


class ExponentialLoss(ClassificationLoss):
    """AdaBoost's exponential loss ``exp(-y' F)``, ``y' = 2 y - 1`` (binary only)."""

    name = "exponential"
    n_outputs = 1

    def __init__(self, n_classes):
        if n_classes != 2:
            raise ValueError("loss='exponential' is for binary classification only.")
        super().__init__(n_classes)

    def init_raw(self, y, w):
        p = _prior(y, w, 2)[1]
        return np.array([0.5 * np.log(p / (1 - p))])

    def derivatives(self, y, raw):
        sign = 2.0 * y - 1.0
        e = np.exp(-sign * raw[:, 0])
        return (-sign * e)[:, None], e[:, None]

    def leaf_value(self, y, raw, w, g, k):
        sign = 2.0 * y - 1.0
        return _safe_divide(np.average(-g, weights=w),
                            np.average(np.exp(-sign * raw[:, 0]), weights=w))

    def loss(self, y, raw, w):
        return float(np.average(np.exp(-(2.0 * y - 1.0) * raw[:, 0]), weights=w))

    def proba(self, raw):
        p = expit(2.0 * raw[:, 0])
        return np.column_stack([1 - p, p])


def log_loss(n_classes):
    """Binomial log loss for two classes, multinomial (exact diagonal Hessian) otherwise."""
    return BinomialLogLoss(n_classes) if n_classes == 2 else MultinomialLogLoss(n_classes)


def softprob(n_classes):
    """XGBoost's log loss: ``binary:logistic`` or ``multi:softprob`` (Hessian ``2 p (1 - p)``)."""
    return BinomialLogLoss(n_classes) if n_classes == 2 else MultinomialLogLoss(
        n_classes, hessian_factor=2.0)


def exponential(n_classes):
    """AdaBoost's exponential loss."""
    return ExponentialLoss(n_classes)


LOSS = Registry("loss", family="ensemble", parameter="loss", searchable=False)
LOSS.add(
    "log_loss", log_loss, ("deviance", "logistic", "binomial", "multinomial", "cross_entropy"),
    description="Log loss (binomial, or multinomial with one tree per class and round).",
    source="LogitBoost / gradient boosting", reference="Friedman, Hastie & Tibshirani (2000), "
    "Annals of Statistics 28:337-407; Friedman (2001), Annals of Statistics 29:1189-1232.",
)
LOSS.add(
    "softprob", softprob, ("multi_softprob", "xgboost_log_loss"),
    description="Log loss with XGBoost's multiclass Hessian 2 p (1 - p), a more cautious "
                "Newton step; the binomial log loss for two classes.",
    source="XGBoost", reference="Chen & Guestrin (2016), KDD, pp. 785-794.",
)
LOSS.add(
    "exponential", exponential, ("adaboost",),
    description="AdaBoost's exponential loss (binary only); probabilities expit(2 F).",
    source="AdaBoost as gradient boosting", reference="Friedman, Hastie & Tibshirani (2000), "
    "Annals of Statistics 28:337-407.",
)

_CLASSIFIER_STEP_SEARCH = {"learning_rate": [0.05, 0.1, 0.3], "loss": ["log_loss", "softprob"]}
for _info, _step in ((("gradient", ("gradient_boosting",)), GRADIENT),
                     (("treeboost", ("tree_boost", "gbm", "line_search")), TREEBOOST),
                     (("newton", ("newton_boosting", "second_order", "xgboost")), NEWTON)):
    REWEIGHTING.add(
        _info[0], _step, _info[1],
        description={
            "gradient": "Gradient boosting: regression trees fitted to the negative gradient of "
                        "the loss, added up (scores, then softmax or sigmoid).",
            "treeboost": "TreeBoost: gradient trees whose leaves take one Newton step of the "
                         "loss on their cases.",
            "newton": "Newton boosting: trees fitted with weights h and targets -g/h; XGBoost "
                      "with Newton tree components.",
        }[_info[0]],
        source={"gradient": "Gradient boosting", "treeboost": "GBM / scikit-learn",
                "newton": "XGBoost"}[_info[0]],
        reference={"gradient": "Friedman (2001), Annals of Statistics 29:1189-1232.",
                   "treeboost": "Friedman (2001), Annals of Statistics 29:1189-1232.",
                   "newton": "Chen & Guestrin (2016), XGBoost: a scalable tree boosting "
                             "system, KDD, pp. 785-794."}[_info[0]],
        search=_CLASSIFIER_STEP_SEARCH,
    )


def members_accept_nan(resolve_base, resolve_feature_sampling):
    """``"allow-nan"`` when missing values can be passed on to the members, else ``True``.

    That is when the base estimator accepts NaN (for example a WhiBo tree with
    ``missing_values="learned_direction"``) and the feature sampling keeps the original
    columns (a rotation mixes a missing value into every rotated feature). The arguments
    are callables, so that invalid parameters are reported by ``fit`` itself.
    """
    try:
        base, feature_sampling = resolve_base(), resolve_feature_sampling()
        allow = bool(get_tags(base).input_tags.allow_nan) and feature_sampling is not rotation
    except (ValueError, TypeError):  # invalid parameters: fit raises the proper error
        allow = False
    return "allow-nan" if allow else True


def is_gradient_step(component):
    return bool(getattr(component, "gradient_step", False))


# ----------------------------------------------------------------------
# Members and the boosting loop
# ----------------------------------------------------------------------


class BoostedTree:
    """One gradient boosting member: a fitted regressor on a feature view, with optional
    leaf values set by TreeBoost's line search, scaled by the learning rate."""

    def __init__(self, estimator, feature_map, scale, leaf_values=None):
        self.estimator = estimator
        self.feature_map = feature_map
        self.scale = scale
        self.leaf_values = leaf_values

    def predict(self, X):
        Z = self.feature_map.transform(X)
        if self.leaf_values is None:
            return self.scale * self.estimator.predict(Z)
        values = self.leaf_values
        leaves = self.estimator.apply(Z)
        out = np.empty(len(leaves))
        known = leaves < len(values)
        known[known] = ~np.isnan(values[leaves[known]])
        out[known] = values[leaves[known]]
        if not known.all():  # leaves without in-bag cases keep the tree's own value
            out[~known] = self.estimator.predict(Z[~known])
        return self.scale * out


class BoostingFit:
    """Result of :func:`fit_boosting`: initial raw values and the members of every round."""

    def __init__(self, init, rounds, train_score, validation_score=None):
        self.init = init
        self.rounds = rounds
        self.train_score = train_score
        self.validation_score = validation_score

    def staged_raw(self, X):
        raw = np.tile(self.init, (X.shape[0], 1))
        for members in self.rounds:
            raw = raw.copy()
            for k, member in enumerate(members):
                raw[:, k] += member.predict(X)
            yield raw

    def raw(self, X):
        raw = np.tile(self.init, (X.shape[0], 1))
        for members in self.rounds:
            for k, member in enumerate(members):
                raw[:, k] += member.predict(X)
        return raw


def _line_search(est, Z, idx, y, raw, w, loss, g, k):
    """TreeBoost: each leaf's value minimizes the loss on its in-bag cases."""
    leaves = est.apply(Z[idx])
    values = np.full(int(leaves.max()) + 1, np.nan)
    order = np.argsort(leaves, kind="mergesort")
    bounds = np.flatnonzero(np.diff(leaves[order])) + 1
    for group in np.split(order, bounds):
        rows = idx[group]
        if w[rows].sum() > 0:
            values[leaves[group[0]]] = loss.leaf_value(y[rows], raw[rows], w[rows], g[rows, k], k)
    return values


def fit_boosting(base, X, y, w, weighted, rng, step, loss, *, n_estimators, learning_rate, init,
                 sampling, feature_sampling, options, n_iter_no_change=None,
                 validation_fraction=0.1, tol=1e-4, stratify=False):
    """Gradient boosting of ``base`` (cloned per tree) on ``(X, y)``.

    ``loss`` is a boosting loss (``n_outputs`` raw values per case); ``weighted``
    tells whether ``w`` came from the user (without sample weights the initial
    constant follows scikit-learn's unweighted conventions).
    """
    step.check(loss)
    K = loss.n_outputs
    if n_iter_no_change is not None:
        train, val = train_test_split(np.arange(len(y)), test_size=validation_fraction,
                                      random_state=rng.randint(_MAX_SEED),
                                      stratify=y if stratify else None)
        X_val, y_val, w_val = X[val], y[val], w[val]
        X, y, w = X[train], y[train], w[train]
    if isinstance(init, str) and init == "auto":
        init_raw = np.asarray(loss.init_raw(y, w if weighted else None), dtype=float)
    elif isinstance(init, str) and init == "zero":
        init_raw = np.zeros(K)
    else:
        init_raw = np.full(K, float(init))
    raw = np.tile(init_raw, (len(y), 1))
    rounds, train_scores, val_scores = [], [], []
    if n_iter_no_change is not None:
        raw_val = np.tile(init_raw, (len(y_val), 1))
        history = np.full(n_iter_no_change, np.inf)
    supports_weights = has_fit_parameter(base, "sample_weight")
    for m in range(n_estimators):
        idx = sampling(y, rng, options["max_samples"])
        fmap = feature_sampling(X[idx], rng, max_features=options["max_features"],
                                rotation_group_size=options["rotation_group_size"])
        Z = fmap.transform(X)
        loss.prepare(y, raw, w)
        g, h = loss.derivatives(y, raw)
        members = []
        for k in range(K):
            target, weights = step.tree_problem(g[:, k], None if h is None else h[:, k], w)
            if not (weights[idx] > 0).any():
                break  # nothing left to fit (e.g. every Hessian is zero)
            est = _with_seed(clone(base), rng.randint(_MAX_SEED))
            if supports_weights:
                est.fit(Z[idx], target[idx], sample_weight=weights[idx])
            else:
                est.fit(Z[idx], target[idx])
            leaf_values = None
            if step.leaf_search:
                leaf_values = _line_search(est, Z, idx, y, raw, w, loss, g, k)
            members.append(BoostedTree(est, fmap, learning_rate, leaf_values))
        if len(members) < K:
            break
        for k, member in enumerate(members):
            raw[:, k] += member.predict(X)
        rounds.append(members)
        train_scores.append(loss.loss(y, raw, w))
        if n_iter_no_change is not None:
            for k, member in enumerate(members):
                raw_val[:, k] += member.predict(X_val)
            score = loss.loss(y_val, raw_val, w_val)
            val_scores.append(score)
            if np.any(score + tol < history):
                history[m % n_iter_no_change] = score
            else:
                break
    return BoostingFit(init_raw, rounds, np.asarray(train_scores),
                       None if n_iter_no_change is None else np.asarray(val_scores))
