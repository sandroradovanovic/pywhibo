"""Reusable components of gradient boosting (Friedman, 2001; Chen & Guestrin, 2016).

Gradient boosting builds an additive model ``F(x) = F_0 + eta * sum_m f_m(x)``.
In every round a regression tree ``f_m`` is fitted to the derivatives of a
loss at the current raw predictions. The *boosting step* decides how:

* ``gradient``: the tree is fitted to the negative gradient ``-g`` and keeps
  its own leaf values (least-squares fit of the gradient).
* ``treeboost``: the same tree, with every leaf value replaced by the
  constant that minimizes the loss on the leaf's cases (Friedman's TreeBoost,
  scikit-learn's gradient boosting).
* ``newton``: the tree is fitted with weights ``h`` and targets ``-g / h``
  (``h`` the second derivative), i.e. by a Newton step. With
  ``criterion="newton_gain"`` and ``leaf_prediction="newton"`` this is XGBoost.

A *loss* supplies the optimal constant ``F_0``, the derivatives, the leaf line
search and the inverse link that turns raw predictions into predictions. Its
methods take ``w=None`` when the model is fitted without sample weights.

Conventions follow scikit-learn where a choice is arbitrary (the gradient of
the absolute error and the pinball loss at ``y == F``; weighted percentiles by
the inverted CDF), so that the ``gbm`` preset reproduces
``GradientBoostingRegressor``.
"""

from __future__ import annotations

import numbers

import numpy as np

from .._registry import Registry
from ._components import FEATURE_SAMPLING, SAMPLING

FAMILY = "ensemble_regression"


def weighted_percentile(values, weights, q):
    """``q``-th percentile; weighted by the inverted CDF (scikit-learn's convention).

    With weights: the smallest value whose cumulative weight reaches ``q / 100``
    of the total. Without (``weights=None``): ``np.percentile`` with linear
    interpolation, as scikit-learn's gradient boosting does when it is fitted
    without sample weights.
    """
    values = np.asarray(values, dtype=float)
    if len(values) == 0:
        return 0.0
    if weights is None:
        return float(np.percentile(values, q))
    weights = np.asarray(weights, dtype=float)
    order = np.argsort(values)
    cdf = np.cumsum(weights[order])
    target = q / 100.0 * cdf[-1]
    if target == 0:
        target = np.nextafter(target, target + 1)
    i = min(int(np.searchsorted(cdf, target)), len(values) - 1)
    return float(values[order][i])


# ----------------------------------------------------------------------
# Losses
# ----------------------------------------------------------------------


class RegressionLoss:
    """A differentiable loss of gradient boosting for regression.

    Subclasses define ``init_raw``, ``gradient``, ``leaf_value`` and ``loss``;
    ``hessian`` when the loss has a positive second derivative (needed by the
    ``newton`` step), and ``inverse_link`` when raw predictions are on another
    scale (Poisson: log).
    """

    has_hessian = True

    def __init__(self, alpha=0.9):
        self.alpha = alpha

    def check_target(self, y):
        """Raise ``ValueError`` if ``y`` is outside the loss's domain."""

    def prepare(self, y, raw, w):
        """Per-round state (the Huber threshold) from the current raw predictions."""

    def hessian(self, y, raw):
        raise ValueError(f"The {self.name} loss has no second derivative; use the 'gradient' "
                         "or 'treeboost' step.")

    def inverse_link(self, raw):
        return raw


class SquaredError(RegressionLoss):
    """Half squared error ``(y - F)^2 / 2``; Newton and TreeBoost steps coincide."""

    name = "squared_error"

    def init_raw(self, y, w):
        return float(np.average(y, weights=w))

    def gradient(self, y, raw):
        return raw - y

    def hessian(self, y, raw):
        return np.ones_like(y)

    def leaf_value(self, y, raw, w):
        return float(np.average(y - raw, weights=w))

    def loss(self, y, raw, w):
        return float(np.average(0.5 * (y - raw) ** 2, weights=w))


class AbsoluteError(RegressionLoss):
    """Absolute error ``|y - F|`` (least absolute deviation); leaves are medians."""

    name = "absolute_error"
    has_hessian = False

    def init_raw(self, y, w):
        return weighted_percentile(y, w, 50)

    def gradient(self, y, raw):
        return np.where(raw > y, 1.0, -1.0)

    def leaf_value(self, y, raw, w):
        return weighted_percentile(y - raw, w, 50)

    def loss(self, y, raw, w):
        return float(np.average(np.abs(y - raw), weights=w))


class Huber(RegressionLoss):
    """Huber loss with the threshold ``delta`` re-set every round to the ``alpha``
    quantile of the absolute residuals (Friedman, 2001, algorithm 4)."""

    name = "huber"

    def init_raw(self, y, w):
        return weighted_percentile(y, w, 50)

    def prepare(self, y, raw, w):
        # scikit-learn weights this percentile also without sample weights (inverted CDF).
        w = np.ones_like(y) if w is None else w
        self.delta_ = weighted_percentile(np.abs(y - raw), w, 100 * self.alpha)

    def gradient(self, y, raw):
        return np.clip(raw - y, -self.delta_, self.delta_)

    def hessian(self, y, raw):
        return (np.abs(y - raw) <= self.delta_).astype(float)

    def leaf_value(self, y, raw, w):
        r = y - raw
        median = weighted_percentile(r, w, 50)
        diff = r - median
        term = np.sign(diff) * np.minimum(self.delta_, np.abs(diff))
        return float(median + np.average(term, weights=w))

    def loss(self, y, raw, w):
        r = np.abs(y - raw)
        delta = getattr(self, "delta_", None)
        if delta is None:
            delta = weighted_percentile(r, np.ones_like(r) if w is None else w, 100 * self.alpha)
        quad = np.minimum(r, delta)
        return float(np.average(0.5 * quad**2 + delta * (r - quad), weights=w))


class Quantile(RegressionLoss):
    """Pinball loss of the ``alpha`` quantile (quantile regression)."""

    name = "quantile"
    has_hessian = False

    def init_raw(self, y, w):
        return weighted_percentile(y, w, 100 * self.alpha)

    def gradient(self, y, raw):
        return np.where(y >= raw, -self.alpha, 1.0 - self.alpha)

    def leaf_value(self, y, raw, w):
        return weighted_percentile(y - raw, w, 100 * self.alpha)

    def loss(self, y, raw, w):
        r = y - raw
        return float(np.average(np.where(r >= 0, self.alpha * r, (self.alpha - 1) * r),
                                weights=w))


class Poisson(RegressionLoss):
    """Half Poisson deviance with a log link, for counts (``y >= 0``, ``sum(y) > 0``)."""

    name = "poisson"

    def check_target(self, y):
        if (y < 0).any() or y.sum() <= 0:
            raise ValueError("loss='poisson' needs non-negative y with a positive sum.")

    def init_raw(self, y, w):
        return float(np.log(np.average(y, weights=w)))

    def gradient(self, y, raw):
        return np.exp(raw) - y

    def hessian(self, y, raw):
        return np.exp(raw)

    def leaf_value(self, y, raw, w):
        w = np.ones_like(y) if w is None else w
        num, den = (w * y).sum(), (w * np.exp(raw)).sum()
        if den <= 0:
            return 0.0
        return float(np.log(max(num, 1e-12 * den) / den))

    def loss(self, y, raw, w):
        return float(np.average(np.exp(raw) - y * raw, weights=w))

    def inverse_link(self, raw):
        return np.exp(raw)


LOSS_REG = Registry("loss", family=FAMILY, parameter="loss", searchable=False)
LOSS_REG.add(
    "squared_error", SquaredError, ("ls", "least_squares", "l2", "mse"),
    description="Half squared error; the optimal constant is the mean.",
    source="L2 boosting", reference="Friedman (2001), Annals of Statistics 29:1189-1232.",
)
LOSS_REG.add(
    "absolute_error", AbsoluteError, ("lad", "l1", "mae"),
    description="Absolute error; robust, leaves are medians of the residuals.",
    source="LAD_TreeBoost", reference="Friedman (2001), Annals of Statistics 29:1189-1232.",
)
LOSS_REG.add(
    "huber", Huber, ("m_regression",),
    description="Huber loss; squared below the alpha quantile of the residuals, absolute "
                "above it.",
    source="M_TreeBoost", reference="Friedman (2001), Annals of Statistics 29:1189-1232.",
    search={"alpha": [0.8, 0.9, 0.95]},
)
LOSS_REG.add(
    "quantile", Quantile, ("pinball",),
    description="Pinball loss of the alpha quantile (quantile regression).",
    source="Quantile boosting", reference="Friedman (2001), Annals of Statistics 29:1189-1232; "
    "Koenker & Bassett (1978), Econometrica 46:33-50.",
)
LOSS_REG.add(
    "poisson", Poisson, ("poisson_deviance",),
    description="Half Poisson deviance with a log link, for count targets.",
    source="Poisson boosting", reference="Ridgeway (2007), gbm R package documentation.",
)


# ----------------------------------------------------------------------
# Boosting steps
# ----------------------------------------------------------------------


class GradientStep:
    """How a round's tree is fitted to the loss derivatives.

    ``tree_problem(loss, y, raw, w)`` returns the tree's targets and sample
    weights; ``leaf_search`` tells whether the leaf values are then replaced by
    the loss's line search.
    """

    gradient_step = True

    def __init__(self, name, newton=False, leaf_search=False):
        self.name = name
        self.newton = newton
        self.leaf_search = leaf_search

    def check(self, loss):
        if self.newton and not loss.has_hessian:
            raise ValueError(f"reweighting='{self.name}' needs a loss with a second derivative; "
                             f"the {loss.name} loss has none. Use 'gradient' or 'treeboost'.")

    def tree_problem(self, loss, y, raw, w):
        g = loss.gradient(y, raw)
        if not self.newton:
            return -g, w
        h = loss.hessian(y, raw)
        positive = h > 0
        target = np.zeros_like(g)
        target[positive] = -g[positive] / h[positive]
        return target, w * np.where(positive, h, 0.0)

    def __repr__(self):
        return f"GradientStep({self.name!r})"


GRADIENT = GradientStep("gradient")
TREEBOOST = GradientStep("treeboost", leaf_search=True)
NEWTON = GradientStep("newton", newton=True)

_STEP_SEARCH = {"learning_rate": [0.05, 0.1, 0.3]}

REWEIGHTING_REG = Registry("reweight instances", family=FAMILY, parameter="reweighting",
                           optional=True)
REWEIGHTING_REG.add(
    "gradient", GRADIENT, ("gradient_boosting", "l2_boost"),
    description="Gradient boosting: each tree fits the negative gradient of the loss and keeps "
                "its own leaf values.",
    source="Gradient boosting", reference="Friedman (2001), Annals of Statistics 29:1189-1232.",
    search={**_STEP_SEARCH, "loss": ["squared_error", "absolute_error", "huber", "quantile"]},
)
REWEIGHTING_REG.add(
    "treeboost", TREEBOOST, ("tree_boost", "gbm", "line_search"),
    description="TreeBoost: a tree fitted to the negative gradient, each leaf set by a line "
                "search of the loss on its cases.",
    source="GBM / scikit-learn", reference="Friedman (2001), Annals of Statistics "
                                           "29:1189-1232.",
    search={**_STEP_SEARCH, "loss": ["squared_error", "absolute_error", "huber", "quantile"]},
)
REWEIGHTING_REG.add(
    "newton", NEWTON, ("newton_boosting", "second_order", "xgboost"),
    description="Newton boosting: each tree is fitted with weights h and targets -g/h "
                "(second-order step); XGBoost with Newton tree components.",
    source="XGBoost", reference="Chen & Guestrin (2016), XGBoost: a scalable tree boosting "
                                "system, KDD, pp. 785-794.",
    search={**_STEP_SEARCH, "loss": ["squared_error", "huber"]},
)


# ----------------------------------------------------------------------
# The other sub-problems of the regression ensemble
# ----------------------------------------------------------------------


def _mirror(source, names, **kwargs):
    registry = Registry(source.sub_problem, family=FAMILY, parameter=source.parameter, **kwargs)
    for name in names:
        info = source.info(name)
        registry.add(info.name, source.get(name), info.aliases, description=info.description,
                     source=info.source, reference=info.reference, search=info.search)
    return registry


SAMPLING_REG = _mirror(SAMPLING, ["none", "bootstrap", "subsample"])
FEATURE_SAMPLING_REG = _mirror(FEATURE_SAMPLING, ["none", "random_subspace", "rotation"],
                               optional=True)


def average(predictions, weights=None):
    """Mean of the members' predictions."""
    return np.average(predictions, axis=0, weights=weights)


def median(predictions, weights=None):
    """Median of the members' predictions (robust to outlying members)."""
    return np.median(predictions, axis=0)


def additive(predictions, weights=None):
    """Sum of the (shrunken) members' outputs; set by the gradient steps."""
    return np.sum(predictions, axis=0)


# Chosen by "auto" (average, or additive with a gradient step); not a search gene, so that a
# search cannot pair an averaging combination with a gradient step.
COMBINATION_REG = Registry("combine members", family=FAMILY, parameter="combination",
                           searchable=False)
COMBINATION_REG.add(
    "average", average, ("mean", "avg"),
    description="Mean of the members' predictions.",
    source="Bagging", reference="Breiman (1996), Machine Learning 24:123-140.",
)
COMBINATION_REG.add(
    "median", median, (),
    description="Median of the members' predictions.",
    source="Robust bagging", reference="Buhlmann & Yu (2002), Annals of Statistics 30:927-961.",
)
COMBINATION_REG.add(
    "additive", additive, ("sum",),
    description="Sum of the raw outputs of the members, then the inverse link of the loss "
                "(gradient boosting only).",
    source="Gradient boosting", reference="Friedman (2001), Annals of Statistics 29:1189-1232.",
)


def check_alpha(alpha):
    if not isinstance(alpha, numbers.Real) or not 0.0 < alpha < 1.0:
        raise ValueError("alpha must be in (0, 1).")
