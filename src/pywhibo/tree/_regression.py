"""Reusable components of the regression tree (:class:`~pywhibo.WhiBoTreeRegressor`).

The regression tree reuses the generic tree, with per-sample statistics
``(w, w y, w y^2)`` in place of class indicators. Split evaluations share the
classification signature::

    score = component(parent_stats, children_stats)

with ``parent_stats`` of shape ``(3,)`` and ``children_stats`` of shape
``(n_candidates, n_branches, 3)``; larger is better.

The Newton components serve gradient boosting (Chen & Guestrin, 2016): fitted
with weights ``h`` (second derivatives of the loss) and targets ``-g / h``
(``g`` the first derivatives), a node has ``w = H`` and ``w y = -G``, so the
XGBoost split gain and leaf value follow from the same statistics.
"""

from __future__ import annotations

import numpy as np
from scipy import stats as sps

from .._registry import Registry
from ._components import (
    ATTRIBUTE_SELECTION,
    CATEGORICAL_SPLIT,
    MISSING_VALUES,
    NUMERICAL_SPLIT,
    _safe_divide,
)
from ._pruning import PRUNING

FAMILY = "tree_regression"


def _sse(s):
    """Weighted sum of squared deviations from the mean, from (w, wy, wy2)."""
    s = np.asarray(s, dtype=float)
    return np.maximum(s[..., 2] - _safe_divide(s[..., 1] ** 2, s[..., 0]), 0.0)


def squared_error(parent, children):
    """Reduction of the weighted sum of squared errors, per unit of node weight (CART)."""
    children = np.asarray(children, dtype=float)
    parent = np.asarray(parent, dtype=float)
    return _safe_divide(_sse(parent) - _sse(children).sum(axis=-1), parent[0])


def friedman_mse(parent, children):
    """Friedman's improvement ``w_L w_R / (w_L + w_R) (mean_L - mean_R)^2`` (binary only).

    Like the other regression criteria it is returned per unit of node weight,
    i.e. divided by ``w_L + w_R``, so scores of different nodes are comparable.
    """
    children = np.asarray(children, dtype=float)
    if children.shape[-2] != 2:
        return np.full(children.shape[:-2], -np.inf)
    w_l, w_r = children[..., 0, 0], children[..., 1, 0]
    diff = _safe_divide(children[..., 0, 1], w_l) - _safe_divide(children[..., 1, 1], w_r)
    return _safe_divide(w_l * w_r * diff**2, (w_l + w_r) ** 2)


def poisson_deviance(parent, children):
    """Reduction of the half Poisson deviance per unit of node weight (count targets)."""
    children = np.asarray(children, dtype=float)
    parent = np.asarray(parent, dtype=float)
    mu_children = _safe_divide(children[..., 1], children[..., 0])
    mu_parent = _safe_divide(parent[1], parent[0])
    with np.errstate(divide="ignore", invalid="ignore"):
        term = np.where(children[..., 0] > 0, children[..., 1] * np.log(mu_children), 0.0)
        parent_term = parent[1] * np.log(mu_parent) if mu_parent > 0 else 0.0
    invalid = ((mu_children <= 0) & (children[..., 0] > 0)).any(axis=-1)
    score = _safe_divide(term.sum(axis=-1) - parent_term, parent[0])
    return np.where(invalid, -np.inf, score)


def _soft_threshold(s, reg_alpha):
    """L1 shrinkage of a sum of gradients towards zero."""
    if not reg_alpha:
        return s
    return np.sign(s) * np.maximum(np.abs(s) - reg_alpha, 0.0)


def _newton_score(s, reg_lambda, reg_alpha):
    """``T(sum w y)^2 / (sum w + lambda)``, the loss reduction of a Newton leaf."""
    t = _soft_threshold(s[..., 1], reg_alpha)
    return _safe_divide(t**2, s[..., 0] + reg_lambda)


def newton_gain(parent, children, reg_lambda=0.0, reg_alpha=0.0):
    """XGBoost's split gain ``sum_b T(G_b)^2 / (H_b + lambda) - T(G)^2 / (H + lambda)``.

    With weights ``h`` and targets ``-g / h``, ``w`` sums to ``H`` and ``w y`` to
    ``-G``; ``T`` is the soft threshold by ``reg_alpha``. As in the xgboost
    package (and unlike the paper) the gain has no factor 1/2. It is an
    *absolute* loss reduction, not one per unit of node weight, so ``min_gain``
    and ``critical_gain`` are XGBoost's ``gamma`` (``min_split_loss``).
    """
    children = np.asarray(children, dtype=float)
    parent = np.asarray(parent, dtype=float)
    return (_newton_score(children, reg_lambda, reg_alpha).sum(axis=-1)
            - _newton_score(parent, reg_lambda, reg_alpha))


newton_gain.absolute_gain = True


def anova_f(parent, children):
    """-log10 p-value of the one-way ANOVA F test of the branch means."""
    children = np.asarray(children, dtype=float)
    parent = np.asarray(parent, dtype=float)
    within = _sse(children).sum(axis=-1)
    between = np.maximum(_sse(parent) - within, 0.0)
    n = parent[0]
    branches = (children[..., 0] > 0).sum(axis=-1)
    df1 = np.maximum(branches - 1, 1)
    df2 = np.maximum(n - branches, 1)
    with np.errstate(divide="ignore", invalid="ignore"):
        f = (between / df1) / (within / df2)
    f = np.where(within > 1e-12 * max(float(_sse(parent)), 1e-300), f, np.inf)
    log_p = sps.f.logsf(np.where(between > 0, f, 0.0), df1, df2)
    return np.where(branches > 1, -log_p / np.log(10), 0.0)


CRITERION = Registry("evaluate split", family=FAMILY, parameter="criterion")
CRITERION.add(
    "squared_error", squared_error, ("mse", "variance", "sse"),
    description="Reduction of the sum of squared errors (variance reduction).",
    source="CART", reference="Breiman et al. (1984), Classification and Regression Trees.",
)
CRITERION.add(
    "friedman_mse", friedman_mse, ("friedman",),
    description="Friedman's improvement score for binary splits.",
    source="Gradient boosting", reference="Friedman (2001), Annals of Statistics 29:1189-1232.",
)
CRITERION.add(
    "poisson", poisson_deviance, ("poisson_deviance",),
    description="Reduction of the Poisson deviance (non-negative count targets).",
    source="GLM trees", reference="Therneau & Atkinson (1997), rpart technical report.",
)
CRITERION.add(
    "newton_gain", newton_gain, ("xgboost", "second_order_gain"),
    description="Loss reduction of Newton leaves, T(G_L)^2/(H_L+lambda) + T(G_R)^2/(H_R+lambda) "
                "- T(G)^2/(H+lambda), for trees fitted with weights h and targets -g/h "
                "(gradient boosting); reg_lambda (L2) and reg_alpha (L1) regularize it.",
    source="XGBoost", reference="Chen & Guestrin (2016), XGBoost: a scalable tree boosting "
                                "system, KDD, pp. 785-794.",
    search={"reg_lambda": [0.0, 1.0, 10.0]},
)
CRITERION.add(
    "anova_f", anova_f, ("f_test", "anova"),
    description="-log10 p-value of the ANOVA F test of the branch means.",
    source="CHAID for continuous targets", reference="Kass (1980), Applied Statistics 29:119-127.",
)


def mean_leaf(values, weights):
    """Weighted mean of the leaf's targets."""
    return float(np.average(values, weights=weights)) if weights.sum() > 0 else 0.0


def median_leaf(values, weights):
    """Weighted median of the leaf's targets (robust to outliers)."""
    if len(values) == 0:
        return 0.0
    order = np.argsort(values, kind="mergesort")
    cum = np.cumsum(weights[order])
    return float(values[order][np.searchsorted(cum, 0.5 * cum[-1])])


def newton_leaf(values, weights, reg_lambda=0.0, reg_alpha=0.0):
    """Newton step ``-T(G) / (H + lambda)`` = ``T(sum w y) / (sum w + lambda)``.

    Without regularization it is the weighted mean.
    """
    denominator = weights.sum() + reg_lambda
    if denominator <= 0:
        return 0.0
    return float(_soft_threshold((weights * values).sum(), reg_alpha) / denominator)


LEAF_PREDICTION = Registry("label leaf", family=FAMILY, parameter="leaf_prediction")
LEAF_PREDICTION.add(
    "mean", mean_leaf, ("average",),
    description="Mean target of the leaf's training cases.",
    source="CART", reference="Breiman et al. (1984), Classification and Regression Trees.",
)
LEAF_PREDICTION.add(
    "newton", newton_leaf, ("xgboost", "newton_step"),
    description="Regularized Newton step T(G)/(H+lambda) on the leaf's cases (gradient "
                "boosting with weights h and targets -g/h); the mean when reg_lambda = "
                "reg_alpha = 0.",
    source="XGBoost", reference="Chen & Guestrin (2016), XGBoost: a scalable tree boosting "
                                "system, KDD, pp. 785-794.",
)
LEAF_PREDICTION.add(
    "median", median_leaf, (),
    description="Median target of the leaf's training cases.",
    source="LAD trees", reference="Breiman et al. (1984), Classification and Regression Trees.",
)


def regression_binary_split(category_stats, **_):
    """Two-group partitions along the order of the category means (exact for squared error)."""
    s = np.asarray(category_stats, dtype=float)
    m = len(s)
    if m < 2:
        return []
    order = np.argsort(_safe_divide(s[:, 1], s[:, 0]), kind="stable")
    return [[order[:cut], order[cut:]] for cut in range(1, m)]


def regression_multiway_split(category_stats, **_):
    """One branch per category."""
    m = len(category_stats)
    return [[np.array([i]) for i in range(m)]] if m >= 2 else []


def _mirror(source, parameter, names, sub_problem=None, **kwargs):
    registry = Registry(sub_problem or source.sub_problem, family=FAMILY, parameter=parameter,
                        **kwargs)
    for name in names:
        info = source.info(name)
        registry.add(info.name, source.get(name), info.aliases, description=info.description,
                     source=info.source, reference=info.reference, search=info.search)
    return registry


CATEGORICAL_SPLIT_REG = Registry("create split (categorical)", family=FAMILY,
                                 parameter="categorical_split")
CATEGORICAL_SPLIT_REG.add(
    "binary", regression_binary_split, ("bin", "b"),
    description="Best two-group partition along the order of the category means.",
    source="CART", reference="Breiman et al. (1984), Classification and Regression Trees.",
)
CATEGORICAL_SPLIT_REG.add(
    "multiway", regression_multiway_split, ("mul", "m", "multi"),
    description=CATEGORICAL_SPLIT.info("multiway").description,
    source="ID3 / C4.5", reference="Quinlan (1993), C4.5: Programs for Machine Learning.",
)
NUMERICAL_SPLIT_REG = _mirror(NUMERICAL_SPLIT, "numerical_split",
                              ["binary", "quantile", "binned", "random"])
ATTRIBUTE_SELECTION_REG = _mirror(ATTRIBUTE_SELECTION, "attribute_selection",
                                  ["random", "guide", "permutation"], optional=True)
MISSING_VALUES_REG = _mirror(MISSING_VALUES, "missing_values",
                             ["error", "impute", "majority", "c45", "surrogate",
                              "learned_direction"], searchable=False)
PRUNING_REG = _mirror(PRUNING, "pruning", ["reduced_error", "cost_complexity",
                                           "cv_cost_complexity", "optimal_size",
                                           "critical_gain"], optional=True)
