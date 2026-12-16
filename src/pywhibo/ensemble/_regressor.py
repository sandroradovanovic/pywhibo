"""WhiBo generic ensemble as a scikit-learn regressor: independent members or gradient boosting."""

from __future__ import annotations

import numbers

import numpy as np
from joblib import Parallel, delayed
from sklearn.base import (
    BaseEstimator,
    MetaEstimatorMixin,
    RegressorMixin,
    clone,
    is_classifier,
)
from sklearn.metrics import r2_score
from sklearn.utils import check_random_state
from sklearn.utils.validation import (
    _check_sample_weight,
    check_is_fitted,
    has_fit_parameter,
    validate_data,
)

from ._boosting import (
    _MAX_SEED,
    BOOSTING_REG,
    ScalarLoss,
    _with_seed,
    check_scheme,
    check_scheme_base,
    fit_boosting,
    members_accept_nan,
    nest_gradient_genes,
)
from ._gradient import (
    COMBINATION_REG,
    FEATURE_SAMPLING_REG,
    LOSS_REG,
    REWEIGHTING_REG,
    SAMPLING_REG,
    GradientStep,
    check_alpha,
)

REGRESSION_PRESETS = {
    "bagging": {"sampling": "bootstrap", "feature_sampling": None, "reweighting": None},
    # Approximation: per-tree random subspace instead of per-node feature sampling.
    "random_forest": {"sampling": "bootstrap", "feature_sampling": "random_subspace",
                      "max_features": 1 / 3, "reweighting": None},
    "random_subspace": {"sampling": "none", "feature_sampling": "random_subspace",
                        "max_features": 0.5, "reweighting": None},
    "rotation_forest": {"sampling": "none", "feature_sampling": "rotation",
                        "rotation_group_size": 3, "reweighting": None},
    "gbm": {"sampling": "none", "feature_sampling": None, "reweighting": "treeboost",
            "loss": "squared_error", "learning_rate": 0.1, "n_estimators": 100},
    "stochastic_gbm": {"sampling": "subsample", "max_samples": 0.5, "feature_sampling": None,
                       "reweighting": "treeboost", "loss": "squared_error",
                       "learning_rate": 0.1, "n_estimators": 100},
    "xgboost": {"sampling": "none", "feature_sampling": None, "reweighting": "newton",
                "loss": "squared_error", "learning_rate": 0.3, "n_estimators": 100},
    "dart": {"sampling": "none", "feature_sampling": None, "reweighting": "newton",
             "loss": "squared_error", "learning_rate": 0.3, "n_estimators": 100,
             "boosting": "dart", "drop_rate": 0.1},
    "lightgbm": {"sampling": "none", "feature_sampling": None, "reweighting": "newton",
                 "loss": "squared_error", "learning_rate": 0.1, "n_estimators": 100},
    "catboost": {"sampling": "none", "feature_sampling": None, "reweighting": "newton",
                 "loss": "squared_error", "learning_rate": 0.1, "n_estimators": 100,
                 "boosting": "ordered"},
}

#: Base-estimator parameters of the presets (used when no base estimator is given).
REGRESSION_PRESET_BASE_PARAMS = {
    "gbm": {"criterion": "friedman_mse", "max_depth": 3},
    "stochastic_gbm": {"criterion": "friedman_mse", "max_depth": 3},
    "xgboost": {"criterion": "newton_gain", "leaf_prediction": "newton", "reg_lambda": 1.0,
                "min_weight_leaf": 1.0, "max_depth": 6, "pruning": "critical_gain",
                "critical_gain": 0.0, "missing_values": "learned_direction"},
    "lightgbm": {"criterion": "newton_gain", "leaf_prediction": "newton",
                 "max_depth": None, "max_leaf_nodes": 31, "min_samples_leaf": 20,
                 "min_weight_leaf": 1e-3, "numerical_split": "binned", "n_quantiles": 255,
                 "missing_values": "learned_direction"},
    "catboost": {"criterion": "newton_gain", "leaf_prediction": "newton", "reg_lambda": 3.0,
                 "max_depth": 6, "oblivious": True, "numerical_split": "binned",
                 "n_quantiles": 254, "missing_values": "learned_direction"},
}
REGRESSION_PRESET_BASE_PARAMS["dart"] = REGRESSION_PRESET_BASE_PARAMS["xgboost"]

#: Depth of the default base tree of gradient boosting (Friedman's and scikit-learn's default).
GRADIENT_DEFAULT_DEPTH = 3


def _fit_independent(base, X, y, weights, seed, sampling, feature_sampling, options):
    rng = np.random.RandomState(seed)
    idx = sampling(y, rng, options["max_samples"])
    fmap = feature_sampling(X[idx], rng, max_features=options["max_features"],
                            rotation_group_size=options["rotation_group_size"])
    est = _with_seed(clone(base), rng.randint(_MAX_SEED))
    if weights is not None and has_fit_parameter(est, "sample_weight"):
        est.fit(fmap.transform(X[idx]), y[idx], sample_weight=weights[idx])
    else:
        est.fit(fmap.transform(X[idx]), y[idx])
    in_bag = np.zeros(len(y), dtype=bool)
    in_bag[idx] = True
    return est, fmap, in_bag


class WhiBoEnsembleRegressor(MetaEstimatorMixin, RegressorMixin, BaseEstimator):
    """Ensemble of regressors built from reusable components.

    The regression counterpart of :class:`~pywhibo.WhiBoEnsembleClassifier`.
    Members are either *independent* (bagging, random subspaces, rotation
    forests; combined by averaging) or built by *gradient boosting*, when the
    *reweight instances* sub-problem is a gradient step: every member is then
    a regression tree fitted to the derivatives of ``loss`` at the current
    predictions, and the members are added up. Friedman's gradient boosting
    machine, its stochastic variant and XGBoost are presets.

    Parameters
    ----------
    base_estimator : estimator, default=None
        Regressor cloned for every member. ``None`` means
        ``WhiBoTreeRegressor()`` for independent members and
        ``WhiBoTreeRegressor(max_depth=3)`` for gradient boosting.
    n_estimators : int, default=10
        Number of members (boosting rounds).
    sampling : {"none", "bootstrap", "subsample", "goss"} or callable, default="bootstrap"
        *Sample instances*. With gradient boosting, ``"subsample"`` is
        Friedman's (2002) stochastic gradient boosting and ``"goss"``
        LightGBM's gradient-based one-side sampling.
    max_samples : int or float, default=1.0
        Sample size: an int, or a fraction of the training set.
    top_rate, other_rate : float, default=0.2, 0.1
        Shares of the cases ``sampling="goss"`` keeps by largest gradient and
        draws at random from the rest (LightGBM's ``top_rate`` and
        ``other_rate``).
    feature_sampling : None, "random_subspace", "rotation" or callable, default=None
        *Sample features*, per member (per tree: XGBoost's ``colsample_bytree``).
    max_features : int, float, "sqrt" or "log2", default=0.5
        Features per member for ``"random_subspace"``.
    rotation_group_size : int, default=3
        Features per PCA group for ``"rotation"``.
    reweighting : None, "gradient", "treeboost" or "newton", default=None
        *Reweight instances*, here the boosting step. ``None``: independent
        members. ``"gradient"``: each tree fits the negative gradient of the
        loss and keeps its leaf values. ``"treeboost"``: the same tree, with each
        leaf set by a line search of the loss on its cases (Friedman, 2001;
        scikit-learn). ``"newton"``: each tree is fitted with weights ``h`` and
        targets ``-g / h`` (XGBoost; needs a loss with a second derivative).
    loss : {"squared_error", "absolute_error", "huber", "quantile", "poisson"}, \
default="squared_error"
        Loss minimized by gradient boosting.
    alpha : float, default=0.9
        Quantile of ``loss="quantile"``, and the quantile of the absolute
        residuals that sets the threshold of ``loss="huber"``.
    init : "auto", "zero" or float, default="auto"
        Initial raw prediction of gradient boosting: the loss's optimal
        constant (mean, median, quantile, log of the mean), zero, or a number
        (XGBoost's ``base_score``).
    boosting : {"plain", "dart", "ordered"}, default="plain"
        Boosting scheme of gradient boosting: the derivatives at the current
        model; DART (each round drops earlier trees with probability
        ``drop_rate``, none with probability ``skip_drop``; XGBoost's
        ``booster="dart"``); or CatBoost's ordered boosting (the derivatives of
        a case at a model estimated from the cases before it in a random
        permutation).
    drop_rate, skip_drop : float, default=0.1, 0.0
        Parameters of ``boosting="dart"`` (XGBoost's ``rate_drop`` and
        ``skip_drop``).
    learning_rate : float, default=1.0
        Shrinkage of every boosting member.
    combination : "auto", "average", "median", "additive" or callable, default="auto"
        *Combine members*. ``"auto"`` is ``"additive"`` with a gradient step and
        ``"average"`` otherwise; ``"additive"`` requires a gradient step and the
        others forbid it.
    n_iter_no_change : int, default=None
        Early stopping of gradient boosting: hold out ``validation_fraction`` of
        the training data and stop when the validation loss has not improved by
        ``tol`` for this many rounds.
    validation_fraction : float, default=0.1
    tol : float, default=1e-4
    n_jobs : int, default=None
        Independent members trained in parallel (threads).
    random_state : int, RandomState instance or None, default=None

    Attributes
    ----------
    estimators_ : list of estimators
        The fitted members.
    estimators_features_ : list of FeatureMap
        Feature view of each member.
    n_estimators_ : int
        Number of members (rounds) fitted; smaller than ``n_estimators`` after
        early stopping.
    init_ : float
        Initial raw prediction (gradient boosting).
    train_score_ : ndarray
        Training loss after every round (gradient boosting).
    validation_score_ : ndarray
        Validation loss after every round, with early stopping.
    oob_score_ : float
        Out-of-bag R^2 of independent members, when sampling leaves
        out-of-bag cases.

    Examples
    --------
    >>> from sklearn.datasets import load_diabetes
    >>> from pywhibo.ensemble import WhiBoEnsembleRegressor
    >>> X, y = load_diabetes(return_X_y=True)
    >>> reg = WhiBoEnsembleRegressor.from_preset("gbm", n_estimators=20).fit(X, y)
    >>> reg.score(X, y) > 0.5
    True
    """

    _whibo_family = "ensemble_regression"

    def __init__(
        self,
        base_estimator=None,
        n_estimators=10,
        sampling="bootstrap",
        max_samples=1.0,
        top_rate=0.2,
        other_rate=0.1,
        feature_sampling=None,
        max_features=0.5,
        rotation_group_size=3,
        reweighting=None,
        loss="squared_error",
        alpha=0.9,
        init="auto",
        boosting="plain",
        drop_rate=0.1,
        skip_drop=0.0,
        learning_rate=1.0,
        combination="auto",
        n_iter_no_change=None,
        validation_fraction=0.1,
        tol=1e-4,
        n_jobs=None,
        random_state=None,
    ):
        self.base_estimator = base_estimator
        self.n_estimators = n_estimators
        self.sampling = sampling
        self.max_samples = max_samples
        self.top_rate = top_rate
        self.other_rate = other_rate
        self.feature_sampling = feature_sampling
        self.max_features = max_features
        self.rotation_group_size = rotation_group_size
        self.reweighting = reweighting
        self.loss = loss
        self.alpha = alpha
        self.init = init
        self.boosting = boosting
        self.drop_rate = drop_rate
        self.skip_drop = skip_drop
        self.learning_rate = learning_rate
        self.combination = combination
        self.n_iter_no_change = n_iter_no_change
        self.validation_fraction = validation_fraction
        self.tol = tol
        self.n_jobs = n_jobs
        self.random_state = random_state

    @classmethod
    def from_preset(cls, name, base_params=None, **overrides):
        """Classic ensemble: ``"bagging"``, ``"random_forest"``, ``"random_subspace"``,
        ``"rotation_forest"``, ``"gbm"`` (Friedman, 2001), ``"stochastic_gbm"``
        (Friedman, 2002) or ``"xgboost"`` (Chen & Guestrin, 2016; exact splits).

        ``base_params`` are set on (a clone of) the base estimator. Without a base
        estimator, the boosting presets use the tree of the original algorithm:
        ``"gbm"`` a depth-3 tree with Friedman's criterion, ``"xgboost"`` a depth-6
        Newton tree with ``reg_lambda=1``, ``min_child_weight=1`` and ``gamma=0``.
        """
        key = name.strip().lower().replace("-", "_").replace(" ", "_")
        if key not in REGRESSION_PRESETS:
            raise ValueError(f"Unknown preset {name!r}. Available: "
                             f"{sorted(REGRESSION_PRESETS)}.")
        params = {**REGRESSION_PRESETS[key], **overrides}
        if params.get("base_estimator") is None and key in REGRESSION_PRESET_BASE_PARAMS:
            base_params = {**REGRESSION_PRESET_BASE_PARAMS[key], **(base_params or {})}
        if base_params:
            base = params.get("base_estimator")
            base = cls._default_base(params.get("reweighting")) if base is None else clone(base)
            params["base_estimator"] = base.set_params(**base_params)
        return cls(**params)

    @staticmethod
    def _default_base(reweighting=None):
        from ..tree import WhiBoTreeRegressor

        if reweighting is None or (isinstance(reweighting, str) and reweighting.strip() in (
                "none", "!")):
            return WhiBoTreeRegressor()
        return WhiBoTreeRegressor(max_depth=GRADIENT_DEFAULT_DEPTH)

    # ------------------------------------------------------------------

    def _step(self):
        value = self.reweighting
        if value is None or (isinstance(value, str) and value.strip() in ("none", "!")):
            return None
        if isinstance(value, GradientStep):
            return value
        return REWEIGHTING_REG.get(value)

    def _check_params(self, step):
        if not isinstance(self.n_estimators, numbers.Integral) or self.n_estimators < 1:
            raise ValueError(f"n_estimators must be an integer >= 1, got {self.n_estimators!r}.")
        if not isinstance(self.learning_rate, numbers.Real) or not self.learning_rate > 0:
            raise ValueError("learning_rate must be > 0.")
        check_alpha(self.alpha)
        if not (self.init in ("auto", "zero") or (isinstance(self.init, numbers.Real)
                                                   and np.isfinite(self.init))):
            raise ValueError("init must be 'auto', 'zero' or a finite number.")
        if self.n_iter_no_change is not None and (
                not isinstance(self.n_iter_no_change, numbers.Integral)
                or self.n_iter_no_change < 1):
            raise ValueError("n_iter_no_change must be None or an integer >= 1.")
        if not isinstance(self.validation_fraction, numbers.Real) or not (
                0.0 < self.validation_fraction < 1.0):
            raise ValueError("validation_fraction must be in (0, 1).")
        if not isinstance(self.tol, numbers.Real) or self.tol < 0:
            raise ValueError("tol must be >= 0.")
        combination = self.combination
        if isinstance(combination, str):
            key = "auto" if combination == "auto" else COMBINATION_REG.canonical(combination)
            if step is not None and key not in ("auto", "additive"):
                raise ValueError(f"combination={combination!r} cannot combine gradient boosting "
                                 "members; use 'auto' or 'additive'.")
            if step is None and key == "additive":
                raise ValueError("combination='additive' needs a gradient step "
                                 "(reweighting='gradient', 'treeboost' or 'newton').")
        elif step is not None:
            raise ValueError("A gradient step combines members additively; leave "
                             "combination='auto'.")

    def _base(self, step):
        base = self._default_base(self.reweighting) if self.base_estimator is None \
            else self.base_estimator
        if is_classifier(base):
            raise ValueError(f"base_estimator must be a regressor, got {type(base).__name__}.")
        if step is not None and step.newton and not has_fit_parameter(base, "sample_weight"):
            raise ValueError("reweighting='newton' fits the members with sample weights; "
                             f"{type(base).__name__}.fit does not accept sample_weight.")
        if step is not None and step.leaf_search and not hasattr(base, "apply"):
            raise ValueError("reweighting='treeboost' sets the leaf values of the members and "
                             f"needs a tree with an apply method, not {type(base).__name__}.")
        return base

    def fit(self, X, y, sample_weight=None):
        """Fit the members: independently, or by gradient boosting."""
        step = self._step()
        self._check_params(step)
        X, y = validate_data(self, X, y, dtype=np.float64, y_numeric=True,
                             ensure_all_finite=self._finite())
        y = np.asarray(y, dtype=np.float64)
        w = _check_sample_weight(sample_weight, X, dtype=np.float64)
        base = self._base(step)
        sampling = SAMPLING_REG.get(self.sampling)
        feature_sampling = FEATURE_SAMPLING_REG.get(
            "none" if self.feature_sampling is None else self.feature_sampling)
        options = {"max_samples": self.max_samples, "max_features": self.max_features,
                   "rotation_group_size": self.rotation_group_size, "top_rate": self.top_rate,
                   "other_rate": self.other_rate, "drop_rate": self.drop_rate,
                   "skip_drop": self.skip_drop}
        scheme = check_scheme(self, BOOSTING_REG, sampling, step is not None)
        rng = check_random_state(self.random_state)
        for attr in ("oob_score_", "oob_prediction_", "init_", "train_score_",
                     "validation_score_", "loss_"):
            if hasattr(self, attr):
                delattr(self, attr)
        if step is None:
            self._fit_independent(base, X, y, None if sample_weight is None else w, rng,
                                  sampling, feature_sampling, options)
        else:
            check_scheme_base(scheme, base)
            self._fit_boosting(base, X, y, w, sample_weight is not None, rng, step, sampling,
                               feature_sampling, options, scheme)
        return self

    # ------------------------------------------------------------------
    # Independent members
    # ------------------------------------------------------------------

    def _fit_independent(self, base, X, y, weights, rng, sampling, feature_sampling, options):
        self._combine = (COMBINATION_REG.get("average") if self.combination == "auto"
                         else COMBINATION_REG.get(self.combination))
        seeds = rng.randint(_MAX_SEED, size=self.n_estimators)
        members = Parallel(n_jobs=self.n_jobs, prefer="threads")(
            delayed(_fit_independent)(base, X, y, weights, seed, sampling, feature_sampling,
                                      options)
            for seed in seeds
        )
        self.estimators_ = [m[0] for m in members]
        self.estimators_features_ = [m[1] for m in members]
        self.n_estimators_ = len(members)
        oob = ~np.array([m[2] for m in members])
        if oob.any(axis=1).all():
            preds = np.array([e.predict(f.transform(X)) for e, f in zip(self.estimators_,
                                                                       self.estimators_features_)])
            counts = oob.sum(axis=0)
            covered = counts > 0
            prediction = np.full(len(y), np.nan)
            prediction[covered] = (preds * oob).sum(axis=0)[covered] / counts[covered]
            self.oob_prediction_ = prediction
            self.oob_score_ = (float(r2_score(y[covered], prediction[covered]))
                               if covered.sum() > 1 else np.nan)

    # ------------------------------------------------------------------
    # Gradient boosting
    # ------------------------------------------------------------------

    def _fit_boosting(self, base, X, y, w, weighted, rng, step, sampling, feature_sampling,
                      options, scheme):
        loss = LOSS_REG.get(self.loss)(alpha=self.alpha)
        loss.check_target(y)
        self.loss_ = loss
        fitted = fit_boosting(
            base, X, y, w, weighted, rng, step, ScalarLoss(loss),
            n_estimators=self.n_estimators, learning_rate=self.learning_rate, init=self.init,
            sampling=sampling, feature_sampling=feature_sampling, options=options,
            n_iter_no_change=self.n_iter_no_change,
            validation_fraction=self.validation_fraction, tol=self.tol, scheme=scheme)
        self._boosting = fitted
        self.init_ = float(fitted.init[0])
        members = [r[0] for r in fitted.rounds]
        self.estimators_ = [mb.estimator for mb in members]
        self.estimators_features_ = [mb.feature_map for mb in members]
        self.n_estimators_ = len(members)
        self.train_score_ = fitted.train_score
        if fitted.validation_score is not None:
            self.validation_score_ = fitted.validation_score

    # ------------------------------------------------------------------
    # Prediction
    # ------------------------------------------------------------------

    def _raw_predict(self, X):
        return self._boosting.raw(X)[:, 0]

    def predict(self, X):
        """Predicted target of each sample."""
        check_is_fitted(self)
        X = validate_data(self, X, dtype=np.float64, reset=False,
                          ensure_all_finite=self._finite())
        if hasattr(self, "init_"):
            return self.loss_.inverse_link(self._raw_predict(X))
        preds = np.array([e.predict(f.transform(X)) for e, f in zip(self.estimators_,
                                                                   self.estimators_features_)])
        return self._combine(preds)

    def staged_predict(self, X):
        """Predictions after each boosting round (gradient boosting only)."""
        check_is_fitted(self)
        if not hasattr(self, "init_"):
            raise AttributeError("staged_predict is available with gradient boosting only.")
        X = validate_data(self, X, dtype=np.float64, reset=False,
                          ensure_all_finite=self._finite())
        for raw in self._boosting.staged_raw(X):
            yield self.loss_.inverse_link(raw[:, 0])

    @staticmethod
    def _search_space_hook(genes):
        """Nest gradient-only components (``goss``, the boosting schemes) under the gradient
        steps, so that a search only builds valid ensembles."""
        return nest_gradient_genes(
            genes, lambda a: a is not None and isinstance(REWEIGHTING_REG.get(a), GradientStep),
            SAMPLING_REG, BOOSTING_REG)

    def _finite(self):
        return members_accept_nan(
            lambda: self._base(self._step()),
            lambda: FEATURE_SAMPLING_REG.get(
                "none" if self.feature_sampling is None else self.feature_sampling))

    def __sklearn_tags__(self):
        tags = super().__sklearn_tags__()
        tags.non_deterministic = False
        tags.input_tags.allow_nan = self._finite() == "allow-nan"
        return tags
