"""WhiBo generic ensemble as a scikit-learn classifier."""

from __future__ import annotations

import numbers

import numpy as np
from joblib import Parallel, delayed
from sklearn.base import (
    BaseEstimator,
    ClassifierMixin,
    MetaEstimatorMixin,
    clone,
    is_classifier,
)
from sklearn.model_selection import KFold, StratifiedKFold
from sklearn.utils import check_random_state
from sklearn.utils.metaestimators import available_if
from sklearn.utils.multiclass import check_classification_targets
from sklearn.utils.validation import (
    _check_sample_weight,
    check_is_fitted,
    has_fit_parameter,
    validate_data,
)

from ._boosting import (
    BOOSTING,
    LOSS,
    check_scheme,
    check_scheme_base,
    fit_boosting,
    is_gradient_step,
    members_accept_nan,
    nest_gradient_genes,
)
from ._components import (
    COMBINATION,
    ENSEMBLE_PRUNING,
    FEATURE_SAMPLING,
    REWEIGHTING,
    SAMPLING,
    resolve_combination,
)

_MAX_SEED = np.iinfo(np.int32).max

ENSEMBLE_PRESETS = {
    "bagging": dict(sampling="bootstrap", feature_sampling=None, reweighting=None,
                    combination="majority_vote"),
    # Approximation: per-tree random subspace instead of per-node feature sampling.
    "random_forest": dict(sampling="bootstrap", feature_sampling="random_subspace",
                          max_features="sqrt", reweighting=None, combination="average_proba"),
    "adaboost": dict(sampling="none", feature_sampling=None, reweighting="adaboost",
                     combination="weighted_vote", n_estimators=50),
    "random_subspace": dict(sampling="none", feature_sampling="random_subspace",
                            max_features=0.5, reweighting=None, combination="majority_vote"),
    "rotation_forest": dict(sampling="none", feature_sampling="rotation", rotation_group_size=3,
                            reweighting=None, combination="average_proba"),
    "balanced_bagging": dict(sampling="balanced_bootstrap", feature_sampling=None,
                             reweighting=None, combination="majority_vote"),
    "gbm": dict(sampling="none", feature_sampling=None, reweighting="treeboost",
                loss="log_loss", learning_rate=0.1, n_estimators=100, combination="auto"),
    "stochastic_gbm": dict(sampling="subsample", max_samples=0.5, feature_sampling=None,
                           reweighting="treeboost", loss="log_loss", learning_rate=0.1,
                           n_estimators=100, combination="auto"),
    "xgboost": dict(sampling="none", feature_sampling=None, reweighting="newton",
                    loss="softprob", learning_rate=0.3, n_estimators=100, combination="auto"),
    "dart": dict(sampling="none", feature_sampling=None, reweighting="newton",
                 loss="softprob", learning_rate=0.3, n_estimators=100, boosting="dart",
                 drop_rate=0.1, combination="auto"),
    "lightgbm": dict(sampling="none", feature_sampling=None, reweighting="newton",
                     loss="log_loss", learning_rate=0.1, n_estimators=100, combination="auto"),
    "catboost": dict(sampling="none", feature_sampling=None, reweighting="newton",
                     loss="log_loss", learning_rate=0.1, n_estimators=100, boosting="ordered",
                     combination="auto"),
}

#: Base-estimator parameters a preset uses when no base estimator is given. Boosting needs a
#: weak learner: a fully grown tree has zero training error, so AdaBoost would stop after
#: its first member.
PRESET_BASE_PARAMS = {
    "adaboost": {"max_depth": 1},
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
PRESET_BASE_PARAMS["dart"] = PRESET_BASE_PARAMS["xgboost"]

#: Depth of the default (regression) member of gradient boosting.
GRADIENT_DEFAULT_DEPTH = 3


def _gradient_fitted(estimator):
    return hasattr(estimator, "_boosting")


def ensemble_component_grid():
    """Parameter grid over the ensemble components (4 x 3 x 3 x 5 x 4 = 720 algorithms)."""
    return {
        "sampling": ["none", "bootstrap", "subsample", "balanced_bootstrap"],
        "feature_sampling": [None, "random_subspace", "rotation"],
        "reweighting": [None, "adaboost", "samme_r"],
        "combination": ["majority_vote", "weighted_vote", "average_proba", "log_proba_sum",
                        "stacking"],
        "ensemble_pruning": [None, "accuracy_ordering", "kappa", "reduce_error"],
    }


def _expand_proba(estimator, X, n_classes):
    """Member probabilities over all ``n_classes`` encoded classes."""
    out = np.zeros((X.shape[0], n_classes))
    cols = np.asarray(estimator.classes_, dtype=np.intp)
    if hasattr(estimator, "predict_proba"):
        out[:, cols] = estimator.predict_proba(X)
    else:
        out[np.arange(X.shape[0]), np.asarray(estimator.predict(X), dtype=np.intp)] = 1.0
    return out


def _with_seed(estimator, seed):
    if "random_state" in estimator.get_params(deep=False):
        estimator.set_params(random_state=int(seed))
    return estimator


def _fit_member(base, X, y, weights, seed, sampling, feature_sampling, options):
    """Fit one independent (non-boosted) member; returns (estimator, feature_map, in_bag)."""
    rng = np.random.RandomState(seed)
    idx = sampling(y, rng, options["max_samples"])
    fmap = feature_sampling(X[idx], rng, max_features=options["max_features"],
                            rotation_group_size=options["rotation_group_size"])
    Z = fmap.transform(X[idx])
    est = _with_seed(clone(base), rng.randint(_MAX_SEED))
    if weights is not None and has_fit_parameter(est, "sample_weight"):
        est.fit(Z, y[idx], sample_weight=weights[idx])
    else:
        est.fit(Z, y[idx])
    in_bag = np.zeros(len(y), dtype=bool)
    in_bag[idx] = True
    return est, fmap, in_bag


class WhiBoEnsembleClassifier(MetaEstimatorMixin, ClassifierMixin, BaseEstimator):
    """Ensemble of classifiers built from reusable components.

    A generic ensemble with five sub-problems, each a parameter that takes a
    component name (or a callable): *sample instances*, *sample features*,
    *reweight instances* (boosting), *combine members* and *prune ensemble*.
    Bagging, AdaBoost, the Random Subspace Method, Rotation Forest, balanced
    bagging, gradient boosting, XGBoost and many unpublished combinations are
    one parameter change apart. Members default to
    :class:`~pywhibo.WhiBoTreeClassifier`, but any scikit-learn classifier can
    be used.

    When *reweight instances* is a gradient step (``"gradient"``,
    ``"treeboost"``, ``"newton"``), the ensemble is gradient boosting: the
    members are regression trees fitted to the derivatives of ``loss`` (one per
    class and round for multiclass log loss), their scores are added up and
    turned into probabilities by a sigmoid or softmax. Members then default to
    ``WhiBoTreeRegressor(max_depth=3)``, combination is ``"additive"`` and
    there is no ensemble pruning.

    Parameters
    ----------
    base_estimator : estimator, default=None
        Classifier cloned for every member; ``None`` means
        ``WhiBoTreeClassifier()``.
    n_estimators : int, default=10
        Number of members trained (before ensemble pruning).
    sampling : str or callable, default="bootstrap"
        *Sample instances*: ``"none"``, ``"bootstrap"``, ``"subsample"``,
        ``"balanced_bootstrap"`` or, with gradient boosting, ``"goss"``.
    max_samples : int, float, default=1.0
        Sample size: an int, or a fraction of the training set (of the smallest
        class for ``"balanced_bootstrap"``).
    top_rate, other_rate : float, default=0.2, 0.1
        Shares of the cases ``sampling="goss"`` keeps by largest gradient and
        draws at random from the rest (LightGBM's ``top_rate`` and
        ``other_rate``).
    feature_sampling : None, str or callable, default=None
        *Sample features*: ``None``/``"none"``, ``"random_subspace"`` or
        ``"rotation"``.
    max_features : int, float, "sqrt" or "log2", default=0.5
        Features per member for ``"random_subspace"``.
    rotation_group_size : int, default=3
        Features per PCA group for ``"rotation"``.
    reweighting : None, str or callable, default=None
        *Reweight instances*: ``None`` (independent members), ``"adaboost"``
        (SAMME) or ``"samme_r"``. Members are then trained sequentially, with
        ``sample_weight`` when the base estimator supports it and by weighted
        resampling otherwise. The gradient steps ``"gradient"`` (Friedman,
        2001), ``"treeboost"`` (one Newton step per leaf; scikit-learn's
        gradient boosting) and ``"newton"`` (trees fitted with weights ``h``
        and targets ``-g / h``; XGBoost) make the ensemble gradient boosting.
    learning_rate : float, default=1.0
        Shrinkage of the boosting member weights (of every tree with gradient
        boosting).
    loss : {"log_loss", "softprob", "exponential"}, default="log_loss"
        Loss of gradient boosting: the log loss (binomial, or multinomial with
        one tree per class and round), the same with XGBoost's multiclass
        Hessian ``2 p (1 - p)``, or AdaBoost's exponential loss (binary).
    init : "auto", "zero" or float, default="auto"
        Initial raw score of gradient boosting: from the class prior (log-odds,
        or the symmetric multinomial logit), zero, or a number.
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
    combination : "auto", str or callable, default="auto"
        *Combine members*: ``"majority_vote"``, ``"weighted_vote"``,
        ``"average_proba"``, ``"log_proba_sum"`` or ``"stacking"``. ``"auto"``
        is ``"weighted_vote"`` for AdaBoost, ``"log_proba_sum"`` for SAMME.R,
        ``"additive"`` for gradient boosting (the only combination it allows)
        and ``"average_proba"`` otherwise.
    ensemble_pruning : None, str or callable, default=None
        *Prune ensemble*: ``None``/``"none"``, ``"accuracy_ordering"``,
        ``"kappa"`` or ``"reduce_error"``.
    pruning_fraction : float, default=0.5
        Share of members kept by ensemble pruning.
    stacking_cv : int, default=3
        Folds used to produce the out-of-fold probabilities for ``"stacking"``.
    n_iter_no_change : int, default=None
        Early stopping of gradient boosting: hold out ``validation_fraction``
        of the training data (stratified) and stop when the validation loss
        has not improved by ``tol`` for this many rounds.
    validation_fraction : float, default=0.1
    tol : float, default=1e-4
    n_jobs : int, default=None
        Members trained in parallel (threads) when there is no reweighting.
    random_state : int, RandomState instance or None, default=None

    Attributes
    ----------
    classes_ : ndarray of shape (n_classes,)
    estimators_ : list of estimators
        The kept members.
    estimators_features_ : list of FeatureMap
        Feature view (column subset / rotation) of each kept member.
    estimator_weights_ : ndarray
        Vote weight of each kept member (boosting alpha, else validation accuracy).
    estimator_accuracies_ : ndarray
        Out-of-bag accuracy of each kept member (training accuracy when it has
        no out-of-bag cases).
    pruned_members_ : ndarray
        Indices, among the trained members, of the members kept.
    oob_score_ : float
        Out-of-bag accuracy of the ensemble; defined only when sampling leaves
        out-of-bag cases and there is no reweighting and no ensemble pruning.
    oob_decision_function_ : ndarray of shape (n_samples, n_classes)
    n_estimators_ : int
        Gradient boosting: rounds fitted (fewer after early stopping).
    n_trees_per_round_ : int
        Gradient boosting: 1 for binary, the number of classes for multiclass
        log loss. ``estimators_`` lists the trees round by round.
    init_ : ndarray of shape (n_trees_per_round_,)
        Gradient boosting: initial raw scores.
    train_score_, validation_score_ : ndarray
        Gradient boosting: loss after every round (validation with early
        stopping).

    Notes
    -----
    Approximations: ``"random_forest"`` draws one random feature subset per
    tree (random subspace) instead of one per node; ``"rotation"`` keeps every
    class in the PCA sample; kappa and reduce-error pruning measure agreement
    and accuracy on the training set. Members see the data as a float matrix,
    so categorical columns must be encoded numerically first.

    Examples
    --------
    >>> from sklearn.datasets import load_iris
    >>> from pywhibo.ensemble import WhiBoEnsembleClassifier
    >>> X, y = load_iris(return_X_y=True)
    >>> clf = WhiBoEnsembleClassifier.from_preset("bagging", random_state=0).fit(X, y)
    >>> clf.score(X, y) > 0.9
    True
    """

    _whibo_family = "ensemble"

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
        learning_rate=1.0,
        loss="log_loss",
        init="auto",
        boosting="plain",
        drop_rate=0.1,
        skip_drop=0.0,
        combination="auto",
        ensemble_pruning=None,
        pruning_fraction=0.5,
        stacking_cv=3,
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
        self.learning_rate = learning_rate
        self.loss = loss
        self.init = init
        self.boosting = boosting
        self.drop_rate = drop_rate
        self.skip_drop = skip_drop
        self.combination = combination
        self.ensemble_pruning = ensemble_pruning
        self.pruning_fraction = pruning_fraction
        self.stacking_cv = stacking_cv
        self.n_iter_no_change = n_iter_no_change
        self.validation_fraction = validation_fraction
        self.tol = tol
        self.n_jobs = n_jobs
        self.random_state = random_state

    @classmethod
    def from_preset(cls, name, base_params=None, **overrides):
        """Classic ensemble: ``"bagging"``, ``"random_forest"``, ``"adaboost"``,
        ``"random_subspace"``, ``"rotation_forest"``, ``"balanced_bagging"``,
        ``"gbm"`` (Friedman, 2001), ``"stochastic_gbm"`` (Friedman, 2002) or
        ``"xgboost"`` (Chen & Guestrin, 2016; exact splits).

        ``base_params`` are set on (a clone of) the base estimator, e.g.
        ``base_params={"split_evaluation": "gain_ratio"}``. Without a base
        estimator, ``"adaboost"`` uses a decision stump (``max_depth=1``): boosting a
        fully grown tree stops after one member because its training error is zero.
        The gradient boosting presets use the regression tree of the original
        algorithm: ``"gbm"`` a depth-3 tree with Friedman's criterion,
        ``"xgboost"`` a depth-6 Newton tree with ``reg_lambda=1``,
        ``min_child_weight=1`` and ``gamma=0``.
        """
        key = name.strip().lower().replace("-", "_").replace(" ", "_")
        if key not in ENSEMBLE_PRESETS:
            raise ValueError(f"Unknown preset {name!r}. Available: {sorted(ENSEMBLE_PRESETS)}.")
        params = {**ENSEMBLE_PRESETS[key], **overrides}
        if params.get("base_estimator") is None and key in PRESET_BASE_PARAMS:
            base_params = {**PRESET_BASE_PARAMS[key], **(base_params or {})}
        if base_params:
            base = params.get("base_estimator")
            base = cls._default_base(params.get("reweighting")) if base is None else clone(base)
            params["base_estimator"] = base.set_params(**base_params)
        return cls(**params)

    @staticmethod
    def _default_base(reweighting=None):
        from ..tree import WhiBoTreeClassifier, WhiBoTreeRegressor

        step = reweighting
        if isinstance(step, str) and step.strip() not in ("none", "!"):
            step = REWEIGHTING.get(step)
        if is_gradient_step(step):
            return WhiBoTreeRegressor(max_depth=GRADIENT_DEFAULT_DEPTH)
        return WhiBoTreeClassifier()

    # ------------------------------------------------------------------

    def _check_params(self):
        if not isinstance(self.n_estimators, numbers.Integral) or self.n_estimators < 1:
            raise ValueError(f"n_estimators must be an integer >= 1, got {self.n_estimators!r}.")
        if not 0.0 < self.pruning_fraction <= 1.0:
            raise ValueError("pruning_fraction must be in (0, 1].")
        if not self.learning_rate > 0:
            raise ValueError("learning_rate must be > 0.")
        if not isinstance(self.stacking_cv, numbers.Integral) or self.stacking_cv < 2:
            raise ValueError("stacking_cv must be an integer >= 2.")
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

    @staticmethod
    def _optional(registry, value, none_component=True):
        """Component of an optional sub-problem; ``None``/"none" map to the "none" component
        (or to None when ``none_component`` is False)."""
        if value is None or (isinstance(value, str) and value.strip() in ("none", "!")):
            return registry.get("none") if none_component and "none" in registry else None
        if is_gradient_step(value):
            return value
        return registry.get(value)

    @staticmethod
    def _search_space_hook(genes):
        """Nest *combine members* and *prune ensemble* under the reweighting components that
        allow them, so that a search never pairs a gradient step (always additive, never
        pruned) with a vote or a pruning method."""
        by_name = {g.name: g for g in genes}
        step = by_name.get("reweighting")
        if step is None:
            return genes
        nested = {}
        for name in ("combination", "ensemble_pruning"):
            gene = by_name.get(name)
            if gene is None:
                continue
            nested[name] = list(gene.alleles)
            for cond in gene.conditional:
                for param, values in cond.items():
                    nested.setdefault(param, list(values))
        if not nested:
            return genes
        conditional = []
        for allele, cond in zip(step.alleles, step.conditional):
            gradient = allele is not None and is_gradient_step(REWEIGHTING.get(allele))
            conditional.append(dict(cond) if gradient else {**cond, **nested})
        step.conditional = conditional
        genes = [g for g in genes if g.name not in ("combination", "ensemble_pruning")]
        return nest_gradient_genes(
            genes, lambda a: a is not None and is_gradient_step(REWEIGHTING.get(a)), SAMPLING,
            BOOSTING)

    def _combination_spec(self, reweighting):
        if isinstance(self.combination, str) and self.combination == "auto":
            if reweighting is None:
                return "average_proba"
            if reweighting is REWEIGHTING.get("samme_r"):
                return "log_proba_sum"
            return "weighted_vote"
        return self.combination

    def fit(self, X, y, sample_weight=None):
        """Train the members, prune the ensemble and fit the combiner."""
        self._check_params()
        X, y = validate_data(self, X, y, dtype=np.float64,
                             ensure_all_finite=self._finite())
        check_classification_targets(y)
        self.classes_, y_enc = np.unique(y, return_inverse=True)
        n_classes = len(self.classes_)
        if n_classes < 2:
            raise ValueError("Classifier can't train when only one class is present.")
        self.n_classes_ = n_classes
        weights = None if sample_weight is None else _check_sample_weight(sample_weight, X)

        sampling = SAMPLING.get(self.sampling)
        feature_sampling = self._optional(FEATURE_SAMPLING, self.feature_sampling)
        reweighting = self._optional(REWEIGHTING, self.reweighting, none_component=False)
        prune = self._optional(ENSEMBLE_PRUNING, self.ensemble_pruning, none_component=False)
        options = dict(max_samples=self.max_samples, max_features=self.max_features,
                       rotation_group_size=self.rotation_group_size, top_rate=self.top_rate,
                       other_rate=self.other_rate, drop_rate=self.drop_rate,
                       skip_drop=self.skip_drop)
        scheme = check_scheme(self, BOOSTING, sampling, is_gradient_step(reweighting))
        rng = check_random_state(self.random_state)
        for attr in ("oob_score_", "oob_decision_function_", "_boosting", "init_", "loss_",
                     "n_estimators_", "n_trees_per_round_", "train_score_",
                     "validation_score_", "combiner_", "pruned_members_",
                     "estimator_weights_", "estimator_accuracies_"):
            if hasattr(self, attr):
                delattr(self, attr)
        if is_gradient_step(reweighting):
            return self._fit_gradient(X, y_enc, weights, sample_weight is not None, rng,
                                      reweighting, prune, sampling, feature_sampling, options,
                                      scheme)
        base = self._default_base() if self.base_estimator is None else self.base_estimator
        combiner = resolve_combination(self._combination_spec(reweighting))

        if reweighting is None:
            seeds = rng.randint(_MAX_SEED, size=self.n_estimators)
            members = Parallel(n_jobs=self.n_jobs, prefer="threads")(
                delayed(_fit_member)(base, X, y_enc, weights, seed, sampling, feature_sampling,
                                     options)
                for seed in seeds
            )
            alphas = None
        else:
            members, alphas = self._boost(base, X, y_enc, weights, rng, sampling,
                                          feature_sampling, reweighting, options)

        estimators = [m[0] for m in members]
        fmaps = [m[1] for m in members]
        in_bag = np.array([m[2] for m in members])
        probas = np.array([_expand_proba(e, f.transform(X), n_classes)
                           for e, f in zip(estimators, fmaps)])
        predictions = probas.argmax(axis=2)
        correct = predictions == y_enc
        oob = ~in_bag
        has_oob = oob.any(axis=1)
        accuracies = np.where(
            has_oob,
            (correct & oob).sum(axis=1) / np.maximum(oob.sum(axis=1), 1),
            correct.mean(axis=1),
        )

        n_keep = max(1, int(round(self.pruning_fraction * len(estimators))))
        keep = np.arange(len(estimators)) if prune is None else np.asarray(
            prune(predictions, y_enc, accuracies, min(n_keep, len(estimators))), dtype=np.intp)
        self.pruned_members_ = keep
        self.estimators_ = [estimators[i] for i in keep]
        self.estimators_features_ = [fmaps[i] for i in keep]
        self.estimator_accuracies_ = accuracies[keep]
        self.estimator_weights_ = (np.asarray(alphas, dtype=float)[keep] if alphas is not None
                                   else accuracies[keep].astype(float))

        if getattr(combiner, "needs_meta", False):
            oof = self._out_of_fold(base, X, y_enc, keep, members, n_classes, rng)
            combiner.fit(oof, y_enc, n_classes)
        else:
            combiner.fit(probas[keep], y_enc, n_classes)
        self.combiner_ = combiner

        if reweighting is None and prune is None and has_oob.all():
            oob_combiner = combiner if not getattr(combiner, "needs_meta", False) else \
                resolve_combination("average_proba")
            weights_oob = self.estimator_weights_[:, None] * oob[keep]
            decision = oob_combiner.combine(probas[keep], weights_oob)
            self.oob_decision_function_ = decision
            covered = ~np.isnan(decision).any(axis=1)
            self.oob_score_ = (
                float(np.mean(decision[covered].argmax(axis=1) == y_enc[covered]))
                if covered.any() else np.nan
            )
        return self

    def _fit_gradient(self, X, y, weights, weighted, rng, step, prune, sampling,
                      feature_sampling, options, scheme):
        """Gradient boosting: regression trees on the loss derivatives, added up."""
        if prune is not None:
            raise ValueError("Gradient boosting members correct each other and cannot be "
                             "pruned; set ensemble_pruning=None.")
        if not (isinstance(self.combination, str)
                and self.combination.strip().lower() in ("auto", "additive")):
            raise ValueError(f"combination={self.combination!r} cannot combine gradient "
                             "boosting members, whose scores are added; use 'auto' or "
                             "'additive'.")
        base = self._default_base(step) if self.base_estimator is None else self.base_estimator
        if is_classifier(base):
            raise ValueError("Gradient boosting fits regression trees to the loss derivatives; "
                             f"base_estimator must be a regressor, not {type(base).__name__} "
                             "(None gives WhiBoTreeRegressor(max_depth=3)).")
        if step.newton and not has_fit_parameter(base, "sample_weight"):
            raise ValueError("reweighting='newton' fits the members with sample weights; "
                             f"{type(base).__name__}.fit does not accept sample_weight.")
        if step.leaf_search and not hasattr(base, "apply"):
            raise ValueError("reweighting='treeboost' sets the leaf values of the members and "
                             f"needs a tree with an apply method, not {type(base).__name__}.")
        check_scheme_base(scheme, base)
        loss = LOSS.get(self.loss)(self.n_classes_)
        w = np.ones(len(y)) if weights is None else weights.astype(float)
        fitted = fit_boosting(
            base, X, y, w, weighted, rng, step, loss,
            n_estimators=self.n_estimators, learning_rate=self.learning_rate, init=self.init,
            sampling=sampling, feature_sampling=feature_sampling, options=options,
            n_iter_no_change=self.n_iter_no_change,
            validation_fraction=self.validation_fraction, tol=self.tol, stratify=True,
            scheme=scheme)
        self._boosting = fitted
        self.loss_ = loss
        self.init_ = fitted.init
        self.n_trees_per_round_ = loss.n_outputs
        self.n_estimators_ = len(fitted.rounds)
        self.estimators_ = [m.estimator for members in fitted.rounds for m in members]
        self.estimators_features_ = [m.feature_map for members in fitted.rounds
                                     for m in members]
        self.train_score_ = fitted.train_score
        if fitted.validation_score is not None:
            self.validation_score_ = fitted.validation_score
        return self

    def _boost(self, base, X, y, weights, rng, sampling, feature_sampling, reweighting, options):
        n_classes = len(self.classes_)
        w = np.ones(len(y)) if weights is None else weights.astype(float).copy()
        w = w / w.sum()
        members, alphas = [], []
        for _ in range(self.n_estimators):
            idx = sampling(y, rng, options["max_samples"])
            fmap = feature_sampling(X[idx], rng, max_features=options["max_features"],
                                    rotation_group_size=options["rotation_group_size"])
            est = _with_seed(clone(base), rng.randint(_MAX_SEED))
            if has_fit_parameter(est, "sample_weight"):
                est.fit(fmap.transform(X[idx]), y[idx], sample_weight=w[idx] * len(idx))
            else:
                p = w[idx] / w[idx].sum()
                drawn = idx[rng.choice(len(idx), size=len(idx), replace=True, p=p)]
                est.fit(fmap.transform(X[drawn]), y[drawn])
            proba = _expand_proba(est, fmap.transform(X), n_classes)
            new_w, alpha, stop = reweighting(y, proba, w, n_classes, self.learning_rate)
            if alpha is None:  # member no better than chance
                if not members:
                    members.append((est, fmap, np.ones(len(y), dtype=bool)))
                    alphas.append(1.0)
                break
            members.append((est, fmap, np.ones(len(y), dtype=bool)))
            alphas.append(alpha)
            w = new_w
            if stop:
                break
        return members, alphas

    def _out_of_fold(self, base, X, y, keep, members, n_classes, rng):
        """Out-of-fold probabilities of every kept member (for the stacking meta-learner)."""
        counts = np.bincount(y, minlength=n_classes)
        n_splits = self.stacking_cv
        if counts.min() >= n_splits:
            folds = StratifiedKFold(n_splits, shuffle=True, random_state=rng.randint(_MAX_SEED))
        else:
            folds = KFold(min(n_splits, len(y)), shuffle=True, random_state=rng.randint(_MAX_SEED))
        splits = list(folds.split(X, y))
        oof = np.zeros((len(keep), len(y), n_classes))
        for m, i in enumerate(keep):
            fitted, fmap = members[i][0], members[i][1]
            Z = fmap.transform(X)
            for train, test in splits:
                est = clone(fitted)
                est.fit(Z[train], y[train])
                oof[m, test] = _expand_proba(est, Z[test], n_classes)
        return oof

    # ------------------------------------------------------------------

    def _member_probas(self, X):
        return np.array([_expand_proba(e, f.transform(X), self.n_classes_)
                         for e, f in zip(self.estimators_, self.estimators_features_)])

    def predict_proba(self, X):
        """Combined class probabilities."""
        check_is_fitted(self)
        X = validate_data(self, X, dtype=np.float64, reset=False,
                          ensure_all_finite=self._finite())
        if _gradient_fitted(self):
            return self.loss_.proba(self._boosting.raw(X))
        proba = self.combiner_.combine(self._member_probas(X), self.estimator_weights_)
        return np.nan_to_num(proba, nan=1.0 / self.n_classes_)

    def predict(self, X):
        """Most probable class of each sample."""
        proba = self.predict_proba(X)
        return self.classes_[np.argmax(proba, axis=1)]

    @staticmethod
    def _decision(raw):
        return raw[:, 0] if raw.shape[1] == 1 else raw

    @available_if(_gradient_fitted)
    def decision_function(self, X):
        """Raw additive scores of gradient boosting (log-odds of the second class when
        binary, one score per class otherwise)."""
        X = validate_data(self, X, dtype=np.float64, reset=False,
                          ensure_all_finite=self._finite())
        return self._decision(self._boosting.raw(X))

    @available_if(_gradient_fitted)
    def staged_decision_function(self, X):
        """Raw scores after each boosting round."""
        X = validate_data(self, X, dtype=np.float64, reset=False,
                          ensure_all_finite=self._finite())
        for raw in self._boosting.staged_raw(X):
            yield self._decision(raw)

    @available_if(_gradient_fitted)
    def staged_predict_proba(self, X):
        """Class probabilities after each boosting round."""
        X = validate_data(self, X, dtype=np.float64, reset=False,
                          ensure_all_finite=self._finite())
        for raw in self._boosting.staged_raw(X):
            yield self.loss_.proba(raw)

    @available_if(_gradient_fitted)
    def staged_predict(self, X):
        """Predicted classes after each boosting round."""
        for proba in self.staged_predict_proba(X):
            yield self.classes_[np.argmax(proba, axis=1)]

    def _finite(self):
        def base():
            if self.base_estimator is not None:
                return self.base_estimator
            return self._default_base(self._optional(REWEIGHTING, self.reweighting,
                                                     none_component=False))

        return members_accept_nan(
            base, lambda: self._optional(FEATURE_SAMPLING, self.feature_sampling))

    def __sklearn_tags__(self):
        tags = super().__sklearn_tags__()
        tags.non_deterministic = False
        tags.input_tags.allow_nan = self._finite() == "allow-nan"
        return tags
