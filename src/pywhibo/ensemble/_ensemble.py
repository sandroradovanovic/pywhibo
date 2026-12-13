"""WhiBo generic ensemble as a scikit-learn classifier."""

from __future__ import annotations

import numbers

import numpy as np
from joblib import Parallel, delayed
from sklearn.base import BaseEstimator, ClassifierMixin, MetaEstimatorMixin, clone
from sklearn.model_selection import KFold, StratifiedKFold
from sklearn.utils import check_random_state
from sklearn.utils.multiclass import check_classification_targets
from sklearn.utils.validation import (
    _check_sample_weight,
    check_is_fitted,
    has_fit_parameter,
    validate_data,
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
}

#: Base-estimator parameters a preset uses when no base estimator is given. Boosting needs a
#: weak learner: a fully grown tree has zero training error, so AdaBoost would stop after
#: its first member.
PRESET_BASE_PARAMS = {
    "adaboost": {"max_depth": 1},
}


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
    bagging and many unpublished combinations are one parameter change apart.
    Members default to :class:`~pywhibo.WhiBoTreeClassifier`, but any
    scikit-learn classifier can be used.

    Parameters
    ----------
    base_estimator : estimator, default=None
        Classifier cloned for every member; ``None`` means
        ``WhiBoTreeClassifier()``.
    n_estimators : int, default=10
        Number of members trained (before ensemble pruning).
    sampling : str or callable, default="bootstrap"
        *Sample instances*: ``"none"``, ``"bootstrap"``, ``"subsample"`` or
        ``"balanced_bootstrap"``.
    max_samples : int, float, default=1.0
        Sample size: an int, or a fraction of the training set (of the smallest
        class for ``"balanced_bootstrap"``).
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
        resampling otherwise.
    learning_rate : float, default=1.0
        Shrinkage of the boosting member weights.
    combination : "auto", str or callable, default="auto"
        *Combine members*: ``"majority_vote"``, ``"weighted_vote"``,
        ``"average_proba"``, ``"log_proba_sum"`` or ``"stacking"``. ``"auto"``
        is ``"weighted_vote"`` for AdaBoost, ``"log_proba_sum"`` for SAMME.R
        and ``"average_proba"`` otherwise.
    ensemble_pruning : None, str or callable, default=None
        *Prune ensemble*: ``None``/``"none"``, ``"accuracy_ordering"``,
        ``"kappa"`` or ``"reduce_error"``.
    pruning_fraction : float, default=0.5
        Share of members kept by ensemble pruning.
    stacking_cv : int, default=3
        Folds used to produce the out-of-fold probabilities for ``"stacking"``.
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
        feature_sampling=None,
        max_features=0.5,
        rotation_group_size=3,
        reweighting=None,
        learning_rate=1.0,
        combination="auto",
        ensemble_pruning=None,
        pruning_fraction=0.5,
        stacking_cv=3,
        n_jobs=None,
        random_state=None,
    ):
        self.base_estimator = base_estimator
        self.n_estimators = n_estimators
        self.sampling = sampling
        self.max_samples = max_samples
        self.feature_sampling = feature_sampling
        self.max_features = max_features
        self.rotation_group_size = rotation_group_size
        self.reweighting = reweighting
        self.learning_rate = learning_rate
        self.combination = combination
        self.ensemble_pruning = ensemble_pruning
        self.pruning_fraction = pruning_fraction
        self.stacking_cv = stacking_cv
        self.n_jobs = n_jobs
        self.random_state = random_state

    @classmethod
    def from_preset(cls, name, base_params=None, **overrides):
        """Classic ensemble: ``"bagging"``, ``"random_forest"``, ``"adaboost"``,
        ``"random_subspace"``, ``"rotation_forest"`` or ``"balanced_bagging"``.

        ``base_params`` are set on (a clone of) the base estimator, e.g.
        ``base_params={"split_evaluation": "gain_ratio"}``. Without a base
        estimator, ``"adaboost"`` uses a decision stump (``max_depth=1``): boosting a
        fully grown tree stops after one member because its training error is zero.
        """
        key = name.strip().lower().replace("-", "_").replace(" ", "_")
        if key not in ENSEMBLE_PRESETS:
            raise ValueError(f"Unknown preset {name!r}. Available: {sorted(ENSEMBLE_PRESETS)}.")
        params = {**ENSEMBLE_PRESETS[key], **overrides}
        if params.get("base_estimator") is None and key in PRESET_BASE_PARAMS:
            base_params = {**PRESET_BASE_PARAMS[key], **(base_params or {})}
        if base_params:
            base = params.get("base_estimator")
            base = cls._default_base() if base is None else clone(base)
            params["base_estimator"] = base.set_params(**base_params)
        return cls(**params)

    @staticmethod
    def _default_base():
        from ..tree import WhiBoTreeClassifier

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

    @staticmethod
    def _optional(registry, value, none_component=True):
        """Component of an optional sub-problem; ``None``/"none" map to the "none" component
        (or to None when ``none_component`` is False)."""
        if value is None or (isinstance(value, str) and value.strip() in ("none", "!")):
            return registry.get("none") if none_component and "none" in registry else None
        return registry.get(value)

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
        X, y = validate_data(self, X, y, dtype=np.float64)
        check_classification_targets(y)
        self.classes_, y_enc = np.unique(y, return_inverse=True)
        n_classes = len(self.classes_)
        if n_classes < 2:
            raise ValueError("Classifier can't train when only one class is present.")
        self.n_classes_ = n_classes
        weights = None if sample_weight is None else _check_sample_weight(sample_weight, X)

        base = self._default_base() if self.base_estimator is None else self.base_estimator
        sampling = SAMPLING.get(self.sampling)
        feature_sampling = self._optional(FEATURE_SAMPLING, self.feature_sampling)
        reweighting = self._optional(REWEIGHTING, self.reweighting, none_component=False)
        prune = self._optional(ENSEMBLE_PRUNING, self.ensemble_pruning, none_component=False)
        combiner = resolve_combination(self._combination_spec(reweighting))
        options = dict(max_samples=self.max_samples, max_features=self.max_features,
                       rotation_group_size=self.rotation_group_size)
        rng = check_random_state(self.random_state)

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
        X = validate_data(self, X, dtype=np.float64, reset=False)
        proba = self.combiner_.combine(self._member_probas(X), self.estimator_weights_)
        return np.nan_to_num(proba, nan=1.0 / self.n_classes_)

    def predict(self, X):
        """Most probable class of each sample."""
        proba = self.predict_proba(X)
        return self.classes_[np.argmax(proba, axis=1)]

    def __sklearn_tags__(self):
        tags = super().__sklearn_tags__()
        tags.non_deterministic = False
        return tags
