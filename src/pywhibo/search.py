"""Automatic design of component-based algorithms: evolutionary search,
Bayesian optimization and multi-fidelity search.

:class:`ComponentSearchCV` searches the space of algorithms that can be
assembled from the WhiBo reusable components with the evolutionary algorithm
of Jovanović et al. (2014) and Jovanović (2016):

* **Representation** (thesis 4.2.2). One gene per sub-problem. The allele of
  a gene is the chosen component together with values for the parameters
  that only exist for that component, so a chromosome always encodes a valid
  algorithm. Optional sub-problems have the null component ``None`` ("!").
* **Operators** (thesis 4.2.3). Uniform crossover; per-gene mutation that
  either replaces the component or re-draws one of its parameters;
  fitness-proportionate (roulette wheel) selection with elitism.
* **Fitness** (thesis 4.2.1). Cross-validated score of the algorithm. A
  fitness cache avoids re-running algorithms; cheaper *surrogate* fitness
  functions (:class:`~pywhibo.search.FitnessSurrogate`: a sample of the
  data, fewer folds or a single hold-out split) can be used in the first
  generations, also as a schedule of growing fidelity, with the best
  candidates re-checked on the full fitness; the cross-validation folds can
  be re-drawn in every generation (thesis 4.2.4). Fitness evaluation is
  done by :class:`~pywhibo.search.FitnessEvaluator`, which other
  meta-heuristics can reuse.

:class:`BayesianComponentSearchCV` searches the same space with Bayesian
optimization (sequential model-based optimization as in SMAC, Hutter et al.
2011): a random-forest model of the fitness over encoded chromosomes and an
acquisition function (expected improvement) choose which algorithm to
evaluate next.

:class:`MultiFidelityComponentSearchCV` scores many algorithms on small
samples of the data and only the best on the full data: successive halving,
Hyperband, and BOHB (Bayesian optimization *with* Hyperband: the model of
:class:`BayesianComponentSearchCV` proposes the algorithms of the Hyperband
brackets).

All searches share the fitness evaluator (with its surrogates and racing),
the final re-check on the full fitness, ensemble selection over the best
algorithms, a time budget and callbacks.

References
----------
Jovanović M., Delibašić B., Vukićević M., Suknović M., Martić M. (2014).
Evolutionary approach for automated component-based decision tree algorithm
design. Intelligent Data Analysis 18(1):63-77. doi:10.3233/IDA-130628.

Jovanović M. (2016). Automatic generation of decision tree algorithms for
classification (doctoral dissertation). Faculty of Organizational Sciences,
University of Belgrade.

Hutter F., Hoos H. H., Leyton-Brown K. (2011). Sequential model-based
optimization for general algorithm configuration. LION 5, LNCS 6683:507-523.
"""

from __future__ import annotations

import copy
import itertools
import numbers
import time
from dataclasses import dataclass, field

import numpy as np
from joblib import Parallel, delayed
from sklearn.base import (
    BaseEstimator,
    ClassifierMixin,
    MetaEstimatorMixin,
    RegressorMixin,
    clone,
)
from sklearn.metrics import check_scoring
from sklearn.utils import check_random_state, get_tags
from sklearn.utils._indexing import _safe_indexing
from sklearn.utils.metaestimators import available_if
from sklearn.utils.validation import _num_samples, check_is_fitted

from ._bayes_opt import ChromosomeEncoder, FitnessModel, acquisition, neighbours
from ._fitness import (  # noqa: F401  (backward compatibility)
    FULL,
    FitnessEvaluator,
    FitnessSurrogate,
    _default_cluster_score,
    _evaluate,
)

__all__ = ["BayesianComponentSearchCV", "ComponentSearchCV", "EarlyStopping",
           "FitnessEvaluator", "FitnessSurrogate", "Gene", "MultiFidelityComponentSearchCV",
           "search_space_from_catalogue"]


# ---------------------------------------------------------------------------
# Search space
# ---------------------------------------------------------------------------


@dataclass
class Gene:
    """One dimension of the search space.

    Attributes
    ----------
    name : str
        Estimator parameter set by the gene.
    alleles : list
        Possible values of the parameter (component names, ``None``, numbers).
    conditional : list of dict
        For each allele, the estimator parameters that only matter with it,
        mapped to their candidate values.
    kind : {"component", "parameter"}
        ``"component"`` genes choose a component of a sub-problem;
        ``"parameter"`` genes choose the value of a global parameter (e.g. a
        stop criterion). Only component genes change in component mutations.
    sub_problem : str
        Human-readable name of the sub-problem (for reports).
    """

    name: str
    alleles: list
    conditional: list = field(default_factory=list)
    kind: str = "component"
    sub_problem: str = ""

    def __post_init__(self):
        if not self.conditional:
            self.conditional = [{} for _ in self.alleles]
        self.conditional = [
            {p: list(v) for p, v in sorted((c or {}).items())} for c in self.conditional
        ]
        if len(self.conditional) != len(self.alleles):
            raise ValueError(f"Gene {self.name!r}: one conditional dict is needed per allele.")
        if len(self.alleles) == 0:
            raise ValueError(f"Gene {self.name!r} has no alleles.")
        for cond in self.conditional:
            for p, values in cond.items():
                if len(values) == 0:
                    raise ValueError(f"Gene {self.name!r}: parameter {p!r} has no values.")

    def parameter_names(self, allele_index):
        return list(self.conditional[allele_index])

    @property
    def size(self):
        """Number of distinct (component, parameters) settings of the gene."""
        return sum(
            int(np.prod([len(v) for v in cond.values()])) if cond else 1
            for cond in self.conditional
        )


def _family_of(estimator):
    from .catalogue import _family_of as family_of

    return family_of(estimator)


def _matches(registry, names):
    return registry.parameter in names or registry.sub_problem in names


def search_space_from_catalogue(estimator, include=None, exclude=None, with_parameters=True):
    """Search space of a WhiBo estimator, built from the component catalogue.

    One gene per catalogued sub-problem of the estimator's family whose
    selecting parameter is an estimator parameter and which is marked
    searchable. Alleles are the registered component names, plus ``None``
    when the sub-problem is optional. With ``with_parameters``, each allele
    carries the search ranges of its own parameters
    (:attr:`ComponentInfo.search`), and the estimator class attribute
    ``_search_parameters`` (``{param: [values]}``) adds global parameter
    genes.

    Parameters
    ----------
    estimator : WhiBo estimator
    include, exclude : iterable of str, optional
        Keep / drop sub-problems, given by parameter name or sub-problem name.
    with_parameters : bool, default=True
        Also search component parameters and global parameters.

    Returns
    -------
    list of Gene
    """
    from ._registry import registries
    from .catalogue import _load_families

    _load_families()
    family = _family_of(estimator)
    params = estimator.get_params(deep=False)
    include = None if include is None else set(include)
    exclude = set(exclude or ())
    genes = []
    for registry in registries(family):
        if registry.parameter is None or registry.parameter not in params:
            continue
        if not registry.searchable and not (include and _matches(registry, include)):
            continue
        if include is not None and not _matches(registry, include):
            continue
        if _matches(registry, exclude):
            continue
        alleles, conditional = [], []
        if registry.optional:
            alleles.append(None)
            conditional.append({})
        for info in registry:
            alleles.append(info.name)
            cond = {}
            if with_parameters:
                cond = {p: list(v) for p, v in info.search.items() if p in params and len(v)}
            conditional.append(cond)
        if len(alleles) == 0:
            continue
        genes.append(Gene(registry.parameter, alleles, conditional, "component",
                          registry.sub_problem))
    if with_parameters:
        extra = getattr(type(estimator), "_search_parameters", None)
        if callable(extra):
            extra = extra()
        extra = extra or {}
        taken = {g.name for g in genes}
        for name, values in extra.items():
            if name in params and name not in taken and len(values) > 0:
                if include is not None and name not in include:
                    continue
                if name in exclude:
                    continue
                genes.append(Gene(name, list(values), kind="parameter", sub_problem=name))
    hook = getattr(type(estimator), "_search_space_hook", None)
    if hook is not None:
        # Lets an estimator tie sub-problems together, e.g. nest the combination of the
        # ensemble classifier under the reweighting components that allow it.
        genes = hook(genes)
    if not genes:
        raise ValueError("The search space is empty.")
    return genes


def _space_from_dict(space, estimator):
    params = estimator.get_params(deep=False)
    genes = []
    for name, spec in space.items():
        if name not in params:
            raise ValueError(f"{name!r} is not a parameter of {type(estimator).__name__}.")
        if isinstance(spec, dict):
            alleles = list(spec.keys())
            conditional = []
            for allele in alleles:
                cond = spec[allele] or {}
                for p in cond:
                    if p not in params:
                        raise ValueError(
                            f"{p!r} is not a parameter of {type(estimator).__name__}."
                        )
                conditional.append(cond)
            genes.append(Gene(name, alleles, conditional, "component", name))
        else:
            values = list(spec)
            genes.append(Gene(name, values, kind="component", sub_problem=name))
    if not genes:
        raise ValueError("The search space is empty.")
    return genes


# ---------------------------------------------------------------------------
# Fitness evaluation
# ---------------------------------------------------------------------------


def _is_clusterer(estimator):
    return get_tags(estimator).estimator_type == "clusterer"


# ---------------------------------------------------------------------------
# Ensemble selection
# ---------------------------------------------------------------------------


class _FixedClassifier(ClassifierMixin, BaseEstimator):
    """Stored class probabilities presented as a fitted classifier (for scorers)."""

    def __init__(self, proba=None, classes=None):
        self.proba = proba
        self.classes = classes

    @property
    def classes_(self):
        return self.classes

    def predict_proba(self, X):
        return self.proba

    def predict(self, X):
        return self.classes[np.argmax(self.proba, axis=1)]


class _FixedRegressor(RegressorMixin, BaseEstimator):
    """Stored predictions presented as a fitted regressor (for scorers)."""

    def __init__(self, prediction=None):
        self.prediction = prediction

    def predict(self, X):
        return self.prediction


def _aligned_proba(est, X, classes):
    """Class probabilities of ``est`` with one column per class of ``classes``."""
    out = np.zeros((_num_samples(X), len(classes)))
    columns = np.searchsorted(classes, est.classes_)
    if hasattr(est, "predict_proba"):
        out[:, columns] = est.predict_proba(X)
    else:
        out[np.arange(len(out)), np.searchsorted(classes, est.predict(X))] = 1.0
    return out


def _oof_predictions(estimator, params, X, y, splits, classes):
    """Out-of-fold predictions (probabilities for classifiers); NaN rows never tested."""
    n = _num_samples(X)
    pred = np.full((n, len(classes)) if classes is not None else n, np.nan)
    try:
        for train, test in splits:
            est = clone(estimator).set_params(**params)
            est.fit(_safe_indexing(X, train), _safe_indexing(y, train))
            Xt = _safe_indexing(X, test)
            pred[test] = _aligned_proba(est, Xt, classes) if classes is not None else est.predict(Xt)
    except Exception:  # noqa: BLE001 - an algorithm that fails is left out of the ensemble
        return None
    return pred


class _ComponentEnsemble(BaseEstimator):
    """Weighted average of fitted component-based algorithms."""

    def __init__(self, estimators=None, weights=None):
        self.estimators = estimators
        self.weights = weights


class _EnsembleClassifier(ClassifierMixin, _ComponentEnsemble):
    def predict_proba(self, X):
        return sum(w * _aligned_proba(e, X, self.classes_)
                   for e, w in zip(self.estimators, self.weights))

    def predict(self, X):
        return self.classes_[np.argmax(self.predict_proba(X), axis=1)]


class _EnsembleRegressor(RegressorMixin, _ComponentEnsemble):
    def predict(self, X):
        return sum(w * e.predict(X) for e, w in zip(self.estimators, self.weights))


# ---------------------------------------------------------------------------
# Callbacks
# ---------------------------------------------------------------------------


class EarlyStopping:
    """Callback that stops a search when the best score stops improving.

    Pass it in ``ComponentSearchCV(callbacks=[...])``. The search stops after
    ``patience`` fitness evaluations without an improvement of more than
    ``min_delta`` in the best mean score on the full data.

    Parameters
    ----------
    patience : int, default=50
    min_delta : float, default=0.0
    """

    def __init__(self, patience=50, min_delta=0.0):
        self.patience = patience
        self.min_delta = min_delta

    def __call__(self, search, entry):
        history = search.history_
        best, since = -np.inf, 0
        for h in history:
            score = h["best_so_far"]
            if np.isfinite(score) and score > best + self.min_delta:
                best, since = score, h["n_evaluations"]
        return np.isfinite(best) and history[-1]["n_evaluations"] - since >= self.patience

    def __repr__(self):
        return f"EarlyStopping(patience={self.patience}, min_delta={self.min_delta})"


def _estimator_has(attr):
    def check(self):
        if hasattr(self, "best_estimator_"):
            getattr(self.best_estimator_, attr)
            return True
        getattr(self.estimator, attr)
        return True

    return check


# ---------------------------------------------------------------------------
# The search
# ---------------------------------------------------------------------------


class _BaseComponentSearch(MetaEstimatorMixin, BaseEstimator):
    """Shared machinery of the searches over component-based algorithms.

    Subclasses implement ``_search(X, y, rng, stages)`` (the meta-heuristic),
    ``_stages()`` (surrogate fitness stages) and ``_n_final(last_level)`` (the
    ``"auto"`` number of final full evaluations).
    """

    # ------------------------------------------------------------------
    # Space
    # ------------------------------------------------------------------

    def _build_space(self):
        if self.search_space is None:
            return search_space_from_catalogue(self.estimator)
        if isinstance(self.search_space, dict):
            return _space_from_dict(self.search_space, self.estimator)
        genes = list(self.search_space)
        if not genes or not all(isinstance(g, Gene) for g in genes):
            raise TypeError("search_space must be None, a dict, or a list of Gene.")
        return copy.deepcopy(genes)

    # ------------------------------------------------------------------
    # Chromosomes: tuple over genes of (allele index, tuple of value indices)
    # ------------------------------------------------------------------

    def _random_gene(self, gene, rng, allele=None):
        a = int(rng.integers(len(gene.alleles))) if allele is None else allele
        values = tuple(int(rng.integers(len(gene.conditional[a][p])))
                       for p in gene.parameter_names(a))
        return (a, values)

    def _random_chromosome(self, rng):
        return tuple(self._random_gene(g, rng) for g in self.search_space_)

    def _decode(self, chromosome):
        params = {}
        for gene, (a, values) in zip(self.search_space_, chromosome):
            params[gene.name] = gene.alleles[a]
            if values is None:
                continue
            for p, vi in zip(gene.parameter_names(a), values):
                params[p] = gene.conditional[a][p][vi]
        return params

    # ------------------------------------------------------------------
    # Fitness
    # ------------------------------------------------------------------

    #: Name of a search step in ``history_`` / ``evaluations_``.
    _step_name = "step"

    #: Algorithms considered by ensemble selection.
    _N_ENSEMBLE_CANDIDATES = 20

    def _check_common_params(self):
        size = getattr(self, "surrogate_size", None)
        if size is not None and not 0.0 < size <= 1.0:
            raise ValueError("surrogate_size must be in (0, 1].")
        fe = self.final_evaluation
        if not (isinstance(fe, str) and fe == "auto") and (
            not isinstance(fe, numbers.Integral) or isinstance(fe, bool) or fe < 0
        ):
            raise ValueError("final_evaluation must be 'auto' or an integer >= 0.")
        if self.racing not in (None, "friedman", "t-test"):
            raise ValueError("racing must be None, 'friedman' or 't-test'.")
        alpha = self.racing_alpha
        if isinstance(alpha, bool) or not isinstance(alpha, numbers.Real) or not 0 < alpha < 1:
            raise ValueError("racing_alpha must be in (0, 1).")
        for name, low in (("racing_min_folds", 2), ("ensemble_size", 0)):
            value = getattr(self, name)
            if not isinstance(value, numbers.Integral) or isinstance(value, bool) or value < low:
                raise ValueError(f"{name} must be an integer >= {low}, got {value!r}.")
        mt = self.max_time
        if mt is not None and (isinstance(mt, bool) or not isinstance(mt, numbers.Real)
                               or mt <= 0):
            raise ValueError("max_time must be None or a positive number of seconds.")
        if any(not callable(c) for c in self._callbacks()):
            raise TypeError("callbacks must be a callable or a list of callables.")

    def _callbacks(self):
        if self.callbacks is None:
            return []
        if callable(self.callbacks):
            return [self.callbacks]
        return list(self.callbacks)

    def _progress(self):
        """Running totals for ``history_``: best full fitness so far, evaluations so far."""
        evaluator = self._evaluator
        best = evaluator.best(FULL)[1] if evaluator.candidates(FULL) else float("nan")
        return {"best_so_far": best, "n_evaluations": evaluator.n_evaluations}

    def _notify(self, entry):
        """Check the time budget and run the callbacks after a step."""
        if self.max_time is not None and time.time() - self._start >= self.max_time:
            self._stop_reason = "max_time"
        for callback in self._callbacks():
            if callback(self, entry):
                self._stop_reason = self._stop_reason or "callback"

    def _surrogate_stages(self, fractions_value, name, require_fraction):
        """Surrogate stages as a list of (label, surrogate, fraction of the search).

        ``fractions_value`` is the value of the parameter ``name`` (e.g.
        ``surrogate_generations``). With ``require_fraction`` an explicit
        ``surrogate`` must be used in a non-zero fraction of the search.
        """
        gens = fractions_value
        many = isinstance(gens, (list, tuple))
        fractions = [gens] if not many else list(gens)
        for f in fractions:
            if isinstance(f, bool) or not isinstance(f, numbers.Real) or not 0.0 <= f <= 1.0:
                raise ValueError(f"{name} must be in [0, 1] (or a list of such).")
        if sum(fractions) > 1.0 + 1e-9:
            raise ValueError(f"The {name} fractions must sum to at most 1.")
        if self.surrogate is None:
            if many:
                raise ValueError(f"A list of {name} needs a list of surrogates.")
            if gens > 0:
                return [("surrogate", FitnessSurrogate(sample_size=float(self.surrogate_size)),
                         float(gens))]
            return []
        listed = isinstance(self.surrogate, (list, tuple))
        surrogates = [FitnessSurrogate.coerce(p)
                      for p in (self.surrogate if listed else [self.surrogate])]
        if not surrogates or any(p is None for p in surrogates):
            raise ValueError("surrogate must be a FitnessSurrogate, a dict or a non-empty "
                             "list of them.")
        if len(fractions) != len(surrogates):
            raise ValueError(f"Give one {name} fraction per surrogate stage.")
        if require_fraction and sum(fractions) == 0:
            raise ValueError(f"surrogate is set but {name} is 0.")
        labels = []
        for i, p in enumerate(surrogates):
            label = p.name or ("surrogate" if len(surrogates) == 1 else f"surrogate{i + 1}")
            if label == FULL or label in labels:
                raise ValueError(f"Duplicate or reserved surrogate name {label!r}.")
            labels.append(label)
        return [(lab, p, float(f)) for lab, p, f in zip(labels, surrogates, fractions)]

    @staticmethod
    def _levels(n_steps, stages):
        """Fitness level of each of ``n_steps`` steps (generations, evaluations)."""
        levels = [FULL] * n_steps
        edge, start = 0.0, 0
        for label, _, f in stages:
            edge += f
            stop = min(n_steps, int(round(edge * n_steps)))
            levels[start:stop] = [label] * (stop - start)
            start = max(start, stop)
        return levels

    def _fitness(self, population, X, y, step, level, folds_step=None, **info):
        """Fitness at ``level``; ``folds_step`` (default ``step``) draws the folds."""
        return self._evaluator.evaluate(population, self._decode, X, y,
                                        step if folds_step is None else folds_step, level,
                                        **{self._step_name: step}, final=False, **info)

    def _final_evaluation(self, X, y, last_level, n_steps):
        """Re-evaluate the best algorithms of the last level with the full fitness."""
        k = self.final_evaluation
        if isinstance(k, str):
            k = self._n_final(last_level)
        if k == 0:
            return []
        top = self._evaluator.ranking(last_level)[:k]
        self._evaluator.evaluate(top, self._decode, X, y, n_steps, FULL,
                                 **{self._step_name: n_steps}, final=True)
        self._final_top = top
        return top

    def _choose_best(self, evaluator):
        """``(candidate, score)`` of the chosen algorithm."""
        level = FULL if evaluator.candidates(FULL) else self.history_[-1]["phase"]
        return evaluator.best(level)

    # ------------------------------------------------------------------
    # Fit
    # ------------------------------------------------------------------

    def fit(self, X, y=None, **fit_params):
        """Run the search on ``X`` (and ``y``) and refit the best algorithm."""
        self._check_params()
        tags = get_tags(self.estimator)
        self._clusterer = tags.estimator_type == "clusterer"
        self._classifier = tags.estimator_type == "classifier"
        if not self._clusterer and y is None:
            raise ValueError("y is required for supervised estimators.")
        if not self._clusterer and self.scoring is not None:
            check_scoring(self.estimator, self.scoring)
        if self._clusterer and self.ensemble_size > 0:
            raise ValueError("ensemble_size > 0 needs a supervised estimator.")
        stages = self._stages()
        self.search_space_ = self._build_space()
        seed = int(check_random_state(self.random_state).randint(np.iinfo(np.int32).max))
        rng = np.random.default_rng(seed)

        self.history_ = []
        self.surrogates_ = {label: surrogate for label, surrogate, _ in stages}
        self._evaluator = FitnessEvaluator(
            self.estimator, scoring=self.scoring, cv=self.cv, classifier=self._classifier,
            clusterer=self._clusterer, surrogates=self.surrogates_, resample_cv=self.resample_cv,
            cache=self.cache, error_score=self.error_score, n_jobs=self.n_jobs, seed=seed,
            racing=self.racing, racing_alpha=self.racing_alpha,
            racing_min_folds=self.racing_min_folds)
        self.evaluations_ = self._evaluator.log
        self.n_evaluations_ = self.n_cache_hits_ = 0
        self._final_top = []
        self._stop_reason = None
        start = self._start = time.time()

        self._search(X, y, rng, stages)

        evaluator = self._evaluator
        best, self.best_score_ = self._choose_best(evaluator)
        self.best_params_ = self._decode(best)
        self.n_evaluations_ = evaluator.n_evaluations
        self.n_cache_hits_ = evaluator.n_cache_hits
        self.n_fold_fits_ = evaluator.n_fold_fits
        self.n_full_evaluations_ = sum(e["level"] == FULL for e in evaluator.log)
        self.evaluation_time_ = evaluator.time_by_level()
        self.search_time_ = time.time() - start
        self.stop_reason_ = self._stop_reason
        if self.ensemble_size > 0:
            level = FULL if evaluator.candidates(FULL) else evaluator.levels()[-1]
            pool = [c for c in evaluator.ranking(level)
                    if np.isfinite(evaluator.mean_score(c, level))]
            self._select_ensemble(pool[: self._N_ENSEMBLE_CANDIDATES], X, y)
        del self._evaluator, self._final_top, self._stop_reason, self._start

        if self.refit and self.ensemble_size > 0:
            members = [clone(self.estimator).set_params(**p) for p in self.ensemble_members_]
            for member in members:
                member.fit(X, y, **fit_params)
            ensemble_cls = _EnsembleClassifier if self._classifier else _EnsembleRegressor
            self.ensemble_ = ensemble_cls(members, self.ensemble_weights_)
            if self._classifier:
                self.ensemble_.classes_ = np.unique(y)
        if self.refit:
            self.best_estimator_ = clone(self.estimator).set_params(**self.best_params_)
            if self._clusterer:
                self.best_estimator_.fit(X, **fit_params)
            else:
                self.best_estimator_.fit(X, y, **fit_params)
            if hasattr(self.best_estimator_, "n_features_in_"):
                self.n_features_in_ = self.best_estimator_.n_features_in_
            if hasattr(self.best_estimator_, "classes_"):
                self.classes_ = self.best_estimator_.classes_
        return self

    def _select_ensemble(self, pool, X, y):
        """Greedy forward ensemble selection with replacement (Caruana et al. 2004)."""
        splits = self._evaluator.data(X, y, 0, FULL)[2]
        classes = np.unique(y) if self._classifier else None
        params = [self._decode(c) for c in pool]
        preds = Parallel(n_jobs=self.n_jobs)(
            delayed(_oof_predictions)(self.estimator, p, X, y, splits, classes) for p in params
        )
        usable = [i for i, p in enumerate(preds) if p is not None]
        if not usable:
            raise ValueError("No algorithm of the search could be cross-validated for the "
                             "ensemble.")
        tested = np.ones(_num_samples(X), dtype=bool)
        for i in usable:
            missing = np.isnan(preds[i])
            tested &= ~(missing.any(axis=1) if missing.ndim == 2 else missing)
        y_eval = _safe_indexing(y, np.flatnonzero(tested))
        X_dummy = np.zeros((int(tested.sum()), 1))
        P = [preds[i][tested] for i in usable]

        def score(prediction):
            fixed = (_FixedClassifier(prediction, classes) if self._classifier
                     else _FixedRegressor(prediction))
            try:
                return float(self._evaluator._scorer(fixed, X_dummy, y_eval))
            except ValueError:
                return -np.inf

        counts = np.zeros(len(usable), dtype=int)
        total = np.zeros_like(P[0])
        best_score = -np.inf
        for step in range(self.ensemble_size):
            trials = [score((total + P[j]) / (step + 1)) for j in range(len(P))]
            j = int(np.argmax(trials))
            counts[j] += 1
            total = total + P[j]
            best_score = trials[j]
        chosen = np.flatnonzero(counts)
        self.ensemble_members_ = [params[usable[j]] for j in chosen]
        self.ensemble_weights_ = counts[chosen] / counts.sum()
        self.ensemble_score_ = best_score

    # ------------------------------------------------------------------
    # Delegation to the best estimator (or the ensemble)
    # ------------------------------------------------------------------

    def _final_estimator(self):
        """The ensemble if one was built, else the best algorithm."""
        check_is_fitted(self, "best_estimator_")
        return getattr(self, "ensemble_", self.best_estimator_)

    @available_if(_estimator_has("predict"))
    def predict(self, X):
        return self._final_estimator().predict(X)

    @available_if(_estimator_has("predict_proba"))
    def predict_proba(self, X):
        return self._final_estimator().predict_proba(X)

    @available_if(_estimator_has("predict_log_proba"))
    def predict_log_proba(self, X):
        final = self._final_estimator()
        if final is not self.best_estimator_:
            with np.errstate(divide="ignore"):
                return np.log(final.predict_proba(X))
        return final.predict_log_proba(X)

    @available_if(_estimator_has("decision_function"))
    def decision_function(self, X):
        """Decision function of the best algorithm (also when an ensemble was built)."""
        check_is_fitted(self, "best_estimator_")
        return self.best_estimator_.decision_function(X)

    @available_if(_estimator_has("transform"))
    def transform(self, X):
        check_is_fitted(self, "best_estimator_")
        return self.best_estimator_.transform(X)

    @available_if(_estimator_has("score"))
    def score(self, X, y=None):
        return self._final_estimator().score(X, y)

    def describe(self, format="text"):
        """Component-by-component description of the best algorithm."""
        check_is_fitted(self, "best_params_")
        from .catalogue import describe

        best = getattr(self, "best_estimator_", None)
        if best is None:
            best = clone(self.estimator).set_params(**self.best_params_)
        return describe(best, format=format)

    def __sklearn_tags__(self):
        tags = super().__sklearn_tags__()
        sub = get_tags(self.estimator)
        tags.estimator_type = sub.estimator_type
        tags.classifier_tags = copy.deepcopy(sub.classifier_tags)
        tags.regressor_tags = copy.deepcopy(sub.regressor_tags)
        tags.input_tags = copy.deepcopy(sub.input_tags)
        tags.target_tags.required = sub.target_tags.required
        return tags



class ComponentSearchCV(_BaseComponentSearch):
    """Evolutionary search for the best component-based algorithm.

    Implements the evolutionary algorithm of Jovanović et al. (2014) /
    Jovanović (2016) for any WhiBo estimator (or any scikit-learn estimator
    with an explicit ``search_space``).

    Parameters
    ----------
    estimator : estimator
        Base estimator, e.g. :class:`~pywhibo.WhiBoTreeClassifier`. Parameters
        not in the search space keep its values.
    search_space : dict or list of Gene, default=None
        ``None`` builds the space from the component catalogue
        (:func:`search_space_from_catalogue`). A dict maps each parameter to
        a list of values, or to ``{value: {conditional_param: [values]}}``
        for values that have their own parameters.
    scoring : str, callable or None, default=None
        Supervised estimators: any scikit-learn scorer (default: the
        estimator's ``score``). Clusterers: a scorer name, or a callable
        ``f(fitted_estimator, X, y) -> float``; the default is the adjusted
        Rand index against ``y`` when ``y`` is given, else the silhouette.
    cv : int, cross-validation generator or iterable, default=10
        Folds of the fitness function (supervised estimators only;
        clusterers are scored on the whole (sub)sample).
    strategy : {"evolutionary", "exhaustive", "random"}, default="evolutionary"
        ``"exhaustive"`` evaluates every combination of components (with the
        component parameters at the base estimator's values), as used in the
        thesis to verify the evolutionary search on small spaces.
        ``"random"`` evaluates ``n_iter`` distinct random algorithms (random
        search, Bergstra & Bengio 2012). Both evaluate in batches of
        ``population_size`` on the same folds, so they can stop between
        batches; with a ``surrogate``, every algorithm is screened with the
        (first) surrogate and the best are re-checked on the full fitness.
    population_size : int, default=15
    n_generations : int, default=30
        Defaults of the first experiment of Jovanović et al. (2014).
    n_iter : int, default=None
        Number of algorithms of ``strategy="random"``; ``None`` means
        ``population_size * n_generations``.
    crossover_rate : float, default=0.35
        Probability that a pair of selected individuals is recombined by
        uniform crossover.
    mutation_rate : float, default=1/6
        Probability that each gene of an individual mutates.
    component_mutation_rate : float, default=0.5
        Probability that a mutation replaces the component (otherwise it
        re-draws one parameter of the current component).
    mutate_components, mutate_parameters : bool, default=True
        Allow component / parameter mutations.
    parameter_phase : float in [0, 1], default=0.0
        Fraction of the final generations in which only parameters mutate
        (the thesis' second experiment used 20 of 50 generations, 0.4), so
        tuned parameters are not discarded by component changes.
    elitism : int, default=1
        Number of best individuals copied unchanged to the next generation.
    selection : {"roulette", "tournament"}, default="roulette"
        Parent selection: fitness-proportionate (the thesis) or tournament
        selection, in which the best of ``tournament_size`` random
        individuals wins. Tournaments depend only on the ranking, so they
        keep the selection pressure when the fitness values are close.
    tournament_size : int, default=3
    offspring_factor : int, default=1
        Model-guided evolution. With ``f > 1`` every generation creates
        ``f`` times more children than it needs (by selection, crossover and
        mutation) and keeps those with the highest expected improvement
        under a random-forest model of the fitness of the algorithms
        evaluated so far (as in :class:`BayesianComponentSearchCV`); only
        they are evaluated. ``1`` is the plain genetic algorithm.
    surrogate_generations : float or list of float, default=0.0
        Fraction of the first generations evaluated with a surrogate (a
        cheaper approximation of the full fitness). A list gives one fraction
        per stage of ``surrogate`` (their sum must not exceed 1); the
        remaining generations use the full fitness.
    surrogate_size : float in (0, 1], default=0.3
        Size of the surrogate sample as a fraction of the data, when
        ``surrogate`` is None.
    surrogate : FitnessSurrogate, dict, list of them, or None, default=None
        The surrogate fitness. ``None`` is a random sample of
        ``surrogate_size`` with the folds of ``cv``. A
        :class:`FitnessSurrogate` (or a dict of its parameters) can also
        reduce the folds (``cv``) or use one hold-out split
        (``test_size``). A list is a schedule of stages, normally of growing
        fidelity, used one after another; ``surrogate_generations`` must
        then be a list of the same length. With ``strategy="exhaustive"``
        every combination is screened with the (first) surrogate.
    final_evaluation : int or "auto", default="auto"
        Number of best distinct algorithms of the last generation (ranked by
        the fitness used there) that are evaluated once more with the full
        fitness at the end; the best algorithm is chosen among full
        evaluations. ``"auto"`` is ``max(3, population_size // 3)`` when the
        last generation was evaluated with a surrogate and 0 otherwise.
    racing : {None, "friedman", "t-test"}, default=None
        Racing (F-Race, Birattari et al. 2002): the algorithms of a step are
        cross-validated fold by fold, and after ``racing_min_folds`` folds
        those significantly worse than the best one (level
        ``racing_alpha``) are dropped; their fitness is the mean over the
        folds they ran. ``"friedman"``: Friedman test with Conover's pairwise
        comparisons (Wilcoxon for two algorithms); ``"t-test"``: paired
        t-tests against the best. Already evaluated algorithms on the same
        folds, and the best one so far, take part without being run again.
        Supervised estimators only.
    racing_alpha : float in (0, 1), default=0.05
    racing_min_folds : int, default=3
        Folds every algorithm runs before the first test.
    ensemble_size : int, default=0
        With a value ``> 0``, after the search an ensemble is built by
        greedy forward selection with replacement (Caruana et al. 2004) from
        the 20 best algorithms: ``ensemble_size`` steps, each adding the
        algorithm that most improves the cross-validated score of the
        averaged predictions (class probabilities for classifiers). The
        ensemble (``ensemble_``) is used by ``predict``, ``predict_proba``
        and ``score``. Supervised estimators only.
    max_time : float, default=None
        Time budget in seconds, checked after every step; the running step
        is completed (and the final re-check is still done).
    callbacks : callable or list of callables, default=None
        Called as ``callback(search, entry)`` after every step, with ``entry``
        the new record of ``history_`` (it includes ``best_so_far``, the best
        full fitness so far, and ``n_evaluations``). A callback that returns
        ``True`` stops the search. See :class:`EarlyStopping`.
    resample_cv : bool, default=True
        Draw new cross-validation folds (and a new surrogate sample) in each
        generation, so an algorithm that was lucky on one split is not kept
        for that reason. See Notes for how this interacts with the cache.
    cache : bool, default=True
        Reuse fitness values instead of re-running algorithms.
    refit : bool, default=True
        Fit the best algorithm on all data as ``best_estimator_``.
    error_score : float or "raise", default=-inf
        Fitness of an algorithm whose fit fails.
    n_jobs : int, default=None
        Individuals of a generation evaluated in parallel (joblib).
    verbose : int, default=0
    random_state : int, RandomState instance or None, default=None

    Attributes
    ----------
    best_params_ : dict
        Parameters of the best algorithm.
    best_score_ : float
        Its fitness: the mean of all its full (non-surrogate) evaluations.
    best_estimator_ : estimator
        The best algorithm refitted on all data (if ``refit``).
    search_space_ : list of Gene
    history_ : list of dict
        Per generation (batch, for the exhaustive and random strategies):
        ``generation``, ``phase`` ("full" or the surrogate label),
        ``parameters_only``, ``population`` (parameter dicts), ``fitness``,
        ``best`` and ``mean`` of the generation, ``best_so_far`` and
        ``n_evaluations``.
    evaluations_ : list of dict
        Every run of the fitness function: the algorithm's parameters plus
        ``score``, ``generation``, ``level`` ("full" or the surrogate label),
        ``surrogate`` (True for surrogate evaluations), ``final`` (True for the final
        evaluation), ``n_samples``, ``n_folds`` and ``time`` (seconds).
        ``pandas.DataFrame(search.evaluations_)`` gives a log as in the thesis.
    n_evaluations_ : int
        Number of fitness function runs.
    n_full_evaluations_ : int
        Number of runs of the full (non-surrogate) fitness.
    n_cache_hits_ : int
        Number of fitness values served from the cache.
    surrogates_ : dict of str -> FitnessSurrogate
        The surrogate stages used, by label ("surrogate", or "surrogate1",
        "surrogate2", ... for a schedule).
    evaluation_time_ : dict of str -> float
        Total time of fitness evaluations per level, in seconds.
    search_time_ : float
        Wall-clock time of the search, in seconds.
    n_fold_fits_ : int
        Number of fits of an algorithm (one per fold, one per clusterer
        evaluation); racing lowers it.
    stop_reason_ : str or None
        ``"max_time"`` or ``"callback"`` if the search stopped early.
    ensemble_ : estimator
        The fitted ensemble (if ``ensemble_size > 0`` and ``refit``).
    ensemble_members_ : list of dict
        Parameters of the distinct algorithms in the ensemble.
    ensemble_weights_ : ndarray
        Their weights (how often each was selected, normalized).
    ensemble_score_ : float
        Cross-validated score of the ensemble's averaged predictions.

    Notes
    -----
    **Caching and re-drawn folds.** With ``resample_cv=False`` the folds
    never change, so every distinct algorithm is evaluated once per phase
    and later occurrences are cache hits (as in the thesis). With
    ``resample_cv=True`` (default) a cached value would freeze the score an
    algorithm obtained on one particular split, which is what re-drawing the
    folds is meant to prevent. Therefore the cache is keyed by generation
    (duplicates within a generation are evaluated once) and an algorithm met
    again in a later generation is evaluated on the new folds; its fitness
    is the *mean over all its evaluations*. Elites and other recurring
    algorithms thus accumulate repeated cross-validation, and a lucky
    estimate regresses towards the true score. Clusterers are evaluated
    without folds, so their full-data fitness is cached across generations.

    The best algorithm is the one with the highest mean full fitness over
    the whole search (surrogate fitness only decides selection in the
    surrogate phases). When the last generations use a surrogate,
    ``final_evaluation`` makes sure the choice is still made on the full
    fitness.

    **Surrogates.** A surrogate trades the precision of the fitness for its
    cost: with ``sample_size=0.3`` and ``cv=3`` an evaluation fits 3 models
    on 20 % of the data instead of 10 models on 90 %. A surrogate is useful
    when it ranks algorithms (nearly) as the full fitness does; check it
    with the ``level`` and ``score`` columns of ``evaluations_``.

    Examples
    --------
    >>> from sklearn.datasets import load_iris
    >>> from pywhibo import WhiBoTreeClassifier
    >>> from pywhibo.search import ComponentSearchCV
    >>> X, y = load_iris(return_X_y=True)
    >>> search = ComponentSearchCV(
    ...     WhiBoTreeClassifier(),
    ...     search_space={"split_evaluation": ["gini", "gain_ratio", "distance"],
    ...                   "pruning": {None: {}, "error_based": {"pruning_confidence": [0.1, 0.25]}}},
    ...     population_size=4, n_generations=3, cv=3, random_state=0).fit(X, y)
    >>> search.best_score_ > 0.9
    True
    """

    def __init__(
        self,
        estimator,
        search_space=None,
        scoring=None,
        cv=10,
        strategy="evolutionary",
        population_size=15,
        n_generations=30,
        n_iter=None,
        crossover_rate=0.35,
        mutation_rate=1 / 6,
        component_mutation_rate=0.5,
        mutate_components=True,
        mutate_parameters=True,
        parameter_phase=0.0,
        elitism=1,
        selection="roulette",
        tournament_size=3,
        offspring_factor=1,
        surrogate_generations=0.0,
        surrogate_size=0.3,
        surrogate=None,
        final_evaluation="auto",
        racing=None,
        racing_alpha=0.05,
        racing_min_folds=3,
        ensemble_size=0,
        max_time=None,
        callbacks=None,
        resample_cv=True,
        cache=True,
        refit=True,
        error_score=-np.inf,
        n_jobs=None,
        verbose=0,
        random_state=None,
    ):
        self.estimator = estimator
        self.search_space = search_space
        self.scoring = scoring
        self.cv = cv
        self.strategy = strategy
        self.population_size = population_size
        self.n_generations = n_generations
        self.n_iter = n_iter
        self.crossover_rate = crossover_rate
        self.mutation_rate = mutation_rate
        self.component_mutation_rate = component_mutation_rate
        self.mutate_components = mutate_components
        self.mutate_parameters = mutate_parameters
        self.parameter_phase = parameter_phase
        self.elitism = elitism
        self.selection = selection
        self.tournament_size = tournament_size
        self.offspring_factor = offspring_factor
        self.surrogate_generations = surrogate_generations
        self.surrogate_size = surrogate_size
        self.surrogate = surrogate
        self.final_evaluation = final_evaluation
        self.racing = racing
        self.racing_alpha = racing_alpha
        self.racing_min_folds = racing_min_folds
        self.ensemble_size = ensemble_size
        self.max_time = max_time
        self.callbacks = callbacks
        self.resample_cv = resample_cv
        self.cache = cache
        self.refit = refit
        self.error_score = error_score
        self.n_jobs = n_jobs
        self.verbose = verbose
        self.random_state = random_state

    # ------------------------------------------------------------------
    # Validation and space
    # ------------------------------------------------------------------

    def _check_params(self):
        def integer(name, value, low):
            if not isinstance(value, numbers.Integral) or isinstance(value, bool) or value < low:
                raise ValueError(f"{name} must be an integer >= {low}, got {value!r}.")

        def fraction(name, value, low_open=False):
            ok = (0.0 < value <= 1.0) if low_open else (0.0 <= value <= 1.0)
            if not ok:
                raise ValueError(f"{name} must be in {'(0, 1]' if low_open else '[0, 1]'}.")

        if self.strategy not in ("evolutionary", "exhaustive", "random"):
            raise ValueError("strategy must be 'evolutionary', 'exhaustive' or 'random'.")
        if self.n_iter is not None:
            integer("n_iter", self.n_iter, 1)
        if self.selection not in ("roulette", "tournament"):
            raise ValueError("selection must be 'roulette' or 'tournament'.")
        integer("tournament_size", self.tournament_size, 1)
        integer("offspring_factor", self.offspring_factor, 1)
        integer("population_size", self.population_size, 2)
        integer("n_generations", self.n_generations, 1)
        integer("elitism", self.elitism, 0)
        if self.elitism >= self.population_size:
            raise ValueError("elitism must be smaller than population_size.")
        for name in ("crossover_rate", "mutation_rate", "component_mutation_rate",
                     "parameter_phase"):
            fraction(name, getattr(self, name))
        self._check_common_params()

    _step_name = "generation"

    def _stages(self):
        """Surrogate stages as a list of (label, surrogate, fraction of generations)."""
        return self._surrogate_stages(self.surrogate_generations, "surrogate_generations",
                                      self.strategy == "evolutionary")

    def _n_final(self, last_level):
        return 0 if last_level == FULL else max(3, self.population_size // 3)

    def _search(self, X, y, rng, stages):
        if self.strategy == "exhaustive":
            self._fit_exhaustive(X, y, stages)
        elif self.strategy == "random":
            self._fit_random(X, y, rng, stages)
        else:
            self._fit_evolutionary(X, y, rng, stages)

    # ------------------------------------------------------------------
    # Operators
    # ------------------------------------------------------------------

    def _crossover(self, a, b, rng):
        mask = rng.random(len(a)) < 0.5
        child_a = tuple(x if m else y for x, y, m in zip(a, b, mask))
        child_b = tuple(y if m else x for x, y, m in zip(a, b, mask))
        return child_a, child_b

    def _mutate(self, chromosome, rng, parameters_only):
        genes = list(chromosome)
        for gi, gene in enumerate(self.search_space_):
            if rng.random() >= self.mutation_rate:
                continue
            a, values = genes[gi]
            if gene.kind == "parameter":
                can_component = False
                can_parameter = self.mutate_parameters and len(gene.alleles) > 1
            else:
                can_component = (self.mutate_components and not parameters_only
                                 and len(gene.alleles) > 1)
                tunable = [i for i, p in enumerate(gene.parameter_names(a))
                           if len(gene.conditional[a][p]) > 1]
                can_parameter = self.mutate_parameters and len(tunable) > 0
            if can_component and (not can_parameter
                                  or rng.random() < self.component_mutation_rate):
                others = [i for i in range(len(gene.alleles)) if i != a]
                genes[gi] = self._random_gene(gene, rng, int(rng.choice(others)))
            elif can_parameter:
                if gene.kind == "parameter":
                    others = [i for i in range(len(gene.alleles)) if i != a]
                    genes[gi] = (int(rng.choice(others)), values)
                else:
                    which = int(rng.choice(tunable))
                    p = gene.parameter_names(a)[which]
                    choices = [i for i in range(len(gene.conditional[a][p]))
                               if i != values[which]]
                    new_values = list(values)
                    new_values[which] = int(rng.choice(choices))
                    genes[gi] = (a, tuple(new_values))
        return tuple(genes)

    def _select(self, population, fitness, rng, n=None):
        """Elites and ``n`` (default: the rest of the population) selected parents."""
        n_rest = self.population_size - self.elitism if n is None else n
        order = np.argsort(-np.nan_to_num(fitness, nan=-np.inf), kind="stable")
        elites = [population[i] for i in order[: self.elitism]]
        if self.selection == "tournament":
            f = np.nan_to_num(np.asarray(fitness, dtype=float), nan=-np.inf)
            entrants = rng.integers(len(population), size=(n_rest, self.tournament_size))
            chosen = entrants[np.arange(n_rest), np.argmax(f[entrants], axis=1)]
            return elites, [population[i] for i in chosen]
        f = np.where(np.isfinite(fitness), fitness, np.nan)
        if np.all(np.isnan(f)):
            weights = np.ones(len(population))
        else:
            low, high = np.nanmin(f), np.nanmax(f)
            weights = np.where(np.isnan(f), 0.0, f - low + 0.01 * (high - low) + 1e-12)
        weights = weights / weights.sum()
        chosen = rng.choice(len(population), size=n_rest, replace=True, p=weights)
        return elites, [population[i] for i in chosen]

    def _screen(self, children, n, level, rng):
        """The ``n`` children with the highest expected improvement (distinct if possible).

        The random-forest model is fitted on the algorithms evaluated at
        ``level`` so far; without at least two of them the first ``n``
        children are kept.
        """
        evaluator = self._evaluator
        chroms = evaluator.candidates(level)
        scores = np.array([evaluator.mean_score(c, level) for c in chroms], dtype=float)
        if len(chroms) < 2 or not np.isfinite(scores).any():
            return children[:n]
        model = FitnessModel("random_forest", random_state=int(rng.integers(2**31 - 1)))
        model.fit(self._encoder.transform(chroms), scores)
        mu, sigma = model.predict(self._encoder.transform(children))
        order = np.argsort(-acquisition(mu, sigma, model.best_, "ei"), kind="stable")
        chosen, seen, used = [], set(), set()
        for i in order:
            if children[i] not in seen:
                chosen.append(children[i])
                seen.add(children[i])
                used.add(i)
            if len(chosen) == n:
                return chosen
        chosen.extend(children[i] for i in order if i not in used)
        return chosen[:n]

    def _record(self, generation, phase, parameters_only, population, fitness):
        finite = fitness[np.isfinite(fitness)]
        entry = {
            "generation": generation,
            "phase": phase,
            "parameters_only": parameters_only,
            "population": [self._decode(c) for c in population],
            "fitness": fitness.tolist(),
            "best": float(np.max(finite)) if len(finite) else float("nan"),
            "mean": float(np.mean(finite)) if len(finite) else float("nan"),
            **self._progress(),
        }
        self.history_.append(entry)
        if self.verbose:
            print(f"[ComponentSearchCV] generation {generation:3d} ({phase}): "
                  f"best={entry['best']:.4f} mean={entry['mean']:.4f} "
                  f"evaluations={self._evaluator.n_evaluations} "
                  f"cache hits={self._evaluator.n_cache_hits}")
        self._notify(entry)

    def _fit_evolutionary(self, X, y, rng, stages):
        n_gen = self.n_generations
        levels = self._levels(n_gen, stages)
        n_param_only = int(round(self.parameter_phase * n_gen))
        n_rest = self.population_size - self.elitism
        guided = self.offspring_factor > 1
        if guided:
            self._encoder = ChromosomeEncoder(self.search_space_)
        population = [self._random_chromosome(rng) for _ in range(self.population_size)]
        try:
            for g in range(n_gen):
                parameters_only = g >= n_gen - n_param_only
                fitness = self._fitness(population, X, y, g, levels[g])
                self._record(g, levels[g], parameters_only, population, fitness)
                if g == n_gen - 1 or self._stop_reason:
                    self._final_evaluation(X, y, levels[g], g + 1)
                    break
                elites, rest = self._select(population, fitness, rng,
                                            n=n_rest * self.offspring_factor if guided else None)
                order = rng.permutation(len(rest))
                for i in range(0, len(order) - 1, 2):
                    if rng.random() < self.crossover_rate:
                        a, b = order[i], order[i + 1]
                        rest[a], rest[b] = self._crossover(rest[a], rest[b], rng)
                next_parameters_only = (g + 1) >= n_gen - n_param_only
                rest = [self._mutate(c, rng, next_parameters_only) for c in rest]
                if guided:
                    rest = self._screen(rest, n_rest, levels[g], rng)
                population = elites + rest
        finally:
            self.__dict__.pop("_encoder", None)

    def _evaluate_in_batches(self, population, X, y, stages):
        """Evaluate ``population`` in batches on the same folds, then the final re-check.

        With a surrogate every algorithm is screened with the (first) one
        and the best ``final_evaluation`` ones are checked on the full fitness.
        """
        level = stages[0][0] if stages and self.surrogate is not None else FULL
        size = self.population_size
        batches = [population[i:i + size] for i in range(0, len(population), size)] or [[]]
        for i, batch in enumerate(batches):
            fitness = self._fitness(batch, X, y, i, level, folds_step=0)
            self._record(i, level, False, batch, fitness)
            if self._stop_reason:
                break
        self._final_evaluation(X, y, level, len(batches))

    def _fit_exhaustive(self, X, y, stages):
        component_genes = [i for i, g in enumerate(self.search_space_) if g.kind == "component"]
        base = self.estimator.get_params(deep=False)
        population = []
        for combo in itertools.product(
            *[range(len(self.search_space_[i].alleles)) for i in component_genes]
        ):
            chrom = []
            choice = dict(zip(component_genes, combo))
            for gi, gene in enumerate(self.search_space_):
                if gi in choice:
                    chrom.append((choice[gi], None))
                else:  # parameter genes keep the base estimator's value when possible
                    value = base.get(gene.name)
                    a = next((i for i, v in enumerate(gene.alleles) if v == value), 0)
                    chrom.append((a, ()))
            population.append(tuple(chrom))
        self._evaluate_in_batches(population, X, y, stages)

    def _fit_random(self, X, y, rng, stages):
        n = self.n_iter if self.n_iter is not None else self.population_size * self.n_generations
        population, tries = [], 0
        seen = set()
        while len(population) < n and tries < 20 * n + 100:
            tries += 1
            chrom = self._random_chromosome(rng)
            if chrom not in seen:
                seen.add(chrom)
                population.append(chrom)
        self._evaluate_in_batches(population, X, y, stages)


# ---------------------------------------------------------------------------
# Bayesian optimization
# ---------------------------------------------------------------------------


class _TimeModel:
    """Regression model of the log run time (mean prediction only)."""

    def __init__(self, model, random_state):
        self.model = model
        self.random_state = random_state

    def fit(self, X, log_time):
        self._model = FitnessModel(self.model, self.random_state).fit(X, log_time)
        self.mean_, self.scale_ = self._model.mean_, self._model.scale_
        return self

    def predict(self, X):
        return self._model.predict(X)[0]


class BayesianComponentSearchCV(_BaseComponentSearch):
    """Bayesian optimization search for the best component-based algorithm.

    An alternative to the evolutionary search of :class:`ComponentSearchCV`
    over the same search space (one gene per sub-problem: a component with
    its own parameters). It follows sequential model-based optimization as in
    SMAC (Hutter et al. 2011):

    1. evaluate an initial design of random algorithms, balanced so that
       every component of a gene appears about equally often;
    2. fit a probabilistic regression model of the fitness on the evaluated
       algorithms (by default a random forest over a numeric encoding of the
       chromosome, whose trees' spread gives the uncertainty; categorical
       components and conditional parameters are handled natively);
    3. choose the next algorithm(s) by maximizing an acquisition function
       (expected improvement by default) over random algorithms and a local
       search over one-gene neighbours of the best ones;
    4. evaluate them, add them to the data and repeat until ``n_iter``
       evaluations are used.

    Fitness evaluation (cross-validation, cache, re-drawn folds, surrogate
    fitness) is shared with :class:`ComponentSearchCV` through
    :class:`FitnessEvaluator`.

    Parameters
    ----------
    estimator : estimator
        Base estimator, e.g. :class:`~pywhibo.WhiBoTreeClassifier`.
    search_space : dict or list of Gene, default=None
        As in :class:`ComponentSearchCV`.
    scoring : str, callable or None, default=None
        As in :class:`ComponentSearchCV`.
    cv : int, cross-validation generator or iterable, default=10
        Folds of the full fitness.
    n_iter : int, default=50
        Budget: number of fitness evaluations, including the initial design
        (and, with a surrogate schedule, the warm start of each stage), but
        not the ``final_evaluation`` re-checks.
    n_initial_points : int, default=10
        Size of the initial random design.
    model : {"random_forest", "extra_trees", "gaussian_process"} or regressor, \
default="random_forest"
        Regression model of the fitness. A scikit-learn regressor gives its
        uncertainty by the spread of ``estimators_`` (tree ensembles) or by
        ``predict(X, return_std=True)``.
    acquisition : {"ei", "pi", "ucb", "ei_per_second"}, default="ei"
        Expected improvement, probability of improvement, upper confidence
        bound, or expected improvement per second of evaluation time (Snoek
        et al. 2012): a second model predicts the log run time of an
        algorithm, and EI is divided by the predicted time, so very slow
        algorithms are only tried when their expected gain is large.
    xi : float, default=0.01
        Exploration margin of ``"ei"`` / ``"pi"``, in units of the standard
        deviation of the observed fitness.
    kappa : float, default=1.96
        Exploration weight of ``"ucb"``.
    n_candidates : int, default=500
        Random algorithms scored by the acquisition function per proposal.
    n_local_search : int, default=10
        Starting points of the local search (half the best evaluated
        algorithms, half the best random candidates); 0 disables it.
    batch_size : int, default=1
        Algorithms proposed per step (chosen with the "constant liar"
        heuristic), evaluated in parallel with ``n_jobs``.
    surrogate_iterations : float or list of float, default=0.0
        Fraction of the budget ``n_iter`` evaluated with a surrogate fitness
        (one fraction per stage for a schedule); the rest uses the full
        fitness. The model is fitted on one fitness level at a time: each
        new stage starts by re-evaluating the best ``n_initial_points``
        algorithms of the previous stage.
    surrogate_size : float in (0, 1], default=0.3
        Sample fraction of the default surrogate (``surrogate=None``).
    surrogate : FitnessSurrogate, dict, list of them, or None, default=None
        As in :class:`ComponentSearchCV`.
    final_evaluation : int or "auto", default="auto"
        Number of best algorithms re-evaluated with the full fitness at the
        end; the best algorithm is then chosen among them by the mean of all
        their full evaluations. This guards against an algorithm that won
        because of a lucky cross-validation split. ``"auto"`` is
        ``max(3, n_iter // 20)`` when the last stage used a surrogate or the
        folds are re-drawn (``resample_cv``), else 0.
    racing : {None, "friedman", "t-test"}, default=None
        Racing (F-Race, Birattari et al. 2002): the algorithms of a step are
        cross-validated fold by fold, and after ``racing_min_folds`` folds
        those significantly worse than the best one (level
        ``racing_alpha``) are dropped; their fitness is the mean over the
        folds they ran. ``"friedman"``: Friedman test with Conover's pairwise
        comparisons (Wilcoxon for two algorithms); ``"t-test"``: paired
        t-tests against the best. Already evaluated algorithms on the same
        folds, and the best one so far, take part without being run again.
        Supervised estimators only.
    racing_alpha : float in (0, 1), default=0.05
    racing_min_folds : int, default=3
        Folds every algorithm runs before the first test.
    ensemble_size : int, default=0
        With a value ``> 0``, after the search an ensemble is built by
        greedy forward selection with replacement (Caruana et al. 2004) from
        the 20 best algorithms: ``ensemble_size`` steps, each adding the
        algorithm that most improves the cross-validated score of the
        averaged predictions (class probabilities for classifiers). The
        ensemble (``ensemble_``) is used by ``predict``, ``predict_proba``
        and ``score``. Supervised estimators only.
    max_time : float, default=None
        Time budget in seconds, checked after every step; the running step
        is completed (and the final re-check is still done).
    callbacks : callable or list of callables, default=None
        Called as ``callback(search, entry)`` after every step, with ``entry``
        the new record of ``history_`` (it includes ``best_so_far``, the best
        full fitness so far, and ``n_evaluations``). A callback that returns
        ``True`` stops the search. See :class:`EarlyStopping`.
    resample_cv : bool, default=True
        Draw new cross-validation folds in each step.
    cache, refit, error_score, n_jobs, verbose, random_state
        As in :class:`ComponentSearchCV`.

    Attributes
    ----------
    best_params_, best_score_, best_estimator_, search_space_, evaluations_, \
n_evaluations_, n_full_evaluations_, n_cache_hits_, surrogates_, \
evaluation_time_, search_time_, n_fold_fits_, stop_reason_, ensemble_, \
ensemble_members_, ensemble_weights_, ensemble_score_
        As in :class:`ComponentSearchCV`; the steps are called ``iteration``
        in ``evaluations_``.
    history_ : list of dict
        Per step: ``iteration``, ``phase`` ("initial", "model", "warm_start"
        or "random"), ``level`` (fitness level), ``population`` (parameter
        dicts of the evaluated algorithms), ``fitness``, ``acquisition``
        (``None`` outside model steps), ``best`` (best fitness so far at the
        level), ``mean``, ``n_evaluations`` (evaluations used so far) and
        ``best_so_far`` (best full fitness so far).

    See Also
    --------
    ComponentSearchCV : evolutionary search over the same space.
    MultiFidelityComponentSearchCV : successive halving, Hyperband and BOHB.

    References
    ----------
    Hutter F., Hoos H. H., Leyton-Brown K. (2011). Sequential model-based
    optimization for general algorithm configuration. LION 5, 507-523.

    Snoek J., Larochelle H., Adams R. P. (2012). Practical Bayesian
    optimization of machine learning algorithms. NeurIPS 25.

    Examples
    --------
    >>> from sklearn.datasets import load_iris
    >>> from pywhibo import WhiBoTreeClassifier
    >>> from pywhibo.search import BayesianComponentSearchCV
    >>> X, y = load_iris(return_X_y=True)
    >>> search = BayesianComponentSearchCV(
    ...     WhiBoTreeClassifier(),
    ...     search_space={"split_evaluation": ["gini", "gain_ratio", "distance"],
    ...                   "pruning": {None: {}, "error_based": {"pruning_confidence": [0.1, 0.25]}}},
    ...     n_iter=8, n_initial_points=4, cv=3, random_state=0).fit(X, y)
    >>> search.best_score_ > 0.9
    True
    """

    _step_name = "iteration"

    def __init__(
        self,
        estimator,
        search_space=None,
        scoring=None,
        cv=10,
        n_iter=50,
        n_initial_points=10,
        model="random_forest",
        acquisition="ei",
        xi=0.01,
        kappa=1.96,
        n_candidates=500,
        n_local_search=10,
        batch_size=1,
        surrogate_iterations=0.0,
        surrogate_size=0.3,
        surrogate=None,
        final_evaluation="auto",
        racing=None,
        racing_alpha=0.05,
        racing_min_folds=3,
        ensemble_size=0,
        max_time=None,
        callbacks=None,
        resample_cv=True,
        cache=True,
        refit=True,
        error_score=-np.inf,
        n_jobs=None,
        verbose=0,
        random_state=None,
    ):
        self.estimator = estimator
        self.search_space = search_space
        self.scoring = scoring
        self.cv = cv
        self.n_iter = n_iter
        self.n_initial_points = n_initial_points
        self.model = model
        self.acquisition = acquisition
        self.xi = xi
        self.kappa = kappa
        self.n_candidates = n_candidates
        self.n_local_search = n_local_search
        self.batch_size = batch_size
        self.surrogate_iterations = surrogate_iterations
        self.surrogate_size = surrogate_size
        self.surrogate = surrogate
        self.final_evaluation = final_evaluation
        self.racing = racing
        self.racing_alpha = racing_alpha
        self.racing_min_folds = racing_min_folds
        self.ensemble_size = ensemble_size
        self.max_time = max_time
        self.callbacks = callbacks
        self.resample_cv = resample_cv
        self.cache = cache
        self.refit = refit
        self.error_score = error_score
        self.n_jobs = n_jobs
        self.verbose = verbose
        self.random_state = random_state

    # ------------------------------------------------------------------
    # Validation
    # ------------------------------------------------------------------

    def _check_params(self):
        def integer(name, low):
            value = getattr(self, name)
            if not isinstance(value, numbers.Integral) or isinstance(value, bool) or value < low:
                raise ValueError(f"{name} must be an integer >= {low}, got {value!r}.")

        integer("n_iter", 1)
        integer("n_initial_points", 1)
        integer("n_candidates", 1)
        integer("n_local_search", 0)
        integer("batch_size", 1)
        if self.acquisition not in ("ei", "pi", "ucb", "ei_per_second"):
            raise ValueError("acquisition must be 'ei', 'pi', 'ucb' or 'ei_per_second'.")
        if isinstance(self.model, str) and self.model not in (
            "random_forest", "extra_trees", "gaussian_process"
        ):
            raise ValueError("model must be 'random_forest', 'extra_trees', "
                             "'gaussian_process' or a regressor.")
        for name in ("xi", "kappa"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, numbers.Real) or value < 0:
                raise ValueError(f"{name} must be a number >= 0.")
        self._check_common_params()

    def _stages(self):
        return self._surrogate_stages(self.surrogate_iterations, "surrogate_iterations", True)

    def _n_final(self, last_level):
        if last_level != FULL or (self.resample_cv and not self._clusterer):
            return max(3, self.n_iter // 20)
        return 0

    def _choose_best(self, evaluator):
        if self._final_top:  # the best of the re-checked algorithms
            cands = self._final_top
            means = np.nan_to_num([evaluator.mean_score(c, FULL) for c in cands], nan=-np.inf)
            counts = [evaluator.n_scores(c, FULL) for c in cands]
            i = max(range(len(cands)), key=lambda i: (means[i], counts[i], -i))
            return cands[i], float(evaluator.mean_score(cands[i], FULL))
        return super()._choose_best(evaluator)

    # ------------------------------------------------------------------
    # Search
    # ------------------------------------------------------------------

    def _space_size(self):
        return int(np.prod([float(g.size) for g in self.search_space_]))

    def _initial_design(self, n, rng):
        """``n`` distinct random chromosomes, each gene's alleles balanced."""
        genes = self.search_space_
        n = min(n, self._space_size())
        orders = [rng.permutation(np.resize(rng.permutation(len(g.alleles)), n))
                  for g in genes]
        design = []
        for i in range(n):
            chrom = tuple(self._random_gene(g, rng, int(orders[gi][i]))
                          for gi, g in enumerate(genes))
            design.append(chrom)
        design = list(dict.fromkeys(design))
        tries = 0
        while len(design) < n and tries < 100 * n:
            design = list(dict.fromkeys(design + [self._random_chromosome(rng)]))
            tries += 1
        return design

    def _random_unseen(self, rng, seen, n):
        out, tries = [], 0
        while len(out) < n and tries < 20 * n + 100:
            c = self._random_chromosome(rng)
            if c not in seen and c not in out:
                out.append(c)
            tries += 1
        return out

    def _maximize(self, model, rng, seen, time_model=None):
        """Unseen chromosome with the highest acquisition value (and that value)."""
        per_second = self.acquisition == "ei_per_second"

        def score(chroms):
            X = self._encoder.transform(chroms)
            mu, sigma = model.predict(X)
            value = acquisition(mu, sigma, model.best_, "ei" if per_second else self.acquisition,
                                self.xi, self.kappa)
            if per_second:  # time_model predicts the log of the run time
                log_time = time_model.predict(X) * time_model.scale_ + time_model.mean_
                value = value / np.exp(log_time)
            return value

        pool = list(dict.fromkeys(self._random_chromosome(rng) for _ in range(self.n_candidates)))
        values = dict(zip(pool, score(pool)))
        n_start = self.n_local_search
        if n_start:
            evaluated = self._observed_order
            by_value = sorted(pool, key=lambda c: -values[c])
            starts = list(dict.fromkeys(evaluated[: (n_start + 1) // 2]
                                        + by_value[: n_start // 2]))
            current = {}
            for s in starts:
                current[s] = values[s] if s in values else -np.inf
            for _ in range(50):  # steps of the local searches, run together
                moves = {s: neighbours(s, self.search_space_, rng) for s in current}
                new = list(dict.fromkeys(c for nb in moves.values() for c in nb
                                         if c not in values))
                if new:
                    values.update(zip(new, score(new)))
                nxt = {}
                for s, value in current.items():
                    best = max(moves[s], key=lambda c: values[c], default=None)
                    if best is not None and values[best] > value:
                        nxt[best] = max(values[best], nxt.get(best, -np.inf))
                if not nxt:
                    break
                current = nxt
        ranked = sorted((c for c in values if c not in seen), key=lambda c: -values[c])
        if not ranked:
            return None, None
        return ranked[0], float(values[ranked[0]])

    def _propose(self, q, level, rng):
        """Up to ``q`` new chromosomes for ``level`` (constant liar for q > 1)."""
        evaluator = self._evaluator
        chroms = evaluator.candidates(level)
        scores = np.array([evaluator.mean_score(c, level) for c in chroms], dtype=float)
        seen = set(chroms)
        finite = scores[np.isfinite(scores)]
        if len(finite) == 0:  # nothing to learn from yet
            return self._random_unseen(rng, seen, q), None
        lie = float(finite.mean())
        self._observed_order = [chroms[i] for i in np.argsort(-np.nan_to_num(
            scores, nan=-np.inf), kind="stable")]
        chosen, values = [], []
        X_obs = self._encoder.transform(chroms)
        y_obs = list(scores)
        time_model = None
        if self.acquisition == "ei_per_second":
            times = [max(evaluator.mean_time(c, level), 1e-3) for c in chroms]
            time_model = _TimeModel(self.model, int(rng.integers(2**31 - 1))).fit(
                X_obs, np.log(times))
        for _ in range(q):
            model = FitnessModel(self.model, random_state=int(rng.integers(2**31 - 1)))
            Xq = X_obs if not chosen else np.vstack([X_obs, self._encoder.transform(chosen)])
            model.fit(Xq, y_obs + [lie] * len(chosen))
            cand, value = self._maximize(model, rng, seen | set(chosen), time_model)
            if cand is None:
                break
            chosen.append(cand)
            values.append(value)
        return chosen, values

    def _record(self, step, phase, level, population, fitness, acq, n_used, **extra):
        evaluator = self._evaluator
        finite = fitness[np.isfinite(fitness)]
        best_so_far = evaluator.best(level)[1]
        entry = {
            "iteration": step,
            "phase": phase,
            "level": level,
            **extra,
            "population": [self._decode(c) for c in population],
            "fitness": fitness.tolist(),
            "acquisition": acq,
            "best": best_so_far,
            "mean": float(np.mean(finite)) if len(finite) else float("nan"),
            "n_evaluations": n_used,
            "best_so_far": self._progress()["best_so_far"],
        }
        self.history_.append(entry)
        if self.verbose:
            print(f"[{type(self).__name__}] iteration {step:3d} ({phase}, {level}): "
                  f"best={best_so_far:.4f} evaluations={n_used}")
        self._notify(entry)

    def _search(self, X, y, rng, stages):
        self._encoder = ChromosomeEncoder(self.search_space_)
        levels = self._levels(self.n_iter, stages)
        used, step, previous = 0, 0, None
        try:
            while used < self.n_iter and not self._stop_reason:
                level = levels[used]
                end = next((i for i in range(used, self.n_iter) if levels[i] != level),
                           self.n_iter)
                if level != previous:
                    n = min(self.n_initial_points, end - used)
                    if previous is None:
                        batch, phase = self._initial_design(n, rng), "initial"
                    else:
                        batch, phase = self._evaluator.ranking(previous)[:n], "warm_start"
                    acq = None
                    previous = level
                else:
                    batch, acq = self._propose(min(self.batch_size, end - used), level, rng)
                    phase = "model" if acq is not None else "random"
                if not batch:  # the whole space has been evaluated
                    break
                fitness = self._fitness(batch, X, y, step, level)
                used += len(batch)
                self._record(step, phase, level, batch, fitness, acq, used)
                step += 1
            self._final_evaluation(X, y, previous, step)
        finally:
            del self._encoder
            self.__dict__.pop("_observed_order", None)


# ---------------------------------------------------------------------------
# Multi-fidelity search: successive halving, Hyperband, BOHB
# ---------------------------------------------------------------------------


class MultiFidelityComponentSearchCV(BayesianComponentSearchCV):
    """Successive halving, Hyperband or BOHB over component-based algorithms.

    (Subclassing :class:`BayesianComponentSearchCV` only shares its model
    code; the search itself is a different one.)

    Most algorithms in a component space are clearly worse than the best
    ones, and that already shows on a small sample of the data. A
    multi-fidelity search scores many algorithms on small samples and spends
    the full fitness only on the survivors:

    * ``method="halving"``: successive halving (Jamieson & Talwalkar 2016).
      ``n_iter`` algorithms are scored on a sample of ``min_resource`` of the
      data; the best ``1/eta`` of them move on to a sample ``eta`` times
      larger, until the survivors are scored on the full data.
    * ``method="hyperband"``: Hyperband (Li et al. 2018). Successive halving
      assumes that the ranking on a small sample predicts the one on the
      full data; Hyperband hedges with brackets that start at every sample
      size, from ``min_resource`` (many algorithms) to the full data (few
      algorithms, no halving). The brackets are repeated until ``n_iter``
      algorithms have been sampled.
    * ``method="bohb"``: BOHB, Bayesian optimization with Hyperband (Falkner,
      Klein & Hutter 2018). The brackets of Hyperband, but their algorithms
      are proposed by a ``model`` of the fitness, with the acquisition of
      :class:`BayesianComponentSearchCV`. The model learns from the largest
      sample on which at least ``n_initial_points`` algorithms have been
      scored, and a fraction ``random_fraction`` of every bracket stays
      random. (BOHB itself uses a tree-structured Parzen estimator; here a
      random forest or any other model of
      :class:`BayesianComponentSearchCV` is used.)

    In successive halving and Hyperband the algorithms are random, with
    every component of a sub-problem about equally often.

    BOHB differs from :class:`BayesianComponentSearchCV`, which is Bayesian
    optimization on a single fitness (the full one, or a schedule of
    surrogates): BOHB scores most proposals on small samples only.

    The samples are surrogate fitness levels of the shared
    :class:`FitnessEvaluator` (labelled ``"r=<fraction>"``), so caching,
    re-drawn folds, racing and the final re-check work as in the other
    searches.

    Parameters
    ----------
    estimator, search_space, scoring, cv
        As in :class:`ComponentSearchCV`.
    method : {"halving", "hyperband", "bohb"}, default="hyperband"
    n_iter : int, default=100
        Budget: number of sampled algorithms (most of them are only scored
        on a small sample).
    eta : float > 1, default=3
        Reduction factor: one in ``eta`` algorithms survives each round, on
        an ``eta`` times larger sample.
    min_resource : float in (0, 1], default=None
        Smallest sample as a fraction of the data; ``None`` means
        ``eta ** -3`` (three rounds before the full data). Samples are never
        smaller than the number of folds times the number of classes.
    model : {"random_forest", "extra_trees", "gaussian_process"} or \
regressor, default="random_forest"
        Model of the fitness of ``method="bohb"`` (ignored otherwise).
    n_initial_points : int, default=10
        BOHB: algorithms that must have been scored on a sample before the
        model is used for it.
    random_fraction : float in [0, 1], default=1/3
        BOHB: share of random algorithms in every bracket.
    acquisition, xi, kappa, n_candidates, n_local_search
        BOHB: as in :class:`BayesianComponentSearchCV`.
    final_evaluation : int or "auto", default="auto"
        Number of best algorithms re-evaluated with the full fitness at the
        end (the winner is chosen among them). ``"auto"`` is 3 when the
        folds are re-drawn (``resample_cv``) or the search stopped before
        the full data, else 0.
    racing : {None, "friedman", "t-test"}, default=None
        Racing (F-Race, Birattari et al. 2002): the algorithms of a step are
        cross-validated fold by fold, and after ``racing_min_folds`` folds
        those significantly worse than the best one (level
        ``racing_alpha``) are dropped; their fitness is the mean over the
        folds they ran. ``"friedman"``: Friedman test with Conover's pairwise
        comparisons (Wilcoxon for two algorithms); ``"t-test"``: paired
        t-tests against the best. Already evaluated algorithms on the same
        folds, and the best one so far, take part without being run again.
        Supervised estimators only.
    racing_alpha : float in (0, 1), default=0.05
    racing_min_folds : int, default=3
        Folds every algorithm runs before the first test.
    ensemble_size : int, default=0
        With a value ``> 0``, after the search an ensemble is built by
        greedy forward selection with replacement (Caruana et al. 2004) from
        the 20 best algorithms: ``ensemble_size`` steps, each adding the
        algorithm that most improves the cross-validated score of the
        averaged predictions (class probabilities for classifiers). The
        ensemble (``ensemble_``) is used by ``predict``, ``predict_proba``
        and ``score``. Supervised estimators only.
    max_time : float, default=None
        Time budget in seconds, checked after every step; the running step
        is completed (and the final re-check is still done).
    callbacks : callable or list of callables, default=None
        Called as ``callback(search, entry)`` after every step, with ``entry``
        the new record of ``history_`` (it includes ``best_so_far``, the best
        full fitness so far, and ``n_evaluations``). A callback that returns
        ``True`` stops the search. See :class:`EarlyStopping`.
    resample_cv, cache, refit, error_score, n_jobs, verbose, random_state
        As in :class:`ComponentSearchCV`.

    Attributes
    ----------
    best_params_, best_score_, best_estimator_, search_space_, evaluations_, \
n_evaluations_, n_full_evaluations_, n_cache_hits_, surrogates_, \
evaluation_time_, search_time_, n_fold_fits_, stop_reason_, ensemble_, \
ensemble_members_, ensemble_weights_, ensemble_score_
        As in :class:`ComponentSearchCV`; ``surrogates_`` holds the samples,
        and the steps (rounds) are called ``iteration``.
    history_ : list of dict
        Per round: ``iteration``, ``phase`` (the ``method``), ``level``,
        ``bracket`` (rounds of halving of the bracket), ``resource``
        (fraction of the data), ``population``, ``fitness``, ``acquisition``
        (``None``), ``best`` (best fitness so far at the level), ``mean``,
        ``n_evaluations`` and ``best_so_far``.

    See Also
    --------
    BayesianComponentSearchCV, ComponentSearchCV

    References
    ----------
    Jamieson K., Talwalkar A. (2016). Non-stochastic best arm identification
    and hyperparameter optimization. AISTATS, PMLR 51:240-248.

    Li L., Jamieson K., DeSalvo G., Rostamizadeh A., Talwalkar A. (2018).
    Hyperband: a novel bandit-based approach to hyperparameter optimization.
    Journal of Machine Learning Research 18(185):1-52.

    Falkner S., Klein A., Hutter F. (2018). BOHB: robust and efficient
    hyperparameter optimization at scale. ICML, PMLR 80:1437-1446.

    Examples
    --------
    >>> from sklearn.datasets import load_breast_cancer
    >>> from pywhibo import WhiBoTreeClassifier
    >>> from pywhibo.search import MultiFidelityComponentSearchCV
    >>> X, y = load_breast_cancer(return_X_y=True)
    >>> search = MultiFidelityComponentSearchCV(
    ...     WhiBoTreeClassifier(), method="halving", n_iter=9, min_resource=1 / 9,
    ...     cv=3, random_state=0).fit(X, y)
    >>> search.best_score_ > 0.85
    True
    """

    def __init__(
        self,
        estimator,
        search_space=None,
        scoring=None,
        cv=10,
        method="hyperband",
        n_iter=100,
        eta=3,
        min_resource=None,
        model="random_forest",
        n_initial_points=10,
        random_fraction=1 / 3,
        acquisition="ei",
        xi=0.01,
        kappa=1.96,
        n_candidates=500,
        n_local_search=10,
        final_evaluation="auto",
        racing=None,
        racing_alpha=0.05,
        racing_min_folds=3,
        ensemble_size=0,
        max_time=None,
        callbacks=None,
        resample_cv=True,
        cache=True,
        refit=True,
        error_score=-np.inf,
        n_jobs=None,
        verbose=0,
        random_state=None,
    ):
        self.estimator = estimator
        self.search_space = search_space
        self.scoring = scoring
        self.cv = cv
        self.method = method
        self.n_iter = n_iter
        self.eta = eta
        self.min_resource = min_resource
        self.model = model
        self.n_initial_points = n_initial_points
        self.random_fraction = random_fraction
        self.acquisition = acquisition
        self.xi = xi
        self.kappa = kappa
        self.n_candidates = n_candidates
        self.n_local_search = n_local_search
        self.final_evaluation = final_evaluation
        self.racing = racing
        self.racing_alpha = racing_alpha
        self.racing_min_folds = racing_min_folds
        self.ensemble_size = ensemble_size
        self.max_time = max_time
        self.callbacks = callbacks
        self.resample_cv = resample_cv
        self.cache = cache
        self.refit = refit
        self.error_score = error_score
        self.n_jobs = n_jobs
        self.verbose = verbose
        self.random_state = random_state

    def _check_params(self):
        def integer(name, low):
            value = getattr(self, name)
            if not isinstance(value, numbers.Integral) or isinstance(value, bool) or value < low:
                raise ValueError(f"{name} must be an integer >= {low}, got {value!r}.")

        def real(value):
            return isinstance(value, numbers.Real) and not isinstance(value, bool)

        if self.method not in ("halving", "hyperband", "bohb"):
            raise ValueError("method must be 'halving', 'hyperband' or 'bohb'.")
        integer("n_iter", 1)
        integer("n_initial_points", 1)
        integer("n_candidates", 1)
        integer("n_local_search", 0)
        if not real(self.eta) or not self.eta > 1:
            raise ValueError(f"eta must be a number > 1, got {self.eta!r}.")
        mr = self.min_resource
        if mr is not None and (not real(mr) or not 0 < mr <= 1):
            raise ValueError("min_resource must be None or a number in (0, 1].")
        if not real(self.random_fraction) or not 0 <= self.random_fraction <= 1:
            raise ValueError("random_fraction must be in [0, 1].")
        if self.acquisition not in ("ei", "pi", "ucb", "ei_per_second"):
            raise ValueError("acquisition must be 'ei', 'pi', 'ucb' or 'ei_per_second'.")
        if isinstance(self.model, str) and self.model not in (
            "random_forest", "extra_trees", "gaussian_process"
        ):
            raise ValueError("model must be 'random_forest', 'extra_trees', "
                             "'gaussian_process' or a regressor.")
        for name in ("xi", "kappa"):
            value = getattr(self, name)
            if not real(value) or value < 0:
                raise ValueError(f"{name} must be a number >= 0.")
        self._check_common_params()

    # ------------------------------------------------------------------
    # Samples (fidelity levels)
    # ------------------------------------------------------------------

    def _s_max(self):
        """Rounds of halving from the smallest sample to the full data."""
        min_resource = self.min_resource if self.min_resource is not None else self.eta ** -3
        return int(np.floor(np.log(1.0 / min_resource) / np.log(self.eta) + 1e-9))

    @staticmethod
    def _label(resource):
        return f"r={resource:.4g}"

    def _stages(self):
        out = []
        for k in range(1, self._s_max() + 1):
            resource = float(self.eta ** -k)
            label = self._label(resource)
            out.append((label, FitnessSurrogate(sample_size=resource, name=label), 0.0))
        return out

    def _resource_of(self, level):
        return 1.0 if level == FULL else float(self.surrogates_[level].sample_size)

    def _n_final(self, last_level):
        if last_level != FULL or (self.resample_cv and not self._clusterer):
            return 3
        return 0

    # ------------------------------------------------------------------
    # Search
    # ------------------------------------------------------------------

    def _bracket_population(self, n, rng):
        """``n`` algorithms for a bracket: random, or (BOHB) mostly proposed by the model."""
        if self.method != "bohb":
            return self._initial_design(n, rng)
        evaluator = self._evaluator
        levels = [lv for lv in evaluator.levels()
                  if len(evaluator.candidates(lv)) >= self.n_initial_points]
        if not levels:
            return self._initial_design(n, rng)
        level = max(levels, key=self._resource_of)
        n_model = int(np.sum(rng.random(n) >= self.random_fraction))
        chosen = self._propose(n_model, level, rng)[0] if n_model else []
        return chosen + self._random_unseen(rng, set(chosen), n - len(chosen))

    def _successive_halving(self, population, s, X, y, step):
        """Halving from a sample of ``eta**-s`` to the full data.

        Returns the next step and the last fitness level used.
        """
        level = FULL
        for i in range(s + 1):
            resource = float(self.eta ** (i - s))
            level = FULL if i == s else self._label(resource)
            fitness = self._fitness(population, X, y, step, level)
            self._record(step, self.method, level, population, fitness, None,
                         self._evaluator.n_evaluations, bracket=s, resource=resource)
            step += 1
            if i == s or self._stop_reason:
                break
            keep = max(1, int(len(population) / self.eta))
            order = np.argsort(-np.nan_to_num(fitness, nan=-np.inf), kind="stable")
            population = [population[j] for j in order[:keep]]
        return step, level

    def _search(self, X, y, rng, stages):
        self._encoder = ChromosomeEncoder(self.search_space_)
        s_max = self._s_max()
        sampled, step, last_level = 0, 0, None
        try:
            if self.method == "halving":
                population = self._bracket_population(self.n_iter, rng)
                step, last_level = self._successive_halving(population, s_max, X, y, step)
            else:
                while sampled < self.n_iter and not self._stop_reason:
                    for s in range(s_max, -1, -1):
                        n = int(np.ceil((s_max + 1) / (s + 1) * self.eta ** s))
                        population = self._bracket_population(min(n, self.n_iter - sampled),
                                                              rng)
                        sampled += max(1, len(population))
                        if population:
                            step, last_level = self._successive_halving(population, s, X, y,
                                                                        step)
                        if sampled >= self.n_iter or self._stop_reason:
                            break
            if last_level is not None:
                self._final_evaluation(X, y, last_level, step)
        finally:
            del self._encoder
            self.__dict__.pop("_observed_order", None)
