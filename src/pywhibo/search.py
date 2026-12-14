"""Automatic design of component-based algorithms by evolutionary search.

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

References
----------
Jovanović M., Delibašić B., Vukićević M., Suknović M., Martić M. (2014).
Evolutionary approach for automated component-based decision tree algorithm
design. Intelligent Data Analysis 18(1):63-77. doi:10.3233/IDA-130628.

Jovanović M. (2016). Automatic generation of decision tree algorithms for
classification (doctoral dissertation). Faculty of Organizational Sciences,
University of Belgrade.
"""

from __future__ import annotations

import copy
import itertools
import numbers
import time
from dataclasses import dataclass, field

import numpy as np
from sklearn.base import BaseEstimator, MetaEstimatorMixin, clone
from sklearn.metrics import check_scoring
from sklearn.utils import check_random_state, get_tags
from sklearn.utils.metaestimators import available_if
from sklearn.utils.validation import check_is_fitted

from ._fitness import FULL, FitnessEvaluator, FitnessSurrogate
from ._fitness import _default_cluster_score, _evaluate  # noqa: F401  (backward compatibility)

__all__ = ["ComponentSearchCV", "FitnessEvaluator", "FitnessSurrogate", "Gene",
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
        extra = getattr(type(estimator), "_search_parameters", None) or {}
        taken = {g.name for g in genes}
        for name, values in extra.items():
            if name in params and name not in taken and len(values) > 0:
                if include is not None and name not in include:
                    continue
                if name in exclude:
                    continue
                genes.append(Gene(name, list(values), kind="parameter", sub_problem=name))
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


class ComponentSearchCV(MetaEstimatorMixin, BaseEstimator):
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
    strategy : {"evolutionary", "exhaustive"}, default="evolutionary"
        ``"exhaustive"`` evaluates every combination of components (with the
        component parameters at the base estimator's values), as used in the
        thesis to verify the evolutionary search on small spaces.
    population_size : int, default=15
    n_generations : int, default=30
        Defaults of the first experiment of Jovanović et al. (2014).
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
        Per generation: ``generation``, ``phase`` ("full" or the surrogate label),
        ``parameters_only``, ``population`` (parameter dicts), ``fitness``,
        ``best`` and ``mean``.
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
        crossover_rate=0.35,
        mutation_rate=1 / 6,
        component_mutation_rate=0.5,
        mutate_components=True,
        mutate_parameters=True,
        parameter_phase=0.0,
        elitism=1,
        surrogate_generations=0.0,
        surrogate_size=0.3,
        surrogate=None,
        final_evaluation="auto",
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
        self.crossover_rate = crossover_rate
        self.mutation_rate = mutation_rate
        self.component_mutation_rate = component_mutation_rate
        self.mutate_components = mutate_components
        self.mutate_parameters = mutate_parameters
        self.parameter_phase = parameter_phase
        self.elitism = elitism
        self.surrogate_generations = surrogate_generations
        self.surrogate_size = surrogate_size
        self.surrogate = surrogate
        self.final_evaluation = final_evaluation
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

        if self.strategy not in ("evolutionary", "exhaustive"):
            raise ValueError("strategy must be 'evolutionary' or 'exhaustive'.")
        integer("population_size", self.population_size, 2)
        integer("n_generations", self.n_generations, 1)
        integer("elitism", self.elitism, 0)
        if self.elitism >= self.population_size:
            raise ValueError("elitism must be smaller than population_size.")
        for name in ("crossover_rate", "mutation_rate", "component_mutation_rate",
                     "parameter_phase"):
            fraction(name, getattr(self, name))
        fraction("surrogate_size", self.surrogate_size, low_open=True)
        fe = self.final_evaluation
        if not (isinstance(fe, str) and fe == "auto") and (
            not isinstance(fe, numbers.Integral) or isinstance(fe, bool) or fe < 0
        ):
            raise ValueError("final_evaluation must be 'auto' or an integer >= 0.")

    def _stages(self):
        """Surrogate stages as a list of (label, surrogate, fraction of generations)."""
        gens = self.surrogate_generations
        many = isinstance(gens, (list, tuple))
        fractions = [gens] if not many else list(gens)
        for f in fractions:
            if isinstance(f, bool) or not isinstance(f, numbers.Real) or not 0.0 <= f <= 1.0:
                raise ValueError("surrogate_generations must be in [0, 1] (or a list of such).")
        if sum(fractions) > 1.0 + 1e-9:
            raise ValueError("The surrogate_generations fractions must sum to at most 1.")
        if self.surrogate is None:
            if many:
                raise ValueError("A list of surrogate_generations needs a list of surrogates.")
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
            raise ValueError("Give one surrogate_generations fraction per surrogate stage.")
        if self.strategy == "evolutionary" and sum(fractions) == 0:
            raise ValueError("surrogate is set but surrogate_generations is 0.")
        labels = []
        for i, p in enumerate(surrogates):
            label = p.name or ("surrogate" if len(surrogates) == 1 else f"surrogate{i + 1}")
            if label == FULL or label in labels:
                raise ValueError(f"Duplicate or reserved surrogate name {label!r}.")
            labels.append(label)
        return [(lab, p, float(f)) for lab, p, f in zip(labels, surrogates, fractions)]

    def _levels(self, n_gen, stages):
        """Fitness level of each generation."""
        levels = [FULL] * n_gen
        edge, start = 0.0, 0
        for label, _, f in stages:
            edge += f
            stop = min(n_gen, int(round(edge * n_gen)))
            levels[start:stop] = [label] * (stop - start)
            start = max(start, stop)
        return levels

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

    # ------------------------------------------------------------------
    # Data of a generation
    # ------------------------------------------------------------------

    def _fitness(self, population, X, y, generation, level, **info):
        return self._evaluator.evaluate(population, self._decode, X, y, generation, level,
                                        generation=generation, final=False, **info)

    def _final_evaluation(self, X, y, last_level, n_steps):
        """Re-evaluate the best algorithms of the last level with the full fitness."""
        k = self.final_evaluation
        if isinstance(k, str):
            k = 0 if last_level == FULL else max(3, self.population_size // 3)
        if k == 0:
            return []
        top = self._evaluator.ranking(last_level)[:k]
        self._evaluator.evaluate(top, self._decode, X, y, n_steps, FULL,
                                 generation=n_steps, final=True)
        return top

    def _select(self, population, fitness, rng):
        n_rest = self.population_size - self.elitism
        order = np.argsort(-np.nan_to_num(fitness, nan=-np.inf), kind="stable")
        elites = [population[i] for i in order[: self.elitism]]
        f = np.where(np.isfinite(fitness), fitness, np.nan)
        if np.all(np.isnan(f)):
            weights = np.ones(len(population))
        else:
            low, high = np.nanmin(f), np.nanmax(f)
            weights = np.where(np.isnan(f), 0.0, f - low + 0.01 * (high - low) + 1e-12)
        weights = weights / weights.sum()
        chosen = rng.choice(len(population), size=n_rest, replace=True, p=weights)
        return elites, [population[i] for i in chosen]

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
        stages = self._stages()
        self.search_space_ = self._build_space()
        seed = int(check_random_state(self.random_state).randint(np.iinfo(np.int32).max))
        rng = np.random.default_rng(seed)

        self.history_ = []
        self.surrogates_ = {label: surrogate for label, surrogate, _ in stages}
        self._evaluator = FitnessEvaluator(
            self.estimator, scoring=self.scoring, cv=self.cv, classifier=self._classifier,
            clusterer=self._clusterer, surrogates=self.surrogates_, resample_cv=self.resample_cv,
            cache=self.cache, error_score=self.error_score, n_jobs=self.n_jobs, seed=seed)
        self.evaluations_ = self._evaluator.log
        self.n_evaluations_ = self.n_cache_hits_ = 0
        start = time.time()

        if self.strategy == "exhaustive":
            self._fit_exhaustive(X, y, stages)
        else:
            self._fit_evolutionary(X, y, rng, stages)

        evaluator = self._evaluator
        level = FULL if evaluator.candidates(FULL) else self.history_[-1]["phase"]
        best, self.best_score_ = evaluator.best(level)
        self.best_params_ = self._decode(best)
        self.n_evaluations_ = evaluator.n_evaluations
        self.n_cache_hits_ = evaluator.n_cache_hits
        self.n_full_evaluations_ = sum(e["level"] == FULL for e in evaluator.log)
        self.evaluation_time_ = evaluator.time_by_level()
        self.search_time_ = time.time() - start
        del self._evaluator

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

    def _record(self, generation, phase, parameters_only, population, fitness):
        finite = fitness[np.isfinite(fitness)]
        entry = dict(
            generation=generation,
            phase=phase,
            parameters_only=parameters_only,
            population=[self._decode(c) for c in population],
            fitness=fitness.tolist(),
            best=float(np.max(finite)) if len(finite) else float("nan"),
            mean=float(np.mean(finite)) if len(finite) else float("nan"),
        )
        self.history_.append(entry)
        if self.verbose:
            print(f"[ComponentSearchCV] generation {generation:3d} ({phase}): "
                  f"best={entry['best']:.4f} mean={entry['mean']:.4f} "
                  f"evaluations={self._evaluator.n_evaluations} "
                  f"cache hits={self._evaluator.n_cache_hits}")

    def _fit_evolutionary(self, X, y, rng, stages):
        n_gen = self.n_generations
        levels = self._levels(n_gen, stages)
        n_param_only = int(round(self.parameter_phase * n_gen))
        population = [self._random_chromosome(rng) for _ in range(self.population_size)]
        for g in range(n_gen):
            parameters_only = g >= n_gen - n_param_only
            fitness = self._fitness(population, X, y, g, levels[g])
            self._record(g, levels[g], parameters_only, population, fitness)
            if g == n_gen - 1:
                self._final_evaluation(X, y, levels[g], n_gen)
                break
            elites, rest = self._select(population, fitness, rng)
            order = rng.permutation(len(rest))
            for i in range(0, len(order) - 1, 2):
                if rng.random() < self.crossover_rate:
                    a, b = order[i], order[i + 1]
                    rest[a], rest[b] = self._crossover(rest[a], rest[b], rng)
            next_parameters_only = (g + 1) >= n_gen - n_param_only
            rest = [self._mutate(c, rng, next_parameters_only) for c in rest]
            population = elites + rest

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
        # With a surrogate, every combination is screened with the (first) one
        # and the best ``final_evaluation`` ones are checked on the full fitness.
        level = stages[0][0] if stages and self.surrogate is not None else FULL
        fitness = self._fitness(population, X, y, 0, level)
        self._record(0, level, False, population, fitness)
        self._final_evaluation(X, y, level, 1)

    # ------------------------------------------------------------------
    # Delegation to the best estimator
    # ------------------------------------------------------------------

    @available_if(_estimator_has("predict"))
    def predict(self, X):
        check_is_fitted(self, "best_estimator_")
        return self.best_estimator_.predict(X)

    @available_if(_estimator_has("predict_proba"))
    def predict_proba(self, X):
        check_is_fitted(self, "best_estimator_")
        return self.best_estimator_.predict_proba(X)

    @available_if(_estimator_has("predict_log_proba"))
    def predict_log_proba(self, X):
        check_is_fitted(self, "best_estimator_")
        return self.best_estimator_.predict_log_proba(X)

    @available_if(_estimator_has("decision_function"))
    def decision_function(self, X):
        check_is_fitted(self, "best_estimator_")
        return self.best_estimator_.decision_function(X)

    @available_if(_estimator_has("transform"))
    def transform(self, X):
        check_is_fitted(self, "best_estimator_")
        return self.best_estimator_.transform(X)

    @available_if(_estimator_has("score"))
    def score(self, X, y=None):
        check_is_fitted(self, "best_estimator_")
        return self.best_estimator_.score(X, y)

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
