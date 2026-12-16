"""Fitness evaluation for automatic algorithm design, with cheaper surrogates.

The fitness of a component-based algorithm is its cross-validated score. It
dominates the cost of any search over algorithms, so this module lets a
search use a cheaper *surrogate* of it: a :class:`FitnessSurrogate` limits the sample
size and/or the number of cross-validation folds (down to one hold-out
split). :class:`FitnessEvaluator` is independent of the search method: it
draws the data and folds of each generation (or step), evaluates candidates
in parallel, caches values and keeps the log, so every meta-heuristic of
:mod:`pywhibo.search` shares it. It can also *race* the candidates (F-Race,
Birattari et al. 2002): cross-validate them fold by fold and drop those that
are significantly worse than the best.

References
----------
Birattari M., Stuetzle T., Paquete L., Varrentrapp K. (2002). A racing
algorithm for configuring metaheuristics. Proceedings of GECCO 2002, 11-18.

Conover W. J. (1999). Practical Nonparametric Statistics (3rd ed.). Wiley.
"""

from __future__ import annotations

import copy
import numbers
import time
from dataclasses import dataclass

import numpy as np
from joblib import Parallel, delayed
from scipy.stats import chi2, rankdata, wilcoxon
from scipy.stats import t as student_t
from sklearn.base import clone
from sklearn.metrics import (
    adjusted_rand_score,
    check_scoring,
    get_scorer,
    silhouette_score,
)
from sklearn.model_selection import (
    KFold,
    ShuffleSplit,
    StratifiedKFold,
    StratifiedShuffleSplit,
    check_cv,
    cross_val_score,
)
from sklearn.utils._indexing import _safe_indexing

__all__ = ["FitnessEvaluator", "FitnessSurrogate"]

FULL = "full"


@dataclass(frozen=True)
class FitnessSurrogate:
    """Surrogate fitness: a cheaper approximation (proxy) of the full fitness.

    Parameters
    ----------
    sample_size : float in (0, 1] or int >= 2, default=1.0
        Data used by the surrogate: a fraction of the samples, or a number of
        samples. The sample is stratified for classifiers and re-drawn with
        the folds.
    cv : int, cross-validation generator or None, default=None
        Folds of the surrogate. ``None`` uses the search's ``cv``; an int gives
        that many (stratified) shuffled folds.
    test_size : float in (0, 1) or None, default=None
        If given, the surrogate is a single (stratified) hold-out split with this
        test fraction instead of cross-validation (``cv`` is then ignored).
    name : str or None, default=None
        Label of the surrogate in ``history_`` / ``evaluations_``.

    Examples
    --------
    >>> FitnessSurrogate(sample_size=0.3, cv=3)          # 30 % of the data, 3 folds
    FitnessSurrogate(sample_size=0.3, cv=3, test_size=None, name=None)
    >>> FitnessSurrogate(test_size=0.25)                 # one 75/25 hold-out split
    FitnessSurrogate(sample_size=1.0, cv=None, test_size=0.25, name=None)
    """

    sample_size: float = 1.0
    cv: object = None
    test_size: float | None = None
    name: str | None = None

    def __post_init__(self):
        s = self.sample_size
        if isinstance(s, bool) or not isinstance(s, numbers.Real):
            raise ValueError(f"sample_size must be a number, got {s!r}.")
        if isinstance(s, numbers.Integral):
            if s < 2:
                raise ValueError("An integer sample_size must be >= 2.")
        elif not 0.0 < s <= 1.0:
            raise ValueError("A float sample_size must be in (0, 1].")
        if isinstance(self.cv, numbers.Integral) and (isinstance(self.cv, bool) or self.cv < 2):
            raise ValueError("cv must be an integer >= 2, a splitter or None.")
        if self.test_size is not None and not 0.0 < self.test_size < 1.0:
            raise ValueError("test_size must be in (0, 1).")

    @classmethod
    def coerce(cls, value):
        """A :class:`FitnessSurrogate` from a surrogate, a dict of its fields or None."""
        if value is None or isinstance(value, cls):
            return value
        if isinstance(value, dict):
            return cls(**value)
        raise TypeError("A surrogate must be a FitnessSurrogate, a dict of its parameters or None.")

    @property
    def subsamples(self):
        return not (isinstance(self.sample_size, float) and self.sample_size == 1.0)


# ---------------------------------------------------------------------------
# One evaluation
# ---------------------------------------------------------------------------


def _default_cluster_score(estimator, X, y):
    labels = estimator.labels_ if hasattr(estimator, "labels_") else estimator.predict(X)
    if y is not None:
        return adjusted_rand_score(y, labels)
    n_labels = len(np.unique(labels))
    if not 2 <= n_labels <= len(labels) - 1:
        return -1.0
    return silhouette_score(X, labels)


def _evaluate(estimator, params, X, y, splits, scoring, clusterer, error_score):
    """Fitness of one algorithm: mean CV score, or a clustering score of the fit."""
    try:
        est = clone(estimator).set_params(**params)
        if clusterer:
            est.fit(X)
            if scoring is None:
                return float(_default_cluster_score(est, X, y))
            if isinstance(scoring, str):
                return float(get_scorer(scoring)(est, X, y))
            return float(scoring(est, X, y))
        scores = cross_val_score(est, X, y, cv=splits, scoring=scoring, error_score="raise")
        return float(np.mean(scores))
    except Exception:
        if isinstance(error_score, str) and error_score == "raise":
            raise
        return float(error_score)


def _timed_evaluate(*args):
    start = time.perf_counter()
    score = _evaluate(*args)
    return score, time.perf_counter() - start


def _evaluate_fold(estimator, params, X, y, train, test, scorer, error_score):
    """``(score, seconds)`` of one algorithm on one fold; NaN score if it fails."""
    start = time.perf_counter()
    try:
        est = clone(estimator).set_params(**params)
        est.fit(_safe_indexing(X, train), _safe_indexing(y, train))
        score = float(scorer(est, _safe_indexing(X, test), _safe_indexing(y, test)))
    except Exception:
        if isinstance(error_score, str) and error_score == "raise":
            raise
        score = float("nan")
    return score, time.perf_counter() - start


# ---------------------------------------------------------------------------
# Racing tests: rows of M are algorithms, columns folds (higher is better)
# ---------------------------------------------------------------------------


def _paired_t_losers(M, best, alpha):
    """Rows significantly worse than row ``best`` by one-sided paired t-tests."""
    m = M.shape[1]
    losers = set()
    for i in range(M.shape[0]):
        if i == best:
            continue
        d = M[best] - M[i]
        sd = d.std(ddof=1)
        if sd == 0:
            p = 0.0 if d.mean() > 0 else 1.0
        else:
            p = float(student_t.sf(d.mean() / (sd / np.sqrt(m)), m - 1))
        if p < alpha:
            losers.add(i)
    return losers


def _friedman_losers(M, best, alpha):
    """Rows significantly worse than ``best`` by the Friedman test and its post-hoc.

    The folds are the blocks. With two algorithms the Wilcoxon signed-rank
    test is used; with more, the Friedman test (with ties) and, if it
    rejects, Conover's (1999) comparison of rank sums, as in F-Race.
    """
    k, b = M.shape
    if k == 2:
        other = 1 - best
        if np.all(M[best] == M[other]):
            return set()
        p = wilcoxon(M[best], M[other], alternative="greater").pvalue
        return {other} if p < alpha else set()
    R = rankdata(M, axis=0)
    A1 = float(np.sum(R**2))
    C1 = b * k * (k + 1) ** 2 / 4.0
    if A1 <= C1:  # every algorithm tied on every fold
        return set()
    Rj = R.sum(axis=1)
    T1 = (k - 1) * (float(np.sum(Rj**2)) - b * C1) / (A1 - C1)
    if chi2.sf(T1, k - 1) >= alpha:
        return set()
    df = (b - 1) * (k - 1)
    spread = 2 * b * (A1 - C1) / df * max(0.0, 1 - T1 / (b * (k - 1)))
    threshold = student_t.ppf(1 - alpha / 2, df) * np.sqrt(spread)
    return {i for i in range(k) if i != best and Rj[best] - Rj[i] > threshold}


RACING_TESTS = {"friedman": _friedman_losers, "t-test": _paired_t_losers}


# ---------------------------------------------------------------------------
# The evaluator
# ---------------------------------------------------------------------------


class FitnessEvaluator:
    """Evaluates candidate algorithms with the full fitness or a surrogate.

    A search asks for the fitness of a list of candidates (any hashable
    keys, decoded to estimator parameters by ``decode``) at a *step* (a
    generation) and a *level* (``"full"`` or a surrogate label). The evaluator

    * draws the data and folds of the step: with ``resample_cv`` new folds
      (and a new surrogate sample) in every step, otherwise fixed ones;
    * evaluates distinct, not yet cached candidates in parallel;
    * returns for each candidate the mean of all its evaluations at that
      level (so repeatedly evaluated candidates get repeated CV);
    * logs every evaluation, with its level and run time, in ``log``.

    Parameters
    ----------
    estimator, scoring, cv, error_score, n_jobs
        As in :class:`~pywhibo.search.ComponentSearchCV`.
    classifier, clusterer : bool
        Kind of ``estimator``.
    surrogates : dict of str -> FitnessSurrogate
        The surrogates that can be used, by level label.
    resample_cv, cache : bool
    seed : int
    racing : {None, "friedman", "t-test"}, default=None
        Race the candidates of each call: cross-validate them fold by fold
        and, after ``racing_min_folds`` folds, drop those significantly
        worse (level ``racing_alpha``) than the best. Candidates of the call
        that are already cached, and the best candidate evaluated so far on
        the same folds, take part in the tests without being run again.
        Supervised estimators with at least two folds only.
    racing_alpha : float, default=0.05
    racing_min_folds : int, default=3
    """

    def __init__(self, estimator, *, scoring, cv, classifier, clusterer, surrogates=None,
                 resample_cv=True, cache=True, error_score=-np.inf, n_jobs=None, seed=0,
                 racing=None, racing_alpha=0.05, racing_min_folds=3):
        self.estimator = estimator
        self.scoring = scoring
        self.cv = cv
        self.classifier = classifier
        self.clusterer = clusterer
        self.surrogates = dict(surrogates or {})
        if FULL in self.surrogates:
            raise ValueError(f"{FULL!r} is reserved for the full fitness.")
        self.resample_cv = resample_cv
        self.cache = cache
        self.error_score = error_score
        self.n_jobs = n_jobs
        self.seed = seed
        self.racing = racing
        self.racing_alpha = racing_alpha
        self.racing_min_folds = racing_min_folds
        self.n_evaluations = 0
        self.n_cache_hits = 0
        self.n_fold_fits = 0
        self.log = []
        self._evaluated = {}
        self._scores = {}
        self._times = {}
        self._fold_scores = {}
        self._scorer = None if clusterer else check_scoring(estimator, scoring)

    # -- data --------------------------------------------------------------

    def _splitter(self, cv, yg, test_size, rs):
        if test_size is not None:
            cls = StratifiedShuffleSplit if self.classifier else ShuffleSplit
            return cls(n_splits=1, test_size=test_size, random_state=rs)
        if isinstance(cv, numbers.Integral):
            cls = StratifiedKFold if self.classifier else KFold
            return cls(cv, shuffle=True, random_state=rs)
        splitter = check_cv(cv, yg, classifier=self.classifier)
        if self.resample_cv and getattr(splitter, "shuffle", False) and hasattr(
            splitter, "random_state"
        ):
            splitter = copy.deepcopy(splitter)
            splitter.random_state = rs
        return splitter

    def _min_sample_size(self, X, y, surrogate):
        """Smallest sample on which the surrogate's cross-validation can still run."""
        if self.clusterer:
            return 2
        n_classes = len(np.unique(y)) if self.classifier else 1
        if surrogate.test_size is not None:
            return max(2, int(np.ceil(n_classes / min(surrogate.test_size,
                                                      1 - surrogate.test_size))))
        cv = self.cv if surrogate.cv is None else surrogate.cv
        try:
            n_splits = cv if isinstance(cv, numbers.Integral) else check_cv(
                cv, y, classifier=self.classifier).get_n_splits(X, y)
        except (TypeError, ValueError):
            n_splits = 2
        return max(2, int(n_splits) * max(n_classes, 2 if not self.classifier else 1))

    def data(self, X, y, step, level=FULL):
        """``(X, y, splits, cache key)`` used for fitness at ``step`` and ``level``."""
        surrogate = None if level == FULL else self.surrogates[level]
        rs = np.random.RandomState((self.seed + 7919 * step) % (2**31 - 1)
                                   if self.resample_cv else self.seed)
        Xg, yg = X, y
        if surrogate is not None and surrogate.subsamples:
            n = X.shape[0] if hasattr(X, "shape") else len(X)
            if isinstance(surrogate.sample_size, numbers.Integral):
                size = int(surrogate.sample_size)
            else:
                size = round(surrogate.sample_size * n)
            size = min(n, max(size, self._min_sample_size(X, y, surrogate)))
            idx = None
            if y is not None and not self.clusterer and self.classifier:
                from sklearn.model_selection import train_test_split

                try:
                    idx, _ = train_test_split(np.arange(n), train_size=size, random_state=rs,
                                              stratify=y)
                except ValueError:
                    idx = None
            if idx is None:
                idx = rs.choice(n, size=min(size, n), replace=False)
            idx = np.sort(idx)
            Xg = _safe_indexing(X, idx)
            yg = None if y is None else _safe_indexing(y, idx)
        splits = None
        if not self.clusterer:
            cv = self.cv if surrogate is None or surrogate.cv is None else surrogate.cv
            test_size = None if surrogate is None else surrogate.test_size
            splits = list(self._splitter(cv, yg, test_size, rs).split(Xg, yg))
        drawn = surrogate is not None and surrogate.subsamples
        resampled = self.resample_cv and (drawn or not self.clusterer)
        key = (level, step) if resampled else (level,)
        return Xg, yg, splits, key

    # -- evaluation --------------------------------------------------------

    def evaluate(self, candidates, decode, X, y, step, level=FULL, **info):
        """Fitness of each candidate (mean over its evaluations at ``level``).

        ``info`` is added to every log entry (e.g. ``generation=...``).
        """
        Xg, yg, splits, key = self.data(X, y, step, level)
        todo = []
        for cand in dict.fromkeys(candidates):
            if self.cache and (cand, key) in self._evaluated:
                self.n_cache_hits += 1
            else:
                todo.append(cand)
        # Duplicates inside one call are always served from one evaluation.
        self.n_cache_hits += len(candidates) - len(set(candidates))
        params = [decode(c) for c in todo]
        n_samples = Xg.shape[0] if hasattr(Xg, "shape") else len(Xg)
        if self.racing is not None and splits is not None and len(splits) > 1 and todo:
            reference = [c for c in dict.fromkeys(candidates)
                         if c not in set(todo) and (c, key) in self._fold_scores]
            incumbent = self._incumbent(key, level)
            if incumbent is not None and incumbent not in todo and incumbent not in reference:
                reference.append(incumbent)
            fold_scores, fold_times = self._race(todo, params, reference, key, Xg, yg, splits)
            results, n_folds = [], []
            for cand in todo:
                values = np.asarray(fold_scores[cand], dtype=float)
                self._fold_scores[(cand, key)] = values
                failed = len(values) == 0 or np.isnan(values).any()
                results.append((float(self.error_score) if failed else float(values.mean()),
                                float(np.sum(fold_times[cand]))))
                n_folds.append(len(values))
        else:
            results = Parallel(n_jobs=self.n_jobs)(
                delayed(_timed_evaluate)(self.estimator, p, Xg, yg, splits, self.scoring,
                                         self.clusterer, self.error_score)
                for p in params
            )
            n_folds = [1 if splits is None else len(splits)] * len(todo)
            self.n_fold_fits += sum(n_folds)
        for cand, p, (s, t), nf in zip(todo, params, results, n_folds):
            self.n_evaluations += 1
            self._evaluated[(cand, key)] = s
            self._scores.setdefault((cand, level), []).append(s)
            self._times.setdefault((cand, level), []).append(t)
            self.log.append({**p, "score": s, **info, "level": level,
                             "surrogate": level != FULL, "n_samples": n_samples,
                             "n_folds": nf, "time": t})
        return np.array([self.mean_score(c, level) for c in candidates])

    def _incumbent(self, key, level):
        """Best candidate at ``level`` with complete fold scores on the folds of ``key``."""
        complete = [c for (c, k), v in self._fold_scores.items()
                    if k == key and np.isfinite(v).all() and (c, level) in self._scores]
        if not complete:
            return None
        return max(complete, key=lambda c: np.mean(self._fold_scores[(c, key)]))

    def _race(self, todo, params, reference, key, X, y, splits):
        """Cross-validate ``todo`` fold by fold, dropping significantly worse candidates.

        ``reference`` candidates have fold scores on the same folds; they take
        part in the tests but are not run again. Returns the fold scores and
        fold times of every candidate of ``todo`` (a NaN score marks a failed
        fit, which drops the candidate at once).
        """
        params_of = dict(zip(todo, params))
        scores = {c: [] for c in todo}
        times = {c: [] for c in todo}
        known = {c: self._fold_scores[(c, key)] for c in reference}
        losers_of = RACING_TESTS[self.racing]
        alive = list(todo)
        for f, (train, test) in enumerate(splits):
            results = Parallel(n_jobs=self.n_jobs)(
                delayed(_evaluate_fold)(self.estimator, params_of[c], X, y, train, test,
                                        self._scorer, self.error_score)
                for c in alive
            )
            self.n_fold_fits += len(alive)
            for c, (s, t) in zip(alive, results):
                scores[c].append(s)
                times[c].append(t)
            alive = [c for c in alive if np.isfinite(scores[c][-1])]
            done = f + 1
            if not alive or done == len(splits) or done < self.racing_min_folds:
                continue
            others = [c for c, v in known.items()
                      if len(v) >= done and np.isfinite(v[:done]).all()]
            racers = alive + others
            if len(racers) < 2:
                continue
            M = np.array([(scores[c] if c in scores else known[c])[:done] for c in racers],
                         dtype=float)
            best = int(np.argmax(M.mean(axis=1)))
            losers = {racers[i] for i in losers_of(M, best, self.racing_alpha)}
            alive = [c for c in alive if c not in losers]
        return scores, times

    # -- results -----------------------------------------------------------

    def mean_score(self, cand, level=FULL):
        values = np.array(self._scores[(cand, level)], dtype=float)
        finite = values[np.isfinite(values)]
        if len(finite) < len(values):
            return float(values[~np.isfinite(values)][0]) if len(finite) == 0 else float(
                np.mean(values))
        return float(finite.mean())

    def mean_time(self, cand, level=FULL):
        """Mean run time (seconds) of the evaluations of ``cand`` at ``level``."""
        return float(np.mean(self._times[(cand, level)]))

    def n_scores(self, cand, level=FULL):
        return len(self._scores.get((cand, level), ()))

    def candidates(self, level=FULL):
        """Candidates evaluated at ``level``, in order of first evaluation."""
        return [c for (c, lv) in self._scores if lv == level]

    def levels(self):
        return list(dict.fromkeys(lv for (_, lv) in self._scores))

    def best(self, level=FULL):
        """``(candidate, mean score)`` of the best candidate at ``level``.

        Ties are broken by the number of evaluations, then by order.
        """
        cands = self.candidates(level)
        if not cands:
            raise ValueError(f"No candidate was evaluated at level {level!r}.")
        means = np.nan_to_num([self.mean_score(c, level) for c in cands], nan=-np.inf)
        counts = [self.n_scores(c, level) for c in cands]
        i = max(range(len(cands)), key=lambda i: (means[i], counts[i], -i))
        return cands[i], float(self.mean_score(cands[i], level))

    def ranking(self, level):
        """Candidates evaluated at ``level``, best first."""
        cands = self.candidates(level)
        means = np.nan_to_num([self.mean_score(c, level) for c in cands], nan=-np.inf)
        counts = [self.n_scores(c, level) for c in cands]
        order = sorted(range(len(cands)), key=lambda i: (-means[i], -counts[i], i))
        return [cands[i] for i in order]

    def time_by_level(self):
        out = {}
        for e in self.log:
            out[e["level"]] = out.get(e["level"], 0.0) + e["time"]
        return out
