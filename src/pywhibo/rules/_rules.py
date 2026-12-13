"""WhiBo generic separate-and-conquer rule learner as a scikit-learn classifier."""

from __future__ import annotations

import numbers
from dataclasses import dataclass, field

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.utils import check_random_state
from sklearn.utils.multiclass import check_classification_targets
from sklearn.utils.validation import _check_sample_weight, check_is_fitted, validate_data

from ._components import (
    CONFLICT_RESOLUTION,
    DEFAULT_RULE,
    MODEL_TYPE,
    POST_PROCESSING,
    REFINEMENT,
    RELATIVE_HEURISTICS,
    RULE_PRUNING,
    RULE_STOPPING,
    SEARCH_HEURISTIC,
    SEARCH_STRATEGY,
    THEORY_STOPPING,
)

_EPS = 1e-12
_OPS = ("<=", ">", "==", "!=")
_LE, _GT, _EQ, _NE = range(4)
_CHUNK_ROWS = 4096

RULE_PRESETS = {
    "cn2_ordered": dict(
        refinement="top_down", search_strategy="beam", beam_width=5, search_heuristic="entropy",
        rule_stopping="likelihood_ratio", stopping_alpha=0.01, rule_pruning=None,
        theory_stopping=None, post_processing=None, model_type="ordered",
        default_rule="uncovered",
    ),
    "cn2_unordered": dict(
        refinement="top_down", search_strategy="beam", beam_width=5, search_heuristic="laplace",
        rule_stopping="likelihood_ratio", stopping_alpha=0.01, rule_pruning=None,
        theory_stopping=None, post_processing=None, model_type="unordered",
        conflict_resolution="coverage", default_rule="uncovered",
    ),
    "ripper": dict(
        refinement="top_down", search_strategy="hill_climbing", search_heuristic="foil_gain",
        rule_stopping=None, rule_pruning="ripper", prune_fraction=1 / 3, theory_stopping="mdl",
        mdl_slack=64, post_processing="ripper_optimization", optimization_rounds=2,
        model_type="frequency_ordered", default_rule="uncovered",
    ),
    "irep": dict(
        refinement="top_down", search_strategy="hill_climbing", search_heuristic="foil_gain",
        rule_stopping=None, rule_pruning="irep", prune_fraction=1 / 3,
        theory_stopping="accuracy_on_prune_set", post_processing=None,
        model_type="frequency_ordered", default_rule="uncovered",
    ),
    "foil": dict(
        refinement="top_down", search_strategy="hill_climbing", search_heuristic="foil_gain",
        rule_stopping="mdl", rule_pruning=None, theory_stopping=None, post_processing=None,
        model_type="unordered", conflict_resolution="coverage", default_rule="uncovered",
    ),
    "prism": dict(
        refinement="top_down", search_strategy="hill_climbing", search_heuristic="precision",
        rule_stopping=None, rule_pruning=None, theory_stopping=None, post_processing=None,
        model_type="unordered", conflict_resolution="laplace", default_rule="majority",
    ),
}


def rule_component_grid():
    """Parameter grid over the main rule-learning sub-problems (for GridSearchCV).

    3 model types x 2 search strategies x 10 heuristics x 3 rule stopping
    criteria x 3 rule pruning methods = 540 algorithms.
    """
    return {
        "model_type": ["frequency_ordered", "ordered", "unordered"],
        "search_strategy": ["hill_climbing", "beam"],
        "search_heuristic": SEARCH_HEURISTIC.names(),
        "rule_stopping": [None, "min_coverage", "likelihood_ratio"],
        "rule_pruning": [None, "irep", "ripper"],
    }


def _is_missing(value):
    return value is None or (isinstance(value, float) and value != value)


# ---------------------------------------------------------------------------
# Readable rules
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Condition:
    """One test ``feature op value`` of a rule."""

    feature: int
    op: str
    value: object
    feature_name: str

    def __str__(self):
        value = self.value
        if isinstance(value, float):
            value = f"{value:.4g}"
        return f"{self.feature_name} {self.op} {value}"


@dataclass
class Rule:
    """A fitted rule ``IF conditions THEN class``.

    Attributes
    ----------
    conditions : tuple of Condition
    prediction : object
        Predicted class label (the rule head).
    class_index : int
        Index of the prediction in ``classes_``.
    counts : ndarray of shape (n_classes,)
        Weighted training cases per class the rule covers (for decision
        lists: cases reaching the rule, i.e. not covered by earlier rules).
    proba : ndarray of shape (n_classes,)
        Laplace-corrected class distribution predicted by the rule.
    """

    conditions: tuple
    prediction: object
    class_index: int
    counts: np.ndarray = field(repr=False)
    proba: np.ndarray = field(repr=False)

    @property
    def coverage(self):
        """Weighted number of training cases covered."""
        return float(self.counts.sum())

    @property
    def n_conditions(self):
        return len(self.conditions)

    def __str__(self):
        body = " AND ".join(str(c) for c in self.conditions) or "TRUE"
        counts = ", ".join(f"{c:g}" for c in self.counts)
        return f"IF {body} THEN class = {self.prediction}  [{counts}]"


def _rule_proba(counts, head):
    k = len(counts)
    proba = (counts + 1.0) / (counts.sum() + k)
    if head is not None and np.argmax(proba) != head:
        # Keep the rule's head as its prediction (possible after pruning on another set).
        proba[head] = proba.max() * (1.0 + 1e-9) + 1e-12
        proba = proba / proba.sum()
    return proba


# ---------------------------------------------------------------------------
# The separate-and-conquer learner
# ---------------------------------------------------------------------------


class _Candidate:
    __slots__ = ("conds", "counts", "head", "score", "p", "n", "valid", "complete")

    def __init__(self, conds, counts, head, score, p, n, valid, complete):
        self.conds, self.counts, self.head = conds, counts, head
        self.score, self.p, self.n, self.valid, self.complete = score, p, n, valid, complete


class _Learner:
    """Separate-and-conquer over a boolean condition table ``C`` (rows x conditions)."""

    def __init__(self, C, y, n_classes, w, seeds, params, rng):
        self.C = C
        self.y = y
        self.K = n_classes
        self.weights = w
        self.Yw = np.zeros((len(y), n_classes))
        self.Yw[np.arange(len(y)), y] = w
        self.seeds = seeds  # callable: row -> tuple of conditions describing the row
        self.n_conditions = C.shape[1]
        self.params = params
        self.rng = rng
        self.heuristic = SEARCH_HEURISTIC.get(params["search_heuristic"])
        self.relative_heuristic = (
            isinstance(params["search_heuristic"], str)
            and SEARCH_HEURISTIC.canonical(params["search_heuristic"]) in RELATIVE_HEURISTICS
        )
        self.stop = None if params["rule_stopping"] is None else RULE_STOPPING.get(
            params["rule_stopping"])
        self.rule_prune = None if params["rule_pruning"] is None else RULE_PRUNING.get(
            params["rule_pruning"])
        self.theory_stop = None if params["theory_stopping"] is None else THEORY_STOPPING.get(
            params["theory_stopping"])
        self.post = None if params["post_processing"] is None else POST_PROCESSING.get(
            params["post_processing"])
        self.refinement = REFINEMENT.get(params["refinement"])
        self.refiner_specialises = self.refinement == "top_down"
        self.strategy = SEARCH_STRATEGY.get(params["search_strategy"])
        self.model_type = MODEL_TYPE.get(params["model_type"])
        self.remove_covered_negatives = self.model_type != "unordered"

    # -- coverage helpers --------------------------------------------------

    def covers(self, conds, rows=None):
        mask = np.ones(len(self.y), dtype=bool) if rows is None else rows.copy()
        for c in conds:
            mask &= self.C[:, c]
        return mask

    def cover_any(self, rules, rows):
        mask = np.zeros(len(self.y), dtype=bool)
        for conds in rules:
            mask |= self.covers(conds, rows)
        return mask

    def positive_weight(self, head):
        return self.Yw[:, head]

    def prune_stats(self, conds, head, rows, prefixes=False):
        """Weighted ``p, n, P, N`` of a rule (or of every prefix of it) on ``rows``."""
        pos = self.Yw[:, head]
        w = self.weights
        P = float(pos[rows].sum())
        N = float(w[rows].sum()) - P
        if not prefixes:
            mask = self.covers(conds, rows)
            p = float(pos[mask].sum())
            return np.float64(p), np.float64(float(w[mask].sum()) - p), P, N
        p_list, n_list = [], []
        mask = rows.copy()
        for c in conds:
            mask &= self.C[:, c]
            p = float(pos[mask].sum())
            p_list.append(p)
            n_list.append(float(w[mask].sum()) - p)
        return np.array(p_list), np.array(n_list), P, N

    def _coverage_counts(self, idx):
        """Class counts covered by every condition among rows ``idx``: shape (m, K)."""
        out = np.zeros((self.n_conditions, self.K))
        for start in range(0, len(idx), _CHUNK_ROWS):
            rows = idx[start:start + _CHUNK_ROWS]
            out += (self.Yw[rows].T @ self.C[rows]).T
        return out

    # -- scoring -----------------------------------------------------------

    def _evaluate(self, conds_list, counts, parents, totals, head):
        m = len(conds_list)
        params = self.params
        total = float(totals.sum())
        tot = counts.sum(axis=1)
        ptot = parents.sum(axis=1)
        n_conds = np.array([len(c) for c in conds_list], dtype=float)
        options = dict(m=params["m"], cost=params["cost"])
        if head is None:
            options["n_classes"] = self.K
            scores = np.column_stack([
                np.broadcast_to(self.heuristic(
                    counts[:, k], tot - counts[:, k], totals[k], total - totals[k],
                    parents[:, k], ptot - parents[:, k], counts, **options,
                ), (m,))
                for k in range(self.K)
            ]).astype(float)
            scores[np.isnan(scores)] = -np.inf
            best = scores.max(axis=1)
            tie = scores >= best[:, None] - 1e-12 * np.maximum(1.0, np.abs(best[:, None]))
            heads = np.argmax(np.where(tie, counts, -1.0), axis=1)
            score = scores[np.arange(m), heads]
        else:
            options["n_classes"] = 2
            heads = np.full(m, head, dtype=np.intp)
            score = np.broadcast_to(np.asarray(self.heuristic(
                counts[:, head], tot - counts[:, head], totals[head], total - totals[head],
                parents[:, head], ptot - parents[:, head], counts, **options,
            ), dtype=float), (m,)).copy()
            score[np.isnan(score)] = -np.inf
        p = counts[np.arange(m), heads]
        n = tot - p
        P = totals[heads]
        N = total - P
        if self.stop is None:
            valid = np.ones(m, dtype=bool)
        else:
            valid = np.asarray(self.stop(
                p, n, P, N, counts, n_conds,
                min_coverage=params["min_coverage"], stopping_alpha=params["stopping_alpha"],
                prior=totals, n_candidate_conditions=self.n_conditions,
            ), dtype=bool)
            valid = np.broadcast_to(valid, (m,))
        complete = n <= 1e-12 * max(total, 1e-300)
        if getattr(self.stop, "completes", False):
            complete |= p >= params["purity_threshold"] * (p + n)
        valid = valid & (n_conds > 0) & (p > 0)
        if head is not None:
            # A rule for the target class must be positively associated with it.
            valid &= p * N > n * P
        return [
            _Candidate(conds_list[i], counts[i], int(heads[i]), float(score[i]), float(p[i]),
                       float(n[i]), bool(valid[i]), bool(complete[i]))
            for i in range(m)
        ]

    @staticmethod
    def _order(cands):
        """Indices of candidates, best first: score, then positives, then shorter."""
        if not cands:
            return np.array([], dtype=np.intp)
        score = np.array([c.score for c in cands])
        p = np.array([c.p for c in cands])
        length = np.array([len(c.conds) for c in cands])
        return np.lexsort((np.arange(len(cands)), length, -p, -score))

    # -- refinement --------------------------------------------------------

    def _initial(self, rows, head, totals):
        if self.refiner_specialises:
            return [_Candidate((), totals, head if head is not None else int(np.argmax(totals)),
                               -np.inf, 0.0, 0.0, False, False)]
        eligible = rows & (self.weights > 0)
        if head is not None:
            eligible &= self.y == head
        candidates = np.flatnonzero(eligible)
        if len(candidates) == 0:
            return []
        seed = int(self.rng.choice(candidates))
        conds = self.seeds(seed)
        if not conds:
            return []
        counts = self.Yw[self.covers(conds, rows)].sum(axis=0)
        return self._evaluate([conds], counts[None], totals[None], totals, head)

    def _refine(self, cand, rows):
        if self.refiner_specialises:
            idx = np.flatnonzero(self.covers(cand.conds, rows))
            if len(idx) == 0:
                return [], np.zeros((0, self.K))
            counts = self._coverage_counts(idx)
            tot = counts.sum(axis=1)
            parent_total = float(cand.counts.sum())
            ok = (tot > 0) & (tot < parent_total * (1.0 - 1e-10))
            if cand.head is not None and not self._any_mode:
                ok &= counts[:, cand.head] > 0
            ok[list(cand.conds)] = False
            js = np.flatnonzero(ok)
            return [cand.conds + (int(j),) for j in js], counts[js]
        # Generalise: drop one condition.
        k = len(cand.conds)
        if k <= 1:
            return [], np.zeros((0, self.K))
        idx = np.flatnonzero(rows)
        sub = self.C[np.ix_(idx, list(cand.conds))]
        missing = k - sub.sum(axis=1)
        yw = self.Yw[idx]
        base = yw[missing == 0].sum(axis=0)
        one = missing == 1
        counts = np.tile(base, (k, 1))
        np.add.at(counts, np.argmin(sub[one], axis=1), yw[one])
        return [cand.conds[:i] + cand.conds[i + 1:] for i in range(k)], counts

    # -- search ------------------------------------------------------------

    def search(self, rows, head, start=None):
        """Best rule for ``head`` (or any class when None) on ``rows``: (conds, head) or None."""
        if not rows.any():
            return None
        totals = self.Yw[rows].sum(axis=0)
        if totals.sum() <= 0:
            return None
        self._any_mode = head is None
        if start is None:
            beam = self._initial(rows, head, totals)
        else:
            counts = self.Yw[self.covers(start, rows)].sum(axis=0)
            beam = self._evaluate([tuple(start)], counts[None], totals[None], totals, head)
        if not beam:
            return None
        strategy = self.strategy
        hill = strategy == "hill_climbing"
        width = 1 if hill else (self.params["beam_width"] if strategy == "beam" else None)
        max_conds = self.params["max_conditions"]
        if strategy == "exhaustive" and max_conds is None:
            max_conds = 2
        prunes = getattr(self.stop, "prunes_search", False)

        best = None
        for c in beam:
            if c.valid and (best is None or self._order([c, best])[0] == 0):
                best = c
        current = beam[0]
        seen = {frozenset(c.conds) for c in beam}
        while True:
            conds_list, counts_list, parents = [], [], []
            for c in beam:
                if self.refiner_specialises:
                    if c.complete or (max_conds is not None and len(c.conds) >= max_conds):
                        continue
                new_conds, new_counts = self._refine(c, rows)
                for cl, cc in zip(new_conds, new_counts):
                    key = frozenset(cl)
                    if key in seen:
                        continue
                    seen.add(key)
                    conds_list.append(cl)
                    counts_list.append(cc)
                    parents.append(c.counts)
            if not conds_list:
                break
            cands = self._evaluate(conds_list, np.array(counts_list), np.array(parents), totals,
                                   head)
            order = self._order(cands)
            if hill:
                nxt = next((cands[i] for i in order if cands[i].valid), None)
                if nxt is None:
                    break
                if not self.refiner_specialises and current.valid and \
                        nxt.score < current.score - 1e-12:
                    break
                current = nxt
                beam = [nxt]
                continue
            for i in order:
                if cands[i].valid:
                    if best is None or self._order([cands[i], best])[0] == 0:
                        best = cands[i]
                    break
            kept = [cands[i] for i in order if not (prunes and not cands[i].valid)]
            beam = kept if width is None else kept[:width]
            if not beam:
                break
        if hill:
            result = current if current.valid else None
        else:
            result = best
        if result is None:
            return None
        return tuple(result.conds), result.head

    # -- covering ----------------------------------------------------------

    def _split(self, rows):
        """Random stratified grow / prune split of ``rows``."""
        prune = np.zeros_like(rows)
        fraction = self.params["prune_fraction"]
        for k in range(self.K):
            idx = np.flatnonzero(rows & (self.y == k))
            n_prune = int(round(fraction * len(idx)))
            if n_prune and n_prune < len(idx):
                prune[self.rng.choice(idx, n_prune, replace=False)] = True
        return rows & ~prune, prune

    def _grow_prune(self, rows, head, start=None):
        if self.rule_prune is not None:
            grow, prune = self._split(rows)
        else:
            grow, prune = rows, None
        found = self.search(grow, head, start)
        if found is None:
            return None, None, grow, prune
        conds, head = found
        if prune is not None and prune.any():
            pruned = tuple(self.rule_prune(self, conds, head, prune))
            # Pruning optimises a metric on the prune set only; a pruned rule that is no
            # longer positively associated with its class on all of ``rows`` (or empty) would
            # mislead the theory, so the grown rule is kept instead.
            if pruned and self._associated(pruned, head, rows):
                conds = pruned
        return conds, head, grow, prune

    def _associated(self, conds, head, rows):
        """Whether the rule covers its class at a higher rate than the class prior in ``rows``."""
        weights = self.weights * rows
        covered = self.covers(conds, rows)
        P = float(self.Yw[rows, head].sum())
        total = float(weights.sum())
        p = float(self.Yw[covered, head].sum())
        n = float(weights[covered].sum()) - p
        return p > 0 and p * (total - P) > n * P

    def grow_and_prune(self, rows, head, start=None):
        conds, _, _, _ = self._grow_prune(rows, head, start)
        return conds

    def _remaining(self, rules, rows, head):
        covered = self.cover_any(rules, rows)
        if self.remove_covered_negatives:
            return rows & ~covered
        return rows & ~(covered & (self.y == head))

    def cover_class(self, head, class_rows, rules=None):
        """Covering loop for one class: add rules until its positives are covered."""
        rules = list(rules or [])
        state = {"rules": rules, "class_rows": class_rows}
        pos = self.Yw[:, head]
        while True:
            active = self._remaining(rules, class_rows, head)
            if pos[active].sum() <= 0:
                break
            conds, _, grow, prune = self._grow_prune(active, head)
            if not conds:
                break
            if pos[self.covers(conds, active)].sum() <= 0:
                break
            state["grow_rows"], state["prune_rows"] = grow, prune
            if self.theory_stop is not None and self.theory_stop(self, conds, head, state):
                break
            rules.append(conds)
        return rules

    def learn(self):
        """All rules as a list of ``(conds, head)``, in prediction order for decision lists."""
        n = len(self.y)
        all_rows = self.weights > 0
        class_totals = self.Yw.sum(axis=0)
        present = np.flatnonzero(class_totals > 0)
        out = []
        if self.model_type == "ordered":
            rows = all_rows.copy()
            state = {"rules": [], "class_rows": all_rows}
            while True:
                totals = self.Yw[rows].sum(axis=0)
                if np.count_nonzero(totals > 0) <= 1:
                    break
                conds, head, grow, prune = self._grow_prune(rows, None)
                if not conds:
                    break
                covered = self.covers(conds, rows)
                if self.weights[covered].sum() <= 0:
                    break
                state["grow_rows"], state["prune_rows"] = grow, prune
                if self.theory_stop is not None and self.theory_stop(self, conds, head, state):
                    break
                state["rules"].append(conds)
                out.append((conds, head))
                rows &= ~covered
            return out
        if self.model_type == "frequency_ordered":
            order = present[np.lexsort((present, class_totals[present]))]
            rows = all_rows.copy()
            for head in order[:-1]:
                if self.Yw[rows, head].sum() <= 0:
                    continue
                rules = self.cover_class(head, rows.copy())
                if self.post is not None and rules:
                    rules = self.post(self, rules, head, rows.copy())
                out.extend((r, int(head)) for r in rules)
                rows &= ~(self.y == head) & ~self.cover_any(rules, rows)
            return out
        # unordered
        if len(present) <= 1:
            return out
        for head in present:
            rules = self.cover_class(int(head), all_rows.copy())
            if self.post is not None and rules:
                rules = self.post(self, rules, int(head), all_rows.copy())
            out.extend((r, int(head)) for r in rules)
        del n
        return out


# ---------------------------------------------------------------------------
# Estimator
# ---------------------------------------------------------------------------


class WhiBoRuleClassifier(ClassifierMixin, BaseEstimator):
    """White-box separate-and-conquer rule learner built from reusable components.

    The learner follows the generic separate-and-conquer algorithm surveyed
    by Fürnkranz (1999): rules are learned one at a time by searching the
    space of conjunctions of conditions, and the examples a rule covers are
    removed before the next rule is learned. Every sub-problem is a
    parameter taking a component name (see :mod:`pywhibo.rules`), so CN2,
    RIPPER, IREP, FOIL and PRISM style learners - and their combinations -
    are one parameter change apart.

    Parameters
    ----------
    refinement : {"top_down", "bottom_up"}, default="top_down"
        *Refinement operator*: specialise the empty rule, or generalise the
        most specific rule covering a random seed example by dropping
        conditions.
    search_strategy : {"hill_climbing", "beam", "exhaustive"}, default="beam"
        *Search strategy*. Hill climbing returns the last rule of its path;
        beam and exhaustive search return the best rule seen.
    beam_width : int, default=5
        Beam width of ``search_strategy="beam"``.
    max_conditions : int, default=None
        Largest number of conditions of a rule (top-down refinement).
        ``search_strategy="exhaustive"`` uses 2 when unset.
    search_heuristic : str or callable, default="laplace"
        *Search heuristic*: ``"precision"``, ``"laplace"``, ``"m_estimate"``,
        ``"foil_gain"``, ``"wracc"``, ``"correlation"``, ``"entropy"``,
        ``"ccp"``, ``"accuracy"`` or ``"relative_cost"``.
    m : float, default=2.0
        Parameter of the m-estimate.
    cost : float, default=0.5
        Parameter of the relative cost metric.
    rule_stopping : str, callable or None, default="likelihood_ratio"
        *Rule stopping* (pre-pruning): ``"min_coverage"``,
        ``"likelihood_ratio"`` (CN2 significance), ``"mdl"`` or ``"purity"``.
    stopping_alpha : float, default=0.05
        Significance level of the likelihood-ratio test.
    min_coverage : float, default=2
        Minimal (weighted) positives of ``rule_stopping="min_coverage"``.
    purity_threshold : float, default=0.9
        Precision at which ``rule_stopping="purity"`` stops refining.
    rule_pruning : str, callable or None, default=None
        *Rule pruning* on a random pruning set: ``"rep"``, ``"irep"`` or
        ``"ripper"``.
    prune_fraction : float, default=1/3
        Share of the current examples held out to prune each rule.
    theory_stopping : str, callable or None, default=None
        *Theory stopping*: ``"max_rules"``, ``"accuracy_on_prune_set"`` (IREP)
        or ``"mdl"`` (RIPPER).
    max_rules : int, default=None
        Limit of ``theory_stopping="max_rules"`` (per class; for
        ``model_type="ordered"`` per model).
    mdl_slack : float, default=64
        Bits over the minimal description length tolerated by
        ``theory_stopping="mdl"``.
    post_processing : str, callable or None, default=None
        *Post-processing*: ``"ripper_optimization"`` (not applied to
        ``model_type="ordered"``).
    optimization_rounds : int, default=2
        Rounds of the RIPPER optimisation.
    model_type : {"frequency_ordered", "ordered", "unordered"}, default="unordered"
        *Model type / class order*: RIPPER-style decision list over classes
        by increasing frequency, CN2 ordered decision list, or CN2
        unordered rule set.
    conflict_resolution : {"coverage", "laplace"}, default="coverage"
        For unordered rule sets: sum the class distributions of all firing
        rules, or use the firing rule with the best Laplace accuracy.
    default_rule : {"uncovered", "majority"}, default="uncovered"
        Class distribution of the default rule: training cases no rule
        covers, or the whole training set.
    max_thresholds : int, default=32
        At most this many candidate thresholds (quantiles of the midpoints
        between distinct values) per numerical feature.
    negated_conditions : bool, default=False
        Also use ``feature != value`` conditions for categorical features.
    categorical_features : "auto", None, array-like of int, str or bool, default="auto"
        Which features are categorical (as in ``WhiBoTreeClassifier``).
    random_state : int, RandomState instance or None, default=None
        Seeds bottom-up refinement and grow/prune splits.

    Attributes
    ----------
    classes_ : ndarray of shape (n_classes,)
    rules_ : list of Rule
        The learned rules (in prediction order for decision lists).
    default_rule_ : Rule
        Rule without conditions applied when no rule fires.
    n_rules_ : int
    categorical_features_ : ndarray of bool
    categories_ : list

    Examples
    --------
    >>> from sklearn.datasets import load_iris
    >>> from pywhibo.rules import WhiBoRuleClassifier
    >>> X, y = load_iris(return_X_y=True)
    >>> clf = WhiBoRuleClassifier.from_preset("ripper", random_state=0).fit(X, y)
    >>> clf.score(X, y) > 0.9
    True
    """

    _whibo_family = "rules"
    _search_parameters = {"max_conditions": [None, 2, 3, 5], "max_thresholds": [8, 16, 32]}

    def __init__(
        self,
        refinement="top_down",
        search_strategy="beam",
        beam_width=5,
        max_conditions=None,
        search_heuristic="laplace",
        m=2.0,
        cost=0.5,
        rule_stopping="likelihood_ratio",
        stopping_alpha=0.05,
        min_coverage=2,
        purity_threshold=0.9,
        rule_pruning=None,
        prune_fraction=1 / 3,
        theory_stopping=None,
        max_rules=None,
        mdl_slack=64,
        post_processing=None,
        optimization_rounds=2,
        model_type="unordered",
        conflict_resolution="coverage",
        default_rule="uncovered",
        max_thresholds=32,
        negated_conditions=False,
        categorical_features="auto",
        random_state=None,
    ):
        self.refinement = refinement
        self.search_strategy = search_strategy
        self.beam_width = beam_width
        self.max_conditions = max_conditions
        self.search_heuristic = search_heuristic
        self.m = m
        self.cost = cost
        self.rule_stopping = rule_stopping
        self.stopping_alpha = stopping_alpha
        self.min_coverage = min_coverage
        self.purity_threshold = purity_threshold
        self.rule_pruning = rule_pruning
        self.prune_fraction = prune_fraction
        self.theory_stopping = theory_stopping
        self.max_rules = max_rules
        self.mdl_slack = mdl_slack
        self.post_processing = post_processing
        self.optimization_rounds = optimization_rounds
        self.model_type = model_type
        self.conflict_resolution = conflict_resolution
        self.default_rule = default_rule
        self.max_thresholds = max_thresholds
        self.negated_conditions = negated_conditions
        self.categorical_features = categorical_features
        self.random_state = random_state

    @classmethod
    def from_preset(cls, name, **overrides):
        """Classic learner: ``"cn2_ordered"``, ``"cn2_unordered"``, ``"ripper"``, ``"irep"``,
        ``"foil"`` or ``"prism"`` (see the README for how close each one is)."""
        key = name.strip().lower().replace("-", "_").replace(" ", "_")
        if key not in RULE_PRESETS:
            raise ValueError(f"Unknown preset {name!r}. Available: {sorted(RULE_PRESETS)}.")
        return cls(**{**RULE_PRESETS[key], **overrides})

    # ------------------------------------------------------------------
    # Input handling
    # ------------------------------------------------------------------

    def _resolve_categorical(self, spec, n_features):
        if spec is None:
            return np.zeros(n_features, dtype=bool)
        spec = np.asarray(spec)
        if spec.dtype == bool:
            if spec.shape != (n_features,):
                raise ValueError(
                    f"categorical_features mask has shape {spec.shape}, expected ({n_features},)."
                )
            return spec.copy()
        mask = np.zeros(n_features, dtype=bool)
        for item in spec.ravel():
            if isinstance(item, str):
                names = getattr(self, "feature_names_in_", None)
                if names is None or item not in list(names):
                    raise ValueError(f"categorical feature {item!r} is not a column name of X.")
                mask[list(names).index(item)] = True
            elif isinstance(item, numbers.Integral):
                if not -n_features <= item < n_features:
                    raise ValueError(f"categorical feature index {item} is out of range.")
                mask[item] = True
            else:
                raise ValueError(f"Invalid categorical feature specification {item!r}.")
        return mask

    def _encode(self, X_obj, reset):
        n, d = X_obj.shape
        out = np.empty((n, d), dtype=np.float64)
        if reset:
            self._category_maps = [None] * d
            self.categories_ = [None] * d
        for j in range(d):
            col = X_obj[:, j]
            if self.categorical_features_[j]:
                if reset:
                    values = list(dict.fromkeys(v for v in col.tolist() if not _is_missing(v)))
                    try:
                        values = sorted(values)
                    except TypeError:
                        values = sorted(values, key=str)
                    self.categories_[j] = np.array(values, dtype=object)
                    self._category_maps[j] = {v: i for i, v in enumerate(values)}
                mapping = self._category_maps[j]
                out[:, j] = [-1 if _is_missing(v) else mapping.get(v, -1) for v in col.tolist()]
            else:
                try:
                    out[:, j] = col.astype(np.float64)
                except (TypeError, ValueError) as exc:
                    raise ValueError(
                        f"Feature {j} is not numerical; declare it in categorical_features. ({exc})"
                    ) from None
                if np.isinf(out[:, j]).any():
                    raise ValueError(f"Input X contains infinity in feature {j}.")
        return out

    def _validate_X(self, X, y=None, reset=True):
        if reset:
            auto = None
            if isinstance(self.categorical_features, str):
                if self.categorical_features != "auto":
                    raise ValueError("categorical_features must be 'auto', None, or a list/mask.")
                dtypes = getattr(X, "dtypes", None)
                if dtypes is not None and hasattr(X, "columns"):
                    auto = np.array([getattr(dt, "kind", "O") in "OSUb" for dt in dtypes],
                                    dtype=bool)
                any_cat = auto is not None and bool(auto.any())
            else:
                any_cat = self.categorical_features is not None
        else:
            any_cat = bool(self.categorical_features_.any())
        kwargs = (dict(dtype=None, ensure_all_finite=False) if any_cat
                  else dict(dtype=np.float64, ensure_all_finite="allow-nan"))
        if reset:
            X_val, y = validate_data(self, X, y, reset=True, **kwargs)
            if isinstance(self.categorical_features, str):
                self.categorical_features_ = (
                    auto if auto is not None else np.zeros(X_val.shape[1], dtype=bool)
                )
            else:
                self.categorical_features_ = self._resolve_categorical(
                    self.categorical_features, X_val.shape[1]
                )
        else:
            X_val = validate_data(self, X, reset=False, **kwargs)
        if self.categorical_features_.any():
            X_val = self._encode(np.asarray(X_val, dtype=object), reset)
        elif reset:
            self.categories_ = [None] * X_val.shape[1]
        return X_val, y

    def _check_params(self):
        def integer(name, value, low, allow_none=False):
            if allow_none and value is None:
                return
            if not isinstance(value, numbers.Integral) or isinstance(value, bool) or value < low:
                raise ValueError(f"{name} must be an integer >= {low}, got {value!r}.")

        integer("beam_width", self.beam_width, 1)
        integer("max_conditions", self.max_conditions, 1, allow_none=True)
        integer("max_rules", self.max_rules, 1, allow_none=True)
        integer("optimization_rounds", self.optimization_rounds, 1)
        integer("max_thresholds", self.max_thresholds, 1)
        if not 0.0 < self.prune_fraction < 1.0:
            raise ValueError("prune_fraction must be in (0, 1).")
        if not 0.0 < self.stopping_alpha < 1.0:
            raise ValueError("stopping_alpha must be in (0, 1).")
        if not 0.0 < self.purity_threshold <= 1.0:
            raise ValueError("purity_threshold must be in (0, 1].")
        if self.m < 0 or self.min_coverage < 0 or self.mdl_slack < 0:
            raise ValueError("m, min_coverage and mdl_slack must be >= 0.")
        if self.conflict_resolution not in CONFLICT_RESOLUTION:
            raise ValueError(f"conflict_resolution must be one of {CONFLICT_RESOLUTION}.")
        for registry, value in (
            (REFINEMENT, self.refinement), (SEARCH_STRATEGY, self.search_strategy),
            (MODEL_TYPE, self.model_type), (DEFAULT_RULE, self.default_rule),
        ):
            if not isinstance(value, str):
                raise ValueError(f"{registry.parameter} must be a component name.")
            registry.canonical(value)
        SEARCH_HEURISTIC.get(self.search_heuristic)
        for registry, value in (
            (RULE_STOPPING, self.rule_stopping), (RULE_PRUNING, self.rule_pruning),
            (THEORY_STOPPING, self.theory_stopping), (POST_PROCESSING, self.post_processing),
        ):
            if value is not None:
                registry.get(value)

    # ------------------------------------------------------------------
    # Conditions
    # ------------------------------------------------------------------

    def _build_conditions(self, X, w):
        features, ops, values = [], [], []
        seed_info = []  # per feature: ("cat", {code: cond}) or ("num", thresholds, le0, gt0)
        used = w > 0
        for j in range(X.shape[1]):
            col = X[used, j]
            if self.categorical_features_[j]:
                codes = np.unique(col[col >= 0]).astype(int)
                eq = {}
                for v in codes:
                    eq[int(v)] = len(features)
                    features.append(j), ops.append(_EQ), values.append(float(v))
                if self.negated_conditions and len(codes) > 2:
                    for v in codes:
                        features.append(j), ops.append(_NE), values.append(float(v))
                seed_info.append(("cat", eq))
                continue
            uniq = np.unique(col[np.isfinite(col)])
            if len(uniq) < 2:
                seed_info.append(("num", np.array([]), 0, 0))
                continue
            mids = uniq[:-1] + (uniq[1:] - uniq[:-1]) / 2.0
            mids = np.where(mids >= uniq[1:], uniq[:-1], mids)
            if len(mids) > self.max_thresholds:
                pick = np.unique(np.round(np.linspace(0, len(mids) - 1, self.max_thresholds)))
                mids = mids[pick.astype(int)]
            le0 = len(features)
            for t in mids:
                features.append(j), ops.append(_LE), values.append(float(t))
            gt0 = len(features)
            for t in mids:
                features.append(j), ops.append(_GT), values.append(float(t))
            seed_info.append(("num", mids, le0, gt0))
        self._cond_feature = np.array(features, dtype=np.intp)
        self._cond_op = np.array(ops, dtype=np.intp)
        self._cond_value = np.array(values, dtype=float)
        self._seed_info = seed_info

    def _condition_table(self, X, conds=None):
        conds = np.arange(len(self._cond_feature)) if conds is None else np.asarray(conds)
        out = np.zeros((X.shape[0], len(conds)), dtype=bool)
        for i, c in enumerate(conds):
            out[:, i] = self._condition_mask(X, int(c))
        return out

    def _condition_mask(self, X, c):
        col = X[:, self._cond_feature[c]]
        op, v = self._cond_op[c], self._cond_value[c]
        with np.errstate(invalid="ignore"):
            if op == _LE:
                return col <= v
            if op == _GT:
                return col > v
            if op == _EQ:
                return col == v
            return (col >= 0) & (col != v)

    def _seed_conditions(self, X):
        def seed(row):
            conds = []
            for j, info in enumerate(self._seed_info):
                x = X[row, j]
                if info[0] == "cat":
                    c = info[1].get(int(x)) if x >= 0 else None
                    if c is not None:
                        conds.append(c)
                    continue
                thresholds, le0, gt0 = info[1], info[2], info[3]
                if len(thresholds) == 0 or not np.isfinite(x):
                    continue
                upper = int(np.searchsorted(thresholds, x, side="left"))  # first t >= x
                if upper < len(thresholds):
                    conds.append(le0 + upper)
                if upper > 0:
                    conds.append(gt0 + upper - 1)  # largest t < x
            return tuple(conds)

        return seed

    def _make_condition(self, c):
        j = int(self._cond_feature[c])
        names = getattr(self, "feature_names_in_", None)
        name = str(names[j]) if names is not None else f"feature_{j}"
        op = int(self._cond_op[c])
        value = self._cond_value[c]
        if op in (_EQ, _NE):
            value = self.categories_[j][int(value)]
        else:
            value = float(value)
        return Condition(j, _OPS[op], value, name)

    # ------------------------------------------------------------------
    # Fitting
    # ------------------------------------------------------------------

    def fit(self, X, y, sample_weight=None):
        """Learn the rules from ``X`` and ``y``."""
        self._check_params()
        X, y = self._validate_X(X, y, reset=True)
        check_classification_targets(y)
        self.classes_, y_enc = np.unique(y, return_inverse=True)
        n_classes = len(self.classes_)
        w = _check_sample_weight(sample_weight, X, dtype=np.float64)
        if (w < 0).any():
            raise ValueError("sample_weight must be non-negative.")
        self._build_conditions(X, w)
        C = self._condition_table(X)
        params = {k: v for k, v in self.get_params(deep=False).items()}
        learner = _Learner(C, y_enc, n_classes, w, self._seed_conditions(X), params,
                           check_random_state(self.random_state))
        learned = learner.learn()

        kind = "set" if MODEL_TYPE.get(self.model_type) == "unordered" else "list"
        self._model_kind = kind
        Yw = learner.Yw
        remaining = np.ones(len(y_enc), dtype=bool)
        any_cover = np.zeros(len(y_enc), dtype=bool)
        rules, rule_conds = [], []
        for conds, head in learned:
            covered = learner.covers(conds)
            if kind == "list":
                covered &= remaining
                remaining &= ~covered
            any_cover |= covered
            counts = Yw[covered].sum(axis=0)
            rules.append(Rule(
                tuple(self._make_condition(c) for c in conds), self.classes_[head], int(head),
                counts, _rule_proba(counts, head),
            ))
            rule_conds.append(np.array(conds, dtype=np.intp))
        prior = Yw.sum(axis=0)
        uncovered = Yw[~any_cover].sum(axis=0)
        if DEFAULT_RULE.get(self.default_rule) == "uncovered" and uncovered.sum() > 0:
            default_counts = uncovered
        else:
            default_counts = prior
        head = int(np.argmax(default_counts))
        self.default_rule_ = Rule((), self.classes_[head], head, default_counts,
                                  _rule_proba(default_counts, None))
        self.rules_ = rules
        self._rule_conds = rule_conds
        self.n_rules_ = len(rules)
        return self

    # ------------------------------------------------------------------
    # Prediction
    # ------------------------------------------------------------------

    def _fires(self, X):
        """Boolean matrix (n_samples, n_rules): which rules cover each sample."""
        out = np.zeros((X.shape[0], len(self._rule_conds)), dtype=bool)
        cache = {}
        for r, conds in enumerate(self._rule_conds):
            mask = np.ones(X.shape[0], dtype=bool)
            for c in conds:
                c = int(c)
                if c not in cache:
                    cache[c] = self._condition_mask(X, c)
                mask &= cache[c]
            out[:, r] = mask
        return out

    def predict_proba(self, X):
        """Class probabilities from the rule(s) covering each sample."""
        check_is_fitted(self)
        X, _ = self._validate_X(X, reset=False)
        fires = self._fires(X)
        n = X.shape[0]
        proba = np.tile(self.default_rule_.proba, (n, 1))
        if not self.rules_:
            return proba
        if self._model_kind == "list":
            first = np.argmax(fires, axis=1)
            hit = fires.any(axis=1)
            table = np.array([r.proba for r in self.rules_])
            proba[hit] = table[first[hit]]
            return proba
        hit = fires.any(axis=1)
        if self.conflict_resolution == "coverage":
            counts = fires.astype(float) @ np.array([r.counts for r in self.rules_])
            k = len(self.classes_)
            summed = (counts + 1.0) / (counts.sum(axis=1, keepdims=True) + k)
            proba[hit] = summed[hit]
        else:
            quality = np.array([r.proba[r.class_index] for r in self.rules_])
            best = np.argmax(np.where(fires, quality[None, :], -np.inf), axis=1)
            table = np.array([r.proba for r in self.rules_])
            proba[hit] = table[best[hit]]
        return proba

    def predict(self, X):
        """Most probable class of each sample."""
        proba = self.predict_proba(X)
        return self.classes_[np.argmax(proba, axis=1)]

    # ------------------------------------------------------------------
    # Inspection
    # ------------------------------------------------------------------

    def export_text(self):
        """The rules as text (decision lists in order, then the default rule)."""
        check_is_fitted(self)
        lines = []
        for i, rule in enumerate(self.rules_, 1):
            prefix = "ELSE " if self._model_kind == "list" and i > 1 else ""
            lines.append(f"{i:>3}: {prefix}{rule}")
        counts = ", ".join(f"{c:g}" for c in self.default_rule_.counts)
        word = "ELSE" if self._model_kind == "list" and self.rules_ else "DEFAULT"
        lines.append(f"{'':>3}  {word} class = {self.default_rule_.prediction}  [{counts}]")
        return "\n".join(lines)

    def __sklearn_tags__(self):
        tags = super().__sklearn_tags__()
        tags.input_tags.allow_nan = True
        tags.input_tags.categorical = True
        return tags
