"""Reusable components (RCs) of the generic separate-and-conquer rule learner.

The decomposition follows Fürnkranz (1999), "Separate-and-Conquer Rule
Learning", Artificial Intelligence Review 13:3-54. A covering loop learns
one rule at a time and removes the examples it covers. The parts are:

* Refinement operator  - ``top_down`` (specialise) or ``bottom_up`` (generalise a seed)
* Search strategy      - ``hill_climbing``, ``beam``, ``exhaustive``
* Search heuristic     - ``precision``, ``laplace``, ``m_estimate``, ``foil_gain``,
                         ``wracc``, ``correlation``, ``entropy``, ``ccp``,
                         ``accuracy``, ``relative_cost``
* Rule stopping        - ``min_coverage``, ``likelihood_ratio``, ``mdl``, ``purity``
* Rule pruning         - ``rep``, ``irep``, ``ripper``
* Theory stopping      - ``max_rules``, ``accuracy_on_prune_set``, ``mdl``
* Post-processing      - ``ripper_optimization``
* Model type           - ``frequency_ordered`` (RIPPER), ``ordered`` (CN2),
                         ``unordered`` (CN2 unordered, PRISM)
* Default rule         - ``uncovered``, ``majority``

Search heuristics share the signature::

    score = heuristic(p, n, P, N, p0, n0, counts, **options)

where ``p``/``n`` are the (weighted) positive/negative examples a candidate
rule covers, ``P``/``N`` the positives/negatives of the current training
set, ``p0``/``n0`` those of the rule being refined, ``counts`` the full
class distribution covered by each candidate (shape ``(m, n_classes)``)
and ``options`` holds ``n_classes``, ``m`` and ``cost``. All are arrays of
one value per candidate; larger scores are better.

Rule stopping components share the signature::

    valid = criterion(p, n, P, N, counts, n_conditions, **options)

and return a boolean mask of the candidates that may become a rule.
"""

from __future__ import annotations

import numpy as np
from scipy import stats
from scipy.special import gammaln, xlogy

from .._registry import Registry

_EPS = 1e-12


def _div(num, den, fill=0.0):
    num, den = np.broadcast_arrays(np.asarray(num, float), np.asarray(den, float))
    out = np.full(num.shape, fill, dtype=float)
    np.divide(num, den, out=out, where=np.abs(den) > _EPS)
    return out


# ---------------------------------------------------------------------------
# Search heuristics
# ---------------------------------------------------------------------------


def precision(p, n, P, N, p0, n0, counts, **_):
    """Share of positives among the covered examples, ``p / (p + n)``."""
    return _div(p, p + n)


def laplace(p, n, P, N, p0, n0, counts, n_classes=2, **_):
    """Laplace estimate ``(p + 1) / (p + n + k)``."""
    return (p + 1.0) / (p + n + n_classes)


def m_estimate(p, n, P, N, p0, n0, counts, m=2.0, **_):
    """m-estimate ``(p + m P / (P + N)) / (p + n + m)``."""
    prior = _div(P, P + N)
    return (p + m * prior) / (p + n + m)


def foil_gain(p, n, P, N, p0, n0, counts, **_):
    """FOIL information gain ``p (log2 p/(p+n) - log2 p0/(p0+n0))``."""
    new = np.log2(np.maximum(_div(p, p + n), _EPS))
    old = np.log2(np.maximum(_div(p0, p0 + n0), _EPS))
    return np.where(p > 0, p * (new - old), -np.inf)


def wracc(p, n, P, N, p0, n0, counts, **_):
    """Weighted relative accuracy ``(p + n)/(P + N) * (p/(p + n) - P/(P + N))``."""
    return _div(p + n, P + N) * (_div(p, p + n) - _div(P, P + N))


def correlation(p, n, P, N, p0, n0, counts, **_):
    """Phi correlation between covering a case and the case being positive."""
    num = p * N - P * n
    den = np.sqrt(np.maximum(P * N * (p + n) * (P + N - p - n), 0.0))
    return _div(num, den)


def entropy(p, n, P, N, p0, n0, counts, **_):
    """Negative entropy (bits) of the class distribution covered by the rule (CN2)."""
    counts = np.asarray(counts, dtype=float)
    total = counts.sum(axis=-1, keepdims=True)
    probs = _div(counts, total)
    return xlogy(probs, probs).sum(axis=-1) / np.log(2)


def ccp(p, n, P, N, p0, n0, counts, **_):
    """Class Confidence Proportion ``(p/P) / (p/P + n/N)``; insensitive to class priors."""
    cc_pos = _div(p, P)
    cc_neg = _div(n, N)
    return _div(cc_pos, cc_pos + cc_neg)


def accuracy(p, n, P, N, p0, n0, counts, **_):
    """Accuracy of the rule as a one-rule theory, ``(p + N - n) / (P + N)``."""
    return _div(p + N - n, P + N)


def relative_cost(p, n, P, N, p0, n0, counts, cost=0.5, **_):
    """Relative cost metric ``cost * p/P - (1 - cost) * n/N``."""
    return cost * _div(p, P) - (1.0 - cost) * _div(n, N)


SEARCH_HEURISTIC = Registry("search heuristic", family="rules", parameter="search_heuristic")
SEARCH_HEURISTIC.add(
    "precision", precision, ("confidence", "purity_measure"),
    description="Share of positives among covered examples.",
    source="PRISM", reference="Cendrowska (1987), Int. J. Man-Machine Studies 27:349-370.",
)
SEARCH_HEURISTIC.add(
    "laplace", laplace, ("laplace_estimate",),
    description="Laplace-corrected precision (p + 1) / (p + n + k).",
    source="CN2 unordered", reference="Clark & Boswell (1991), EWSL, pp. 151-163.",
)
SEARCH_HEURISTIC.add(
    "m_estimate", m_estimate, ("m",),
    description="Precision shrunk towards the class prior with weight m.",
    source="Cestnik (1990)", reference="Cestnik (1990), ECAI, pp. 147-149; "
                                       "Džeroski, Cestnik & Petrovski (1993).",
    search={"m": [1.0, 2.0, 5.0, 10.0, 22.466]},
)
SEARCH_HEURISTIC.add(
    "foil_gain", foil_gain, ("foil", "information_gain"),
    description="FOIL information gain of the refinement over the rule being refined.",
    source="FOIL / RIPPER", reference="Quinlan (1990), Machine Learning 5:239-266.",
)
SEARCH_HEURISTIC.add(
    "wracc", wracc, ("weighted_relative_accuracy",),
    description="Coverage times the gain in precision over the prior.",
    source="CN2-SD", reference="Lavrač, Flach & Zupan (1999), ILP; Lavrač et al. (2004), JMLR 5.",
)
SEARCH_HEURISTIC.add(
    "correlation", correlation, ("phi",),
    description="Phi coefficient between coverage and the target class.",
    source="Fossil", reference="Fürnkranz (1994), ECML, pp. 101-117.",
)
SEARCH_HEURISTIC.add(
    "entropy", entropy, ("cn2_entropy",),
    description="Negative entropy of the covered class distribution.",
    source="CN2", reference="Clark & Niblett (1989), Machine Learning 3:261-283.",
)
SEARCH_HEURISTIC.add(
    "ccp", ccp, ("class_confidence_proportion",),
    description="Class confidence proportion (p/P) / (p/P + n/N); insensitive to class "
                "imbalance.",
    source="CCPDT", reference="Liu, Chawla, Cieslak & Chawla (2010), SIAM SDM, pp. 766-777.",
)
SEARCH_HEURISTIC.add(
    "accuracy", accuracy, ("acc",),
    description="Accuracy of the rule as a one-rule theory, (p + N - n) / (P + N).",
    source="Fürnkranz (1999)", reference="Fürnkranz (1999), AI Review 13:3-54.",
)
SEARCH_HEURISTIC.add(
    "relative_cost", relative_cost, ("cost",),
    description="cost * p/P - (1 - cost) * n/N.",
    source="Fürnkranz (1999)", reference="Fürnkranz & Flach (2005), Machine Learning 58:39-77.",
    search={"cost": [0.3, 0.5, 0.7]},
)

#: Heuristics that compare a refinement with the rule it refines; best-seen
#: selection across rule lengths is meaningless for them.
RELATIVE_HEURISTICS = {"foil_gain"}


# ---------------------------------------------------------------------------
# Rule stopping (pre-pruning of single rules)
# ---------------------------------------------------------------------------


def min_coverage(p, n, P, N, counts, n_conditions, min_coverage=2.0, **_):
    """The rule must cover at least ``min_coverage`` (weighted) positives."""
    return p >= min_coverage - _EPS


min_coverage.prunes_search = True  # cover cannot grow by specialising


def likelihood_ratio(p, n, P, N, counts, n_conditions, stopping_alpha=0.05, prior=None, **_):
    """CN2 significance test: likelihood-ratio statistic of the covered class distribution.

    ``LRS = 2 sum_k f_k ln(f_k / e_k)`` with ``e_k`` the expected counts under
    the class distribution of the current training set; the rule is valid if
    its p-value (chi-square with ``k - 1`` degrees of freedom) is below
    ``stopping_alpha``.
    """
    counts = np.asarray(counts, dtype=float)
    prior = np.asarray(prior, dtype=float)
    prior = prior / prior.sum()
    expected = counts.sum(axis=-1, keepdims=True) * prior
    stat = 2.0 * (xlogy(counts, counts) - xlogy(counts, np.where(expected > 0, expected, 1.0)))
    stat = np.maximum(stat.sum(axis=-1), 0.0)
    dof = max(int(np.count_nonzero(prior)) - 1, 1)
    return stats.chi2.sf(stat, dof) < stopping_alpha


def _binary_entropy(q):
    q = np.clip(q, 0.0, 1.0)
    return -(xlogy(q, q) + xlogy(1 - q, 1 - q)) / np.log(2)


def mdl_rule(p, n, P, N, counts, n_conditions, n_candidate_conditions=2, **_):
    """Encoding-length criterion: the rule must save more bits than it costs.

    Approximation in the spirit of FOIL/RIPPER: the labels of the ``p + n``
    covered cases cost ``(p + n) H(P / (P + N))`` bits without the rule and
    ``(p + n) H(p / (p + n))`` bits with it; the rule itself costs
    ``n_conditions * log2(n_candidate_conditions)`` bits.
    """
    saved = (p + n) * (_binary_entropy(_div(P, P + N)) - _binary_entropy(_div(p, p + n)))
    cost = n_conditions * np.log2(max(n_candidate_conditions, 2))
    return saved > cost


def purity(p, n, P, N, counts, n_conditions, **_):
    """Every candidate is valid; refinement stops once precision reaches ``purity_threshold``."""
    return np.ones(np.shape(p), dtype=bool)


purity.completes = True  # refinement stops at precision >= purity_threshold

RULE_STOPPING = Registry("rule stopping", family="rules", parameter="rule_stopping",
                         optional=True)
RULE_STOPPING.add(
    "min_coverage", min_coverage, ("coverage",),
    description="A rule must cover at least min_coverage positive examples.",
    source="Fürnkranz (1999)", reference="Fürnkranz (1999), AI Review 13:3-54.",
    search={"min_coverage": [1, 2, 5]},
)
RULE_STOPPING.add(
    "likelihood_ratio", likelihood_ratio, ("significance", "lrs"),
    description="A rule must be significant by CN2's likelihood-ratio test.",
    source="CN2", reference="Clark & Niblett (1989), Machine Learning 3:261-283.",
    search={"stopping_alpha": [0.01, 0.05, 0.1]},
)
RULE_STOPPING.add(
    "mdl", mdl_rule, ("encoding_length",),
    description="A rule must save more bits of label encoding than it costs to encode "
                "(approximate).",
    source="FOIL", reference="Quinlan (1990), Machine Learning 5:239-266.",
)
RULE_STOPPING.add(
    "purity", purity, ("purity_threshold",),
    description="Stop specialising a rule once its precision reaches purity_threshold.",
    source="Fürnkranz (1999)", reference="Fürnkranz (1999), AI Review 13:3-54.",
    search={"purity_threshold": [0.8, 0.9, 0.95]},
)


# ---------------------------------------------------------------------------
# Rule pruning (post-pruning of single rules on a pruning set)
# ---------------------------------------------------------------------------


def _accuracy_metric(p, n, P, N):
    return _div(p + N - n, P + N)


def _ripper_metric(p, n, P, N):
    return _div(p - n, p + n, fill=-1.0)


def _prune_final_sequence(learner, conds, head, prune_rows, metric):
    """Keep the prefix of the rule's conditions with the best metric on the prune set."""
    pos, neg, P, N = learner.prune_stats(conds, head, prune_rows, prefixes=True)
    values = metric(pos, neg, P, N)  # value of prefix of length 1..L
    best = len(conds)
    for length in range(len(conds), 0, -1):  # prefer shorter rules on ties
        if values[length - 1] >= values[best - 1] - _EPS:
            best = length
    return tuple(conds[:best])


def irep_pruning(learner, conds, head, prune_rows):
    """IREP: delete the final sequence of conditions maximising ``(p + N - n)/(P + N)``."""
    return _prune_final_sequence(learner, conds, head, prune_rows, _accuracy_metric)


def ripper_pruning(learner, conds, head, prune_rows):
    """RIPPER: delete the final sequence of conditions maximising ``(p - n)/(p + n)``."""
    return _prune_final_sequence(learner, conds, head, prune_rows, _ripper_metric)


def rep_pruning(learner, conds, head, prune_rows):
    """Reduced error pruning of one rule: greedily drop any condition that does not
    lower the rule's accuracy ``(p + N - n)/(P + N)`` on the pruning set."""
    conds = tuple(conds)
    p, n, P, N = learner.prune_stats(conds, head, prune_rows)
    current = float(_accuracy_metric(p, n, P, N))
    while len(conds) > 1:
        options = [conds[:i] + conds[i + 1:] for i in range(len(conds))]
        values = [float(_accuracy_metric(*learner.prune_stats(o, head, prune_rows)))
                  for o in options]
        i = int(np.argmax(values))
        if values[i] < current - _EPS:
            break
        conds, current = options[i], values[i]
    return conds


RULE_PRUNING = Registry("rule pruning", family="rules", parameter="rule_pruning", optional=True)
RULE_PRUNING.add(
    "rep", rep_pruning, ("reduced_error",),
    description="Greedily drop conditions while accuracy on a pruning set does not decrease.",
    source="REP", reference="Brunk & Pazzani (1991), ML Workshop; Fürnkranz & Widmer (1994).",
    search={"prune_fraction": [0.25, 1 / 3, 0.5]},
)
RULE_PRUNING.add(
    "irep", irep_pruning, ("incremental_reduced_error",),
    description="Delete the final conditions maximising (p + N - n)/(P + N) on a pruning set.",
    source="IREP", reference="Fürnkranz & Widmer (1994), ICML, pp. 70-77.",
    search={"prune_fraction": [0.25, 1 / 3, 0.5]},
)
RULE_PRUNING.add(
    "ripper", ripper_pruning, ("ripper_metric",),
    description="Delete the final conditions maximising (p - n)/(p + n) on a pruning set.",
    source="RIPPER", reference="Cohen (1995), ICML, pp. 115-123.",
    search={"prune_fraction": [0.25, 1 / 3, 0.5]},
)


# ---------------------------------------------------------------------------
# Description length (RIPPER-style, approximate)
# ---------------------------------------------------------------------------


def _log2_binom(n, k):
    n = max(float(n), 0.0)
    k = min(max(float(k), 0.0), n)
    return float((gammaln(n + 1) - gammaln(k + 1) - gammaln(n - k + 1)) / np.log(2))


def rule_bits(n_conditions, n_candidate_conditions):
    """Bits to encode a rule: ``0.5 (||k|| + S(m, k, k/m))`` as in RIPPER."""
    k, m = float(n_conditions), float(max(n_candidate_conditions, 2))
    if k <= 0:
        return 0.0
    q = min(k / m, 1.0 - 1e-12)
    subset = -k * np.log2(q) - (m - k) * np.log2(1.0 - q)
    return 0.5 * (np.log2(k + 1.0) + subset)


def ruleset_description_length(learner, rules, head, rows):
    """Bits of a one-class rule set: rules plus the exceptions on ``rows``."""
    covered = learner.cover_any(rules, rows)  # full-length mask, subset of rows
    uncovered = rows & ~covered
    pos = learner.positive_weight(head)
    w = learner.weights
    cov_total = float(w[covered].sum())
    unc_total = float(w[uncovered].sum())
    fp = cov_total - float(pos[covered].sum())
    fn = float(pos[uncovered].sum())
    exceptions = _log2_binom(cov_total, fp) + _log2_binom(unc_total, fn)
    return exceptions + sum(rule_bits(len(r), learner.n_conditions) for r in rules)


# ---------------------------------------------------------------------------
# Theory stopping
# ---------------------------------------------------------------------------


def max_rules_stopping(learner, rule, head, state):
    """Stop after ``max_rules`` rules for the class (all rules for ordered models)."""
    limit = learner.params["max_rules"]
    return limit is not None and len(state["rules"]) >= limit


def accuracy_on_prune_set(learner, rule, head, state):
    """IREP: stop when the new rule's precision on the pruning set is below 50%."""
    rows = state.get("prune_rows")
    if rows is None or not rows.any():
        rows = state["grow_rows"]
    p, n, _, _ = learner.prune_stats(rule, head, rows)
    return float(p + n) <= _EPS or float(p) / float(p + n) < 0.5


def mdl_stopping(learner, rule, head, state):
    """RIPPER: stop when the description length exceeds the smallest seen by ``mdl_slack`` bits."""
    rows = state["class_rows"]
    dl = ruleset_description_length(learner, state["rules"] + [rule], head, rows)
    best = state.get("min_dl")
    if best is None:
        best = ruleset_description_length(learner, state["rules"], head, rows)
    state["min_dl"] = min(best, dl)
    return dl > state["min_dl"] + learner.params["mdl_slack"]


THEORY_STOPPING = Registry("theory stopping", family="rules", parameter="theory_stopping",
                           optional=True)
THEORY_STOPPING.add(
    "max_rules", max_rules_stopping, ("rules",),
    description="Stop after max_rules rules per class (per model for ordered lists).",
    source="Fürnkranz (1999)", reference="Fürnkranz (1999), AI Review 13:3-54.",
    search={"max_rules": [3, 5, 10, 20]},
)
THEORY_STOPPING.add(
    "accuracy_on_prune_set", accuracy_on_prune_set, ("irep", "prune_accuracy"),
    description="Stop when a new rule is less than 50% precise on the pruning set.",
    source="IREP", reference="Fürnkranz & Widmer (1994), ICML, pp. 70-77.",
)
THEORY_STOPPING.add(
    "mdl", mdl_stopping, ("description_length",),
    description="Stop when the theory's description length exceeds the minimum by mdl_slack "
                "bits.",
    source="RIPPER", reference="Cohen (1995), ICML, pp. 115-123.",
    search={"mdl_slack": [32, 64]},
)


# ---------------------------------------------------------------------------
# Post-processing
# ---------------------------------------------------------------------------


def ripper_optimization(learner, rules, head, class_rows):
    """Simplified RIPPER optimisation of a one-class rule set.

    For ``optimization_rounds`` rounds, each rule is compared with a
    *replacement* (grown and pruned from scratch) and a *revision* (the rule
    grown further, then pruned), both learned on the class data not covered
    by the other rules; the variant with the smallest description length of
    the whole rule set is kept. Then rules are added for still uncovered
    positives, and rules whose deletion shortens the description length
    are removed. Unlike Cohen's RIPPER, pruning of the variants uses the
    configured rule pruning on a random pruning set rather than the
    whole-rule-set pruning metric.
    """
    rules = list(rules)
    for _ in range(learner.params["optimization_rounds"]):
        for i in range(len(rules)):
            others = rules[:i] + rules[i + 1:]
            free = class_rows & ~learner.cover_any(others, class_rows)
            variants = [rules[i]]
            for start in (None, rules[i]):
                if start is not None and not learner.refiner_specialises:
                    continue
                grown = learner.grow_and_prune(free, head, start=start)
                if grown is not None and grown not in variants:
                    variants.append(grown)
            lengths = [
                ruleset_description_length(learner, others[:i] + [v] + others[i:], head,
                                           class_rows)
                for v in variants
            ]
            rules[i] = variants[int(np.argmin(lengths))]
        rules = learner.cover_class(head, class_rows, rules)
    # Finally, delete rules whose removal shortens the description length.
    i = len(rules) - 1
    while i >= 0 and len(rules) > 1:
        without = rules[:i] + rules[i + 1:]
        if (ruleset_description_length(learner, without, head, class_rows)
                < ruleset_description_length(learner, rules, head, class_rows)):
            rules = without
        i -= 1
    # Drop duplicated rules that variants may have produced.
    unique = []
    for r in rules:
        if r not in unique:
            unique.append(r)
    return unique


POST_PROCESSING = Registry("post-processing", family="rules", parameter="post_processing",
                           optional=True)
POST_PROCESSING.add(
    "ripper_optimization", ripper_optimization, ("ripper", "optimization"),
    description="Replace or revise each rule when that shortens the rule set's description "
                "length (simplified).",
    source="RIPPER", reference="Cohen (1995), ICML, pp. 115-123.",
    search={"optimization_rounds": [1, 2]},
)


# ---------------------------------------------------------------------------
# Refinement operators, search strategies, model types and default rules.
# Their behaviour lives in the learner (``_rules.py``); the registries map names
# to the learner's internal keys and carry the catalogue information.
# ---------------------------------------------------------------------------

REFINEMENT = Registry("refinement operator", family="rules", parameter="refinement")
REFINEMENT.add(
    "top_down", "top_down", ("specialise", "specialize", "general_to_specific"),
    description="Start from the empty rule and add one condition at a time.",
    source="CN2 / RIPPER", reference="Fürnkranz (1999), AI Review 13:3-54.",
)
REFINEMENT.add(
    "bottom_up", "bottom_up", ("generalise", "generalize", "specific_to_general"),
    description="Start from the most specific rule covering a random seed example and drop "
                "one condition at a time.",
    source="AQ-style seeding", reference="Michalski (1969); Fürnkranz (1999), AI Review 13:3-54.",
)

SEARCH_STRATEGY = Registry("search strategy", family="rules", parameter="search_strategy")
SEARCH_STRATEGY.add(
    "hill_climbing", "hill_climbing", ("greedy", "hill"),
    description="Follow the best refinement until the rule is pure or cannot be refined; "
                "return the last rule.",
    source="PRISM / FOIL / RIPPER", reference="Fürnkranz (1999), AI Review 13:3-54.",
)
SEARCH_STRATEGY.add(
    "beam", "beam", ("beam_search",),
    description="Keep the beam_width best rules at each step; return the best rule seen.",
    source="CN2", reference="Clark & Niblett (1989), Machine Learning 3:261-283.",
    search={"beam_width": [3, 5, 10]},
)
SEARCH_STRATEGY.add(
    "exhaustive", "exhaustive", ("exhaustive_search", "complete"),
    description="Search all rules up to max_conditions conditions (2 when unset); "
                "return the best.",
    source="Fürnkranz (1999)", reference="Webb (1995), JAIR 3:431-465 (OPUS).",
    search={"max_conditions": [1, 2]},
)

MODEL_TYPE = Registry("model type", family="rules", parameter="model_type")
MODEL_TYPE.add(
    "frequency_ordered", "frequency_ordered", ("ripper", "ordered_by_frequency"),
    description="Decision list learned class by class in increasing frequency; the largest "
                "class becomes the default.",
    source="RIPPER", reference="Cohen (1995), ICML, pp. 115-123.",
)
MODEL_TYPE.add(
    "ordered", "ordered", ("decision_list", "cn2_ordered"),
    description="Decision list of rules for any class, each predicting the majority of the "
                "cases it covers.",
    source="CN2", reference="Clark & Niblett (1989), Machine Learning 3:261-283.",
)
MODEL_TYPE.add(
    "unordered", "unordered", ("rule_set", "cn2_unordered"),
    description="Independent rule set per class; conflicts resolved by conflict_resolution.",
    source="CN2 unordered", reference="Clark & Boswell (1991), EWSL, pp. 151-163.",
    search={"conflict_resolution": ["coverage", "laplace"]},
)

DEFAULT_RULE = Registry("default rule", family="rules", parameter="default_rule",
                        searchable=False)
DEFAULT_RULE.add(
    "uncovered", "uncovered", ("remaining",),
    description="Predict the class distribution of training cases no rule covers.",
    source="CN2", reference="Clark & Niblett (1989), Machine Learning 3:261-283.",
)
DEFAULT_RULE.add(
    "majority", "majority", ("prior",),
    description="Predict the class distribution of the whole training set.",
    source="Fürnkranz (1999)", reference="Fürnkranz (1999), AI Review 13:3-54.",
)

CONFLICT_RESOLUTION = ("coverage", "laplace")
