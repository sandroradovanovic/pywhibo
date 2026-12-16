"""Prune tree (PT) reusable components.

Each component modifies a grown tree in place. Signature::

    component(root, **context)

``context`` always holds ``tree`` (the estimator) and may hold
``prune_counts`` (class counts of a held-out pruning set per node id) or
``prune_errors`` (errors of every node, if it were a leaf, on that set), used
by reduced error pruning, and ``grow`` / ``holdout_node_errors`` / ``index`` /
``strata`` callables and data for cross-validated pruning.
"""

from __future__ import annotations

import copy

import numpy as np
from scipy import stats

from .._registry import Registry


def iter_nodes(root):
    """Nodes in breadth-first order (parents before children)."""
    out, i = [root], 0
    while i < len(out):
        if not out[i].is_leaf:
            out.extend(out[i].children)
        i += 1
    return out


def _leaf_errors(node):
    """Training errors of the node as a leaf (squared error for regression nodes)."""
    error = getattr(node, "error", None)
    if error is not None:
        return float(error)
    return float(node.n_samples - node.counts.max())


def pessimistic_error_pruning(root, **_):
    """Pessimistic error pruning (Quinlan, 1987), applied top-down.

    A subtree is replaced by a leaf when the leaf's corrected error
    ``e + 1/2`` is within one standard error of the subtree's corrected
    error ``sum(e_leaf + 1/2)``.
    """
    nodes = iter_nodes(root)
    sub_err = {}
    for node in reversed(nodes):
        if node.is_leaf:
            sub_err[id(node)] = _leaf_errors(node) + 0.5
        else:
            sub_err[id(node)] = sum(sub_err[id(c)] for c in node.children)
    stack = [root]
    while stack:
        node = stack.pop()
        if node.is_leaf:
            continue
        n = node.n_samples
        e_sub = sub_err[id(node)]
        se = np.sqrt(e_sub * (n - e_sub) / n) if e_sub < n else 0.0
        if _leaf_errors(node) + 0.5 <= e_sub + se:
            node.make_leaf()
        else:
            stack.extend(node.children)


def _upper_error_rate(errors, n, confidence):
    if errors >= n:
        return 1.0
    return float(stats.beta.ppf(1.0 - confidence, errors + 1, n - errors))


def error_based_pruning(root, confidence=0.25, **_):
    """Error-based pruning of C4.5 (subtree replacement), applied bottom-up.

    The error of a leaf with ``e`` errors on ``n`` cases is estimated as
    ``n * U_CF(e, n)``, the upper limit of the binomial confidence interval
    at confidence level ``CF``. A subtree is replaced by a leaf when the
    leaf's estimate is not larger than the subtree's (plus 0.1, as in C4.5).
    """
    estimate = {}
    for node in reversed(iter_nodes(root)):
        n = node.n_samples
        leaf_est = n * _upper_error_rate(_leaf_errors(node), n, confidence)
        if node.is_leaf:
            estimate[id(node)] = leaf_est
            continue
        sub_est = sum(estimate[id(c)] for c in node.children)
        if leaf_est <= sub_est + 0.1:
            node.make_leaf()
            estimate[id(node)] = leaf_est
        else:
            estimate[id(node)] = sub_est


def reduced_error_pruning(root, prune_counts=None, prune_errors=None, **_):
    """Reduced error pruning (Quinlan, 1987), applied bottom-up.

    Uses a held-out pruning set: a subtree is replaced by a leaf when this
    does not increase the number of errors on the pruning set.
    """
    if prune_counts is None and prune_errors is None:
        raise ValueError("reduced_error_pruning needs the class counts of a pruning set.")
    errors = {}
    for node in reversed(iter_nodes(root)):
        if prune_errors is not None:
            leaf_err = float(prune_errors.get(id(node), 0.0))
        elif (pc := prune_counts.get(id(node))) is None:
            leaf_err = 0.0
        else:
            leaf_err = float(pc.sum() - pc[int(np.argmax(node.counts))])
        if node.is_leaf:
            errors[id(node)] = leaf_err
            continue
        sub_err = sum(errors[id(c)] for c in node.children)
        if leaf_err <= sub_err:
            node.make_leaf()
            errors[id(node)] = leaf_err
        else:
            errors[id(node)] = sub_err


def cost_complexity_pruning(root, ccp_alpha=0.0, **_):
    """Minimal cost-complexity (weakest link) pruning of CART.

    Repeatedly collapses the internal nodes with the smallest
    ``g(t) = (R(t) - R(T_t)) / (|leaves(T_t)| - 1)`` while ``g(t) <= ccp_alpha``.
    ``R`` is the training misclassification rate.
    """
    total = float(root.n_samples)
    while True:
        nodes, g = _weakest_links(root, total)
        if not g:
            return
        g_min = min(g.values())
        if g_min > ccp_alpha:
            return
        for node in nodes:
            if not node.is_leaf and g.get(id(node), np.inf) <= g_min + 1e-12:
                node.make_leaf()


def _weakest_links(root, total):
    """Nodes and ``g(t)`` of every internal node (cost-complexity pruning)."""
    nodes = iter_nodes(root)
    r_sub, n_leaves, g = {}, {}, {}
    for node in reversed(nodes):
        r_leaf = _leaf_errors(node) / total
        if node.is_leaf:
            r_sub[id(node)], n_leaves[id(node)] = r_leaf, 1
            continue
        r_sub[id(node)] = sum(r_sub[id(c)] for c in node.children)
        n_leaves[id(node)] = sum(n_leaves[id(c)] for c in node.children)
        g[id(node)] = (r_leaf - r_sub[id(node)]) / (n_leaves[id(node)] - 1)
    return nodes, g


def _alpha_path(root):
    """Increasing complexity parameters at which weakest-link pruning collapses nodes."""
    work = copy.deepcopy(root)
    total = float(work.n_samples)
    alphas = [0.0]
    while True:
        nodes, g = _weakest_links(work, total)
        if not g:
            return alphas
        g_min = max(min(g.values()), alphas[-1])
        alphas.append(g_min)
        for node in nodes:
            if not node.is_leaf and g.get(id(node), np.inf) <= g_min + 1e-12:
                node.make_leaf()


def _pruning_sequence(root, leaf_error):
    """Prune ``root`` in place by weakest links; return [(alpha, held-out error)] after each step.

    ``leaf_error`` maps node ids to the held-out error of the node as a leaf.
    """
    total = float(root.n_samples)

    def current_error():
        return sum(leaf_error.get(id(n), 0.0) for n in iter_nodes(root) if n.is_leaf)

    sequence = [(0.0, current_error())]
    while True:
        nodes, g = _weakest_links(root, total)
        if not g:
            return sequence
        g_min = min(g.values())
        for node in nodes:
            if not node.is_leaf and g.get(id(node), np.inf) <= g_min + 1e-12:
                node.make_leaf()
        sequence.append((max(g_min, sequence[-1][0]), current_error()))


def cv_cost_complexity_pruning(root, grow=None, holdout_node_errors=None, index=None, strata=None,
                               pruning_folds=5, random_state=None, tree=None, **_):
    """Cost-complexity pruning with the complexity chosen by cross-validation and the 1-SE rule.

    The sequence of complexity parameters of the full tree is computed; for
    each fold a tree is grown on the other folds, pruned along its own
    weakest-link sequence, and its error at the geometric means of
    consecutive parameters measured on the fold. The largest parameter whose
    mean error is within one standard error of the minimum is used (Breiman
    et al., 1984). The chosen value is stored in the estimator's
    ``ccp_alpha_`` attribute.
    """
    from sklearn.model_selection import KFold, StratifiedKFold

    if grow is None or holdout_node_errors is None or index is None:
        raise ValueError("cv_cost_complexity_pruning needs the estimator's growth context.")
    alphas = _alpha_path(root)
    if len(alphas) == 1:
        if tree is not None:
            tree.ccp_alpha_ = 0.0
        return
    # The last step is the root-only tree: evaluate it at infinity, or folds whose root
    # collapses at a slightly larger alpha than the full tree's would score a split tree.
    betas = np.array([np.sqrt(a * b) for a, b in zip(alphas[:-1], alphas[1:])] + [np.inf])
    n_folds = int(min(pruning_folds, len(index)))
    splitter = KFold(n_folds, shuffle=True, random_state=random_state)
    split_on = np.zeros(len(index))
    if strata is not None:
        counts = np.bincount(strata)
        if counts[counts > 0].min() >= n_folds:
            splitter = StratifiedKFold(n_folds, shuffle=True, random_state=random_state)
            split_on = strata
    errors = np.zeros((len(betas), n_folds))
    for f, (train, val) in enumerate(splitter.split(np.zeros(len(index)), split_on)):
        sub = grow(index[train])
        sequence = _pruning_sequence(sub, holdout_node_errors(sub, index[val]))
        steps = np.array([a for a, _ in sequence])
        step_errors = np.array([e for _, e in sequence])
        # The fold tree pruned at beta is the last step whose alpha does not exceed beta.
        position = np.searchsorted(steps, betas + 1e-12, side="right") - 1
        errors[:, f] = step_errors[np.maximum(position, 0)]
    mean = errors.mean(axis=1)
    se = errors.std(axis=1, ddof=1) / np.sqrt(n_folds) if n_folds > 1 else np.zeros(len(betas))
    best = int(np.argmin(mean))
    chosen = max(b for b in range(len(betas)) if mean[b] <= mean[best] + se[best])
    alpha = float(alphas[-1] if chosen == len(betas) - 1 else betas[chosen])
    if tree is not None:
        tree.ccp_alpha_ = alpha
    cost_complexity_pruning(root, ccp_alpha=alpha)


def minimum_error_pruning(root, **_):
    """Minimum error pruning (Niblett & Bratko, 1986), applied bottom-up.

    The expected error rate of a leaf is the Laplace estimate
    ``(n - n_c + K - 1) / (n + K)``; a subtree is replaced by a leaf when the
    leaf's expected error is not larger than the weighted expected error of
    its (already pruned) children.
    """
    dynamic = {}
    for node in reversed(iter_nodes(root)):
        n, k = node.n_samples, len(node.counts)
        static = (n - node.counts.max() + k - 1) / (n + k) if n + k > 0 else 0.0
        if node.is_leaf:
            dynamic[id(node)] = static
            continue
        backed = sum(c.n_samples / n * dynamic[id(c)] for c in node.children) if n > 0 else 0.0
        if static <= backed:
            node.make_leaf()
            dynamic[id(node)] = static
        else:
            dynamic[id(node)] = backed


def critical_value_pruning(root, critical_quantile=0.25, **_):
    """Critical value pruning (Mingers, 1987), applied bottom-up.

    A node whose children are all leaves is collapsed when its split score is
    below the critical value. The critical value is the ``critical_quantile``
    quantile of the size-weighted split scores (``score * n_samples``) of the
    grown tree's lowest splits (those whose children are all leaves), which
    makes it independent of the scale of the split evaluation; collapsing
    cascades upwards.
    """
    def strength(node):
        return node.score * node.n_samples

    scores = [strength(node) for node in iter_nodes(root)
              if not node.is_leaf and all(c.is_leaf for c in node.children)]
    if not scores:
        return
    critical = float(np.quantile(scores, critical_quantile))
    for node in reversed(iter_nodes(root)):
        if not node.is_leaf and all(c.is_leaf for c in node.children) and strength(node) < critical:
            node.make_leaf()


def critical_gain_pruning(root, critical_gain=0.0, **_):
    """Critical value pruning with a fixed critical value, applied bottom-up.

    A node whose children are all leaves is collapsed when its split score is
    below ``critical_gain``; collapsing cascades upwards, so a weak split is kept
    when a split below it is kept. With an absolute gain (``newton_gain``) this is
    XGBoost's ``gamma`` (``min_split_loss``) with ``tree_method="exact"``; the
    ``min_gain`` stop criterion is the same threshold applied during growth
    (``tree_method="hist"``).
    """
    for node in reversed(iter_nodes(root)):
        if (not node.is_leaf and all(c.is_leaf for c in node.children)
                and node.score < critical_gain):
            node.make_leaf()


def _table_pvalue(table):
    table = np.asarray(table, dtype=float)
    table = table[table.sum(axis=1) > 0][:, table.sum(axis=0) > 0]
    if table.shape[0] < 2 or table.shape[1] < 2:
        return 1.0
    if table.shape == (2, 2):
        return float(stats.fisher_exact(np.rint(table).astype(np.int64))[1])
    from ._components import contingency_pvalue

    return contingency_pvalue(table)


def fisher_pruning(root, pruning_alpha=0.05, **_):
    """Significance pruning with Fisher's exact test, applied bottom-up (as in CCPDT).

    A node whose children are all leaves is collapsed when its branch x class
    table is not significant at ``pruning_alpha`` (Fisher's exact test for 2 x 2
    tables, the chi-square test otherwise). Liu et al. (2010) prune their
    CCP-based trees with Fisher's exact test.
    """
    for node in reversed(iter_nodes(root)):
        if node.is_leaf or not all(c.is_leaf for c in node.children):
            continue
        if _table_pvalue([c.counts for c in node.children]) >= pruning_alpha:
            node.make_leaf()


# ---------------------------------------------------------------------------
# Minimum description length pruning
# ---------------------------------------------------------------------------


def _leaf_code_length(counts):
    """Bits to encode the class labels of a leaf (Rissanen's stochastic complexity).

    ``sum_k n_k log2(n / n_k) + (K - 1) / 2 log2(n / 2) + log2(pi^(K/2) / Gamma(K/2))``,
    as in Mehta, Rissanen & Agrawal (1995).
    """
    from scipy.special import gammaln, xlogy

    counts = np.asarray(counts, dtype=float)
    n, k = counts.sum(), len(counts)
    if n <= 0:
        return 0.0
    data = (xlogy(counts, n) - xlogy(counts, counts)).sum() / np.log(2)
    model = (k - 1) / 2.0 * np.log2(max(n / 2.0, 1.0))
    model += (k / 2.0 * np.log(np.pi) - gammaln(k / 2.0)) / np.log(2)
    return float(data + model)


def _split_code_length(node, tree):
    """Bits to encode the test of an internal node (attribute and split values)."""
    n_features = getattr(tree, "n_features_in_", 1) if tree is not None else 1
    attribute = np.log2(max(n_features, 2))
    value = np.log2(max(node.n_samples - 1.0, 2.0))
    if getattr(node, "oblique", None) is not None:
        return float(len(node.oblique[0]) * (attribute + value) + value)
    if node.groups is not None:
        n_categories = sum(len(g) for g in node.groups)
        return float(attribute + n_categories * np.log2(max(len(node.groups), 2)))
    if node.thresholds is not None:
        return float(attribute + len(node.thresholds) * value)
    return float(attribute + value)


def mdl_pruning(root, tree=None, **_):
    """Minimum description length pruning (Mehta, Rissanen & Agrawal, 1995), bottom-up.

    The cost of a leaf is one bit (node type) plus the code length of its
    class labels; the cost of a subtree is one bit, the code length of its
    test (attribute, threshold or category groups) and the costs of its
    children. A subtree is replaced by a leaf when the leaf is not more
    expensive. No hold-out data or parameter is needed (Quinlan & Rivest,
    1989, use the same principle).
    """
    cost = {}
    for node in reversed(iter_nodes(root)):
        leaf_cost = 1.0 + _leaf_code_length(node.counts)
        if node.is_leaf:
            cost[id(node)] = leaf_cost
            continue
        subtree_cost = 1.0 + _split_code_length(node, tree) + sum(cost[id(c)]
                                                                  for c in node.children)
        if leaf_cost <= subtree_cost:
            node.make_leaf()
            cost[id(node)] = leaf_cost
        else:
            cost[id(node)] = subtree_cost


# ---------------------------------------------------------------------------
# Optimal pruning for every tree size (OPT)
# ---------------------------------------------------------------------------


def _optimal_tables(root, holdout=None):
    """For every node, the least training error with s leaves (index s) and its holdout error.

    Dynamic programming over the tree (Bohanec & Bratko, 1994): a node with s
    leaves is either a leaf (s = 1) or distributes s leaves over its
    children. Returns ``{id(node): (train, hold, plan)}`` where ``plan[s]``
    gives the number of leaves of each child (None: the node is a leaf).
    """
    tables = {}
    for node in reversed(iter_nodes(root)):
        leaf_train = _leaf_errors(node)
        leaf_hold = holdout.get(id(node), 0.0) if holdout is not None else 0.0
        if node.is_leaf:
            tables[id(node)] = (np.array([np.inf, leaf_train]), np.array([np.inf, leaf_hold]),
                                [None, None])
            continue
        train = hold = plan = None
        for child in node.children:
            c_train, c_hold, _ = tables[id(child)]
            if train is None:
                train, hold = c_train.copy(), c_hold.copy()
                plan = [(s,) if np.isfinite(t) else None for s, t in enumerate(train)]
                continue
            size = len(train) + len(c_train) - 1
            new_train, new_hold = np.full(size, np.inf), np.full(size, np.inf)
            new_plan = [None] * size
            for a in np.flatnonzero(np.isfinite(train)):
                for b in np.flatnonzero(np.isfinite(c_train)):
                    total = train[a] + c_train[b]
                    if total < new_train[a + b] - 1e-12:
                        new_train[a + b] = total
                        new_hold[a + b] = hold[a] + c_hold[b]
                        new_plan[a + b] = plan[a] + (int(b),)
            train, hold, plan = new_train, new_hold, new_plan
        train[1], hold[1], plan[1] = leaf_train, leaf_hold, None
        tables[id(node)] = (train, hold, plan)
    return tables


def _apply_size(node, size, tables):
    """Prune ``node`` to its optimal subtree with ``size`` leaves."""
    stack = [(node, size)]
    while stack:
        node, size = stack.pop()
        if node.is_leaf:
            continue
        plan = tables[id(node)][2][size]
        if plan is None:
            node.make_leaf()
            continue
        stack.extend(zip(node.children, plan))


def _best_size_at_most(train, budget):
    """Smallest size up to ``budget`` with the least training error."""
    sizes = np.flatnonzero(np.isfinite(train[: budget + 1]))
    best = min(train[s] for s in sizes)
    return int(min(s for s in sizes if train[s] <= best + 1e-12))


def optimal_size_pruning(root, tree=None, grow=None, holdout_node_errors=None, index=None,
                         strata=None, pruning_folds=5, pruning_leaves=None, random_state=None,
                         **_):
    """OPT: the pruned subtree with the least training error for the chosen number of leaves.

    Dynamic programming finds, for every size, the subtree with the fewest
    training errors (Bohanec & Bratko, 1994). The size is ``pruning_leaves``
    when given (a budget: the best tree with at most that many leaves);
    otherwise it is chosen by ``pruning_folds``-fold cross-validation with
    the 1-SE rule: trees grown on the other folds are optimally pruned to
    every size and scored on the held-out fold. The chosen size is stored in
    the estimator's ``pruning_leaves_`` attribute.
    """
    from sklearn.model_selection import KFold, StratifiedKFold

    tables = _optimal_tables(root)
    train = tables[id(root)][0]
    max_size = len(train) - 1
    if max_size <= 1 or (pruning_leaves is None and (index is None or len(index) < 2)):
        if tree is not None:  # nothing to choose: a single leaf, or too few cases for folds
            tree.pruning_leaves_ = int(max_size)
        return
    if pruning_leaves is not None:
        size = _best_size_at_most(train, min(int(pruning_leaves), max_size))
    else:
        if grow is None or holdout_node_errors is None or index is None:
            raise ValueError("optimal_size pruning without pruning_leaves needs the estimator's "
                             "growth context.")
        n_folds = int(min(pruning_folds, len(index)))
        splitter = KFold(n_folds, shuffle=True, random_state=random_state)
        split_on = np.zeros(len(index))
        if strata is not None:
            counts = np.bincount(strata)
            if counts[counts > 0].min() >= n_folds:
                splitter = StratifiedKFold(n_folds, shuffle=True, random_state=random_state)
                split_on = strata
        errors = np.zeros((max_size + 1, n_folds))
        for f, (fit_rows, val_rows) in enumerate(splitter.split(np.zeros(len(index)), split_on)):
            sub = grow(index[fit_rows])
            sub_train, sub_hold, _ = _optimal_tables(
                sub, holdout_node_errors(sub, index[val_rows]))[id(sub)]
            for s in range(1, max_size + 1):
                # the fold's optimal tree with at most s leaves
                errors[s, f] = sub_hold[_best_size_at_most(sub_train, min(s, len(sub_train) - 1))]
        errors = errors[1:]
        mean = errors.mean(axis=1)
        se = errors.std(axis=1, ddof=1) / np.sqrt(n_folds) if n_folds > 1 else np.zeros(len(mean))
        best = int(np.argmin(mean))
        chosen = min(s for s in range(len(mean)) if mean[s] <= mean[best] + se[best]) + 1
        size = _best_size_at_most(train, chosen)
    if tree is not None:
        tree.pruning_leaves_ = int(size)
    _apply_size(root, size, tables)


PRUNING = Registry("prune tree", family="tree", parameter="pruning", optional=True)
PRUNING.add(
    "pessimistic", pessimistic_error_pruning, ("pep", "p", "pessimistic_error_pruning"),
    description="Top-down; a subtree becomes a leaf if the leaf's continuity-corrected error is "
                "within one standard error of the subtree's.",
    source="Quinlan (1987)", reference="Quinlan (1987), Int. J. Man-Machine Studies 27:221-234.",
)
PRUNING.add(
    "error_based", error_based_pruning, ("ebp", "error_based_pruning", "c45"),
    description="Bottom-up; compares upper confidence limits of the binomial error of the leaf "
                "and the subtree.",
    source="C4.5", reference="Quinlan (1993), C4.5: Programs for Machine Learning.",
    search={"pruning_confidence": [0.05, 0.1, 0.25, 0.4]},
)
PRUNING.add(
    "reduced_error", reduced_error_pruning, ("rep", "reduced_error_pruning"),
    description="Bottom-up; a subtree becomes a leaf unless that increases errors on a "
                "held-out pruning set.",
    source="Quinlan (1987)", reference="Quinlan (1987), Int. J. Man-Machine Studies 27:221-234.",
    search={"pruning_fraction": [0.2, 1 / 3, 0.5]},
)
PRUNING.add(
    "cost_complexity", cost_complexity_pruning, ("ccp", "cost_complexity_pruning", "cart"),
    description="Weakest-link pruning of the subtrees with the smallest error increase per "
                "removed leaf.",
    source="CART", reference="Breiman et al. (1984), Classification and Regression Trees.",
    search={"ccp_alpha": [0.0, 0.001, 0.005, 0.01, 0.02]},
)
PRUNING.add(
    "cv_cost_complexity", cv_cost_complexity_pruning, ("cv_ccp", "cart_cv", "1se"),
    description="Weakest-link pruning with the complexity chosen by cross-validation and the "
                "1-SE rule.",
    source="CART", reference="Breiman et al. (1984), Classification and Regression Trees.",
    search={"pruning_folds": [5, 10]},
)
PRUNING.add(
    "minimum_error", minimum_error_pruning, ("mep", "niblett_bratko"),
    description="Bottom-up; compares Laplace-estimated expected error rates of leaf and subtree.",
    source="Niblett & Bratko (1986)", reference="Niblett & Bratko (1986), Research and "
                                                "Development in Expert Systems III, pp. 25-34.",
)
PRUNING.add(
    "critical_value", critical_value_pruning, ("cvp", "mingers"),
    description="Bottom-up; collapses splits whose size-weighted score is below a critical "
                "value (a quantile of the size-weighted scores of the lowest splits).",
    source="Mingers (1987)", reference="Mingers (1987), J. Operational Research Society "
                                       "38:303-311; Mingers (1989), Machine Learning 4:227-243.",
    search={"critical_quantile": [0.1, 0.25, 0.5]},
)
PRUNING.add(
    "critical_gain", critical_gain_pruning, ("min_split_loss", "gamma"),
    description="Bottom-up; collapses splits whose score is below a fixed critical value "
                "critical_gain (XGBoost's gamma with exact splits).",
    source="XGBoost / Mingers (1987)", reference="Chen & Guestrin (2016), KDD, pp. 785-794; "
    "Mingers (1987), J. Operational Research Society 38:303-311.",
    search={"critical_gain": [0.0, 0.1, 1.0]},
)
PRUNING.add(
    "fisher", fisher_pruning, ("fisher_exact", "fet", "ccpdt"),
    description="Bottom-up; collapses splits whose branch x class table is not significant "
                "(Fisher's exact test).",
    source="CCPDT", reference="Liu, Chawla, Cieslak & Chawla (2010), SIAM SDM, pp. 766-777.",
    search={"pruning_alpha": [0.01, 0.05, 0.1]},
)
PRUNING.add(
    "mdl", mdl_pruning, ("minimum_description_length", "mdl_pruning"),
    description="Bottom-up; a subtree becomes a leaf when encoding the leaf's class labels takes "
                "no more bits than encoding the subtree's tests and leaves.",
    source="Mehta, Rissanen & Agrawal (1995)", reference="Mehta, Rissanen & Agrawal (1995), "
    "MDL-based decision tree pruning, KDD, pp. 216-221; Quinlan & Rivest (1989), Information "
    "and Computation 80(3):227-248, doi:10.1016/0890-5401(89)90010-2.",
)
PRUNING.add(
    "optimal_size", optimal_size_pruning, ("opt", "optimal", "bohanec_bratko"),
    description="The subtree with the fewest training errors for the chosen number of leaves "
                "(dynamic programming); size from pruning_leaves or cross-validation (1-SE).",
    source="OPT", reference="Bohanec & Bratko (1994), Trading accuracy for simplicity in "
    "decision trees, Machine Learning 15:223-250, doi:10.1023/A:1022685808937.",
    search={"pruning_folds": [5, 10]},
)
