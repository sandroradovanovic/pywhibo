"""Reusable components (RCs) for the generic decision tree (GDT).

Sub-problems, following Delibasic et al. (2011), "Component-based decision
trees for classification", Intelligent Data Analysis 15(5):

* Remove insignificant attributes (RIA) - :class:`SignificanceFilter`
* Create split (numerical) (CSN)        - ``binary``
* Create split (categorical) (CSC)      - ``binary``, ``multiway``, ``significant``
* Evaluate split (ES)                   - ``information_gain``, ``gain_ratio``,
                                          ``gini``, ``chi_square``, ``distance``
* Stop criteria                          - estimator parameters
* Prune tree (PT)                        - see ``_pruning.py``

Split evaluation components share one signature::

    score = component(parent_counts, children_counts)

``parent_counts`` has shape ``(n_classes,)`` and ``children_counts`` has shape
``(n_candidates, n_branches, n_classes)``. The result has shape
``(n_candidates,)`` and larger is better.

Categorical split components share the signature::

    candidates = component(category_counts, **options)

``category_counts`` has shape ``(n_categories, n_classes)`` (only categories
present in the node). The result is a list of candidate splits; each candidate
is a list of groups and each group is an array of row indices into
``category_counts``.
"""

from __future__ import annotations

import itertools

import numpy as np
from scipy import stats
from scipy.special import digamma, gammaln, xlogy

from .._registry import Registry

_EPS = 1e-12

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _safe_divide(num, den):
    num = np.asarray(num, dtype=float)
    den = np.asarray(den, dtype=float)
    out = np.zeros(np.broadcast(num, den).shape)
    np.divide(num, den, out=out, where=den > 0)
    return out


def entropy(counts):
    """Shannon entropy (bits) along the last axis of a count array."""
    counts = np.asarray(counts, dtype=float)
    p = _safe_divide(counts, counts.sum(axis=-1, keepdims=True))
    return -xlogy(p, p).sum(axis=-1) / np.log(2)


def gini_impurity(counts):
    """Gini impurity along the last axis of a count array."""
    counts = np.asarray(counts, dtype=float)
    p = _safe_divide(counts, counts.sum(axis=-1, keepdims=True))
    return 1.0 - (p**2).sum(axis=-1)


def contingency_pvalue(table):
    """P-value of Pearson's chi-square test of independence for a 2-D table.

    Empty rows and columns are dropped. A table that has fewer than two
    non-empty rows or columns carries no evidence, so its p-value is 1.
    """
    table = np.asarray(table, dtype=float)
    table = table[table.sum(axis=1) > 0][:, table.sum(axis=0) > 0]
    if table.shape[0] < 2 or table.shape[1] < 2:
        return 1.0
    expected = np.outer(table.sum(axis=1), table.sum(axis=0)) / table.sum()
    stat = ((table - expected) ** 2 / expected).sum()
    dof = (table.shape[0] - 1) * (table.shape[1] - 1)
    return float(stats.chi2.sf(stat, dof))


def anova_pvalues(X, y):
    """One-way ANOVA F-test p-value of every column of ``X`` across the classes ``y``.

    Same result as :func:`scipy.stats.f_oneway` per column, computed for all
    columns at once. Constant columns get p = 1.
    """
    X = np.asarray(X, dtype=float)
    _, y = np.unique(y, return_inverse=True)
    k = int(y.max()) + 1 if len(y) else 0
    n = len(y)
    if k < 2 or n <= k:
        return np.ones(X.shape[1])
    sizes = np.bincount(y, minlength=k).astype(float)
    sums = np.zeros((k, X.shape[1]))
    np.add.at(sums, y, X)
    means = sums / sizes[:, None]
    grand = X.mean(axis=0)
    between = (sizes[:, None] * (means - grand) ** 2).sum(axis=0)
    within = ((X - means[y]) ** 2).sum(axis=0)
    df_between, df_within = k - 1, n - k
    with np.errstate(divide="ignore", invalid="ignore"):
        f = (between / df_between) / (within / df_within)
    p = stats.f.sf(f, df_between, df_within)
    scale = np.maximum(np.abs(grand), 1.0)
    p = np.where(within <= 1e-12 * n * scale**2, np.where(between > 1e-12 * n * scale**2, 0.0, 1.0), p)
    return np.where(np.isfinite(p), p, 1.0)


# ---------------------------------------------------------------------------
# Evaluate split (ES)
# ---------------------------------------------------------------------------


# The measures below use count-based identities instead of probabilities, e.g.
#   sum_b (n_b / n) H(b) = (sum_b n_b log n_b - sum_bk c_bk log c_bk) / n,
# which gives the same values with far fewer temporary arrays.


def _entropy_terms(children):
    """``n``, ``sum_b n_b log2 n_b`` and ``sum_bk c_bk log2 c_bk`` per candidate."""
    children = np.asarray(children, dtype=float)
    sizes = children.sum(axis=-1)
    n = sizes.sum(axis=-1)
    size_term = xlogy(sizes, sizes).sum(axis=-1) / np.log(2)
    cell_term = xlogy(children, children).sum(axis=(-1, -2)) / np.log(2)
    return n, size_term, cell_term


def information_gain(parent, children):
    """Information gain (ID3)."""
    n, size_term, cell_term = _entropy_terms(children)
    return entropy(parent) - _safe_divide(size_term - cell_term, n)


def gain_ratio(parent, children):
    """Gain ratio (C4.5): information gain divided by split information."""
    n, size_term, cell_term = _entropy_terms(children)
    gain = entropy(parent) - _safe_divide(size_term - cell_term, n)
    split_info = np.log2(np.maximum(n, 1.0)) - _safe_divide(size_term, n)
    return np.where(split_info > _EPS, gain / np.maximum(split_info, _EPS), 0.0)


def gini(parent, children):
    """Decrease of Gini impurity (CART)."""
    children = np.asarray(children, dtype=float)
    sizes = children.sum(axis=-1)
    n = sizes.sum(axis=-1)
    # sum_b (n_b / n) (1 - sum_k c_bk^2 / n_b^2) = 1 - sum_b (sum_k c_bk^2 / n_b) / n
    purity = _safe_divide(np.einsum("...k,...k->...", children, children), sizes).sum(axis=-1)
    return gini_impurity(parent) - 1.0 + _safe_divide(purity, n)


def chi_square(parent, children):
    """Pearson chi-square test of the branch x class table (CHAID).

    The score is ``-log10(p-value)``, so a more significant split scores
    higher and the number of branches is accounted for by the degrees of
    freedom.
    """
    children = np.asarray(children, dtype=float)
    row = children.sum(axis=-1)
    col = children.sum(axis=-2)
    n = row.sum(axis=-1)
    # chi2 = n * (sum_bk O_bk^2 / (row_b col_k) - 1), over non-empty rows and columns
    ratio = _safe_divide(children**2, row[..., :, None] * col[..., None, :])
    stat = np.maximum(n * (ratio.sum(axis=(-1, -2)) - 1.0), 0.0)
    dof = ((row > 0).sum(axis=-1) - 1) * ((col > 0).sum(axis=-1) - 1)
    log_p = stats.chi2.logsf(stat, np.maximum(dof, 1))
    return np.where(dof > 0, -log_p / np.log(10), 0.0)


def distance(parent, children):
    """Mantaras (1991) distance measure, expressed as ``1 - d_N``.

    ``d_N = (H(C|A) + H(A|C)) / H(C, A)`` and ``1 - d_N = IG / H(C, A)``,
    the information gain normalised by the joint entropy of class and branch.
    """
    n, size_term, cell_term = _entropy_terms(children)
    gain = entropy(parent) - _safe_divide(size_term - cell_term, n)
    joint = np.log2(np.maximum(n, 1.0)) - _safe_divide(cell_term, n)
    return np.where(joint > _EPS, gain / np.maximum(joint, _EPS), 0.0)


def misclassification(parent, children):
    """Reduction of the training misclassification rate."""
    children = np.asarray(children, dtype=float)
    n = children.sum(axis=(-1, -2))
    return _safe_divide(children.max(axis=-1).sum(axis=-1) - np.max(parent), n)


def _dkm_impurity(counts):
    p = _safe_divide(counts, counts.sum(axis=-1, keepdims=True))
    return np.sqrt(p * (1.0 - p)).sum(axis=-1)


def dkm(parent, children):
    """Decrease of the Kearns-Mansour impurity ``sum_k sqrt(p_k (1 - p_k))``.

    For two classes this is the DKM criterion ``2 sqrt(p (1 - p))``; for more
    classes the one-vs-rest sum is used.
    """
    children = np.asarray(children, dtype=float)
    sizes = children.sum(axis=-1)
    weights = _safe_divide(sizes, sizes.sum(axis=-1, keepdims=True))
    return _dkm_impurity(np.asarray(parent, float)) - (weights * _dkm_impurity(children)).sum(-1)


def twoing(parent, children):
    """CART twoing rule ``pL pR / 4 (sum_k |p(k|L) - p(k|R)|)^2`` (binary splits only).

    Candidates with more than two branches score ``-inf``.
    """
    children = np.asarray(children, dtype=float)
    if children.shape[-2] != 2:
        return np.full(children.shape[:-2], -np.inf)
    sizes = children.sum(axis=-1)
    n = sizes.sum(axis=-1)
    p = _safe_divide(children, sizes[..., None])
    spread = np.abs(p[..., 0, :] - p[..., 1, :]).sum(axis=-1)
    return _safe_divide(sizes[..., 0] * sizes[..., 1], n * n) / 4.0 * spread**2


def hellinger(parent, children):
    """Hellinger distance between the class-conditional branch distributions.

    ``sqrt(sum_b (sqrt(P(b|k)) - sqrt(P(b|not k)))^2)``, which does not depend
    on the class priors and therefore suits imbalanced data (Cieslak &
    Chawla, 2008). For more than two classes the mean over one-vs-rest
    problems is used (Cieslak et al., 2012).
    """
    children = np.asarray(children, dtype=float)
    class_total = children.sum(axis=-2, keepdims=True)  # (..., 1, K)
    sizes = children.sum(axis=-1, keepdims=True)  # (..., B, 1)
    rest = sizes - children
    rest_total = class_total.sum(axis=-1, keepdims=True) - class_total
    diff = np.sqrt(_safe_divide(children, class_total)) - np.sqrt(_safe_divide(rest, rest_total))
    per_class = np.sqrt((diff**2).sum(axis=-2))  # (..., K)
    valid = (class_total[..., 0, :] > 0) & (rest_total[..., 0, :] > 0)
    return _safe_divide((per_class * valid).sum(axis=-1), valid.sum(axis=-1))


def kolmogorov_smirnov(parent, children):
    """Kolmogorov-Smirnov distance ``max_{j,k} |P(L|j) - P(L|k)|`` (binary splits only).

    The largest difference between the class-conditional probabilities of the
    left branch (Friedman, 1977). Candidates with more than two branches score
    ``-inf``.
    """
    children = np.asarray(children, dtype=float)
    if children.shape[-2] != 2:
        return np.full(children.shape[:-2], -np.inf)
    class_total = children.sum(axis=-2)
    p_left = _safe_divide(children[..., 0, :], class_total)
    present = class_total > 0
    high = np.where(present, p_left, -np.inf).max(axis=-1)
    low = np.where(present, p_left, np.inf).min(axis=-1)
    return np.where(present.sum(axis=-1) >= 2, high - low, 0.0)


def g_statistic(parent, children):
    """Likelihood-ratio (G) test of the branch x class table, as ``-log10(p-value)``.

    ``G = 2 n ln(2) IG`` follows a chi-square distribution with
    ``(branches - 1)(classes - 1)`` degrees of freedom.
    """
    children = np.asarray(children, dtype=float)
    row = children.sum(axis=-1)
    col = children.sum(axis=-2)
    n = row.sum(axis=-1)
    stat = np.maximum(2.0 * n * np.log(2.0) * information_gain(parent, children), 0.0)
    dof = ((row > 0).sum(axis=-1) - 1) * ((col > 0).sum(axis=-1) - 1)
    log_p = stats.chi2.logsf(stat, np.maximum(dof, 1))
    return np.where(dof > 0, -log_p / np.log(10), 0.0)


def _class_confidence_proportion(children):
    """CCP of every branch -> class rule: ``P(b|k) / sum_j P(b|j)`` over present classes."""
    class_total = children.sum(axis=-2, keepdims=True)
    confidence = _safe_divide(children, class_total)  # class confidence P(b | k)
    return _safe_divide(confidence, confidence.sum(axis=-1, keepdims=True))


def ccp_information_gain(parent, children):
    """Information gain with Class Confidence Proportion (CCP) in place of confidence.

    Liu, Chawla, Cieslak & Chawla (2010) replace the rule confidence
    ``P(k|b)`` in the entropy by ``CCP(b -> k) = P(b|k) / sum_j P(b|j)``,
    which does not depend on the class priors, making the split selection
    insensitive to class imbalance. The parent's CCP distribution is uniform
    over its classes, and branches are weighted by their share of the cases.
    """
    children = np.asarray(children, dtype=float)
    ccp = _class_confidence_proportion(children)
    sizes = children.sum(axis=-1)
    weights = _safe_divide(sizes, sizes.sum(axis=-1, keepdims=True))
    branch_entropy = -xlogy(ccp, ccp).sum(axis=-1) / np.log(2)
    n_present = (children.sum(axis=-2) > 0).sum(axis=-1)
    return np.log2(np.maximum(n_present, 1)) - (weights * branch_entropy).sum(axis=-1)


def ccp_gini(parent, children):
    """Gini decrease with Class Confidence Proportion in place of confidence (Liu et al., 2010)."""
    children = np.asarray(children, dtype=float)
    ccp = _class_confidence_proportion(children)
    sizes = children.sum(axis=-1)
    weights = _safe_divide(sizes, sizes.sum(axis=-1, keepdims=True))
    n_present = (children.sum(axis=-2) > 0).sum(axis=-1)
    parent_gini = 1.0 - 1.0 / np.maximum(n_present, 1)
    return parent_gini - (weights * (1.0 - (ccp**2).sum(axis=-1))).sum(axis=-1)


SPLIT_EVALUATION = Registry("evaluate split", family="tree", parameter="split_evaluation")
SPLIT_EVALUATION.add(
    "information_gain", information_gain, ("info_gain", "inf", "i", "entropy"),
    description="Reduction of class entropy achieved by the split.",
    source="ID3", reference="Quinlan (1986), Machine Learning 1:81-106.",
)
SPLIT_EVALUATION.add(
    "gain_ratio", gain_ratio, ("gai", "gr"),
    description="Information gain divided by the split information (entropy of branch sizes).",
    source="C4.5", reference="Quinlan (1993), C4.5: Programs for Machine Learning.",
)
SPLIT_EVALUATION.add(
    "gini", gini, ("gin", "g"),
    description="Reduction of Gini impurity achieved by the split.",
    source="CART", reference="Breiman et al. (1984), Classification and Regression Trees.",
)
SPLIT_EVALUATION.add(
    "chi_square", chi_square, ("chi2", "chs", "c"),
    description="-log10 p-value of Pearson's chi-square test of the branch x class table.",
    source="CHAID", reference="Kass (1980), Applied Statistics 29:119-127.",
)
SPLIT_EVALUATION.add(
    "distance", distance, ("dis", "d", "mantaras", "distance_measure"),
    description="1 - Mantaras' normalised distance between the class and branch partitions.",
    source="Mantaras distance", reference="de Mantaras (1991), Machine Learning 6:81-92.",
)
SPLIT_EVALUATION.add(
    "misclassification", misclassification, ("error", "mis"),
    description="Reduction of the training misclassification rate.",
    source="Classic impurity", reference="Breiman et al. (1984), Classification and Regression Trees.",
)
SPLIT_EVALUATION.add(
    "dkm", dkm, ("kearns_mansour",),
    description="Decrease of the impurity sum_k sqrt(p_k (1 - p_k)).",
    source="DKM", reference="Kearns & Mansour (1996), STOC; Dietterich, Kearns & Mansour (1996), ICML.",
)
SPLIT_EVALUATION.add(
    "twoing", twoing, ("two",),
    description="CART twoing rule for binary splits; other splits are not eligible.",
    source="CART", reference="Breiman et al. (1984), Classification and Regression Trees.",
)
SPLIT_EVALUATION.add(
    "hellinger", hellinger, ("hel", "hellinger_distance"),
    description="Hellinger distance between class-conditional branch distributions; "
                "insensitive to class skew.",
    source="HDDT", reference="Cieslak & Chawla (2008), ECML PKDD; Cieslak et al. (2012), "
                             "Data Min. Knowl. Disc. 24:136-158.",
)
SPLIT_EVALUATION.add(
    "kolmogorov_smirnov", kolmogorov_smirnov, ("ks",),
    description="Largest difference between class-conditional probabilities of the left "
                "branch (binary splits only).",
    source="Friedman (1977)", reference="Friedman (1977), IEEE Trans. Computers C-26:404-408.",
)
SPLIT_EVALUATION.add(
    "g_statistic", g_statistic, ("g_test", "likelihood_ratio"),
    description="-log10 p-value of the likelihood-ratio (G) test of the branch x class table.",
    source="G-test", reference="Mingers (1989), Machine Learning 3:319-342.",
)
SPLIT_EVALUATION.add(
    "ccp", ccp_information_gain, ("ccp_information_gain", "class_confidence_proportion", "ccpdt"),
    description="Information gain computed with Class Confidence Proportion instead of "
                "confidence; insensitive to class imbalance.",
    source="CCPDT", reference="Liu, Chawla, Cieslak & Chawla (2010), SIAM SDM, pp. 766-777.",
)
SPLIT_EVALUATION.add(
    "ccp_gini", ccp_gini, ("class_confidence_proportion_gini",),
    description="Gini decrease computed with Class Confidence Proportion instead of confidence.",
    source="CCPDT", reference="Liu, Chawla, Cieslak & Chawla (2010), SIAM SDM, pp. 766-777.",
)


# ---------------------------------------------------------------------------
# Further split evaluations (entropy families, ranking, Bayesian, bias-corrected)
# ---------------------------------------------------------------------------
#
# A split evaluation may take keyword-only options after ``(parent, children)``;
# the tree binds the ones it knows: ``entropy_order`` (the estimator parameter)
# and ``prior`` (class distribution of the training data).


def _impurity_gain(parent, children, impurity):
    """``impurity(parent) - sum_b (n_b / n) impurity(child_b)``."""
    children = np.asarray(children, dtype=float)
    sizes = children.sum(axis=-1)
    n = sizes.sum(axis=-1)
    weighted = (sizes * impurity(children)).sum(axis=-1)
    return impurity(np.asarray(parent, dtype=float)) - _safe_divide(weighted, n)


def _proportions(counts):
    counts = np.asarray(counts, dtype=float)
    return _safe_divide(counts, counts.sum(axis=-1, keepdims=True))


def tsallis_entropy(counts, q=2.0):
    """Tsallis entropy ``(1 - sum_k p_k^q) / (q - 1)``; Shannon (nats) for ``q = 1``."""
    p = _proportions(counts)
    if abs(q - 1.0) < 1e-12:
        return -xlogy(p, p).sum(axis=-1)
    return (1.0 - (p**q).sum(axis=-1)) / (q - 1.0)


def renyi_entropy(counts, alpha=2.0):
    """Renyi entropy ``log2(sum_k p_k^alpha) / (1 - alpha)``; Shannon (bits) for ``alpha = 1``."""
    p = _proportions(counts)
    if abs(alpha - 1.0) < 1e-12:
        return -xlogy(p, p).sum(axis=-1) / np.log(2)
    total = (p**alpha).sum(axis=-1)
    return np.where(total > 0, np.log2(np.where(total > 0, total, 1.0)) / (1.0 - alpha), 0.0)


def tsallis(parent, children, *, entropy_order=2.0):
    """Decrease of Tsallis entropy of order ``q = entropy_order``.

    ``q -> 1`` gives information gain (in nats) and ``q = 2`` the Gini
    decrease, so the order tunes a family that contains both (Maszczyk &
    Duch, 2008; Wang, Song & Xia, 2015).
    """
    return _impurity_gain(parent, children, lambda c: tsallis_entropy(c, entropy_order))


def renyi(parent, children, *, entropy_order=2.0):
    """Decrease of Renyi entropy of order ``alpha = entropy_order`` (Maszczyk & Duch, 2008)."""
    return _impurity_gain(parent, children, lambda c: renyi_entropy(c, entropy_order))


def _grassberger_g(n):
    """Grassberger's ``G(n) = psi(n) + (-1)^n (psi((n + 1) / 2) - psi(n / 2)) / 2`` for n > 0."""
    n = np.asarray(n, dtype=float)
    safe = np.where(n > 0, n, 1.0)
    sign = np.where(np.floor(safe + 0.5) % 2 == 0, 1.0, -1.0)
    return np.where(n > 0, digamma(safe) + 0.5 * sign * (digamma((safe + 1) / 2)
                                                          - digamma(safe / 2)), 0.0)


def grassberger_entropy(counts):
    """Grassberger's bias-corrected entropy estimate ``log n - sum_k n_k G(n_k) / n`` (nats)."""
    counts = np.asarray(counts, dtype=float)
    n = counts.sum(axis=-1)
    terms = (counts * _grassberger_g(counts)).sum(axis=-1)
    return np.where(n > 0, np.log(np.where(n > 0, n, 1.0)) - _safe_divide(terms, n), 0.0)


def grassberger(parent, children):
    """Information gain with Grassberger's entropy estimator instead of the plug-in one.

    The plug-in entropy underestimates the entropy of small nodes, which
    favours splits into small, apparently pure branches; the corrected
    estimate reduces that bias at almost no cost (Nowozin, 2012). Counts are
    rounded for the parity term of the estimator when weights are fractional.
    """
    return _impurity_gain(parent, children, grassberger_entropy)


def asymmetric_entropy_measure(counts, w):
    """Asymmetric entropy ``sum_k p_k (1 - p_k) / ((1 - 2 w_k) p_k + w_k^2)``.

    Maximal at ``p = w`` rather than at the uniform distribution (Marcellin,
    Zighed & Ritschard, 2006; Zighed, Ritschard & Marcellin, 2010).
    """
    p = _proportions(counts)
    w = np.asarray(w, dtype=float)
    return _safe_divide(p * (1.0 - p), (1.0 - 2.0 * w) * p + w**2).sum(axis=-1)


def asymmetric_entropy(parent, children, *, prior=None):
    """Decrease of asymmetric entropy centred on the class distribution ``prior``.

    With ``prior`` = the training class distribution (the default), a node
    is most uncertain when it looks like the data as a whole, so splits that
    raise the share of a rare class above its base rate are rewarded: an
    imbalance-aware impurity.
    """
    parent = np.asarray(parent, dtype=float)
    if prior is None:
        prior = np.full(parent.shape[-1], 1.0 / parent.shape[-1])
    return _impurity_gain(parent, children, lambda c: asymmetric_entropy_measure(c, prior))


def auc_split(parent, children):
    """Area under the ROC curve of the split, minus 0.5 (AUCsplit).

    The branches are ranked by their share of the positive class; ranking
    the cases by their branch gives a ROC curve whose AUC measures how well
    the split separates the classes (ties within a branch count one half).
    For more than two classes the one-vs-rest AUCs are averaged with the
    class frequencies as weights. 0 means no separation (Ferri, Flach &
    Hernandez-Orallo, 2002).
    """
    children = np.asarray(children, dtype=float)
    sizes = children.sum(axis=-1)  # (C, B)
    class_total = children.sum(axis=-2)  # (C, K)
    n = class_total.sum(axis=-1)  # (C,)
    out = np.zeros(children.shape[:-2])
    weights = np.zeros_like(out)
    for k in range(children.shape[-1]):
        pos = children[..., k]
        neg = sizes - pos
        rate = _safe_divide(pos, sizes)
        order = np.argsort(-rate, axis=-1, kind="stable")
        pos_o = np.take_along_axis(pos, order, axis=-1)
        neg_o = np.take_along_axis(neg, order, axis=-1)
        above = np.cumsum(pos_o, axis=-1) - pos_o
        P, N = pos.sum(axis=-1), neg.sum(axis=-1)
        auc = _safe_divide((neg_o * (above + pos_o / 2.0)).sum(axis=-1), P * N)
        valid = (P > 0) & (N > 0)
        out += np.where(valid, auc, 0.0) * class_total[..., k] * valid
        weights += class_total[..., k] * valid
    return np.where(weights > 0, _safe_divide(out, weights) - 0.5, 0.0) * (n > 0)


def _log_marginal_likelihood(counts, alpha=1.0):
    """Log Dirichlet-multinomial marginal likelihood of class counts (symmetric prior)."""
    counts = np.asarray(counts, dtype=float)
    k = counts.shape[-1]
    n = counts.sum(axis=-1)
    return (gammaln(k * alpha) - gammaln(n + k * alpha)
            + (gammaln(counts + alpha) - gammaln(alpha)).sum(axis=-1))


def bayes_split(parent, children):
    """Log Bayes factor of the split against the leaf (Buntine, 1992).

    ``sum_b log ML(child_b) - log ML(parent)``, with the Dirichlet-multinomial
    marginal likelihood under a uniform Dirichlet(1) prior. Splits into many
    branches are penalised without an ad hoc normalisation. It is positive
    when the data favour the split, but because the best of many candidate
    thresholds is kept, it does not by itself stop growth on noise (Buntine
    also places a prior on tree structures): combine it with ``min_gain``
    or pruning.
    """
    children = np.asarray(children, dtype=float)
    return (_log_marginal_likelihood(children).sum(axis=-1)
            - _log_marginal_likelihood(np.asarray(parent, dtype=float)))


SPLIT_EVALUATION.add(
    "tsallis", tsallis, ("tsallis_entropy",),
    description="Decrease of Tsallis entropy of order entropy_order: Shannon at 1, Gini at 2.",
    source="Tsallis-entropy trees", reference="Maszczyk & Duch (2008), ICAISC, LNCS, pp. 643-651, "
    "doi:10.1007/978-3-540-69731-2_62; Wang, Song & Xia (2015), arXiv:1511.08136.",
    search={"entropy_order": [0.5, 1.5, 2.0, 3.0]},
)
SPLIT_EVALUATION.add(
    "renyi", renyi, ("renyi_entropy",),
    description="Decrease of Renyi entropy of order entropy_order (Shannon at 1).",
    source="Renyi-entropy trees", reference="Maszczyk & Duch (2008), ICAISC, LNCS, pp. 643-651, "
    "doi:10.1007/978-3-540-69731-2_62.",
    search={"entropy_order": [0.5, 1.5, 2.0, 3.0]},
)
SPLIT_EVALUATION.add(
    "grassberger", grassberger, ("grassberger_gain", "corrected_information_gain"),
    description="Information gain with Grassberger's bias-corrected entropy estimate, which "
                "is less optimistic about small, apparently pure branches.",
    source="Nowozin (2012)", reference="Nowozin (2012), Improved information gain estimates "
    "for decision tree induction, ICML; arXiv:1206.4620.",
)
SPLIT_EVALUATION.add(
    "asymmetric_entropy", asymmetric_entropy, ("asymmetric", "off_centered_entropy"),
    description="Decrease of an entropy whose maximum is the training class distribution "
                "instead of the uniform one; rewards raising a rare class above its base rate.",
    source="Asymmetric entropy", reference="Zighed, Ritschard & Marcellin (2010), Advances in "
    "Intelligent Information Systems, SCI 265, Springer, pp. 27-42.",
)
SPLIT_EVALUATION.add(
    "auc", auc_split, ("aucsplit", "roc"),
    description="AUC of the ranking of the cases by their branch's positive rate, minus 0.5 "
                "(one-vs-rest average for several classes); suits ranking and probability trees.",
    source="AUCsplit", reference="Ferri, Flach & Hernandez-Orallo (2002), Learning decision "
    "trees using the area under the ROC curve, ICML, pp. 139-146.",
)
SPLIT_EVALUATION.add(
    "bayes", bayes_split, ("bayesian", "buntine", "marginal_likelihood"),
    description="Log Bayes factor of the split vs the leaf (Dirichlet-multinomial marginal "
                "likelihoods); penalises many-branched splits without normalisation.",
    source="Buntine (1992)", reference="Buntine (1992), Learning classification trees, "
    "Statistics and Computing 2(2):63-73, doi:10.1007/BF01889584.",
)

# ---------------------------------------------------------------------------
# Create split (categorical) (CSC)
# ---------------------------------------------------------------------------


def multiway_split(category_counts, **_):
    """One branch per category (ID3, C4.5)."""
    m = len(category_counts)
    if m < 2:
        return []
    return [[np.array([i]) for i in range(m)]]


def binary_split(category_counts, max_exhaustive_categories=10, **_):
    """All two-group partitions of the categories (CART).

    Up to ``max_exhaustive_categories`` categories every partition is tried.
    Beyond that, categories are ordered by the proportion of the node's most
    frequent class and only the ``m - 1`` cuts along that order are tried
    (exact for two classes, Breiman et al. 1984).
    """
    counts = np.asarray(category_counts, dtype=float)
    m = len(counts)
    if m < 2:
        return []
    if m <= max_exhaustive_categories:
        candidates = []
        everything = np.arange(m)
        for mask in range(1, 2 ** (m - 1)):
            left = np.array([i for i in range(m - 1) if mask >> i & 1])
            right = np.setdiff1d(everything, left)
            candidates.append([left, right])
        return candidates
    target = int(np.argmax(counts.sum(axis=0)))
    order = np.argsort(_safe_divide(counts[:, target], counts.sum(axis=1)), kind="stable")
    return [[order[:cut], order[cut:]] for cut in range(1, m)]


def significant_split(
    category_counts,
    alpha_merge=0.05,
    alpha_split=0.05,
    max_exhaustive_categories=10,
    **_,
):
    """CHAID grouping of categories by the chi-square test.

    Repeatedly merges the pair of groups whose class distributions differ
    least, while the pair's p-value exceeds ``alpha_merge``. A merged group of
    three or more categories is split again into its most significant binary
    partition when that partition's p-value is below ``alpha_split``.
    """
    counts = np.asarray(category_counts, dtype=float)
    m = len(counts)
    if m < 2:
        return []
    groups = [[i] for i in range(m)]
    for _ in range(4 * m):
        while len(groups) > 1:
            best_p, best_pair = -1.0, None
            for a, b in itertools.combinations(range(len(groups)), 2):
                table = np.vstack([counts[groups[a]].sum(axis=0), counts[groups[b]].sum(axis=0)])
                p = contingency_pvalue(table)
                if p > best_p:
                    best_p, best_pair = p, (a, b)
            if best_p <= alpha_merge:
                break
            a, b = best_pair
            groups[a] = sorted(groups[a] + groups[b])
            del groups[b]
        resplit = False
        for gi, group in enumerate(groups):
            if len(group) < 3:
                continue
            sub = counts[group]
            best_p, best_parts = 1.0, None
            for left, right in binary_split(sub, max_exhaustive_categories):
                table = np.vstack([sub[left].sum(axis=0), sub[right].sum(axis=0)])
                p = contingency_pvalue(table)
                if p < best_p:
                    best_p, best_parts = p, (left, right)
            if best_parts is not None and best_p < alpha_split:
                left, right = best_parts
                groups[gi] = [group[i] for i in left]
                groups.append([group[i] for i in right])
                resplit = True
                break
        if not resplit:
            break
    if len(groups) < 2:
        return []
    return [[np.array(g) for g in groups]]


def pca_ordering_split(category_counts, **_):
    """Binary partitions along the first principal component of the class distributions.

    Each category's class-probability vector is projected on the first
    principal component of these vectors (weighted by category size); the
    ``m - 1`` cuts along that order are tried. Near-optimal for many classes
    and many categories in linear time, where Breiman's ordering is exact only
    for two classes (Coppersmith, Hong & Hosking, 1999).
    """
    counts = np.asarray(category_counts, dtype=float)
    m = len(counts)
    if m < 2:
        return []
    sizes = counts.sum(axis=1)
    p = _safe_divide(counts, sizes[:, None])
    total = sizes.sum()
    if total <= 0:
        return []
    mean = sizes @ p / total
    centred = p - mean
    cov = (centred * sizes[:, None]).T @ centred / total
    values, vectors = np.linalg.eigh(cov)
    order = np.argsort(p @ vectors[:, -1], kind="stable")
    return [[order[:cut], order[cut:]] for cut in range(1, m)]


CATEGORICAL_SPLIT = Registry("create split (categorical)", family="tree",
                             parameter="categorical_split")
CATEGORICAL_SPLIT.add(
    "binary", binary_split, ("bin", "b"),
    description="Best partition of the categories into two groups.",
    source="CART", reference="Breiman et al. (1984), Classification and Regression Trees.",
    search={"max_exhaustive_categories": [10]},
)
CATEGORICAL_SPLIT.add(
    "multiway", multiway_split, ("mul", "m", "multi"),
    description="One branch per category.",
    source="ID3 / C4.5", reference="Quinlan (1986); Quinlan (1993).",
)
CATEGORICAL_SPLIT.add(
    "significant", significant_split, ("sig", "s", "chaid"),
    description="Categories merged while their class distributions do not differ significantly.",
    source="CHAID", reference="Kass (1980), Applied Statistics 29:119-127.",
    search={"chaid_alpha_merge": [0.01, 0.05, 0.1], "chaid_alpha_split": [0.01, 0.05, 0.1]},
)
CATEGORICAL_SPLIT.add(
    "pca_ordering", pca_ordering_split, ("pca", "coppersmith"),
    description="Binary partitions along the first principal component of the categories' "
                "class distributions; near-optimal for many classes and categories.",
    source="Coppersmith, Hong & Hosking (1999)", reference="Coppersmith, Hong & Hosking (1999), "
    "Partitioning nominal attributes in decision trees, Data Mining and Knowledge Discovery "
    "3(2):197-217, doi:10.1023/A:1009869804967.",
)

# ---------------------------------------------------------------------------
# Create split (numerical) (CSN)
# ---------------------------------------------------------------------------
#
# Components share the signature
#
#     candidates = component(values, stats, criterion, min_leaf, rng=None, **options)
#
# ``values`` are the known values of one feature in the node, sorted
# ascending; ``stats`` are the per-sample statistics in the same order (class
# indicators times sample weight for classification). A candidate is a pair
# ``(score, thresholds)``: ``x <= thresholds[0]`` goes to branch 0,
# ``thresholds[0] < x <= thresholds[1]`` to branch 1, and so on.


def _cut_threshold(values, t):
    """Threshold between sorted values ``t`` and ``t + 1``."""
    lo, hi = values[t], values[t + 1]
    threshold = lo + (hi - lo) / 2.0
    return float(lo if threshold >= hi else threshold)


def _segments(cum, cuts):
    """Branch statistics of cutting after the sorted positions ``cuts``."""
    ends = np.append(np.asarray(cuts, dtype=np.intp), len(cum) - 1)
    upper = cum[ends]
    out = np.diff(np.vstack([np.zeros((1, cum.shape[1])), upper]), axis=0)
    return np.maximum(out, 0.0) if (cum[0] >= 0).all() and (np.diff(cum, axis=0) >= 0).all() \
        else out


def _score_binary_cuts(values, stats, criterion, min_leaf, positions):
    """Best binary cut among sorted ``positions`` (cut after index t); lowest wins ties."""
    n = len(values)
    positions = np.asarray(positions, dtype=np.intp)
    if len(positions) == 0:
        return []
    ok = (values[positions] < values[positions + 1]) & (positions + 1 >= min_leaf) & (
        n - positions - 1 >= min_leaf)
    positions = positions[ok]
    if len(positions) == 0:
        return []
    cum = np.cumsum(stats, axis=0)
    total = cum[-1]
    left = cum[positions]
    right = total - left
    if (stats >= 0).all():  # rounding of fractional weights must not create negative counts
        right = np.maximum(right, 0.0)
    children = np.stack([left, right], axis=1)
    scores = np.asarray(criterion(total, children), dtype=float)
    scores[np.isnan(scores)] = -np.inf
    top = scores.max()
    if not np.isfinite(top):
        return []
    best = int(np.argmax(scores >= top - 1e-9 * max(1.0, abs(top))))
    return [(float(scores[best]), [_cut_threshold(values, positions[best])])]


def binary_numerical_split(values, stats, criterion, min_leaf, **_):
    """Best threshold over all cut points between distinct values (C4.5, CART)."""
    return _score_binary_cuts(values, stats, criterion, min_leaf, np.arange(len(values) - 1))


def _snap(values, positions):
    """Move cut positions to the last index of their value run, dropping duplicates."""
    positions = np.searchsorted(values, values[np.asarray(positions, dtype=np.intp)], side="right") - 1
    return np.unique(positions[positions < len(values) - 1])


def quantile_numerical_split(values, stats, criterion, min_leaf, n_quantiles=32, **_):
    """Best threshold among ``n_quantiles`` quantile cut points (histogram-based trees)."""
    n = len(values)
    if n < 2:
        return []
    q = np.linspace(0, 1, int(n_quantiles) + 1)[1:-1]
    return _score_binary_cuts(values, stats, criterion, min_leaf,
                              _snap(values, np.floor(q * n).astype(np.intp)))


def binned_numerical_split(values, stats, criterion, min_leaf, n_quantiles=32, **_):
    """Best threshold among bin edges (XGBoost ``hist`` / LightGBM histogram trees).

    The trees compute the edges once per tree from the whole training sample
    (at most ``n_quantiles`` bins per feature) and score every node from bin
    histograms; called on its own, it bins the node's values.
    """
    return quantile_numerical_split(values, stats, criterion, min_leaf, n_quantiles=n_quantiles)


def random_numerical_split(values, stats, criterion, min_leaf, rng=None, **_):
    """One threshold drawn uniformly between the node's minimum and maximum (Extra-Trees)."""
    if len(values) < 2 or values[0] == values[-1]:
        return []
    rng = np.random.default_rng(rng) if not isinstance(rng, np.random.RandomState) else rng
    threshold = float(rng.uniform(values[0], values[-1]))
    t = int(np.searchsorted(values, threshold, side="right")) - 1
    if not 0 <= t < len(values) - 1:
        return []
    n = len(values)
    if t + 1 < min_leaf or n - t - 1 < min_leaf:
        return []
    cum = np.cumsum(stats, axis=0)
    right = cum[-1] - cum[t]
    if (stats >= 0).all():
        right = np.maximum(right, 0.0)
    children = np.stack([cum[t], right])[None]
    score = float(np.asarray(criterion(cum[-1], children))[0])
    if not np.isfinite(score):
        return []
    return [(score, [threshold])]


def _class_entropy(counts):
    return float(entropy(counts))


def mdl_numerical_split(values, stats, criterion, min_leaf, max_intervals=16, **_):
    """Multiway split by recursive entropy discretisation with the MDL stop (Fayyad & Irani).

    Cut points are added recursively while the information gain of a cut
    exceeds ``(log2(N - 1) + delta) / N`` (Fayyad & Irani, 1993). The
    resulting intervals form one branch each and the split is scored with the
    configured split evaluation. Classification only.
    """
    n = len(values)
    if n < 2:
        return []
    cum = np.cumsum(stats, axis=0)
    zero = np.zeros(stats.shape[1])
    cuts = []

    def segment_counts(a, b):  # rows a..b inclusive
        return cum[b] - (cum[a - 1] if a > 0 else zero)

    def recurse(a, b):
        if len(cuts) >= max_intervals - 1 or b - a + 1 < 2 * min_leaf:
            return
        total = segment_counts(a, b)
        positions = np.arange(a, b)
        positions = positions[(values[positions] < values[positions + 1])
                              & (positions - a + 1 >= min_leaf) & (b - positions >= min_leaf)]
        if len(positions) == 0:
            return
        left = cum[positions] - (cum[a - 1] if a > 0 else zero)
        children = np.stack([left, total - left], axis=1)
        gains = np.asarray(information_gain(total, children), dtype=float)
        i = int(np.argmax(gains))
        t, gain = int(positions[i]), float(gains[i])
        weight = float(total.sum())
        k = int(np.count_nonzero(total))
        k1, k2 = int(np.count_nonzero(left[i])), int(np.count_nonzero(total - left[i]))
        delta = np.log2(3.0**k - 2) - (k * _class_entropy(total) - k1 * _class_entropy(left[i])
                                       - k2 * _class_entropy(total - left[i]))
        if weight <= 1 or gain <= (np.log2(weight - 1) + delta) / weight:
            return
        cuts.append(t)
        recurse(a, t)
        recurse(t + 1, b)

    recurse(0, n - 1)
    if not cuts:
        return []
    cuts = sorted(cuts)
    children = _segments(cum, cuts)[None]
    score = float(np.asarray(criterion(cum[-1], children))[0])
    if not np.isfinite(score):
        return []
    return [(score, [_cut_threshold(values, t) for t in cuts])]


def chaid_numerical_split(values, stats, criterion, min_leaf, chaid_bins=10, alpha_merge=0.05,
                          **_):
    """CHAID on a numerical attribute: quantile bins, then merging of similar adjacent bins.

    The values are cut into up to ``chaid_bins`` equal-frequency intervals;
    the adjacent pair whose class distributions differ least is merged while
    its chi-square p-value exceeds ``alpha_merge`` (Kass, 1980). The remaining
    intervals form the branches. Classification only.
    """
    n = len(values)
    if n < 2:
        return []
    q = np.linspace(0, 1, int(chaid_bins) + 1)[1:-1]
    cuts = list(_snap(values, np.floor(q * n).astype(np.intp)))
    if not cuts:
        cuts = list(_snap(values, [n // 2 - 1])) if n >= 2 else []
    cum = np.cumsum(stats, axis=0)
    while len(cuts) >= 1:
        seg = _segments(cum, cuts)
        sizes = np.diff(np.concatenate([[-1], cuts, [n - 1]]))
        # Merge a too-small interval with its neighbour first.
        small = np.flatnonzero(sizes < min_leaf)
        if len(small):
            i = int(small[0])
            del cuts[min(i, len(cuts) - 1)]
            continue
        pvals = [contingency_pvalue(seg[i:i + 2]) for i in range(len(cuts))]
        i = int(np.argmax(pvals))
        if pvals[i] <= alpha_merge:
            break
        del cuts[i]
    if not cuts:
        return []
    children = _segments(cum, cuts)[None]
    score = float(np.asarray(criterion(cum[-1], children))[0])
    if not np.isfinite(score):
        return []
    return [(score, [_cut_threshold(values, t) for t in cuts])]


NUMERICAL_SPLIT = Registry("create split (numerical)", family="tree", parameter="numerical_split")
NUMERICAL_SPLIT.add(
    "binary", binary_numerical_split, ("bin", "b", "exhaustive"),
    description="Best binary threshold over all cut points between distinct values.",
    source="C4.5 / CART", reference="Quinlan (1993); Breiman et al. (1984).",
)
NUMERICAL_SPLIT.add(
    "quantile", quantile_numerical_split, ("histogram", "q"),
    description="Best binary threshold among quantile cut points only.",
    source="Histogram trees (SLIQ/LightGBM style)",
    reference="Mehta, Agrawal & Rissanen (1996), EDBT; Ke et al. (2017), NeurIPS.",
    search={"n_quantiles": [8, 16, 32, 64]},
)
NUMERICAL_SPLIT.add(
    "binned", binned_numerical_split, ("hist", "global_histogram", "xgboost_hist"),
    description="Best binary threshold among global bin edges: at most n_quantiles bins per "
                "feature, computed once per tree from the training sample (midpoints between "
                "distinct values, at quantiles when there are more values than bins); every "
                "node is scored from bin histograms, without sorting.",
    source="XGBoost hist / LightGBM", reference="Ke et al. (2017), LightGBM: a highly efficient "
    "gradient boosting decision tree, NeurIPS; Chen & Guestrin (2016), KDD, pp. 785-794.",
    search={"n_quantiles": [32, 64, 255]},
)
NUMERICAL_SPLIT.add(
    "random", random_numerical_split, ("extra", "extra_trees", "r"),
    description="A single threshold drawn uniformly between the node's minimum and maximum.",
    source="Extra-Trees", reference="Geurts, Ernst & Wehenkel (2006), Machine Learning 63:3-42.",
)
NUMERICAL_SPLIT.add(
    "multiway_mdl", mdl_numerical_split, ("mdl", "fayyad_irani", "mdlp"),
    description="Multiway split into the intervals of recursive entropy discretisation with the "
                "MDL stop.",
    source="Fayyad & Irani (1993)", reference="Fayyad & Irani (1993), IJCAI, pp. 1022-1027.",
)
NUMERICAL_SPLIT.add(
    "chaid", chaid_numerical_split, ("chaid_bins", "significant", "s"),
    description="Equal-frequency bins merged while adjacent bins do not differ significantly.",
    source="CHAID", reference="Kass (1980), Applied Statistics 29:119-127.",
    search={"chaid_bins": [5, 10, 20]},
)

#: Numerical split components that only make sense for class labels.
CLASSIFICATION_ONLY_NUMERICAL = ("multiway_mdl", "chaid")


def resolve_numerical_split(spec):
    """Turn a numerical split spec (name, callable or list) into ``[(name, callable)]``."""
    if isinstance(spec, str):
        if spec.strip().lower() in ("all", "a"):
            return [(n, NUMERICAL_SPLIT.get(n)) for n in NUMERICAL_SPLIT.names()]
        return [(NUMERICAL_SPLIT.canonical(spec), NUMERICAL_SPLIT.get(spec))]
    if callable(spec):
        return [(None, spec)]
    if isinstance(spec, (list, tuple)) and len(spec) > 0:
        out = []
        for item in spec:
            out.extend(resolve_numerical_split(item))
        return out
    raise ValueError(
        f"Invalid numerical_split {spec!r}: use one of {NUMERICAL_SPLIT.names()}, a callable, "
        "or a list of these."
    )


def resolve_categorical_split(spec):
    """Turn a categorical split spec ("all", a name, a callable or a list) into callables."""
    if isinstance(spec, str):
        if spec.strip().lower() in ("all", "a"):
            return [CATEGORICAL_SPLIT.get(n) for n in ("binary", "multiway", "significant")]
        return [CATEGORICAL_SPLIT.get(spec)]
    if callable(spec):
        return [spec]
    if isinstance(spec, (list, tuple)) and len(spec) > 0:
        out = []
        for item in spec:
            out.extend(resolve_categorical_split(item))
        return out
    raise ValueError(
        f"Invalid categorical_split {spec!r}: use 'all', one of "
        f"{CATEGORICAL_SPLIT.names()}, a callable, or a list of these."
    )


# ---------------------------------------------------------------------------
# Remove insignificant attributes (RIA)
# ---------------------------------------------------------------------------


class SignificanceFilter:
    """Remove insignificant attributes at each node ("chs/anf" in WhiBo).

    Each candidate attribute is tested against the class: categorical
    attributes with Pearson's chi-square test, numerical ones with the one-way
    ANOVA F test (Loh & Shih, 1997). Only significant attributes are then
    considered for splitting the node.

    Parameters
    ----------
    alpha : float, default=0.05
        Keep attributes whose p-value is below ``alpha``. Used when
        ``remove_fraction`` is None and ``keep_best_only`` is False.
    remove_fraction : float in (0, 1), default=None
        Instead of a threshold, drop this fraction of the least significant
        attributes (the paper's 40/60/80 % experiments).
    keep_best_only : bool, default=False
        Keep only the single most significant attribute.
    fallback : {"best", "none"}, default="best"
        What to do when no attribute passes ``alpha``: keep the most
        significant one, or keep none (the node becomes a leaf).
    """

    def __init__(self, alpha=0.05, remove_fraction=None, keep_best_only=False, fallback="best"):
        self.alpha = alpha
        self.remove_fraction = remove_fraction
        self.keep_best_only = keep_best_only
        self.fallback = fallback

    def __repr__(self):
        return (
            f"SignificanceFilter(alpha={self.alpha}, remove_fraction={self.remove_fraction}, "
            f"keep_best_only={self.keep_best_only}, fallback={self.fallback!r})"
        )

    def p_values(self, X, y, n_classes, is_categorical, features):
        """P-value of the association between each feature and the class."""
        return attribute_pvalues(X, y, n_classes, is_categorical, features)

    def select(self, X, y, n_classes, is_categorical, features):
        """Return the subset of ``features`` to consider at this node."""
        features = np.asarray(features)
        if len(features) == 0:
            return features
        pvals = self.p_values(X, y, n_classes, is_categorical, features)
        order = np.argsort(pvals, kind="stable")
        if self.keep_best_only:
            return features[order[:1]]
        if self.remove_fraction is not None:
            n_keep = max(1, int(np.ceil(len(features) * (1.0 - self.remove_fraction))))
            return np.sort(features[order[:n_keep]])
        keep = features[pvals < self.alpha]
        if len(keep) == 0 and self.fallback == "best":
            return features[order[:1]]
        return keep


def attribute_pvalues(X, y, n_classes, is_categorical, features):
    """P-value of the association of each feature with the class.

    Chi-square test for categorical features (code ``-1``, missing, is
    ignored), one-way ANOVA F test for numerical ones (NaN is ignored).
    """
    features = np.asarray(features, dtype=np.intp)
    pvals = np.ones(len(features))
    cat = np.asarray(is_categorical)[features] if len(features) else np.zeros(0, bool)
    for i in np.flatnonzero(cat):
        col = X[:, features[i]]
        known = col >= 0
        codes, inverse = np.unique(col[known], return_inverse=True)
        table = np.zeros((len(codes), n_classes))
        np.add.at(table, (inverse, y[known]), 1)
        pvals[i] = contingency_pvalue(table)
    numeric = np.flatnonzero(~cat)
    if len(numeric):
        block = X[:, features[numeric]]
        complete = ~np.isnan(block).any(axis=0)
        if complete.any():
            pvals[numeric[complete]] = anova_pvalues(block[:, complete], y)
        for i in np.flatnonzero(~complete):
            known = ~np.isnan(block[:, i])
            if known.sum() > 2:
                pvals[numeric[i]] = anova_pvalues(block[known, i:i + 1], y[known])[0]
    return pvals


RIA = Registry("remove insignificant attributes", family="tree",
               parameter="remove_insignificant", optional=True)
RIA.add(
    "chi2_anova", SignificanceFilter, ("chs/anf", "chs_anf", "c", "significance"),
    description="Keep only attributes significantly associated with the class at each node "
                "(chi-square for categorical, ANOVA F for numerical).",
    source="QUEST / WhiBo", reference="Loh & Shih (1997), Statistica Sinica 7:815-840.",
    search={"ria_alpha": [0.01, 0.05, 0.1]},
)


def resolve_attribute_filter(spec, alpha):
    if spec is None or (isinstance(spec, str) and spec.lower() in ("none", "!")):
        return None
    if isinstance(spec, str):
        if spec in RIA:
            return SignificanceFilter(alpha=alpha)
        raise ValueError(
            f"Unknown remove_insignificant {spec!r}: use None, 'chi2_anova' or a SignificanceFilter."
        )
    if hasattr(spec, "select"):
        return spec
    raise TypeError("remove_insignificant must be None, 'chi2_anova' or an object with .select().")


# ---------------------------------------------------------------------------
# Select attribute (SA)
# ---------------------------------------------------------------------------
#
# Separates *which* attribute to split on from *where* to split it. A
# component returns the attributes the split search may use at this node; an
# empty array stops splitting. Signature::
#
#     features = component(X, y, n_classes, is_categorical, features, *, rng,
#                          alpha, max_features)


def significance_selection(X, y, n_classes, is_categorical, features, **_):
    """The single attribute most associated with the class (smallest p-value).

    The split point is then searched on that attribute only, which removes
    the selection bias towards attributes with many possible splits (QUEST,
    Loh & Shih 1997; GUIDE, Loh 2002).
    """
    if len(features) == 0:
        return features
    pvals = attribute_pvalues(X, y, n_classes, is_categorical, features)
    return np.asarray(features)[[int(np.argmin(pvals))]]


def conditional_inference_selection(X, y, n_classes, is_categorical, features, alpha=0.05, **_):
    """Bonferroni-adjusted significance selection with a stop (conditional inference trees).

    The attribute with the smallest adjusted p-value ``min(1, m p)`` is used;
    when even that is not below ``alpha`` the node is not split (Hothorn,
    Hornik & Zeileis, 2006; with chi-square / ANOVA tests instead of
    permutation tests).
    """
    if len(features) == 0:
        return features
    pvals = attribute_pvalues(X, y, n_classes, is_categorical, features)
    adjusted = np.minimum(1.0, pvals * len(features))
    best = int(np.argmin(adjusted))
    if adjusted[best] >= alpha:
        return np.zeros(0, dtype=np.intp)
    return np.asarray(features)[[best]]


def resolve_max_features(max_features, n_features):
    """Number of features for ``max_features`` (None, int, float, "sqrt" or "log2")."""
    if max_features is None:
        return max(1, int(np.sqrt(n_features)))
    if isinstance(max_features, str):
        if max_features == "sqrt":
            return max(1, int(np.sqrt(n_features)))
        if max_features == "log2":
            return max(1, int(np.log2(n_features))) if n_features > 1 else 1
        raise ValueError("max_features must be None, an int, a float in (0, 1], 'sqrt' or 'log2'.")
    if isinstance(max_features, (int, np.integer)):
        return int(min(max(max_features, 1), n_features))
    return max(1, int(float(max_features) * n_features))


def random_selection(X, y, n_classes, is_categorical, features, rng=None, max_features=None, **_):
    """A random subset of ``max_features`` attributes per node (random subspace, Random Forest)."""
    features = np.asarray(features)
    k = resolve_max_features(max_features, len(features))
    if k >= len(features):
        return features
    return np.sort(rng.choice(features, size=k, replace=False))


def _guide_bins(col, categorical):
    """Groups for GUIDE's curvature test: quartile bins or categories, missing as its own group."""
    if categorical:
        codes = np.where(col >= 0, col, -1).astype(np.intp)
        return np.where(codes >= 0, codes + 1, 0)
    known = ~np.isnan(col)
    bins = np.zeros(len(col), dtype=np.intp)
    if known.any():
        values = col[known]
        edges = np.unique(np.quantile(values, [0.25, 0.5, 0.75]))
        if len(np.unique(values)) <= 4:
            edges = np.unique(values)[:-1]
        bins[known] = np.searchsorted(edges, values, side="left") + 1
    return bins


def guide_selection(X, y, n_classes, is_categorical, features, **_):
    """GUIDE's curvature tests: the attribute with the smallest chi-square p-value.

    Each numerical attribute is cut at its sample quartiles (categorical ones
    keep their categories; missing values form their own group) and tested
    against the class with a chi-square test of independence; for regression
    the class is replaced by the sign of the residual from the node mean.
    Binning every attribute into a few groups removes the bias towards
    attributes with many split points (Loh, 2002, 2009). The split point is
    then found by the split components. Interaction tests and the bootstrap
    bias calibration of GUIDE are not included.
    """
    features = np.asarray(features)
    if len(features) == 0:
        return features
    if n_classes:
        target, n_target = np.asarray(y, dtype=np.intp), n_classes
    else:
        y = np.asarray(y, dtype=float)
        target, n_target = (y >= y.mean()).astype(np.intp), 2
    is_categorical = np.asarray(is_categorical)
    pvals = np.ones(len(features))
    for i, j in enumerate(features):
        bins = _guide_bins(X[:, j], bool(is_categorical[j]))
        table = np.zeros((int(bins.max()) + 1, n_target))
        np.add.at(table, (bins, target), 1.0)
        pvals[i] = contingency_pvalue(table)
    return features[[int(np.argmin(pvals))]]


def permutation_selection(X, y, n_classes, is_categorical, features, rng=None, alpha=0.05,
                          score_feature=None, n_permutations=99, **_):
    """Attribute with the smallest permutation p-value of its best split score; stop if none.

    For each attribute, the best split score (by ``split_evaluation``) is
    compared with the scores obtained after randomly permuting the class
    labels of the node ``n_permutations`` times; its p-value is the share of
    permutations that score at least as well. The attribute with the smallest
    p-value is split; when even that is not below ``alpha`` the node becomes a
    leaf. This makes any split evaluation unbiased with respect to the number
    of possible splits and valid at small nodes (Frank & Witten, 1998). An
    attribute stops being permuted as soon as its p-value can no longer fall
    below ``alpha``, which does not change the result.
    """
    features = np.asarray(features)
    if len(features) == 0 or score_feature is None:
        return features
    n = len(y)
    observed = np.array([score_feature(j, None) for j in features])
    exceed = np.ones(len(features))
    limit = alpha * (n_permutations + 1)
    perms = [rng.permutation(n) for _ in range(n_permutations)]
    for i, j in enumerate(features):
        if not np.isfinite(observed[i]):
            exceed[i] = n_permutations + 1
            continue
        tolerance = 1e-9 * max(1.0, abs(observed[i]))
        for perm in perms:
            exceed[i] += score_feature(j, perm) >= observed[i] - tolerance
            if exceed[i] >= limit:  # cannot become significant: stop permuting this attribute
                exceed[i] = n_permutations + 1
                break
    pvals = exceed / (n_permutations + 1)
    best = min(range(len(features)), key=lambda i: (pvals[i], -observed[i]))
    if pvals[best] >= alpha:
        return np.zeros(0, dtype=np.intp)
    return features[[best]]


ATTRIBUTE_SELECTION = Registry("select attribute", family="tree", parameter="attribute_selection",
                               optional=True)
ATTRIBUTE_SELECTION.add(
    "significance", significance_selection, ("quest", "unbiased"),
    description="Split only the attribute most associated with the class (smallest p-value).",
    source="QUEST / GUIDE", reference="Loh & Shih (1997), Statistica Sinica 7:815-840; "
                                      "Loh (2002), Statistica Sinica 12:361-386.",
)
ATTRIBUTE_SELECTION.add(
    "ctree", conditional_inference_selection, ("conditional_inference", "cit"),
    description="Bonferroni-adjusted significance selection; stop when no attribute is "
                "significant.",
    source="Conditional inference trees",
    reference="Hothorn, Hornik & Zeileis (2006), J. Comput. Graph. Stat. 15:651-674.",
    search={"selection_alpha": [0.01, 0.05, 0.1]},
)
ATTRIBUTE_SELECTION.add(
    "random", random_selection, ("random_subspace", "random_forest", "rf"),
    description="Search the split among a random subset of max_features attributes per node.",
    source="Random Forest", reference="Breiman (2001), Machine Learning 45:5-32; "
                                      "Ho (1998), IEEE TPAMI 20:832-844.",
    search={"max_features": ["sqrt", "log2", 0.5]},
)
ATTRIBUTE_SELECTION.add(
    "guide", guide_selection, ("curvature",),
    description="Split only the attribute with the smallest p-value of GUIDE's curvature test "
                "(chi-square of class, or residual sign, vs quartile bins).",
    source="GUIDE", reference="Loh (2002), Statistica Sinica 12:361-386; Loh (2009), Annals of "
    "Applied Statistics 3(4):1710-1737, doi:10.1214/09-AOAS260.",
)
ATTRIBUTE_SELECTION.add(
    "permutation", permutation_selection, ("permutation_test",),
    description="Split the attribute whose best split score has the smallest permutation-test "
                "p-value; stop when it is not below selection_alpha.",
    source="Frank & Witten (1998)", reference="Frank & Witten (1998), Using a permutation test "
    "for attribute selection in decision trees, ICML, pp. 152-160.",
    search={"selection_alpha": [0.01, 0.05, 0.1]},
)


# ---------------------------------------------------------------------------
# Handle missing values (MV)
# ---------------------------------------------------------------------------
# The strategies are implemented by the estimator; the registry documents them.

MISSING_VALUES = Registry("handle missing values", family="tree", parameter="missing_values",
                          searchable=False)
MISSING_VALUES.add(
    "error", "error", ("raise", "none"),
    description="Missing values are not allowed.",
    source="-", reference="-",
)
MISSING_VALUES.add(
    "impute", "impute", ("mean_mode", "global_imputation"),
    description="Replace missing values by the training mean (numerical) or mode (categorical).",
    source="Classic preprocessing", reference="Little & Rubin (2002), Statistical Analysis "
                                              "with Missing Data.",
)
MISSING_VALUES.add(
    "majority", "majority", ("largest_branch", "default_branch"),
    description="Splits are scored on known values; missing values follow the largest branch.",
    source="Majority branch", reference="Quinlan (1989), Proc. 6th Int. Workshop on Machine "
                                        "Learning, pp. 164-168.",
)
MISSING_VALUES.add(
    "c45", "c45", ("fractional", "probabilistic", "c4.5"),
    description="Scores scaled by the known fraction; cases with a missing value go down every "
                "branch with fractional weights, at fit and at prediction.",
    source="C4.5", reference="Quinlan (1993), C4.5: Programs for Machine Learning.",
)
MISSING_VALUES.add(
    "learned_direction", "learned_direction", ("sparsity_aware", "default_direction"),
    description="Every split learns the branch for missing values: each candidate is scored "
                "with the missing values in each branch, and the split of the known from the "
                "missing values is a candidate too. Splits that saw no missing value send "
                "them left (right when the feature had missing values in training).",
    source="XGBoost", reference="Chen & Guestrin (2016), XGBoost: a scalable tree boosting "
                                "system, KDD, pp. 785-794.",
)
MISSING_VALUES.add(
    "surrogate", "surrogate", ("surrogates", "cart"),
    description="Missing values follow the best surrogate splits on other attributes, then the "
                "largest branch.",
    source="CART", reference="Breiman et al. (1984), Classification and Regression Trees.",
    search={"max_surrogates": [1, 5]},
)


# ---------------------------------------------------------------------------
# Stop criteria (catalogue only: estimator parameters)
# ---------------------------------------------------------------------------

STOP_CRITERIA = Registry("stop criteria", family="tree", parameter=None, searchable=False)
for _name, _description, _source, _search in (
    ("max_depth", "Do not split nodes at this depth.", "C4.5 / CART",
     {"max_depth": [None, 3, 5, 10]}),
    ("min_samples_split", "Do not split nodes with fewer cases.", "CART",
     {"min_samples_split": [2, 5, 10, 20]}),
    ("min_samples_leaf", "Every branch must receive at least this many cases.", "C4.5",
     {"min_samples_leaf": [1, 2, 5, 10]}),
    ("min_gain", "Do not split when the best split scores at most this value.", "ID3",
     {"min_gain": [0.0, 0.01]}),
    ("stop_alpha", "Do not split when the chosen split's branch x class table is not "
                   "significant at this level (pre-pruning).", "CHAID",
     {"stop_alpha": [None, 0.01, 0.05]}),
    ("max_leaf_nodes", "Grow best-first and stop at this number of leaves.", "Best-first trees",
     {"max_leaf_nodes": [None, 8, 16, 32]}),
    ("max_purity", "Do not split nodes whose majority class share reaches this value.",
     "Purity stop", {"max_purity": [None, 0.95, 0.99]}),
):
    STOP_CRITERIA.add(_name, _name, description=_description, source=_source,
                      reference="Rokach & Maimon (2015), Data Mining with Decision Trees, 2nd ed.",
                      search=_search)
