"""Reusable components of component-based Bayesian network classifiers.

Sub-problems
------------
* Discretize numerical attributes - ``equal_width``, ``equal_frequency``,
  ``mdl`` (Fayyad-Irani), or keep them numerical with a class-conditional
  density: ``gaussian`` or ``kde``.
* Learn structure - ``naive_bayes``, ``selective_nb``, ``tan``, ``fan``,
  ``kdb``, ``aode``.
* Estimate parameters - ``mle``, ``laplace``, ``dirichlet``, ``m_estimate``,
  ``backoff``.

Discretization components share the signature::

    cuts = component(x, y, w, n_classes, n_bins=10)

where ``x`` holds the known (non-missing) values of one feature with positive
weight, and ``cuts`` is a sorted array of cut points (bin ``b`` holds the
values ``cuts[b - 1] <= x < cuts[b]``).

Structure components share the signature::

    structure = component(context)

``context`` is a :class:`StructureContext`; the result is a
:class:`Structure`.

Parameter estimation components share the signature::

    probabilities = component(counts, *, marginal, class_conditional, alpha, m, n0)

``counts`` has shape ``(n_classes, n_parent_configurations, n_values)`` and
the result has the same shape and sums to one along the last axis.
``marginal`` (shape ``(n_values,)``) and ``class_conditional`` (shape
``(n_classes, n_values)``) are Laplace estimates of ``P(x)`` and ``P(x|c)``.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy import stats

from .._registry import Registry

# ----------------------------------------------------------------------
# Discretization
# ----------------------------------------------------------------------


class ContinuousDensity:
    """Marker component: keep a numerical attribute and model ``p(x | c)`` with a density.

    A numerical attribute modelled this way can depend only on the class: it
    is never given attribute parents, and it is never a parent itself.
    """

    def __init__(self, kind):
        self.kind = kind

    def __repr__(self):
        return f"ContinuousDensity({self.kind!r})"


GAUSSIAN = ContinuousDensity("gaussian")
KDE = ContinuousDensity("kde")


def _midpoint(lo, hi):
    cut = lo + (hi - lo) / 2.0
    return cut if cut > lo else hi


def equal_width(x, y, w, n_classes, n_bins=10, **_):
    """``n_bins`` intervals of equal width between the smallest and largest value."""
    if len(x) == 0:
        return np.empty(0)
    lo, hi = float(np.min(x)), float(np.max(x))
    if not hi > lo:
        return np.empty(0)
    return lo + (hi - lo) * np.arange(1, n_bins) / n_bins


def equal_frequency(x, y, w, n_classes, n_bins=10, **_):
    """``n_bins`` intervals holding (about) the same total weight of cases."""
    if len(x) == 0:
        return np.empty(0)
    order = np.argsort(x, kind="mergesort")
    xs, cw = x[order], np.cumsum(w[order])
    total = cw[-1]
    cuts = []
    for q in range(1, n_bins):
        i = int(np.searchsorted(cw, q * total / n_bins - 1e-12 * total, side="left"))
        if i >= len(xs) - 1:
            break
        nxt = np.searchsorted(xs, xs[i], side="right")
        if nxt >= len(xs):
            break
        cut = _midpoint(xs[i], xs[nxt])
        if not cuts or cut > cuts[-1]:
            cuts.append(cut)
    return np.array(cuts, dtype=float)


def _entropy_rows(counts):
    """Entropy (bits) of each row of a count matrix."""
    tot = counts.sum(axis=-1, keepdims=True)
    with np.errstate(divide="ignore", invalid="ignore"):
        p = np.where(tot > 0, counts / np.where(tot > 0, tot, 1.0), 0.0)
        logs = np.where(p > 0, np.log2(np.where(p > 0, p, 1.0)), 0.0)
    return -(p * logs).sum(axis=-1)


def mdl(x, y, w, n_classes, **_):
    """Supervised entropy discretization with the MDL stopping rule (Fayyad & Irani, 1993).

    Recursively places the cut that minimises the class entropy of the two
    intervals and keeps it only when the information gain exceeds
    ``(log2(N - 1) + delta) / N``.
    """
    if len(x) < 2:
        return np.empty(0)
    order = np.argsort(x, kind="mergesort")
    xs, ys, ws = x[order], y[order], w[order]
    onehot = np.zeros((len(xs), n_classes))
    onehot[np.arange(len(xs)), ys] = ws
    cuts = []
    stack = [(0, len(xs))]
    while stack:
        lo, hi = stack.pop()
        seg = xs[lo:hi]
        if len(seg) < 2 or seg[0] == seg[-1]:
            continue
        cum = np.cumsum(onehot[lo:hi], axis=0)
        total = cum[-1]
        n = total.sum()
        if n <= 1:
            continue
        boundary = np.flatnonzero(seg[:-1] < seg[1:])
        left = cum[boundary]
        right = total - left
        nl, nr = left.sum(axis=1), right.sum(axis=1)
        e = (nl * _entropy_rows(left) + nr * _entropy_rows(right)) / n
        b = int(np.argmin(e))
        t = boundary[b]
        h = float(_entropy_rows(total[None])[0])
        h1 = float(_entropy_rows(left[b][None])[0])
        h2 = float(_entropy_rows(right[b][None])[0])
        gain = h - e[b]
        k, k1, k2 = (int(np.count_nonzero(v > 0)) for v in (total, left[b], right[b]))
        delta = np.log2(3.0**k - 2.0) - (k * h - k1 * h1 - k2 * h2)
        if gain > (np.log2(n - 1.0) + delta) / n:
            cuts.append(_midpoint(seg[t], seg[t + 1]))
            stack.append((lo, lo + t + 1))
            stack.append((lo + t + 1, hi))
    return np.array(sorted(cuts), dtype=float)


DISCRETIZATION = Registry("discretize numerical attributes", family="bayes",
                          parameter="discretization")
DISCRETIZATION.add(
    "mdl", mdl, ("fayyad_irani", "entropy_mdl", "fi"),
    description="Supervised recursive entropy splitting with the MDL stopping rule.",
    source="Fayyad & Irani", reference="Fayyad & Irani (1993), IJCAI, pp. 1022-1027.",
)
DISCRETIZATION.add(
    "equal_width", equal_width, ("ew", "uniform"),
    description="n_bins intervals of equal width.",
    source="Unsupervised binning", reference="Dougherty, Kohavi & Sahami (1995), ICML.",
    search={"n_bins": [5, 10, 20]},
)
DISCRETIZATION.add(
    "equal_frequency", equal_frequency, ("ef", "quantile"),
    description="n_bins intervals holding about the same number of cases.",
    source="Unsupervised binning", reference="Dougherty, Kohavi & Sahami (1995), ICML.",
    search={"n_bins": [5, 10, 20]},
)
DISCRETIZATION.add(
    "gaussian", GAUSSIAN, ("none_gaussian", "none", "normal"),
    description="No discretization: Gaussian class-conditional density (attribute depends on "
                "the class only).",
    source="Gaussian naive Bayes", reference="John & Langley (1995), UAI, pp. 338-345.",
)
DISCRETIZATION.add(
    "kde", KDE, ("kernel", "flexible_bayes"),
    description="No discretization: Gaussian kernel density per class with Silverman's "
                "bandwidth (attribute depends on the class only).",
    source="Flexible Bayes", reference="John & Langley (1995), UAI, pp. 338-345.",
)

# ----------------------------------------------------------------------
# Structure learning
# ----------------------------------------------------------------------


@dataclass
class StructureContext:
    """Training data handed to a structure component.

    Attributes
    ----------
    D : ndarray of int of shape (n_samples, n_features)
        Discrete codes (-1 = missing); -1 for every numerical density feature.
    X : ndarray of shape (n_samples, n_features)
        Raw values of the numerical density features (NaN elsewhere).
    is_discrete : ndarray of bool of shape (n_features,)
    cards : ndarray of int of shape (n_features,)
        Number of values of each discrete feature (0 for density features).
    y : ndarray of int of shape (n_samples,)
    w : ndarray of shape (n_samples,)
    n_classes : int
    options : dict
        Estimator settings (``kdb_k``, ``fan_alpha``, ...).
    """

    D: np.ndarray
    X: np.ndarray
    is_discrete: np.ndarray
    cards: np.ndarray
    y: np.ndarray
    w: np.ndarray
    n_classes: int
    options: dict = field(default_factory=dict)


@dataclass
class Structure:
    """Result of a structure component.

    Attributes
    ----------
    parents : list
        For every feature, a tuple of attribute parents (the class is always a
        parent) or None when the feature is left out of the model.
    aode : bool
        If True, the model averages one super-parent one-dependence estimator
        per discrete feature (``parents`` is then ignored).
    edges : list of (int, int, float)
        Attribute-to-attribute edges ``(parent, child, weight)`` for inspection.
    """

    parents: list
    aode: bool = False
    edges: list = field(default_factory=list)


def _joint_counts(ctx, i, j):
    """Weighted counts of shape (n_classes, r_i, r_j) on rows where both features are known."""
    a, b = ctx.D[:, i], ctx.D[:, j]
    ok = (a >= 0) & (b >= 0)
    counts = np.zeros((ctx.n_classes, ctx.cards[i], ctx.cards[j]))
    np.add.at(counts, (ctx.y[ok], a[ok], b[ok]), ctx.w[ok])
    return counts


def _mutual_information(joint):
    """Mutual information (bits) of a joint count table over its last two axes, given axis 0."""
    n = joint.sum()
    if n <= 0:
        return 0.0
    p = joint / n
    pc = p.sum(axis=(1, 2), keepdims=True)
    pca = p.sum(axis=2, keepdims=True)
    pcb = p.sum(axis=1, keepdims=True)
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = p * pc / (pca * pcb)
        terms = np.where(p > 0, p * np.log2(np.where(p > 0, ratio, 1.0)), 0.0)
    return float(max(terms.sum(), 0.0))


def class_mutual_information(ctx, j):
    """I(X_j; C) in bits on the rows where X_j is known."""
    x = ctx.D[:, j]
    ok = x >= 0
    counts = np.zeros((1, ctx.n_classes, ctx.cards[j]))
    np.add.at(counts, (0, ctx.y[ok], x[ok]), ctx.w[ok])
    return _mutual_information(counts)


def conditional_mutual_information(ctx, i, j):
    """I(X_i; X_j | C) in bits and the weight of the rows it was computed on."""
    joint = _joint_counts(ctx, i, j)
    return _mutual_information(joint), float(joint.sum())


def _orient_forest(n_features, edges):
    """Direct the undirected forest ``edges`` away from the lowest feature of each tree."""
    adjacency = {v: [] for v in range(n_features)}
    for i, j, weight in edges:
        adjacency[i].append((j, weight))
        adjacency[j].append((i, weight))
    parents = [() for _ in range(n_features)]
    directed, seen = [], set()
    for root in range(n_features):
        if root in seen:
            continue
        seen.add(root)
        queue = [root]
        while queue:
            v = queue.pop(0)
            for u, weight in sorted(adjacency[v]):
                if u not in seen:
                    seen.add(u)
                    parents[u] = (v,)
                    directed.append((v, u, weight))
                    queue.append(u)
    return parents, directed


def _maximum_spanning_forest(ctx, candidates, keep=None):
    """Kruskal's algorithm on conditional mutual information between discrete features."""
    pairs = []
    for a, i in enumerate(candidates):
        for j in candidates[a + 1:]:
            cmi, n = conditional_mutual_information(ctx, i, j)
            if keep is None or keep(i, j, cmi, n):
                pairs.append((-cmi, i, j))
    pairs.sort()
    root = list(range(ctx.D.shape[1]))

    def find(v):
        while root[v] != v:
            root[v] = root[root[v]]
            v = root[v]
        return v

    edges = []
    for neg, i, j in pairs:
        ri, rj = find(i), find(j)
        if ri != rj:
            root[ri] = rj
            edges.append((i, j, -neg))
    return _orient_forest(ctx.D.shape[1], edges)


def naive_bayes(ctx):
    """Every attribute depends on the class only."""
    return Structure(parents=[() for _ in range(ctx.D.shape[1])])


def tan(ctx):
    """Tree-augmented naive Bayes: maximum spanning tree of I(X_i; X_j | C) (Chow-Liu)."""
    candidates = list(np.flatnonzero(ctx.is_discrete))
    parents, edges = _maximum_spanning_forest(ctx, candidates)
    return Structure(parents=parents, edges=edges)


def fan(ctx):
    """Forest-augmented naive Bayes: a TAN that keeps only significant dependencies.

    An edge enters the spanning forest only when the likelihood-ratio test
    ``G = 2 N ln(2) I(X_i; X_j | C)`` rejects conditional independence at
    level ``fan_alpha``.
    """
    alpha = ctx.options.get("fan_alpha", 0.05)

    def keep(i, j, cmi, n):
        dof = (ctx.cards[i] - 1) * (ctx.cards[j] - 1) * ctx.n_classes
        if dof <= 0 or cmi <= 0:
            return False
        return stats.chi2.sf(2.0 * n * np.log(2.0) * cmi, dof) < alpha

    candidates = list(np.flatnonzero(ctx.is_discrete))
    parents, edges = _maximum_spanning_forest(ctx, candidates, keep)
    return Structure(parents=parents, edges=edges)


def kdb(ctx):
    """k-dependence Bayesian classifier (Sahami, 1996).

    Attributes are ranked by I(X; C); each takes as parents the (at most)
    ``kdb_k`` earlier-ranked attributes with the highest I(X_i; X_j | C).
    """
    k = ctx.options.get("kdb_k", 2)
    candidates = list(np.flatnonzero(ctx.is_discrete))
    mi = {j: class_mutual_information(ctx, j) for j in candidates}
    ranked = sorted(candidates, key=lambda j: (-mi[j], j))
    parents = [() for _ in range(ctx.D.shape[1])]
    edges = []
    for pos, j in enumerate(ranked):
        scored = sorted(
            ((conditional_mutual_information(ctx, i, j)[0], i) for i in ranked[:pos]),
            key=lambda t: (-t[0], t[1]),
        )[:k]
        parents[j] = tuple(i for _, i in scored)
        edges.extend((i, j, s) for s, i in scored)
    return Structure(parents=parents, edges=edges)


def aode(ctx):
    """Averaged one-dependence estimators (Webb, Boughton & Wang, 2005).

    Averages, over every discrete super-parent whose value has a training
    frequency of at least ``aode_min_frequency``, the model in which all
    other attributes depend on the class and the super-parent.
    """
    return Structure(parents=[() for _ in range(ctx.D.shape[1])], aode=True)


def _loo_log_likelihoods(ctx):
    """Leave-one-out log P(x_j | c) per feature, shape (n_features, n_samples, n_classes).

    Discrete features use Laplace estimates without the sample itself;
    numerical features use (in-sample) Gaussian densities.
    """
    n, d = ctx.D.shape
    K = ctx.n_classes
    own = np.zeros((n, K))
    own[np.arange(n), ctx.y] = ctx.w
    out = np.zeros((d, n, K))
    for j in range(d):
        if ctx.is_discrete[j]:
            x = ctx.D[:, j]
            ok = x >= 0
            counts = np.zeros((K, ctx.cards[j]))
            np.add.at(counts, (ctx.y[ok], x[ok]), ctx.w[ok])
            class_tot = counts.sum(axis=1)
            num = counts[:, np.maximum(x, 0)].T - own * ok[:, None] + 1.0
            den = class_tot[None, :] - own * ok[:, None] + ctx.cards[j]
            out[j] = np.where(ok[:, None], np.log(np.maximum(num, 1e-300) / den), 0.0)
        else:
            x = ctx.X[:, j]
            ok = ~np.isnan(x)
            for c in range(K):
                sel = ok & (ctx.y == c)
                wc = ctx.w[sel]
                if wc.sum() <= 0:
                    continue
                mu = np.average(x[sel], weights=wc)
                var = max(np.average((x[sel] - mu) ** 2, weights=wc), 1e-9)
                out[j, ok, c] = -0.5 * np.log(2 * np.pi * var) - 0.5 * (x[ok] - mu) ** 2 / var
    return out


def selective_nb(ctx):
    """Selective naive Bayes: forward attribute selection (Langley & Sage, 1994).

    Starting from the class prior, the attribute that most increases the
    leave-one-out accuracy of the naive Bayes model is added while the
    accuracy strictly improves. Leave-one-out uses Laplace estimates for
    discrete attributes and in-sample Gaussian densities for numerical ones.
    """
    n, d = ctx.D.shape
    K = ctx.n_classes
    ll = _loo_log_likelihoods(ctx)
    own = np.zeros((n, K))
    own[np.arange(n), ctx.y] = ctx.w
    class_tot = np.bincount(ctx.y, weights=ctx.w, minlength=K)
    total = ctx.w.sum()
    score = np.log(np.maximum(class_tot[None, :] - own + 1.0, 1e-300) / (total - ctx.w + K)[:, None])

    def accuracy(s):
        return float(ctx.w[np.argmax(s, axis=1) == ctx.y].sum())

    best = accuracy(score)
    selected = []
    remaining = list(range(d))
    while remaining:
        gains = [(accuracy(score + ll[j]), -j) for j in remaining]
        acc, neg = max(gains)
        if acc <= best:
            break
        j = -neg
        best = acc
        score = score + ll[j]
        selected.append(j)
        remaining.remove(j)
    return Structure(parents=[() if j in selected else None for j in range(d)])


STRUCTURE = Registry("learn structure", family="bayes", parameter="structure")
STRUCTURE.add(
    "naive_bayes", naive_bayes, ("nb", "naive"),
    description="Every attribute depends on the class only.",
    source="Naive Bayes", reference="Duda & Hart (1973); Langley, Iba & Thompson (1992), AAAI.",
)
STRUCTURE.add(
    "selective_nb", selective_nb, ("snb", "selective"),
    description="Naive Bayes over the attributes chosen by forward selection on leave-one-out "
                "accuracy.",
    source="Selective Bayesian classifier", reference="Langley & Sage (1994), UAI, pp. 399-406.",
)
STRUCTURE.add(
    "tan", tan, ("tree_augmented", "chow_liu"),
    description="Each attribute gets at most one attribute parent: maximum spanning tree of the "
                "conditional mutual information.",
    source="TAN", reference="Friedman, Geiger & Goldszmidt (1997), Machine Learning 29:131-163.",
)
STRUCTURE.add(
    "fan", fan, ("forest_augmented",),
    description="TAN restricted to statistically significant dependencies (a spanning forest).",
    source="FAN", reference="Lucas (2004), Restricted Bayesian network structure learning; "
                            "Friedman et al. (1997).",
    search={"fan_alpha": [0.01, 0.05, 0.1]},
)
STRUCTURE.add(
    "kdb", kdb, ("k_dependence", "kdb_k"),
    description="Each attribute gets up to k attribute parents chosen by conditional mutual "
                "information, in order of mutual information with the class.",
    source="KDB", reference="Sahami (1996), KDD, pp. 335-338.",
    search={"kdb_k": [1, 2, 3]},
)
STRUCTURE.add(
    "aode", aode, ("averaged_one_dependence",),
    description="Average of the one-dependence models with each attribute as super-parent.",
    source="AODE", reference="Webb, Boughton & Wang (2005), Machine Learning 58:5-24.",
    search={"aode_min_frequency": [1, 30]},
)

# ----------------------------------------------------------------------
# Parameter estimation
# ----------------------------------------------------------------------


def _normalize(num, den, n_values):
    with np.errstate(divide="ignore", invalid="ignore"):
        out = num / den
    return np.where(den > 0, out, 1.0 / n_values)


def mle(counts, **_):
    """Relative frequencies (maximum likelihood); empty parent configurations are uniform."""
    return _normalize(counts, counts.sum(axis=-1, keepdims=True), counts.shape[-1])


def laplace(counts, **_):
    """Laplace estimate ``(N + 1) / (N_pa + r)``."""
    r = counts.shape[-1]
    return (counts + 1.0) / (counts.sum(axis=-1, keepdims=True) + r)


def dirichlet(counts, alpha=1.0, **_):
    """Bayesian estimate under a symmetric Dirichlet prior: ``(N + alpha) / (N_pa + alpha r)``."""
    r = counts.shape[-1]
    return _normalize(counts + alpha, counts.sum(axis=-1, keepdims=True) + alpha * r, r)


def m_estimate(counts, marginal=None, m=1.0, **_):
    """m-estimate ``(N + m P(x)) / (N_pa + m)`` with the attribute's marginal as prior."""
    r = counts.shape[-1]
    prior = np.full(r, 1.0 / r) if marginal is None else marginal
    return _normalize(counts + m * prior, counts.sum(axis=-1, keepdims=True) + m, r)


def backoff(counts, class_conditional=None, n0=5.0, **_):
    """Smoothing towards ``P(x | c)``: ``(N + n0 P(x|c)) / (N_pa + n0)`` (Friedman et al., 1997)."""
    r = counts.shape[-1]
    if class_conditional is None:
        prior = np.full(r, 1.0 / r)
    else:
        prior = class_conditional[:, None, :]
    return _normalize(counts + n0 * prior, counts.sum(axis=-1, keepdims=True) + n0, r)


PARAMETER_ESTIMATION = Registry("estimate parameters", family="bayes",
                                parameter="parameter_estimation")
PARAMETER_ESTIMATION.add(
    "laplace", laplace, ("lap", "add_one"),
    description="Add one to every count.",
    source="Laplace estimate", reference="Cestnik (1990), ECAI, pp. 147-149.",
)
PARAMETER_ESTIMATION.add(
    "mle", mle, ("ml", "frequency"),
    description="Relative frequencies (maximum likelihood).",
    source="Maximum likelihood", reference="Friedman, Geiger & Goldszmidt (1997).",
)
PARAMETER_ESTIMATION.add(
    "dirichlet", dirichlet, ("lidstone", "bdeu"),
    description="Add alpha to every count (symmetric Dirichlet prior).",
    source="Lidstone / Bayesian estimate", reference="Heckerman, Geiger & Chickering (1995), "
                                                     "Machine Learning 20:197-243.",
    search={"alpha": [0.1, 0.5, 1.0]},
)
PARAMETER_ESTIMATION.add(
    "m_estimate", m_estimate, ("m", "m_est"),
    description="Shrink towards the attribute's marginal distribution with weight m.",
    source="m-estimate", reference="Cestnik (1990), ECAI, pp. 147-149.",
    search={"m": [0.5, 1.0, 2.0, 5.0]},
)
PARAMETER_ESTIMATION.add(
    "backoff", backoff, ("friedman_smoothing", "smoothing"),
    description="Shrink conditional tables towards P(x | c) with weight n0.",
    source="TAN smoothing", reference="Friedman, Geiger & Goldszmidt (1997), Machine Learning "
                                      "29:131-163.",
    search={"n0": [1.0, 5.0, 10.0]},
)
