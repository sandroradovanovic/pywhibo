"""Oblique (multivariate) splits: components that find a hyperplane ``w . x <= t``.

An oblique split replaces the single-feature test ``x_j <= t`` by a linear
combination of the numerical features. Finding the hyperplane is one more
WhiBo sub-problem, *Create split (oblique)*, with interchangeable components:

* search components (``"cart_lc"``, ``"oc1"``) move the hyperplane through
  the space of coefficients, scoring every move with the tree's own split
  evaluation;
* direction components (``"householder"``, ``"lda"``, ``"logistic"``,
  ``"linear"``, ``"random_projection"``) propose directions ``w`` from the
  geometry of the data, and the threshold of each is then chosen by the
  split evaluation, exactly like a binary split of a derived feature.

Every component works in a standardised space (each feature centred and
scaled at the node) and receives an :class:`ObliqueProblem`, which exposes
the node data and fast exact line searches. It returns a list of candidate
hyperplanes ``h = (w_1, ..., w_d, t)``; the tree keeps the best one by the
split evaluation, after optionally restricting it to ``max_oblique_features``
features.
"""

from __future__ import annotations

import numpy as np

from .._registry import Registry

#: Relative improvement a move must bring to be accepted.
_IMPROVEMENT = 1e-9
#: Maximal passes over all coefficients in a coordinate search.
_MAX_CYCLES = 20
#: Random jumps tried by OC1 when a coordinate search is stuck.
_RANDOM_JUMPS = 5


class ObliqueProblem:
    """The data of one node and the tools to score hyperplanes on it.

    A hyperplane is a vector ``h`` of length ``d + 1``: the coefficients of
    the ``d`` standardised features followed by the threshold. Rows with
    ``Z @ h[:d] <= h[d]`` go to the first child, the others to the second.

    Attributes
    ----------
    Z : ndarray of shape (n, d)
        Standardised numerical features of the node's cases.
    y : ndarray of shape (n,)
        Class codes (classification) or targets (regression).
    sample_weight : ndarray of shape (n,)
    stats : ndarray of shape (n, k)
        Per-case statistics the split evaluation sums up.
    counts : ndarray of shape (k,)
        Statistics of the whole node.
    is_classifier : bool
    n_classes : int
        Number of classes (0 for regression).
    """

    def __init__(self, Z, y, sample_weight, stats, counts, criterion, min_samples_leaf,
                 is_classifier, n_classes):
        self.Z = Z
        self.y = y
        self.sample_weight = sample_weight
        self.stats = stats
        self.counts = np.asarray(counts, dtype=float)
        self.criterion = criterion
        self.min_samples_leaf = min_samples_leaf
        self.is_classifier = is_classifier
        self.n_classes = n_classes
        self.n, self.d = Z.shape
        # Augmented design: V = A @ h is positive exactly for the second child.
        self._A = np.column_stack([Z, -np.ones(self.n)])
        # Statistics plus a column of ones that counts cases for min_samples_leaf.
        self._S = np.column_stack([stats, np.ones(self.n)])
        self._total = self._S.sum(axis=0)
        self._clip = bool((stats >= 0).all())

    # ------------------------------------------------------------------
    # Scoring
    # ------------------------------------------------------------------

    def _scores(self, right):
        """Scores of candidate partitions given the summed statistics of their right sides."""
        right = np.atleast_2d(right)
        left = self._total - right
        if self._clip:  # rounding of fractional weights must not create negative counts
            np.maximum(left, 0.0, out=left)
            np.maximum(right, 0.0, out=right)
        k = self._S.shape[1] - 1
        children = np.stack([left[:, :k], right[:, :k]], axis=1)
        scores = np.asarray(self.criterion(self.counts, children), dtype=float).reshape(-1)
        bad = ((left[:, k] < self.min_samples_leaf - 1e-9) | (right[:, k] < self.min_samples_leaf - 1e-9)
               | np.isnan(scores))
        scores[bad] = -np.inf
        return scores

    def side(self, h):
        """Child (0 or 1) of every case under hyperplane ``h``."""
        return (self._A @ np.asarray(h, dtype=float) > 0).astype(np.intp)

    def score(self, h):
        """Split evaluation of hyperplane ``h`` (``-inf`` if a child is too small)."""
        right = self._S[self.side(h) == 1].sum(axis=0)
        return float(self._scores(right)[0])

    def line_search(self, h, direction):
        """Best step ``a`` along ``direction`` from ``h``: returns ``(score, a)``.

        Exact: every case changes sides at one value of ``a``, so all distinct
        partitions along the line are scored (OC1's coefficient perturbation
        when ``direction`` is a unit vector).
        """
        h = np.asarray(h, dtype=float)
        z = self._A @ np.asarray(direction, dtype=float)
        V = self._A @ h
        moving = np.abs(z) > 1e-12 * max(1.0, float(np.abs(z).max(initial=0.0)))
        fixed_right = self._S[~moving & (V > 0)].sum(axis=0)
        if not moving.any():
            return float(self._scores(fixed_right)[0]), 0.0
        zm = z[moving]
        U = -V[moving] / zm  # case i is on the right for a > U_i (z > 0) or a < U_i (z < 0)
        order = np.argsort(U, kind="mergesort")
        U = U[order]
        S = self._S[moving][order]
        pos = (zm[order] > 0)[:, None]
        zeros = np.zeros((1, S.shape[1]))
        pos_cum = np.vstack([zeros, np.cumsum(S * pos, axis=0)])
        neg_cum = np.vstack([zeros, np.cumsum(S * ~pos, axis=0)])
        # Gap k lies after the k smallest crossing points.
        right = fixed_right + pos_cum + (neg_cum[-1] - neg_cum)
        scores = self._scores(right)
        distinct = np.ones(len(U) + 1, dtype=bool)
        distinct[1:-1] = U[:-1] < U[1:]
        scores[~distinct] = -np.inf
        k = int(np.argmax(scores))
        if not np.isfinite(scores[k]):
            return -np.inf, 0.0
        if k == 0:
            step = U[0] - max(1.0, abs(U[0])) * 1e-3 - 1e-3
        elif k == len(U):
            step = U[-1] + max(1.0, abs(U[-1])) * 1e-3 + 1e-3
        else:
            step = U[k - 1] + (U[k] - U[k - 1]) / 2.0
            if not U[k - 1] < step < U[k]:
                step = U[k - 1]
        return float(scores[k]), float(step)

    def best_threshold(self, w):
        """Hyperplane with direction ``w`` and the best threshold; returns ``(score, h)``."""
        h = np.append(np.asarray(w, dtype=float), 0.0)
        unit = np.zeros(self.d + 1)
        unit[-1] = 1.0
        score, step = self.line_search(h, unit)
        h[-1] = step
        return score, h

    def coordinate_search(self, h, coordinates=None, max_cycles=_MAX_CYCLES):
        """Improve ``h`` one coefficient at a time until no move helps; returns ``(score, h)``."""
        h = np.array(h, dtype=float)
        coords = list(range(self.d)) if coordinates is None else list(coordinates)
        coords.append(self.d)  # the threshold
        score = self.score(h)
        for _ in range(max_cycles):
            improved = False
            for m in coords:
                unit = np.zeros(self.d + 1)
                unit[m] = 1.0
                new_score, step = self.line_search(h, unit)
                if new_score > score + _IMPROVEMENT * max(1.0, abs(score)):
                    h[m] += step
                    score = new_score
                    improved = True
            if not improved:
                break
        return score, h

    def random_hyperplane(self, rng):
        """A random direction through the median of the projected cases."""
        w = rng.standard_normal(self.d)
        return np.append(w, float(np.median(self.Z @ w)))


# ----------------------------------------------------------------------
# Search components
# ----------------------------------------------------------------------


def cart_lc(problem, rng, init=None, **options):
    """Deterministic coordinate search started from the best axis-parallel split."""
    start = problem.random_hyperplane(rng) if init is None else init
    return [problem.coordinate_search(start)[1]]


def oc1(problem, rng, init=None, trials=5, **options):
    """OC1: coordinate search with random jumps out of local optima and random restarts."""
    starts = [] if init is None else [np.array(init, dtype=float)]
    while len(starts) < max(1, trials):
        starts.append(problem.random_hyperplane(rng))
    found = []
    for start in starts:
        score, h = problem.coordinate_search(start)
        for _ in range(_RANDOM_JUMPS):
            direction = np.append(rng.standard_normal(problem.d), 0.0)
            new_score, step = problem.line_search(h, direction)
            if new_score > score + _IMPROVEMENT * max(1.0, abs(score)):
                score, h = problem.coordinate_search(h + step * direction)
        found.append(h)
    return found


# ----------------------------------------------------------------------
# Direction components
# ----------------------------------------------------------------------


def _weighted_cov(Z, w):
    total = w.sum()
    if total <= 0:
        return np.zeros((Z.shape[1], Z.shape[1]))
    mean = w @ Z / total
    centred = Z - mean
    return (centred * w[:, None]).T @ centred / total


def _dominant_eigenvector(C):
    values, vectors = np.linalg.eigh(C)
    return vectors[:, -1]


def householder(problem, rng, init=None, **options):
    """HHCART: reflect the data so the dominant direction of each class becomes an axis."""
    if not problem.is_classifier:
        raise ValueError("oblique_split='householder' needs classes; use it with classifiers.")
    d = problem.d
    directions = []
    for c in range(problem.n_classes):
        rows = problem.y == c
        if rows.sum() < 2:
            continue
        v = _dominant_eigenvector(_weighted_cov(problem.Z[rows], problem.sample_weight[rows]))
        e1 = np.zeros(d)
        e1[0] = 1.0
        u = e1 - v if v[0] <= 0 else e1 + v  # the numerically stable reflection
        norm = u @ u
        if norm < 1e-12:
            continue
        H = np.eye(d) - 2.0 * np.outer(u, u) / norm
        directions.extend(H.T)
    return [np.append(w, 0.0) for w in directions]


def _ridge(C, scale=1e-6):
    return C + np.eye(len(C)) * scale * max(float(np.trace(C)) / max(len(C), 1), 1e-12)


def lda(problem, rng, init=None, **options):
    """Fisher's discriminant directions (classification); least squares (regression)."""
    Z, w = problem.Z, problem.sample_weight
    if not problem.is_classifier:
        return linear(problem, rng, init, **options)
    within = np.zeros((problem.d, problem.d))
    means, sizes = [], []
    for c in range(problem.n_classes):
        rows = problem.y == c
        wc = w[rows].sum()
        if wc <= 0:
            continue
        within += _weighted_cov(Z[rows], w[rows]) * wc
        means.append(w[rows] @ Z[rows] / wc)
        sizes.append(wc)
    if len(means) < 2:
        return []
    means, sizes = np.array(means), np.array(sizes)
    within /= sizes.sum()
    overall = sizes @ means / sizes.sum()
    between = ((means - overall) * sizes[:, None]).T @ (means - overall) / sizes.sum()
    from scipy.linalg import eigh

    values, vectors = eigh(between, _ridge(within))
    k = min(len(means) - 1, problem.d)
    return [np.append(vectors[:, -i], 0.0) for i in range(1, k + 1)]


def linear(problem, rng, init=None, **options):
    """Least-squares regression direction (regression trees)."""
    if problem.is_classifier:
        raise ValueError("oblique_split='linear' is for regression trees; use 'lda' or "
                         "'logistic' with classifiers.")
    Z, w, y = problem.Z, problem.sample_weight, problem.y
    total = w.sum()
    mean_y = w @ y / total
    mean_z = w @ Z / total
    cross = ((Z - mean_z) * w[:, None]).T @ (y - mean_y) / total
    coef = np.linalg.solve(_ridge(_weighted_cov(Z, w)), cross)
    return [np.append(coef, 0.0)]


def logistic(problem, rng, init=None, **options):
    """Directions of a logistic regression fitted at the node (one per class, one-vs-rest)."""
    if not problem.is_classifier:
        raise ValueError("oblique_split='logistic' needs classes; use 'linear' for regression.")
    from sklearn.linear_model import LogisticRegression

    present = np.unique(problem.y)
    if len(present) < 2:
        return []
    model = LogisticRegression(max_iter=200)
    try:
        model.fit(problem.Z, problem.y, sample_weight=problem.sample_weight)
    except ValueError:
        return []
    return [np.append(row, 0.0) for row in np.atleast_2d(model.coef_)]


def random_projection(problem, rng, init=None, trials=5, max_features=None, **options):
    """Sparse random directions with +-1 weights (Forest-RC, SPORF); ``trials * d`` of them."""
    d = problem.d
    largest = d if max_features is None else max(1, min(d, max_features))
    directions = []
    for _ in range(max(1, trials) * d):
        k = int(rng.randint(1, largest + 1))
        w = np.zeros(d)
        w[rng.choice(d, size=k, replace=False)] = rng.choice([-1.0, 1.0], size=k)
        directions.append(np.append(w, 0.0))
    return directions


# ----------------------------------------------------------------------
# Registries
# ----------------------------------------------------------------------

_SEARCH = {"max_oblique_features": [None, 2, 3]}
_TRIALS = {"oblique_trials": [3, 5, 10], "max_oblique_features": [None, 2, 3]}

_COMMON = [
    ("cart_lc", cart_lc, ("lc", "linear_combinations"),
     "Coordinate search over the coefficients and threshold, started from the best "
     "axis-parallel split (exact line search per coefficient).",
     "CART-LC", "Breiman, Friedman, Olshen & Stone (1984), Classification and Regression "
     "Trees, ch. 5.2.", _SEARCH),
    ("oc1", oc1, ("oblique_classifier_1",),
     "CART-LC's coordinate search plus random jumps out of local optima and "
     "oblique_trials random restarts.",
     "OC1", "Murthy, Kasif & Salzberg (1994), Journal of Artificial Intelligence "
     "Research 2:1-32.", _TRIALS),
    ("random_projection", random_projection, ("sporf", "forest_rc", "random"),
     "Sparse random +-1 combinations of features (oblique_trials x n_features of them); "
     "the best by the split evaluation is kept.",
     "Forest-RC / SPORF", "Breiman (2001), Machine Learning 45:5-32; Tomita et al. (2020), "
     "JMLR 21(104):1-39.", _TRIALS),
]

OBLIQUE_SPLIT = Registry("create split (oblique)", family="tree", parameter="oblique_split",
                         optional=True)
OBLIQUE_SPLIT_REG = Registry("create split (oblique)", family="tree_regression",
                             parameter="oblique_split", optional=True)

for _name, _fn, _aliases, _desc, _source, _ref, _search in _COMMON:
    for _registry in (OBLIQUE_SPLIT, OBLIQUE_SPLIT_REG):
        _registry.add(_name, _fn, _aliases, description=_desc, source=_source, reference=_ref,
                      search=_search)

OBLIQUE_SPLIT.add(
    "householder", householder, ("hhcart",),
    description="Householder reflections that turn each class's dominant direction into an "
                "axis; the reflected axes are the candidate directions.",
    source="HHCART", reference="Wickramarachchi, Robertson, Reale, Price & Brown (2016), "
    "Computational Statistics & Data Analysis 96:12-23.", search=_SEARCH,
)
OBLIQUE_SPLIT.add(
    "lda", lda, ("fisher", "discriminant"),
    description="Fisher's linear discriminant directions of the node's classes.",
    source="FACT / QUEST (linear splits)", reference="Loh & Vanichsetakul (1988), JASA "
    "83(403):715-725.", search=_SEARCH,
)
OBLIQUE_SPLIT.add(
    "logistic", logistic, ("logistic_regression",),
    description="Coefficients of a logistic regression fitted at the node (one direction per "
                "class); the threshold is then chosen by the split evaluation.",
    source="Linear-model splits", reference="Hosmer & Lemeshow (2000), Applied Logistic "
    "Regression; Landwehr, Hall & Frank (2005), Machine Learning 59:161-205.", search=_SEARCH,
)
OBLIQUE_SPLIT_REG.add(
    "linear", linear, ("least_squares", "lda"),
    description="Direction of a least-squares regression fitted at the node.",
    source="Linear-combination regression splits", reference="Loh (2002), Statistica Sinica "
    "12:361-386 (GUIDE).", search=_SEARCH,
)


def find_oblique_split(problem, component, rng, init=None, trials=5, max_features=None):
    """Best hyperplane proposed by ``component``; returns ``(score, h)`` or ``None``."""
    candidates = component(problem, rng, init=init, trials=trials, max_features=max_features)
    best = None
    for h in candidates:
        h = np.asarray(h, dtype=float)
        if not np.isfinite(h).all() or not np.any(h[:-1]):
            continue
        score, h = problem.best_threshold(h[:-1])
        if max_features is not None and np.count_nonzero(h[:-1]) > max_features:
            keep = np.argsort(-np.abs(h[:-1]), kind="mergesort")[:max_features]
            sparse = np.zeros_like(h)
            sparse[keep] = h[keep]
            score, sparse = problem.best_threshold(sparse[:-1])
            score, h = problem.coordinate_search(sparse, coordinates=sorted(keep))
        if np.isfinite(score) and (best is None or score > best[0] + _IMPROVEMENT * max(
                1.0, abs(best[0]))):
            best = (score, h)
    return best

