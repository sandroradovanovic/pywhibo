"""Optional numba-compiled search of numerical binary splits.

Used by :class:`~pywhibo.WhiBoTreeClassifier` and
:class:`~pywhibo.WhiBoTreeRegressor` when numba is installed
(``pip install pywhibo[fast]``) and the split evaluation is one of the
built-in components the kernels implement. They return, for every numerical
feature of a node, the same best threshold as the NumPy implementation (up to
rounding error, which the estimator's tie tolerance absorbs).
"""

from __future__ import annotations

import numpy as np

try:
    import numba

    AVAILABLE = True
except ImportError:  # pragma: no cover - exercised only without numba
    numba = None
    AVAILABLE = False

#: Built-in split evaluations the kernel implements, by canonical name.
CRITERION_IDS = {
    "information_gain": 0,
    "gain_ratio": 1,
    "gini": 2,
    "chi_square": 3,  # the kernel returns the chi-square statistic, see best_numerical_splits
    "distance": 4,
}

#: Built-in regression criteria the regression kernel implements, by canonical name.
REGRESSION_CRITERION_IDS = {
    "squared_error": 0,
    "friedman_mse": 1,
    "newton_gain": 2,
}

_EPS = 1e-12

if AVAILABLE:

    @numba.njit(cache=True, inline="always")
    def _xlog2x(v):
        return v * np.log2(v) if v > 0.0 else 0.0

    @numba.njit(cache=True)
    def _score(crit, left, right, parent, n_left, n_right, n, h_parent, g_parent):
        k = parent.shape[0]
        if crit == 2:  # gini decrease
            purity = 0.0
            for c in range(k):
                purity += left[c] * left[c] / n_left + right[c] * right[c] / n_right
            return g_parent - 1.0 + purity / n
        if crit == 3:  # chi-square statistic over non-empty classes
            ratio = 0.0
            for c in range(k):
                if parent[c] > 0.0:
                    ratio += (left[c] * left[c] / n_left + right[c] * right[c] / n_right) / parent[c]
            stat = n * (ratio - 1.0)
            return stat if stat > 0.0 else 0.0
        size_term = _xlog2x(n_left) + _xlog2x(n_right)
        cell_term = 0.0
        for c in range(k):
            cell_term += _xlog2x(left[c]) + _xlog2x(right[c])
        gain = h_parent - (size_term - cell_term) / n
        if crit == 0:
            return gain
        if crit == 1:
            split_info = np.log2(n) - size_term / n
            return gain / split_info if split_info > _EPS else 0.0
        joint = np.log2(n) - cell_term / n  # crit == 4, Mantaras distance
        return gain / joint if joint > _EPS else 0.0

    @numba.njit(cache=True, parallel=True)
    def _kernel(X, idx, features, y, w, parent, min_leaf, crit, rel_tol):
        n = idx.shape[0]
        k = parent.shape[0]
        n_features = features.shape[0]
        best_score = np.full(n_features, -np.inf)
        best_threshold = np.zeros(n_features)
        total = 0.0
        for c in range(k):
            total += parent[c]
        h_parent = 0.0
        g_parent = 1.0
        for c in range(k):
            p = parent[c] / total
            h_parent -= _xlog2x(p)
            g_parent -= p * p
        for fi in numba.prange(n_features):
            j = features[fi]
            col = np.empty(n)
            for i in range(n):
                col[i] = X[idx[i], j]
            order = np.argsort(col)
            left = np.zeros(k)
            right = np.empty(k)
            scores = np.full(n - 1, -np.inf)
            top = -np.inf
            n_left = 0.0
            for t in range(n - 1):
                left[y[order[t]]] += w[order[t]]
                n_left += w[order[t]]
                count_left = t + 1.0
                if count_left < min_leaf or n - count_left < min_leaf:
                    continue
                if not col[order[t]] < col[order[t + 1]]:
                    continue
                n_right = 0.0
                for c in range(k):
                    right[c] = parent[c] - left[c]
                    if right[c] < 0.0:
                        right[c] = 0.0
                    n_right += right[c]
                if n_left <= 0.0 or n_right <= 0.0:
                    continue
                s = _score(crit, left, right, parent, n_left, n_right, total, h_parent, g_parent)
                if s == s:  # skip NaN
                    scores[t] = s
                    if s > top:
                        top = s
            if top == -np.inf:
                continue
            tolerance = rel_tol * max(1.0, abs(top))
            for t in range(n - 1):
                if scores[t] >= top - tolerance:
                    lo = col[order[t]]
                    hi = col[order[t + 1]]
                    threshold = lo + (hi - lo) / 2.0
                    if threshold >= hi:
                        threshold = lo
                    best_score[fi] = scores[t]
                    best_threshold[fi] = threshold
                    break
        return best_score, best_threshold


if AVAILABLE:

    @numba.njit(cache=True, inline="always")
    def _sdiv(num, den):
        return num / den if den > 0.0 else 0.0

    @numba.njit(cache=True, inline="always")
    def _sse(w, wy, wyy):
        v = wyy - _sdiv(wy * wy, w)
        return v if v > 0.0 else 0.0

    @numba.njit(cache=True, inline="always")
    def _newton(w, wy, reg_lambda, reg_alpha):
        t = wy
        if reg_alpha != 0.0:
            a = abs(wy) - reg_alpha
            t = (1.0 if wy > 0.0 else (-1.0 if wy < 0.0 else 0.0)) * (a if a > 0.0 else 0.0)
        return _sdiv(t * t, w + reg_lambda)

    @numba.njit(cache=True)
    def _reg_score(crit, lw, lwy, lwyy, rw, rwy, rwyy, pw, pwy, pwyy, reg_lambda, reg_alpha):
        # Same operations, in the same order, as the NumPy criteria of _regression.py.
        if crit == 0:  # squared_error
            return _sdiv(_sse(pw, pwy, pwyy) - (_sse(lw, lwy, lwyy) + _sse(rw, rwy, rwyy)), pw)
        if crit == 1:  # friedman_mse
            diff = _sdiv(lwy, lw) - _sdiv(rwy, rw)
            return _sdiv(lw * rw * (diff * diff), (lw + rw) * (lw + rw))
        return ((_newton(lw, lwy, reg_lambda, reg_alpha) + _newton(rw, rwy, reg_lambda, reg_alpha))
                - _newton(pw, pwy, reg_lambda, reg_alpha))  # newton_gain

    @numba.njit(cache=True, parallel=True)
    def _reg_kernel(X, idx, features, y, w, parent, min_leaf, min_weight, crit, reg_lambda,
                    reg_alpha, clamp, rel_tol):
        n = idx.shape[0]
        n_features = features.shape[0]
        best_score = np.full(n_features, -np.inf)
        best_threshold = np.zeros(n_features)
        pw, pwy, pwyy = parent[0], parent[1], parent[2]
        for fi in numba.prange(n_features):
            j = features[fi]
            col = np.empty(n)
            for i in range(n):
                col[i] = X[idx[i], j]
            order = np.argsort(col, kind="mergesort")
            scores = np.full(n - 1, -np.inf)
            top = -np.inf
            lw = 0.0
            lwy = 0.0
            lwyy = 0.0
            for t in range(n - 1):
                o = order[t]
                wy = w[o] * y[o]
                lw += w[o]
                lwy += wy
                lwyy += wy * y[o]
                count_left = t + 1.0
                if count_left < min_leaf or n - count_left < min_leaf:
                    continue
                if not col[o] < col[order[t + 1]]:
                    continue
                rw = pw - lw
                rwy = pwy - lwy
                rwyy = pwyy - lwyy
                if clamp:
                    rw = rw if rw > 0.0 else 0.0
                    rwy = rwy if rwy > 0.0 else 0.0
                    rwyy = rwyy if rwyy > 0.0 else 0.0
                if lw < min_weight or rw < min_weight:
                    continue
                s = _reg_score(crit, lw, lwy, lwyy, rw, rwy, rwyy, pw, pwy, pwyy,
                               reg_lambda, reg_alpha)
                if s == s:  # skip NaN
                    scores[t] = s
                    if s > top:
                        top = s
            if top == -np.inf:
                continue
            tolerance = rel_tol * max(1.0, abs(top))
            for t in range(n - 1):
                if scores[t] >= top - tolerance:
                    lo = col[order[t]]
                    hi = col[order[t + 1]]
                    threshold = lo + (hi - lo) / 2.0
                    if threshold >= hi:
                        threshold = lo
                    best_score[fi] = scores[t]
                    best_threshold[fi] = threshold
                    break
        return best_score, best_threshold


def best_regression_splits(X, idx, features, y_node, parent, min_leaf, crit_id, rel_tol,
                           weights=None, min_weight=0.0, reg_lambda=0.0, reg_alpha=0.0,
                           clamp=False):
    """Best threshold per feature of a regression node: ``(scores, thresholds)``.

    ``parent`` are the node's statistics ``(sum w, sum w y, sum w y^2)``; ``min_weight``
    is ``min_weight_leaf`` (on the sum of weights); ``reg_lambda`` and ``reg_alpha`` are
    used by ``newton_gain``; ``clamp`` keeps the right child's statistics non-negative
    (as the NumPy search does for non-negative statistics). -inf marks no valid split.
    """
    if weights is None:
        weights = np.ones(len(idx))
    return _reg_kernel(
        X, idx.astype(np.intp), features.astype(np.intp),
        np.ascontiguousarray(y_node, dtype=np.float64),
        np.ascontiguousarray(weights, dtype=np.float64), parent.astype(np.float64),
        float(min_leaf), float(min_weight), crit_id, float(reg_lambda), float(reg_alpha),
        bool(clamp), rel_tol,
    )


def best_numerical_splits(X, idx, features, y_node, parent, min_leaf, crit_id, rel_tol,
                          weights=None):
    """Best threshold per feature: arrays ``(scores, thresholds)``; -inf marks no valid split.

    ``weights`` are the sample weights of the node's cases (default: ones);
    ``min_leaf`` counts cases, not weight.

    For chi-square the kernel maximises the statistic; within a node every
    binary split has the same degrees of freedom, so this is equivalent to
    maximising ``-log10(p)``, which is computed here for the winners only.
    """
    if weights is None:
        weights = np.ones(len(idx))
    scores, thresholds = _kernel(
        X, idx.astype(np.intp), features.astype(np.intp), y_node.astype(np.intp),
        np.ascontiguousarray(weights, dtype=np.float64), parent.astype(np.float64),
        float(min_leaf), crit_id, rel_tol,
    )
    if crit_id == CRITERION_IDS["chi_square"]:
        from scipy import stats

        dof = int(np.count_nonzero(parent)) - 1
        valid = np.isfinite(scores)
        converted = np.full_like(scores, -np.inf)
        if dof > 0:
            converted[valid] = -stats.chi2.logsf(scores[valid], dof) / np.log(10)
        else:
            converted[valid] = 0.0
        scores = converted
    return scores, thresholds
