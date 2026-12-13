"""Optional numba-compiled kernels for the clustering components.

Used by :class:`~pywhibo.WhiBoClustering` when numba is installed
(``pip install pywhibo[fast]``) and the distance is one of the built-in
metrics:

* the sequential (MacQueen) ``"online"`` update, which is a per-object loop;
* the ``"medoid"`` update, computed without the ``m x m`` distance matrix.

Distances follow SciPy's definitions; undefined values (e.g. the cosine
distance to a zero vector) become ``inf``, as in the NumPy engine.
"""

from __future__ import annotations

import numpy as np

try:
    import numba

    AVAILABLE = True
except ImportError:  # pragma: no cover - exercised only without numba
    numba = None
    AVAILABLE = False

#: SciPy metric names the kernels implement.
METRIC_IDS = {
    "euclidean": 0,
    "sqeuclidean": 1,
    "cityblock": 2,
    "chebyshev": 3,
    "canberra": 4,
    "cosine": 5,
    "correlation": 6,
    "braycurtis": 7,
}

if AVAILABLE:

    @numba.njit(cache=True)
    def _distance(u, v, metric):
        d = u.shape[0]
        if metric <= 1:
            s = 0.0
            for i in range(d):
                diff = u[i] - v[i]
                s += diff * diff
            return np.sqrt(s) if metric == 0 else s
        if metric == 2:
            s = 0.0
            for i in range(d):
                s += abs(u[i] - v[i])
            return s
        if metric == 3:
            s = 0.0
            for i in range(d):
                s = max(s, abs(u[i] - v[i]))
            return s
        if metric == 4:
            s = 0.0
            for i in range(d):
                den = abs(u[i]) + abs(v[i])
                if den > 0.0:
                    s += abs(u[i] - v[i]) / den
            return s
        if metric == 7:
            num = 0.0
            den = 0.0
            for i in range(d):
                num += abs(u[i] - v[i])
                den += abs(u[i] + v[i])
            return num / den if den > 0.0 else np.inf
        # cosine (5) and correlation (6, cosine of the centred vectors)
        mu = 0.0
        mv = 0.0
        if metric == 6:
            for i in range(d):
                mu += u[i]
                mv += v[i]
            mu /= d
            mv /= d
        uv = 0.0
        uu = 0.0
        vv = 0.0
        for i in range(d):
            a = u[i] - mu
            b = v[i] - mv
            uv += a * b
            uu += a * a
            vv += b * b
        if uu == 0.0 or vv == 0.0:
            return np.inf
        return max(0.0, 1.0 - uv / np.sqrt(uu * vv))

    @numba.njit(cache=True)
    def online_epoch(X, centers, labels, counts, order, metric):
        """One MacQueen pass over ``order``; returns how many objects changed cluster."""
        moved = 0
        k = centers.shape[0]
        for i in order:
            best = 0
            best_d = np.inf
            for j in range(k):
                dj = _distance(X[i], centers[j], metric)
                if dj < best_d:  # NaN and inf never win; ties keep the lowest index
                    best_d = dj
                    best = j
            old = labels[i]
            if best == old:
                continue
            if old >= 0:
                counts[old] -= 1.0
                if counts[old] > 0.0:
                    centers[old] += (centers[old] - X[i]) / counts[old]
            counts[best] += 1.0
            centers[best] += (X[i] - centers[best]) / counts[best]
            labels[i] = best
            moved += 1
        return moved

    @numba.njit(cache=True, parallel=True)
    def medoid_costs(members, metric):
        """Sum of distances from each member to all members (O(m) memory)."""
        m = members.shape[0]
        cost = np.zeros(m)
        for a in numba.prange(m):
            s = 0.0
            for b in range(m):
                dist = _distance(members[a], members[b], metric)
                s += dist if np.isfinite(dist) else np.inf
            cost[a] = s
        return cost


def metric_id(metric):
    """Kernel id of a SciPy metric name, or None when the kernels do not support it."""
    if not AVAILABLE or not isinstance(metric, str):
        return None
    return METRIC_IDS.get(metric)
