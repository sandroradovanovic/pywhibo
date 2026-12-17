"""Profiles of clusters over the features: line and radar charts of the centres, heatmaps."""

from __future__ import annotations

import numpy as np

from ._utils import NOISE_COLOR, color_of, get_ax, plt, require

SCALES = ("minmax", "z", None)


def _numeric(X, features):
    """Numerical matrix of the chosen columns of ``X`` and their names."""
    columns = list(map(str, X.columns)) if hasattr(X, "columns") else None
    values = X
    if features is not None:
        idx = []
        for f in features:
            if isinstance(f, str):
                if columns is None or f not in columns:
                    raise ValueError(f"unknown feature {f!r}.")
                idx.append(columns.index(f))
            else:
                idx.append(int(f))
        values = X.iloc[:, idx] if columns is not None else np.asarray(X)[:, idx]
        names = [columns[j] if columns is not None else f"x{j}" for j in idx]
    else:
        names = None
    try:
        matrix = np.asarray(values, dtype=float)
    except (TypeError, ValueError) as exc:
        raise ValueError("X has non-numerical columns; choose numerical ones with "
                         "`features`.") from exc
    if matrix.ndim != 2:
        raise ValueError("X must be two-dimensional.")
    if names is None:
        names = columns if columns is not None else [f"x{j}" for j in range(matrix.shape[1])]
    return matrix, names


def _scale(matrix, scale):
    if scale not in SCALES:
        raise ValueError(f"scale must be one of {SCALES}; got {scale!r}.")
    if scale is None:
        return matrix
    if scale == "minmax":
        lo, hi = np.nanmin(matrix, axis=0), np.nanmax(matrix, axis=0)
        span = np.where(hi > lo, hi - lo, 1.0)
        return (matrix - lo) / span
    mean, std = np.nanmean(matrix, axis=0), np.nanstd(matrix, axis=0)
    return (matrix - mean) / np.where(std > 0, std, 1.0)


def _scale_label(scale):
    return {"minmax": "value (min-max scaled)", "z": "value (z-score)", None: "value"}[scale]


def cluster_profiles(estimator, X, *, features=None, scale="minmax", statistic="mean"):
    """Centre of every cluster on every feature, computed from ``X``.

    Parameters
    ----------
    estimator : fitted clusterer
        Anything with ``labels_`` for the rows of ``X``; noise (-1) is left out.
    X : array-like or DataFrame of shape (n_samples, n_features)
        The data the estimator was fitted on.
    features : list of int or str, optional
        Columns to use (default: all; they must be numerical).
    scale : {"minmax", "z", None}, default="minmax"
        Scaling of every feature over all objects before the centres are
        computed, so that features of different units can be compared:
        ``"minmax"`` to [0, 1], ``"z"`` to z-scores, ``None`` keeps the units.
    statistic : {"mean", "median"}, default="mean"

    Returns
    -------
    centers : ndarray of shape (n_clusters, n_features)
    names : list of str
        Feature names.
    labels : ndarray of shape (n_clusters,)
        Cluster label of every row of ``centers``.
    """
    labels = np.asarray(require(estimator, "labels_", "cluster_profiles"), dtype=int)
    if len(labels) != len(X):
        raise ValueError(f"X has {len(X)} rows but the estimator has {len(labels)} labels; "
                         "pass the data it was fitted on.")
    if statistic not in ("mean", "median"):
        raise ValueError(f"statistic must be 'mean' or 'median'; got {statistic!r}.")
    matrix, names = _numeric(X, features)
    scaled = _scale(matrix, scale)
    used = np.unique(labels[labels >= 0])
    if not len(used):
        raise ValueError("Every object is noise: there is no cluster to profile.")
    reduce = np.nanmean if statistic == "mean" else np.nanmedian
    centers = np.array([reduce(scaled[labels == c], axis=0) for c in used])
    return centers, names, used


def plot_cluster_lines(estimator, X, *, features=None, scale="minmax", statistic="mean",
                       spread=False, ax=None):
    """Line chart of the cluster centres: one line per cluster across the features.

    Parameters
    ----------
    estimator : fitted clusterer
        Anything with ``labels_`` for the rows of ``X``.
    X : array-like or DataFrame of shape (n_samples, n_features)
        The data the estimator was fitted on.
    features : list of int or str, optional
        Columns to show (default: all; they must be numerical).
    scale : {"minmax", "z", None}, default="minmax"
        Scaling of every feature before the centres are computed (see
        :func:`cluster_profiles`).
    statistic : {"mean", "median"}, default="mean"
    spread : bool, default=False
        Shade the interquartile range of every cluster around its line.
    ax : matplotlib Axes, optional

    Returns
    -------
    ax : matplotlib Axes
    """
    centers, names, used = cluster_profiles(estimator, X, features=features, scale=scale,
                                            statistic=statistic)
    k, d = centers.shape
    n = int(used.max()) + 1
    ax = get_ax(ax, figsize=(max(5.0, 0.8 * d + 2.5), 4.0))
    positions = np.arange(d)
    if spread:
        labels = np.asarray(estimator.labels_, dtype=int)
        scaled = _scale(_numeric(X, features)[0], scale)
    for row, c in enumerate(used):
        color = color_of(int(c), n)
        ax.plot(positions, centers[row], marker="o", ms=4, color=color, label=f"cluster {c}")
        if spread:
            q1, q3 = np.nanpercentile(scaled[labels == c], [25, 75], axis=0)
            ax.fill_between(positions, q1, q3, color=color, alpha=0.15, linewidth=0)
    rotate = d > 6 or sum(len(s) for s in names) > 8 * d
    ax.set_xticks(positions, names, rotation=30 if rotate else 0,
                  ha="right" if rotate else "center")
    ax.set_xlim(-0.3, d - 0.7)
    ax.set_ylabel(f"{statistic} {_scale_label(scale)}")
    ax.grid(axis="x", color="#e0e0e0", lw=0.8)
    if k <= 12:
        ax.legend(fontsize="small", frameon=False, loc="upper left", bbox_to_anchor=(1.01, 1.0))
    return ax


def plot_cluster_radar(estimator, X, *, features=None, scale="minmax", statistic="mean",
                       fill=True, ax=None):
    """Radar chart of the cluster centres: one polygon per cluster, one spoke per feature.

    Parameters
    ----------
    estimator : fitted clusterer
        Anything with ``labels_`` for the rows of ``X``.
    X : array-like or DataFrame of shape (n_samples, n_features)
        The data the estimator was fitted on (at least three features).
    features : list of int or str, optional
        Columns to show (default: all; they must be numerical).
    scale : {"minmax", "z", None}, default="minmax"
        Scaling of every feature before the centres are computed (see
        :func:`cluster_profiles`). A common scale matters more here than in a
        line chart: every spoke shares one radial axis.
    statistic : {"mean", "median"}, default="mean"
    fill : bool, default=True
        Fill the polygons lightly.
    ax : matplotlib polar Axes, optional
        Must be polar (``subplot_kw={"projection": "polar"}``); a new one when
        omitted.

    Returns
    -------
    ax : matplotlib Axes
    """
    centers, names, used = cluster_profiles(estimator, X, features=features, scale=scale,
                                            statistic=statistic)
    k, d = centers.shape
    if d < 3:
        raise ValueError(f"A radar chart needs at least three features; got {d}.")
    if ax is None:
        _, ax = plt().subplots(figsize=(6, 6), subplot_kw={"projection": "polar"},
                               layout="constrained")
    elif getattr(ax, "name", None) != "polar":
        raise ValueError("plot_cluster_radar needs a polar Axes "
                         "(subplot_kw={'projection': 'polar'}).")
    n = int(used.max()) + 1
    angles = np.linspace(0, 2 * np.pi, d, endpoint=False)
    closed = np.concatenate([angles, angles[:1]])
    for row, c in enumerate(used):
        color = color_of(int(c), n)
        values = np.concatenate([centers[row], centers[row, :1]])
        ax.plot(closed, values, color=color, lw=1.6, label=f"cluster {c}")
        if fill:
            ax.fill(closed, values, color=color, alpha=0.12)
    ax.set_xticks(angles, names)
    ax.set_theta_offset(np.pi / 2)
    ax.set_theta_direction(-1)
    lo, hi = float(np.nanmin(centers)), float(np.nanmax(centers))
    if scale == "minmax":
        ax.set_ylim(0, 1)
    else:
        pad = 0.1 * (hi - lo if hi > lo else 1.0)
        ax.set_ylim(min(lo - pad, 0.0) if scale is None else lo - pad, hi + pad)
    ax.set_rlabel_position(180.0 / d)  # radial labels between the first two spokes
    ax.tick_params(axis="y", labelsize="small", labelcolor="#757575")
    if k <= 12:
        ax.legend(fontsize="small", frameon=False, loc="upper left", bbox_to_anchor=(1.02, 1.0))
    ax.set_title(f"{statistic} {_scale_label(scale)}", fontsize="medium", pad=28)
    return ax


def _feature_order(matrix):
    """Feature order of an average-linkage dendrogram on 1 - abs(correlation)."""
    from scipy.cluster.hierarchy import leaves_list, linkage
    from scipy.spatial.distance import squareform

    d = matrix.shape[1]
    if d < 3:
        return np.arange(d)
    with np.errstate(invalid="ignore", divide="ignore"):
        corr = np.corrcoef(matrix, rowvar=False)
    corr = np.nan_to_num(corr, nan=0.0)
    dist = np.clip(1.0 - np.abs(corr), 0.0, None)
    np.fill_diagonal(dist, 0.0)
    return leaves_list(linkage(squareform(dist, checks=False), method="average"))


def plot_cluster_heatmap(estimator, X, *, centers=False, features=None, scale="z",
                         order_features=True, cmap="RdBu_r", ax=None):
    """Heatmap of the data (or the cluster centres) grouped by cluster.

    Rows are objects sorted by cluster (noise last; within a cluster along the
    first principal component of the data), with a colour strip of
    their cluster on the left and lines between the clusters; with
    ``centers=True`` the rows are the cluster centres instead. With
    ``order_features`` the columns are clustered as well (average linkage on
    1 - abs(correlation) of the features), so related features sit side by side
    and the blocks of the co-clustering stand out.

    Parameters
    ----------
    estimator : fitted clusterer
        Anything with ``labels_`` for the rows of ``X``.
    X : array-like or DataFrame of shape (n_samples, n_features)
        The data the estimator was fitted on.
    centers : bool, default=False
        Show one row per cluster (its mean) instead of one per object; the
        values are written in the cells for small tables.
    features : list of int or str, optional
        Columns to show (default: all; they must be numerical).
    scale : {"z", "minmax", None}, default="z"
        Scaling of every feature over all objects (see :func:`cluster_profiles`).
    order_features : bool, default=True
        Reorder the columns by a hierarchical clustering of the features.
    cmap : str, default="RdBu_r"
        A diverging map suits z-scores; use a sequential one with ``"minmax"``.
    ax : matplotlib Axes, optional

    Returns
    -------
    ax : matplotlib Axes
    """
    labels = np.asarray(require(estimator, "labels_", "plot_cluster_heatmap"), dtype=int)
    if len(labels) != len(X):
        raise ValueError(f"X has {len(X)} rows but the estimator has {len(labels)} labels; "
                         "pass the data it was fitted on.")
    matrix, names = _numeric(X, features)
    scaled = _scale(matrix, scale)
    d = scaled.shape[1]
    columns = _feature_order(scaled) if order_features else np.arange(d)
    n = int(labels.max()) + 1 if (labels >= 0).any() else 0
    if centers:
        profile, _, used = cluster_profiles(estimator, X, features=features, scale=scale)
        values = profile[:, columns]
        row_labels = used
    else:
        rank = np.where(labels < 0, n, labels)  # noise last
        # within a cluster, objects along the first principal component of the data
        centred = np.nan_to_num(scaled - np.nanmean(scaled, axis=0))
        first = np.linalg.svd(centred, full_matrices=False)[2][0] if d > 1 else np.ones(1)
        order = np.lexsort((centred @ first, rank))
        values = scaled[np.ix_(order, columns)]
        row_labels = labels[order]
    rows = len(values)
    height = max(2.5, 0.45 * rows + 1.5) if centers else 4.5
    ax = get_ax(ax, figsize=(max(5.0, 0.7 * d + 3), height))
    if scale == "z":
        bound = float(np.nanmax(np.abs(values))) or 1.0
        vmin, vmax = -bound, bound
    else:
        vmin, vmax = float(np.nanmin(values)), float(np.nanmax(values))
    image = ax.imshow(values, cmap=cmap, vmin=vmin, vmax=vmax, aspect="auto",
                      interpolation="nearest", extent=(-0.5, d - 0.5, rows - 0.5, -0.5))
    ax.figure.colorbar(image, ax=ax, label=_scale_label(scale))
    from matplotlib.colors import to_rgb

    strip = np.array([[to_rgb(color_of(int(c), max(n, 1)) if c >= 0 else NOISE_COLOR)]
                      for c in row_labels])
    ax.imshow(strip, aspect="auto", interpolation="nearest",
              extent=(-1.25, -0.65, rows - 0.5, -0.5))
    ax.set_xlim(-1.3, d - 0.5)
    bounds = np.flatnonzero(np.diff(row_labels)) + 0.5
    for b in bounds:
        ax.axhline(b, color="black", lw=0.8)
    ax.set_xticks(range(d), [names[j] for j in columns],
                  rotation=30 if d > 5 or sum(len(s) for s in names) > 8 * d else 0,
                  ha="right" if d > 5 or sum(len(s) for s in names) > 8 * d else "center")
    if centers:
        ax.set_yticks(range(rows), [f"cluster {c}" for c in row_labels])
        if rows * d <= 150:
            for i in range(rows):
                for j in range(d):
                    v = values[i, j]
                    strong = abs(v - (vmin + vmax) / 2) > 0.3 * (vmax - vmin)
                    ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize="small",
                            color="white" if strong else "black")
    else:
        starts = np.concatenate([[0], np.flatnonzero(np.diff(row_labels)) + 1])
        ends = np.concatenate([starts[1:], [rows]])
        ax.set_yticks((starts + ends - 1) / 2,
                      ["noise" if row_labels[s] < 0 else f"cluster {row_labels[s]}"
                       for s in starts])
        ax.tick_params(axis="y", length=0)
    return ax


__all__ = ["cluster_profiles", "plot_cluster_heatmap", "plot_cluster_lines",
           "plot_cluster_radar"]
