"""Plots of fitted clusterings."""

from __future__ import annotations

import numpy as np

from ._utils import NOISE_COLOR, color_of, feature_names_of, get_ax, lighten, require


def _n_labels(labels):
    return int(labels.max()) + 1 if (labels >= 0).any() else 0


# ------------------------------------------------------------------------ scatter
def _coordinates(X, features):
    """Two plotting coordinates of ``X`` and their axis labels."""
    columns = list(map(str, X.columns)) if hasattr(X, "columns") else None
    if features is not None:
        if len(features) != 2:
            raise ValueError("features must name exactly two columns.")
        idx = []
        for f in features:
            if isinstance(f, str):
                if columns is None or f not in columns:
                    raise ValueError(f"unknown feature {f!r}.")
                idx.append(columns.index(f))
            else:
                idx.append(int(f))
        values = np.asarray(X.iloc[:, idx] if columns is not None else np.asarray(X)[:, idx],
                            dtype=float)
        names = [columns[j] if columns is not None else f"x{j}" for j in idx]
        return values, names
    try:
        values = np.asarray(X, dtype=float)
    except (TypeError, ValueError) as exc:
        raise ValueError("X has non-numerical columns; choose two numerical ones with "
                         "`features`.") from exc
    if values.ndim != 2:
        raise ValueError("X must be two-dimensional.")
    d = values.shape[1]
    if d == 1:
        return np.column_stack([values[:, 0], np.zeros(len(values))]), [
            columns[0] if columns else "x0", ""]
    if d == 2:
        return values, columns if columns else ["x0", "x1"]
    from sklearn.decomposition import PCA

    pca = PCA(n_components=2).fit(values)
    share = pca.explained_variance_ratio_ * 100
    return pca.transform(values), [f"PC1 ({share[0]:.0f}%)", f"PC2 ({share[1]:.0f}%)"]


def plot_clusters(estimator, X, *, features=None, show_centers=True, ax=None):
    """Scatter plot of the clusters of a fitted clusterer.

    Parameters
    ----------
    estimator : fitted clusterer
        Any estimator with ``labels_`` for the rows of ``X`` (every pywhibo
        clustering estimator, the cluster explainer, scikit-learn clusterers).
        Noise (-1) is drawn as grey crosses. With soft assignments
        (``membership_``), the opacity of a point is its largest membership.
    X : array-like or DataFrame of shape (n_samples, n_features)
        The data the estimator was fitted on.
    features : pair of int or str, optional
        The two columns to plot. By default the columns themselves when ``X``
        has one or two, else the first two principal components.
    show_centers : bool, default=True
        Mark the mean of every cluster in the plotted coordinates.
    ax : matplotlib Axes, optional

    Returns
    -------
    ax : matplotlib Axes
    """
    labels = np.asarray(require(estimator, "labels_", "plot_clusters"), dtype=int)
    if len(labels) != len(X):
        raise ValueError(f"X has {len(X)} rows but the estimator has {len(labels)} labels; "
                         "pass the data it was fitted on.")
    xy, names = _coordinates(X, features)
    n = _n_labels(labels)
    membership = getattr(estimator, "membership_", None)
    strength = (np.asarray(membership).max(axis=1)
                if membership is not None and np.shape(membership)[0] == len(labels)
                else np.ones(len(labels)))
    ax = get_ax(ax)
    from matplotlib.colors import to_rgba

    for c in range(n):
        mask = labels == c
        if not mask.any():
            continue
        rgba = np.tile(to_rgba(color_of(c, n)), (int(mask.sum()), 1))
        rgba[:, 3] = 0.25 + 0.75 * strength[mask]
        ax.scatter(xy[mask, 0], xy[mask, 1], s=18, c=rgba, edgecolors="none",
                   label=f"cluster {c}")
    noise = labels < 0
    if noise.any():
        ax.scatter(xy[noise, 0], xy[noise, 1], s=16, marker="x", color=NOISE_COLOR,
                   linewidths=0.8, label=f"noise ({int(noise.sum())})")
    if show_centers:
        for c in range(n):
            mask = labels == c
            if mask.any():
                m = xy[mask].mean(axis=0)
                ax.scatter([m[0]], [m[1]], s=140, marker="X", color=color_of(c, n),
                           edgecolors="black", linewidths=1.0, zorder=3)
    ax.set_xlabel(names[0])
    ax.set_ylabel(names[1])
    if n + noise.any() <= 12:
        ax.legend(fontsize="small", frameon=False, markerscale=1.2)
    return ax


# ------------------------------------------------------------------------ dendrogram
def _leaf_labels_of_links(Z, labels):
    """For every link of ``Z``, its cluster label when all its objects share one, else -1."""
    n = len(labels)
    owner = {i: int(labels[i]) for i in range(n)}
    for i, (a, b) in enumerate(Z[:, :2].astype(int)):
        la, lb = owner[a], owner[b]
        owner[n + i] = la if la == lb else -1
    return owner


def _cut_height(Z, labels, n_clusters):
    """Height of the horizontal cut that gives ``labels``, or None if there is none."""
    from ..cluster._hierarchical import labels_after

    heights = Z[:, 2]
    n = len(labels)
    if n_clusters < 1 or n_clusters >= n or np.any(np.diff(heights) < -1e-12):
        return None
    cut = labels_after(Z, n, n - n_clusters)
    pairs = set(zip(cut.tolist(), np.asarray(labels).tolist()))
    if len(pairs) != n_clusters or len({a for a, _ in pairs}) != n_clusters:
        return None
    upper = heights[n - n_clusters] if n_clusters > 1 else heights[-1] * 1.05
    return (heights[n - n_clusters - 1] + upper) / 2.0


def plot_dendrogram(estimator, *, truncate=None, show_cut=True, labels=None, ax=None):
    """Dendrogram of a fitted hierarchical clustering, coloured by its clusters.

    Parameters
    ----------
    estimator : WhiBoHierarchicalClustering
        Fitted; its ``linkage_matrix_`` is drawn with SciPy's ``dendrogram``.
        Links whose objects all belong to one cluster take that cluster's
        colour (the colours of :func:`plot_clusters`), the others are grey.
    truncate : int, optional
        Show only the last ``truncate`` merges (SciPy's ``truncate_mode="lastp"``).
    show_cut : bool, default=True
        Draw the cut height when the partition is a horizontal cut of the
        dendrogram (not for inversions of centroid / median linkage).
    labels : list of str, optional
        Leaf labels; hidden for more than 60 objects when omitted.
    ax : matplotlib Axes, optional

    Returns
    -------
    ax : matplotlib Axes
    """
    from scipy.cluster.hierarchy import dendrogram

    Z = np.asarray(require(estimator, "linkage_matrix_", "plot_dendrogram"), dtype=float)
    part = np.asarray(estimator.labels_, dtype=int)
    n = len(part)
    k = _n_labels(part)
    owner = _leaf_labels_of_links(Z, part)

    def link_color(i):
        c = owner.get(int(i), -1)
        from matplotlib.colors import to_hex

        return to_hex(color_of(c, k)) if c >= 0 else "#757575"

    ax = get_ax(ax, figsize=(8, 4))
    kwargs = {"link_color_func": link_color, "ax": ax}
    if truncate is not None:
        kwargs.update(truncate_mode="lastp", p=int(truncate))
    if labels is not None:
        kwargs["labels"] = list(labels)
    elif n > 60 and truncate is None:
        kwargs["no_labels"] = True
    dendrogram(Z, **kwargs)
    if show_cut:
        height = _cut_height(Z, part, k)
        if height is not None:
            ax.axhline(height, color="black", ls="--", lw=1.0)
            ax.text(ax.get_xlim()[1], height, f" {k} clusters", va="bottom", ha="right",
                    fontsize="small")
    ax.set_ylabel("merge height")
    return ax


# ------------------------------------------------------------------- condensed tree
def plot_condensed_tree(estimator, *, ax=None):
    """Icicle plot of the condensed cluster tree of a density-based clustering.

    Every cluster of the condensed tree is a bar whose width is the number of
    its objects still in it at density level lambda (top: low density). The
    clusters selected by the extraction are filled with their label colour,
    their descendants with a lighter shade.

    Parameters
    ----------
    estimator : WhiBoDensityClustering
        Fitted with ``extraction="eom"`` or ``"leaf"``.
    ax : matplotlib Axes, optional

    Returns
    -------
    ax : matplotlib Axes
    """
    tree = np.asarray(require(estimator, "condensed_tree_", "plot_condensed_tree"), dtype=float)
    labels = np.asarray(estimator.labels_)
    n = len(labels)
    parents = tree[:, 0].astype(int)
    children = tree[:, 1].astype(int)
    lambdas = tree[:, 2]
    sizes = tree[:, 3]
    root = int(parents.min()) if len(parents) else n
    size = {root: float(n)}
    birth = {root: 0.0}
    kids = {}
    leave = {}
    for p, c, lam, s in zip(parents, children, lambdas, sizes):
        if c >= n:
            size[c] = float(s)
            birth[c] = float(lam)
            kids.setdefault(p, []).append(c)
        else:
            leave.setdefault(p, []).append(float(lam))
    death = {}
    for c in size:
        events = leave.get(c, []) + [birth[k] for k in kids.get(c, [])]
        death[c] = max(events) if events else birth[c]

    selected = getattr(estimator, "_selected_clusters", np.array([], dtype=int))
    label_of = {int(node): i for i, node in enumerate(selected)}
    k = len(selected)
    under = {}

    def mark(c, label):
        under[c] = label
        for child in kids.get(c, []):
            mark(child, label)

    for node, label in label_of.items():
        mark(node, label)

    centre = {}

    def place(c, left):
        centre[c] = left + size[c] / 2.0
        children_ = kids.get(c, [])
        total = sum(size[x] for x in children_)
        offset = left + (size[c] - total) / 2.0
        for child in children_:
            place(child, offset)
            offset += size[child]

    place(root, 0.0)
    ax = get_ax(ax, figsize=(8, 5))
    base = "#90a4ae"
    for c, total in size.items():
        times = np.sort(np.asarray(leave.get(c, []), dtype=float))
        ys = np.concatenate([[birth[c]], times, [death[c]]])
        widths = total - np.concatenate([[0], np.arange(1, len(times) + 1), [len(times)]])
        if c in label_of:
            face = color_of(label_of[c], k)
        elif c in under:
            face = lighten(color_of(under[c], k), 0.45)
        else:
            face = base
        ax.fill_betweenx(ys, centre[c] - widths / 2.0, centre[c] + widths / 2.0, step="post",
                         color=face, linewidth=0)
        children_ = kids.get(c, [])
        if children_:
            xs = [centre[x] for x in children_]
            ax.plot([min(xs), max(xs)], [death[c], death[c]], color="#424242", lw=0.8)
    for node, label in label_of.items():
        ax.annotate(f"cluster {label}", (centre[node], birth[node]), xytext=(0, -3),
                    textcoords="offset points", ha="center", va="top", fontsize="small",
                    color="white", fontweight="bold")
    ax.set_xlim(-0.02 * n, 1.02 * n)
    ax.set_ylim(max(death.values()) * 1.02 if death else 1.0, 0.0)
    ax.set_xticks([])
    ax.set_ylabel("λ (density level)")
    ax.set_xlabel("objects")
    for side in ("top", "right", "bottom"):
        ax.spines[side].set_visible(False)
    return ax


# ------------------------------------------------------------------ co-association
def plot_coassociation(estimator, *, cmap="Blues", ax=None):
    """Co-association matrix of a consensus clustering, objects sorted by cluster.

    Parameters
    ----------
    estimator : WhiBoConsensusClustering
        Fitted with ``consensus="eac"`` or ``"cspa"``.
    cmap : str, default="Blues"
    ax : matplotlib Axes, optional

    Returns
    -------
    ax : matplotlib Axes
    """
    C = np.asarray(require(estimator, "coassociation_", "plot_coassociation"), dtype=float)
    labels = np.asarray(estimator.labels_)
    # clusters in label order, objects of a cluster by their mean co-association
    strength = C.mean(axis=1)
    order = np.lexsort((-strength, labels))
    ax = get_ax(ax, figsize=(5.5, 5))
    image = ax.imshow(C[np.ix_(order, order)], cmap=cmap, vmin=0.0, vmax=1.0,
                      interpolation="nearest")
    ax.figure.colorbar(image, ax=ax, fraction=0.046, pad=0.04, label="co-association")
    bounds = np.flatnonzero(np.diff(labels[order])) + 0.5
    for b in bounds:
        ax.axhline(b, color="black", lw=0.8)
        ax.axvline(b, color="black", lw=0.8)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_xlabel("objects (sorted by cluster)")
    return ax


# ------------------------------------------------------------------ feature weights
def plot_feature_weights(estimator, *, feature_names=None, cmap="Greens", ax=None):
    """Heatmap of the feature weights of each cluster.

    Parameters
    ----------
    estimator : WhiBoClustering
        Fitted with ``feature_weighting``.
    feature_names : list of str, optional
    cmap : str, default="Greens"
    ax : matplotlib Axes, optional

    Returns
    -------
    ax : matplotlib Axes
    """
    W = np.asarray(require(estimator, "feature_weights_", "plot_feature_weights"), dtype=float)
    if W.ndim == 1:
        W = W[None, :]
    k, d = W.shape
    names = feature_names_of(estimator, feature_names, d)
    rotate = d > 6 or sum(len(n) for n in names) > 8 * d
    ax = get_ax(ax, figsize=(max(4.0, 0.9 * d + 2), max(2.0, 0.5 * k + (2.2 if rotate else 1.2))))
    image = ax.imshow(W, cmap=cmap, vmin=0.0, vmax=max(float(W.max()), 1e-12), aspect="auto")
    ax.figure.colorbar(image, ax=ax, label="weight")
    if k * d <= 150:
        top = float(W.max())
        for i in range(k):
            for j in range(d):
                ax.text(j, i, f"{W[i, j]:.2f}", ha="center", va="center", fontsize="small",
                        color="white" if W[i, j] > 0.6 * top else "black")
    ax.set_xticks(range(d), names, rotation=35 if rotate else 0,
                  ha="right" if rotate else "center")
    ax.set_yticks(range(k), [f"cluster {i}" for i in range(k)])
    return ax


# --------------------------------------------------------------- evaluation history
def plot_evaluation_history(estimator, *, ax=None):
    """The cluster evaluation after every division, merge or cut step.

    Parameters
    ----------
    estimator : WhiBoClustering or WhiBoHierarchicalClustering
        Fitted with an evaluation in use: the divisive phase
        (``max_clusters``) or merging of :class:`~pywhibo.WhiBoClustering`,
        or ``cut="evaluation"`` of :class:`~pywhibo.WhiBoHierarchicalClustering`.
    ax : matplotlib Axes, optional

    Returns
    -------
    ax : matplotlib Axes
    """
    history = require(estimator, "evaluation_history_", "plot_evaluation_history")
    if not len(history):
        raise ValueError("The evaluation history is empty: no evaluation was used (fit "
                         "WhiBoClustering with max_clusters or merge, or "
                         "WhiBoHierarchicalClustering with cut='evaluation').")
    ks = np.array([h[0] for h in history], dtype=float)
    values = np.array([h[1] for h in history], dtype=float)
    ax = get_ax(ax, figsize=(6, 3.5))
    ax.plot(ks, values, marker="o", color=color_of(0, 1), lw=1.2)
    chosen = int(estimator.n_clusters_)
    ax.axvline(chosen, color="black", ls="--", lw=1.0, label=f"chosen: {chosen} clusters")
    ax.legend(fontsize="small", frameon=False)
    evaluation = getattr(estimator, "evaluation", None)
    name = evaluation if isinstance(evaluation, str) else getattr(evaluation, "__name__",
                                                                  "evaluation")
    ax.set_xlabel("number of clusters")
    ax.set_ylabel(name)
    ax.xaxis.get_major_locator().set_params(integer=True)
    return ax


__all__ = [
    "plot_clusters",
    "plot_coassociation",
    "plot_condensed_tree",
    "plot_dendrogram",
    "plot_evaluation_history",
    "plot_feature_weights",
]
