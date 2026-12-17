"""Plots of fitted models: trees and decision regions."""

from __future__ import annotations

import numpy as np
from sklearn.utils.validation import check_is_fitted

from ._utils import color_of, feature_names_of, get_ax, lighten, palette


class _Box:
    """A node of the drawn tree."""

    __slots__ = ("children", "color", "edges", "text", "x", "y")

    def __init__(self, text, color="white"):
        self.text = text
        self.color = color
        self.children = []
        self.edges = []
        self.x = 0.0
        self.y = 0.0


def _fmt(value, decimals):
    """``decimals`` decimals, or three significant digits for values that would round to 0."""
    value = float(value)
    if value != 0 and abs(value) < 0.5 * 10.0 ** -decimals:
        return f"{value:.3g}"
    return f"{value:.{decimals}f}"


def _short_set(values, limit=22):
    text = "{" + ", ".join(map(str, values)) + "}"
    if len(text) <= limit:
        return text
    out = "{"
    for v in values:
        piece = (", " if out != "{" else "") + str(v)
        if len(out) + len(piece) > limit - 3:
            return out + ", …}"
        out += piece
    return out + "}"


def _n_text(n):
    return f"n = {n:g}" if float(n) == int(n) else f"n = {n:.1f}"


# --------------------------------------------------------------------------- WhiBo trees
def _whibo_boxes(tree, names, class_names, decimals, max_depth):
    classifier = hasattr(tree, "classes_")
    if classifier:
        classes = list(class_names) if class_names is not None else [str(c) for c in tree.classes_]
        if len(classes) != len(tree.classes_):
            raise ValueError(f"class_names has {len(classes)} names; "
                             f"expected {len(tree.classes_)}.")
        colors = palette(len(classes))
    else:
        values = []

        def collect(node):
            values.append(_node_value(node))
            for child in node.children or ():
                collect(child)

        collect(tree.tree_)
        lo, hi = float(np.min(values)), float(np.max(values))
        span = hi - lo if hi > lo else 1.0
        base = palette(1)[0]

    def node_color(node):
        if classifier:
            dist = np.asarray(node.value if node.value is not None and node.is_leaf
                              else node.counts, dtype=float)
            total = dist.sum()
            if total <= 0:
                return "white"
            p = dist / total
            k = int(np.argmax(p))
            chance = 1.0 / len(p)
            purity = (p[k] - chance) / (1.0 - chance) if len(p) > 1 else 1.0
            return lighten(colors[k], 0.12 + 0.6 * purity)
        return lighten(base, 0.1 + 0.6 * (_node_value(node) - lo) / span)

    def build(node):
        n = _n_text(node.n_samples)
        if node.is_leaf:
            if node.model is not None:
                text = f"model ({tree.leaf_label})\n{n}"
            elif classifier:
                dist = node.value if node.value is not None else node.counts
                text = f"{classes[int(np.argmax(dist))]}\n{n}"
            else:
                text = f"{_fmt(_node_value(node), decimals)}\n{n}"
            return _Box(text, node_color(node))
        if max_depth is not None and node.depth >= max_depth:
            return _Box(f"…\n{n}", node_color(node))
        name = names[node.feature]
        if node.oblique is not None:
            features, coef, _ = node.oblique
            terms = []
            for k, (j, c) in enumerate(zip(features, coef)):
                sign = ("-" if c < 0 else "") if k == 0 else (" - " if c < 0 else " + ")
                terms.append(f"{sign}{abs(c):.{decimals}f}·{names[j]}")
            text = "".join(terms) + f" ≤ {_fmt(node.threshold, decimals)}"
            edges = ["yes", "no"]
        elif node.threshold is not None:
            text = name
            t = _fmt(node.threshold, decimals)
            edges = [f"≤ {t}", f"> {t}"]
        elif node.thresholds is not None:
            text = name
            t = [_fmt(v, decimals) for v in node.thresholds]
            edges = [f"≤ {t[0]}"] + [f"({t[i - 1]}, {t[i]}]" for i in range(1, len(t))]
            edges.append(f"> {t[-1]}")
        else:
            text = name
            cats = tree.categories_[node.feature]
            edges = [_short_set([cats[c] for c in codes]) for codes in node.groups]
        box = _Box(f"{text}\n{n}", node_color(node))
        box.children = [build(child) for child in node.children]
        box.edges = edges
        return box

    return build(tree.tree_)


def _node_value(node):
    if node.is_leaf and node.value is not None and np.ndim(node.value) == 0:
        return float(node.value)
    w = float(node.counts[0])
    return float(node.counts[1]) / w if w > 0 else 0.0


# ------------------------------------------------------------------- cluster explainer
def _explainer_boxes(explainer, names, decimals, max_depth):
    used = explainer._used
    k = len(used)

    def build(node, depth):
        n = _n_text(node.n_samples)
        if node.is_leaf:
            if node.cluster < 0:
                return _Box(f"no cluster\n{n}", "white")
            label = int(used[node.cluster])
            return _Box(f"cluster {label}\n{n}", lighten(color_of(label, max(k, label + 1)), 0.55))
        if max_depth is not None and depth >= max_depth:
            return _Box(f"…\n{n}")
        box = _Box(f"{names[node.feature]}\n{n}")
        t = _fmt(node.threshold, decimals)
        box.children = [build(node.left, depth + 1), build(node.right, depth + 1)]
        box.edges = [f"≤ {t}", f"> {t}"]
        return box

    return build(explainer._tree, 0)


# --------------------------------------------------------------------------- layout
def _layout(root):
    """Leaves left to right, parents centred over their children; returns (leaves, depth)."""
    counter = [0]
    deepest = [0]

    def place(box, depth):
        box.y = -float(depth)
        deepest[0] = max(deepest[0], depth)
        if not box.children:
            box.x = float(counter[0])
            counter[0] += 1
            return
        for child in box.children:
            place(child, depth + 1)
        box.x = (box.children[0].x + box.children[-1].x) / 2.0

    place(root, 0)
    return counter[0], deepest[0]


def _draw(root, ax, fontsize):
    n_leaves, depth = _layout(root)
    if fontsize is None:
        fontsize = float(np.clip(11 - 0.2 * n_leaves, 5, 10))
    ax = get_ax(ax, figsize=(min(max(6.0, 1.5 * n_leaves), 24.0), max(3.0, 1.4 * (depth + 1))))

    stack = [root]
    while stack:
        box = stack.pop()
        for child, label in zip(box.children, box.edges):
            ax.plot([box.x, child.x], [box.y, child.y], color="#757575", lw=0.9, zorder=1)
            ax.text((box.x + child.x) / 2, (box.y + child.y) / 2, label, ha="center",
                    va="center", fontsize=fontsize * 0.85, zorder=2,
                    bbox={"boxstyle": "round,pad=0.15", "fc": "white", "ec": "none", "alpha": 0.9})
            stack.append(child)
        ax.text(box.x, box.y, box.text, ha="center", va="center", fontsize=fontsize, zorder=3,
                bbox={"boxstyle": "round,pad=0.35", "fc": box.color, "ec": "#424242", "lw": 0.8})
    ax.set_xlim(-0.7, n_leaves - 0.3)
    ax.set_ylim(-depth - 0.5, 0.5)
    ax.set_axis_off()
    return ax


def plot_tree(estimator, *, feature_names=None, class_names=None, max_depth=None, decimals=2,
              fontsize=None, ax=None):
    """Draw a fitted tree.

    Internal nodes show the split feature (or the linear combination of an
    oblique split) and their training weight; edges show the branch
    conditions (thresholds, intervals of a multiway split, category groups);
    leaves show the predicted class, value or cluster.

    Parameters
    ----------
    estimator : WhiBoTreeClassifier, WhiBoTreeRegressor or WhiBoClusterExplainer
        A fitted tree. Classifier nodes are coloured by their majority class
        (darker = purer), regressor nodes by their value, explainer leaves by
        their cluster. A cluster explainer with ``method="surrogate"`` draws
        its surrogate tree when that tree is a WhiBo tree.
    feature_names : list of str, optional
        Defaults to the estimator's ``feature_names_in_``, else ``x0, x1, ...``.
    class_names : list of str, optional
        Names of the classes of a classifier, in the order of ``classes_``.
    max_depth : int, optional
        Draw only this many levels; deeper subtrees become a "…" node.
    decimals : int, default=2
        Decimals of thresholds and values.
    fontsize : float, optional
        Chosen from the number of leaves when omitted.
    ax : matplotlib Axes, optional
        A new figure sized to the tree when omitted.

    Returns
    -------
    ax : matplotlib Axes
    """
    from ..cluster import WhiBoClusterExplainer
    from ..tree._tree import _BaseWhiBoTree

    check_is_fitted(estimator)
    if isinstance(estimator, WhiBoClusterExplainer):
        if estimator._model is not None:
            surrogate = estimator._model
            if not isinstance(surrogate, _BaseWhiBoTree):
                raise TypeError(f"the surrogate is a {type(surrogate).__name__}; plot_tree draws "
                                "WhiBo trees (use sklearn.tree.plot_tree for scikit-learn trees).")
            names = feature_names_of(estimator, feature_names, estimator.n_features_in_)
            labels = [f"cluster {int(estimator._used[int(c)])}" for c in surrogate.classes_]
            root = _whibo_boxes(surrogate, names, labels, decimals, max_depth)
        else:
            names = feature_names_of(estimator, feature_names, estimator.n_features_in_)
            root = _explainer_boxes(estimator, names, decimals, max_depth)
    elif isinstance(estimator, _BaseWhiBoTree):
        names = feature_names_of(estimator, feature_names, estimator.n_features_in_)
        root = _whibo_boxes(estimator, names, class_names, decimals, max_depth)
    else:
        raise TypeError(f"plot_tree draws WhiBo trees and cluster explainers, not "
                        f"{type(estimator).__name__}.")
    return _draw(root, ax, fontsize)


# ------------------------------------------------------------------ decision regions
def plot_decision_boundary(estimator, X, y=None, *, resolution=200, alpha=0.3, ax=None):
    """Regions of a fitted model on two features, with the points of ``X``.

    Parameters
    ----------
    estimator : fitted classifier or clusterer
        Fitted on the two columns of ``X``. Classifiers colour the regions by
        class (in the order of ``classes_``); clusterers with ``predict``
        colour them by cluster (noise, -1, in grey).
    X : array-like or DataFrame of shape (n_samples, 2)
    y : array-like of shape (n_samples,), optional
        Colours of the points: classes for a classifier, cluster labels for
        a clusterer. Points are drawn in grey when omitted.
    resolution : int, default=200
        Grid points per axis.
    alpha : float, default=0.3
        Opacity of the regions.
    ax : matplotlib Axes, optional

    Returns
    -------
    ax : matplotlib Axes
    """
    check_is_fitted(estimator)
    frame = X if hasattr(X, "columns") else None
    values = np.asarray(X, dtype=float)
    if values.ndim != 2 or values.shape[1] != 2:
        raise ValueError(f"plot_decision_boundary needs X with two columns; got shape "
                         f"{values.shape}.")
    lo, hi = values.min(axis=0), values.max(axis=0)
    pad = 0.05 * np.where(hi > lo, hi - lo, 1.0)
    g0 = np.linspace(lo[0] - pad[0], hi[0] + pad[0], resolution)
    g1 = np.linspace(lo[1] - pad[1], hi[1] + pad[1], resolution)
    xx, yy = np.meshgrid(g0, g1)
    grid = np.column_stack([xx.ravel(), yy.ravel()])
    if frame is not None:
        import pandas as pd

        grid = pd.DataFrame(grid, columns=frame.columns)
    pred = np.asarray(estimator.predict(grid))

    classes = getattr(estimator, "classes_", None)
    if classes is not None:
        index = {c: i for i, c in enumerate(classes.tolist())}
        codes = np.array([index[p] for p in pred.tolist()])
        n = len(classes)
        point_codes = (None if y is None
                       else np.array([index.get(v, -1) for v in np.asarray(y).tolist()]))
    else:
        codes = pred.astype(int)
        n = int(max(codes.max(), -1)) + 1
        if y is not None:
            n = max(n, int(np.max(y)) + 1)
        point_codes = None if y is None else np.asarray(y).astype(int)

    ax = get_ax(ax)
    from matplotlib.colors import ListedColormap

    colors = palette(max(n, 1))
    shown = np.unique(codes)
    lut = {c: i for i, c in enumerate(shown)}
    cmap = ListedColormap([color_of(int(c), n) if c >= 0 else "#9e9e9e" for c in shown])
    z = np.vectorize(lut.get)(codes).reshape(xx.shape)
    ax.contourf(xx, yy, z, levels=np.arange(len(shown) + 1) - 0.5, cmap=cmap, alpha=alpha)
    if point_codes is None:
        ax.scatter(values[:, 0], values[:, 1], s=14, color="#424242", edgecolors="none")
    else:
        for c in np.unique(point_codes):
            mask = point_codes == c
            color = colors[c] if 0 <= c < len(colors) else "#9e9e9e"
            label = str(classes[c]) if classes is not None and c >= 0 else (
                "noise" if c < 0 else f"cluster {c}")
            ax.scatter(values[mask, 0], values[mask, 1], s=16, color=color,
                       edgecolors="white", linewidths=0.4, label=label)
        ax.legend(fontsize="small", frameon=False)
    names = list(map(str, frame.columns)) if frame is not None else ["x0", "x1"]
    ax.set_xlabel(names[0])
    ax.set_ylabel(names[1])
    return ax


__all__ = ["plot_decision_boundary", "plot_tree"]
