"""Plot of the structure of a Bayesian network classifier."""

from __future__ import annotations

import numpy as np
from sklearn.utils.validation import check_is_fitted

from ._utils import NOISE_COLOR, get_ax, lighten, palette

_SUPER = "<super-parent>"


def _layers(structure):
    """Layer of every used feature: 1 + the longest chain of attribute parents above it."""
    parents = {f: [p for p in (ps or []) if p != _SUPER] for f, ps in structure.items()
               if ps is not None}
    layer = {}

    def depth(f, seen=()):
        if f in layer:
            return layer[f]
        if f in seen:  # a cycle cannot occur in a fitted structure; guard anyway
            return 1
        value = 1 + max((depth(p, (*seen, f)) for p in parents.get(f, []) if p in parents),
                        default=0)
        layer[f] = value
        return value

    for f in parents:
        depth(f)
    return layer, parents


def plot_bayes_network(estimator, *, show_weights=True, class_arcs="auto", decimals=3,
                       fontsize=None, ax=None):
    """Structure of a fitted Bayesian network classifier.

    The class is the top node and a parent of every used feature.
    Attribute-to-attribute arcs of ``edges_`` (TAN, KDB, ...) are drawn in
    black with their weight (conditional mutual information). Features are
    placed in layers: a feature lies below all its attribute parents. Features
    the structure does not use (selective naive Bayes) are greyed out; the
    super-parents of AODE are outlined in orange (each of them is in turn the
    parent of every other feature).

    Parameters
    ----------
    estimator : WhiBoBayesClassifier
        Fitted.
    show_weights : bool, default=True
        Label attribute arcs with their weights.
    class_arcs : bool or "auto", default="auto"
        Draw the arcs from the class to every feature (grey). ``"auto"``
        draws them only when there are no attribute arcs, where they would
        cross the structure; the title then says that the class is a parent
        of every feature.
    decimals : int, default=3
    fontsize : float, optional
    ax : matplotlib Axes, optional

    Returns
    -------
    ax : matplotlib Axes
    """
    from ..bayes import WhiBoBayesClassifier

    if not isinstance(estimator, WhiBoBayesClassifier):
        raise TypeError(f"plot_bayes_network draws a WhiBoBayesClassifier, not "
                        f"{type(estimator).__name__}.")
    check_is_fitted(estimator)
    structure = estimator.structure_
    names = list(structure)
    layer, parents = _layers(structure)
    unused = [f for f in names if structure[f] is None]
    n_layers = max(layer.values(), default=1)
    rows = {i: [] for i in range(1, n_layers + 2)}
    for f in names:
        if f in layer:
            rows[layer[f]].append(f)
    if unused:
        rows[n_layers + 1] = unused

    pos = {"class": (0.0, 0.0)}
    for i in sorted(rows):
        row = rows[i]
        if not row:
            continue
        # order a row by the mean position of its parents to limit crossings
        if i > 1:
            row.sort(key=lambda f: np.mean([pos[p][0] for p in parents.get(f, []) if p in pos])
                     if any(p in pos for p in parents.get(f, [])) else 0.0)
        xs = np.arange(len(row), dtype=float) - (len(row) - 1) / 2.0
        for f, x in zip(row, xs):
            pos[f] = (float(x), -float(i))
    widest = max((len(r) for r in rows.values()), default=1)
    depth = max(rows) if unused else n_layers
    if fontsize is None:
        fontsize = float(np.clip(11 - 0.25 * widest, 6, 10))
    ax = get_ax(ax, figsize=(max(5.0, 1.9 * widest), max(3.0, 1.3 * (depth + 1))))

    accent = palette(2)
    supers = {names[j] for j in getattr(estimator, "super_parents_", [])}
    texts = {}
    texts["class"] = ax.text(0.0, 0.0, "class", ha="center", va="center", fontsize=fontsize,
                             fontweight="bold", zorder=3,
                             bbox={"boxstyle": "round,pad=0.45", "fc": lighten(accent[0], 0.45),
                                   "ec": "#424242"})
    for f in names:
        x, y = pos[f]
        used = f not in unused
        ec = accent[1] if f in supers else ("#424242" if used else NOISE_COLOR)
        texts[f] = ax.text(x, y, f, ha="center", va="center", fontsize=fontsize, zorder=3,
                           color="black" if used else NOISE_COLOR,
                           bbox={"boxstyle": "round,pad=0.4", "fc": "white", "ec": ec,
                                 "lw": 2.0 if f in supers else 0.9,
                                 "ls": "-" if used else "--"})

    def arrow(source, target, color, lw, rad=0.0):
        return ax.annotate("", xy=(0.5, 1.0), xycoords=texts[target], xytext=(0.5, 0.0),
                    textcoords=texts[source], zorder=2,
                    arrowprops={"arrowstyle": "-|>", "color": color, "lw": lw,
                                "shrinkA": 1, "shrinkB": 1,
                                "connectionstyle": f"arc3,rad={rad}"})

    edges = list(getattr(estimator, "edges_", []))
    draw_class = (not edges) if class_arcs == "auto" else bool(class_arcs)
    if draw_class:
        for f in names:
            if f not in unused:
                arrow("class", f, "#bdbdbd", 0.8)
    drawn = []
    side = 1.0
    for source, target, weight in edges:
        (x0, y0), (x1, y1) = pos[source], pos[target]
        rad = 0.0
        if abs(y0 - y1) > 1 and abs(x0 - x1) < 0.5 * abs(y0 - y1):
            # an arc that skips layers bends around the nodes in between
            rad, side = side * min(0.35 * abs(y0 - y1), 1.0), -side
        drawn.append((arrow(source, target, "#212121", 1.3, rad=rad), weight))
    half = (widest - 1) / 2.0
    ax.set_xlim(-half - 0.8, half + 0.8)
    ax.set_ylim(-depth - 0.5, 0.5)
    ax.set_axis_off()
    if show_weights and drawn:
        # weights at the middle of each drawn arc (a quadratic Bezier in display space)
        ax.figure.canvas.draw()
        to_data = ax.transData.inverted()
        for annotation, weight in drawn:
            p0, control, p2 = annotation.arrow_patch.get_path().vertices[:3]
            middle = to_data.transform(0.25 * p0 + 0.5 * control + 0.25 * p2)
            ax.text(middle[0], middle[1], f"{weight:.{decimals}f}", ha="center",
                    va="center", fontsize=fontsize * 0.8, zorder=4, color="#212121",
                    bbox={"boxstyle": "round,pad=0.1", "fc": "white", "ec": "none",
                          "alpha": 0.85})
    notes = []
    if not draw_class:
        notes.append("the class is a parent of every feature")
    if supers:
        notes.append("orange: super-parents")
    title = f"structure: {estimator.structure}"
    if notes:
        title += "\n" + "; ".join(notes)
    ax.set_title(title, fontsize=fontsize + 1)
    return ax


__all__ = ["plot_bayes_network"]
