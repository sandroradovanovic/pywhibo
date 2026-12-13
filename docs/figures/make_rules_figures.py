"""Figures of the rule-induction user guide (docs/user_guide/rules.rst).

Run from the project root::

    PYTHONPATH=src MPLBACKEND=Agg python docs/figures/make_rules_figures.py

The PNGs are written to docs/_static/figures/rules/. Everything is seeded, so the
figures are reproducible.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle
from sklearn.datasets import load_breast_cancer, make_blobs, make_classification
from sklearn.model_selection import cross_val_score

from pywhibo import WhiBoRuleClassifier
from pywhibo.rules import SEARCH_HEURISTIC

OUT = Path(__file__).resolve().parent.parent / "_static" / "figures" / "rules"
OUT.mkdir(parents=True, exist_ok=True)

# Okabe-Ito colour-blind-friendly palette.
PALETTE = ["#0072B2", "#E69F00", "#009E73", "#CC79A7", "#56B4E9", "#D55E00", "#F0E442",
           "#000000"]
plt.rcParams.update({
    "figure.dpi": 120, "savefig.dpi": 120, "font.size": 10, "axes.titlesize": 10,
    "axes.grid": True, "grid.alpha": 0.3, "grid.linestyle": "-", "axes.axisbelow": True,
    "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
})


def save(fig, name):
    fig.tight_layout()
    fig.savefig(OUT / name, bbox_inches="tight")
    plt.close(fig)
    print("wrote", OUT / name)


def rule_box(rule, lo, hi):
    """Axis-aligned box (x0, x1, y0, y1) of a rule over two numerical features."""
    box = [lo[0], hi[0], lo[1], hi[1]]
    for c in rule.conditions:
        if c.op == "<=":
            box[2 * c.feature + 1] = min(box[2 * c.feature + 1], c.value)
        elif c.op == ">":
            box[2 * c.feature] = max(box[2 * c.feature], c.value)
    return box


def two_class_data():
    X, y = make_blobs(n_samples=[90, 40, 40], centers=[[0, 0], [2.6, 2.4], [-2.4, 2.6]],
                      cluster_std=[1.2, 0.7, 0.7], random_state=3)
    y = (y > 0).astype(int)  # class 1 = two separate blobs, class 0 = the rest
    return X, y


def covering_loop():
    X, y = two_class_data()
    clf = WhiBoRuleClassifier(search_strategy="beam", search_heuristic="laplace",
                              rule_stopping="min_coverage", min_coverage=3,
                              model_type="frequency_ordered", random_state=0).fit(X, y)
    lo, hi = X.min(axis=0) - 0.3, X.max(axis=0) + 0.3
    rules = clf.rules_
    n_panels = min(len(rules), 3) + 1
    fig, axes = plt.subplots(1, n_panels, figsize=(2.6 * n_panels, 2.9), sharey=True)
    covered = np.zeros(len(y), dtype=bool)
    for k, ax in enumerate(axes):
        if k < n_panels - 1:
            rule = rules[k]
            remaining = ~covered
            ax.scatter(*X[remaining & (y == 0)].T, s=12, c=PALETTE[0], label="class 0")
            ax.scatter(*X[remaining & (y == 1)].T, s=12, c=PALETTE[1], marker="^",
                       label="class 1")
            ax.scatter(*X[covered].T, s=10, c="lightgrey", label="removed")
            x0, x1, y0, y1 = rule_box(rule, lo, hi)
            ax.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, fill=True, alpha=0.18,
                                   color=PALETTE[5], lw=0))
            ax.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, lw=1.6,
                                   color=PALETTE[5]))
            ax.set_title(f"step {k + 1}: learn rule {k + 1}")
            mask = np.ones(len(y), dtype=bool)
            for c in rule.conditions:
                v = X[:, c.feature]
                mask &= (v <= c.value) if c.op == "<=" else (v > c.value)
            covered |= mask
        else:
            ax.scatter(*X[y == 0].T, s=12, c=PALETTE[0])
            ax.scatter(*X[y == 1].T, s=12, c=PALETTE[1], marker="^")
            for i, rule in enumerate(rules):
                x0, x1, y0, y1 = rule_box(rule, lo, hi)
                ax.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, lw=1.6,
                                       color=PALETTE[5]))
                ax.text(x0 + 0.1, y1 - 0.45, f"R{i + 1}", color=PALETTE[5], fontsize=9)
            ax.set_title(f"final: {len(rules)} rules + default")
        ax.set_xlim(lo[0], hi[0])
        ax.set_ylim(lo[1], hi[1])
        ax.set_xlabel("$x_1$")
    axes[0].set_ylabel("$x_2$")
    axes[0].legend(loc="lower left", fontsize=8, handletextpad=0.2)
    save(fig, "covering_loop.png")


def heuristic_isometrics():
    P, N = 40.0, 60.0
    n, p = np.meshgrid(np.linspace(0, N, 241), np.linspace(0, P, 241))
    counts = np.stack([p, n], axis=-1)
    names = ["precision", "laplace", "m_estimate", "wracc", "correlation", "foil_gain"]
    fig, axes = plt.subplots(2, 3, figsize=(8, 5.4), sharex=True, sharey=True)
    for ax, name in zip(axes.ravel(), names):
        h = SEARCH_HEURISTIC.get(name)
        z = np.asarray(h(p, n, P, N, P, N, counts, n_classes=2, m=10.0, cost=0.5), float)
        z = np.where(np.isfinite(z), z, np.nan)
        levels = np.nanquantile(z, np.linspace(0.05, 0.95, 10))
        levels = np.unique(levels)
        ax.contourf(n, p, z, levels=40, cmap="cividis", alpha=0.85)
        ax.contour(n, p, z, levels=levels, colors="white", linewidths=0.8)
        ax.plot([0, N], [0, P], color=PALETTE[5], lw=1, ls="--")
        title = name + (" (m = 10)" if name == "m_estimate" else "")
        ax.set_title(title)
        ax.grid(False)
    for ax in axes[1]:
        ax.set_xlabel("negatives covered $n$")
    for ax in axes[:, 0]:
        ax.set_ylabel("positives covered $p$")
    fig.suptitle(f"Isometrics in coverage space (P = {P:.0f}, N = {N:.0f}); brighter is better; "
                 "dashed: random rules", fontsize=10)
    save(fig, "heuristic_isometrics.png")


def model_types():
    X, y = make_blobs(n_samples=[70, 70, 70], centers=[[0, 0], [3, 0.5], [1.4, 2.8]],
                      cluster_std=1.0, random_state=1)
    configs = [
        ("cn2_ordered (decision list)", WhiBoRuleClassifier.from_preset("cn2_ordered")),
        ("cn2_unordered (rule set)", WhiBoRuleClassifier.from_preset("cn2_unordered")),
        ("ripper (frequency ordered)",
         WhiBoRuleClassifier.from_preset("ripper", random_state=0)),
    ]
    lo, hi = X.min(axis=0) - 0.5, X.max(axis=0) + 0.5
    gx, gy = np.meshgrid(np.linspace(lo[0], hi[0], 300), np.linspace(lo[1], hi[1], 300))
    grid = np.c_[gx.ravel(), gy.ravel()]
    from matplotlib.colors import ListedColormap

    cmap = ListedColormap(PALETTE[:3])
    fig, axes = plt.subplots(1, 3, figsize=(8, 2.9), sharey=True)
    for ax, (title, clf) in zip(axes, configs):
        clf.fit(X, y)
        z = clf.predict(grid).reshape(gx.shape)
        ax.contourf(gx, gy, z, levels=[-0.5, 0.5, 1.5, 2.5], cmap=cmap, alpha=0.25)
        for k, marker in zip(range(3), "o^s"):
            ax.scatter(*X[y == k].T, s=10, c=PALETTE[k], marker=marker)
        ax.set_title(f"{title}\n{clf.n_rules_} rules")
        ax.set_xlabel("$x_1$")
        ax.grid(False)
    axes[0].set_ylabel("$x_2$")
    save(fig, "model_types.png")


def pruning_effect():
    X, y = make_classification(n_samples=600, n_features=8, n_informative=4, flip_y=0.15,
                               class_sep=1.0, random_state=0)
    configs = [
        ("none", dict(rule_stopping=None), 7),
        ("min_coverage", dict(rule_stopping="min_coverage", min_coverage=5), 0),
        ("likelihood_ratio", dict(rule_stopping="likelihood_ratio"), 0),
        ("irep pruning\nonly", dict(rule_stopping=None, rule_pruning="irep"), 5),
        ("irep pruning +\naccuracy_on_prune_set",
         dict(rule_stopping=None, rule_pruning="irep",
              theory_stopping="accuracy_on_prune_set"), 1),
        ("ripper pruning\nonly", dict(rule_stopping=None, rule_pruning="ripper"), 5),
        ("ripper pruning\n+ mdl", dict(rule_stopping=None, rule_pruning="ripper",
                                       theory_stopping="mdl"), 1),
        ("ripper preset\n(+ optimization)",
         dict(rule_stopping=None, rule_pruning="ripper", theory_stopping="mdl",
              post_processing="ripper_optimization"), 1),
    ]
    labels, acc, size, colors = [], [], [], []
    for label, kw, colour in configs:
        clf = WhiBoRuleClassifier(search_strategy="hill_climbing", search_heuristic="foil_gain",
                                  model_type="frequency_ordered", random_state=0, **kw)
        acc.append(cross_val_score(clf, X, y, cv=5).mean())
        size.append(clf.fit(X, y).n_rules_)
        labels.append(label)
        colors.append(PALETTE[colour])
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8, 3.4))
    pos = np.arange(len(labels))
    ax1.bar(pos, size, color=colors)
    ax1.set_ylabel("number of rules")
    ax2.bar(pos, acc, color=colors)
    ax2.set_ylim(min(acc) - 0.05, max(acc) + 0.02)
    ax2.set_ylabel("5-fold CV accuracy")
    for ax in (ax1, ax2):
        ax.set_xticks(pos, labels, rotation=40, ha="right", fontsize=7.5)
    fig.suptitle("Noisy data (15% flipped labels). Blue: rule stopping; vermilion: pruning "
                 "without theory stopping;\norange: pruning with theory stopping", fontsize=9.5)
    save(fig, "pruning_effect.png")


if __name__ == "__main__":
    covering_loop()
    heuristic_isometrics()
    model_types()
    pruning_effect()
