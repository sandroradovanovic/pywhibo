"""Figures of the decision tree user guide (docs/user_guide/trees.rst).

Run from the project root::

    PYTHONPATH=src MPLBACKEND=Agg python docs/figures/make_trees_figures.py

The PNGs are written to docs/_static/figures/trees/. Everything is seeded, so the
figures are reproducible. Data sets are small (at most 2000 cases).
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import ListedColormap
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
from sklearn.datasets import make_classification, make_moons
from sklearn.metrics import brier_score_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split

from pywhibo import WhiBoTreeClassifier
from pywhibo.tree import gini
from pywhibo.tree._components import (
    _cut_threshold,
    _dkm_impurity,
    _snap,
    binary_numerical_split,
    chaid_numerical_split,
    entropy,
    gini_impurity,
    mdl_numerical_split,
    random_numerical_split,
)

OUT = Path(__file__).resolve().parent.parent / "_static" / "figures" / "trees"
OUT.mkdir(parents=True, exist_ok=True)

# Okabe-Ito colour-blind-friendly palette.
PALETTE = ["#0072B2", "#E69F00", "#009E73", "#CC79A7", "#56B4E9", "#D55E00", "#F0E442",
           "#000000"]
plt.rcParams.update({
    "figure.dpi": 120, "savefig.dpi": 120, "font.size": 10, "axes.titlesize": 10,
    "axes.grid": True, "grid.alpha": 0.3, "grid.linestyle": "-", "axes.axisbelow": True,
    "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
})
REGIONS = ListedColormap(["#cfe3f1", "#f8e3bf"])
POINTS = ListedColormap(PALETTE[:2])


def save(fig, name):
    fig.tight_layout()
    fig.savefig(OUT / name, bbox_inches="tight")
    plt.close(fig)
    print("wrote", OUT / name)


# ---------------------------------------------------------------------------
# Flow chart of the generic decision tree
# ---------------------------------------------------------------------------


def _box(ax, x, y, w, h, text, colour, fontsize=8.5):
    ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle="round,pad=0.02",
                                fc=colour, ec="0.3", lw=0.8))
    ax.text(x, y, text, ha="center", va="center", fontsize=fontsize)


def _arrow(ax, a, b, text=None, rad=0.0, offset=(0.02, 0.0)):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=10, lw=0.9,
                                 color="0.25", connectionstyle=f"arc3,rad={rad}"))
    if text:
        ax.text((a[0] + b[0]) / 2 + offset[0], (a[1] + b[1]) / 2 + offset[1], text,
                fontsize=7.5, color="0.25")


def flow_chart():
    fig, ax = plt.subplots(figsize=(7.6, 5.2))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    grow = "#e8f1f8"
    post = "#fbeedd"
    steps = [
        (0.93, "node with its training cases (root: all cases)"),
        (0.80, "stop criteria? (max_depth, min_samples_split, purity,\nmax_purity, max_leaf_nodes)"),
        (0.665, "remove insignificant attributes  [remove_insignificant]"),
        (0.555, "select attribute  [attribute_selection]"),
        (0.445, "create candidate splits  [numerical_split, categorical_split]"),
        (0.335, "evaluate splits, keep the best  [split_evaluation]\n"
                "(min_gain, stop_alpha, min_samples_leaf)"),
        (0.205, "route the cases to the children  [missing_values]"),
    ]
    x, w = 0.355, 0.58
    for y, text in steps:
        _box(ax, x, y, w, 0.085 if "\n" in text else 0.065, text, grow)
    for (y1, t1), (y2, t2) in zip(steps[:-1], steps[1:]):
        h1 = 0.085 if "\n" in t1 else 0.065
        h2 = 0.085 if "\n" in t2 else 0.065
        _arrow(ax, (x, y1 - h1 / 2), (x, y2 + h2 / 2), "no" if y1 == 0.80 else None)
    # recursion loop
    left = x - w / 2
    ax.plot([left, 0.012, 0.012], [0.205, 0.205, 0.93], color="0.25", lw=0.9)
    _arrow(ax, (0.012, 0.93), (left, 0.93))
    ax.text(0.022, 0.56, "grow every child", fontsize=7.5, color="0.25", rotation=90,
            va="center")
    # leaf
    _box(ax, 0.83, 0.80, 0.24, 0.065, "make a leaf", grow)
    _arrow(ax, (x + w / 2, 0.80), (0.83 - 0.12, 0.80), "yes", offset=(-0.03, 0.015))
    # post-processing
    _box(ax, 0.83, 0.445, 0.27, 0.085, "prune the grown tree\n[pruning]", post)
    _box(ax, 0.83, 0.25, 0.27, 0.085, "label every leaf\n[leaf_label]", post)
    _arrow(ax, (0.83, 0.80 - 0.0325), (0.83, 0.445 + 0.0425), "no node left\nto grow",
           offset=(0.01, 0.0))
    _arrow(ax, (0.83, 0.445 - 0.0425), (0.83, 0.25 + 0.0425))
    _box(ax, 0.83, 0.08, 0.27, 0.065, "predict: route a case to a leaf", "#e6f2ea")
    _arrow(ax, (0.83, 0.25 - 0.0425), (0.83, 0.08 + 0.0325))
    save(fig, "gdt_flow.png")


# ---------------------------------------------------------------------------
# Impurity curves
# ---------------------------------------------------------------------------


def impurity_curves():
    p = np.linspace(0, 1, 401)
    counts = np.stack([p, 1 - p], axis=1)
    curves = [
        ("entropy (bits): information_gain, gain_ratio", entropy(counts), PALETTE[0], "-"),
        ("Gini: gini", gini_impurity(counts), PALETTE[1], "-"),
        ("misclassification: misclassification", np.minimum(p, 1 - p), PALETTE[2], "--"),
        ("Kearns-Mansour: dkm", _dkm_impurity(counts), PALETTE[3], "-."),
    ]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8, 3.2))
    for label, values, colour, style in curves:
        ax1.plot(p, values, color=colour, ls=style, lw=1.8, label=label)
        ax2.plot(p, values / values.max(), color=colour, ls=style, lw=1.8)
    ax1.set_xlabel("share of class 1 in the node, $p$")
    ax1.set_ylabel("impurity")
    ax1.set_title("Impurity of a two-class node")
    ax2.set_xlabel("share of class 1 in the node, $p$")
    ax2.set_ylabel("impurity / maximum")
    ax2.set_title("Same curves scaled to a maximum of 1")
    fig.legend(*ax1.get_legend_handles_labels(), fontsize=8, loc="lower center", ncol=2,
               bbox_to_anchor=(0.5, -0.12))
    save(fig, "impurity_curves.png")


# ---------------------------------------------------------------------------
# Numerical split components on one-dimensional data
# ---------------------------------------------------------------------------


def numerical_splits():
    rng = np.random.default_rng(1)
    sizes = [60, 50, 60]
    means, sds = [0.0, 2.6, 5.2], [0.8, 0.7, 1.0]
    x = np.concatenate([rng.normal(m, s, n) for m, s, n in zip(means, sds, sizes)])
    y = np.repeat(np.arange(3), sizes)
    order = np.argsort(x, kind="mergesort")
    values, labels = x[order], y[order]
    stats = np.eye(3)[labels]

    rows = []
    (_, thr), = binary_numerical_split(values, stats, gini, 1)
    rows.append(("binary (all cut points)", [], thr))
    positions = _snap(values, np.floor(np.linspace(0, 1, 9)[1:-1] * len(values)).astype(int))
    candidates = [_cut_threshold(values, t) for t in positions]
    from pywhibo.tree._components import quantile_numerical_split

    (_, thr), = quantile_numerical_split(values, stats, gini, 1, n_quantiles=8)
    rows.append(("quantile (n_quantiles=8)", candidates, thr))
    draws = []
    for seed in range(5):
        (_, t), = random_numerical_split(values, stats, gini, 1, rng=np.random.default_rng(seed))
        draws += t
    rows.append(("random (5 independent draws)", draws, []))
    (_, thr), = mdl_numerical_split(values, stats, gini, 1)
    rows.append(("multiway_mdl (Fayyad-Irani intervals)", [], thr))
    (_, thr), = chaid_numerical_split(values, stats, gini, 1, chaid_bins=10)
    bins = _snap(values, np.floor(np.linspace(0, 1, 11)[1:-1] * len(values)).astype(int))
    rows.append(("chaid (10 bins, merged at alpha=0.05)",
                 [_cut_threshold(values, t) for t in bins], thr))

    fig, axes = plt.subplots(len(rows), 1, figsize=(7.5, 6.0), sharex=True)
    jitter = np.random.default_rng(0).uniform(-0.35, 0.35, len(values))
    markers = "o^s"
    for ax, (title, faint, bold) in zip(axes, rows):
        for k in range(3):
            sel = labels == k
            ax.scatter(values[sel], jitter[sel], s=10, color=PALETTE[k], marker=markers[k],
                       label=f"class {k}", alpha=0.8)
        for t in faint:
            ax.axvline(t, color="0.55", lw=0.8, ls=":")
        for t in bold:
            ax.axvline(t, color=PALETTE[5], lw=2.0)
        n_branches = len(bold) + 1 if bold else 2
        suffix = f" -> {n_branches} branches" if bold else " -> 2 branches each"
        ax.set_title(title + suffix, loc="left")
        ax.set_yticks([])
        ax.set_ylim(-0.6, 0.6)
        ax.grid(axis="y", visible=False)
    axes[0].legend(loc="lower right", bbox_to_anchor=(1.0, 1.0), ncol=3, fontsize=8,
                   handletextpad=0.1)
    axes[-1].set_xlabel("feature value (dotted: candidate or initial cut points; "
                        "solid: chosen thresholds)")
    save(fig, "numerical_splits.png")


# ---------------------------------------------------------------------------
# Decision boundaries of presets
# ---------------------------------------------------------------------------


def preset_boundaries():
    X, y = make_moons(n_samples=300, noise=0.3, random_state=0)
    configs = [
        ("id3", WhiBoTreeClassifier.from_preset("id3")),
        ("c45", WhiBoTreeClassifier.from_preset("c45")),
        ("cart_cv", WhiBoTreeClassifier.from_preset("cart_cv", random_state=0)),
        ("chaid + numerical_split='chaid'",
         WhiBoTreeClassifier.from_preset("chaid", numerical_split="chaid")),
        ("ctree", WhiBoTreeClassifier.from_preset("ctree")),
        ("quest", WhiBoTreeClassifier.from_preset("quest", random_state=0)),
        ("extra_tree", WhiBoTreeClassifier.from_preset("extra_tree", random_state=0)),
        ("nbtree", WhiBoTreeClassifier.from_preset("nbtree")),
    ]
    x0, x1 = X[:, 0].min() - 0.4, X[:, 0].max() + 0.4
    y0, y1 = X[:, 1].min() - 0.4, X[:, 1].max() + 0.4
    xx, yy = np.meshgrid(np.linspace(x0, x1, 220), np.linspace(y0, y1, 220))
    grid = np.c_[xx.ravel(), yy.ravel()]
    fig, axes = plt.subplots(2, 4, figsize=(8, 4.6), sharex=True, sharey=True)
    for ax, (title, clf) in zip(axes.ravel(), configs):
        acc = cross_val_score(clf, X, y, cv=StratifiedKFold(5, shuffle=True, random_state=0))
        clf.fit(X, y)
        z = clf.predict(grid).reshape(xx.shape)
        ax.contourf(xx, yy, z, levels=[-0.5, 0.5, 1.5], cmap=REGIONS)
        ax.scatter(X[:, 0], X[:, 1], c=y, cmap=POINTS, s=6, edgecolor="none")
        ax.set_title(f"{title}\n{clf.get_n_leaves()} leaves, CV acc. {acc.mean():.2f}",
                     fontsize=8.5)
        ax.grid(False)
        ax.set_xticks([])
        ax.set_yticks([])
    save(fig, "preset_boundaries.png")


# ---------------------------------------------------------------------------
# Pruning methods
# ---------------------------------------------------------------------------


def pruning_methods():
    X, y = make_classification(n_samples=1000, n_features=10, n_informative=4, flip_y=0.15,
                               random_state=0)
    configs = [
        ("none", dict(pruning=None)),
        ("pessimistic", dict(pruning="pessimistic")),
        ("error_based", dict(pruning="error_based")),
        ("reduced_error", dict(pruning="reduced_error")),
        ("cost_complexity\n(ccp_alpha=0.005)", dict(pruning="cost_complexity", ccp_alpha=0.005)),
        ("cv_cost_complexity", dict(pruning="cv_cost_complexity")),
        ("minimum_error", dict(pruning="minimum_error")),
        ("critical_value", dict(pruning="critical_value")),
        ("fisher", dict(pruning="fisher")),
        ("mdl", dict(pruning="mdl")),
        ("optimal_size", dict(pruning="optimal_size")),
    ]
    cv = StratifiedKFold(5, shuffle=True, random_state=0)
    labels, acc, leaves = [], [], []
    for label, kw in configs:
        clf = WhiBoTreeClassifier(random_state=0, **kw)
        acc.append(cross_val_score(clf, X, y, cv=cv).mean())
        leaves.append(clf.fit(X, y).get_n_leaves())
        labels.append(label)
    colours = [PALETTE[7]] + [PALETTE[0]] * (len(configs) - 1)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8.5, 3.6))
    pos = np.arange(len(labels))
    ax1.bar(pos, leaves, color=colours)
    ax1.set_yscale("log")
    ax1.set_ylabel("leaves (log scale)")
    ax2.bar(pos, acc, color=colours)
    ax2.set_ylim(min(acc) - 0.04, max(acc) + 0.02)
    ax2.set_ylabel("5-fold CV accuracy")
    for ax in (ax1, ax2):
        ax.set_xticks(pos, labels, rotation=45, ha="right", fontsize=7.5)
    fig.suptitle("Gini tree on noisy data (15% flipped labels): pruning shrinks the tree and "
                 "removes the fitted noise", fontsize=9.5)
    save(fig, "pruning_methods.png")


# ---------------------------------------------------------------------------
# Missing values
# ---------------------------------------------------------------------------


def missing_values():
    X, y = make_classification(n_samples=800, n_features=6, n_informative=3, n_redundant=3,
                               flip_y=0.05, random_state=2)
    rates = [0.0, 0.1, 0.2, 0.3, 0.4]
    methods = ["impute", "majority", "c45", "surrogate"]
    cv = StratifiedKFold(5, shuffle=True, random_state=0)
    rng = np.random.default_rng(0)
    masks = {r: rng.random(X.shape) < r for r in rates}
    fig, ax = plt.subplots(figsize=(6.4, 3.4))
    for k, method in enumerate(methods):
        scores = []
        for r in rates:
            Xm = np.where(masks[r], np.nan, X)
            clf = WhiBoTreeClassifier(missing_values=method, min_samples_leaf=5,
                                      pruning="error_based", random_state=0)
            scores.append(cross_val_score(clf, Xm, y, cv=cv).mean())
        ax.plot(rates, scores, marker="os^D"[k], color=PALETTE[k], lw=1.8, label=method)
    ax.set_xlabel("share of missing values (train and test, completely at random)")
    ax.set_ylabel("5-fold CV accuracy")
    ax.set_xticks(rates)
    ax.legend(title="missing_values", fontsize=8.5, title_fontsize=8.5)
    ax.set_title("Strategies for missing values (6 correlated features, error-based pruning)")
    save(fig, "missing_values.png")


# ---------------------------------------------------------------------------
# Imbalanced data
# ---------------------------------------------------------------------------


def imbalance():
    """Score of fixed splits as the class prior changes (class-conditional rates fixed)."""
    from pywhibo.tree import SPLIT_EVALUATION

    shares = np.geomspace(0.01, 0.5, 60)

    def children(share, p_left_pos, p_left_neg, n=1000.0):
        pos, neg = n * share, n * (1 - share)
        return np.array([[[neg * p_left_neg, pos * p_left_pos],
                          [neg * (1 - p_left_neg), pos * (1 - p_left_pos)]]])

    names = [("gini", PALETTE[7], "-"), ("information_gain", PALETTE[4], "-"),
             ("gain_ratio", PALETTE[2], "--"), ("dkm", PALETTE[3], "-."),
             ("ccp", PALETTE[5], "-"), ("hellinger", PALETTE[0], "-"),
             ("kolmogorov_smirnov", PALETTE[1], ":")]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8, 3.5), sharex=True)
    for name, colour, style in names:
        fn = SPLIT_EVALUATION.get(name)
        a = np.array([fn(c.sum(axis=(0, 1)), c)[0] for c in
                      (children(s, 0.8, 0.3) for s in shares)])
        ax1.plot(shares, a / a[-1], color=colour, ls=style, lw=1.7, label=name)
        # split A isolates part of the minority class almost purely; split B is "balanced"
        sa = np.array([fn(c.sum(axis=(0, 1)), c)[0] for c in
                       (children(s, 0.6, 0.03) for s in shares)])
        sb = np.array([fn(c.sum(axis=(0, 1)), c)[0] for c in
                       (children(s, 0.95, 0.35) for s in shares)])
        ax2.plot(shares, sa / sb, color=colour, ls=style, lw=1.7)
    ax2.axhline(1.0, color="0.4", lw=0.8)
    ax2.set_yscale("log")
    ax2.set_yticks([0.5, 0.7, 1.0, 1.5, 2.0, 3.0, 5.0], ["0.5", "0.7", "1", "1.5", "2", "3", "5"])
    for ax in (ax1, ax2):
        ax.set_xscale("log")
        ax.set_xticks([0.01, 0.02, 0.05, 0.1, 0.2, 0.5], ["0.01", "0.02", "0.05", "0.1", "0.2",
                                                        "0.5"])
        ax.minorticks_off()
        ax.set_xlabel("share of the minority class in the node")
    ax1.set_ylabel("score / score at share 0.5")
    ax1.set_title("One split, P(left|minority)=0.8, P(left|majority)=0.3", fontsize=9)
    ax2.set_ylabel("score(A) / score(B)")
    ax2.set_title("A: rates (0.6, 0.03) against B: (0.95, 0.35);\nabove 1: A preferred",
                  fontsize=9)
    fig.legend(*ax1.get_legend_handles_labels(), fontsize=8, loc="lower center", ncol=4,
               bbox_to_anchor=(0.5, -0.1))
    save(fig, "imbalance.png")


# ---------------------------------------------------------------------------
# Leaf labels and probability estimates
# ---------------------------------------------------------------------------


def leaf_labels():
    X, y = make_classification(n_samples=2000, n_features=8, n_informative=4, flip_y=0.1,
                               random_state=4)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.5, random_state=0,
                                                        stratify=y)
    configs = [
        ("majority", dict(leaf_label="majority"), PALETTE[7], "o"),
        ("laplace", dict(leaf_label="laplace"), PALETTE[0], "s"),
        ("m_estimate (leaf_m=10)", dict(leaf_label="m_estimate", leaf_m=10.0), PALETTE[1], "^"),
        ("naive_bayes", dict(leaf_label="naive_bayes"), PALETTE[2], "D"),
        ("logistic", dict(leaf_label="logistic"), PALETTE[3], "v"),
    ]
    sizes = [1, 3, 10, 30, 100]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8, 3.4), sharex=True)
    for name, kw, colour, marker in configs:
        brier, auc = [], []
        for size in sizes:
            clf = WhiBoTreeClassifier(min_samples_leaf=size, **kw).fit(X_train, y_train)
            proba = clf.predict_proba(X_test)[:, 1]
            brier.append(brier_score_loss(y_test, proba))
            auc.append(roc_auc_score(y_test, proba))
        style = "--" if name in ("naive_bayes", "logistic") else "-"
        ax1.plot(sizes, brier, marker=marker, color=colour, ls=style, lw=1.6, label=name)
        ax2.plot(sizes, auc, marker=marker, color=colour, ls=style, lw=1.6)
    for ax in (ax1, ax2):
        ax.set_xscale("log")
        ax.set_xticks(sizes, [str(s) for s in sizes])
        ax.minorticks_off()
        ax.set_xlabel("min_samples_leaf")
    ax1.set_ylabel("test Brier score (lower is better)")
    ax2.set_ylabel("test ROC AUC (higher is better)")
    ax1.legend(fontsize=7.5)
    fig.suptitle("Leaf labels on the same Gini trees (noisy data, 1000 training cases)",
                 fontsize=9.5)
    save(fig, "leaf_labels.png")


# ---------------------------------------------------------------------------
# Oblique splits
# ---------------------------------------------------------------------------


def oblique_boundaries():
    rng = np.random.default_rng(0)
    X = rng.uniform(-1, 1, (400, 2))
    y = ((X[:, 1] > 0.5 * X[:, 0] - 0.3) & (X[:, 1] < -1.4 * X[:, 0] + 0.6)).astype(int)
    flip = rng.random(len(y)) < 0.05
    y[flip] = 1 - y[flip]
    common = dict(min_samples_leaf=5, pruning="cv_cost_complexity", random_state=0)
    configs = [("axis-parallel (None)", None), ("cart_lc", "cart_lc"), ("oc1", "oc1"),
               ("householder", "householder"), ("lda", "lda"), ("logistic", "logistic"),
               ("random_projection", "random_projection"),
               ("oc1 + split_evaluation=\n'gain_ratio'", "oc1")]
    xx, yy = np.meshgrid(np.linspace(-1.05, 1.05, 240), np.linspace(-1.05, 1.05, 240))
    grid = np.c_[xx.ravel(), yy.ravel()]
    fig, axes = plt.subplots(2, 4, figsize=(8, 4.8), sharex=True, sharey=True)
    for i, (ax, (title, component)) in enumerate(zip(axes.ravel(), configs)):
        extra = dict(split_evaluation="gain_ratio") if i == len(configs) - 1 else {}
        clf = WhiBoTreeClassifier(oblique_split=component, **common, **extra)
        acc = cross_val_score(clf, X, y, cv=StratifiedKFold(5, shuffle=True, random_state=0))
        clf.fit(X, y)
        z = clf.predict(grid).reshape(xx.shape)
        ax.contourf(xx, yy, z, levels=[-0.5, 0.5, 1.5], cmap=REGIONS)
        ax.scatter(X[:, 0], X[:, 1], c=y, cmap=POINTS, s=6, edgecolor="none")
        ax.set_title(f"{title}\n{clf.get_n_leaves()} leaves, CV acc. {acc.mean():.2f}",
                     fontsize=8.5)
        ax.grid(False)
        ax.set_xticks([])
        ax.set_yticks([])
    fig.suptitle("oblique_split on a wedge bounded by two oblique lines (5% label noise; cv_cost_complexity pruning)",
                 fontsize=9.5)
    save(fig, "oblique_boundaries.png")


# ---------------------------------------------------------------------------
# Selection bias of the attribute selection components
# ---------------------------------------------------------------------------


def selection_bias():
    """How often each attribute is chosen at the root when no attribute is related to y."""
    from pywhibo.tree._components import (
        guide_selection,
        significance_selection,
    )

    rng = np.random.default_rng(0)
    n, trials = 200, 300
    names = ["2 values", "4 values", "10 values", "continuous"]
    counts = {key: np.zeros(4) for key in ["None (joint search)", "significance", "guide",
                                           "permutation"]}
    for _ in range(trials):
        X = np.column_stack([rng.integers(0, 2, n), rng.integers(0, 4, n),
                             rng.integers(0, 10, n), rng.normal(size=n)]).astype(float)
        y = rng.integers(0, 2, n)
        root = WhiBoTreeClassifier(max_depth=1).fit(X, y).tree_
        if not root.is_leaf:
            counts["None (joint search)"][root.feature] += 1
        counts["significance"][significance_selection(X, y, 2, np.zeros(4, bool),
                                                      np.arange(4))[0]] += 1
        counts["guide"][guide_selection(X, y, 2, np.zeros(4, bool), np.arange(4))[0]] += 1
    # permutation selection stops on noise, so measure its choice without the stop
    for _ in range(trials // 3):
        X = np.column_stack([rng.integers(0, 2, n), rng.integers(0, 4, n),
                             rng.integers(0, 10, n), rng.normal(size=n)]).astype(float)
        y = rng.integers(0, 2, n)
        root = WhiBoTreeClassifier(attribute_selection="permutation", selection_alpha=0.99,
                                   n_permutations=19, max_depth=1,
                                   random_state=int(rng.integers(1 << 30))).fit(X, y).tree_
        if not root.is_leaf:
            counts["permutation"][root.feature] += 1
    fig, ax = plt.subplots(figsize=(7.5, 3.4))
    width = 0.2
    pos = np.arange(4)
    for i, (label, c) in enumerate(counts.items()):
        ax.bar(pos + (i - 1.5) * width, c / c.sum(), width, label=label, color=PALETTE[i])
    ax.axhline(0.25, color="black", lw=1, ls="--")
    ax.text(-0.45, 0.262, "unbiased (1/4)", fontsize=8, ha="left")
    ax.set_xticks(pos, names)
    ax.set_ylabel("share of root splits")
    ax.set_xlabel("noise attribute")
    ax.legend(fontsize=8, ncol=2)
    ax.set_title("Root attribute chosen when no attribute is related to the class "
                 f"({n} cases, {trials} data sets)", fontsize=9.5)
    save(fig, "selection_bias.png")


if __name__ == "__main__":
    flow_chart()
    impurity_curves()
    numerical_splits()
    preset_boundaries()
    pruning_methods()
    missing_values()
    imbalance()
    leaf_labels()
    oblique_boundaries()
    selection_bias()
