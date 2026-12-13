"""Figures of the nearest-neighbour user guide (docs/user_guide/neighbors.rst).

Run from the project root::

    PYTHONPATH=src MPLBACKEND=Agg python docs/figures/make_neighbors_figures.py

Writes PNGs to docs/_static/figures/neighbors/. Deterministic.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import ListedColormap
from sklearn.datasets import make_classification, make_moons
from sklearn.model_selection import cross_val_score

from pywhibo import WhiBoKNNClassifier
from pywhibo.neighbors import VOTE_WEIGHTING

OUT = Path(__file__).resolve().parents[1] / "_static" / "figures" / "neighbors"
OUT.mkdir(parents=True, exist_ok=True)

# Okabe-Ito colour-blind-friendly palette.
PALETTE = ["#0072B2", "#E69F00", "#009E73", "#CC79A7", "#56B4E9", "#D55E00", "#F0E442",
           "#000000"]
plt.rcParams.update({
    "figure.dpi": 120, "savefig.dpi": 120, "font.size": 10, "axes.titlesize": 11,
    "axes.grid": True, "grid.alpha": 0.3, "axes.spines.top": False,
    "axes.spines.right": False, "savefig.bbox": "tight",
})
POINTS = ListedColormap(PALETTE[:2])
REGIONS = ListedColormap(["#cfe3f1", "#f8e3bf"])


def save(fig, name):
    fig.savefig(OUT / name)
    plt.close(fig)
    print("wrote", OUT / name)


def moons(n=200, noise=0.3, seed=0):
    return make_moons(n_samples=n, noise=noise, random_state=seed)


def boundary(ax, clf, X, y, title, show_prototypes=False):
    x0, x1 = X[:, 0].min() - 0.5, X[:, 0].max() + 0.5
    y0, y1 = X[:, 1].min() - 0.5, X[:, 1].max() + 0.5
    xx, yy = np.meshgrid(np.linspace(x0, x1, 250), np.linspace(y0, y1, 250))
    Z = clf.predict(np.c_[xx.ravel(), yy.ravel()]).reshape(xx.shape)
    ax.contourf(xx, yy, Z, cmap=REGIONS, alpha=1.0)
    ax.contour(xx, yy, Z, levels=[0.5], colors="0.3", linewidths=0.8)
    if show_prototypes:
        ax.scatter(X[:, 0], X[:, 1], c=y, cmap=POINTS, s=10, alpha=0.25, edgecolor="none")
        P = clf.prototypes_
        if "scale" in (clf.normalization_params_ or {}):  # back to the original scale
            pars = clf.normalization_params_
            P = P / clf.feature_weights_ * pars["scale"] + pars["center"]
        ax.scatter(P[:, 0], P[:, 1], c=clf.prototype_labels_, cmap=POINTS, s=28,
                   edgecolor="k", linewidth=0.6)
        title += f"\n{len(clf.prototypes_)} prototypes"
    else:
        ax.scatter(X[:, 0], X[:, 1], c=y, cmap=POINTS, s=12, edgecolor="k", linewidth=0.3)
    ax.set_title(title)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.grid(False)


def fig_k_boundaries():
    X, y = moons()
    fig, axes = plt.subplots(1, 3, figsize=(8, 2.8))
    for ax, k in zip(axes, [1, 5, 15]):
        boundary(ax, WhiBoKNNClassifier(n_neighbors=k).fit(X, y), X, y, f"k = {k}")
    save(fig, "k_boundaries.png")


def fig_vote_weights():
    u = np.linspace(0, 1, 201)[None, :]
    mask = np.ones_like(u, dtype=bool)
    bw = np.array([1.0])
    fig, axes = plt.subplots(1, 2, figsize=(8, 3.0))
    ax = axes[0]
    for colour, name in zip(PALETTE, ["uniform", "gaussian", "epanechnikov", "tricube",
                                      "triangular", "biweight", "cosine_kernel"]):
        w = VOTE_WEIGHTING.get(name)(u, mask, bw, 2)[0]
        ax.plot(u[0], w / w[0], label=name, color=colour, lw=1.6)
    ax.set_xlabel(r"scaled distance $u = d / d_{(k+1)}$")
    ax.set_ylabel("weight (relative to $u=0$)")
    ax.set_title("Kernel vote weightings")
    ax.legend(fontsize=8, frameon=False)
    ax = axes[1]
    k = 10
    ranks = np.arange(1, k + 1)
    d = np.sort(np.random.default_rng(0).uniform(0.2, 1.0, k))[None, :]
    m = np.ones_like(d, dtype=bool)
    for colour, name in zip(PALETTE, ["uniform", "inverse_distance", "inverse_squared",
                                      "dudani", "optimal"]):
        w = VOTE_WEIGHTING.get(name)(d, m, np.array([1.0]), 2)[0]
        ax.plot(ranks, w / w.sum(), marker="o", ms=3, label=name, color=colour, lw=1.4)
    ax.set_xlabel("rank of the neighbour (k = 10, 2 features)")
    ax.set_ylabel("share of the vote")
    ax.set_title("Distance- and rank-based weightings")
    ax.legend(fontsize=8, frameon=False)
    fig.tight_layout()
    save(fig, "vote_weights.png")


def fig_unit_balls():
    fig, axes = plt.subplots(1, 4, figsize=(8, 2.3))
    from scipy.spatial.distance import cdist

    xx, yy = np.meshgrid(np.linspace(-1.6, 1.6, 300), np.linspace(-1.6, 1.6, 300))
    grid = np.c_[xx.ravel(), yy.ravel()]
    for ax, (title, metric, kw) in zip(axes, [
        ("manhattan (p=1)", "cityblock", {}),
        ("euclidean (p=2)", "euclidean", {}),
        ("minkowski p=4", "minkowski", {"p": 4}),
        ("chebyshev (p=inf)", "chebyshev", {}),
    ]):
        D = cdist(grid, np.zeros((1, 2)), metric=metric, **kw).reshape(xx.shape)
        ax.contourf(xx, yy, D <= 1, levels=[0.5, 1.5], colors=[PALETTE[4]], alpha=0.5)
        ax.contour(xx, yy, D, levels=[1.0], colors=[PALETTE[0]], linewidths=1.5)
        ax.set_aspect("equal")
        ax.set_title(title)
        ax.set_xticks([-1, 0, 1])
        ax.set_yticks([-1, 0, 1])
    fig.suptitle("Points at distance <= 1 from the origin", y=1.02)
    save(fig, "unit_balls.png")


def fig_prototypes():
    X, y = moons(n=300, noise=0.35, seed=1)
    configs = [
        ("all rows (1-NN)", dict(n_neighbors=1)),
        ("ENN (k=3)", dict(n_neighbors=1, prototype_selection="enn")),
        ("CNN", dict(n_neighbors=1, prototype_selection="cnn")),
        ("AllKNN (k<=5)", dict(n_neighbors=1, prototype_selection="allknn",
                               editing_neighbors=5)),
        ("cluster centres (5/class)", dict(n_neighbors=1,
                                           prototype_generation="cluster_centres")),
        ("LVQ1 (5/class)", dict(n_neighbors=1, prototype_generation="lvq1")),
    ]
    fig, axes = plt.subplots(2, 3, figsize=(8, 5.4))
    for ax, (title, params) in zip(axes.ravel(), configs):
        clf = WhiBoKNNClassifier(random_state=0, **params).fit(X, y)
        boundary(ax, clf, X, y, title, show_prototypes=True)
    fig.tight_layout()
    save(fig, "prototypes.png")


def fig_neighbourhoods():
    rng = np.random.default_rng(3)
    dense = rng.normal([0, 0], 0.35, (60, 2))
    sparse = rng.uniform([1.5, -2.0], [4.0, 2.0], (14, 2))
    R = np.vstack([dense, sparse])
    queries = np.array([[0.2, 0.1], [2.8, 0.3]])
    fig, axes = plt.subplots(1, 2, figsize=(8, 3.2))
    for ax, mode in zip(axes, ["k", "radius"]):
        ax.scatter(R[:, 0], R[:, 1], s=10, color="0.6")
        for q, colour in zip(queries, [PALETTE[0], PALETTE[5]]):
            d = np.linalg.norm(R - q, axis=1)
            if mode == "k":
                sel = np.argsort(d)[:7]
                reach = d[sel].max()
            else:
                reach = 0.8
                sel = np.flatnonzero(d <= reach)
                if len(sel) == 0:
                    sel = np.argsort(d)[:7]
                    reach = d[sel].max()
            ax.add_patch(plt.Circle(q, reach, fill=False, color=colour, lw=1.2, ls="--"))
            ax.scatter(R[sel, 0], R[sel, 1], s=18, color=colour)
            ax.scatter(*q, marker="*", s=140, color=colour, edgecolor="k", zorder=5)
            ax.annotate(f"{len(sel)} voters", q, xytext=(5, 8), textcoords="offset points",
                        fontsize=8)
        ax.set_aspect("equal")
        ax.set_xlim(-1.5, 4.5)
        ax.set_ylim(-2.4, 2.4)
        ax.set_title("k = 7 neighbourhood" if mode == "k"
                     else "radius = 0.8 (fallback: 7 nearest)")
    fig.tight_layout()
    save(fig, "neighbourhoods.png")


def fig_normalization():
    X, y = make_classification(n_samples=300, n_features=2, n_informative=2, n_redundant=0,
                               n_clusters_per_class=1, class_sep=1.2, random_state=4)
    # Only feature 1 separates the classes well; feature 2 is noisier but measured in a
    # unit 1000 times smaller, so it dominates the raw Euclidean distance.
    X = np.c_[X[:, 0], X[:, 1] * 1000.0]
    fig, axes = plt.subplots(1, 2, figsize=(8, 3.0))
    for ax, norm in zip(axes, ["none", "z"]):
        clf = WhiBoKNNClassifier(normalization=norm).fit(X, y)
        acc = cross_val_score(WhiBoKNNClassifier(normalization=norm), X, y, cv=5).mean()
        x0, x1 = X[:, 0].min() - 0.5, X[:, 0].max() + 0.5
        y0, y1 = X[:, 1].min() - 500, X[:, 1].max() + 500
        xx, yy = np.meshgrid(np.linspace(x0, x1, 250), np.linspace(y0, y1, 250))
        Z = clf.predict(np.c_[xx.ravel(), yy.ravel()]).reshape(xx.shape)
        ax.contourf(xx, yy, Z, cmap=REGIONS)
        ax.scatter(X[:, 0], X[:, 1], c=y, cmap=POINTS, s=10, edgecolor="k", linewidth=0.3)
        ax.set_title(f'normalization="{norm}"  (5-fold CV acc. {acc:.2f})')
        ax.set_xlabel("feature 1 (unit scale)")
        ax.set_ylabel("feature 2 (x 1000)")
        ax.grid(False)
    fig.tight_layout()
    save(fig, "normalization.png")


if __name__ == "__main__":
    fig_k_boundaries()
    fig_vote_weights()
    fig_unit_balls()
    fig_prototypes()
    fig_neighbourhoods()
    fig_normalization()
