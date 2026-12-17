"""Figures of the hierarchical, density-based, consensus and explainable clustering guides.

Run from the project root::

    PYTHONPATH=src MPLBACKEND=Agg python docs/figures/make_clustering_families_figures.py

The PNGs are written to docs/_static/figures/clustering/. Everything is seeded, so the
figures are reproducible.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.cluster.hierarchy import dendrogram
from sklearn.datasets import make_blobs, make_moons
from sklearn.metrics import adjusted_rand_score

from pywhibo import (
    WhiBoClusterExplainer,
    WhiBoClustering,
    WhiBoConsensusClustering,
    WhiBoDensityClustering,
    WhiBoHierarchicalClustering,
)

OUT = Path(__file__).resolve().parent.parent / "_static" / "figures" / "clustering"
OUT.mkdir(parents=True, exist_ok=True)

# Okabe-Ito colour-blind-friendly palette.
PALETTE = ["#0072B2", "#E69F00", "#009E73", "#CC79A7", "#56B4E9", "#D55E00", "#F0E442",
           "#000000"]
GREY = "#bbbbbb"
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


def colours(labels):
    labels = np.asarray(labels)
    return [GREY if c < 0 else PALETTE[c % 7] for c in labels]


def scatter(ax, X, labels, title):
    ax.scatter(*X.T, s=8, c=colours(labels), edgecolor="none")
    ax.set_title(title)
    ax.set_xticks([])
    ax.set_yticks([])


def mixed_data():
    """Two moons plus a compact blob of different density."""
    Xm, ym = make_moons(300, noise=0.05, random_state=0)
    Xb, _ = make_blobs(100, centers=[[2.6, 1.6]], cluster_std=0.12, random_state=1)
    return np.vstack([Xm, Xb]), np.r_[ym, np.full(100, 2)]


def linkages():
    X, y = mixed_data()
    names = ["single", "complete", "average", "ward"]
    fig, axes = plt.subplots(1, 4, figsize=(11, 2.8))
    for ax, name in zip(axes, names):
        model = WhiBoHierarchicalClustering(3, linkage=name).fit(X)
        scatter(ax, X, model.labels_,
                f"{name}: ARI {adjusted_rand_score(y, model.labels_):.2f}")
    save(fig, "linkages.png")


def dendrogram_cuts():
    X, _ = make_blobs(60, centers=[[0, 0], [6, 0], [3, 5]], cluster_std=0.8, random_state=3)
    model = WhiBoHierarchicalClustering(linkage="ward", cut="largest_gap").fit(X)
    Z = model.linkage_matrix_
    heights = Z[:, 2]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.2), gridspec_kw={"width_ratios": [2, 1]})
    ax = axes[0]
    dendrogram(Z, ax=ax, no_labels=True, color_threshold=0, above_threshold_color="#555555")
    n = len(X)
    k = model.n_clusters_
    cut = 0.5 * (heights[n - k - 1] + heights[n - k])
    ax.axhline(cut, color=PALETTE[5], ls="--", lw=1.2)
    mojena = heights.mean() + 1.25 * heights.std(ddof=1)
    ax.axhline(mojena, color=PALETTE[0], ls=":", lw=1.2)
    ax.text(n * 10 - 5, cut, " largest gap", color=PALETTE[5], va="bottom", ha="right",
            fontsize=8)
    ax.text(n * 10 - 5, mojena, " Mojena (c = 1.25)", color=PALETTE[0], va="bottom",
            ha="right", fontsize=8)
    ax.set_ylabel("merge height (Ward)")
    ax.set_title("dendrogram and two cuts")
    ax.grid(False)
    scatter(axes[1], X, model.labels_, f"cut: {k} clusters")
    save(fig, "dendrogram_cuts.png")


def uneven_data():
    X, y = make_blobs(500, centers=[[0, 0], [6, 0], [3, 5]], cluster_std=[0.4, 1.2, 0.7],
                      random_state=2)
    noise = np.random.RandomState(0).uniform(-3, 9, (40, 2))
    return np.vstack([X, noise]), np.r_[y, np.full(40, -1)]


def density():
    X, y = uneven_data()
    configs = [("DBSCAN, eps=0.4", WhiBoDensityClustering.from_preset("dbscan", eps=0.4)),
               ("DBSCAN, eps=0.8", WhiBoDensityClustering.from_preset("dbscan", eps=0.8)),
               ("HDBSCAN (eom)", WhiBoDensityClustering.from_preset("hdbscan",
                                                                    min_cluster_size=15)),
               ("SNN, 10 neighbours", WhiBoDensityClustering.from_preset("snn"))]
    fig, axes = plt.subplots(1, 4, figsize=(11, 2.9))
    inliers = y >= 0
    for ax, (title, model) in zip(axes, configs):
        model.fit(X)
        ari = adjusted_rand_score(y[inliers], model.labels_[inliers])
        scatter(ax, X, model.labels_, f"{title}\n{model.n_clusters_} clusters, ARI {ari:.2f}")
    save(fig, "density.png")


def consensus():
    """Split-and-merge evidence accumulation on two moons."""
    X, y = make_moons(300, noise=0.06, random_state=0)
    kmeans = WhiBoClustering(2, random_state=0).fit(X)
    member = WhiBoClustering(20, random_state=1).fit(X)
    model = WhiBoConsensusClustering(n_clusters=2, k_range=(10, 30), sampling="none",
                                     linkage="single", random_state=0).fit(X)
    fig, axes = plt.subplots(1, 4, figsize=(11.5, 2.9),
                             gridspec_kw={"width_ratios": [1, 1, 1, 1]})
    scatter(axes[0], X, kmeans.labels_,
            f"k-means, k=2: ARI {adjusted_rand_score(y, kmeans.labels_):.2f}")
    axes[1].scatter(*X.T, s=8, c=[PALETTE[c % 7] for c in member.labels_], edgecolor="none")
    axes[1].set_title("one member: k-means, k=20")
    axes[1].set_xticks([])
    axes[1].set_yticks([])
    order = np.lexsort((X[:, 0], model.labels_))
    axes[2].imshow(model.coassociation_[np.ix_(order, order)], cmap="Greys", vmin=0, vmax=1,
                   interpolation="nearest")
    axes[2].set_title("co-association (20 members)")
    axes[2].set_xticks([])
    axes[2].set_yticks([])
    axes[2].grid(False)
    scatter(axes[3], X, model.labels_,
            f"EAC, single linkage: ARI {adjusted_rand_score(y, model.labels_):.2f}")
    save(fig, "consensus.png")


def explanations():
    """k-means regions against the boxes of IMM and ExKMC threshold trees."""
    X, _ = make_blobs(600, centers=5, cluster_std=1.3, random_state=4)
    kmeans = WhiBoClustering(5, random_state=0).fit(X)
    pad = 1.0
    xx, yy = np.meshgrid(np.linspace(X[:, 0].min() - pad, X[:, 0].max() + pad, 400),
                         np.linspace(X[:, 1].min() - pad, X[:, 1].max() + pad, 400))
    grid = np.c_[xx.ravel(), yy.ravel()]
    configs = [("k-means (Voronoi regions)", None),
               ("IMM: 5 leaves", WhiBoClusterExplainer(kmeans, prefit=True)),
               ("ExKMC: up to 10 leaves",
                WhiBoClusterExplainer(kmeans, method="exkmc", max_leaves=10, prefit=True))]
    fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.2), sharex=True, sharey=True)
    for ax, (title, explainer) in zip(axes, configs):
        if explainer is None:
            regions, labels = kmeans.predict(grid), kmeans.labels_
        else:
            explainer.fit(X)
            regions, labels = explainer.predict(grid), explainer.labels_
            title += (f"\nagreement {explainer.agreement_:.3f}, "
                      f"price {explainer.price_:.3f}")
        ax.contourf(xx, yy, regions.reshape(xx.shape), levels=np.arange(-0.5, 5.5),
                    colors=[PALETTE[c] for c in range(5)], alpha=0.18)
        ax.scatter(*X.T, s=6, c=colours(labels), edgecolor="none")
        ax.set_title(title)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.grid(False)
    save(fig, "explanations.png")


if __name__ == "__main__":
    linkages()
    dendrogram_cuts()
    density()
    consensus()
    explanations()
