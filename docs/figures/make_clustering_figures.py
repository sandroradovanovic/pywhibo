"""Figures of the clustering user guide (docs/user_guide/clustering.rst).

Run from the project root::

    PYTHONPATH=src MPLBACKEND=Agg python docs/figures/make_clustering_figures.py

The PNGs are written to docs/_static/figures/clustering/. Everything is seeded, so
the figures are reproducible. Data sets are small (at most 2000 objects).
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
from sklearn.datasets import make_blobs, make_circles, make_moons
from sklearn.metrics import adjusted_rand_score

from pywhibo import WhiBoClustering
from pywhibo.cluster import INITIALIZATION, UPDATE
from pywhibo.cluster._components import ScipyMetric, pairwise

OUT = Path(__file__).resolve().parent.parent / "_static" / "figures" / "clustering"
OUT.mkdir(parents=True, exist_ok=True)

# Okabe-Ito colour-blind-friendly palette.
PALETTE = ["#0072B2", "#E69F00", "#009E73", "#CC79A7", "#56B4E9", "#D55E00", "#F0E442",
           "#000000"]
plt.rcParams.update({
    "figure.dpi": 120, "savefig.dpi": 120, "font.size": 10, "axes.titlesize": 10,
    "axes.grid": True, "grid.alpha": 0.3, "grid.linestyle": "-", "axes.axisbelow": True,
    "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
})
GREY = "#bbbbbb"


def save(fig, name):
    fig.tight_layout()
    fig.savefig(OUT / name, bbox_inches="tight")
    plt.close(fig)
    print("wrote", OUT / name)


def colours(labels):
    labels = np.asarray(labels)
    return [GREY if c < 0 else PALETTE[c % 7] for c in labels]


def blobs(n=400, seed=2):
    X, y = make_blobs(n_samples=[n // 2, n // 4, n // 8, n // 8],
                      centers=[[0, 0], [5, 4], [5, -1], [-1, 6]],
                      cluster_std=[1.4, 0.8, 0.6, 0.6], random_state=seed)
    return X, y


def tidy(ax):
    ax.set_xticks([])
    ax.set_yticks([])
    ax.grid(False)


# ---------------------------------------------------------------------------
# Flow chart of the generic clustering algorithm
# ---------------------------------------------------------------------------


def _box(ax, x, y, w, h, text, colour, fontsize=8.5):
    ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle="round,pad=0.02",
                                fc=colour, ec="0.3", lw=0.8))
    ax.text(x, y, text, ha="center", va="center", fontsize=fontsize)


def _arrow(ax, a, b, text=None, offset=(0.01, 0.0)):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=10, lw=0.9,
                                 color="0.25"))
    if text:
        ax.text((a[0] + b[0]) / 2 + offset[0], (a[1] + b[1]) / 2 + offset[1], text,
                fontsize=7.5, color="0.25")


def flow_chart():
    fig, ax = plt.subplots(figsize=(7.8, 5.6))
    ax.set_xlim(0, 1)
    ax.set_ylim(-0.02, 1)
    ax.axis("off")
    prep, part, div, post = "#e8f1f8", "#e6f2ea", "#fbeedd", "#f3e6f0"
    h = 0.075
    _box(ax, 0.30, 0.94, 0.56, h, "normalize numerical features  [normalization]\n"
                                  "fit the distance  [distance, categorical_distance]", prep)
    _box(ax, 0.30, 0.81, 0.56, h, "place n_clusters representatives  [initialization]", part)
    _box(ax, 0.30, 0.66, 0.56, 0.1, "refine until stable:\nassign objects  [assignment]\n"
                                   "update representatives  [update, empty_cluster]", part)
    _box(ax, 0.30, 0.47, 0.56, 0.1, "divide (only if max_clusters > n_clusters):\n"
                                   "order clusters  [cluster_selection], split one in two\n"
                                   "(initialization + refinement)  [refinement]", div)
    _box(ax, 0.30, 0.31, 0.56, h, "keep the split?  [split_decision, evaluation]", div)
    _box(ax, 0.30, 0.17, 0.56, h, "merge close representatives  [merge, evaluation]", post)
    _box(ax, 0.30, 0.04, 0.56, h, "final assignment; best of n_init runs  [evaluation]", post)
    _arrow(ax, (0.30, 0.94 - h / 2), (0.30, 0.81 + h / 2))
    _arrow(ax, (0.30, 0.81 - h / 2), (0.30, 0.66 + 0.05))
    _arrow(ax, (0.30, 0.66 - 0.05), (0.30, 0.47 + 0.05))
    _arrow(ax, (0.30, 0.47 - 0.05), (0.30, 0.31 + h / 2))
    _arrow(ax, (0.30, 0.31 - h / 2), (0.30, 0.17 + h / 2), "no / max_clusters reached")
    _arrow(ax, (0.30, 0.17 - h / 2), (0.30, 0.04 + h / 2))
    # loop: accepted split -> divide again
    ax.plot([0.58, 0.64, 0.64], [0.31, 0.31, 0.47], color="0.25", lw=0.9)
    _arrow(ax, (0.64, 0.47), (0.58, 0.47))
    ax.text(0.65, 0.39, "yes: accept,\ndivide again", fontsize=7.5, color="0.25")
    notes = [
        (0.81, "k-means++, Forgy, KKZ, PCA,\nX-/G-means bisection, Ward, ..."),
        (0.66, "hard, fuzzy, trimmed, balanced;\nmean, median, medoid, online, ..."),
        (0.31, "global evaluation, X-means BIC,\nG-means Anderson-Darling test"),
        (0.17, "optional (merge=None skips it)"),
    ]
    for y, text in notes:
        ax.text(0.78, y, text, fontsize=7.5, color="0.3", va="center")
    save(fig, "gc_flow.png")


# ---------------------------------------------------------------------------
# Initializations
# ---------------------------------------------------------------------------


def initializations():
    X, _ = make_blobs(n_samples=[150, 150, 60, 60, 60, 60, 30, 30],
                      centers=[[0, 0], [6, 0], [0, 6], [6, 6], [12, 0], [12, 6], [3, 12],
                               [9, 12]], cluster_std=1.0, random_state=1)
    names = ["random", "forgy", "kmeans++", "kkz", "quantile", "ccia", "pca", "gmeans", "ward"]
    fig, axes = plt.subplots(3, 3, figsize=(7.6, 7.0), sharex=True, sharey=True)
    for ax, name in zip(axes.ravel(), names):
        centers = INITIALIZATION.get(name)(X, 8, np.random.default_rng(0), "euclidean")
        model = WhiBoClustering(n_clusters=8, initialization=lambda *_, c=centers: c,
                                n_init=1).fit(X)
        ax.scatter(*X.T, s=6, c=colours(model.labels_), alpha=0.45, edgecolor="none")
        ax.scatter(*centers.T, s=90, marker="X", c="k", edgecolor="white", linewidth=0.8,
                   label="initial")
        ax.scatter(*model.cluster_centers_.T, s=60, marker="o", facecolor="none",
                   edgecolor=PALETTE[5], linewidth=1.6, label="after refinement")
        ax.set_title(f"{name}: inertia {model.inertia_:.0f}")
        tidy(ax)
    axes[0, 0].legend(loc="upper right", fontsize=7.5, handletextpad=0.1, framealpha=0.9,
                      frameon=True)
    fig.suptitle("Eight clusters of unequal size; one run of each initialization, then refinement",
                 fontsize=9.5)
    save(fig, "initializations.png")


# ---------------------------------------------------------------------------
# Distances: regions of three fixed representatives
# ---------------------------------------------------------------------------


def distances():
    rng = np.random.default_rng(0)
    data = rng.multivariate_normal([0, 0], [[3.0, 2.4], [2.4, 3.0]], size=500)
    centers = np.array([[-2.0, 0.5], [1.5, 2.5], [1.0, -1.5]])
    lo, hi = -5, 5
    xx, yy = np.meshgrid(np.linspace(lo, hi, 300), np.linspace(lo, hi, 300))
    grid = np.c_[xx.ravel(), yy.ravel()]
    VI = np.linalg.inv(np.cov(data, rowvar=False))
    metrics = [
        ("euclidean", "euclidean"),
        ("manhattan", "cityblock"),
        ("chebyshev", "chebyshev"),
        ("cosine", "cosine"),
        ("mahalanobis (fitted\non correlated data)", ScipyMetric("mahalanobis", VI=VI)),
    ]
    from matplotlib.colors import ListedColormap

    cmap = ListedColormap(["#cfe3f1", "#f8e3bf", "#d2ece2"])
    fig, axes = plt.subplots(1, 5, figsize=(8, 2.2), sharey=True)
    for ax, (title, metric) in zip(axes, metrics):
        z = np.argmin(pairwise(grid, centers, metric), axis=1).reshape(xx.shape)
        ax.contourf(xx, yy, z, levels=[-0.5, 0.5, 1.5, 2.5], cmap=cmap)
        ax.contour(xx, yy, z, levels=[0.5, 1.5], colors="0.35", linewidths=0.7)
        if title.startswith("mahalanobis"):
            ax.scatter(*data[::4].T, s=3, c="0.4", alpha=0.5)
        ax.scatter(*centers.T, c=PALETTE[:3], s=50, edgecolor="k", zorder=3)
        ax.set_title(title, fontsize=8.5)
        ax.set_aspect("equal")
        tidy(ax)
    save(fig, "distances.png")


# ---------------------------------------------------------------------------
# Update rules with outliers
# ---------------------------------------------------------------------------


def updates_with_outliers():
    rng = np.random.default_rng(3)
    members = np.vstack([rng.normal([0, 0], 1.0, size=(60, 2)),
                         rng.normal([9, 7], 0.6, size=(6, 2))])
    names = [("mean", "o", PALETTE[7]), ("median", "s", PALETTE[0]),
             ("medoid", "D", PALETTE[2]), ("trimmed_mean", "^", PALETTE[1]),
             ("geometric_median", "P", PALETTE[3]), ("midrange", "v", PALETTE[5]),
             ("trimean", "h", PALETTE[4])]
    fig, (ax, zoom) = plt.subplots(1, 2, figsize=(8, 3.6), width_ratios=[1.6, 1])
    for axis in (ax, zoom):
        axis.scatter(*members.T, s=10, c=GREY, label="members (6 outliers top right)")
        for name, marker, colour in names:
            point = UPDATE.get(name)(members, "euclidean")
            axis.scatter(*point, s=90, marker=marker, color=colour, edgecolor="k",
                         linewidth=0.6, label=name, zorder=3)
    ax.set_title("One cluster with 6 outliers")
    ax.set_aspect("equal")
    ax.set_ylim(-3.5, 10)
    zoom.set_xlim(-0.6, 1.1)
    zoom.set_ylim(-0.5, 0.9)
    zoom.set_title("Zoom on the bulk of the members")
    zoom.legend(fontsize=7.5, loc="upper left", bbox_to_anchor=(1.02, 1.0))
    save(fig, "updates.png")


# ---------------------------------------------------------------------------
# Assignments
# ---------------------------------------------------------------------------


def assignments():
    X, _ = blobs(n=400, seed=5)
    rng = np.random.default_rng(1)
    X = np.vstack([X, rng.uniform([-6, -6], [10, 11], size=(20, 2))])
    configs = [
        ("hard", dict(assignment="hard")),
        ("fuzzy (fuzzifier=2)", dict(assignment="fuzzy")),
        ("trimmed (trim_fraction=0.05)", dict(assignment="trimmed")),
        ("balanced", dict(assignment="balanced")),
    ]
    fig, axes = plt.subplots(1, 4, figsize=(8, 2.6), sharex=True, sharey=True)
    for ax, (title, kw) in zip(axes, configs):
        model = WhiBoClustering(n_clusters=4, random_state=0, **kw).fit(X)
        if "membership_" in model.__dict__:
            alpha = model.membership_.max(axis=1)
            ax.scatter(*X.T, s=8, c=colours(model.labels_), alpha=None, edgecolor="none")
            ax.scatter(*X.T, s=8, c="white", alpha=1 - alpha, edgecolor="none")
        else:
            lab = model.labels_
            ax.scatter(*X[lab >= 0].T, s=8, c=colours(lab[lab >= 0]), edgecolor="none")
            if (lab < 0).any():
                ax.scatter(*X[lab < 0].T, s=18, c="k", marker="x", linewidth=0.8,
                           label="label -1")
                ax.legend(fontsize=7.5, loc="lower right", handletextpad=0.1)
        ax.scatter(*model.cluster_centers_.T, s=60, marker="X", c="k", edgecolor="white")
        sizes = np.bincount(model.labels_[model.labels_ >= 0])
        ax.set_title(f"{title}\nsizes {', '.join(map(str, sizes))}", fontsize=8.5)
        tidy(ax)
    save(fig, "assignments.png")


def noise_cluster():
    X, _ = make_blobs(n_samples=300, centers=[[0, 0], [7, 1], [3, 7]], cluster_std=1.0,
                      random_state=4)
    rng = np.random.default_rng(3)
    angles = rng.uniform(0, 2 * np.pi, 12)
    radii = rng.uniform(14, 22, 12)
    outliers = np.c_[3.3 + radii * np.cos(angles), 2.7 + radii * np.sin(angles)]
    X = np.vstack([X, outliers])
    is_outlier = np.r_[np.zeros(300, bool), np.ones(12, bool)]
    configs = [
        ("hard", dict(assignment="hard")),
        ("trimmed (trim_fraction=0.05)", dict(assignment="trimmed")),
        ("noise_cluster (noise_factor=3)", dict(assignment="noise_cluster")),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(8, 2.9), sharex=True, sharey=True)
    for ax, (title, kw) in zip(axes, configs):
        model = WhiBoClustering(n_clusters=3, initialization="forgy", n_init=10,
                                random_state=0, **kw).fit(X)
        lab = model.labels_
        ax.scatter(*X[lab >= 0].T, s=7, c=colours(lab[lab >= 0]), edgecolor="none")
        if (lab < 0).any():
            ax.scatter(*X[lab < 0].T, s=18, c="k", marker="x", linewidth=0.8, label="label -1")
            ax.legend(fontsize=7.5, loc="lower right", handletextpad=0.1)
        ax.scatter(*model.cluster_centers_.T, s=60, marker="X", c="k", edgecolor="white")
        if "noise_distance_" in model.__dict__:
            for c in model.cluster_centers_:
                ax.add_patch(plt.Circle(c, model.noise_distance_, fill=False, ls="--", lw=0.8,
                                        color="k"))
        flagged = lab < 0
        caught = int((flagged & is_outlier).sum())
        ax.set_title(f"{title}\n-1: {int(flagged.sum())} objects, {caught} of the 12 outliers",
                     fontsize=8.5)
        ax.set_aspect("equal")
        tidy(ax)
    save(fig, "noise_cluster.png")


# ---------------------------------------------------------------------------
# Divisive phase: number of clusters found
# ---------------------------------------------------------------------------


def divisive():
    X, y = make_blobs(n_samples=600, centers=6, cluster_std=1.0, center_box=(-10, 10),
                      random_state=7)
    configs = [
        ("global + bic", dict(evaluation="bic")),
        ("global + aic", dict(evaluation="aic")),
        ("global + silhouette", dict(evaluation="silhouette")),
        ("global + calinski_harabasz", dict(evaluation="calinski_harabasz")),
        ("global + gap", dict(evaluation="gap")),
        ("xmeans_bic", dict(split_decision="xmeans_bic", initialization="xmeans")),
        ("gmeans", dict(split_decision="gmeans", initialization="gmeans")),
    ]
    fig = plt.figure(figsize=(8, 3.4))
    ax1 = fig.add_subplot(1, 3, 1)
    ax2 = fig.add_subplot(1, 3, (2, 3))
    found, aris = [], []
    for k, (label, kw) in enumerate(configs):
        kw.setdefault("initialization", "pca")
        model = WhiBoClustering(n_clusters=2, max_clusters=12, random_state=0, **kw).fit(X)
        found.append(model.n_clusters_)
        aris.append(adjusted_rand_score(y, model.labels_))
        if label == "gmeans":
            ax1.scatter(*X.T, s=5, c=colours(model.labels_), edgecolor="none")
            ax1.scatter(*model.cluster_centers_.T, s=50, marker="X", c="k", edgecolor="white")
            ax1.set_title(f"gmeans: {model.n_clusters_} clusters")
            tidy(ax1)
    pos = np.arange(len(configs))
    ax2.bar(pos, found, color=[PALETTE[0]] * 5 + [PALETTE[1], PALETTE[2]])
    ax2.axhline(6, color=PALETTE[5], ls="--", lw=1.2, label="true number (6)")
    for p, f, a in zip(pos, found, aris):
        ax2.text(p, f + 0.15, f"ARI {a:.2f}", ha="center", fontsize=7.5)
    ax2.set_xticks(pos, [c[0] for c in configs], rotation=30, ha="right", fontsize=8)
    ax2.set_ylabel("clusters found (n_clusters=2,\nmax_clusters=12)")
    ax2.set_ylim(0, max(found) + 1.5)
    ax2.legend(fontsize=8, loc="upper left")
    ax2.set_title("Split decision and evaluation decide when division stops")
    save(fig, "divisive.png")


# ---------------------------------------------------------------------------
# Merge
# ---------------------------------------------------------------------------


def merging():
    X, _ = make_blobs(n_samples=600, centers=6, cluster_std=1.0, center_box=(-10, 10),
                      random_state=7)
    configs = [
        ("no merge (n_clusters=12)", dict()),
        ("merge='closest', evaluation='bic'", dict(merge="closest", evaluation="bic")),
        ("merge='closest', evaluation='silhouette'", dict(merge="closest",
                                                          evaluation="silhouette")),
        ("merge='threshold', merge_threshold=2", dict(merge="threshold", merge_threshold=2.0)),
    ]
    fig, axes = plt.subplots(1, 4, figsize=(8, 2.5), sharex=True, sharey=True)
    for ax, (title, kw) in zip(axes, configs):
        model = WhiBoClustering(n_clusters=12, random_state=0, **kw).fit(X)
        ax.scatter(*X.T, s=6, c=colours(model.labels_), edgecolor="none")
        ax.scatter(*model.cluster_centers_.T, s=50, marker="X", c="k", edgecolor="white")
        ax.set_title(f"{title.replace(', ', ',\n')}\n{model.n_clusters_} clusters", fontsize=8)
        tidy(ax)
    save(fig, "merge.png")


# ---------------------------------------------------------------------------
# Normalization
# ---------------------------------------------------------------------------


def normalization():
    rng = np.random.default_rng(4)
    a = np.c_[rng.normal(0, 1, 150), rng.normal(0, 40, 150)]
    b = np.c_[rng.normal(4, 1, 150), rng.normal(0, 40, 150)]
    X = np.vstack([a, b])
    y = np.repeat([0, 1], 150)
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.0), sharey=True)
    for ax, norm in zip(axes, [None, "z"]):
        model = WhiBoClustering(n_clusters=2, normalization=norm, random_state=0).fit(X)
        ax.scatter(*X.T, s=8, c=colours(model.labels_), edgecolor="none")
        ari = adjusted_rand_score(y, model.labels_)
        ax.set_title(f"normalization={norm!r}: ARI {ari:.2f}")
        ax.set_xlabel("$x_1$ (sd 1, two groups)")
    axes[0].set_ylabel("$x_2$ (sd 40, noise)")
    save(fig, "normalization.png")


def feature_weighting():
    """Three clusters in two features hidden among four wide noise features."""
    rng = np.random.RandomState(0)
    Xi, y = make_blobs(600, centers=3, n_features=2, random_state=1)
    X = np.hstack([Xi, rng.normal(0, 8, (600, 4))])
    configs = [("none", {}), ("wkmeans", {"feature_weighting": "wkmeans"}),
               ("ewkm", {"feature_weighting": "ewkm"}),
               ("minkowski_weighted", {"feature_weighting": "minkowski_weighted",
                                       "update": "lp_center"})]
    fig, axes = plt.subplots(1, 4, figsize=(11, 2.9), sharey=True)
    names = ["$x_1$", "$x_2$"] + [f"$n_{j}$" for j in range(1, 5)]
    for ax, (title, params) in zip(axes, configs):
        model = WhiBoClustering(3, normalization="z", n_init=5, random_state=0, **params).fit(X)
        ari = adjusted_rand_score(y, model.labels_)
        W = getattr(model, "feature_weights_", np.full((3, 6), 1 / 6))
        width = 0.27
        for k in range(3):
            ax.bar(np.arange(6) + (k - 1) * width, W[k], width, color=PALETTE[k],
                   label=f"cluster {k}")
        ax.set_xticks(range(6), names)
        ax.set_title(f"{title}: ARI {ari:.2f}")
    axes[0].set_ylabel("feature weight")
    axes[0].legend(fontsize=7.5, loc="upper right")
    save(fig, "feature_weighting.png")


def _ellipse(ax, mean, cov, colour):
    vals, vecs = np.linalg.eigh(cov)
    t = np.linspace(0, 2 * np.pi, 100)
    pts = (vecs @ (2 * np.sqrt(vals)[:, None] * np.vstack([np.cos(t), np.sin(t)]))).T + mean
    ax.plot(*pts.T, color=colour, lw=1.4)


def cluster_shapes():
    """Elongated clusters: k-means against Gaussian cluster shapes."""
    Xb, y = make_blobs(600, centers=3, random_state=170)
    X = Xb @ np.array([[0.6, -0.6], [-0.4, 0.8]])
    configs = [("k-means", {}),
               ("full, hard (CEM)", {"cluster_shape": "full"}),
               ("full, gaussian (EM)", {"assignment": "gaussian", "cluster_shape": "full"}),
               ("Gustafson-Kessel, fuzzy", {"cluster_shape": "gustafson_kessel",
                                            "assignment": "fuzzy"})]
    fig, axes = plt.subplots(1, 4, figsize=(11, 3.0), sharex=True, sharey=True)
    for ax, (title, params) in zip(axes, configs):
        model = WhiBoClustering(3, n_init=5, random_state=0, **params).fit(X)
        if hasattr(model, "membership_"):
            alpha = model.membership_.max(axis=1)
            ax.scatter(*X.T, s=8, c=colours(model.labels_), alpha=np.clip(alpha, 0.15, 1),
                       edgecolor="none")
        else:
            ax.scatter(*X.T, s=8, c=colours(model.labels_), edgecolor="none")
        cov = getattr(model, "covariances_", None)
        if cov is not None:
            for k, c in enumerate(model.cluster_centers_):
                _ellipse(ax, c, cov[k] if np.ndim(cov) == 3 else cov, "#333333")
        ax.scatter(*model.cluster_centers_.T, marker="X", s=60, c="black")
        ax.set_title(f"{title}: ARI {adjusted_rand_score(y, model.labels_):.2f}")
    save(fig, "cluster_shapes.png")


def constraints():
    """Pairwise constraints choose between two equally plausible groupings."""
    X, blob = make_blobs(400, centers=[[-3, 2], [3, 2], [-3, -2], [3, -2]], cluster_std=0.6,
                         random_state=0)
    y = (blob >= 2).astype(int)
    rng = np.random.RandomState(0)
    pairs = rng.choice(400, (100, 2))
    pairs = pairs[pairs[:, 0] != pairs[:, 1]]
    same = y[pairs[:, 0]] == y[pairs[:, 1]]
    ml, cl = pairs[same], pairs[~same]
    partial = np.full(400, -1)
    for b in range(4):
        idx = rng.choice(np.flatnonzero(blob == b), 5, replace=False)
        partial[idx] = y[idx]
    configs = [("k-means", {}, {}),
               ("cop: 100 pairs", {"constraints": "cop"}, {"must_link": ml, "cannot_link": cl}),
               ("seeded: 20 labels", {"constraints": "seeded"}, {"y": partial})]
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.0), sharex=True, sharey=True)
    for ax, (title, params, kwargs) in zip(axes, configs):
        model = WhiBoClustering(2, random_state=0, **params).fit(X, **kwargs)
        ax.scatter(*X.T, s=8, c=colours(model.labels_), edgecolor="none")
        if "must_link" in kwargs:
            for a, b in ml[:25]:
                ax.plot(*X[[a, b]].T, color=PALETTE[2], lw=0.6, alpha=0.7)
            for a, b in cl[:25]:
                ax.plot(*X[[a, b]].T, color=PALETTE[5], lw=0.6, ls="--", alpha=0.7)
        if "y" in kwargs:
            lab = partial >= 0
            ax.scatter(*X[lab].T, s=40, facecolor="none", edgecolor="black", lw=1.0)
        ax.set_title(f"{title}: ARI {adjusted_rand_score(y, model.labels_):.2f}")
    save(fig, "constraints.png")


def representations():
    """Non-convex clusters: k-means, kernel k-means and spectral clustering."""
    data = [("moons", make_moons(400, noise=0.06, random_state=0), 5.0),
            ("circles", make_circles(400, factor=0.4, noise=0.05, random_state=0), 5.0)]
    fig, axes = plt.subplots(2, 3, figsize=(9.5, 5.6))
    for row, (name, (X, y), gamma) in zip(axes, data):
        configs = [("k-means", {}),
                   (f"kernel (rbf, gamma={gamma:g})",
                    {"representation": "kernel", "kernel_gamma": gamma, "n_init": 10}),
                   ("spectral (10-NN affinity)", {"representation": "spectral"})]
        for ax, (title, params) in zip(row, configs):
            model = WhiBoClustering(2, random_state=0, **params).fit(X)
            ax.scatter(*X.T, s=8, c=colours(model.labels_), edgecolor="none")
            ax.set_title(f"{title}: ARI {adjusted_rand_score(y, model.labels_):.2f}")
            ax.set_xticks([])
            ax.set_yticks([])
    save(fig, "representations.png")


if __name__ == "__main__":
    flow_chart()
    initializations()
    distances()
    updates_with_outliers()
    assignments()
    noise_cluster()
    divisive()
    merging()
    normalization()
    feature_weighting()
    cluster_shapes()
    constraints()
    representations()
