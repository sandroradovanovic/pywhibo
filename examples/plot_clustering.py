"""
Clustering: generic representative-based algorithms
===================================================

:class:`~pywhibo.WhiBoClustering` follows the generic clustering algorithm of
WhiBo: initialization, refinement and optional hierarchical division. With the
default components it is k-means.
"""

# %%
# k-means equivalence
# -------------------
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.datasets import load_iris, make_blobs
from sklearn.metrics import adjusted_rand_score

from pywhibo import WhiBoClustering

X, y = load_iris(return_X_y=True)
ours = WhiBoClustering(n_clusters=3, n_init=10, random_state=0).fit(X)
theirs = KMeans(n_clusters=3, n_init=10, random_state=0).fit(X)
print("ARI between WhiBoClustering and KMeans:",
      adjusted_rand_score(ours.labels_, theirs.labels_))
# Note: ``inertia_`` of WhiBoClustering is the sum of *distances* under the configured
# metric, not of squared distances as in KMeans.

# %%
# Divisive algorithms that choose the number of clusters
# ------------------------------------------------------
Xb, yb = make_blobs(600, centers=6, cluster_std=0.7, random_state=2)
for decision, selection in [("global", "all"), ("xmeans_bic", "largest_sse"),
                            ("gmeans", "largest_size")]:
    model = WhiBoClustering(n_clusters=2, max_clusters=10, evaluation="bic",
                            split_decision=decision, cluster_selection=selection,
                            random_state=0).fit(Xb)
    print(f"{decision:11s} {selection:12s} -> {model.n_clusters_} clusters, "
          f"ARI {adjusted_rand_score(yb, model.labels_):.3f}")

# %%
# Fuzzy and trimmed assignment
# ----------------------------
fuzzy = WhiBoClustering(n_clusters=6, assignment="fuzzy", random_state=0).fit(Xb)
print("membership matrix", fuzzy.membership_.shape)
noisy = np.vstack([Xb, np.random.default_rng(0).uniform(-15, 15, (40, 2))])
trimmed = WhiBoClustering(n_clusters=6, assignment="trimmed", trim_fraction=0.07,
                          initialization="forgy", n_init=10, random_state=0).fit(noisy)
fig, axes = plt.subplots(1, 2, figsize=(9, 4))
axes[0].scatter(Xb[:, 0], Xb[:, 1], c=fuzzy.membership_.max(axis=1), s=8, cmap="viridis")
axes[0].set_title("fuzzy: largest membership")
axes[1].scatter(noisy[:, 0], noisy[:, 1], c=trimmed.labels_, s=8, cmap="tab10")
axes[1].set_title("trimmed: outliers labelled -1")
fig.tight_layout()

# %%
# Categorical and mixed data (k-prototypes)
# -----------------------------------------
rng = np.random.default_rng(0)
df = pd.DataFrame({"x": np.r_[rng.normal(0, 1, 150), rng.normal(4, 1, 150)],
                   "kind": np.r_[rng.choice(["a", "b"], 150), rng.choice(["c", "d"], 150)]})
truth = np.r_[np.zeros(150), np.ones(150)]
for categorical_distance in ["kprototypes", "matching", "gower"]:
    model = WhiBoClustering(n_clusters=2, categorical_distance=categorical_distance,
                            random_state=0).fit(df)
    print(f"{categorical_distance:12s} ARI {adjusted_rand_score(truth, model.labels_):.3f}")

# %%
# Merging after an over-segmentation
# ----------------------------------
merged = WhiBoClustering(n_clusters=12, merge="closest", evaluation="bic",
                         random_state=0).fit(Xb)
print("12 initial clusters merged into", merged.n_clusters_)
