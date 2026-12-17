"""
Visualization
=============

:mod:`pywhibo.plot` draws fitted trees, clusterings, Bayesian network
structures, component searches and component experiments. Every function
takes an optional matplotlib ``ax`` and returns it.
"""

# %%
import matplotlib.pyplot as plt
from sklearn.datasets import load_iris, make_blobs

from pywhibo import (
    WhiBoBayesClassifier,
    WhiBoClusterExplainer,
    WhiBoClustering,
    WhiBoDensityClustering,
    WhiBoHierarchicalClustering,
    WhiBoTreeClassifier,
)
from pywhibo import plot as wplot

iris = load_iris(as_frame=True)
X, y = iris.data, iris.target

# %%
# A tree and its decision regions
# -------------------------------
tree = WhiBoTreeClassifier.from_preset("c45").fit(X, y)
wplot.plot_tree(tree, class_names=iris.target_names)

petals = X[["petal length (cm)", "petal width (cm)"]]
cart = WhiBoTreeClassifier.from_preset("cart", max_depth=3).fit(petals, y)
wplot.plot_decision_boundary(cart, petals, y)

# %%
# Clusterings
# -----------
# Several plots of one dataset side by side: the clusters of a density-based
# clustering, its condensed tree and the dendrogram of a Ward clustering.
blobs, _ = make_blobs(300, centers=4, random_state=1)
density = WhiBoDensityClustering.from_preset("hdbscan", min_cluster_size=10).fit(blobs)
ward = WhiBoHierarchicalClustering(n_clusters=4, linkage="ward").fit(blobs)

fig, axes = plt.subplots(1, 3, figsize=(15, 4), layout="constrained")
wplot.plot_clusters(density, blobs, ax=axes[0])
wplot.plot_condensed_tree(density, ax=axes[1])
wplot.plot_dendrogram(ward, ax=axes[2])

# %%
# An explanation of a clustering by threshold rules
# -------------------------------------------------
explainer = WhiBoClusterExplainer(WhiBoClustering(n_clusters=3, random_state=0),
                                  random_state=0).fit(X)
wplot.plot_tree(explainer)

# %%
# A Bayesian network classifier
# -----------------------------
tan = WhiBoBayesClassifier(structure="tan").fit(X, y)
wplot.plot_bayes_network(tan)
plt.show()
