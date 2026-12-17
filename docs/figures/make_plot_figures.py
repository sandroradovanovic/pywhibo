"""Figures of the visualization guide, drawn with pywhibo.plot itself.

Run from the project root::

    PYTHONPATH=src MPLBACKEND=Agg python docs/figures/make_plot_figures.py

The PNGs are written to docs/_static/figures/plot/. Everything is seeded, so the
figures are reproducible.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from sklearn.datasets import (
    load_breast_cancer,
    load_iris,
    load_wine,
    make_blobs,
    make_moons,
)

from pywhibo import (
    ComponentSearchCV,
    WhiBoBayesClassifier,
    WhiBoClusterExplainer,
    WhiBoClustering,
    WhiBoConsensusClustering,
    WhiBoDensityClustering,
    WhiBoHierarchicalClustering,
    WhiBoTreeClassifier,
    preset_algorithms,
    run_component_experiment,
)
from pywhibo import plot as wplot

OUT = Path(__file__).resolve().parent.parent / "_static" / "figures" / "plot"
OUT.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({"figure.dpi": 110, "savefig.dpi": 110, "font.size": 9})


def save(ax, name):
    ax.figure.savefig(OUT / f"{name}.png", bbox_inches="tight")
    plt.close(ax.figure)
    print("wrote", name)


iris = load_iris(as_frame=True)
X, y = iris.data, iris.target
classes = list(iris.target_names)

# models
tree = WhiBoTreeClassifier.from_preset("c45").fit(X, y)
save(wplot.plot_tree(tree, class_names=classes), "tree")
petals = X[["petal length (cm)", "petal width (cm)"]]
cart = WhiBoTreeClassifier.from_preset("cart", max_depth=3).fit(petals, y)
save(wplot.plot_decision_boundary(cart, petals, y), "decision_boundary")
explainer = WhiBoClusterExplainer(WhiBoClustering(n_clusters=3, random_state=0),
                                  random_state=0).fit(X)
save(wplot.plot_tree(explainer), "explainer_tree")

# clustering
blobs, _ = make_blobs(400, centers=4, cluster_std=1.0, random_state=1)
noisy = np.vstack([blobs, np.random.RandomState(0).uniform(-13, 13, (40, 2))])
density = WhiBoDensityClustering.from_preset("hdbscan", min_cluster_size=15).fit(noisy)
save(wplot.plot_clusters(density, noisy), "clusters")
save(wplot.plot_condensed_tree(density), "condensed_tree")
ward = WhiBoHierarchicalClustering(n_clusters=4, linkage="ward").fit(blobs[:150])
save(wplot.plot_dendrogram(ward), "dendrogram")
five, _ = make_blobs(300, centers=5, random_state=3)
by_silhouette = WhiBoHierarchicalClustering(linkage="ward", cut="evaluation",
                                            evaluation="silhouette").fit(five)
save(wplot.plot_evaluation_history(by_silhouette), "evaluation_history")
moons, _ = make_moons(200, noise=0.06, random_state=0)
consensus = WhiBoConsensusClustering(
    n_clusters=2, base_estimator=WhiBoClustering(n_clusters=12, n_init=1), n_estimators=30,
    random_state=0).fit(moons)
save(wplot.plot_coassociation(consensus), "coassociation")
weighted = WhiBoClustering(n_clusters=3, feature_weighting="ewkm", random_state=0).fit(X)
save(wplot.plot_feature_weights(weighted), "feature_weights")

# cluster profiles
wine = load_wine(as_frame=True)
wine_km = WhiBoClustering(n_clusters=3, normalization="z", random_state=0).fit(wine.data)
save(wplot.plot_cluster_lines(wine_km, wine.data, spread=True), "cluster_lines")
save(wplot.plot_cluster_radar(wine_km, wine.data), "cluster_radar")
save(wplot.plot_cluster_heatmap(wine_km, wine.data), "cluster_heatmap")
save(wplot.plot_cluster_heatmap(wine_km, wine.data, centers=True), "cluster_heatmap_centers")

# Bayesian network classifiers
tan = WhiBoBayesClassifier(structure="tan").fit(wine.data.iloc[:, :8], wine.target)
save(wplot.plot_bayes_network(tan), "bayes_network")

# search
search = ComponentSearchCV(WhiBoTreeClassifier(), population_size=12, n_generations=10,
                           cv=3, random_state=0).fit(X, y)
save(wplot.plot_search_history(search), "search_history")
save(wplot.plot_component_frequencies(search, top=0.2,
                                      sub_problems=["split_evaluation", "pruning"]),
     "component_frequencies")

# experiments
rng = np.random.RandomState(0)
datasets = {
    "iris": (X.to_numpy(), y.to_numpy()),
    "wine": (wine.data.to_numpy(), wine.target.to_numpy()),
    "cancer": load_breast_cancer(return_X_y=True),
    "noisy iris": (X.to_numpy() + rng.normal(0, 0.6, X.shape), y.to_numpy()),
}
algorithms = preset_algorithms(WhiBoTreeClassifier, ["c45", "cart", "ctree", "random_tree"])
algorithms["stump"] = WhiBoTreeClassifier(max_depth=1)
algorithms["depth 2"] = WhiBoTreeClassifier(max_depth=2)
results = run_component_experiment(datasets, algorithms)
save(wplot.plot_points(results), "points")
save(wplot.plot_critical_difference(results), "critical_difference")
