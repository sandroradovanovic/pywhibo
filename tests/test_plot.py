"""Tests of pywhibo.plot (Agg backend)."""

import subprocess
import sys

import numpy as np
import pytest

matplotlib = pytest.importorskip("matplotlib")
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.datasets import load_iris, make_blobs
from sklearn.exceptions import NotFittedError
from sklearn.tree import DecisionTreeClassifier

from pywhibo import (
    ComponentSearchCV,
    FitnessSurrogate,
    MultiFidelityComponentSearchCV,
    WhiBoBayesClassifier,
    WhiBoClusterExplainer,
    WhiBoClustering,
    WhiBoConsensusClustering,
    WhiBoDensityClustering,
    WhiBoHierarchicalClustering,
    WhiBoTreeClassifier,
    WhiBoTreeRegressor,
)
from pywhibo import plot as pp
from pywhibo.experiments import preset_algorithms, run_component_experiment
from pywhibo.tree._tree import iter_nodes


@pytest.fixture(autouse=True)
def _close_figures():
    yield
    plt.close("all")


@pytest.fixture(scope="module")
def iris():
    return load_iris(return_X_y=True)


def _boxes(ax):
    """Texts of node boxes (texts drawn with a rounded frame and a solid edge)."""
    return [t for t in ax.texts if t.get_bbox_patch() is not None
            and t.get_bbox_patch().get_edgecolor()[3] > 0]


def test_import_does_not_load_matplotlib():
    code = ("import sys, pywhibo, pywhibo.plot; "
            "print('matplotlib' in sys.modules)")
    import os
    from pathlib import Path

    import pywhibo

    env = {**os.environ, "PYTHONPATH": str(Path(pywhibo.__file__).parents[1])}
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                         check=True, env=env)
    assert out.stdout.strip() == "False"


# --------------------------------------------------------------------------- plot_tree
def test_plot_tree_classifier_one_box_per_node(iris):
    X, y = iris
    tree = WhiBoTreeClassifier.from_preset("c45").fit(X, y)
    ax = pp.plot_tree(tree, class_names=["setosa", "versicolor", "virginica"])
    n_nodes = sum(1 for _ in iter_nodes(tree.tree_))
    assert len(_boxes(ax)) == n_nodes
    texts = " ".join(t.get_text() for t in ax.texts)
    assert "setosa" in texts and "n = 150" in texts and "≤ 2.45" in texts


def test_plot_tree_regressor_and_existing_axes():
    rng = np.random.RandomState(0)
    X = rng.rand(200, 3)
    y = 3 * X[:, 0] + rng.rand(200)
    reg = WhiBoTreeRegressor(max_depth=2).fit(X, y)
    _, ax = plt.subplots()
    assert pp.plot_tree(reg, feature_names=["a", "b", "c"], ax=ax) is ax
    assert len(_boxes(ax)) == 7
    assert "a" in [t.get_text().split("\n")[0] for t in ax.texts]


def test_plot_tree_max_depth_truncates(iris):
    X, y = iris
    tree = WhiBoTreeClassifier.from_preset("cart").fit(X, y)
    ax = pp.plot_tree(tree, max_depth=1)
    assert len(_boxes(ax)) == 3
    assert any(t.get_text().startswith("…") for t in ax.texts)


def test_plot_tree_categorical_multiway():
    rng = np.random.RandomState(0)
    pd = pytest.importorskip("pandas")
    df = pd.DataFrame({"color": rng.choice(["red", "green", "blue"], 200),
                       "size": rng.rand(200)})
    y = (df.color == "red").astype(int)
    tree = WhiBoTreeClassifier(categorical_split="multiway", max_depth=2).fit(df, y)
    ax = pp.plot_tree(tree)
    edges = {t.get_text() for t in ax.texts}
    assert {"{red}", "{green}", "{blue}"} <= edges


def test_plot_tree_oblique(iris):
    X, y = iris
    tree = WhiBoTreeClassifier.from_preset("oc1", random_state=0).fit(X, y)
    ax = pp.plot_tree(tree)
    assert any("·x" in t.get_text() for t in ax.texts)
    assert {"yes", "no"} <= {t.get_text() for t in ax.texts}


@pytest.mark.parametrize("method", ["imm", "exkmc", "surrogate"])
def test_plot_tree_explainer(iris, method):
    X, _ = iris
    explainer = WhiBoClusterExplainer(method=method, max_leaves=5, random_state=0).fit(X)
    ax = pp.plot_tree(explainer)
    leaves = [t for t in _boxes(ax) if t.get_text().startswith("cluster")]
    assert len(leaves) == explainer.n_leaves_
    assert "n = 150" in ax.texts[-1].get_text() or any("n = 150" in t.get_text()
                                                      for t in ax.texts)


def test_plot_tree_rejects_other_estimators(iris):
    X, y = iris
    with pytest.raises(TypeError, match="WhiBo trees"):
        pp.plot_tree(DecisionTreeClassifier().fit(X, y))
    with pytest.raises(NotFittedError):
        pp.plot_tree(WhiBoTreeClassifier())
    explainer = WhiBoClusterExplainer(method="surrogate", surrogate=DecisionTreeClassifier(),
                                      random_state=0).fit(X)
    with pytest.raises(TypeError, match="sklearn.tree.plot_tree"):
        pp.plot_tree(explainer)
    with pytest.raises(ValueError, match="class_names"):
        pp.plot_tree(WhiBoTreeClassifier().fit(X, y), class_names=["a"])


# -------------------------------------------------------------- plot_decision_boundary
def test_plot_decision_boundary_classifier(iris):
    X, y = iris
    X2 = X[:, 2:]
    clf = WhiBoTreeClassifier.from_preset("cart").fit(X2, y)
    ax = pp.plot_decision_boundary(clf, X2, y, resolution=50)
    assert len(ax.collections) >= 3  # regions + one scatter per class
    assert [t.get_text() for t in ax.get_legend().get_texts()] == ["0", "1", "2"]


def test_plot_decision_boundary_dataframe_and_clusterer():
    pd = pytest.importorskip("pandas")
    X, _ = make_blobs(150, centers=3, random_state=0)
    df = pd.DataFrame(X, columns=["u", "v"])
    km = WhiBoClustering(n_clusters=3, random_state=0).fit(df)
    ax = pp.plot_decision_boundary(km, df, km.labels_, resolution=40)
    assert ax.get_xlabel() == "u"
    assert len(ax.get_legend().get_texts()) == 3


def test_plot_decision_boundary_needs_two_columns(iris):
    X, y = iris
    clf = WhiBoTreeClassifier().fit(X, y)
    with pytest.raises(ValueError, match="two columns"):
        pp.plot_decision_boundary(clf, X, y)


# ------------------------------------------------------------------------- clustering
@pytest.fixture(scope="module")
def blobs():
    X, _ = make_blobs(240, centers=[[0, 0], [8, 0], [4, 7]], cluster_std=1.0, random_state=0)
    return X


def _scatter_sizes(ax):
    return [len(c.get_offsets()) for c in ax.collections]


def test_plot_clusters_one_collection_per_cluster_and_centers(blobs):
    km = WhiBoClustering(n_clusters=3, random_state=0).fit(blobs)
    ax = pp.plot_clusters(km, blobs)
    sizes = _scatter_sizes(ax)
    assert sorted(sizes[:3]) == sorted(np.bincount(km.labels_).tolist())
    assert sizes[3:] == [1, 1, 1]  # the three centres
    assert ax.get_xlabel() == "x0"


def test_plot_clusters_projection_features_and_noise(iris):
    pd = pytest.importorskip("pandas")
    X, _ = iris
    df = pd.DataFrame(X, columns=["sl", "sw", "pl", "pw"])
    km = WhiBoClustering(n_clusters=3, random_state=0).fit(df)
    assert pp.plot_clusters(km, df).get_xlabel().startswith("PC1")
    ax = pp.plot_clusters(km, df, features=("pl", "pw"), show_centers=False)
    assert (ax.get_xlabel(), ax.get_ylabel()) == ("pl", "pw")
    assert len(ax.collections) == 3

    rng = np.random.RandomState(0)
    Xn = np.vstack([make_blobs(200, centers=2, random_state=1)[0],
                    rng.uniform(-15, 15, (30, 2))])
    density = WhiBoDensityClustering.from_preset("hdbscan").fit(Xn)
    ax = pp.plot_clusters(density, Xn)
    legend = [t.get_text() for t in ax.get_legend().get_texts()]
    assert any(t.startswith("noise") for t in legend)


def test_plot_clusters_soft_memberships_set_alpha(blobs):
    fuzzy = WhiBoClustering(n_clusters=3, assignment="fuzzy", random_state=0).fit(blobs)
    ax = pp.plot_clusters(fuzzy, blobs, show_centers=False)
    alphas = np.concatenate([c.get_facecolors()[:, 3] for c in ax.collections])
    assert alphas.min() < 1.0


def test_plot_clusters_checks_rows(blobs):
    km = WhiBoClustering(n_clusters=3, random_state=0).fit(blobs)
    with pytest.raises(ValueError, match="rows"):
        pp.plot_clusters(km, blobs[:10])
    with pytest.raises(NotFittedError):
        pp.plot_clusters(WhiBoClustering(), blobs)


def test_plot_dendrogram_cut_and_colours(blobs):
    hc = WhiBoHierarchicalClustering(n_clusters=3, linkage="ward").fit(blobs)
    ax = pp.plot_dendrogram(hc)
    Z = hc.linkage_matrix_
    n = len(blobs)
    cut = [line for line in ax.get_lines() if line.get_linestyle() == "--"]
    assert len(cut) == 1
    height = cut[0].get_ydata()[0]
    assert Z[n - 4, 2] < height < Z[n - 3, 2]
    colours = {tuple(c.get_edgecolor()[0]) for c in ax.collections}
    assert len(colours) == 4  # three clusters + the grey links above the cut


def test_plot_dendrogram_without_horizontal_cut(blobs):
    hc = WhiBoHierarchicalClustering(n_clusters=3, linkage="centroid").fit(blobs)
    if np.all(np.diff(hc.linkage_matrix_[:, 2]) >= 0):
        pytest.skip("no inversion in this dendrogram")
    ax = pp.plot_dendrogram(hc)
    assert not [line for line in ax.get_lines() if line.get_linestyle() == "--"]


def test_plot_dendrogram_truncate(blobs):
    hc = WhiBoHierarchicalClustering(n_clusters=3).fit(blobs)
    ax = pp.plot_dendrogram(hc, truncate=10)
    assert len(ax.get_xticklabels()) == 10
    with pytest.raises(TypeError, match="linkage_matrix_"):
        pp.plot_dendrogram(WhiBoClustering(n_clusters=3).fit(blobs))


def test_plot_condensed_tree_marks_selected_clusters(blobs):
    density = WhiBoDensityClustering.from_preset("hdbscan").fit(blobs)
    ax = pp.plot_condensed_tree(density)
    labels = [t.get_text() for t in ax.texts]
    assert labels == [f"cluster {i}" for i in range(density.n_clusters_)]
    with pytest.raises(TypeError, match="condensed_tree_"):
        pp.plot_condensed_tree(WhiBoDensityClustering.from_preset("dbscan").fit(blobs))


def test_plot_coassociation_sorted_blocks(blobs):
    consensus = WhiBoConsensusClustering(n_clusters=3, n_estimators=8, random_state=0)
    consensus.fit(blobs)
    ax = pp.plot_coassociation(consensus)
    image = ax.get_images()[0].get_array()
    assert image.shape == (len(blobs), len(blobs))
    # two boundaries in each direction
    assert len([line for line in ax.get_lines()]) == 4
    first = np.sort(consensus.labels_) == 0
    assert image[np.ix_(first, first)].mean() > image[np.ix_(first, ~first)].mean()


def test_plot_feature_weights_values(iris):
    X, _ = iris
    model = WhiBoClustering(n_clusters=3, feature_weighting="ewkm", random_state=0).fit(X)
    ax = pp.plot_feature_weights(model, feature_names=["a", "b", "c", "d"])
    np.testing.assert_allclose(ax.get_images()[0].get_array(), model.feature_weights_)
    assert [t.get_text() for t in ax.get_xticklabels()] == ["a", "b", "c", "d"]
    assert len(ax.texts) == 12
    with pytest.raises(TypeError, match="feature_weights_"):
        pp.plot_feature_weights(WhiBoClustering(n_clusters=3).fit(X))


def test_plot_evaluation_history(blobs):
    hc = WhiBoHierarchicalClustering(cut="evaluation", evaluation="silhouette").fit(blobs)
    ax = pp.plot_evaluation_history(hc)
    line = ax.get_lines()[0]
    np.testing.assert_allclose(line.get_xdata(), [k for k, _ in hc.evaluation_history_])
    assert ax.get_ylabel() == "silhouette"
    with pytest.raises(ValueError, match="empty"):
        pp.plot_evaluation_history(WhiBoClustering(n_clusters=3).fit(blobs))


# --------------------------------------------------------------------- Bayesian networks
def _arrows(ax):
    return [a for a in ax.texts if getattr(a, "arrow_patch", None) is not None]


def test_plot_bayes_network_naive_bayes_draws_class_arcs(iris):
    X, y = iris
    model = WhiBoBayesClassifier(structure="naive_bayes").fit(X, y)
    ax = pp.plot_bayes_network(model)
    assert len(_arrows(ax)) == 4
    assert {"class", "x0", "x1", "x2", "x3"} <= {t.get_text() for t in ax.texts}


def test_plot_bayes_network_tan_draws_attribute_arcs_with_weights(iris):
    X, y = iris
    model = WhiBoBayesClassifier(structure="tan").fit(X, y)
    ax = pp.plot_bayes_network(model, decimals=2)
    assert len(_arrows(ax)) == len(model.edges_) == 3
    weights = {t.get_text() for t in ax.texts}
    assert {f"{w:.2f}" for _, _, w in model.edges_} <= weights
    assert "parent of every feature" in ax.get_title()
    ax = pp.plot_bayes_network(model, class_arcs=True, show_weights=False)
    assert len(_arrows(ax)) == 3 + 4


def test_plot_bayes_network_parents_above_children(iris):
    X, y = iris
    model = WhiBoBayesClassifier(structure="kdb", kdb_k=2).fit(X, y)
    ax = pp.plot_bayes_network(model)
    y_of = {t.get_text(): t.get_position()[1] for t in ax.texts}
    for parent, child, _ in model.edges_:
        assert y_of[parent] > y_of[child]


def test_plot_bayes_network_unused_and_super_parents(iris):
    X, y = iris
    selective = WhiBoBayesClassifier(structure="selective_nb").fit(X, y)
    ax = pp.plot_bayes_network(selective)
    unused = [f for f, ps in selective.structure_.items() if ps is None]
    grey = [t.get_text() for t in ax.texts if t.get_bbox_patch() is not None
            and t.get_bbox_patch().get_linestyle() == "--"]
    assert sorted(grey) == sorted(unused)
    aode = WhiBoBayesClassifier(structure="aode").fit(X, y)
    assert "super-parents" in pp.plot_bayes_network(aode).get_title()


def test_plot_bayes_network_rejects_other_estimators(iris):
    X, y = iris
    with pytest.raises(TypeError, match="WhiBoBayesClassifier"):
        pp.plot_bayes_network(WhiBoTreeClassifier().fit(X, y))
    with pytest.raises(NotFittedError):
        pp.plot_bayes_network(WhiBoBayesClassifier())


# ------------------------------------------------------------------------- searches
@pytest.fixture(scope="module")
def ga_search(iris):
    X, y = iris
    return ComponentSearchCV(WhiBoTreeClassifier(), population_size=6, n_generations=4,
                             surrogate=FitnessSurrogate(sample_size=0.3, cv=2),
                             surrogate_generations=0.5, cv=3, random_state=0).fit(X, y)


def test_plot_search_history_lines(ga_search):
    ax = pp.plot_search_history(ga_search)
    labels = [t.get_text() for t in ax.get_legend().get_texts()]
    assert labels == ["best of the step", "mean of the step", "surrogate / lower fidelity",
                      "best so far"]
    full = [h for h in ga_search.history_ if h["phase"] == "full"]
    best_line = ax.get_lines()[0]
    np.testing.assert_allclose(best_line.get_ydata(),
                               [max(h["fitness"]) for h in full])
    assert ax.get_xlabel() == "generation"


def test_plot_search_history_multi_fidelity(iris):
    X, y = iris
    search = MultiFidelityComponentSearchCV(WhiBoTreeClassifier(), method="halving", cv=3,
                                            random_state=0).fit(X, y)
    ax = pp.plot_search_history(search)
    assert ax.get_xlabel() == "iteration"
    n_points = sum(len(c.get_offsets()) for c in ax.collections)
    assert n_points == sum(np.isfinite(h["fitness"]).sum() for h in search.history_)


def test_plot_component_frequencies_shares(ga_search):
    ax = pp.plot_component_frequencies(ga_search, top=0.25, sub_problems=["split_evaluation"])
    widths = [p.get_width() for p in ax.patches]
    all_shares, best_shares = widths[0::2], widths[1::2]
    assert sum(all_shares) == pytest.approx(1.0)
    assert sum(best_shares) == pytest.approx(1.0)
    with pytest.raises(ValueError, match="unknown sub-problems"):
        pp.plot_component_frequencies(ga_search, sub_problems=["nope"])
    with pytest.raises(ValueError, match="top"):
        pp.plot_component_frequencies(ga_search, top=0)


# ---------------------------------------------------------------------- experiments
@pytest.fixture(scope="module")
def experiment(iris):
    X, y = iris
    rng = np.random.RandomState(0)
    datasets = {"iris": (X, y), "noisy": (X + rng.normal(0, 0.8, X.shape), y)}
    algorithms = preset_algorithms(WhiBoTreeClassifier, ["id3", "c45", "cart"])
    return run_component_experiment(datasets, algorithms)


def test_plot_points_matrix_and_order(experiment):
    ax = pp.plot_points(experiment)
    image = ax.get_images()[0].get_array()
    labels = [t.get_text() for t in ax.get_yticklabels()]
    order = [experiment.names.index(label.rsplit("  (", 1)[0]) for label in labels]
    np.testing.assert_array_equal(image, experiment.points[:, order].T)
    totals = [experiment.total_points[i] for i in order]
    assert totals == sorted(totals, reverse=True)
    assert pp.plot_points(experiment, top=2).get_images()[0].get_array().shape == (2, 2)


@pytest.mark.parametrize(("k", "q"), [(2, 1.960), (3, 2.343), (4, 2.569), (5, 2.728)])
def test_nemenyi_critical_values_match_demsar(k, q):
    n = 10
    expected = q * np.sqrt(k * (k + 1) / (6 * n))
    assert pp.nemenyi_critical_difference(k, n) == pytest.approx(expected, abs=2e-3)


def test_cliques():
    from pywhibo.plot._experiments import _cliques

    assert _cliques(np.array([1.0, 1.5, 3.0, 3.2]), 1.0) == [(0, 1), (2, 3)]
    assert _cliques(np.array([1.0, 1.5, 2.2, 4.0]), 1.3) == [(0, 2)]
    assert _cliques(np.array([1.0, 1.5, 2.2, 4.0]), 1.1) == [(0, 1), (1, 2)]
    assert _cliques(np.array([1.0, 3.0, 5.0]), 1.0) == []


def test_plot_critical_difference(experiment):
    ax = pp.plot_critical_difference(experiment)
    texts = [t.get_text() for t in ax.texts]
    assert any(t.startswith("CD = ") for t in texts)
    for name in experiment.names:
        assert any(t.startswith(f"{name} (") for t in texts)
    assert "Friedman p" in ax.get_title()

    scores = np.array([[0.9, 0.8, 0.7], [0.95, 0.85, 0.6], [0.9, 0.7, 0.8]])
    ax = pp.plot_critical_difference(scores, names=["a", "b", "c"], greater_is_better=False)
    assert "c (1.33)" in [t.get_text() for t in ax.texts]
    with pytest.raises(ValueError, match="two datasets"):
        pp.plot_critical_difference(scores[:1])
    with pytest.raises(ValueError, match="names"):
        pp.plot_critical_difference(scores, names=["a"])


# ------------------------------------------------------------------- cluster profiles
@pytest.fixture(scope="module")
def iris_kmeans(iris):
    X, _ = iris
    return X, WhiBoClustering(n_clusters=3, random_state=0).fit(X)


def test_cluster_profiles_values(iris_kmeans):
    X, km = iris_kmeans
    centers, names, used = pp.cluster_profiles(km, X, scale=None)
    np.testing.assert_allclose(centers, [X[km.labels_ == c].mean(axis=0) for c in used])
    assert names == ["x0", "x1", "x2", "x3"]
    scaled, _, _ = pp.cluster_profiles(km, X, scale="minmax", statistic="median")
    assert scaled.min() >= 0 and scaled.max() <= 1
    with pytest.raises(ValueError, match="scale"):
        pp.cluster_profiles(km, X, scale="log")
    with pytest.raises(ValueError, match="statistic"):
        pp.cluster_profiles(km, X, statistic="mode")
    with pytest.raises(ValueError, match="rows"):
        pp.cluster_profiles(km, X[:5])


def test_cluster_profiles_skip_noise(blobs):
    rng = np.random.RandomState(0)
    X = np.vstack([blobs, rng.uniform(-15, 15, (30, 2))])
    density = WhiBoDensityClustering.from_preset("hdbscan").fit(X)
    centers, _, used = pp.cluster_profiles(density, X)
    assert list(used) == list(range(density.n_clusters_))
    assert len(centers) == density.n_clusters_


def test_plot_cluster_lines(iris_kmeans):
    X, km = iris_kmeans
    ax = pp.plot_cluster_lines(km, X, spread=True, scale="z")
    centers, _, _ = pp.cluster_profiles(km, X, scale="z")
    lines = ax.get_lines()[:3]
    for line, row in zip(lines, centers):
        np.testing.assert_allclose(line.get_ydata(), row)
    assert len(ax.collections) == 3  # interquartile bands
    assert "z-score" in ax.get_ylabel()


def test_plot_cluster_radar(iris_kmeans):
    X, km = iris_kmeans
    ax = pp.plot_cluster_radar(km, X, features=[0, 1, 2, 3])
    assert ax.name == "polar"
    polygon = ax.get_lines()[0].get_ydata()
    assert len(polygon) == 5 and polygon[0] == polygon[-1]
    _, flat = plt.subplots()
    with pytest.raises(ValueError, match="polar"):
        pp.plot_cluster_radar(km, X, ax=flat)
    with pytest.raises(ValueError, match="three features"):
        pp.plot_cluster_radar(km, X, features=[0, 1])


def test_plot_cluster_heatmap_objects(iris_kmeans):
    X, km = iris_kmeans
    ax = pp.plot_cluster_heatmap(km, X)
    data = ax.get_images()[0].get_array()
    assert data.shape == X.shape
    assert len([line for line in ax.get_lines()]) == 2  # boundaries between 3 clusters
    assert [t.get_text() for t in ax.get_yticklabels()] == ["cluster 0", "cluster 1",
                                                           "cluster 2"]
    # the columns are a permutation of the features
    names = sorted(t.get_text() for t in ax.get_xticklabels())
    assert names == ["x0", "x1", "x2", "x3"]


def test_plot_cluster_heatmap_centers_and_feature_order(iris_kmeans):
    X, km = iris_kmeans
    ax = pp.plot_cluster_heatmap(km, X, centers=True, order_features=False, scale="minmax",
                                 cmap="viridis")
    centers, _, _ = pp.cluster_profiles(km, X, scale="minmax")
    np.testing.assert_allclose(ax.get_images()[0].get_array(), centers)
    assert len(ax.texts) == centers.size
    # correlated features end up next to each other
    rng = np.random.RandomState(0)
    a, b = rng.rand(200), rng.rand(200)
    Z = np.column_stack([a, b, a + 0.01 * rng.rand(200), b + 0.01 * rng.rand(200)])
    labels_model = WhiBoClustering(n_clusters=2, random_state=0).fit(Z)
    ax = pp.plot_cluster_heatmap(labels_model, Z)
    order = [t.get_text() for t in ax.get_xticklabels()]
    assert abs(order.index("x0") - order.index("x2")) == 1
    assert abs(order.index("x1") - order.index("x3")) == 1
