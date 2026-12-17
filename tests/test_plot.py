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
    WhiBoClusterExplainer,
    WhiBoClustering,
    WhiBoTreeClassifier,
    WhiBoTreeRegressor,
)
from pywhibo import plot as pp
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
