import pickle

import numpy as np
import pandas as pd
import pytest
from sklearn.datasets import load_iris, make_classification
from sklearn.model_selection import GridSearchCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from pywhibo import WhiBoTreeClassifier, tree_component_grid
from pywhibo.tree import (
    SignificanceFilter,
    chi_square,
    distance,
    gain_ratio,
    gini,
    information_gain,
    significant_split,
)
from pywhibo.tree._pruning import iter_nodes

EVALUATIONS = ["information_gain", "gain_ratio", "gini", "chi_square", "distance"]
PRUNINGS = [None, "pessimistic", "error_based", "reduced_error", "cost_complexity"]


@pytest.fixture(scope="module")
def iris():
    return load_iris(return_X_y=True)


def categorical_frame(n=600, seed=0):
    """Toy data where 'a' and 'b' of 'color' share one class distribution and 'c' differs."""
    rng = np.random.default_rng(seed)
    color = rng.choice(["a", "b", "c"], size=n)
    size = rng.choice(["small", "large"], size=n)
    noise = rng.normal(size=n)
    p_pos = np.where(color == "c", 0.9, 0.1)
    y = (rng.random(n) < p_pos).astype(int)
    return pd.DataFrame({"color": color, "size": size, "noise": noise}), y


# ---------------------------------------------------------------------------
# Split evaluation components
# ---------------------------------------------------------------------------


def test_split_evaluations_on_known_tables():
    parent = np.array([10.0, 10.0])
    perfect = np.array([[[10.0, 0.0], [0.0, 10.0]]])
    useless = np.array([[[5.0, 5.0], [5.0, 5.0]]])
    assert information_gain(parent, perfect)[0] == pytest.approx(1.0)
    assert information_gain(parent, useless)[0] == pytest.approx(0.0)
    assert gini(parent, perfect)[0] == pytest.approx(0.5)
    assert gain_ratio(parent, perfect)[0] == pytest.approx(1.0)
    assert distance(parent, perfect)[0] == pytest.approx(1.0)
    assert chi_square(parent, perfect)[0] > chi_square(parent, useless)[0]
    assert chi_square(parent, useless)[0] == pytest.approx(0.0)


def test_split_evaluations_are_vectorized():
    parent = np.array([6.0, 4.0])
    children = np.array([[[6.0, 0.0], [0.0, 4.0]], [[3.0, 2.0], [3.0, 2.0]], [[5.0, 1.0], [1.0, 3.0]]])
    for fn in (information_gain, gain_ratio, gini, chi_square, distance):
        scores = fn(parent, children)
        assert scores.shape == (3,)
        assert np.argmax(scores) == 0


def test_significant_split_merges_similar_categories():
    counts = np.array([[45.0, 5.0], [44.0, 6.0], [5.0, 45.0]])
    groups = significant_split(counts)
    assert len(groups) == 1
    assert sorted(sorted(g.tolist()) for g in groups[0]) == [[0, 1], [2]]


def test_significant_split_returns_nothing_when_all_categories_alike():
    counts = np.array([[20.0, 20.0], [21.0, 19.0], [19.0, 21.0]])
    assert significant_split(counts) == []


# ---------------------------------------------------------------------------
# Estimator behaviour
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("evaluation", EVALUATIONS)
@pytest.mark.parametrize("pruning", PRUNINGS)
def test_all_evaluation_and_pruning_combinations_fit(iris, evaluation, pruning):
    X, y = iris
    clf = WhiBoTreeClassifier(split_evaluation=evaluation, pruning=pruning, random_state=0)
    clf.fit(X, y)
    assert clf.score(X, y) > 0.9
    proba = clf.predict_proba(X)
    assert proba.shape == (len(X), 3)
    np.testing.assert_allclose(proba.sum(axis=1), 1.0)


@pytest.mark.parametrize("pruning", ["pessimistic", "error_based", "reduced_error", "cost_complexity"])
def test_pruning_never_grows_the_tree(pruning):
    X, y = make_classification(n_samples=400, n_informative=3, flip_y=0.2, random_state=0)
    full = WhiBoTreeClassifier(random_state=0).fit(X, y)
    pruned = WhiBoTreeClassifier(pruning=pruning, ccp_alpha=0.005, random_state=0).fit(X, y)
    assert pruned.get_n_leaves() < full.get_n_leaves()


def test_large_ccp_alpha_prunes_to_a_stump(iris):
    X, y = iris
    clf = WhiBoTreeClassifier(pruning="cost_complexity", ccp_alpha=1.0).fit(X, y)
    assert clf.get_n_leaves() == 1


def test_stop_criteria(iris):
    X, y = iris
    clf = WhiBoTreeClassifier(max_depth=2, min_samples_leaf=5).fit(X, y)
    assert clf.get_depth() <= 2
    leaves = [n for n in iter_nodes(clf.tree_) if n.is_leaf]
    assert min(leaf.n_samples for leaf in leaves) >= 5
    assert WhiBoTreeClassifier(min_gain=10.0).fit(X, y).get_n_leaves() == 1


@pytest.mark.parametrize(
    "split, n_children", [("multiway", 3), ("binary", 2), ("significant", 2)]
)
def test_categorical_split_components(split, n_children):
    X, y = categorical_frame()
    clf = WhiBoTreeClassifier(categorical_split=split, max_depth=1).fit(X, y)
    root = clf.tree_
    assert clf.categorical_features_.tolist() == [True, True, False]
    assert root.feature == 0 and root.threshold is None
    assert len(root.children) == n_children
    if split != "multiway":
        groups = sorted(sorted(clf.categories_[0][g].tolist()) for g in root.groups)
        assert groups == [["a", "b"], ["c"]]


def test_all_categorical_split_and_unknown_category():
    X, y = categorical_frame()
    clf = WhiBoTreeClassifier(categorical_split="all", split_evaluation="distance").fit(X, y)
    assert clf.score(X, y) > 0.8
    X_new = X.head(3).copy()
    X_new.loc[:, "color"] = ["zzz", "a", "c"]
    assert clf.predict(X_new).shape == (3,)
    assert "color in {" in clf.export_text()


def test_categorical_features_by_index_on_object_array():
    X, y = categorical_frame()
    arr = X.to_numpy(dtype=object)
    clf = WhiBoTreeClassifier(categorical_features=[0, 1]).fit(arr, y)
    assert clf.categorical_features_.tolist() == [True, True, False]
    assert clf.score(arr, y) > 0.8
    by_name = WhiBoTreeClassifier(categorical_features=["color", "size"]).fit(X, y)
    np.testing.assert_array_equal(by_name.predict(X), clf.predict(arr))


def test_string_column_without_declaration_is_rejected():
    X, y = categorical_frame()
    with pytest.raises(ValueError, match="could not convert|not numerical"):
        WhiBoTreeClassifier(categorical_features=None).fit(X.to_numpy(dtype=object), y)


def test_missing_category_is_rejected():
    X, y = categorical_frame()
    X.loc[0, "color"] = None
    with pytest.raises(ValueError, match="missing values"):
        WhiBoTreeClassifier().fit(X, y)


def test_remove_insignificant_ignores_noise_features():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 300)
    informative = y + rng.normal(scale=0.5, size=300)
    X = np.column_stack([rng.normal(size=(300, 5)), informative])
    clf = WhiBoTreeClassifier(remove_insignificant="chi2_anova", max_depth=1).fit(X, y)
    assert clf.tree_.feature == 5
    selector = SignificanceFilter(keep_best_only=True)
    assert selector.select(X, y, 2, np.zeros(6, bool), np.arange(6)).tolist() == [5]
    fraction = SignificanceFilter(remove_fraction=0.5)
    assert len(fraction.select(X, y, 2, np.zeros(6, bool), np.arange(6))) == 3


def test_custom_split_evaluation_callable(iris):
    X, y = iris

    def misclassification(parent, children):
        # reduction of training errors
        return children.max(axis=-1).sum(axis=-1) - parent.max()

    clf = WhiBoTreeClassifier(split_evaluation=misclassification).fit(X, y)
    assert clf.score(X, y) > 0.9


def test_presets_and_codes(iris):
    X, y = iris
    for preset in ["id3", "c45", "C4.5", "cart", "chaid"]:
        assert WhiBoTreeClassifier.from_preset(preset).fit(X, y).score(X, y) > 0.9
    clf = WhiBoTreeClassifier.from_code("C-S-D-P")
    assert clf.remove_insignificant == "chi2_anova"
    assert clf.categorical_split == "significant"
    assert clf.split_evaluation == "distance"
    assert clf.pruning == "pessimistic"
    assert WhiBoTreeClassifier.from_code("!-M-GR-!", max_depth=3).max_depth == 3
    with pytest.raises(ValueError):
        WhiBoTreeClassifier.from_code("X-B-G-!")
    with pytest.raises(ValueError):
        WhiBoTreeClassifier.from_preset("c50")


def test_unknown_component_names_are_reported(iris):
    X, y = iris
    with pytest.raises(ValueError, match="Available"):
        WhiBoTreeClassifier(split_evaluation="nope").fit(X, y)
    with pytest.raises(ValueError, match="Available"):
        WhiBoTreeClassifier(pruning="nope").fit(X, y)


def test_component_grid_reproduces_paper_space(iris):
    grid = tree_component_grid()
    assert np.prod([len(v) for v in grid.values()]) == 80
    X, y = iris
    small = {"split_evaluation": ["gini", "distance"], "pruning": [None, "pessimistic"]}
    search = GridSearchCV(WhiBoTreeClassifier(), small, cv=3).fit(X, y)
    assert search.best_score_ > 0.9


def test_pipeline_pickle_and_inspection(iris):
    X, y = iris
    pipe = make_pipeline(StandardScaler(), WhiBoTreeClassifier(split_evaluation="gain_ratio"))
    pipe.fit(X, y)
    clone = pickle.loads(pickle.dumps(pipe))
    np.testing.assert_array_equal(clone.predict(X), pipe.predict(X))
    tree = pipe[-1]
    assert tree.feature_importances_.sum() == pytest.approx(1.0)
    assert 1.0 <= tree.weighted_average_tree_depth() <= tree.get_depth()
    assert "class:" in tree.export_text(feature_names=load_iris().feature_names)
