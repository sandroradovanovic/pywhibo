"""Tests of the extended tree space: new sub-problems, components and the regressor."""

import numpy as np
import pandas as pd
import pytest
from sklearn.datasets import load_breast_cancer, load_diabetes, load_iris, make_classification
from sklearn.model_selection import cross_val_score
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

from pywhibo.tree import (
    ATTRIBUTE_SELECTION,
    LEAF_LABEL,
    NUMERICAL_SPLIT,
    PRUNING,
    SPLIT_EVALUATION,
    TREE_PRESETS,
    WhiBoTreeClassifier,
    WhiBoTreeRegressor,
    binary_numerical_split,
    ccp_information_gain,
    gini,
    hellinger,
    information_gain,
)
from pywhibo.tree._pruning import iter_nodes

X_BC, Y_BC = load_breast_cancer(return_X_y=True)
X_IRIS, Y_IRIS = load_iris(return_X_y=True)


def _with_missing(X, rate=0.2, seed=1):
    X = X.copy()
    X[np.random.default_rng(seed).random(X.shape) < rate] = np.nan
    return X


# ---------------------------------------------------------------------------
# Split evaluations
# ---------------------------------------------------------------------------

NEW_CRITERIA = ["misclassification", "dkm", "twoing", "hellinger", "kolmogorov_smirnov",
                "g_statistic", "ccp", "ccp_gini"]


@pytest.mark.parametrize("criterion", NEW_CRITERIA)
def test_new_split_evaluations_learn(criterion):
    score = cross_val_score(WhiBoTreeClassifier(split_evaluation=criterion), X_BC, Y_BC, cv=3)
    assert score.mean() > 0.85


def test_ccp_is_insensitive_to_class_priors():
    # Scaling one class (as with imbalance) changes the confidence P(k|b) but not the
    # class confidence proportion of a branch, nor the Hellinger distance.
    from pywhibo.tree._components import _class_confidence_proportion

    children = np.array([[[30.0, 2.0], [10.0, 8.0]]])
    scaled = children * np.array([1.0, 10.0])
    parent, parent_s = children.sum(axis=(0, 1)), scaled.sum(axis=(0, 1))
    assert np.allclose(_class_confidence_proportion(children), _class_confidence_proportion(scaled))
    assert np.isclose(hellinger(parent, children), hellinger(parent_s, scaled))
    assert not np.isclose(information_gain(parent, children), information_gain(parent_s, scaled))


def test_ccp_perfect_split_has_maximal_gain():
    children = np.array([[[50.0, 0.0], [0.0, 5.0]]])
    assert np.isclose(ccp_information_gain(children.sum(axis=(0, 1)), children), 1.0)


def test_binary_only_criteria_reject_multiway():
    children = np.ones((1, 3, 2))
    assert SPLIT_EVALUATION.get("twoing")(children.sum((0, 1)), children)[0] == -np.inf


# ---------------------------------------------------------------------------
# Numerical splits
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("split", ["quantile", "random", "multiway_mdl", "chaid",
                                   ["binary", "multiway_mdl"]])
def test_numerical_split_components(split):
    clf = WhiBoTreeClassifier(numerical_split=split, random_state=0)
    assert cross_val_score(clf, X_BC, Y_BC, cv=3).mean() > 0.85


def test_multiway_numerical_split_routes_intervals():
    clf = WhiBoTreeClassifier(numerical_split="multiway_mdl", max_depth=1).fit(X_IRIS, Y_IRIS)
    root = clf.tree_
    assert root.thresholds is not None and len(root.children) == len(root.thresholds) + 1
    col = X_IRIS[:, root.feature]
    expected = np.searchsorted(root.thresholds, col, side="left")
    assert np.array_equal(root.route(X_IRIS), expected)
    assert "<" in clf.export_text()


def test_binary_component_matches_batched_search():
    rng = np.random.default_rng(0)
    values = np.sort(rng.normal(size=200))
    y = (values + rng.normal(scale=0.5, size=200) > 0).astype(int)
    stats = np.eye(2)[y]
    (score, (threshold,)), = binary_numerical_split(values, stats, gini, 1)
    clf = WhiBoTreeClassifier(max_depth=1, engine="numpy").fit(values[:, None], y)
    assert np.isclose(clf.tree_.threshold, threshold) and np.isclose(clf.tree_.score, score)


def test_random_split_is_reproducible():
    a = WhiBoTreeClassifier.from_preset("extra_tree", random_state=3).fit(X_BC, Y_BC)
    b = WhiBoTreeClassifier.from_preset("extra_tree", random_state=3).fit(X_BC, Y_BC)
    assert a.export_text() == b.export_text()


# ---------------------------------------------------------------------------
# Attribute selection, stop criteria
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("selection", ["significance", "ctree", "random"])
def test_attribute_selection(selection):
    clf = WhiBoTreeClassifier(attribute_selection=selection, random_state=0)
    assert cross_val_score(clf, X_BC, Y_BC, cv=3).mean() > 0.85


def test_ctree_stops_on_noise():
    rng = np.random.default_rng(0)
    X, y = rng.normal(size=(300, 5)), rng.integers(0, 2, 300)
    clf = WhiBoTreeClassifier(attribute_selection="ctree", selection_alpha=0.01).fit(X, y)
    assert clf.get_n_leaves() <= 3


def test_max_leaf_nodes_best_first():
    for k in (2, 5, 9):
        assert WhiBoTreeClassifier(max_leaf_nodes=k).fit(X_BC, Y_BC).get_n_leaves() <= k
    assert WhiBoTreeClassifier(max_leaf_nodes=9).fit(X_BC, Y_BC).get_n_leaves() == 9


def test_stop_alpha_and_purity_make_smaller_trees():
    full = WhiBoTreeClassifier().fit(X_BC, Y_BC).get_n_leaves()
    assert WhiBoTreeClassifier(stop_alpha=0.01).fit(X_BC, Y_BC).get_n_leaves() < full
    assert WhiBoTreeClassifier(max_purity=0.9).fit(X_BC, Y_BC).get_n_leaves() < full


# ---------------------------------------------------------------------------
# Pruning
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("pruning", ["minimum_error", "critical_value", "fisher",
                                     "cv_cost_complexity"])
def test_new_pruning_components_shrink_tree(pruning):
    full = WhiBoTreeClassifier().fit(X_BC, Y_BC).get_n_leaves()
    clf = WhiBoTreeClassifier(pruning=pruning, random_state=0).fit(X_BC, Y_BC)
    assert clf.get_n_leaves() < full
    assert cross_val_score(WhiBoTreeClassifier(pruning=pruning, random_state=0),
                           X_BC, Y_BC, cv=3).mean() > 0.88


def test_cv_cost_complexity_sets_alpha():
    clf = WhiBoTreeClassifier(pruning="cv_cost_complexity", random_state=0).fit(X_BC, Y_BC)
    assert clf.ccp_alpha_ >= 0
    same = WhiBoTreeClassifier(pruning="cost_complexity", ccp_alpha=clf.ccp_alpha_).fit(X_BC, Y_BC)
    assert same.get_n_leaves() == clf.get_n_leaves()


# ---------------------------------------------------------------------------
# Leaf labels
# ---------------------------------------------------------------------------

def test_laplace_and_m_estimate_probabilities():
    clf = WhiBoTreeClassifier(leaf_label="laplace").fit(X_IRIS, Y_IRIS)
    proba = clf.predict_proba(X_IRIS)
    assert np.allclose(proba.sum(axis=1), 1) and proba.min() > 0
    m = WhiBoTreeClassifier(leaf_label="m_estimate", leaf_m=5).fit(X_IRIS, Y_IRIS)
    assert m.predict_proba(X_IRIS).min() > 0


@pytest.mark.parametrize("leaf", ["naive_bayes", "logistic"])
def test_model_leaves(leaf):
    clf = WhiBoTreeClassifier(leaf_label=leaf, max_depth=2).fit(X_BC, Y_BC)
    assert any(node.model is not None for node in iter_nodes(clf.tree_) if node.is_leaf)
    assert clf.score(X_BC, Y_BC) > 0.9
    assert "model:" in clf.export_text()


def test_model_leaves_with_categorical_features():
    rng = np.random.default_rng(0)
    df = pd.DataFrame({"c": rng.choice(list("abc"), 400), "n": rng.normal(size=400)})
    y = ((df.c == "a") ^ (df.n > 0)).astype(int)
    clf = WhiBoTreeClassifier(leaf_label="logistic", max_depth=1).fit(df, y)
    assert clf.score(df, y) > 0.8


# ---------------------------------------------------------------------------
# Missing values
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("strategy", ["impute", "majority", "c45", "surrogate"])
def test_missing_value_strategies(strategy):
    X = _with_missing(X_BC)
    clf = WhiBoTreeClassifier(missing_values=strategy)
    assert cross_val_score(clf, X, Y_BC, cv=3).mean() > 0.85
    proba = clf.fit(X, Y_BC).predict_proba(X)
    assert np.allclose(proba.sum(axis=1), 1)


def test_missing_values_refused_by_default():
    with pytest.raises(ValueError):
        WhiBoTreeClassifier().fit(_with_missing(X_BC), Y_BC)


@pytest.mark.parametrize("strategy", ["impute", "majority", "c45", "surrogate"])
def test_missing_categories(strategy):
    rng = np.random.default_rng(1)
    df = pd.DataFrame({"c": rng.choice(["a", "b", "c", None], 600), "n": rng.normal(size=600)})
    y = ((df.c == "a") ^ (df.n > 0)).astype(int)
    clf = WhiBoTreeClassifier(missing_values=strategy, categorical_split="multiway").fit(df, y)
    assert clf.score(df, y) > 0.7


def test_surrogates_are_found_for_correlated_features():
    rng = np.random.default_rng(0)
    a = rng.normal(size=500)
    X = np.column_stack([a, a + rng.normal(scale=0.1, size=500), rng.normal(size=500)])
    y = (a > 0).astype(int)
    clf = WhiBoTreeClassifier(missing_values="surrogate", max_depth=1).fit(X, y)
    assert clf.tree_.surrogates[0][0] == 1 - clf.tree_.feature
    X_test = X.copy()
    X_test[:, clf.tree_.feature] = np.nan
    assert clf.score(X_test, y) > 0.9


def test_c45_distributes_missing_cases():
    X = np.array([[0.0], [1.0], [2.0], [3.0], [np.nan]])
    y = np.array([0, 0, 1, 1, 1])
    clf = WhiBoTreeClassifier(missing_values="c45").fit(X, y)
    proba = clf.predict_proba(np.array([[np.nan]]))
    assert 0 < proba[0, 0] < 1


# ---------------------------------------------------------------------------
# Weights
# ---------------------------------------------------------------------------

def test_sample_weight_matches_sklearn_structure():
    X, y = make_classification(800, 6, random_state=0)
    w = np.random.default_rng(0).uniform(0.5, 2.0, len(y))
    for engine in ("numpy", "auto"):
        ours = WhiBoTreeClassifier(engine=engine, max_depth=4).fit(X, y, sample_weight=w)
        theirs = DecisionTreeClassifier(max_depth=4, random_state=0).fit(X, y, sample_weight=w)
        assert (ours.predict(X) == theirs.predict(X)).mean() > 0.99


def test_integer_weights_equal_repetition():
    X, y = X_IRIS, Y_IRIS
    w = np.random.default_rng(0).integers(1, 3, len(y))
    a = WhiBoTreeClassifier(split_evaluation="gain_ratio").fit(X, y, sample_weight=w)
    b = WhiBoTreeClassifier(split_evaluation="gain_ratio").fit(np.repeat(X, w, 0), np.repeat(y, w))
    assert np.array_equal(a.predict(X), b.predict(X))


def test_class_weight_balanced_favours_minority():
    X, y = make_classification(2000, 8, weights=[0.95], flip_y=0.05, random_state=0)
    plain = WhiBoTreeClassifier(max_depth=3).fit(X, y)
    balanced = WhiBoTreeClassifier(max_depth=3, class_weight="balanced").fit(X, y)
    assert (balanced.predict(X) == 1).sum() > (plain.predict(X) == 1).sum()


def test_numba_and_numpy_agree_with_weights():
    pytest.importorskip("numba")
    X, y = make_classification(1500, 8, n_classes=3, n_informative=5, random_state=2)
    w = np.random.default_rng(1).uniform(0.1, 3.0, len(y))
    for crit in ("gini", "gain_ratio", "chi_square", "information_gain", "distance"):
        a = WhiBoTreeClassifier(split_evaluation=crit, engine="numpy").fit(X, y, sample_weight=w)
        b = WhiBoTreeClassifier(split_evaluation=crit, engine="numba").fit(X, y, sample_weight=w)
        assert a.export_text() == b.export_text()


# ---------------------------------------------------------------------------
# Presets and catalogue
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("preset", sorted(TREE_PRESETS))
def test_presets_fit(preset):
    clf = WhiBoTreeClassifier.from_preset(preset, random_state=0)
    assert cross_val_score(clf, X_BC, Y_BC, cv=3).mean() > 0.85


def test_registries_are_catalogued():
    for registry in (ATTRIBUTE_SELECTION, LEAF_LABEL, NUMERICAL_SPLIT, PRUNING, SPLIT_EVALUATION):
        assert registry.family == "tree"
        for info in registry:
            assert info.description and info.source and info.reference


def test_search_space_covers_new_sub_problems():
    from pywhibo.search import search_space_from_catalogue

    names = {g.name for g in search_space_from_catalogue(WhiBoTreeClassifier())}
    assert {"attribute_selection", "numerical_split", "leaf_label", "split_evaluation",
            "pruning", "max_depth"} <= names
    assert "missing_values" not in names


# ---------------------------------------------------------------------------
# Regressor
# ---------------------------------------------------------------------------

X_D, Y_D = load_diabetes(return_X_y=True)


def test_regressor_matches_sklearn():
    ours = WhiBoTreeRegressor(max_depth=5).fit(X_D, Y_D)
    theirs = DecisionTreeRegressor(max_depth=5, random_state=0).fit(X_D, Y_D)
    assert np.allclose(ours.predict(X_D), theirs.predict(X_D))


@pytest.mark.parametrize("params", [
    dict(criterion="friedman_mse"), dict(criterion="poisson"), dict(criterion="anova_f"),
    dict(leaf_prediction="median"), dict(pruning="cv_cost_complexity", random_state=0),
    dict(pruning="reduced_error", random_state=0), dict(pruning="cost_complexity", ccp_alpha=50.0),
    dict(numerical_split="quantile"), dict(numerical_split="random", random_state=0),
    dict(max_leaf_nodes=10), dict(stop_alpha=0.01), dict(attribute_selection="random",
                                                         random_state=0),
])
def test_regressor_components(params):
    score = cross_val_score(WhiBoTreeRegressor(**params), X_D, Y_D, cv=3).mean()
    assert score > -0.6  # an unpruned regression tree scores about -0.2 on diabetes


@pytest.mark.parametrize("strategy", ["impute", "majority", "c45", "surrogate"])
def test_regressor_missing_values(strategy):
    reg = WhiBoTreeRegressor(missing_values=strategy, max_depth=4)
    assert cross_val_score(reg, _with_missing(X_D, 0.1), Y_D, cv=3).mean() > 0.0


def test_regressor_categorical_binary_is_exact():
    rng = np.random.default_rng(0)
    df = pd.DataFrame({"c": rng.choice(list("abcdefghijkl"), 1000)})
    means = {k: i % 3 for i, k in enumerate("abcdefghijkl")}
    y = df.c.map(means).to_numpy() + rng.normal(scale=0.1, size=1000)
    reg = WhiBoTreeRegressor(max_depth=2).fit(df, y)
    assert reg.score(df, y) > 0.98
    assert "in {" in reg.export_text()


def test_regressor_describe():
    from pywhibo.catalogue import describe

    text = describe(WhiBoTreeRegressor(pruning="cost_complexity"))
    assert "squared_error" in text and "cost_complexity" in text


def test_cv_cost_complexity_keeps_a_dominant_root_split():
    # Regression test: the root-only tree must be scored as such. Fold trees whose root
    # collapses at a slightly larger alpha than the full tree's used to make "prune to the
    # root" look as good as the root split, so the 1-SE rule chose a single leaf.
    from sklearn.model_selection import StratifiedKFold

    train, test = next(iter(StratifiedKFold(3).split(X_BC, Y_BC)))
    clf = WhiBoTreeClassifier.from_preset("oc1", random_state=0).fit(X_BC[train], Y_BC[train])
    assert clf.get_n_leaves() >= 2
    assert clf.score(X_BC[test], Y_BC[test]) > 0.9
