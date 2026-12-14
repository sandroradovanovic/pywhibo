"""Tests of oblique (multivariate) splits."""

import numpy as np
import pandas as pd
import pytest
from sklearn.datasets import load_breast_cancer, load_diabetes, load_iris
from sklearn.model_selection import cross_val_score

from pywhibo import ComponentSearchCV, catalogue
from pywhibo.tree import (
    OBLIQUE_SPLIT,
    OBLIQUE_SPLIT_REG,
    ObliqueProblem,
    WhiBoTreeClassifier,
    WhiBoTreeRegressor,
    gini,
)
from pywhibo.tree._pruning import iter_nodes

CLASSIFIER_COMPONENTS = ["cart_lc", "oc1", "householder", "lda", "logistic", "random_projection"]
REGRESSOR_COMPONENTS = ["cart_lc", "oc1", "linear", "random_projection"]


def _rotated(n=400, seed=0):
    """Two classes separated by the diagonal x0 + x1 = 0: one oblique split, many axis ones."""
    X = np.random.default_rng(seed).uniform(-1, 1, (n, 2))
    return X, (X[:, 0] + X[:, 1] > 0).astype(int)


def _oblique_nodes(tree):
    return [node for node in iter_nodes(tree.tree_) if node.oblique is not None]


# ---------------------------------------------------------------------------
# Registries and catalogue
# ---------------------------------------------------------------------------


def test_registries():
    assert sorted(OBLIQUE_SPLIT.names()) == sorted(CLASSIFIER_COMPONENTS)
    assert sorted(OBLIQUE_SPLIT_REG.names()) == sorted(REGRESSOR_COMPONENTS)
    assert OBLIQUE_SPLIT.optional and OBLIQUE_SPLIT.parameter == "oblique_split"
    assert OBLIQUE_SPLIT.canonical("HHCART") == "householder"
    names = {c.name for c in catalogue("tree", "create split (oblique)")}
    assert names == set(CLASSIFIER_COMPONENTS)


def test_default_is_axis_parallel():
    X, y = load_iris(return_X_y=True)
    default = WhiBoTreeClassifier().fit(X, y)
    assert not _oblique_nodes(default)
    assert default.export_text() == WhiBoTreeClassifier(oblique_split=None).fit(X, y).export_text()


# ---------------------------------------------------------------------------
# Every component finds the diagonal
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("component", CLASSIFIER_COMPONENTS)
def test_classifier_components_find_diagonal(component):
    X, y = _rotated()
    axis = WhiBoTreeClassifier().fit(X, y)
    clf = WhiBoTreeClassifier(oblique_split=component, random_state=0).fit(X, y)
    assert _oblique_nodes(clf)
    assert clf.get_n_leaves() < axis.get_n_leaves()
    X_test, y_test = _rotated(seed=1)
    assert clf.score(X_test, y_test) >= 0.95


@pytest.mark.parametrize("component", ["oc1", "cart_lc", "lda"])
def test_root_split_is_the_diagonal(component):
    X, y = _rotated()
    root = WhiBoTreeClassifier(oblique_split=component, random_state=0).fit(X, y).tree_
    features, coef, shares = root.oblique
    assert sorted(features.tolist()) == [0, 1]
    ratio = coef[0] / coef[1]
    assert 0.8 < ratio < 1.25  # x0 + x1 <= t, up to the margin between the classes
    assert np.isclose(shares.sum(), 1.0)
    assert root.n_samples == len(y) and len(root.children) == 2
    if component != "cart_lc":  # CART-LC's coordinate search may stop just short of it
        assert [c.n_samples for c in root.children] == [float((y == 0).sum()),
                                                        float((y == 1).sum())]


@pytest.mark.parametrize("component", REGRESSOR_COMPONENTS)
def test_regressor_components(component):
    rng = np.random.default_rng(0)
    X = rng.uniform(-1, 1, (300, 3))
    y = np.where(X[:, 0] - X[:, 1] > 0, 5.0, -5.0) + 0.01 * rng.standard_normal(300)
    axis = WhiBoTreeRegressor(max_depth=2).fit(X, y)
    reg = WhiBoTreeRegressor(oblique_split=component, max_depth=2, random_state=0).fit(X, y)
    assert _oblique_nodes(reg)
    assert reg.score(X, y) > axis.score(X, y)


def test_regressor_rejects_classification_components():
    with pytest.raises(ValueError, match="Unknown component"):
        WhiBoTreeRegressor(oblique_split="householder").fit(np.zeros((4, 2)), np.arange(4.0))


# ---------------------------------------------------------------------------
# The split itself
# ---------------------------------------------------------------------------


def test_routing_matches_coefficients():
    X, y = load_breast_cancer(return_X_y=True)
    clf = WhiBoTreeClassifier(oblique_split="lda", max_depth=3).fit(X, y)
    node = _oblique_nodes(clf)[0]
    features, coef, _ = node.oblique
    expected = (X[:, features] @ coef > node.threshold).astype(int)
    assert np.array_equal(node.branch(X), expected)


def test_oblique_split_must_beat_axis_split():
    # The classes are split exactly by x0: an oblique split cannot do better, so none is used.
    rng = np.random.default_rng(0)
    X = rng.uniform(-1, 1, (200, 3))
    y = (X[:, 0] > 0.1).astype(int)
    clf = WhiBoTreeClassifier(oblique_split="oc1", random_state=0).fit(X, y)
    assert not _oblique_nodes(clf) and clf.get_n_leaves() == 2


@pytest.mark.parametrize("component", ["oc1", "lda", "random_projection"])
def test_max_oblique_features(component):
    X, y = load_breast_cancer(return_X_y=True)
    clf = WhiBoTreeClassifier(oblique_split=component, max_oblique_features=2, max_depth=4,
                              random_state=0).fit(X, y)
    nodes = _oblique_nodes(clf)
    assert nodes and all(len(n.oblique[0]) == 2 for n in nodes)


def test_scale_invariance():
    # Standardisation at the node makes the tree independent of feature units.
    X, y = _rotated()
    a = WhiBoTreeClassifier(oblique_split="cart_lc").fit(X, y)
    scale = np.array([1000.0, 0.001])
    b = WhiBoTreeClassifier(oblique_split="cart_lc").fit(X * scale, y)
    assert np.array_equal(a.predict(X), b.predict(X * scale))
    assert a.get_n_leaves() == b.get_n_leaves()


def test_seed_reproducibility():
    X, y = load_breast_cancer(return_X_y=True)
    a = WhiBoTreeClassifier(oblique_split="oc1", random_state=3, max_depth=4).fit(X, y)
    b = WhiBoTreeClassifier(oblique_split="oc1", random_state=3, max_depth=4).fit(X, y)
    assert a.export_text() == b.export_text()


def test_line_search_is_exact():
    # The exact line search must match a brute-force scan of the threshold.
    X, y = _rotated(n=60, seed=4)
    stats = np.eye(2)[y]
    problem = ObliqueProblem(X, y, np.ones(len(y)), stats, stats.sum(axis=0), gini, 1, True, 2)
    score, h = problem.best_threshold(np.array([1.0, 0.5]))
    projection = X @ np.array([1.0, 0.5])
    values = np.sort(projection)
    brute = max(problem.score(np.array([1.0, 0.5, t]))
                for t in (values[:-1] + values[1:]) / 2)
    assert np.isclose(score, brute)
    assert np.isclose(problem.score(h), score)


def test_coordinate_search_never_worsens():
    X, y = load_iris(return_X_y=True)
    Z = (X - X.mean(axis=0)) / X.std(axis=0)
    stats = np.eye(3)[y]
    problem = ObliqueProblem(Z, y, np.ones(len(y)), stats, stats.sum(axis=0), gini, 1, True, 3)
    rng = np.random.RandomState(0)
    for _ in range(5):
        start = problem.random_hyperplane(rng)
        score, h = problem.coordinate_search(start)
        assert score >= problem.score(start)
        assert np.isclose(problem.score(h), score)


# ---------------------------------------------------------------------------
# Interplay with the rest of the tree
# ---------------------------------------------------------------------------


def test_export_text_shows_combination():
    X, y = _rotated()
    text = WhiBoTreeClassifier(oblique_split="lda").fit(X, y).export_text(
        feature_names=["a", "b"], decimals=3)
    first = text.splitlines()[0]
    assert "*a" in first and "*b" in first and "<=" in first


def test_feature_importances_shared():
    X, y = _rotated()
    clf = WhiBoTreeClassifier(oblique_split="lda", max_depth=1).fit(X, y)
    imp = clf.feature_importances_
    assert np.isclose(imp.sum(), 1.0) and imp.min() > 0.3


def test_categorical_features_are_not_combined():
    X, y = _rotated()
    df = pd.DataFrame({"a": X[:, 0], "b": X[:, 1], "c": np.where(y == 1, "u", "v")})
    df.loc[::7, "c"] = "w"
    clf = WhiBoTreeClassifier(oblique_split="oc1", random_state=0).fit(df, y)
    for node in _oblique_nodes(clf):
        assert 2 not in node.oblique[0].tolist()
    assert clf.score(df, y) == 1.0


@pytest.mark.parametrize("missing", ["impute", "majority", "c45", "surrogate"])
def test_missing_values(missing):
    X, y = load_breast_cancer(return_X_y=True)
    X = X.copy()
    X[np.random.default_rng(0).random(X.shape) < 0.05] = np.nan
    clf = WhiBoTreeClassifier(oblique_split="lda", missing_values=missing, max_depth=4)
    assert cross_val_score(clf, X, y, cv=3).mean() > 0.85


@pytest.mark.parametrize("pruning", ["error_based", "reduced_error", "cv_cost_complexity"])
def test_pruning(pruning):
    X, y = load_breast_cancer(return_X_y=True)
    full = WhiBoTreeClassifier(oblique_split="lda", random_state=0).fit(X, y)
    pruned = WhiBoTreeClassifier(oblique_split="lda", pruning=pruning, random_state=0).fit(X, y)
    assert pruned.get_n_leaves() <= full.get_n_leaves()


def test_max_leaf_nodes():
    X, y = load_breast_cancer(return_X_y=True)
    clf = WhiBoTreeClassifier(oblique_split="lda", max_leaf_nodes=4).fit(X, y)
    assert clf.get_n_leaves() <= 4


@pytest.mark.parametrize("preset", ["cart_lc", "oc1", "hhcart"])
def test_presets(preset):
    X, y = load_iris(return_X_y=True)
    clf = WhiBoTreeClassifier.from_preset(preset, random_state=0)
    assert clf.oblique_split is not None
    assert cross_val_score(clf, X, y, cv=5).mean() > 0.9


def test_oblique_helps_on_breast_cancer():
    X, y = load_breast_cancer(return_X_y=True)
    axis = cross_val_score(WhiBoTreeClassifier(random_state=0), X, y, cv=5).mean()
    oblique = cross_val_score(WhiBoTreeClassifier(oblique_split="lda", random_state=0),
                              X, y, cv=5).mean()
    assert oblique > axis


def test_regression_on_diabetes():
    X, y = load_diabetes(return_X_y=True)
    axis = cross_val_score(WhiBoTreeRegressor(max_depth=3), X, y, cv=5).mean()
    oblique = cross_val_score(WhiBoTreeRegressor(oblique_split="linear", max_depth=3),
                              X, y, cv=5).mean()
    assert oblique > axis


def test_custom_component():
    calls = []

    def diagonal(problem, rng, init=None, **options):
        calls.append(problem.d)
        return [np.append(np.ones(problem.d), 0.0)]

    X, y = _rotated()
    clf = WhiBoTreeClassifier(oblique_split=diagonal).fit(X, y)
    assert calls and calls[0] == 2
    assert clf.tree_.oblique is not None and clf.score(X, y) == 1.0


def test_invalid_parameters():
    X, y = _rotated(n=40)
    with pytest.raises(ValueError, match="oblique_trials"):
        WhiBoTreeClassifier(oblique_split="oc1", oblique_trials=0).fit(X, y)
    with pytest.raises(ValueError, match="max_oblique_features"):
        WhiBoTreeClassifier(oblique_split="oc1", max_oblique_features=0).fit(X, y)
    with pytest.raises(ValueError, match="Unknown component"):
        WhiBoTreeClassifier(oblique_split="nope").fit(X, y)


def test_component_search_includes_oblique_gene():
    from pywhibo.search import search_space_from_catalogue

    genes = {g.name: g for g in search_space_from_catalogue(WhiBoTreeClassifier())}
    gene = genes["oblique_split"]
    assert None in gene.alleles and "oc1" in gene.alleles
    X, y = load_iris(return_X_y=True)
    search = ComponentSearchCV(WhiBoTreeClassifier(random_state=0),
                               search_space={"oblique_split": [None, "lda", "cart_lc"]},
                               population_size=4, n_generations=2, cv=3, random_state=0)
    search.fit(X, y)
    assert search.best_params_["oblique_split"] in (None, "lda", "cart_lc")
