"""Newton components of the regression tree (gradient boosting, XGBoost):
newton_gain, the newton leaf, min_weight_leaf and critical_gain pruning."""

import numpy as np
import pytest
from sklearn.datasets import load_iris

from pywhibo import WhiBoTreeClassifier, WhiBoTreeRegressor
from pywhibo.tree._pruning import iter_nodes
from pywhibo.tree._regression import newton_gain, newton_leaf


def _stats(y, w):
    return np.array([w.sum(), (w * y).sum(), (w * y * y).sum()])


@pytest.fixture(scope="module")
def data():
    rng = np.random.default_rng(3)
    X = rng.random((400, 5))
    y = 3 * X[:, 0] + np.cos(5 * X[:, 2]) + 0.5 * rng.standard_normal(400)
    w = rng.uniform(0.2, 3.0, 400)
    return X, y, w


def _near_xor():
    a = np.linspace(0.01, 0.99, 20)
    X = np.array([(u, v) for u in a for v in a])
    y = ((X[:, 0] > 0.44) ^ (X[:, 1] > 0.5)).astype(float)
    return X, y


def _newton_tree(**kw):
    return WhiBoTreeRegressor(criterion="newton_gain", leaf_prediction="newton", **kw)


# ---------------------------------------------------------------------------
# Components
# ---------------------------------------------------------------------------


def test_newton_gain_by_hand():
    rng = np.random.default_rng(0)
    g, h = rng.standard_normal(10), rng.uniform(0.5, 2.0, 10)
    y, w = -g / h, h
    left, right = np.arange(4), np.arange(4, 10)
    parent = _stats(y, w)
    children = np.array([[_stats(y[left], w[left]), _stats(y[right], w[right])]])
    lam, alpha = 1.5, 0.3

    def score(G, H):
        t = np.sign(G) * max(abs(G) - alpha, 0.0)
        return t**2 / (H + lam)

    expected = (score(g[left].sum(), h[left].sum()) + score(g[right].sum(), h[right].sum())
                - score(g.sum(), h.sum()))
    assert newton_gain(parent, children, reg_lambda=lam, reg_alpha=alpha)[0] == pytest.approx(
        expected)
    assert newton_gain.absolute_gain


def test_newton_leaf_by_hand():
    g, h = np.array([0.5, -2.0, 1.0]), np.array([1.0, 2.0, 0.5])
    G, H = g.sum(), h.sum()
    assert newton_leaf(-g / h, h, reg_lambda=2.0) == pytest.approx(-G / (H + 2.0))
    assert newton_leaf(-g / h, h, reg_lambda=0.0, reg_alpha=0.25) == pytest.approx(
        -(G + 0.25) / H)  # G < 0: soft threshold moves it up by alpha
    assert newton_leaf(-g / h, h, reg_alpha=10.0) == 0.0
    assert newton_leaf(np.zeros(0), np.zeros(0)) == 0.0


def test_unregularized_newton_tree_is_the_mean_tree(data):
    X, y, w = data
    newton = _newton_tree(max_depth=4).fit(X, y, sample_weight=w)
    mean = WhiBoTreeRegressor(criterion="squared_error", max_depth=4).fit(X, y, sample_weight=w)
    # Without regularization the Newton gain is the absolute squared-error reduction.
    assert np.allclose(newton.predict(X), mean.predict(X))


# ---------------------------------------------------------------------------
# Parity with XGBoost (one tree, squared error, exact splits)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("params", [
    {"max_depth": 1, "reg_lambda": 1.0, "min_child_weight": 1},
    {"max_depth": 3, "reg_lambda": 1.0, "min_child_weight": 1},
    {"max_depth": 6, "reg_lambda": 1.0, "reg_alpha": 2.0, "min_child_weight": 1},
    {"max_depth": 6, "reg_lambda": 0.5, "min_child_weight": 8},
    {"max_depth": 4, "reg_lambda": 3.0, "reg_alpha": 0.5, "min_child_weight": 20, "gamma": 1.0},
])
def test_one_tree_matches_xgboost(data, params):
    xgb = pytest.importorskip("xgboost")
    X, y, w = data
    reference = xgb.XGBRegressor(n_estimators=1, tree_method="exact", learning_rate=1.0,
                                 base_score=0.0, **params).fit(X, y, sample_weight=w)
    ours = _newton_tree(max_depth=params["max_depth"], reg_lambda=params["reg_lambda"],
                        reg_alpha=params.get("reg_alpha", 0.0),
                        min_weight_leaf=params["min_child_weight"],
                        pruning="critical_gain", critical_gain=params.get("gamma", 0.0))
    ours.fit(X, y, sample_weight=w)
    # xgboost computes in float32
    assert np.abs(reference.predict(X) - ours.predict(X)).max() < 1e-5


@pytest.mark.parametrize("gamma", [0.0, 3.0, 200.0])
def test_critical_gain_is_exact_xgboost_gamma(gamma):
    xgb = pytest.importorskip("xgboost")
    X, y = _near_xor()
    reference = xgb.XGBRegressor(n_estimators=1, tree_method="exact", max_depth=2,
                                 learning_rate=1.0, base_score=0.0, reg_lambda=1.0,
                                 gamma=gamma).fit(X, y)
    ours = _newton_tree(max_depth=2, reg_lambda=1.0, min_weight_leaf=1,
                        pruning="critical_gain", critical_gain=gamma).fit(X, y)
    assert np.abs(reference.predict(X) - ours.predict(X)).max() < 1e-5


# ---------------------------------------------------------------------------
# critical_gain (post-pruning) versus min_gain (stop)
# ---------------------------------------------------------------------------


def test_critical_gain_keeps_a_weak_split_above_strong_ones():
    X, y = _near_xor()
    grown = _newton_tree(max_depth=2, reg_lambda=1.0).fit(X, y)
    root_gain = grown.tree_.score
    child_gain = min(c.score for c in grown.tree_.children)
    assert root_gain < child_gain
    between = (root_gain + child_gain) / 2
    pruned = _newton_tree(max_depth=2, reg_lambda=1.0, pruning="critical_gain",
                          critical_gain=between).fit(X, y)
    stopped = _newton_tree(max_depth=2, reg_lambda=1.0, min_gain=between).fit(X, y)
    assert pruned.get_n_leaves() == 4
    assert stopped.get_n_leaves() == 1
    above = _newton_tree(max_depth=2, reg_lambda=1.0, pruning="critical_gain",
                         critical_gain=2 * child_gain).fit(X, y)
    assert above.get_n_leaves() == 1


def test_critical_gain_in_the_classification_tree():
    X, y = load_iris(return_X_y=True)
    full = WhiBoTreeClassifier(random_state=0).fit(X, y)
    pruned = WhiBoTreeClassifier(pruning="critical_gain", critical_gain=0.05,
                                 random_state=0).fit(X, y)
    assert pruned.get_n_leaves() < full.get_n_leaves()
    for node in iter_nodes(pruned.tree_):
        if not node.is_leaf and all(c.is_leaf for c in node.children):
            assert node.score >= 0.05


# ---------------------------------------------------------------------------
# min_weight_leaf
# ---------------------------------------------------------------------------


def _leaf_weights(tree):
    return [node.counts[0] if not tree._is_classifier_tree else node.counts.sum()
            for node in iter_nodes(tree.tree_) if node.is_leaf]


@pytest.mark.parametrize("engine", ["numpy", "auto"])
def test_min_weight_leaf_classifier(engine):
    X, y = load_iris(return_X_y=True)
    w = np.random.default_rng(0).uniform(0.1, 1.0, len(y))
    tree = WhiBoTreeClassifier(min_weight_leaf=5.0, engine=engine).fit(X, y, sample_weight=w)
    assert min(_leaf_weights(tree)) >= 5.0
    assert tree.get_n_leaves() < WhiBoTreeClassifier(engine=engine).fit(
        X, y, sample_weight=w).get_n_leaves()


@pytest.mark.parametrize("kw", [{}, {"numerical_split": "quantile"},
                                {"max_leaf_nodes": 12}])
def test_min_weight_leaf_regressor(data, kw):
    X, y, w = data
    tree = WhiBoTreeRegressor(min_weight_leaf=40.0, **kw).fit(X, y, sample_weight=w)
    assert min(_leaf_weights(tree)) >= 40.0


# ---------------------------------------------------------------------------
# Absolute gains: best-first growth and importances
# ---------------------------------------------------------------------------


def test_best_first_growth_with_absolute_gain(data):
    X, y, w = data
    tree = _newton_tree(max_leaf_nodes=10, reg_lambda=1.0).fit(X, y, sample_weight=w)
    assert tree.get_n_leaves() == 10
    assert tree.feature_importances_.sum() == pytest.approx(1.0)
    # the strongest feature of the target dominates
    assert tree.feature_importances_.argmax() in (0, 2)


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("kw", [{"reg_lambda": -1.0}, {"reg_alpha": -0.1},
                                {"reg_lambda": np.inf}, {"min_weight_leaf": -1.0},
                                {"critical_gain": np.nan}])
def test_parameters_are_validated(data, kw):
    X, y, _ = data
    with pytest.raises(ValueError):
        WhiBoTreeRegressor(**kw).fit(X, y)


def test_classifier_validates_min_weight_leaf():
    X, y = load_iris(return_X_y=True)
    with pytest.raises(ValueError):
        WhiBoTreeClassifier(min_weight_leaf=-1).fit(X, y)


def test_components_are_in_the_catalogue():
    from pywhibo import search_space_from_catalogue

    genes = {g.name: g for g in search_space_from_catalogue(WhiBoTreeRegressor())}
    criterion = genes["criterion"]
    assert "newton_gain" in criterion.alleles
    assert "reg_lambda" in criterion.conditional[criterion.alleles.index("newton_gain")]
    assert "newton" in genes["leaf_prediction"].alleles
    assert "critical_gain" in genes["pruning"].alleles
