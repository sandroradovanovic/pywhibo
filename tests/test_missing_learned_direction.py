"""missing_values="learned_direction" (XGBoost's sparsity-aware split finding)."""

import numpy as np
import pytest
from sklearn.utils import get_tags

from pywhibo import (
    WhiBoEnsembleClassifier,
    WhiBoEnsembleRegressor,
    WhiBoTreeClassifier,
    WhiBoTreeRegressor,
)
from pywhibo.tree._components import MISSING_VALUES
from pywhibo.tree._pruning import iter_nodes
from pywhibo.tree._regression import MISSING_VALUES_REG

NEWTON = {"criterion": "newton_gain", "leaf_prediction": "newton", "reg_lambda": 1.0,
          "missing_values": "learned_direction"}


def _data(seed=0, n=300, d=5, frac=0.2, dense=(4,)):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, d))
    f = X[:, 0] + np.sin(2 * X[:, 1]) + 0.5 * X[:, 2] * X[:, 3]
    y = f + 0.3 * rng.normal(size=n)
    X[rng.random((n, d)) < frac] = np.nan
    for j in dense:  # columns without any missing value
        X[:, j] = rng.normal(size=n)
    Xt = rng.normal(size=(200, d))
    Xt[rng.random((200, d)) < 0.3] = np.nan
    return X, y, f, Xt, rng.uniform(0.5, 2.0, size=n)


def test_registered_for_both_trees():
    assert MISSING_VALUES.canonical("sparsity_aware") == "learned_direction"
    assert "learned_direction" in MISSING_VALUES_REG


@pytest.mark.parametrize("depth", [1, 2, 3, 5])
def test_one_tree_matches_xgboost_with_missing_values(depth):
    xgb = pytest.importorskip("xgboost")
    X, y, _, Xt, _ = _data()
    ref = xgb.XGBRegressor(n_estimators=1, max_depth=depth, learning_rate=1.0, reg_lambda=1.0,
                           min_child_weight=0, tree_method="exact", base_score=0.0).fit(X, y)
    tree = WhiBoTreeRegressor(max_depth=depth, **NEWTON).fit(X, y)
    # xgboost computes in float32; the new data has missing values in every column,
    # including the one without missing values in training.
    np.testing.assert_allclose(tree.predict(X), ref.predict(X), atol=1e-5)
    np.testing.assert_allclose(tree.predict(Xt), ref.predict(Xt), atol=1e-5)


def test_complete_training_data_sends_missing_values_left():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(200, 3))
    y = X[:, 0] + 0.1 * rng.normal(size=200)
    tree = WhiBoTreeRegressor(max_depth=3, **NEWTON).fit(X, y)
    assert all(node.default_child == 0 for node in iter_nodes(tree.tree_) if not node.is_leaf)
    probe = np.array([[np.nan, 0.0, 0.0]])
    root = tree.tree_
    assert root.route(probe)[0] == 0


def test_known_versus_missing_split():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(200, 2))
    missing = rng.random(200) < 0.5
    X[missing, 0] = np.nan
    y = np.where(missing, 5.0, 0.0) + 0.01 * rng.normal(size=200)
    tree = WhiBoTreeRegressor(max_depth=1, **NEWTON).fit(X, y)
    root = tree.tree_
    top = np.nanmax(X[:, 0])
    assert root.feature == 0 and root.default_child == 1
    assert root.threshold == pytest.approx(top + abs(top) + 1e-6)
    np.testing.assert_allclose(tree.predict(X[missing]), tree.predict(X[missing])[0])
    assert tree.predict(X[missing]).mean() > 4.0 > tree.predict(X[~missing]).mean()


def test_direction_is_learned_not_largest_branch():
    # The missing values belong with the small high-y branch: majority sends them to the
    # large branch, learned_direction to the one that fits them.
    rng = np.random.default_rng(1)
    x = rng.uniform(0, 10, size=300)
    y = (x > 8).astype(float)
    miss = rng.random(300) < 0.2
    y[miss] = 1.0
    X = x[:, None].copy()
    X[miss, 0] = np.nan
    learned = WhiBoTreeRegressor(max_depth=1, **NEWTON).fit(X, y)
    majority = WhiBoTreeRegressor(max_depth=1, criterion="newton_gain",
                                  leaf_prediction="newton", reg_lambda=1.0,
                                  missing_values="majority").fit(X, y)
    nan = np.array([[np.nan]])
    assert learned.predict(nan)[0] > 0.5 > majority.predict(nan)[0]


def test_classifier_tree_and_categorical_features():
    rng = np.random.default_rng(0)
    n = 300
    color = rng.choice(np.array(["red", "green", "blue"], dtype=object), size=n)
    y = (color == "red").astype(int)
    miss = rng.random(n) < 0.15
    y[miss] = 1  # missing colors behave like red
    color[miss] = None
    X = np.column_stack([color, rng.normal(size=n)]).astype(object)
    clf = WhiBoTreeClassifier(categorical_features=[0], max_depth=1,
                              missing_values="learned_direction").fit(X, y)
    root = clf.tree_
    assert root.feature == 0
    red_branch = int(root.lut[list(clf.categories_[0]).index("red")])
    assert root.default_child == red_branch
    assert clf.score(X, y) == 1.0
    Xn = X.copy()
    Xn[:5, 1] = np.nan
    WhiBoTreeClassifier(missing_values="learned_direction", categorical_features=[0],
                        max_depth=3).fit(Xn, y).predict(Xn)


def test_learned_direction_with_class_counts_tree():
    X, _, f, Xt, w = _data(frac=0.3)
    y = (f > 0).astype(int)
    clf = WhiBoTreeClassifier(max_depth=4, missing_values="learned_direction").fit(
        X, y, sample_weight=w)
    proba = clf.predict_proba(Xt)
    assert np.isfinite(proba).all()
    assert clf.score(X, y) > 0.75


ROUNDS = 30


@pytest.mark.parametrize("weighted", [False, True])
def test_xgboost_regressor_preset_matches_with_missing_values(weighted):
    xgb = pytest.importorskip("xgboost")
    X, y, _, Xt, w = _data(seed=1, n=400)
    sw = w if weighted else None
    ref = xgb.XGBRegressor(n_estimators=ROUNDS, max_depth=6, learning_rate=0.3,
                           tree_method="exact").fit(X, y, sample_weight=sw)
    ens = WhiBoEnsembleRegressor.from_preset("xgboost", n_estimators=ROUNDS).fit(
        X, y, sample_weight=sw)
    for k, pred in enumerate(ens.staged_predict(Xt)):
        np.testing.assert_allclose(pred, ref.predict(Xt, iteration_range=(0, k + 1)),
                                   atol=1e-4, err_msg=f"round {k + 1}")


@pytest.mark.parametrize("n_classes", [2, 3])
@pytest.mark.parametrize("weighted", [False, True])
def test_xgboost_classifier_preset_matches_with_missing_values(n_classes, weighted):
    xgb = pytest.importorskip("xgboost")
    X, _, f, Xt, w = _data(seed=1, n=400)
    y = (f > 0).astype(int) if n_classes == 2 else np.digitize(f, [-0.7, 0.7])
    sw = w if weighted else None
    ref = xgb.XGBClassifier(n_estimators=ROUNDS, max_depth=6, learning_rate=0.3,
                            tree_method="exact").fit(X, y, sample_weight=sw)
    ens = WhiBoEnsembleClassifier.from_preset("xgboost", n_estimators=ROUNDS).fit(
        X, y, sample_weight=sw)
    for k, proba in enumerate(ens.staged_predict_proba(Xt)):
        np.testing.assert_allclose(proba, ref.predict_proba(Xt, iteration_range=(0, k + 1)),
                                   atol=1e-5, err_msg=f"round {k + 1}")


def test_ensembles_accept_nan_only_when_members_do():
    X, y, f, _, _ = _data(frac=0.1)
    yc = (f > 0).astype(int)
    with pytest.raises(ValueError, match="NaN"):
        WhiBoEnsembleRegressor(n_estimators=3).fit(X, y)
    with pytest.raises(ValueError, match="NaN"):
        WhiBoEnsembleClassifier(n_estimators=3).fit(X, yc)
    rotated = WhiBoEnsembleRegressor(
        base_estimator=WhiBoTreeRegressor(missing_values="learned_direction"),
        feature_sampling="rotation", n_estimators=3)
    assert not get_tags(rotated).input_tags.allow_nan
    with pytest.raises(ValueError, match="NaN"):
        rotated.fit(X, y)

    bagged = WhiBoEnsembleClassifier(
        base_estimator=WhiBoTreeClassifier(missing_values="learned_direction"),
        n_estimators=5, random_state=0)
    assert get_tags(bagged).input_tags.allow_nan
    assert bagged.fit(X, yc).score(X, yc) > 0.8
    sub = WhiBoEnsembleRegressor.from_preset("xgboost", n_estimators=5,
                                             feature_sampling="random_subspace",
                                             random_state=0)
    assert np.isfinite(sub.fit(X, y).predict(X)).all()
    assert get_tags(WhiBoEnsembleClassifier.from_preset("xgboost")).input_tags.allow_nan
