"""Later gradient boosting components: binned splits, monotonic constraints, oblivious trees,
GOSS, DART and ordered boosting, and the lightgbm / catboost / dart presets."""

import numpy as np
import pytest
from sklearn.datasets import make_friedman1
from sklearn.tree import DecisionTreeRegressor

from pywhibo import (
    ComponentSearchCV,
    WhiBoEnsembleClassifier,
    WhiBoEnsembleRegressor,
    WhiBoTreeClassifier,
    WhiBoTreeRegressor,
    search_space_from_catalogue,
)
from pywhibo.ensemble._boosting import (
    BOOSTING,
    BOOSTING_REG,
    _ordered_values,
)
from pywhibo.ensemble._components import SAMPLING, goss
from pywhibo.ensemble._gradient import SAMPLING_REG
from pywhibo.tree import _numba
from pywhibo.tree._components import NUMERICAL_SPLIT
from pywhibo.tree._pruning import iter_nodes
from pywhibo.tree._regression import NUMERICAL_SPLIT_REG

NEWTON = {"criterion": "newton_gain", "leaf_prediction": "newton", "reg_lambda": 1.0}


def _data(n=600, d=5, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, d))
    y = X[:, 0] + np.sin(3 * X[:, 1]) - 0.5 * X[:, 2] + 0.3 * rng.normal(size=n)
    return X, y


def _signature(tree):
    return [(n.feature, n.threshold, n.default_child) for n in iter_nodes(tree.tree_)]


# ---------------------------------------------------------------------------
# Binned splits
# ---------------------------------------------------------------------------


def test_binned_is_registered():
    assert "binned" in NUMERICAL_SPLIT and "binned" in NUMERICAL_SPLIT_REG
    assert NUMERICAL_SPLIT.canonical("hist") == "binned"


@pytest.mark.parametrize("params", [{}, NEWTON, {"min_samples_leaf": 5}])
def test_binned_with_enough_bins_partitions_like_exact(params):
    X, y = _data(n=200)
    binned = WhiBoTreeRegressor(max_depth=5, numerical_split="binned", n_quantiles=1000,
                                **params).fit(X, y)
    exact = WhiBoTreeRegressor(max_depth=5, engine="numpy", **params).fit(X, y)
    np.testing.assert_array_equal(binned.predict(X), exact.predict(X))


def test_binned_thresholds_are_global_edges():
    X, y = _data()
    tree = WhiBoTreeRegressor(max_depth=6, numerical_split="binned", n_quantiles=8).fit(X, y)
    for node in iter_nodes(tree.tree_):
        if not node.is_leaf:
            assert len({n.threshold for n in iter_nodes(tree.tree_)
                        if not n.is_leaf and n.feature == node.feature}) <= 7
    assert tree.score(X, y) > 0.6


def test_binned_classifier_and_missing_values():
    X, y = _data()
    yc = (y > 0).astype(int)
    clf = WhiBoTreeClassifier(max_depth=5, numerical_split="binned", n_quantiles=32).fit(X, yc)
    assert clf.score(X, yc) > 0.8
    Xn = X.copy()
    Xn[np.random.default_rng(1).random(X.shape) < 0.1] = np.nan
    reg = WhiBoTreeRegressor(max_depth=5, numerical_split="binned", n_quantiles=32,
                             missing_values="learned_direction", **NEWTON).fit(Xn, y)
    assert np.isfinite(reg.predict(Xn)).all() and reg.score(Xn, y) > 0.5


# ---------------------------------------------------------------------------
# Monotonic constraints
# ---------------------------------------------------------------------------


def _assert_monotonic(model, cst, d=5, seed=0):
    rng = np.random.default_rng(seed)
    grid = np.linspace(-3, 3, 150)
    for base in rng.normal(size=(15, d)):
        for j, c in enumerate(cst):
            if c == 0:
                continue
            P = np.tile(base, (len(grid), 1))
            P[:, j] = grid
            steps = np.diff(model.predict(P))
            assert (c * steps >= -1e-12).all()


@pytest.mark.parametrize("params", [
    {},
    NEWTON,
    {"numerical_split": "binned", "n_quantiles": 32},
    {**NEWTON, "missing_values": "learned_direction"},
    {"max_leaf_nodes": 12, "max_depth": None},
])
def test_monotonic_tree(params):
    X, y = _data()
    if params.get("missing_values"):
        X = X.copy()
        X[np.random.default_rng(2).random(X.shape) < 0.1] = np.nan
    cst = [1, 0, -1, 0, 0]
    tree = WhiBoTreeRegressor(**{"max_depth": 6, **params}, monotonic_cst=cst).fit(X, y)
    _assert_monotonic(tree, cst)
    assert tree.score(X, y) > 0.5


@pytest.mark.skipif(not _numba.AVAILABLE, reason="numba is not installed")
def test_monotonic_engines_agree():
    X, y = _data()
    trees = [WhiBoTreeRegressor(max_depth=6, monotonic_cst=[1, 0, -1, 0, 0], engine=e).fit(X, y)
             for e in ("numpy", "numba")]
    assert _signature(trees[0]) == _signature(trees[1])


def test_monotonic_boosting():
    X, y = _data()
    cst = [1, 0, -1, 0, 0]
    reg = WhiBoEnsembleRegressor.from_preset(
        "xgboost", n_estimators=30, base_params={"monotonic_cst": cst}).fit(X, y)
    _assert_monotonic(reg, cst)


@pytest.mark.parametrize("params, message", [
    ({"monotonic_cst": [1, 0]}, "one value"),
    ({"monotonic_cst": [2, 0, 0, 0, 0]}, "one value"),
    ({"monotonic_cst": [1, 0, 0, 0, 0], "numerical_split": "quantile"}, "binary"),
    ({"monotonic_cst": [1, 0, 0, 0, 0], "leaf_prediction": "median"}, "leaf_prediction"),
    ({"monotonic_cst": [1, 0, 0, 0, 0], "oblivious": True, "max_depth": 3}, "oblivious"),
    ({"monotonic_cst": [1, 0, 0, 0, 0], "oblique_split": "lda"}, "oblique"),
])
def test_monotonic_validation(params, message):
    X, y = _data()
    with pytest.raises(ValueError, match=message):
        WhiBoTreeRegressor(**params).fit(X, y)


def test_monotonic_categorical_refused():
    X, y = _data()
    Xc = np.column_stack([np.where(X[:, 0] > 0, "a", "b").astype(object), X[:, 1:]])
    with pytest.raises(ValueError, match="numerical"):
        WhiBoTreeRegressor(categorical_features=[0], monotonic_cst=[1, 0, 0, 0, 0]).fit(Xc, y)


# ---------------------------------------------------------------------------
# Oblivious trees
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("params", [{}, NEWTON, {"numerical_split": "binned", "n_quantiles": 64},
                                    {**NEWTON, "numerical_split": "binned"}])
def test_oblivious_tree_is_symmetric(params):
    X, y = _data()
    tree = WhiBoTreeRegressor(max_depth=4, oblivious=True, **params).fit(X, y)
    levels = {}
    for node in iter_nodes(tree.tree_):
        if not node.is_leaf:
            levels.setdefault(node.depth, set()).add((node.feature, node.threshold))
    assert sorted(levels) == [0, 1, 2, 3]
    assert all(len(v) == 1 for v in levels.values())
    assert tree.get_n_leaves() == 16
    assert tree.score(X, y) > 0.5


def test_oblivious_empty_leaves_and_missing_values():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(300, 2))
    X[:, 1] = np.where(X[:, 0] > 0, 5.0, -5.0) + rng.normal(size=300) * 0.01  # tied to x0
    y = X[:, 0]
    tree = WhiBoTreeRegressor(max_depth=2, oblivious=True).fit(X, y)
    leaves = [n for n in iter_nodes(tree.tree_) if n.is_leaf]
    assert any(n.counts[0] == 0 for n in leaves)          # empty cells exist ...
    assert all(np.isfinite(n.value) for n in leaves)      # ... and inherit a value
    Xn = X.copy()
    Xn[:10, 0] = np.nan
    tree = WhiBoTreeRegressor(max_depth=2, oblivious=True, missing_values="majority").fit(Xn, y)
    assert tree.tree_.default_child == 0 and np.isfinite(tree.predict(Xn)).all()


@pytest.mark.parametrize("params, message", [
    ({"oblivious": True}, "max_depth"),
    ({"oblivious": True, "max_depth": 3, "max_leaf_nodes": 8}, "max_leaf_nodes"),
])
def test_oblivious_validation(params, message):
    X, y = _data()
    with pytest.raises(ValueError, match=message):
        WhiBoTreeRegressor(**params).fit(X, y)


# ---------------------------------------------------------------------------
# GOSS
# ---------------------------------------------------------------------------


def test_goss_sampling():
    rng = np.random.RandomState(0)
    y = np.zeros(1000)
    g = np.linspace(-1, 1, 1000)[:, None]
    idx, amp = goss(y, rng, gradients=g, hessians=np.ones_like(g), top_rate=0.2,
                    other_rate=0.1, iteration=20, learning_rate=0.1)
    assert len(idx) == 300 and len(np.unique(idx)) == 300
    top = np.argsort(-np.abs(g[:, 0]))[:200]
    assert set(top) <= set(idx)
    assert np.allclose(amp[np.isin(idx, top)], 1.0)
    assert np.allclose(amp[~np.isin(idx, top)], 8.0)  # (1 - 0.2) / 0.1
    idx, amp = goss(y, rng, gradients=g, iteration=3, learning_rate=0.1)  # warm-up rounds
    assert len(idx) == 1000 and np.all(amp == 1.0)
    with pytest.raises(ValueError, match="gradient boosting step"):
        goss(y, rng)
    assert "goss" in SAMPLING and "goss" in SAMPLING_REG


def test_goss_ensembles():
    X, y = _data()
    reg = WhiBoEnsembleRegressor.from_preset("lightgbm", sampling="goss", n_estimators=30,
                                             random_state=0).fit(X, y)
    assert reg.score(X, y) > 0.8
    clf = WhiBoEnsembleClassifier.from_preset("lightgbm", sampling="goss", n_estimators=20,
                                              random_state=0).fit(X, (y > 0).astype(int))
    assert clf.score(X, (y > 0).astype(int)) > 0.85
    with pytest.raises(ValueError, match="goss"):
        WhiBoEnsembleRegressor(sampling="goss").fit(X, y)
    with pytest.raises(ValueError, match="goss"):
        WhiBoEnsembleClassifier(sampling="goss").fit(X, (y > 0).astype(int))


# ---------------------------------------------------------------------------
# Boosting schemes
# ---------------------------------------------------------------------------


def test_scheme_registries():
    for registry in (BOOSTING, BOOSTING_REG):
        assert set(registry.names()) == {"plain", "dart", "ordered"}
        assert registry.canonical("catboost") == "ordered"


@pytest.mark.parametrize("scheme", ["plain", "dart", "ordered"])
@pytest.mark.parametrize("step", ["gradient", "treeboost", "newton"])
def test_schemes_keep_the_model_consistent(scheme, step):
    # The last training loss is the loss of the model's own predictions: DART's rescaling
    # of dropped trees and ordered boosting's final leaf values are what the model predicts.
    X, y = _data()
    reg = WhiBoEnsembleRegressor(reweighting=step, boosting=scheme, sampling="none",
                                 n_estimators=25, learning_rate=0.3, drop_rate=0.3,
                                 random_state=0).fit(X, y)
    np.testing.assert_allclose(reg.train_score_[-1], 0.5 * np.mean((y - reg.predict(X)) ** 2),
                               rtol=1e-10)
    assert reg.train_score_[-1] < reg.train_score_[0]
    yc = np.digitize(y, [-0.5, 0.5])
    clf = WhiBoEnsembleClassifier(reweighting=step, boosting=scheme, sampling="none",
                                  n_estimators=15, learning_rate=0.3, drop_rate=0.3,
                                  random_state=0).fit(X, yc)
    proba = clf.predict_proba(X)
    log_loss = -np.mean(np.log(proba[np.arange(len(yc)), yc]))
    np.testing.assert_allclose(clf.train_score_[-1], log_loss, rtol=1e-8)


def test_dart_rescales_dropped_trees():
    X, y = _data()
    reg = WhiBoEnsembleRegressor.from_preset("dart", n_estimators=20, drop_rate=0.5,
                                             random_state=0).fit(X, y)
    scales = np.array([r[0].scale for r in reg._boosting.rounds])
    assert scales[0] == pytest.approx(0.3) or scales.min() < 0.3
    assert (scales < 0.3 - 1e-12).any()          # earlier trees were dropped and shrunk
    plain = WhiBoEnsembleRegressor.from_preset("xgboost", n_estimators=20).fit(X, y)
    assert not np.allclose(reg.predict(X), plain.predict(X))


def test_dart_skip_drop_close_to_one_is_plain_boosting():
    X, y = _data()
    reg = WhiBoEnsembleRegressor.from_preset("dart", n_estimators=10, skip_drop=0.999999,
                                             random_state=0).fit(X, y)
    assert all(r[0].scale == pytest.approx(0.3) for r in reg._boosting.rounds)


def test_ordered_values_are_prefix_estimates():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(60, 2))
    target = rng.normal(size=60)
    weights = rng.uniform(0.5, 2.0, size=60)
    est = DecisionTreeRegressor(max_depth=2, random_state=0).fit(X, target)
    rank = rng.permutation(60)
    counts = rng.integers(0, 3, size=60).astype(float)
    values = _ordered_values(est, X, rank, counts, target, weights)
    leaves = est.apply(X)
    for i in range(60):
        before = (leaves == leaves[i]) & (rank < rank[i])
        s0 = (counts * weights)[before].sum()
        expected = (counts * weights * target)[before].sum() / s0 if s0 > 0 else 0.0
        assert values[i] == pytest.approx(expected)


def test_ordered_needs_apply_and_schemes_need_gradient_steps():
    from sklearn.neighbors import KNeighborsRegressor

    X, y = _data()
    with pytest.raises(ValueError, match="apply"):
        WhiBoEnsembleRegressor(base_estimator=KNeighborsRegressor(), reweighting="gradient",
                               boosting="ordered").fit(X, y)
    with pytest.raises(ValueError, match="gradient boosting scheme"):
        WhiBoEnsembleRegressor(boosting="dart").fit(X, y)
    with pytest.raises(ValueError, match="gradient boosting scheme"):
        WhiBoEnsembleClassifier(boosting="ordered").fit(X, (y > 0).astype(int))
    for name, value in (("drop_rate", 0.0), ("skip_drop", 1.0), ("top_rate", 1.0),
                        ("other_rate", 0.0)):
        with pytest.raises(ValueError, match=name):
            WhiBoEnsembleRegressor(reweighting="newton", **{name: value}).fit(X, y)
    with pytest.raises(ValueError, match="top_rate \\+ other_rate"):
        WhiBoEnsembleRegressor(reweighting="newton", top_rate=0.7, other_rate=0.5).fit(X, y)


# ---------------------------------------------------------------------------
# Presets and search
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("preset", ["dart", "lightgbm", "catboost"])
def test_new_presets(preset):
    X, y = make_friedman1(500, noise=1.0, random_state=0)
    reg = WhiBoEnsembleRegressor.from_preset(preset, n_estimators=40, random_state=0).fit(X, y)
    assert reg.score(X, y) > 0.8
    yc = (y > np.median(y)).astype(int)
    clf = WhiBoEnsembleClassifier.from_preset(preset, n_estimators=20, random_state=0).fit(X, yc)
    assert clf.score(X, yc) > 0.8
    if preset == "catboost":
        assert reg.base_estimator.oblivious and reg.boosting == "ordered"
    if preset == "lightgbm":
        assert reg.base_estimator.max_leaf_nodes == 31
        assert reg.base_estimator.numerical_split == "binned"


@pytest.mark.parametrize("estimator", [WhiBoEnsembleRegressor(), WhiBoEnsembleClassifier()])
def test_gradient_only_components_are_nested(estimator):
    genes = {g.name: g for g in search_space_from_catalogue(estimator)}
    assert "sampling" not in genes and "boosting" not in genes
    step = genes["reweighting"]
    for allele, cond in zip(step.alleles, step.conditional):
        gradient = allele in ("gradient", "treeboost", "newton")
        assert ("goss" in cond["sampling"]) == gradient
        assert ("boosting" in cond) == gradient
        if gradient:
            assert set(cond["boosting"]) == {"plain", "dart", "ordered"}
            assert "top_rate" in cond and "drop_rate" in cond


def test_random_search_over_the_boosting_space():
    X, y = make_friedman1(200, noise=1.0, random_state=0)
    search = ComponentSearchCV(WhiBoEnsembleRegressor(n_estimators=5, random_state=0),
                               strategy="random", n_iter=24, cv=3, scoring="r2",
                               error_score="raise", random_state=0).fit(X, y)
    assert np.isfinite(search.best_score_)
