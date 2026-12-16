"""The optional numba engines must give exactly the same models as the NumPy engines."""

from collections import deque

import numpy as np
import pytest
from sklearn.datasets import load_breast_cancer, load_iris, make_blobs, make_classification

from pywhibo import WhiBoClustering, WhiBoTreeClassifier
from pywhibo.cluster import DISTANCE
from pywhibo.cluster import _numba as cluster_numba
from pywhibo.tree import _numba

needs_numba = pytest.mark.skipif(not _numba.AVAILABLE, reason="numba is not installed")


def structure(clf):
    out, queue = [], deque([clf.tree_])
    while queue:
        node = queue.popleft()
        out.append((node.feature, node.threshold, tuple(node.counts)))
        if not node.is_leaf:
            queue.extend(node.children)
    return out


DATASETS = {
    "iris": load_iris(return_X_y=True),
    "breast_cancer": load_breast_cancer(return_X_y=True),
    "multiclass": make_classification(600, 12, n_informative=5, n_classes=4, random_state=0),
    "integer_valued": (np.random.default_rng(0).integers(0, 4, size=(400, 6)).astype(float),
                       np.random.default_rng(1).integers(0, 3, size=400)),
}


@needs_numba
@pytest.mark.parametrize("dataset", list(DATASETS))
@pytest.mark.parametrize(
    "params",
    [
        dict(split_evaluation="gini"),
        dict(split_evaluation="information_gain"),
        dict(split_evaluation="gain_ratio"),
        dict(split_evaluation="chi_square"),
        dict(split_evaluation="distance"),
        dict(split_evaluation="chi_square", min_samples_leaf=5, max_depth=5),
        dict(remove_insignificant="chi2_anova", pruning="pessimistic"),
    ],
)
def test_numba_matches_numpy(dataset, params):
    X, y = DATASETS[dataset]
    a = WhiBoTreeClassifier(engine="numpy", **params).fit(X, y)
    b = WhiBoTreeClassifier(engine="numba", **params).fit(X, y)
    assert structure(a) == structure(b)
    np.testing.assert_array_equal(a.predict_proba(X), b.predict_proba(X))


@needs_numba
def test_custom_criterion_falls_back_to_numpy():
    X, y = load_iris(return_X_y=True)

    def misclassification(parent, children):
        return children.max(axis=-1).sum(axis=-1) - parent.max()

    clf = WhiBoTreeClassifier(split_evaluation=misclassification, engine="numba").fit(X, y)
    assert clf.score(X, y) > 0.9


def test_engine_validation():
    X, y = load_iris(return_X_y=True)
    with pytest.raises(ValueError, match="engine"):
        WhiBoTreeClassifier(engine="cython").fit(X, y)
    if not _numba.AVAILABLE:
        with pytest.raises(ImportError, match="numba"):
            WhiBoTreeClassifier(engine="numba").fit(X, y)


# ---------------------------------------------------------------------------
# Clustering
# ---------------------------------------------------------------------------

needs_cluster_numba = pytest.mark.skipif(not cluster_numba.AVAILABLE,
                                         reason="numba is not installed")


@needs_cluster_numba
@pytest.mark.parametrize("distance", DISTANCE.names())
@pytest.mark.parametrize("update", ["online", "medoid"])
@pytest.mark.parametrize("divisive", [False, True])
def test_cluster_numba_matches_numpy(distance, update, divisive):
    X, _ = make_blobs(n_samples=400, centers=4, n_features=4, random_state=3)
    X = X - X.min() + 0.1  # positive data keeps every distance well defined
    params = dict(distance=distance, update=update, random_state=0)
    if divisive:
        params.update(n_clusters=2, max_clusters=6, initialization="gmeans", evaluation="bic")
    a = WhiBoClustering(engine="numpy", **params).fit(X)
    b = WhiBoClustering(engine="numba", **params).fit(X)
    np.testing.assert_array_equal(a.labels_, b.labels_)
    np.testing.assert_allclose(a.cluster_centers_, b.cluster_centers_, rtol=1e-9, atol=1e-12)


@needs_cluster_numba
def test_cluster_numba_kernel_distances_match_scipy():
    from scipy.spatial.distance import cdist

    rng = np.random.default_rng(0)
    U, V = rng.normal(size=(30, 5)), rng.normal(size=(20, 5))
    for name, metric_id in cluster_numba.METRIC_IDS.items():
        expected = cdist(U, V, metric=name)
        got = np.array([[cluster_numba._distance(u, v, metric_id) for v in V] for u in U])
        np.testing.assert_allclose(got, expected, rtol=1e-10, atol=1e-12, err_msg=name)


def test_cluster_engine_validation():
    X, _ = make_blobs(n_samples=50, random_state=0)
    with pytest.raises(ValueError, match="engine"):
        WhiBoClustering(engine="cython").fit(X)
    if not cluster_numba.AVAILABLE:
        with pytest.raises(ImportError, match="numba"):
            WhiBoClustering(engine="numba").fit(X)


# ---------------------------------------------------------------------------
# Regression tree kernel
# ---------------------------------------------------------------------------


def _regression_signature(tree):
    out, queue = [], deque([tree.tree_])
    while queue:
        node = queue.popleft()
        out.append((node.feature, node.threshold, node.score, node.default_child,
                    tuple(node.counts)))
        if not node.is_leaf:
            queue.extend(node.children)
    return out


def _regression_data(seed, missing=False):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(500, 7))
    X[:, 3] = np.round(X[:, 3])  # repeated values
    y = X[:, 0] ** 2 + X[:, 1] + rng.normal(size=500)
    if missing:
        X[rng.random(X.shape) < 0.1] = np.nan
    return X, y, rng.uniform(0.2, 3.0, size=500)


@needs_numba
@pytest.mark.parametrize("criterion", ["squared_error", "friedman_mse", "newton_gain"])
@pytest.mark.parametrize("weighted", [False, True])
@pytest.mark.parametrize("params", [
    {},
    {"min_weight_leaf": 3.0},
    {"min_samples_leaf": 5},
    {"missing_values": "learned_direction"},
    {"max_leaf_nodes": 20},
])
def test_regression_engines_build_identical_trees(criterion, weighted, params):
    from pywhibo import WhiBoTreeRegressor

    X, y, w = _regression_data(0, missing="missing_values" in params)
    sw = w if weighted else None
    trees = [WhiBoTreeRegressor(criterion=criterion, max_depth=8, engine=engine,
                                **params).fit(X, y, sample_weight=sw)
             for engine in ("numpy", "numba")]
    assert _regression_signature(trees[0]) == _regression_signature(trees[1])


@needs_numba
@pytest.mark.parametrize("reg", [{"reg_lambda": 1.0}, {"reg_lambda": 1.0, "reg_alpha": 0.5}])
def test_regression_engines_newton_regularisation(reg):
    from pywhibo import WhiBoTreeRegressor

    X, y, w = _regression_data(1)
    trees = [WhiBoTreeRegressor(criterion="newton_gain", leaf_prediction="newton", max_depth=6,
                                engine=engine, **reg).fit(X, y, sample_weight=w)
             for engine in ("numpy", "numba")]
    assert _regression_signature(trees[0]) == _regression_signature(trees[1])


@needs_numba
def test_regression_kernel_nonnegative_targets():
    # Non-negative statistics are clamped at zero in both engines.
    from pywhibo import WhiBoTreeRegressor

    X, y, w = _regression_data(2)
    y = np.abs(y)
    trees = [WhiBoTreeRegressor(criterion="poisson", max_depth=5, engine=engine).fit(
        X, y, sample_weight=w) for engine in ("numpy", "numba")]
    assert _regression_signature(trees[0]) == _regression_signature(trees[1])
    trees = [WhiBoTreeRegressor(max_depth=8, engine=engine).fit(X, y, sample_weight=w)
             for engine in ("numpy", "numba")]
    assert _regression_signature(trees[0]) == _regression_signature(trees[1])


@needs_numba
def test_boosting_presets_identical_across_engines():
    from pywhibo import WhiBoEnsembleClassifier, WhiBoEnsembleRegressor

    X, y, _ = _regression_data(3)
    for preset in ("gbm", "xgboost"):
        preds = [WhiBoEnsembleRegressor.from_preset(
            preset, n_estimators=15, base_params={"engine": engine}).fit(X, y).predict(X)
            for engine in ("numpy", "numba")]
        np.testing.assert_array_equal(*preds)
    yc = (y > np.median(y)).astype(int)
    probas = [WhiBoEnsembleClassifier.from_preset(
        "xgboost", n_estimators=15, base_params={"engine": engine}).fit(X, yc).predict_proba(X)
        for engine in ("numpy", "numba")]
    np.testing.assert_array_equal(*probas)


def test_regression_engine_validation():
    from pywhibo import WhiBoTreeRegressor

    X, y, _ = _regression_data(4)
    with pytest.raises(ValueError, match="engine"):
        WhiBoTreeRegressor(engine="fortran").fit(X, y)
    # criteria without a kernel fall back to NumPy
    WhiBoTreeRegressor(criterion="anova_f", max_depth=3, engine="auto").fit(X, y)
