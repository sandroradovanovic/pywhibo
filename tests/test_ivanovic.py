"""Ivanovic I-distance and Jeremic's I2-distance (clustering and nearest neighbours)."""

import numpy as np
import pytest
from scipy.spatial.distance import cdist
from sklearn.datasets import load_iris, make_blobs
from sklearn.metrics import adjusted_rand_score

from pywhibo import WhiBoClustering, WhiBoKNNClassifier, WhiBoKNNRegressor
from pywhibo.cluster._components import (
    DISTANCE,
    IvanovicMetric,
    ivanovic_coefficients,
    ivanovic_order,
)
from pywhibo.neighbors._components import DISTANCE as KNN_DISTANCE


def _partial_correlation(X, j, i, given):
    """Correlation of the residuals of features j and i regressed on ``given``."""
    A = np.c_[np.ones(len(X)), X[:, given]]
    rj = X[:, j] - A @ np.linalg.lstsq(A, X[:, j], rcond=None)[0]
    ri = X[:, i] - A @ np.linalg.lstsq(A, X[:, i], rcond=None)[0]
    return rj @ ri / np.sqrt((rj @ rj) * (ri @ ri))


def _textbook_distance(X, r, s, squared):
    """I-distance (or I2-distance) between rows r and s, straight from the formula."""
    sd = X.std(axis=0, ddof=1)
    d = X[r] - X[s]
    total = 0.0
    for i in range(X.shape[1]):
        prod = 1.0
        for j in range(i):
            rho = _partial_correlation(X, j, i, list(range(j)))
            prod *= (1 - rho**2) if squared else (1 - rho)
        total += (d[i] ** 2 / sd[i] ** 2 if squared else abs(d[i]) / sd[i]) * prod
    return total


@pytest.fixture
def correlated():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(200, 4))
    X[:, 1] += 0.8 * X[:, 0]
    X[:, 2] -= 0.6 * X[:, 1]
    X[:, 3] += 0.5 * X[:, 0] - 0.3 * X[:, 2]
    return X * [1.0, 3.0, 0.5, 10.0] + [0.0, 5.0, -2.0, 100.0]


@pytest.mark.parametrize("squared", [False, True])
def test_matches_textbook_formula(correlated, squared):
    metric = IvanovicMetric.fit(correlated, squared=squared, order="given")
    for r, s in [(0, 1), (5, 17), (42, 199)]:
        expected = _textbook_distance(correlated, r, s, squared)
        got = metric.pairwise(correlated[[r]], correlated[[s]])[0, 0]
        assert got == pytest.approx(expected, rel=1e-8)


def test_uncorrelated_features_reduce_to_standardized_distances():
    rng = np.random.default_rng(1)
    X = rng.normal(size=(5000, 3)) * [1.0, 2.0, 5.0]
    sd = X.std(axis=0, ddof=1)
    np.testing.assert_allclose(ivanovic_coefficients(X), 1 / sd, rtol=0.05)
    np.testing.assert_allclose(ivanovic_coefficients(X, squared=True), 1 / sd**2, rtol=0.05)


def test_two_features_closed_form(correlated):
    X = correlated[:, :2]
    sd = X.std(axis=0, ddof=1)
    rho = np.corrcoef(X, rowvar=False)[0, 1]
    np.testing.assert_allclose(ivanovic_coefficients(X), [1 / sd[0], (1 - rho) / sd[1]])
    np.testing.assert_allclose(ivanovic_coefficients(X, squared=True),
                               [1 / sd[0] ** 2, (1 - rho**2) / sd[1] ** 2])


def test_negative_correlation_inflates_i_distance_but_not_i2():
    rng = np.random.default_rng(2)
    a = rng.normal(size=500)
    X = np.c_[a, -a + 0.3 * rng.normal(size=500)]
    sd = X.std(axis=0, ddof=1)
    w = ivanovic_coefficients(X)
    w2 = ivanovic_coefficients(X, squared=True)
    assert w[1] > 1.5 / sd[1]           # 1 - r > 1 for r < 0: the known flaw
    assert w2[1] < 0.2 / sd[1] ** 2     # 1 - r**2 < 1: redundancy is discounted


def test_redundant_and_constant_features():
    rng = np.random.default_rng(3)
    a, b = rng.normal(size=(2, 100))
    X = np.c_[a, b, 2 * a - b, np.full(100, 7.0)]
    w = ivanovic_coefficients(X, squared=True)
    assert np.all(np.isfinite(w))
    assert w[2] == pytest.approx(0.0, abs=1e-8)  # a linear combination of earlier features
    assert w[3] == 0.0                            # constant
    assert np.all(np.isfinite(ivanovic_coefficients(X)))
    assert np.all(ivanovic_coefficients(X[:1]) == 1.0)


def test_order_matters(correlated):
    w = ivanovic_coefficients(correlated)
    w_rev = ivanovic_coefficients(correlated[:, ::-1])[::-1]
    assert not np.allclose(w, w_rev)
    sd = correlated.std(axis=0, ddof=1)
    assert w[0] == pytest.approx(1 / sd[0])  # the first feature always counts fully


def test_metric_is_symmetric_and_nonnegative(correlated):
    for squared in (False, True):
        metric = IvanovicMetric.fit(correlated, squared=squared)
        D = metric.pairwise(correlated[:30], correlated[:30])
        np.testing.assert_allclose(D, D.T)
        assert np.all(D >= 0) and np.allclose(np.diag(D), 0)
        u, v = correlated[3], correlated[8]
        assert metric(u, v) == pytest.approx(D[3, 8])


@pytest.mark.parametrize("distance", ["ivanovic", "ivanovic_squared"])
def test_clustering(distance):
    X, y = make_blobs(n_samples=300, centers=3, n_features=4, random_state=0)
    model = WhiBoClustering(n_clusters=3, distance=distance, random_state=0).fit(X)
    assert adjusted_rand_score(y, model.labels_) > 0.9
    np.testing.assert_array_equal(model.predict(X), model.labels_)
    assert model.transform(X).shape == (300, 3)


def test_clustering_i2_equals_kmeans_on_rescaled_data():
    X, _ = make_blobs(n_samples=200, centers=3, n_features=3, random_state=1)
    w = ivanovic_coefficients(X, squared=True)
    a = WhiBoClustering(n_clusters=3, distance="ivanovic_squared", ivanovic_order="given",
                        random_state=0).fit(X)
    b = WhiBoClustering(n_clusters=3, distance="squared_euclidean", random_state=0).fit(
        X * np.sqrt(w))
    np.testing.assert_array_equal(a.labels_, b.labels_)


def test_clustering_with_ward_merge_and_division():
    X, _ = make_blobs(n_samples=200, centers=4, n_features=3, random_state=2)
    model = WhiBoClustering(n_clusters=2, max_clusters=6, distance="ivanovic_squared",
                            merge="ward", random_state=0).fit(X)
    assert 1 <= model.n_clusters_ <= 6


@pytest.mark.parametrize("distance", ["ivanovic", "ivanovic_squared"])
def test_knn_classifier(distance):
    X, y = load_iris(return_X_y=True)
    X = X[:, ::-1]  # most informative (petal) features first: the order matters
    model = WhiBoKNNClassifier(n_neighbors=5, distance=distance, ivanovic_order="given").fit(X, y)
    assert model.score(X, y) > 0.9
    # the neighbours are the nearest under the weighted distance
    w = ivanovic_coefficients(X, squared=distance == "ivanovic_squared")
    D = cdist(X[:5], X, "sqeuclidean" if distance == "ivanovic_squared" else "cityblock", w=w)
    _, idx = model.kneighbors(X[:5], n_neighbors=5)
    np.testing.assert_allclose(np.sort(D, axis=1)[:, :5],
                               np.take_along_axis(D, idx, axis=1), atol=1e-12)


def test_knn_regressor_after_normalization():
    rng = np.random.default_rng(4)
    X = rng.normal(size=(200, 3))
    X[:, 1] += X[:, 0]
    y = X[:, 0] + 0.1 * rng.normal(size=200)
    model = WhiBoKNNRegressor(distance="ivanovic_squared", normalization="z").fit(X, y)
    assert model.score(X, y) > 0.8


def test_registered_in_both_families():
    for registry in (DISTANCE, KNN_DISTANCE):
        assert registry.canonical("i_distance") == "ivanovic"
        assert registry.canonical("i2_distance") == "ivanovic_squared"
        info = registry.info("ivanovic_squared")
        assert "Jeremic" in info.reference and "Ivanovic" in info.reference


# ---------------------------------------------------------------------------
# Order of the features (Jeremic: by correlation with the I-distance)
# ---------------------------------------------------------------------------


def test_explicit_order_equals_permuted_columns(correlated):
    order = [2, 0, 3, 1]
    for squared in (False, True):
        w = ivanovic_coefficients(correlated, squared=squared, order=order)
        w_perm = ivanovic_coefficients(correlated[:, order], squared=squared)
        np.testing.assert_allclose(w[order], w_perm)


@pytest.mark.parametrize("squared", [False, True])
def test_correlation_order_is_stable_or_a_cycle(correlated, squared):
    order = ivanovic_order(correlated, squared=squared)
    assert sorted(order) == list(range(4))
    diff = correlated - correlated.min(axis=0)
    if squared:
        diff = diff**2

    def step(o):
        D = diff @ ivanovic_coefficients(correlated, squared=squared, order=o)
        corr = np.abs([np.corrcoef(correlated[:, j], D)[0, 1] for j in range(4)])
        return tuple(np.argsort(-corr, kind="stable"))

    # Reordering again either keeps the order or returns to it within a cycle.
    seen, current = [], tuple(order)
    for _ in range(25):
        current = step(np.asarray(current))
        if current == tuple(order):
            break
        assert current not in seen
        seen.append(current)
    assert current == tuple(order)


@pytest.mark.parametrize("squared", [False, True])
def test_correlation_order_does_not_depend_on_column_order(correlated, squared):
    perm = [3, 1, 0, 2]
    a = IvanovicMetric.fit(correlated, squared=squared)
    b = IvanovicMetric.fit(correlated[:, perm], squared=squared)
    np.testing.assert_allclose(a.coefficients[perm], b.coefficients)
    np.testing.assert_array_equal(np.asarray(perm)[b.order], a.order)


@pytest.mark.parametrize("distance", ["ivanovic", "ivanovic_squared"])
def test_iris_correlation_order_ignores_column_order(distance):
    X, y = load_iris(return_X_y=True)
    model = WhiBoKNNClassifier(n_neighbors=5, distance=distance).fit(X, y)
    flipped = WhiBoKNNClassifier(n_neighbors=5, distance=distance).fit(X[:, ::-1], y)
    np.testing.assert_array_equal(3 - flipped.ivanovic_order_, model.ivanovic_order_)
    np.testing.assert_array_equal(flipped.predict(X[:, ::-1]), model.predict(X))


def test_ivanovic_order_parameter():
    X, _ = make_blobs(n_samples=100, centers=2, n_features=3, random_state=0)
    model = WhiBoClustering(n_clusters=2, distance="ivanovic", ivanovic_order=[2, 0, 1],
                            random_state=0).fit(X)
    np.testing.assert_array_equal(model.ivanovic_order_, [2, 0, 1])
    model = WhiBoClustering(n_clusters=2, distance="ivanovic", ivanovic_order="given",
                            random_state=0).fit(X)
    np.testing.assert_array_equal(model.ivanovic_order_, [0, 1, 2])
    for bad in ([0, 0, 1], [0, 1], "importance", [0.0, 1.0, 2.0]):
        with pytest.raises(ValueError, match="ivanovic_order"):
            WhiBoClustering(n_clusters=2, distance="ivanovic", ivanovic_order=bad).fit(X)
        with pytest.raises(ValueError, match="ivanovic_order"):
            WhiBoKNNRegressor(distance="ivanovic", ivanovic_order=bad).fit(X, X[:, 0])
