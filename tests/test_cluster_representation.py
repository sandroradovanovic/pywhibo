"""Representation space: kernel k-means and spectral clustering."""

import numpy as np
import pytest
from sklearn.datasets import make_blobs, make_circles, make_moons
from sklearn.metrics import adjusted_rand_score
from sklearn.metrics.pairwise import rbf_kernel

from pywhibo import WhiBoClustering
from pywhibo.cluster._representation import KernelMap


@pytest.fixture(scope="module")
def moons():
    return make_moons(400, noise=0.06, random_state=0)


@pytest.fixture(scope="module")
def circles():
    return make_circles(400, factor=0.4, noise=0.05, random_state=0)


@pytest.mark.parametrize("data", ["moons", "circles"])
@pytest.mark.parametrize("affinity,gamma", [("nearest_neighbors", None), ("rbf", 20.0)])
def test_spectral_separates_non_convex_clusters(request, data, affinity, gamma):
    X, y = request.getfixturevalue(data)
    plain = WhiBoClustering(2, random_state=0).fit(X)
    model = WhiBoClustering(2, representation="spectral", affinity=affinity,
                            kernel_gamma=gamma, random_state=0).fit(X)
    assert adjusted_rand_score(y, plain.labels_) < 0.5
    assert adjusted_rand_score(y, model.labels_) > 0.99
    assert model.cluster_centers_.shape == (2, 2)  # one dimension per cluster


def test_spectral_predicts_training_and_new_objects(moons):
    X, _ = moons
    model = WhiBoClustering(2, representation="spectral", random_state=0).fit(X)
    np.testing.assert_array_equal(model.predict(X), model.labels_)
    X_new, y_new = make_moons(200, noise=0.06, random_state=1)
    assert adjusted_rand_score(y_new, model.predict(X_new)) > 0.95


def test_kernel_kmeans_on_circles(circles):
    X, y = circles
    model = WhiBoClustering(2, representation="kernel", kernel_gamma=5.0, n_init=10,
                            random_state=0).fit(X)
    assert adjusted_rand_score(y, model.labels_) > 0.99
    np.testing.assert_array_equal(model.predict(X), model.labels_)


def test_kernel_map_is_exact_with_every_object_a_landmark():
    X, _ = make_blobs(120, centers=3, random_state=0)
    Z = KernelMap("rbf", gamma=0.3, n_landmarks=500, random_state=0).fit_transform(X)
    np.testing.assert_allclose(Z @ Z.T, rbf_kernel(X, gamma=0.3), atol=1e-6)


def test_linear_kernel_is_kmeans():
    X, _ = make_blobs(300, centers=4, random_state=3)
    plain = WhiBoClustering(4, random_state=0).fit(X)
    linear = WhiBoClustering(4, representation="kernel", kernel="linear",
                             random_state=0).fit(X)
    assert adjusted_rand_score(plain.labels_, linear.labels_) == pytest.approx(1.0)


def test_spectral_with_division_uses_max_clusters_dimensions():
    X, _ = make_blobs(300, centers=4, random_state=3)
    model = WhiBoClustering(1, max_clusters=6, representation="spectral",
                            evaluation="silhouette", random_state=0).fit(X)
    assert model.cluster_centers_.shape[1] == 6


@pytest.mark.parametrize("params,match", [
    ({"representation": "kernel", "kernel": "nope"}, "kernel must be"),
    ({"representation": "spectral", "affinity": "nope"}, "affinity must be"),
    ({"representation": "spectral", "n_neighbors": 0}, "n_neighbors"),
    ({"representation": "kernel", "n_landmarks": 0}, "n_landmarks"),
    ({"representation": "kernel", "kernel_gamma": 0.0}, "kernel_gamma"),
    ({"representation": 3}, "representation must be"),
])
def test_representation_errors(moons, params, match):
    with pytest.raises(ValueError, match=match):
        WhiBoClustering(2, **params).fit(moons[0])


def test_representation_refuses_categorical_features():
    pd = pytest.importorskip("pandas")
    X = pd.DataFrame({"a": [0.0, 1.0, 5.0, 6.0], "b": ["x", "y", "x", "y"]})
    with pytest.raises(ValueError, match="numerical features only"):
        WhiBoClustering(2, representation="kernel").fit(X)
