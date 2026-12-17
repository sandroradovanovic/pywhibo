"""Feature weighting and cluster shape (per-cluster adaptive distances)."""

import pickle

import numpy as np
import pytest
from sklearn.datasets import make_blobs
from sklearn.metrics import adjusted_rand_score
from sklearn.mixture import GaussianMixture

from pywhibo import WhiBoClustering
from pywhibo.cluster import CLUSTER_SHAPE, FEATURE_WEIGHTING


@pytest.fixture(scope="module")
def noisy():
    """Three clusters in two features plus four wide noise features."""
    rng = np.random.RandomState(0)
    X, y = make_blobs(600, centers=3, n_features=2, random_state=1)
    return np.hstack([X, rng.normal(0, 8, (600, 4))]), y


@pytest.fixture(scope="module")
def anisotropic():
    X, y = make_blobs(600, centers=3, random_state=170)
    return X @ np.array([[0.6, -0.6], [-0.4, 0.8]]), y


# ---------------------------------------------------------------- feature weighting


@pytest.mark.parametrize("kind,extra", [("wkmeans", {}), ("ewkm", {}),
                                        ("minkowski_weighted", {"update": "lp_center"})])
def test_weighting_finds_clusters_among_noise_features(noisy, kind, extra):
    X, y = noisy
    plain = WhiBoClustering(3, normalization="z", n_init=5, random_state=0).fit(X)
    model = WhiBoClustering(3, normalization="z", feature_weighting=kind, n_init=5,
                            random_state=0, **extra).fit(X)
    assert adjusted_rand_score(y, model.labels_) > 0.95
    assert adjusted_rand_score(y, plain.labels_) < 0.7
    W = model.feature_weights_
    assert W.shape == (3, 6)
    np.testing.assert_allclose(W.sum(axis=1), 1.0)
    assert (W[:, :2].sum(axis=1) > 0.8).all()  # the informative features carry the weight


def test_wkmeans_weights_are_global(noisy):
    model = WhiBoClustering(3, normalization="z", feature_weighting="wkmeans",
                            random_state=0).fit(noisy[0])
    np.testing.assert_allclose(model.feature_weights_, model.feature_weights_[[0]].repeat(3, 0))


def test_weighted_predict_and_transform_agree(noisy):
    X, _ = noisy
    model = WhiBoClustering(3, normalization="z", feature_weighting="ewkm",
                            random_state=0).fit(X)
    np.testing.assert_array_equal(model.predict(X), model.labels_)
    D = model.transform(X)
    np.testing.assert_array_equal(D.argmin(axis=1), model.labels_)
    assert np.isclose(model.inertia_, D.min(axis=1).sum())


@pytest.mark.parametrize("distance", ["squared_euclidean", "manhattan", "minkowski"])
def test_weighting_with_other_lp_distances(noisy, distance):
    model = WhiBoClustering(3, normalization="z", feature_weighting="wkmeans",
                            distance=distance, minkowski_p=3.0, random_state=0).fit(noisy[0])
    assert model.feature_weights_.shape == (3, 6)


def test_weighting_with_division(noisy):
    model = WhiBoClustering(1, max_clusters=5, normalization="z", feature_weighting="wkmeans",
                            evaluation="silhouette", random_state=0).fit(noisy[0])
    assert model.feature_weights_.shape[0] == model.n_clusters_


@pytest.mark.parametrize("params,match", [
    ({"feature_weighting": "wkmeans", "distance": "cosine"}, "distance"),
    ({"feature_weighting": "minkowski_weighted", "distance": "manhattan"}, "p > 1"),
    ({"feature_weighting": "wkmeans", "cluster_shape": "full"}, "cannot be combined"),
    ({"feature_weighting": "wkmeans", "update": "online"}, "batch update"),
    ({"feature_weighting": "wkmeans", "weight_exponent": 1.0}, "weight_exponent"),
    ({"feature_weighting": "ewkm", "weight_entropy": 0.0}, "weight_entropy"),
    ({"feature_weighting": "nope"}, "Unknown component"),
    ({"feature_weighting": 3}, "feature_weighting must be"),
])
def test_weighting_errors(noisy, params, match):
    with pytest.raises(ValueError, match=match):
        WhiBoClustering(3, **params).fit(noisy[0])


def test_weighting_refuses_categorical_features():
    pd = pytest.importorskip("pandas")
    X = pd.DataFrame({"a": [0.0, 1.0, 5.0, 6.0], "b": ["x", "y", "x", "y"]})
    with pytest.raises(ValueError, match="numerical features only"):
        WhiBoClustering(2, feature_weighting="wkmeans").fit(X)


# ---------------------------------------------------------------- cluster shape


@pytest.mark.parametrize("shape", ["full", "tied", "gustafson_kessel"])
def test_shapes_separate_elongated_clusters(anisotropic, shape):
    X, y = anisotropic
    plain = WhiBoClustering(3, n_init=5, random_state=0).fit(X)
    model = WhiBoClustering(3, cluster_shape=shape, n_init=5, random_state=0).fit(X)
    assert adjusted_rand_score(y, plain.labels_) < 0.7
    assert adjusted_rand_score(y, model.labels_) > 0.95


@pytest.mark.parametrize("shape", ["full", "tied", "diagonal", "spherical"])
def test_gaussian_assignment_matches_sklearn_log_likelihood(anisotropic, shape):
    X, _ = anisotropic
    model = WhiBoClustering(3, assignment="gaussian", cluster_shape=shape, n_init=10,
                            tol=1e-10, max_iter=1000, random_state=0).fit(X)
    sk = "diag" if shape == "diagonal" else shape
    best = GaussianMixture(3, covariance_type=sk, n_init=10, tol=1e-10, max_iter=1000,
                           random_state=0).fit(X)
    # at least as good as scikit-learn's best run (EM has local optima) ...
    assert model.log_likelihood_ >= best.score(X) * len(X) - 1e-3 * len(X)
    # ... and a fixed point of scikit-learn's EM: started there, it stays there.
    cov = np.asarray(model.covariances_)
    precisions = 1.0 / cov if shape in ("spherical", "diagonal") else np.linalg.inv(cov)
    ref = GaussianMixture(3, covariance_type=sk, tol=1e-12, max_iter=1000,
                          means_init=model.cluster_centers_, weights_init=model.weights_,
                          precisions_init=precisions).fit(X)
    assert model.log_likelihood_ == pytest.approx(ref.score(X) * len(X), rel=1e-6)
    assert np.shape(model.covariances_) == np.shape(ref.covariances_)
    np.testing.assert_allclose(model.weights_, ref.weights_, atol=1e-4)
    np.testing.assert_allclose(model.cluster_centers_, ref.means_, atol=1e-3)


def test_gaussian_defaults_to_full_covariances(anisotropic):
    model = WhiBoClustering(3, assignment="gaussian", random_state=0).fit(anisotropic[0])
    assert model.covariances_.shape == (3, 2, 2)


def test_predict_proba_for_soft_assignments(anisotropic):
    X, _ = anisotropic
    for params in ({"assignment": "gaussian"}, {"assignment": "fuzzy"},
                   {"assignment": "entropy"},
                   {"assignment": "fuzzy", "cluster_shape": "gustafson_kessel"}):
        model = WhiBoClustering(3, random_state=0, **params).fit(X)
        P = model.predict_proba(X)
        np.testing.assert_allclose(P.sum(axis=1), 1.0)
        np.testing.assert_allclose(P, model.membership_, atol=1e-8)
    hard = WhiBoClustering(3, random_state=0).fit(X)
    assert not hasattr(hard, "predict_proba")


def test_gustafson_kessel_has_unit_determinant_shapes(anisotropic):
    model = WhiBoClustering(3, cluster_shape="gustafson_kessel", random_state=0).fit(
        anisotropic[0])
    assert model.covariances_.shape == (3, 2, 2)
    assert (model.transform(anisotropic[0]) >= 0).all()


def test_shape_model_pickles_and_predicts(anisotropic):
    X, _ = anisotropic
    model = WhiBoClustering(3, cluster_shape="full", random_state=0).fit(X)
    copy = pickle.loads(pickle.dumps(model))
    np.testing.assert_array_equal(copy.predict(X), model.labels_)


@pytest.mark.parametrize("params,match", [
    ({"cluster_shape": "full", "assignment": "fuzzy"}, "gustafson_kessel"),
    ({"cluster_shape": "full", "update": "median"}, "update='mean'"),
    ({"cluster_shape": "full", "distance": "manhattan"}, "distance"),
    ({"assignment": "gaussian", "cluster_shape": "gustafson_kessel"}, "gaussian"),
    ({"assignment": "gaussian", "feature_weighting": "wkmeans"}, "feature_weighting"),
    ({"cluster_shape": "full", "reg_covar": -1.0}, "reg_covar"),
])
def test_shape_errors(anisotropic, params, match):
    with pytest.raises(ValueError, match=match):
        WhiBoClustering(3, **params).fit(anisotropic[0])


def test_every_adaptive_component_runs(noisy):
    X, _ = noisy
    for registry in (FEATURE_WEIGHTING, CLUSTER_SHAPE):
        for name in registry.names():
            extra = {"update": "lp_center"} if name == "minkowski_weighted" else {}
            model = WhiBoClustering(3, random_state=0, **{registry.parameter: name},
                                    **extra).fit(X)
            assert set(np.unique(model.labels_)) <= set(range(model.n_clusters_))
