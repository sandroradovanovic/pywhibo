"""WhiBoDensityClustering: DBSCAN, DBSCAN*, HDBSCAN and SNN as components."""

import warnings

import numpy as np
import pytest
from sklearn.cluster import DBSCAN, HDBSCAN
from sklearn.datasets import make_blobs, make_moons
from sklearn.metrics import adjusted_rand_score

from pywhibo import WhiBoDensityClustering, describe, search_space_from_catalogue
from pywhibo.cluster import BORDER, DENSITY, EXTRACTION


@pytest.fixture(scope="module")
def moons():
    return make_moons(400, noise=0.06, random_state=0)


@pytest.fixture(scope="module")
def uneven():
    """Three blobs of different densities plus uniform noise (label -1)."""
    X, y = make_blobs(500, centers=[[0, 0], [6, 0], [3, 5]], cluster_std=[0.4, 1.2, 0.7],
                      random_state=2)
    noise = np.random.RandomState(0).uniform(-3, 9, (40, 2))
    return np.vstack([X, noise]), np.r_[y, np.full(40, -1)]


def _sk(estimator, X):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return estimator.fit(X)


@pytest.mark.parametrize("data", ["moons", "uneven"])
@pytest.mark.parametrize("eps", [0.2, 0.5])
def test_dbscan_preset_equals_sklearn(request, data, eps):
    X, _ = request.getfixturevalue(data)
    ours = WhiBoDensityClustering.from_preset("dbscan", eps=eps, min_samples=5).fit(X)
    ref = DBSCAN(eps=eps, min_samples=5).fit(X)
    assert set(ours.core_sample_indices_) == set(ref.core_sample_indices_)
    np.testing.assert_array_equal(ours.labels_ == -1, ref.labels_ == -1)
    # border objects reachable from two clusters may differ (first found vs nearest)
    assert adjusted_rand_score(ours.labels_, ref.labels_) > 0.99


@pytest.mark.parametrize("data", ["moons", "uneven"])
@pytest.mark.parametrize("method", ["eom", "leaf"])
@pytest.mark.parametrize("min_cluster_size", [5, 10, 25])
def test_hdbscan_equals_sklearn_without_ties(request, data, method, min_cluster_size):
    X, _ = request.getfixturevalue(data)
    ours = WhiBoDensityClustering(extraction=method, min_cluster_size=min_cluster_size,
                                  min_samples=1).fit(X)
    ref = _sk(HDBSCAN(min_cluster_size=min_cluster_size, min_samples=1,
                      cluster_selection_method=method), X)
    assert adjusted_rand_score(ours.labels_, ref.labels_) == pytest.approx(1.0)
    np.testing.assert_array_equal(ours.labels_ == -1, ref.labels_ == -1)


def test_hdbscan_close_to_sklearn_with_core_distances(uneven):
    # core distances make many mutual reachabilities equal: ties are ordered differently
    X, _ = uneven
    ours = WhiBoDensityClustering.from_preset("hdbscan", min_cluster_size=10).fit(X)
    ref = _sk(HDBSCAN(min_cluster_size=10, min_samples=5), X)
    assert ours.n_clusters_ == len(set(ref.labels_)) - 1 == 3
    assert adjusted_rand_score(ours.labels_, ref.labels_) > 0.99


def test_hdbscan_finds_clusters_of_different_density(uneven):
    X, y = uneven
    model = WhiBoDensityClustering.from_preset("hdbscan", min_cluster_size=15).fit(X)
    inliers = y >= 0
    assert model.n_clusters_ == 3
    assert adjusted_rand_score(y[inliers], model.labels_[inliers]) > 0.9
    # many uniform objects fall inside the blobs; most of the others are noise
    assert (model.labels_[~inliers] == -1).mean() > 0.3
    assert len(model.cluster_stability_) == 3
    assert model.condensed_tree_.shape[1] == 4


def test_snn_preset(uneven):
    X, y = uneven
    model = WhiBoDensityClustering.from_preset("snn").fit(X)  # 10 neighbours, eps 0.7
    inliers = y >= 0
    assert model.n_clusters_ == 3
    assert adjusted_rand_score(y[inliers], model.labels_[inliers]) > 0.9


@pytest.mark.parametrize("border", ["noise", "dbscan", "nearest"])
def test_border_components(moons, border):
    X, _ = moons
    model = WhiBoDensityClustering(density="distance", extraction="cut", border=border,
                                   eps=0.12, min_samples=8).fit(X)
    noise = (model.labels_ == -1).sum()
    star = WhiBoDensityClustering.from_preset("dbscan_star", eps=0.12, min_samples=8).fit(X)
    if border == "nearest":
        assert noise == 0
    elif border == "dbscan":
        assert noise < (star.labels_ == -1).sum()
    else:
        assert noise == (star.labels_ == -1).sum()


def test_predict(moons):
    X, _ = moons
    for preset, kwargs in (("dbscan", {"eps": 0.2}), ("hdbscan", {})):
        model = WhiBoDensityClustering.from_preset(preset, **kwargs).fit(X)
        X_new, y_new = make_moons(200, noise=0.06, random_state=1)
        predicted = model.predict(X_new)
        assert adjusted_rand_score(y_new[predicted >= 0], predicted[predicted >= 0]) > 0.95
    nearest = WhiBoDensityClustering(border="nearest").fit(X)
    np.testing.assert_array_equal(nearest.predict(X), nearest.labels_)


def test_all_noise_without_clusters():
    X = np.random.RandomState(0).uniform(size=(30, 2))
    model = WhiBoDensityClustering.from_preset("dbscan", eps=1e-3).fit(X)
    assert model.n_clusters_ == 0 and (model.labels_ == -1).all()
    assert (model.predict(X) == -1).all()


@pytest.mark.parametrize("params,match", [
    ({"extraction": "cut"}, "need eps"),
    ({"border": "dbscan"}, "need eps"),
    ({"min_cluster_size": 1}, "min_cluster_size"),
    ({"eps": -1.0}, "eps"),
    ({"density": "nope"}, "Unknown component"),
    ({"distance": "itakura_saito"}, "not symmetric"),
])
def test_errors(moons, params, match):
    with pytest.raises(ValueError, match=match):
        WhiBoDensityClustering(**params).fit(moons[0])


def test_catalogue_and_search_space():
    model = WhiBoDensityClustering.from_preset("dbscan")
    assert "estimate density" in describe(model)
    genes = {g.name for g in search_space_from_catalogue(model)}
    assert {"density", "extraction", "border", "normalization", "distance"} <= genes
    assert {"reachability", "snn"} <= set(DENSITY.names())
    assert {"cut", "eom", "leaf"} == set(EXTRACTION.names())
    assert {"noise", "dbscan", "nearest"} == set(BORDER.names())
