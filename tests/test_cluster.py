import pickle

import numpy as np
import pytest
from sklearn.datasets import make_blobs
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score
from sklearn.preprocessing import RobustScaler

from pywhibo import WhiBoClustering, cluster_component_grid
from pywhibo.cluster import DISTANCE, EVALUATION, INITIALIZATION, NORMALIZATION, UPDATE


@pytest.fixture(scope="module")
def blobs():
    return make_blobs(n_samples=300, centers=3, cluster_std=0.8, random_state=0)


def assert_valid_partition(model, X):
    labels = model.labels_
    assert labels.shape == (len(X),)
    np.testing.assert_array_equal(np.unique(labels), np.arange(model.n_clusters_))
    assert model.cluster_centers_.shape == (model.n_clusters_, X.shape[1])
    np.testing.assert_array_equal(model.predict(X), labels)


def test_default_is_kmeans(blobs):
    X, y = blobs
    model = WhiBoClustering(random_state=0).fit(X)
    assert_valid_partition(model, X)
    reference = KMeans(n_clusters=3, random_state=0).fit(X)
    assert adjusted_rand_score(reference.labels_, model.labels_) == pytest.approx(1.0)
    assert adjusted_rand_score(y, model.labels_) > 0.9


@pytest.mark.parametrize("init", INITIALIZATION.names())
def test_every_initialization(blobs, init):
    X, y = blobs
    model = WhiBoClustering(initialization=init, random_state=0).fit(X)
    assert_valid_partition(model, X)
    assert adjusted_rand_score(y, model.labels_) > 0.5


POSITIVE_DATA_UPDATES = ("geometric_mean", "harmonic_mean", "quadratic_mean")


# Updates with their own tests: positive data only, or clustering of directions (spherical).
SPECIAL_UPDATES = POSITIVE_DATA_UPDATES + ("spherical",)


@pytest.mark.parametrize("update", [u for u in UPDATE.names() if u not in SPECIAL_UPDATES])
def test_every_update(blobs, update):
    X, y = blobs
    model = WhiBoClustering(update=update, random_state=0).fit(X)
    assert_valid_partition(model, X)
    assert adjusted_rand_score(y, model.labels_) > 0.9


@pytest.mark.parametrize("update", POSITIVE_DATA_UPDATES)
def test_updates_for_positive_data(blobs, update):
    X, y = blobs
    if update != "quadratic_mean":
        with pytest.raises(ValueError, match="strictly positive"):
            WhiBoClustering(update=update, random_state=0).fit(X)
    model = WhiBoClustering(update=update, normalization="softmax", random_state=0).fit(X)
    assert adjusted_rand_score(y, model.labels_) > 0.85


@pytest.mark.parametrize("distance", DISTANCE.names())
def test_every_distance(blobs, distance):
    X, _ = blobs
    # Jensen-Shannon compares probability vectors and the KL / Itakura-Saito
    # divergences need non-negative (positive) data.
    normalization = {
        "jensen_shannon": "minmax",
        "kl_divergence": "softmax",
        "itakura_saito": "softmax",
    }.get(distance)
    model = WhiBoClustering(distance=distance, normalization=normalization, random_state=0).fit(X)
    assert_valid_partition(model, X)


@pytest.mark.parametrize("normalization", NORMALIZATION.names())
def test_every_normalization(blobs, normalization):
    X, y = blobs
    model = WhiBoClustering(normalization=normalization, random_state=0).fit(X)
    assert_valid_partition(model, X)
    assert np.all(np.isfinite(model.transform(X)))


def test_sklearn_transformer_as_normalization(blobs):
    X, y = blobs
    model = WhiBoClustering(normalization=RobustScaler(), random_state=0).fit(X)
    assert adjusted_rand_score(y, model.labels_) > 0.9


@pytest.mark.parametrize("evaluation", EVALUATION.names())
@pytest.mark.parametrize("refinement", ["local", "global"])
def test_divisive_phase_runs_with_every_evaluation(evaluation, refinement):
    X, _ = make_blobs(n_samples=200, centers=4, random_state=1)
    model = WhiBoClustering(
        n_clusters=2, max_clusters=6, evaluation=evaluation, refinement=refinement, random_state=0
    ).fit(X)
    assert 2 <= model.n_clusters_ <= 6
    assert_valid_partition(model, X)
    ks = [k for k, _ in model.evaluation_history_]
    assert ks == list(range(2, 2 + len(ks)))


@pytest.mark.parametrize("init", ["gmeans", "xmeans", "pca", "diana", "kmeans++"])
def test_divisive_bic_finds_true_number_of_clusters(init):
    X, y = make_blobs(n_samples=400, centers=5, random_state=1)
    model = WhiBoClustering(
        n_clusters=2, max_clusters=10, initialization=init, evaluation="bic", random_state=0
    ).fit(X)
    assert model.n_clusters_ == 5
    assert adjusted_rand_score(y, model.labels_) > 0.9


def test_compact_evaluation_always_divides_to_max():
    X, _ = make_blobs(n_samples=200, centers=3, random_state=0)
    model = WhiBoClustering(n_clusters=2, max_clusters=7, evaluation="compact", random_state=0).fit(X)
    assert model.n_clusters_ == 7


def test_custom_components(blobs):
    X, y = blobs

    def first_points(X, k, rng, metric):
        return X[:k].copy()

    def trimmed(members, metric):
        return np.median(members, axis=0)

    def negative_spread(X, labels, centers, metric, cache):
        return -float(((X - centers[labels]) ** 2).sum()) - 50.0 * len(centers)

    model = WhiBoClustering(
        n_clusters=2, max_clusters=6, initialization=first_points, update=trimmed,
        evaluation=negative_spread, distance=lambda u, v: np.abs(u - v).sum(), random_state=0,
    ).fit(X)
    assert_valid_partition(model, X)


def test_reproducible_and_picklable(blobs):
    X, _ = blobs
    params = dict(n_clusters=2, max_clusters=5, initialization="xmeans", update="online", random_state=42)
    a = WhiBoClustering(**params).fit(X)
    b = WhiBoClustering(**params).fit(X)
    np.testing.assert_array_equal(a.labels_, b.labels_)
    c = pickle.loads(pickle.dumps(a))
    np.testing.assert_array_equal(c.predict(X), a.labels_)


def test_parameter_validation(blobs):
    X, _ = blobs
    with pytest.raises(ValueError, match="n_samples=2 should be >= n_clusters=3"):
        WhiBoClustering().fit(X[:2])
    with pytest.raises(ValueError, match="max_clusters"):
        WhiBoClustering(n_clusters=4, max_clusters=2).fit(X)
    with pytest.raises(ValueError, match="refinement"):
        WhiBoClustering(refinement="both").fit(X)
    with pytest.raises(ValueError, match="Available"):
        WhiBoClustering(initialization="nope").fit(X)


def test_component_grid_matches_paper():
    grid = cluster_component_grid()
    assert np.prod([len(v) for v in grid.values()]) == 1008
    for key, values in grid.items():
        registry = {"initialization": INITIALIZATION, "distance": DISTANCE, "update": UPDATE,
                    "evaluation": EVALUATION}.get(key)
        if registry is not None:
            assert all(v in registry for v in values)
