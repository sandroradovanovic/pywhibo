import numpy as np
import pytest
from sklearn.datasets import load_diabetes, load_iris, load_wine, make_classification
from sklearn.model_selection import cross_val_score
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.utils.estimator_checks import parametrize_with_checks

from pywhibo.neighbors import (
    DISTANCE,
    FEATURE_WEIGHTING,
    NEIGHBORS_PRESETS,
    NORMALIZATION,
    PROTOTYPE_GENERATION,
    PROTOTYPE_SELECTION,
    VOTE_WEIGHTING,
    WhiBoKNNClassifier,
    WhiBoKNNRegressor,
    neighbors_component_grid,
)
from pywhibo.neighbors._components import Space


@pytest.fixture(scope="module")
def wine():
    return load_wine(return_X_y=True)


@pytest.mark.parametrize("loader", [load_iris, load_wine])
@pytest.mark.parametrize("k", [1, 3, 5, 8])
def test_default_matches_sklearn(loader, k):
    # Same neighbours (scikit-learn's NearestNeighbors) and the same tie rule (first class).
    X, y = loader(return_X_y=True)
    ours = WhiBoKNNClassifier(n_neighbors=k).fit(X, y)
    ref = KNeighborsClassifier(n_neighbors=k).fit(X, y)
    np.testing.assert_array_equal(ours.predict(X), ref.predict(X))
    np.testing.assert_allclose(ours.predict_proba(X), ref.predict_proba(X))


@pytest.mark.parametrize("metric,sk", [("manhattan", "manhattan"), ("chebyshev", "chebyshev")])
def test_distance_weighting_matches_sklearn(metric, sk):
    X, y = load_iris(return_X_y=True)
    ours = WhiBoKNNClassifier(distance=metric, vote_weighting="inverse_distance").fit(X, y)
    ref = KNeighborsClassifier(metric=sk, weights="distance").fit(X, y)
    np.testing.assert_allclose(ours.predict_proba(X[::3] + 0.01), ref.predict_proba(X[::3] + 0.01))


def test_regressor_matches_sklearn():
    X, y = load_diabetes(return_X_y=True)
    ours = WhiBoKNNRegressor(n_neighbors=7).fit(X, y)
    ref = KNeighborsRegressor(n_neighbors=7).fit(X, y)
    np.testing.assert_allclose(ours.predict(X), ref.predict(X))


def test_chunked_search_matches_bruteforce():
    rng = np.random.default_rng(0)
    R, Q = rng.random((60, 4)), rng.random((25, 4))
    for metric in ("cosine", "canberra", "braycurtis", "euclidean"):
        space = Space(metric)
        D, I = space.kneighbors(Q, R, 6)
        full = space.cdist(Q, R)
        np.testing.assert_allclose(D, np.sort(full, axis=1)[:, :6])
        D, I = space.kneighbors(R, R, 4, exclude_self=True)
        assert not (I == np.arange(len(R))[:, None]).any()


@pytest.mark.parametrize("distance", sorted(DISTANCE.names()))
def test_every_distance(wine, distance):
    X, y = wine
    clf = WhiBoKNNClassifier(distance=distance, normalization="z").fit(X, y)
    assert clf.score(X, y) > 0.85


@pytest.mark.parametrize("weighting", sorted(VOTE_WEIGHTING.names()))
@pytest.mark.parametrize("neighbourhood", ["k", "radius", "adaptive"])
def test_every_weighting_and_neighbourhood(wine, weighting, neighbourhood):
    X, y = wine
    clf = WhiBoKNNClassifier(normalization="z", vote_weighting=weighting,
                             neighbourhood=neighbourhood, radius=3.0, n_neighbors=7)
    assert cross_val_score(clf, X, y, cv=3).mean() > 0.85
    proba = clf.fit(X, y).predict_proba(X)
    np.testing.assert_allclose(proba.sum(axis=1), 1.0)


@pytest.mark.parametrize("normalization", sorted(NORMALIZATION.names()))
def test_every_normalization(wine, normalization):
    X, y = wine
    clf = WhiBoKNNClassifier(normalization=normalization).fit(X, y)
    assert clf.predict(X).shape == y.shape


@pytest.mark.parametrize("selection", sorted(PROTOTYPE_SELECTION.names()))
def test_prototype_selection(wine, selection):
    X, y = wine
    k = 1 if selection == "cnn" else 5  # condensing is designed for 1-NN
    clf = WhiBoKNNClassifier(n_neighbors=k, normalization="z", prototype_selection=selection,
                             random_state=0).fit(X, y)
    assert 0 < len(clf.prototypes_) <= len(X)
    assert set(clf.prototype_labels_) == set(y)
    assert cross_val_score(clf, X, y, cv=3).mean() > 0.85


def test_cnn_is_consistent_and_condenses(wine):
    X, y = wine
    clf = WhiBoKNNClassifier(n_neighbors=1, normalization="z", prototype_selection="cnn",
                             random_state=0).fit(X, y)
    assert len(clf.prototypes_) < len(X) / 2
    assert clf.score(X, y) == 1.0  # CNN keeps a training-consistent subset


def test_enn_removes_noise():
    X, y = make_classification(300, 5, n_informative=3, flip_y=0.15, random_state=0)
    clf = WhiBoKNNClassifier(prototype_selection="enn").fit(X, y)
    assert len(clf.prototypes_) < len(X)
    renn = WhiBoKNNClassifier(prototype_selection="renn").fit(X, y)
    assert len(renn.prototypes_) <= len(clf.prototypes_)


@pytest.mark.parametrize("generation", sorted(PROTOTYPE_GENERATION.names()))
def test_prototype_generation(wine, generation):
    X, y = wine
    clf = WhiBoKNNClassifier(n_neighbors=1, normalization="z", prototype_generation=generation,
                             n_prototypes=3, random_state=0).fit(X, y)
    assert len(clf.prototypes_) == 9
    assert cross_val_score(clf, X, y, cv=3).mean() > 0.85


@pytest.mark.parametrize("weighting", sorted(FEATURE_WEIGHTING.names()))
def test_feature_weighting(weighting):
    rng = np.random.default_rng(0)
    X, y = make_classification(300, 4, n_informative=4, n_redundant=0, random_state=0)
    X = np.hstack([X, rng.normal(size=(300, 6)) * 5])  # loud noise features
    plain = cross_val_score(WhiBoKNNClassifier(normalization="z"), X, y, cv=3).mean()
    clf = WhiBoKNNClassifier(normalization="z", feature_weighting=weighting, random_state=0)
    weighted = cross_val_score(clf, X, y, cv=3).mean()
    w = clf.fit(X, y).feature_weights_
    assert w[:4].mean() > w[4:].mean()
    assert weighted > plain - 0.05
    if weighting == "relief":
        assert weighted > plain


def test_adaptive_k_per_prototype(wine):
    X, y = wine
    clf = WhiBoKNNClassifier(neighbourhood="adaptive", n_neighbors=9, normalization="z").fit(X, y)
    assert clf.prototype_k_.shape == (len(X),)
    assert clf.prototype_k_.min() >= 1 and clf.prototype_k_.max() <= 9


def test_radius_falls_back_to_nearest(wine):
    X, y = wine
    clf = WhiBoKNNClassifier(neighbourhood="radius", radius=1e-9, n_neighbors=1).fit(X, y)
    np.testing.assert_array_equal(clf.predict(X + 1e-3),
                                  WhiBoKNNClassifier(n_neighbors=1).fit(X, y).predict(X + 1e-3))


def test_regressor_components():
    X, y = load_diabetes(return_X_y=True)
    for kw in [dict(vote_weighting="gaussian"), dict(neighbourhood="adaptive", n_neighbors=15),
               dict(neighbourhood="radius", radius=0.1), dict(feature_weighting="mutual_information",
                                                              random_state=0)]:
        reg = WhiBoKNNRegressor(normalization="z", **kw)
        assert cross_val_score(reg, X, y, cv=3).mean() > 0.2
    with pytest.raises(ValueError, match="relief"):
        WhiBoKNNRegressor(feature_weighting="relief").fit(X, y)


def test_presets_and_grid(wine):
    X, y = wine
    for name in NEIGHBORS_PRESETS:
        clf = WhiBoKNNClassifier.from_preset(name, normalization="z", random_state=0)
        assert cross_val_score(clf, X, y, cv=3).mean() > 0.85
    grid = neighbors_component_grid()
    assert np.prod([len(v) for v in grid.values()]) == 1152
    with pytest.raises(ValueError):
        WhiBoKNNClassifier.from_preset("nope")


def test_determinism(wine):
    X, y = wine
    kw = dict(prototype_generation="lvq1", prototype_selection="cnn",
              feature_weighting="relief", random_state=3)
    a = WhiBoKNNClassifier(**kw).fit(X, y).predict_proba(X)
    b = WhiBoKNNClassifier(**kw).fit(X, y).predict_proba(X)
    np.testing.assert_array_equal(a, b)


def test_custom_callables(wine):
    X, y = wine
    clf = WhiBoKNNClassifier(
        normalization="z",
        distance=lambda u, v: np.abs(u - v).sum(),
        vote_weighting=lambda D, M, bw, d: np.exp(-D),
    ).fit(X, y)
    assert clf.score(X, y) > 0.9


def test_invalid_parameters(wine):
    X, y = wine
    for kw in [dict(n_neighbors=0), dict(neighbourhood="nope"), dict(radius=-1),
               dict(distance="nope"), dict(vote_weighting="nope"), dict(editing_neighbors=0)]:
        with pytest.raises(ValueError):
            WhiBoKNNClassifier(**kw).fit(X, y)


def test_catalogued():
    from pywhibo._registry import registries

    params = {r.parameter for r in registries("neighbors")}
    assert {"normalization", "distance", "neighbourhood", "vote_weighting",
            "prototype_selection", "prototype_generation", "feature_weighting"} <= params
    for registry in registries("neighbors"):
        for info in registry:
            assert info.description and info.source and info.reference


@parametrize_with_checks([
    WhiBoKNNClassifier(),
    WhiBoKNNClassifier(normalization="z", vote_weighting="optimal", distance="mahalanobis"),
    WhiBoKNNClassifier(neighbourhood="radius", vote_weighting="gaussian"),
    WhiBoKNNClassifier(neighbourhood="adaptive", prototype_selection="enn",
                       feature_weighting="relief", random_state=0),
    WhiBoKNNClassifier(n_neighbors=1, prototype_selection="cnn", random_state=0),
    WhiBoKNNClassifier(prototype_generation="cluster_centres", random_state=0),
    WhiBoKNNRegressor(),
    WhiBoKNNRegressor(neighbourhood="adaptive", vote_weighting="dudani"),
    WhiBoKNNClassifier(distance="ivanovic", vote_weighting="inverse_distance"),
    WhiBoKNNRegressor(distance="ivanovic_squared", normalization="z"),
])
def test_sklearn_compatible(estimator, check):
    check(estimator)
