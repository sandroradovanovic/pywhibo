"""WhiBoClusterExplainer: IMM, ExKMC and surrogate trees."""

import warnings

import numpy as np
import pytest
from sklearn.datasets import load_iris, make_blobs

from pywhibo import (
    WhiBoClusterExplainer,
    WhiBoClustering,
    WhiBoDensityClustering,
    WhiBoTreeClassifier,
    describe,
    search_space_from_catalogue,
)
from pywhibo.cluster._explain import _best_imm_split, _route


@pytest.fixture(scope="module")
def blobs():
    return make_blobs(600, centers=5, cluster_std=1.3, random_state=4)


def _surrogate_cost(X, centers, assigned):
    return float(((X - centers[assigned]) ** 2).sum())


def test_imm_has_one_leaf_per_cluster(blobs):
    X, _ = blobs
    model = WhiBoClusterExplainer(WhiBoClustering(5, random_state=0)).fit(X)
    assert model.n_leaves_ == 5
    clusters = sorted(c for c, _ in model.rules())
    assert clusters == [0, 1, 2, 3, 4]
    assert model.agreement_ > 0.95
    assert model.price_ == pytest.approx(1.0, abs=0.05)


def test_imm_split_minimises_mistakes():
    rng = np.random.RandomState(0)
    X = rng.normal(size=(60, 3))
    centers = rng.normal(size=(3, 3))
    labels = rng.randint(3, size=60)
    own = centers[labels]
    mistakes, j, thr = _best_imm_split(X, centers, own)
    best = np.inf
    for f in range(3):
        values = np.unique(np.r_[X[:, f], centers[:, f]])
        for t in values[(values >= centers[:, f].min()) & (values < centers[:, f].max())]:
            best = min(best, int(((X[:, f] <= t) != (own[:, f] <= t)).sum()))
    assert mistakes == best
    assert int(((X[:, j] <= thr) != (own[:, j] <= thr)).sum()) == best


def test_well_separated_clusters_are_explained_exactly():
    X, _ = make_blobs(300, centers=[[0, 0], [10, 0], [0, 10]], cluster_std=0.5,
                      random_state=0)
    model = WhiBoClusterExplainer(WhiBoClustering(3, random_state=0)).fit(X)
    assert model.agreement_ == 1.0
    np.testing.assert_array_equal(model.labels_, model.reference_labels_)


def test_exkmc_lowers_the_surrogate_cost(blobs):
    X, _ = blobs
    clusterer = WhiBoClustering(5, random_state=0)
    imm = WhiBoClusterExplainer(clusterer, method="imm").fit(X)
    ex = WhiBoClusterExplainer(clusterer, method="exkmc", max_leaves=10).fit(X)
    means = imm.cluster_means_
    assert 5 < ex.n_leaves_ <= 10
    assert _surrogate_cost(X, means, ex.labels_) < _surrogate_cost(X, means, imm.labels_)
    assert ex.agreement_ >= imm.agreement_


def test_exkmc_max_leaves_as_a_multiple(blobs):
    X, _ = blobs
    model = WhiBoClusterExplainer(WhiBoClustering(5, random_state=0), method="exkmc",
                                  max_leaves=1.6).fit(X)
    assert model.n_leaves_ <= 8


def test_rules_are_intervals_and_match_predict():
    iris = load_iris(as_frame=True)
    X = iris.data
    model = WhiBoClusterExplainer(WhiBoClustering(3, random_state=0), method="exkmc",
                                  max_leaves=5).fit(X)
    text = model.export_text()
    assert "petal" in text and text.count("cluster") == model.n_leaves_
    for cluster, conditions in model.rules():
        names = [c.split(" <")[0].split(" >")[0].split("< ")[-1] for c in conditions]
        assert len(names) == len(set(names))  # one interval per feature
        assert cluster in range(3)
    np.testing.assert_array_equal(model.predict(X), model.labels_)


def test_surrogate_method(blobs):
    X, _ = blobs
    model = WhiBoClusterExplainer(WhiBoClustering(5, random_state=0), method="surrogate",
                                  max_leaves=3.0).fit(X)
    assert model.n_leaves_ <= 15 and model.agreement_ > 0.95
    assert "class:" in model.export_text()
    with pytest.raises(AttributeError, match="surrogate"):
        model.rules()
    custom = WhiBoClusterExplainer(WhiBoClustering(5, random_state=0), method="surrogate",
                                   surrogate=WhiBoTreeClassifier(max_depth=2)).fit(X)
    assert custom.n_leaves_ <= 4


def test_prefit_clusterer_keeps_feature_names():
    iris = load_iris(as_frame=True)
    fitted = WhiBoClustering(3, random_state=0).fit(iris.data)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        model = WhiBoClusterExplainer(fitted, prefit=True).fit(iris.data)
    assert model.clusterer_ is fitted
    np.testing.assert_array_equal(model.reference_labels_, fitted.predict(iris.data))


def test_noise_objects_are_not_explained(blobs):
    X, _ = blobs
    model = WhiBoClusterExplainer(WhiBoDensityClustering(min_cluster_size=15)).fit(X)
    noise = model.reference_labels_ == -1
    assert noise.any()
    assert (model.labels_ >= 0).all()  # the tree still places every object
    assert model.n_clusters_ == len(np.unique(model.reference_labels_[~noise]))


def test_route_covers_all_objects(blobs):
    X, _ = blobs
    model = WhiBoClusterExplainer(WhiBoClustering(5, random_state=0), method="exkmc",
                                  max_leaves=8).fit(X)
    assign, leaves = _route(model._tree, X)
    assert set(assign) <= set(range(len(leaves)))


@pytest.mark.parametrize("params,match", [
    ({"max_leaves": 2}, "fewer than"),
    ({"max_leaves": "many"}, "max_leaves"),
    ({"prefit": True}, "fitted clusterer"),
    ({"method": "nope"}, "Unknown component"),
])
def test_errors(blobs, params, match):
    with pytest.raises(ValueError, match=match):
        WhiBoClusterExplainer(**params).fit(blobs[0])


def test_catalogue_and_search_space():
    model = WhiBoClusterExplainer(method="exkmc")
    assert "explain clusters" in describe(model) and "ExKMC" in describe(model)
    assert "method" in {g.name for g in search_space_from_catalogue(model)}
