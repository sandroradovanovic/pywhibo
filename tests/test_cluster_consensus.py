"""WhiBoConsensusClustering: cluster ensembles from components."""

import numpy as np
import pytest
from sklearn.datasets import make_blobs, make_moons
from sklearn.metrics import adjusted_rand_score

from pywhibo import (
    WhiBoConsensusClustering,
    WhiBoDensityClustering,
    describe,
    search_space_from_catalogue,
)
from pywhibo.cluster import CONSENSUS, CONSENSUS_FEATURE_SAMPLING, CONSENSUS_SAMPLING
from pywhibo.cluster._consensus import coassociation, consensus_voting


@pytest.fixture(scope="module")
def blobs():
    return make_blobs(300, centers=4, cluster_std=1.5, random_state=3)


@pytest.mark.parametrize("consensus", ["eac", "cspa", "mcla", "voting"])
@pytest.mark.parametrize("sampling", ["none", "subsample", "bootstrap"])
def test_consensus_functions_recover_blobs(blobs, consensus, sampling):
    X, y = blobs
    model = WhiBoConsensusClustering(n_clusters=4, consensus=consensus, sampling=sampling,
                                     random_state=0).fit(X)
    assert model.n_clusters_ == 4
    assert adjusted_rand_score(y, model.labels_) > 0.9


def test_split_and_merge_eac_finds_moons():
    X, y = make_moons(300, noise=0.06, random_state=0)
    model = WhiBoConsensusClustering(n_clusters=2, k_range=(10, 30), sampling="none",
                                     linkage="single", random_state=0).fit(X)
    assert adjusted_rand_score(y, model.labels_) > 0.9


def test_lifetime_chooses_the_number_of_clusters(blobs):
    X, _ = make_blobs(300, centers=[[0, 0], [8, 0], [4, 7]], random_state=0)
    model = WhiBoConsensusClustering(n_clusters="lifetime", k_range=(2, 8), sampling="none",
                                     random_state=0).fit(X)
    assert model.n_clusters_ == 3


def test_coassociation_matrix(blobs):
    X, _ = blobs
    model = WhiBoConsensusClustering(n_clusters=4, random_state=0).fit(X)
    C = model.coassociation_
    np.testing.assert_allclose(C, C.T)
    np.testing.assert_allclose(np.diag(C), 1.0)
    assert C.min() >= 0 and C.max() <= 1
    assert model.member_labels_.shape == (20, len(X))
    seen = (model.member_labels_ >= 0).sum(axis=1)
    np.testing.assert_array_equal(seen, round(0.8 * len(X)))


def test_coassociation_counts_only_pairs_seen_together():
    members = np.array([[0, 0, 1, -1], [0, 1, -1, -1], [-1, 0, 0, 1]])
    C = coassociation(members)
    assert C[0, 1] == pytest.approx(1 / 2)  # together in member 0, apart in member 1
    assert C[1, 2] == pytest.approx(1 / 2)  # apart in member 0, together in member 2
    assert C[0, 3] == 0.0                   # never seen together


def test_voting_relabels_permuted_members():
    truth = np.repeat([0, 1, 2], 10)
    members = np.array([truth, (truth + 1) % 3, (truth + 2) % 3, truth])
    labels, _ = consensus_voting(members, 3)
    assert adjusted_rand_score(truth, labels) == pytest.approx(1.0)


@pytest.mark.parametrize("kind", ["random_subspace", "random_projection"])
def test_feature_sampling(blobs, kind):
    X, y = blobs
    X = np.hstack([X, X @ np.array([[1.0, 0.5], [0.3, 1.0]])])  # four informative features
    model = WhiBoConsensusClustering(n_clusters=4, feature_sampling=kind, max_features=0.5,
                                     random_state=0).fit(X)
    assert adjusted_rand_score(y, model.labels_) > 0.8


def test_base_estimator_without_n_clusters(blobs):
    X, _ = blobs
    base = WhiBoDensityClustering(min_cluster_size=10, border="nearest")
    model = WhiBoConsensusClustering(base, n_clusters=4, random_state=0).fit(X)
    assert model.n_clusters_ == 4


def test_reproducible(blobs):
    X, _ = blobs
    a = WhiBoConsensusClustering(n_clusters=4, random_state=3).fit(X).labels_
    b = WhiBoConsensusClustering(n_clusters=4, random_state=3).fit(X).labels_
    np.testing.assert_array_equal(a, b)


@pytest.mark.parametrize("params,match", [
    ({"n_clusters": "lifetime", "consensus": "voting"}, "lifetime"),
    ({"n_clusters": "many"}, "n_clusters"),
    ({"n_clusters": 0}, "n_clusters"),
    ({"k_range": (5, 2)}, "k_range"),
    ({"n_estimators": 0}, "n_estimators"),
    ({"max_samples": 0.0}, "max_samples"),
    ({"consensus": "nope"}, "Unknown component"),
])
def test_errors(blobs, params, match):
    with pytest.raises(ValueError, match=match):
        WhiBoConsensusClustering(**params).fit(blobs[0])


def test_catalogue_and_search_space():
    model = WhiBoConsensusClustering(consensus="mcla", feature_sampling="random_projection")
    text = describe(model)
    assert "combine clusterings" in text and "MCLA" in text
    genes = {g.name for g in search_space_from_catalogue(model)}
    assert {"consensus", "sampling", "feature_sampling", "k_range"} <= genes
    assert set(CONSENSUS.names()) == {"eac", "cspa", "mcla", "voting"}
    assert set(CONSENSUS_SAMPLING.names()) == {"none", "subsample", "bootstrap"}
    assert set(CONSENSUS_FEATURE_SAMPLING.names()) == {"random_subspace", "random_projection"}
