"""Semi-supervised clustering: pairwise constraints and seeds."""

import numpy as np
import pytest
from sklearn.datasets import make_blobs
from sklearn.metrics import adjusted_rand_score

from pywhibo import WhiBoClustering
from pywhibo.cluster import CONSTRAINTS


@pytest.fixture(scope="module")
def corners():
    """Four blobs at the corners of a wide rectangle; the truth is top vs bottom,
    while k-means prefers left vs right."""
    X, blob = make_blobs(400, centers=[[-3, 2], [3, 2], [-3, -2], [3, -2]], cluster_std=0.6,
                         random_state=0)
    return X, blob, (blob >= 2).astype(int)


def _pairs(y, rng, n_pairs=100):
    pairs = rng.choice(len(y), (n_pairs, 2))
    pairs = pairs[pairs[:, 0] != pairs[:, 1]]
    same = y[pairs[:, 0]] == y[pairs[:, 1]]
    return pairs[same], pairs[~same]


def _balanced_labels(y, blob, per_blob=5, seed=0):
    rng = np.random.RandomState(seed)
    partial = np.full(len(y), -1)
    for b in np.unique(blob):
        idx = rng.choice(np.flatnonzero(blob == b), per_blob, replace=False)
        partial[idx] = y[idx]
    return partial


def test_kmeans_alone_finds_the_other_grouping(corners):
    X, _, y = corners
    assert adjusted_rand_score(y, WhiBoClustering(2, random_state=0).fit(X).labels_) < 0.1


@pytest.mark.parametrize("kind,threshold", [("cop", 0.99), ("pck", 0.8)])
def test_pairwise_constraints_steer_the_partition(corners, kind, threshold):
    X, _, y = corners
    ml, cl = _pairs(y, np.random.RandomState(0))
    model = WhiBoClustering(2, constraints=kind, random_state=0).fit(
        X, must_link=ml, cannot_link=cl)
    assert adjusted_rand_score(y, model.labels_) > threshold
    if kind == "cop":
        assert model.n_violations_ == 0


def test_cop_satisfies_every_constraint(corners):
    X, _, y = corners
    ml, cl = _pairs(y, np.random.RandomState(3), n_pairs=200)
    labels = WhiBoClustering(2, constraints="cop", random_state=1).fit(
        X, must_link=ml, cannot_link=cl).labels_
    assert (labels[ml[:, 0]] == labels[ml[:, 1]]).all()
    assert (labels[cl[:, 0]] != labels[cl[:, 1]]).all()


def test_partial_labels_give_pairwise_constraints(corners):
    X, blob, y = corners
    partial = _balanced_labels(y, blob)
    model = WhiBoClustering(2, constraints="cop", random_state=0).fit(X, partial)
    labelled = partial >= 0
    for c in (0, 1):  # every labelled class sits in a single cluster, different per class
        assert len(np.unique(model.labels_[partial == c])) == 1
    assert model.labels_[partial == 0][0] != model.labels_[partial == 1][0]
    np.testing.assert_array_equal(model.classes_, [0, 1])
    assert labelled.sum() == 20


@pytest.mark.parametrize("kind", ["seeded", "seed_constrained"])
def test_seeds_select_the_grouping(corners, kind):
    X, blob, y = corners
    model = WhiBoClustering(2, constraints=kind, random_state=0).fit(
        X, _balanced_labels(y, blob))
    assert adjusted_rand_score(y, model.labels_) > 0.99


def test_seed_constrained_keeps_labelled_objects(corners):
    X, blob, y = corners
    partial = _balanced_labels(y, blob, per_blob=3)
    partial[np.flatnonzero(partial == 0)[0]] = 1  # a "wrong" label is still kept
    model = WhiBoClustering(2, constraints="seed_constrained", random_state=0).fit(X, partial)
    for c in (0, 1):
        assert (model.labels_[partial == c] == c).all()
    assert model.n_violations_ == 0


def test_more_clusters_than_seeded_classes(corners):
    X, blob, y = corners
    model = WhiBoClustering(4, constraints="seeded", random_state=0).fit(
        X, _balanced_labels(y, blob))
    assert model.n_clusters_ == 4


def test_labels_ignored_without_constraints(corners):
    X, _, y = corners
    a = WhiBoClustering(2, random_state=0).fit(X).labels_
    b = WhiBoClustering(2, random_state=0).fit(X, y).labels_
    np.testing.assert_array_equal(a, b)


def test_fit_predict_forwards_constraints(corners):
    X, _, y = corners
    ml, cl = _pairs(y, np.random.RandomState(0))
    labels = WhiBoClustering(2, constraints="cop", random_state=0).fit_predict(
        X, must_link=ml, cannot_link=cl)
    assert adjusted_rand_score(y, labels) > 0.99


@pytest.mark.parametrize("params,fit_kwargs,match", [
    ({"constraints": "cop", "assignment": "fuzzy"}, {}, "assignment='hard'"),
    ({"constraints": "cop", "update": "online"}, {}, "batch update"),
    ({"constraints": "cop", "n_clusters": 1, "max_clusters": 3}, {}, "division"),
    ({"constraints": "pck", "merge": "closest"}, {}, "merging"),
    ({}, {"must_link": [[0, 1]]}, "constraints component"),
    ({"constraints": "cop"}, {"must_link": [[0, 1]], "cannot_link": [[1, 0]]}, "both"),
    ({"constraints": "cop"}, {"must_link": [[0, 1, 2]]}, "shape"),
    ({"constraints": "cop"}, {"must_link": [[0, 999]]}, "outside"),
    ({"constraints": "cop"}, {"must_link": [[0.5, 1.0]]}, "integer"),
    ({"constraints": "seeded"}, {}, "partial labels"),
    ({"constraints": "seeded"}, {"y": np.arange(400) % 3}, "classes"),
    ({"constraints": "pck", "constraint_weight": -1.0}, {}, "constraint_weight"),
    ({"constraints": "nope"}, {}, "Unknown component"),
])
def test_constraint_errors(corners, params, fit_kwargs, match):
    X = corners[0]
    with pytest.raises(ValueError, match=match):
        WhiBoClustering(**{"n_clusters": 2, **params}).fit(X, **fit_kwargs)


def test_constraints_registry_is_not_searched():
    from pywhibo import search_space_from_catalogue

    assert not CONSTRAINTS.searchable
    assert "constraints" not in search_space_from_catalogue(WhiBoClustering())
