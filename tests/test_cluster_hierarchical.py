"""WhiBoHierarchicalClustering: Lance-Williams linkages and dendrogram cuts."""

import numpy as np
import pytest
from scipy.cluster.hierarchy import linkage as scipy_linkage
from scipy.spatial.distance import pdist, squareform
from sklearn.cluster import AgglomerativeClustering
from sklearn.datasets import make_blobs, make_moons
from sklearn.metrics import adjusted_rand_score

from pywhibo import WhiBoHierarchicalClustering, describe, search_space_from_catalogue
from pywhibo.cluster import CUT, LINKAGE
from pywhibo.cluster._hierarchical import LANCE_WILLIAMS, lance_williams_linkage


@pytest.fixture(scope="module")
def blobs():
    return make_blobs(150, centers=[[0, 0], [10, 0], [5, 8.7]], cluster_std=1.0,
                      random_state=1)


@pytest.mark.parametrize("name", sorted(LANCE_WILLIAMS))
def test_generic_lance_williams_equals_scipy(name):
    X, _ = make_blobs(80, centers=3, random_state=0)
    update, squared = LANCE_WILLIAMS[name]
    Z = lance_williams_linkage(squareform(pdist(X)), update, squared)
    ref = scipy_linkage(pdist(X), method=name)
    np.testing.assert_allclose(np.sort(Z[:, 2]), np.sort(ref[:, 2]), rtol=1e-10)
    np.testing.assert_allclose(Z[:, 3], ref[:, 3])


@pytest.mark.parametrize("name", ["single", "complete", "average", "ward"])
def test_partitions_equal_sklearn(blobs, name):
    X, _ = blobs
    ours = WhiBoHierarchicalClustering(3, linkage=name).fit(X)
    ref = AgglomerativeClustering(3, linkage=name).fit(X)
    assert adjusted_rand_score(ours.labels_, ref.labels_) == pytest.approx(1.0)


def test_single_linkage_follows_moons():
    X, y = make_moons(300, noise=0.04, random_state=0)
    model = WhiBoHierarchicalClustering(2, linkage="single").fit(X)
    assert adjusted_rand_score(y, model.labels_) == pytest.approx(1.0)


def test_flexible_and_custom_linkages(blobs):
    X, y = blobs
    flexible = WhiBoHierarchicalClustering.from_preset("flexible", n_clusters=3).fit(X)
    assert adjusted_rand_score(y, flexible.labels_) > 0.9

    def average(n_i, n_j, n_k, d_ki, d_kj, d_ij):
        return (n_i * d_ki + n_j * d_kj) / (n_i + n_j)

    custom = WhiBoHierarchicalClustering(3, linkage=average).fit(X)
    upgma = WhiBoHierarchicalClustering(3, linkage="average").fit(X)
    np.testing.assert_allclose(np.sort(custom.linkage_matrix_[:, 2]),
                               np.sort(upgma.linkage_matrix_[:, 2]))


def test_flexible_beta_zero_is_weighted_average(blobs):
    X, _ = blobs
    flex = WhiBoHierarchicalClustering(3, linkage="flexible", flexible_beta=0.0).fit(X)
    wpgma = WhiBoHierarchicalClustering(3, linkage="weighted").fit(X)
    np.testing.assert_allclose(flex.linkage_matrix_[:, 2], wpgma.linkage_matrix_[:, 2])


@pytest.mark.parametrize("cut,extra", [("largest_gap", {}), ("mojena", {}),
                                       ("evaluation", {"evaluation": "silhouette"}),
                                       ("evaluation", {"evaluation": "calinski_harabasz"}),
                                       ("distance_threshold", {"distance_threshold": 20.0})])
def test_cuts_find_the_number_of_clusters(blobs, cut, extra):
    X, y = blobs
    model = WhiBoHierarchicalClustering(linkage="ward", cut=cut, **extra).fit(X)
    assert model.n_clusters_ == 3
    assert adjusted_rand_score(y, model.labels_) > 0.95


@pytest.mark.parametrize("threshold", [0.8, 1.0, 1.5, 2.5])
def test_inconsistency_cut_stays_in_range(blobs, threshold):
    model = WhiBoHierarchicalClustering(linkage="average", cut="inconsistency",
                                        inconsistency_threshold=threshold, min_clusters=2,
                                        max_clusters=8).fit(blobs[0])
    assert 2 <= model.n_clusters_ <= 8


def test_evaluation_cut_records_history(blobs):
    model = WhiBoHierarchicalClustering(linkage="ward", cut="evaluation", min_clusters=2,
                                        max_clusters=6).fit(blobs[0])
    assert [k for k, _ in model.evaluation_history_] == [2, 3, 4, 5, 6]


def test_outputs(blobs):
    X, _ = blobs
    model = WhiBoHierarchicalClustering(3, normalization="z", distance="manhattan").fit(X)
    assert model.linkage_matrix_.shape == (len(X) - 1, 4)
    assert model.cluster_centers_.shape == (3, 2)
    assert model.labels_[0] == 0  # clusters numbered by their first object
    np.testing.assert_array_equal(model.predict(X), model.labels_)
    np.testing.assert_array_equal(model.fit_predict(X), model.labels_)


@pytest.mark.parametrize("params,match", [
    ({"linkage": "nope"}, "Unknown component"),
    ({"cut": "distance_threshold"}, "distance_threshold"),
    ({"distance": "kl_divergence"}, "not symmetric"),
    ({"flexible_beta": 1.0}, "flexible_beta"),
    ({"n_clusters": 0}, "n_clusters"),
    ({"min_clusters": 5, "max_clusters": 3}, "max_clusters"),
])
def test_errors(blobs, params, match):
    with pytest.raises(ValueError, match=match):
        WhiBoHierarchicalClustering(**params).fit(blobs[0])


def test_catalogue_and_search_space():
    model = WhiBoHierarchicalClustering(linkage="ward", cut="mojena")
    text = describe(model)
    assert "link clusters" in text and "Ward" in text
    genes = {g.name for g in search_space_from_catalogue(model)}
    assert {"linkage", "cut", "normalization", "distance"} <= genes
    assert "single" in LINKAGE.names() and "mojena" in CUT.names()
