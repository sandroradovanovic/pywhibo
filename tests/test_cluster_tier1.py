"""Tests of the "tier 1" clustering components (split tests, soft and noise assignments,
seeders, validity indices, Ward merge, Bregman divergences, robust/power normalizations and
the Minkowski centre)."""

import pickle

import numpy as np
import pytest
from scipy.spatial.distance import cdist
from sklearn.datasets import make_blobs
from sklearn.metrics import adjusted_rand_score
from sklearn.preprocessing import PowerTransformer

from pywhibo import WhiBoClustering
from pywhibo.catalogue import catalogue
from pywhibo.cluster import (
    ASSIGNMENT,
    DISTANCE,
    EVALUATION,
    INITIALIZATION,
    MERGE,
    NORMALIZATION,
    SPLIT_DECISION,
    UPDATE,
)
from pywhibo.cluster._components import (
    BregmanMetric,
    anomalous_patterns,
    assign_noise_cluster,
    entropy_memberships,
    lp_center,
    lp_center_1d,
    noise_threshold,
)

NEW = {
    "split_decision": ["duda_hart", "beale", "pseudo_t2"],
    "assignment": ["entropy", "noise_cluster"],
    "initialization": ["greedy_kmeans++", "var_part", "kaufman", "anomalous_pattern"],
    "evaluation": ["generalized_dunn", "cop", "c_index", "simplified_silhouette"],
    "merge": ["ward"],
    "distance": ["kl_divergence", "itakura_saito"],
    "normalization": ["robust", "yeo_johnson"],
    "update": ["lp_center"],
}


@pytest.fixture(scope="module")
def blobs():
    return make_blobs(n_samples=300, centers=3, cluster_std=0.8, random_state=0)


@pytest.fixture(scope="module")
def separated():
    return make_blobs(n_samples=300, centers=[[0, 0], [10, 0], [0, 10]], cluster_std=1.0,
                      random_state=3)


@pytest.fixture(scope="module")
def five_blobs():
    return make_blobs(n_samples=400, centers=5, random_state=1)


def assert_valid_partition(model, X, allow_noise=False, check_predict=True):
    labels = model.labels_
    assert labels.shape == (len(X),)
    found = np.unique(labels[labels >= 0]) if allow_noise else np.unique(labels)
    np.testing.assert_array_equal(found, np.arange(model.n_clusters_))
    assert model.cluster_centers_.shape == (model.n_clusters_, X.shape[1])
    if check_predict:
        np.testing.assert_array_equal(model.predict(X), labels)


# ---------------------------------------------------------------------------
# Catalogue
# ---------------------------------------------------------------------------


def test_new_components_are_catalogued():
    entries = {(c.parameter, c.name): c for c in catalogue("cluster")}
    for parameter, names in NEW.items():
        for name in names:
            entry = entries[(parameter, name)]
            assert entry.description and entry.source and entry.reference


def test_search_space_contains_new_components_and_parameters():
    space = WhiBoClustering._search_parameters()
    for parameter, names in NEW.items():
        assert set(names) <= set(space[parameter])
    assert None in space["split_alpha"]
    assert "noise_factor" in space and "minkowski_p" in space
    for param in ("split_alpha", "noise_factor"):
        for value in space[param]:
            WhiBoClustering().set_params(**{param: value})


# ---------------------------------------------------------------------------
# Split decisions
# ---------------------------------------------------------------------------


def _two_way(X, seed=0):
    model = WhiBoClustering(n_clusters=2, random_state=seed).fit(X)
    return model.cluster_centers_, model.labels_


@pytest.mark.parametrize("decision", NEW["split_decision"])
def test_split_decisions_accept_true_split_reject_gaussian(decision):
    decide = SPLIT_DECISION.get(decision)
    rng = np.random.default_rng(0)
    two = np.vstack([rng.normal(0, 1, (150, 2)), rng.normal(8, 1, (150, 2))])
    centers, labels = _two_way(two)
    accept, priority = decide(two, two.mean(axis=0), centers, labels, "euclidean")
    assert accept and priority > 0
    for n, p in [(60, 2), (300, 2), (300, 5), (1000, 3)]:
        one = rng.normal(size=(n, p))
        centers, labels = _two_way(one)
        accept, _ = decide(one, one.mean(axis=0), centers, labels, "euclidean")
        assert not accept, (n, p)


@pytest.fixture(scope="module")
def nested():
    """Two far groups of two clusters each: every binary split on the way is clear."""
    return make_blobs(n_samples=400, centers=[[0, 0], [6, 0], [60, 0], [66, 0]],
                      cluster_std=1.0, random_state=0)


@pytest.mark.parametrize("decision", NEW["split_decision"])
def test_split_decisions_find_true_k(nested, decision):
    X, y = nested
    model = WhiBoClustering(n_clusters=1, max_clusters=10, split_decision=decision,
                            initialization="gmeans", random_state=0).fit(X)
    assert model.n_clusters_ == 4
    assert adjusted_rand_score(y, model.labels_) > 0.99
    assert [k for k, _ in model.evaluation_history_] == list(range(1, 5))


@pytest.mark.parametrize("decision", ["duda_hart", "pseudo_t2"])
def test_duda_hart_finds_five_blobs(five_blobs, decision):
    X, y = five_blobs
    model = WhiBoClustering(n_clusters=1, max_clusters=10, split_decision=decision,
                            initialization="gmeans", random_state=0).fit(X)
    assert model.n_clusters_ == 5
    assert adjusted_rand_score(y, model.labels_) > 0.9


def test_beale_is_conservative(five_blobs):
    # Beale's F reference ignores that the split was optimised; it only accepts splits into
    # clearly separated halves, so on five moderately separated blobs it stops early.
    X, _ = five_blobs
    beale = WhiBoClustering(n_clusters=1, max_clusters=10, split_decision="beale",
                            initialization="gmeans", random_state=0).fit(X)
    duda = WhiBoClustering(n_clusters=1, max_clusters=10, split_decision="duda_hart",
                           initialization="gmeans", random_state=0).fit(X)
    assert beale.n_clusters_ < duda.n_clusters_


def test_duda_hart_matches_formula_and_pseudo_t2_agrees():
    rng = np.random.default_rng(1)
    X = np.vstack([rng.normal(0, 1, (40, 3)), rng.normal(2.0, 1, (40, 3))])
    centers, labels = _two_way(X)
    n, p = X.shape
    je1 = ((X - X.mean(axis=0)) ** 2).sum()
    je2 = sum(((X[labels == c] - X[labels == c].mean(axis=0)) ** 2).sum() for c in (0, 1))
    spread = np.sqrt(2 * (1 - 8 / (np.pi**2 * p)) / (n * p))
    z_obs = (1 - 2 / (np.pi * p) - je2 / je1) / spread
    duda = SPLIT_DECISION.get("duda_hart")
    pseudo = SPLIT_DECISION.get("pseudo_t2")
    accept, priority = duda(X, None, centers, labels, "euclidean")
    assert priority == pytest.approx(z_obs)
    assert accept == (z_obs > 3.20)
    _, t2 = pseudo(X, None, centers, labels, "euclidean")
    assert t2 == pytest.approx((je1 - je2) / (je2 / (n - 2)))
    # Same decision as Duda-Hart, at the default and at other levels.
    for alpha in (None, 1e-6, 0.05, 0.4):
        assert (duda(X, None, centers, labels, "euclidean", alpha=alpha)[0]
                == pseudo(X, None, centers, labels, "euclidean", alpha=alpha)[0])


def test_split_alpha_controls_splitting(five_blobs):
    X, _ = five_blobs
    for decision in NEW["split_decision"]:
        strict = WhiBoClustering(n_clusters=1, max_clusters=10, split_decision=decision,
                                 split_alpha=1e-300, initialization="gmeans",
                                 random_state=0).fit(X)
        assert strict.n_clusters_ == 1
        loose = WhiBoClustering(n_clusters=1, max_clusters=10, split_decision=decision,
                                split_alpha=0.5, initialization="gmeans", random_state=0).fit(X)
        default = WhiBoClustering(n_clusters=1, max_clusters=10, split_decision=decision,
                                  initialization="gmeans", random_state=0).fit(X)
        assert loose.n_clusters_ > default.n_clusters_


def test_split_decisions_degenerate_inputs():
    X = np.array([[0.0, 0.0], [1.0, 1.0]])
    for decision in NEW["split_decision"]:
        assert SPLIT_DECISION.get(decision)(X, None, X, np.array([0, 1]), "euclidean") == \
            (False, 0.0)
    same = np.zeros((10, 2))
    for decision in NEW["split_decision"]:
        assert not SPLIT_DECISION.get(decision)(same, None, same[:2],
                                                np.r_[np.zeros(5), np.ones(5)], None)[0]


# ---------------------------------------------------------------------------
# Assignments
# ---------------------------------------------------------------------------


def test_entropy_memberships():
    D = np.array([[0.0, 1.0], [1.0, 1.0], [2.0, np.inf], [np.inf, np.inf]])
    U = entropy_memberships(D, temperature=1.0)
    np.testing.assert_allclose(U.sum(axis=1), 1.0)
    np.testing.assert_allclose(U[0], [1 / (1 + np.exp(-1)), np.exp(-1) / (1 + np.exp(-1))])
    np.testing.assert_allclose(U[1:], [[0.5, 0.5], [1.0, 0.0], [0.5, 0.5]])
    hot = entropy_memberships(D[:1], temperature=1e6)
    cold = entropy_memberships(D[:1], temperature=1e-6)
    np.testing.assert_allclose(hot, [[0.5, 0.5]], atol=1e-5)
    np.testing.assert_allclose(cold, [[1.0, 0.0]])


def test_entropy_assignment(blobs):
    X, y = blobs
    model = WhiBoClustering(assignment="entropy", random_state=0).fit(X)
    assert_valid_partition(model, X)
    assert adjusted_rand_score(y, model.labels_) > 0.9
    U = model.membership_
    np.testing.assert_allclose(U.sum(axis=1), 1.0)
    np.testing.assert_array_equal(U.argmax(axis=1), model.labels_)
    assert model.temperature_ > 0
    soft = WhiBoClustering(assignment="entropy", temperature=50 * model.temperature_,
                           random_state=0).fit(X)
    assert soft.membership_.max(axis=1).mean() < U.max(axis=1).mean()
    cold = WhiBoClustering(assignment="entropy", temperature=1e-8, random_state=0).fit(X)
    hard = WhiBoClustering(random_state=0).fit(X)
    np.testing.assert_allclose(cold.cluster_centers_, hard.cluster_centers_, atol=1e-8)
    assert cold.temperature_ == 1e-8
    assert not hasattr(hard, "temperature_")
    with pytest.raises(ValueError, match="requires update='mean'"):
        WhiBoClustering(assignment="entropy", update="median").fit(X)


def test_entropy_with_division_and_spherical(five_blobs):
    X, _ = five_blobs
    model = WhiBoClustering(n_clusters=2, max_clusters=8, assignment="entropy",
                            initialization="gmeans", evaluation="bic", random_state=0).fit(X)
    assert model.n_clusters_ == 5
    assert model.membership_.shape == (len(X), 5)
    sph = WhiBoClustering(assignment="entropy", update="spherical", distance="cosine",
                          random_state=0).fit(X + 20)
    np.testing.assert_allclose(np.linalg.norm(sph.cluster_centers_, axis=1), 1.0)


def test_noise_threshold_and_assignment():
    D = np.array([[1.0, 5.0], [1.0, 4.0], [1.0, 9.0], [100.0, 120.0]])
    # First pass: 3 * mean(1, 1, 1, 100) = 77.25; then 3 * mean(1, 1, 1) = 3.
    assert noise_threshold(D, factor=3.0) == pytest.approx(3.0)
    assert noise_threshold(D, delta=50.0) == 50.0
    np.testing.assert_array_equal(assign_noise_cluster(D), [0, 0, 0, -1])
    np.testing.assert_array_equal(assign_noise_cluster(D, delta=200.0), [0, 0, 0, 0])
    # A too small fixed delta would make everything noise: fall back to hard assignment.
    np.testing.assert_array_equal(assign_noise_cluster(D, delta=0.5), [0, 0, 0, 0])


def test_noise_cluster_flags_far_outliers(separated):
    X, y = separated
    outliers = np.array([[60.0, 60.0], [-60.0, 50.0], [55.0, -70.0], [-50.0, -50.0]])
    Xo = np.vstack([X, outliers])
    # Like trimmed k-means, noise clustering relies on restarts: a seed placed on an outlier
    # makes it a cluster of its own. Inertia ignores noise, so the best run flags the outliers.
    model = WhiBoClustering(assignment="noise_cluster", initialization="forgy", n_init=10,
                            random_state=0).fit(Xo)
    assert_valid_partition(model, Xo, allow_noise=True)
    assert model.n_clusters_ == 3
    np.testing.assert_array_equal(model.labels_[-4:], -1)
    assert (model.labels_[:-4] == -1).sum() <= 3  # (almost) no real object is noise
    assert adjusted_rand_score(y, model.labels_[:-4]) > 0.95
    # Outliers do not move the representatives: the centres are the inlier means.
    inliers = model.labels_ >= 0
    for j, c in enumerate(model.cluster_centers_):
        np.testing.assert_allclose(c, Xo[model.labels_ == j].mean(axis=0))
    assert model.inertia_ == pytest.approx(
        np.linalg.norm(Xo[inliers] - model.cluster_centers_[model.labels_[inliers]], axis=1).sum())
    np.testing.assert_array_equal(model.predict(outliers), -1)
    np.testing.assert_array_equal(model.predict([[0.0, 0.0], [1e4, 1e4]]),
                                  [model.labels_[np.argmin(np.linalg.norm(Xo, axis=1))], -1])
    assert model.noise_distance_ > 0


def test_noise_cluster_without_outliers_labels_nothing(blobs):
    X, _ = blobs
    model = WhiBoClustering(assignment="noise_cluster", random_state=0).fit(X)
    assert_valid_partition(model, X)
    assert (model.labels_ >= 0).all()


def test_noise_parameters(separated):
    X, _ = separated
    Xo = np.vstack([X, [[40.0, 40.0]]])
    fixed = WhiBoClustering(assignment="noise_cluster", noise_distance=1.0,
                            random_state=0).fit(Xo)
    assert fixed.noise_distance_ == 1.0
    assert (fixed.labels_ == -1).sum() > (
        WhiBoClustering(assignment="noise_cluster", random_state=0).fit(Xo).labels_ == -1).sum()
    lenient = WhiBoClustering(assignment="noise_cluster", noise_factor=100.0,
                              random_state=0).fit(Xo)
    assert (lenient.labels_ >= 0).all()
    tiny = WhiBoClustering(assignment="noise_cluster", noise_distance=1e-9,
                           random_state=0).fit(Xo)
    assert (tiny.labels_ == -1).mean() > 0.9  # only objects on a representative are kept
    np.testing.assert_array_equal(tiny.predict(Xo), tiny.labels_)


def test_noise_cluster_with_division_and_merge(five_blobs):
    X, _ = five_blobs
    Xo = np.vstack([X, [[80.0, 80.0], [-80.0, 80.0]]])
    model = WhiBoClustering(n_clusters=2, max_clusters=8, assignment="noise_cluster",
                            split_decision="duda_hart", merge="ward", evaluation="bic",
                            initialization="gmeans", random_state=0).fit(Xo)
    assert_valid_partition(model, Xo, allow_noise=True)
    np.testing.assert_array_equal(model.labels_[-2:], -1)


# ---------------------------------------------------------------------------
# Initializations
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("init", NEW["initialization"])
def test_initializations_recover_separated_clusters(separated, init):
    X, y = separated
    centers = INITIALIZATION.get(init)(X, 3, np.random.default_rng(0), "euclidean")
    assert centers.shape == (3, 2)
    model = WhiBoClustering(initialization=init, random_state=0).fit(X)
    assert_valid_partition(model, X)
    assert adjusted_rand_score(y, model.labels_) > 0.99
    assert model._resolved_n_init() == 1


def test_greedy_kmeans_plus_plus_lowers_potential(five_blobs):
    X, _ = five_blobs

    def potential(C):
        return (cdist(X, C, "sqeuclidean").min(axis=1)).sum()

    greedy = [potential(INITIALIZATION.get("greedy_kmeans++")(X, 5, np.random.default_rng(s),
                                                              "euclidean")) for s in range(20)]
    plain = [potential(INITIALIZATION.get("kmeans++")(X, 5, np.random.default_rng(s),
                                                       "euclidean")) for s in range(20)]
    assert np.mean(greedy) < np.mean(plain)
    centers = INITIALIZATION.get("greedy_kmeans++")(X, 5, np.random.default_rng(0), "euclidean")
    assert all(any(np.array_equal(c, x) for x in X) for c in centers)  # objects of X


def test_var_part_is_deterministic_and_splits_at_mean():
    X = np.array([[0.0, 0.0], [1.0, 0.0], [10.0, 0.1], [11.0, 0.0]])
    rng = np.random.default_rng
    c = INITIALIZATION.get("var_part")(X, 2, rng(0), "euclidean")
    np.testing.assert_allclose(c, [[0.5, 0.0], [10.5, 0.05]])
    np.testing.assert_array_equal(c, INITIALIZATION.get("var_part")(X, 2, rng(1), "euclidean"))
    dup = INITIALIZATION.get("var_part")(np.zeros((4, 2)), 3, rng(0), "euclidean")
    assert dup.shape == (3, 2)


def test_kaufman_build():
    X = np.array([[0.0], [1.0], [2.0], [10.0], [11.0]])
    c = INITIALIZATION.get("kaufman")(X, 2, np.random.default_rng(0), "euclidean")
    # BUILD: the object with the smallest total distance (2), then the one with the largest gain.
    np.testing.assert_array_equal(c.ravel(), [2.0, 10.0])
    one = INITIALIZATION.get("kaufman")(X, 1, None, "cityblock")
    np.testing.assert_array_equal(one.ravel(), [2.0])


def test_anomalous_patterns(separated):
    X, _ = separated
    centers, sizes = anomalous_patterns(X)
    assert sizes.sum() == len(X)
    big = sizes > 1
    # iK-means' estimate of k: the patterns with more than one object.
    assert big.sum() >= 3
    top = centers[np.argsort(-sizes, kind="stable")[:3]]
    true = np.array([[0, 0], [10, 0], [0, 10]])
    assert np.sort(cdist(true, top).min(axis=1)).max() < 2.5
    few = INITIALIZATION.get("anomalous_pattern")(np.ones((5, 2)), 3, np.random.default_rng(0),
                                                  "euclidean")
    assert few.shape == (3, 2)


# ---------------------------------------------------------------------------
# Evaluations
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("evaluation", NEW["evaluation"])
def test_evaluations_prefer_true_k(evaluation):
    X, _ = make_blobs(n_samples=300, centers=3, cluster_std=0.3, random_state=0)
    evaluate = EVALUATION.get(evaluation)
    scores = {}
    for k in (2, 3, 4, 5):
        model = WhiBoClustering(n_clusters=k, random_state=0).fit(X)
        scores[k] = evaluate(X, model.labels_, model.cluster_centers_, "euclidean", {})
    assert max(scores, key=scores.get) == 3, scores


@pytest.mark.parametrize("evaluation", NEW["evaluation"])
@pytest.mark.parametrize("start", [1, 2])
def test_evaluations_drive_division(nested, evaluation, start):
    X, _ = nested
    model = WhiBoClustering(n_clusters=start, max_clusters=8, evaluation=evaluation,
                            initialization="gmeans", random_state=0).fit(X)
    assert_valid_partition(model, X)
    assert model.n_clusters_ >= 2
    ks = [k for k, _ in model.evaluation_history_]
    assert ks == list(range(start, start + len(ks)))
    assert all(np.isfinite(s) for _, s in model.evaluation_history_[1:])
    scores = [s for _, s in model.evaluation_history_]
    assert scores == sorted(scores)  # every accepted split improved the index


def test_evaluation_values_match_definitions():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(30, 2))
    labels = np.r_[np.zeros(10, int), np.ones(12, int), np.full(8, 2)]
    X[labels == 1] += 4
    X[labels == 2] -= 4
    centers = np.array([X[labels == c].mean(axis=0) for c in range(3)])
    D = cdist(X, X)
    groups = [np.flatnonzero(labels == c) for c in range(3)]
    # C-index
    iu = np.triu_indices(30, 1)
    same = labels[iu[0]] == labels[iu[1]]
    pairs = np.sort(D[iu])
    nw = same.sum()
    c = (D[iu][same].sum() - pairs[:nw].sum()) / (pairs[-nw:].sum() - pairs[:nw].sum())
    assert EVALUATION.get("c_index")(X, labels, centers, "euclidean", {}) == pytest.approx(-c)
    # Generalized Dunn gD33
    sep = min(D[np.ix_(a, b)].mean() for i, a in enumerate(groups) for b in groups[i + 1:])
    diam = max(2 * np.linalg.norm(X[g] - X[g].mean(axis=0), axis=1).mean() for g in groups)
    assert EVALUATION.get("generalized_dunn")(X, labels, centers, "euclidean", {}) == \
        pytest.approx(sep / diam)
    # COP
    cop = sum(len(g) * np.linalg.norm(X[g] - X[g].mean(axis=0), axis=1).mean()
              / D[np.ix_(np.setdiff1d(np.arange(30), g), g)].max(axis=1).min()
              for g in groups) / 30
    assert EVALUATION.get("cop")(X, labels, centers, "euclidean", {}) == pytest.approx(-cop)
    # Simplified silhouette
    Dc = cdist(X, centers)
    a = Dc[np.arange(30), labels]
    Dc[np.arange(30), labels] = np.inf
    b = Dc.min(axis=1)
    assert EVALUATION.get("simplified_silhouette")(X, labels, centers, "euclidean", {}) == \
        pytest.approx(np.mean((b - a) / np.maximum(a, b)))


@pytest.mark.parametrize("evaluation", NEW["evaluation"])
def test_evaluations_ignore_noise_and_degenerate_partitions(evaluation):
    X, _ = make_blobs(n_samples=120, centers=3, cluster_std=0.5, random_state=2)
    model = WhiBoClustering(n_clusters=3, random_state=0).fit(X)
    evaluate = EVALUATION.get(evaluation)
    Xo = np.vstack([X, [[100.0, 100.0]]])
    labels = np.r_[model.labels_, -1]
    with_noise = evaluate(Xo, labels, model.cluster_centers_, "euclidean", {})
    without = evaluate(X, model.labels_, model.cluster_centers_, "euclidean", {})
    assert with_noise == pytest.approx(without)
    one = np.zeros(len(X), dtype=int)
    assert evaluate(X, one, X.mean(axis=0)[None, :], "euclidean", {}) == -np.inf


def test_c_index_cache_is_reused():
    X, _ = make_blobs(n_samples=60, centers=3, random_state=0)
    cache = {}
    labels = WhiBoClustering(random_state=0).fit(X).labels_
    first = EVALUATION.get("c_index")(X, labels, None, "euclidean", cache)
    assert "distance_matrix" in cache and ("c_index_sorted",) in cache
    assert EVALUATION.get("c_index")(X, labels, None, "euclidean", cache) == first


# ---------------------------------------------------------------------------
# Ward merge
# ---------------------------------------------------------------------------


def test_ward_merge_reduces_overclustering(five_blobs):
    X, y = five_blobs
    model = WhiBoClustering(n_clusters=9, merge="ward", evaluation="bic", random_state=0).fit(X)
    assert_valid_partition(model, X)
    assert model.n_clusters_ == 5
    scores = [s for _, s in model.evaluation_history_]
    assert scores == sorted(scores)
    assert adjusted_rand_score(y, model.labels_) > 0.9


def test_ward_merges_smallest_cost_pair():
    # Two close but large clusters and two farther apart tiny clusters: closest-pair merging
    # lumps the close large pair, Ward the tiny pair (its cost scales with the sizes).
    rng = np.random.default_rng(0)
    X = np.vstack([rng.normal([0, 0], 0.3, (200, 2)), rng.normal([3, 0], 0.3, (200, 2)),
                   rng.normal([0, 10], 0.3, (3, 2)), rng.normal([4, 10], 0.3, (3, 2))])
    init = np.array([[0, 0], [3, 0], [0, 10], [4, 10]], dtype=float)

    def one_merge(X, labels, centers, metric, cache):  # exactly one merge improves
        return 1.0 if len(centers) == 3 else 0.0

    centers = {}
    for kind in ("ward", "closest"):
        model = WhiBoClustering(n_clusters=4, initialization=lambda X, k, r, m: init.copy(),
                                merge=kind, evaluation=one_merge, n_init=1).fit(X)
        assert model.n_clusters_ == 3
        centers[kind] = model.cluster_centers_
    assert np.min(np.linalg.norm(centers["ward"] - [2, 10], axis=1)) < 0.5
    assert np.min(np.linalg.norm(centers["closest"] - [1.5, 0], axis=1)) < 0.2


# ---------------------------------------------------------------------------
# Bregman divergences
# ---------------------------------------------------------------------------


def test_bregman_formulas():
    X = np.array([[1.0, 2.0], [0.5, 0.25]])
    C = np.array([[2.0, 1.0], [1.0, 1.0]])
    kl = DISTANCE.get("kl_divergence").pairwise(X, C)
    expected = np.array([[np.sum(x * np.log(x / c) - x + c) for c in C] for x in X])
    np.testing.assert_allclose(kl, expected, atol=1e-8)
    its = DISTANCE.get("itakura_saito").pairwise(X, C)
    expected = np.array([[np.sum(x / c - np.log(x / c) - 1) for c in C] for x in X])
    np.testing.assert_allclose(its, expected)
    assert not np.allclose(its, DISTANCE.get("itakura_saito").pairwise(C, X).T)  # asymmetric
    np.testing.assert_allclose(DISTANCE.get("kl").pairwise(C, C).diagonal(), 0, atol=1e-12)
    zeros = DISTANCE.get("kl_divergence").pairwise(np.array([[0.0, 1.0]]), C)
    assert np.all(np.isfinite(zeros)) and np.all(zeros >= 0)
    bad = DISTANCE.get("kl_divergence").pairwise(X, np.array([[-1.0, 1.0]]))
    assert np.all(np.isinf(bad))


@pytest.mark.parametrize("name", ["kl_divergence", "itakura_saito"])
def test_mean_is_the_optimal_bregman_representative(name):
    rng = np.random.default_rng(0)
    members = rng.gamma(2.0, 1.0, size=(50, 3))
    metric = DISTANCE.get(name)
    mean = members.mean(axis=0)
    best = metric.pairwise(members, mean[None, :]).sum()
    for _ in range(20):
        other = mean * rng.uniform(0.8, 1.2, size=3)
        assert metric.pairwise(members, other[None, :]).sum() >= best


def test_bregman_input_domain():
    rng = np.random.default_rng(0)
    centers = np.array([[1.0, 1.0], [6.0, 2.0], [2.0, 8.0]])
    X = np.vstack([rng.gamma(20, c / 20, size=(80, 2)) for c in centers])
    y = np.repeat([0, 1, 2], 80)
    for name in ("kl_divergence", "itakura_saito"):
        model = WhiBoClustering(distance=name, random_state=0).fit(X)
        assert_valid_partition(model, X)
        assert adjusted_rand_score(y, model.labels_) > 0.9
        with pytest.raises(ValueError, match="needs"):
            WhiBoClustering(distance=name).fit(X - 5)
        with pytest.raises(ValueError, match="needs"):
            model.predict(-X[:3])
    with pytest.raises(ValueError, match="strictly positive"):
        WhiBoClustering(distance="itakura_saito").fit(np.vstack([X, [[0.0, 1.0]]]))
    zero_ok = WhiBoClustering(distance="kl_divergence", random_state=0).fit(
        np.vstack([X, [[0.0, 1.0]]]))
    assert np.all(np.isfinite(zero_ok.transform(X)))
    softmax = WhiBoClustering(distance="itakura_saito", normalization="softmax",
                              random_state=0).fit(X - 5)
    assert np.all(np.isfinite(softmax.transform(X - 5)))


def test_bregman_metric_is_picklable():
    metric = pickle.loads(pickle.dumps(BregmanMetric("kl")))
    assert metric(np.array([1.0, 2.0]), np.array([1.0, 2.0])) == pytest.approx(0.0, abs=1e-9)


# ---------------------------------------------------------------------------
# Normalizations
# ---------------------------------------------------------------------------


def test_robust_normalization():
    rng = np.random.default_rng(0)
    X = np.c_[rng.normal(10, 2, 200), rng.exponential(5, 200)]
    X[:3] = 1e6  # outliers do not change median and IQR much
    model = WhiBoClustering(normalization="robust", random_state=0).fit(X)
    q1, med, q3 = np.percentile(X, [25, 50, 75], axis=0)
    Z = model._normalize(model._validate_X(X, reset=False))
    np.testing.assert_allclose(Z, (X - med) / (q3 - q1))
    np.testing.assert_allclose(model.transform(X[5:10]),
                               cdist((X[5:10] - med) / (q3 - q1), model.cluster_centers_))
    constant = WhiBoClustering(normalization="robust", n_clusters=2, random_state=0).fit(
        np.c_[np.ones(20), np.arange(20.0)])
    assert np.all(np.isfinite(constant.cluster_centers_))


def test_yeo_johnson_normalization_fit_on_training_data():
    rng = np.random.default_rng(0)
    X = np.c_[rng.lognormal(0, 1, 300), -rng.lognormal(0, 0.5, 300)]
    model = WhiBoClustering(normalization="yeo_johnson", n_clusters=2, random_state=0).fit(X)
    reference = PowerTransformer(method="yeo-johnson").fit(X)
    Z = model._normalize(model._validate_X(X, reset=False))
    np.testing.assert_allclose(Z, reference.transform(X))
    np.testing.assert_allclose(Z.mean(axis=0), 0, atol=1e-10)
    assert abs(float(np.mean(Z[:, 0] ** 3))) < abs(float(np.mean(((X[:, 0] - X[:, 0].mean())
                                                                  / X[:, 0].std()) ** 3)))
    new = rng.lognormal(0, 1, (5, 2))
    np.testing.assert_allclose(model.transform(new),
                               cdist(reference.transform(new), model.cluster_centers_))
    np.testing.assert_array_equal(model.predict(X), model.labels_)


# ---------------------------------------------------------------------------
# Minkowski centre
# ---------------------------------------------------------------------------


def test_lp_center_special_cases():
    rng = np.random.default_rng(0)
    members = rng.normal(size=(41, 3)) ** 3
    np.testing.assert_allclose(lp_center(members, None, p=2.0), members.mean(axis=0))
    np.testing.assert_allclose(lp_center(members, None, p=1.0), np.median(members, axis=0))
    # The general solver agrees with the closed forms.
    for j in range(3):
        assert lp_center_1d(members[:, j], 2.0) == pytest.approx(members[:, j].mean(), abs=1e-7)
        assert lp_center_1d(members[:, j], 1.0) == pytest.approx(np.median(members[:, j]),
                                                                 abs=1e-6)


@pytest.mark.parametrize("p", [0.5, 1.5, 3.0, 6.0])
def test_lp_center_minimises_the_lp_cost(p):
    rng = np.random.default_rng(1)
    values = np.r_[rng.normal(size=30), 8.0, 9.0]
    c = lp_center_1d(values, p)
    grid = np.linspace(values.min(), values.max(), 20001)
    cost = (np.abs(values[None, :] - grid[:, None]) ** p).sum(axis=1)
    assert (np.abs(values - c) ** p).sum() <= cost.min() + 1e-6
    if p < 1:
        assert c in values
    assert lp_center_1d(np.full(5, 2.0), p) == 2.0


def test_lp_center_update_with_minkowski_distance(blobs):
    X, y = blobs
    model = WhiBoClustering(distance="minkowski", update="lp_center", minkowski_p=3,
                            random_state=0).fit(X)
    assert_valid_partition(model, X)
    assert adjusted_rand_score(y, model.labels_) > 0.9
    for j, c in enumerate(model.cluster_centers_):
        members = X[model.labels_ == j]
        np.testing.assert_allclose(c, [lp_center_1d(members[:, f], 3.0) for f in range(2)],
                                   atol=1e-6)
    p2 = WhiBoClustering(update="lp_center", random_state=0).fit(X)
    np.testing.assert_allclose(p2.cluster_centers_, WhiBoClustering(random_state=0).fit(X)
                               .cluster_centers_)


# ---------------------------------------------------------------------------
# Validation, reproducibility, pickling
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("params, match", [
    (dict(split_alpha=0), "split_alpha"),
    (dict(split_alpha=1.0), "split_alpha"),
    (dict(temperature=0), "temperature"),
    (dict(temperature="hot"), "temperature"),
    (dict(noise_distance=-1.0), "noise_distance"),
    (dict(noise_factor=0.5), "noise_factor"),
    (dict(assignment="entropy", update="lp_center"), "requires update='mean'"),
    (dict(assignment="noise_cluster", update="online"), "assignment='hard'"),
])
def test_parameter_validation(blobs, params, match):
    X, _ = blobs
    with pytest.raises(ValueError, match=match):
        WhiBoClustering(**params).fit(X)


def test_new_parameters_are_stored_unchanged():
    model = WhiBoClustering(split_alpha=0.01, temperature=2.0, noise_distance=3.0,
                            noise_factor=4.0)
    params = model.get_params()
    assert (params["split_alpha"], params["temperature"], params["noise_distance"],
            params["noise_factor"]) == (0.01, 2.0, 3.0, 4.0)
    defaults = WhiBoClustering().get_params()
    assert (defaults["split_alpha"], defaults["temperature"], defaults["noise_distance"],
            defaults["noise_factor"]) == (None, None, None, 3.0)


TIER1 = dict(n_clusters=1, max_clusters=7, split_decision="beale",
             initialization="greedy_kmeans++", assignment="noise_cluster", merge="ward",
             evaluation="cop", normalization="yeo_johnson", update="lp_center",
             distance="minkowski", minkowski_p=1.5, n_init=3, random_state=11)


def test_reproducible_and_picklable(five_blobs):
    X, _ = five_blobs
    Xo = np.vstack([X, [[90.0, -90.0]]])
    a = WhiBoClustering(**TIER1).fit(Xo)
    b = WhiBoClustering(**TIER1).fit(Xo)
    np.testing.assert_array_equal(a.labels_, b.labels_)
    np.testing.assert_array_equal(a.cluster_centers_, b.cluster_centers_)
    c = pickle.loads(pickle.dumps(a))
    np.testing.assert_array_equal(c.predict(Xo), a.labels_)
    for init in ("greedy_kmeans++",):
        r1 = WhiBoClustering(initialization=init, n_clusters=5, random_state=3).fit(X)
        r2 = WhiBoClustering(initialization=init, n_clusters=5, random_state=3).fit(X)
        np.testing.assert_array_equal(r1.labels_, r2.labels_)
    e1 = WhiBoClustering(assignment="entropy", random_state=5).fit(X)
    e2 = pickle.loads(pickle.dumps(e1))
    np.testing.assert_array_equal(e2.predict(X), e1.labels_)


@pytest.mark.parametrize("registry", [ASSIGNMENT, SPLIT_DECISION, MERGE, UPDATE, NORMALIZATION])
def test_every_component_of_touched_registries_runs(blobs, registry):
    X, _ = blobs
    for name in registry.names():
        params = {registry.parameter: name}
        if registry is SPLIT_DECISION:
            params.update(n_clusters=1, max_clusters=5)
        if name in ("geometric_mean", "harmonic_mean"):
            params["normalization"] = "softmax"
        if name == "spherical":
            params["distance"] = "cosine"
        model = WhiBoClustering(random_state=0, **params).fit(X)
        # The balanced assignment is not a nearest-representative rule, so predict differs.
        assert_valid_partition(model, X, allow_noise=name in ("trimmed", "noise_cluster"),
                               check_predict=name != "balanced")
