"""Tests of the extended clustering component space (catalogue, new sub-problems and components)."""

import inspect
import pickle

import numpy as np
import pandas as pd
import pytest
from scipy.spatial.distance import cdist
from sklearn.cluster import KMeans
from sklearn.datasets import make_blobs
from sklearn.metrics import adjusted_rand_score
from sklearn.utils.estimator_checks import parametrize_with_checks

from pywhibo import WhiBoClustering
from pywhibo._registry import registries
from pywhibo.catalogue import catalogue, describe
from pywhibo.cluster import _components
from pywhibo.cluster._components import (
    ASSIGNMENT,
    CLUSTER_SELECTION,
    EVALUATION,
    MERGE,
    SPLIT_DECISION,
    anderson_darling_pvalue,
    assign_balanced,
    fuzzy_memberships,
)


@pytest.fixture(scope="module")
def blobs():
    return make_blobs(n_samples=300, centers=3, cluster_std=0.8, random_state=0)


@pytest.fixture(scope="module")
def five_blobs():
    return make_blobs(n_samples=400, centers=5, random_state=1)


def assert_valid_partition(model, X, allow_unassigned=False):
    labels = model.labels_
    assert labels.shape == (len(X),)
    expected = np.arange(model.n_clusters_)
    found = np.unique(labels[labels >= 0]) if allow_unassigned else np.unique(labels)
    np.testing.assert_array_equal(found, expected)
    assert model.cluster_centers_.shape[0] == model.n_clusters_


# ---------------------------------------------------------------------------
# Catalogue
# ---------------------------------------------------------------------------

ESTIMATOR_PARAMS = set(inspect.signature(WhiBoClustering).parameters)


def test_every_cluster_registry_is_catalogued_with_metadata():
    regs = registries("cluster")
    params = {r.parameter for r in regs}
    assert {"normalization", "initialization", "distance", "categorical_distance", "assignment",
            "update", "empty_cluster", "refinement", "cluster_selection", "split_decision",
            "merge", "evaluation"} <= params
    for registry in regs:
        assert registry.parameter in ESTIMATOR_PARAMS
        for component in registry:
            assert component.family == "cluster"
            assert component.description, component.name
            assert component.source, component.name
            assert component.reference, component.name
            assert set(component.search) <= ESTIMATOR_PARAMS, component.name


def test_catalogue_lists_new_components():
    names = {(c.parameter, c.name) for c in catalogue("cluster")}
    for item in [("split_decision", "gmeans"), ("cluster_selection", "largest_sse"),
                 ("assignment", "fuzzy"), ("merge", "closest"), ("empty_cluster", "farthest"),
                 ("update", "geometric_median"), ("distance", "mahalanobis"),
                 ("evaluation", "gap"), ("categorical_distance", "gower")]:
        assert item in names
    assert next(c for c in catalogue("cluster") if c.name == "gmeans"
                and c.parameter == "split_decision").source == "G-means"


def test_describe_cluster_estimator():
    model = WhiBoClustering(assignment="fuzzy", fuzzifier=1.5, split_decision="gmeans",
                            max_clusters=6, merge=None)
    text = describe(model)
    assert "fuzzy (from Fuzzy c-means)" in text
    assert "fuzzifier=1.5" in text
    assert "merge clusters: none" in text
    assert "| assign objects | `fuzzy` |" in describe(model, format="markdown")


def test_search_parameters_are_valid_settings():
    space = WhiBoClustering._search_parameters()
    assert set(space) <= ESTIMATOR_PARAMS
    assert None in space["merge"] and None in space["normalization"]
    assert "gmeans" in space["split_decision"] and "fuzzifier" in space
    assert "categorical_distance" not in space  # only meaningful with categorical data
    for param, values in space.items():
        for value in values:
            WhiBoClustering().set_params(**{param: value})


def test_explicit_defaults_match_implicit_defaults(blobs):
    X, _ = blobs
    explicit = dict(split_decision="global", cluster_selection="all", assignment="hard",
                    empty_cluster="keep", merge=None, categorical_features="auto")
    for extra in [{}, dict(n_clusters=2, max_clusters=6, initialization="gmeans")]:
        a = WhiBoClustering(random_state=0, **extra).fit(X)
        b = WhiBoClustering(random_state=0, **explicit, **extra).fit(X)
        np.testing.assert_array_equal(a.labels_, b.labels_)
        np.testing.assert_array_equal(a.cluster_centers_, b.cluster_centers_)
    reference = KMeans(n_clusters=3, random_state=0).fit(X)
    assert adjusted_rand_score(reference.labels_, a.labels_ if not extra else
                               WhiBoClustering(random_state=0).fit(X).labels_) == 1.0


# ---------------------------------------------------------------------------
# Split decision and cluster selection
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("decision", ["xmeans_bic", "gmeans"])
@pytest.mark.parametrize("selection", CLUSTER_SELECTION.names())
def test_local_split_decisions_find_true_k(five_blobs, decision, selection):
    X, y = five_blobs
    model = WhiBoClustering(n_clusters=1, max_clusters=10, split_decision=decision,
                            cluster_selection=selection, initialization="gmeans",
                            random_state=0).fit(X)
    assert model.n_clusters_ == 5
    assert adjusted_rand_score(y, model.labels_) > 0.9
    ks = [k for k, _ in model.evaluation_history_]
    assert ks == list(range(1, 6))


@pytest.mark.parametrize("selection", ["largest_sse", "largest_size", "largest_diameter"])
def test_ordered_selection_with_global_decision(selection):
    X, _ = make_blobs(n_samples=200, centers=3, random_state=0)
    model = WhiBoClustering(n_clusters=2, max_clusters=7, evaluation="compact",
                            cluster_selection=selection, random_state=0).fit(X)
    assert model.n_clusters_ == 7
    assert_valid_partition(model, X)


def test_gmeans_alpha_controls_splitting(five_blobs):
    X, _ = five_blobs
    strict = WhiBoClustering(n_clusters=1, max_clusters=10, split_decision="gmeans",
                             gmeans_alpha=1e-300, random_state=0).fit(X)
    assert strict.n_clusters_ == 1


def test_anderson_darling():
    rng = np.random.default_rng(0)
    _, p_normal = anderson_darling_pvalue(rng.normal(size=2000))
    _, p_bimodal = anderson_darling_pvalue(np.r_[rng.normal(-3, 1, 500), rng.normal(3, 1, 500)])
    assert p_normal > 0.01
    assert p_bimodal < 1e-6


def test_custom_split_decision_and_selection(blobs):
    X, _ = blobs
    calls = []

    def always(X_cluster, parent, children, child_labels, metric):
        calls.append(len(X_cluster))
        return True, float(len(X_cluster))

    def reverse(X, labels, centers, metric):
        return np.arange(len(centers))[::-1]

    model = WhiBoClustering(n_clusters=1, max_clusters=4, split_decision=always,
                            cluster_selection=reverse, random_state=0).fit(X)
    assert model.n_clusters_ == 4
    assert calls


# ---------------------------------------------------------------------------
# Assignment
# ---------------------------------------------------------------------------


def test_fuzzy_cmeans(blobs):
    X, y = blobs
    model = WhiBoClustering(assignment="fuzzy", random_state=0).fit(X)
    assert_valid_partition(model, X)
    U = model.membership_
    assert U.shape == (len(X), 3)
    np.testing.assert_allclose(U.sum(axis=1), 1.0)
    np.testing.assert_array_equal(U.argmax(axis=1), model.labels_)
    assert adjusted_rand_score(y, model.labels_) > 0.9
    crisp = WhiBoClustering(assignment="fuzzy", fuzzifier=1.05, random_state=0).fit(X)
    assert crisp.membership_.max(axis=1).mean() > U.max(axis=1).mean()
    assert not hasattr(WhiBoClustering(random_state=0).fit(X), "membership_")


def test_fuzzy_memberships_edge_cases():
    U = fuzzy_memberships(np.array([[0.0, 1.0], [1.0, 1.0], [np.inf, np.inf]]))
    np.testing.assert_allclose(U, [[1, 0], [0.5, 0.5], [0.5, 0.5]])


def test_trimmed_kmeans_ignores_outliers(blobs):
    X, y = blobs
    outliers = np.array([[60.0, 60.0], [-60.0, 50.0], [55.0, -70.0]])
    Xo = np.vstack([X, outliers])
    plain = WhiBoClustering(random_state=0).fit(Xo)
    # k-means++ tends to seed on outliers; trimmed k-means relies on restarts (Cuesta-Albertos).
    model = WhiBoClustering(assignment="trimmed", trim_fraction=0.02, initialization="forgy",
                            n_init=10, random_state=0).fit(Xo)
    assert_valid_partition(model, Xo, allow_unassigned=True)
    assert (model.labels_ == -1).sum() == int(np.floor(0.02 * len(Xo)))
    assert np.all(model.labels_[-3:] == -1)
    assert adjusted_rand_score(y, model.labels_[:-3]) > adjusted_rand_score(y, plain.labels_[:-3])
    np.testing.assert_array_equal(model.predict(outliers), [-1, -1, -1])
    assert np.all(model.predict(X[:20]) >= 0)
    assert model.trim_radius_ > 0


def test_balanced_assignment(blobs):
    X, _ = blobs
    Xu = np.vstack([X, X[:60] + 0.01])  # unequal cluster sizes
    model = WhiBoClustering(assignment="balanced", random_state=0).fit(Xu)
    sizes = np.bincount(model.labels_)
    assert sizes.max() <= -(-len(Xu) // 3)


def test_balanced_greedy_path(monkeypatch):
    rng = np.random.default_rng(0)
    D = rng.random((50, 4))
    exact = assign_balanced(D)
    monkeypatch.setattr(_components, "_MAX_EXACT_BALANCED", 10)
    greedy = assign_balanced(D)
    for labels in (exact, greedy):
        assert np.bincount(labels, minlength=4).max() <= 13
        assert labels.min() >= 0
    assert D[np.arange(50), exact].sum() <= D[np.arange(50), greedy].sum() + 1e-12


def test_custom_assignment(blobs):
    X, _ = blobs
    model = WhiBoClustering(assignment=lambda D: np.argmin(D, axis=1), random_state=0).fit(X)
    reference = WhiBoClustering(random_state=0).fit(X)
    np.testing.assert_array_equal(model.labels_, reference.labels_)


# ---------------------------------------------------------------------------
# Update
# ---------------------------------------------------------------------------


def test_spherical_update_clusters_directions():
    rng = np.random.default_rng(0)
    angles = np.r_[rng.normal(0.3, 0.05, 100), rng.normal(1.3, 0.05, 100), rng.normal(2.5, 0.05, 100)]
    radius = rng.uniform(0.5, 20, size=300)
    X = np.c_[np.cos(angles), np.sin(angles)] * radius[:, None]
    y = np.repeat([0, 1, 2], 100)
    model = WhiBoClustering(update="spherical", distance="cosine", random_state=0).fit(X)
    assert adjusted_rand_score(y, model.labels_) > 0.95
    np.testing.assert_allclose(np.linalg.norm(model.cluster_centers_, axis=1), 1.0)


def test_geometric_median_is_robust():
    rng = np.random.default_rng(0)
    members = np.vstack([rng.normal(size=(50, 2)), [[1000.0, 1000.0]]])
    median = _components.UPDATE.get("geometric_median")(members, "euclidean")
    assert np.linalg.norm(median) < 0.5
    np.testing.assert_allclose(_components.UPDATE.get("geometric_median")(members[:2], None),
                               members[:2].mean(axis=0))
    collinear = np.array([[0.0, 0.0], [1.0, 0.0], [2.0, 0.0], [10.0, 0.0]])
    assert _components.UPDATE.get("geometric_median")(collinear, None)[0] == pytest.approx(1.5,
                                                                                          abs=0.6)


def test_minibatch_update(blobs):
    X, y = blobs
    model = WhiBoClustering(update="minibatch", batch_size=50, random_state=0).fit(X)
    assert_valid_partition(model, X)
    assert adjusted_rand_score(y, model.labels_) > 0.9
    with pytest.raises(ValueError, match="assignment='hard'"):
        WhiBoClustering(update="minibatch", assignment="trimmed").fit(X)


# ---------------------------------------------------------------------------
# Distance
# ---------------------------------------------------------------------------


def test_mahalanobis_uses_training_covariance(blobs):
    X, _ = blobs
    model = WhiBoClustering(distance="mahalanobis", random_state=0).fit(X)
    VI = np.linalg.pinv(np.cov(X, rowvar=False))
    expected = cdist(X, model.cluster_centers_, "mahalanobis", VI=VI)
    np.testing.assert_allclose(model.transform(X), expected)


def test_minkowski_p(blobs):
    X, _ = blobs
    p1 = WhiBoClustering(distance="minkowski", minkowski_p=1, random_state=0).fit(X)
    manhattan = WhiBoClustering(distance="manhattan", random_state=0).fit(X)
    np.testing.assert_allclose(p1.transform(X), manhattan.transform(X))
    p3 = WhiBoClustering(distance="minkowski", minkowski_p=3, random_state=0).fit(X)
    np.testing.assert_allclose(p3.transform(X[:5]),
                               cdist(X[:5], p3.cluster_centers_, "minkowski", p=3))


def test_jensen_shannon_needs_non_negative_data(blobs):
    X, _ = blobs
    with pytest.raises(ValueError, match="non-negative"):
        WhiBoClustering(distance="jensen_shannon").fit(X)
    model = WhiBoClustering(distance="js", normalization="minmax", random_state=0).fit(X)
    assert np.all(np.isfinite(model.transform(X)))


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------

NEW_EVALUATIONS = ["gap", "dunn", "pbm", "s_dbw", "stability"]


@pytest.mark.parametrize("evaluation", NEW_EVALUATIONS)
def test_new_evaluations_drive_division(blobs, evaluation):
    X, _ = blobs
    model = WhiBoClustering(n_clusters=2, max_clusters=6, evaluation=evaluation,
                            random_state=0).fit(X)
    assert_valid_partition(model, X)
    assert all(np.isfinite(s) for _, s in model.evaluation_history_)


@pytest.mark.parametrize("evaluation", ["gap", "pbm", "dunn", "s_dbw", "silhouette"])
def test_new_evaluations_prefer_true_partition(evaluation):
    X, _ = make_blobs(n_samples=300, centers=3, cluster_std=0.3, random_state=0)
    evaluate = EVALUATION.get(evaluation)
    scores = {}
    for k in (2, 3, 5):
        model = WhiBoClustering(n_clusters=k, random_state=0).fit(X)
        scores[k] = evaluate(X, model.labels_, model.cluster_centers_, "euclidean", {})
    assert scores[3] == max(scores.values())


def test_gap_references_parameter(blobs):
    X, _ = blobs
    cache = {}
    model = WhiBoClustering(n_clusters=2, max_clusters=4, evaluation="gap", gap_references=3,
                            random_state=0).fit(X)
    assert model.n_clusters_ >= 2
    EVALUATION.get("gap")(X, model.labels_, model.cluster_centers_, "euclidean", cache,
                          n_references=3)
    assert any(key[0] == "gap" and key[2] == 3 for key in cache)


# ---------------------------------------------------------------------------
# Merge and empty clusters
# ---------------------------------------------------------------------------


def test_merge_closest_reduces_overclustering(blobs):
    X, y = blobs
    model = WhiBoClustering(n_clusters=8, merge="closest", random_state=0).fit(X)
    assert model.n_clusters_ < 8
    assert_valid_partition(model, X)
    scores = [s for _, s in model.evaluation_history_]
    assert scores == sorted(scores)  # every merge improved the evaluation
    assert adjusted_rand_score(y, model.labels_) > adjusted_rand_score(
        y, WhiBoClustering(n_clusters=8, random_state=0).fit(X).labels_)


def test_merge_threshold(blobs):
    X, _ = blobs
    everything = WhiBoClustering(n_clusters=6, merge="threshold", merge_threshold=1e6,
                                 random_state=0).fit(X)
    assert everything.n_clusters_ == 1
    nothing = WhiBoClustering(n_clusters=6, merge="threshold", merge_threshold=1e-9,
                              random_state=0).fit(X)
    assert nothing.n_clusters_ == 6


def test_merge_after_division(five_blobs):
    X, _ = five_blobs
    model = WhiBoClustering(n_clusters=2, max_clusters=10, evaluation="compact", merge="closest",
                            initialization="gmeans", random_state=0).fit(X)
    assert model.n_clusters_ == 10  # compact never improves by merging


def _far_init(X, k, rng, metric):
    centers = X[:k].copy()
    centers[-1] = X.max(axis=0) + 1000.0  # attracts no object
    return centers


@pytest.mark.parametrize("policy, expected", [("keep", 2), ("drop", 2), ("farthest", 3)])
def test_empty_cluster_policies(blobs, policy, expected):
    X, _ = blobs
    model = WhiBoClustering(initialization=_far_init, empty_cluster=policy,
                            random_state=0).fit(X)
    assert model.n_clusters_ == expected
    assert_valid_partition(model, X)


# ---------------------------------------------------------------------------
# Categorical and mixed data
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def mixed():
    rng = np.random.default_rng(0)
    X, y = make_blobs(n_samples=300, centers=3, cluster_std=1.5, random_state=2)
    colours = np.array(["red", "green", "blue"])
    noisy = np.where(rng.random(300) < 0.85, y, rng.integers(0, 3, 300))
    frame = pd.DataFrame({
        "a": X[:, 0], "b": X[:, 1],
        "colour": colours[noisy],
        "noise": rng.choice(["x", "y"], size=300),
    })
    return frame, y


@pytest.mark.parametrize("kind", ["kprototypes", "matching", "gower"])
def test_mixed_data(mixed, kind):
    frame, y = mixed
    model = WhiBoClustering(categorical_distance=kind, normalization="z",
                            random_state=0).fit(frame)
    np.testing.assert_array_equal(model.categorical_features_, [False, False, True, True])
    assert list(model.categories_[2]) == ["blue", "green", "red"]
    assert model.categories_[0] is None
    centers = model.cluster_centers_
    np.testing.assert_array_equal(centers[:, 2:], np.round(centers[:, 2:]))
    numeric_only = WhiBoClustering(normalization="z", random_state=0).fit(frame[["a", "b"]])
    baseline = adjusted_rand_score(y, numeric_only.labels_)
    score = adjusted_rand_score(y, model.labels_)
    if kind == "kprototypes":  # the informative colour feature helps
        assert score > baseline + 0.1
    else:
        assert score > 0.55
    np.testing.assert_array_equal(model.predict(frame), model.labels_)


def test_categorical_medoid_and_unknown_categories(mixed):
    frame, y = mixed
    model = WhiBoClustering(categorical_distance="gower", update="medoid",
                            random_state=0).fit(frame)
    rows = model.cluster_centers_
    encoded = model._normalize(model._validate_X(frame, reset=False))
    assert all(any(np.array_equal(r, e) for e in encoded) for r in rows)
    unseen = frame.head(3).copy()
    unseen["colour"] = "purple"
    assert model.predict(unseen).shape == (3,)


def test_purely_categorical_kmodes():
    rng = np.random.default_rng(1)
    y = np.repeat([0, 1], 60)
    data = np.where(rng.random((120, 4)) < 0.9, y[:, None], 1 - y[:, None])
    X = np.array([["p", "q"][v] for v in data.ravel()], dtype=object).reshape(120, 4)
    model = WhiBoClustering(n_clusters=2, categorical_features=[0, 1, 2, 3],
                            categorical_distance="matching", random_state=0).fit(X)
    assert adjusted_rand_score(y, model.labels_) > 0.9


def test_normalization_touches_numeric_columns_only(mixed):
    frame, _ = mixed
    model = WhiBoClustering(normalization="minmax", random_state=0).fit(frame)
    encoded = model._normalize(model._validate_X(frame, reset=False))
    assert encoded[:, :2].min() == pytest.approx(0) and encoded[:, :2].max() == pytest.approx(1)
    assert set(np.unique(encoded[:, 2])) == {0.0, 1.0, 2.0}


def test_categorical_errors(mixed):
    frame, _ = mixed
    with pytest.raises(ValueError, match="Categorical features are not supported"):
        WhiBoClustering(update="online").fit(frame)
    with pytest.raises(ValueError, match="Categorical features are not supported"):
        WhiBoClustering(assignment="fuzzy").fit(frame)
    broken = frame.copy()
    broken.loc[0, "colour"] = None
    with pytest.raises(ValueError, match="missing values"):
        WhiBoClustering().fit(broken)
    with pytest.raises(ValueError, match="not a column name"):
        WhiBoClustering(categorical_features=["nope"]).fit(frame)
    with pytest.raises(ValueError, match="could not convert"):
        WhiBoClustering(categorical_features=None).fit(frame)


def test_categorical_divisive_and_merge(mixed):
    frame, _ = mixed
    model = WhiBoClustering(n_clusters=1, max_clusters=5, evaluation="silhouette",
                            merge="closest", random_state=0).fit(frame)
    assert 1 <= model.n_clusters_ <= 5


# ---------------------------------------------------------------------------
# Validation, reproducibility, pickling, scikit-learn compatibility
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("params, match", [
    (dict(assignment="fuzzy", update="median"), "requires update='mean'"),
    (dict(fuzzifier=1.0), "fuzzifier"),
    (dict(trim_fraction=1.0), "trim_fraction"),
    (dict(batch_size=0), "batch_size"),
    (dict(minkowski_p=0), "minkowski_p"),
    (dict(gmeans_alpha=0), "gmeans_alpha"),
    (dict(merge_threshold=-1), "merge_threshold"),
    (dict(gap_references=0), "gap_references"),
    (dict(categorical_gamma=-1.0), "categorical_gamma"),
    (dict(merge="nope"), "Available"),
    (dict(empty_cluster=3), "empty_cluster"),
    (dict(split_decision="nope"), "Available"),
    (dict(cluster_selection="nope"), "Available"),
    (dict(assignment="nope"), "Available"),
    (dict(categorical_distance="nope"), "Available"),
])
def test_parameter_validation(blobs, params, match):
    X, _ = blobs
    with pytest.raises(ValueError, match=match):
        WhiBoClustering(**params).fit(X)


COMPLEX = dict(n_clusters=1, max_clusters=6, split_decision="gmeans",
               cluster_selection="largest_sse", assignment="trimmed", merge="closest",
               update="geometric_median", empty_cluster="farthest", evaluation="pbm",
               distance="minkowski", minkowski_p=1.5, random_state=7)


def test_reproducible_and_picklable(blobs, mixed):
    X, _ = blobs
    a = WhiBoClustering(**COMPLEX).fit(X)
    b = WhiBoClustering(**COMPLEX).fit(X)
    np.testing.assert_array_equal(a.labels_, b.labels_)
    c = pickle.loads(pickle.dumps(a))
    np.testing.assert_array_equal(c.predict(X), a.predict(X))
    frame, _ = mixed
    m = WhiBoClustering(categorical_distance="gower", random_state=0).fit(frame)
    np.testing.assert_array_equal(pickle.loads(pickle.dumps(m)).predict(frame), m.labels_)


def test_every_new_component_runs(blobs):
    X, _ = blobs
    for registry in (ASSIGNMENT, SPLIT_DECISION, CLUSTER_SELECTION, MERGE):
        for name in registry.names():
            params = {registry.parameter: name}
            if registry is SPLIT_DECISION or registry is CLUSTER_SELECTION:
                params.update(n_clusters=1, max_clusters=5)
            model = WhiBoClustering(random_state=0, **params).fit(X)
            assert_valid_partition(model, X, allow_unassigned=name == "trimmed")


NEW_CONFIGS = [
    WhiBoClustering(assignment="fuzzy"),
    WhiBoClustering(assignment="balanced"),
    WhiBoClustering(assignment="trimmed"),
    WhiBoClustering(update="minibatch", batch_size=16),
    WhiBoClustering(update="geometric_median", empty_cluster="farthest", distance="mahalanobis"),
    WhiBoClustering(update="spherical", distance="cosine", empty_cluster="drop"),
    WhiBoClustering(n_clusters=3, merge="threshold", merge_threshold=0.05),
    WhiBoClustering(categorical_distance="gower", distance="minkowski", minkowski_p=3),
]


@parametrize_with_checks(NEW_CONFIGS)
def test_sklearn_compatible_new_configs(estimator, check):
    check(estimator)
