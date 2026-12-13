import numpy as np
import pytest
from sklearn.datasets import load_breast_cancer, load_iris, load_wine
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.naive_bayes import CategoricalNB, GaussianNB
from sklearn.utils.estimator_checks import parametrize_with_checks

from pywhibo.bayes import (
    BAYES_PRESETS,
    DISCRETIZATION,
    PARAMETER_ESTIMATION,
    STRUCTURE,
    WhiBoBayesClassifier,
    bayes_component_grid,
    equal_frequency,
    equal_width,
    mdl,
)


def discrete_data(seed=0, n=300, d=5):
    rng = np.random.RandomState(seed)
    X = rng.randint(0, 4, (n, d))
    y = (X[:, 0] + X[:, 1] * (X[:, 2] > 1) + rng.randint(0, 2, n)) % 3
    return X, y


def test_gaussian_naive_bayes_matches_sklearn():
    X, y = load_iris(return_X_y=True)
    ours = WhiBoBayesClassifier(discretization="gaussian").fit(X, y)
    ref = GaussianNB().fit(X, y)
    np.testing.assert_allclose(ours.predict_proba(X), ref.predict_proba(X), atol=1e-10)
    np.testing.assert_array_equal(ours.predict(X), ref.predict(X))


def test_gaussian_naive_bayes_matches_sklearn_with_weights():
    X, y = load_wine(return_X_y=True)
    w = np.random.RandomState(1).uniform(0.5, 2.0, len(y))
    ours = WhiBoBayesClassifier(discretization="gaussian").fit(X, y, sample_weight=w)
    ref = GaussianNB().fit(X, y, sample_weight=w)
    np.testing.assert_allclose(ours.predict_proba(X), ref.predict_proba(X), atol=1e-8)


def test_categorical_naive_bayes_matches_sklearn():
    X, y = discrete_data()
    ours = WhiBoBayesClassifier(categorical_features=list(range(X.shape[1])),
                                parameter_estimation="dirichlet", alpha=1.0).fit(X, y)
    ref = CategoricalNB(alpha=1.0).fit(X, y)
    np.testing.assert_allclose(ours.predict_proba(X), ref.predict_proba(X), atol=1e-12)
    laplace = WhiBoBayesClassifier(categorical_features=list(range(X.shape[1]))).fit(X, y)
    np.testing.assert_allclose(laplace.predict_proba(X), ref.predict_proba(X), atol=1e-12)


def test_tan_builds_a_spanning_tree():
    X, y = discrete_data(d=6)
    clf = WhiBoBayesClassifier(structure="tan",
                               categorical_features=list(range(6))).fit(X, y)
    parents = list(clf.structure_.values())
    assert sum(len(p) == 0 for p in parents) == 1  # one root
    assert all(len(p) <= 1 for p in parents)
    assert len(clf.edges_) == 5
    # Acyclic: following parents always reaches the root.
    names = list(clf.structure_)
    for name in names:
        seen = set()
        while clf.structure_[name]:
            assert name not in seen
            seen.add(name)
            name = clf.structure_[name][0]


def test_kdb_parent_limit_and_fan_is_forest():
    X, y = load_breast_cancer(return_X_y=True)
    for k in (1, 2, 3):
        clf = WhiBoBayesClassifier(structure="kdb", kdb_k=k).fit(X, y)
        assert max(len(p) for p in clf.structure_.values()) == k
    fan = WhiBoBayesClassifier(structure="fan").fit(X, y)
    tan = WhiBoBayesClassifier(structure="tan").fit(X, y)
    assert len(fan.edges_) <= len(tan.edges_)
    assert all(len(p) <= 1 for p in fan.structure_.values())


def test_selective_nb_drops_noise():
    rng = np.random.RandomState(0)
    X, y = load_iris(return_X_y=True)
    X = np.hstack([X, rng.normal(size=(len(y), 5))])
    clf = WhiBoBayesClassifier(structure="selective_nb", discretization="gaussian").fit(X, y)
    used = [k for k, v in clf.structure_.items() if v is not None]
    assert 0 < len(used) < X.shape[1]
    assert clf.score(X, y) > 0.9


@pytest.mark.parametrize("structure", STRUCTURE.names())
@pytest.mark.parametrize("discretization", DISCRETIZATION.names())
def test_every_structure_and_discretization(structure, discretization):
    X, y = load_wine(return_X_y=True)
    clf = WhiBoBayesClassifier(structure=structure, discretization=discretization)
    # Smoke test: small samples make high-order tables (kdb + 10 bins) sparse.
    cv = StratifiedKFold(5, shuffle=True, random_state=0)
    assert cross_val_score(clf, X, y, cv=cv).mean() > 0.8


@pytest.mark.parametrize("estimation", PARAMETER_ESTIMATION.names())
@pytest.mark.parametrize("structure", ["naive_bayes", "tan", "kdb", "aode"])
def test_every_parameter_estimation(estimation, structure):
    X, y = load_breast_cancer(return_X_y=True)
    clf = WhiBoBayesClassifier(structure=structure, parameter_estimation=estimation)
    proba = clf.fit(X, y).predict_proba(X)
    np.testing.assert_allclose(proba.sum(axis=1), 1.0)
    assert np.isfinite(proba).all()
    assert cross_val_score(clf, X, y, cv=3).mean() > 0.9


@pytest.mark.parametrize("name", sorted(BAYES_PRESETS))
def test_presets(name):
    X, y = load_iris(return_X_y=True)
    assert WhiBoBayesClassifier.from_preset(name).fit(X, y).score(X, y) > 0.9
    with pytest.raises(ValueError):
        WhiBoBayesClassifier.from_preset("nope")


def test_grid_names_are_valid():
    grid = bayes_component_grid()
    for name in grid["discretization"]:
        assert name in DISCRETIZATION
    for name in grid["structure"]:
        assert name in STRUCTURE
    for name in grid["parameter_estimation"]:
        assert name in PARAMETER_ESTIMATION


def test_discretizers():
    rng = np.random.RandomState(0)
    x = rng.uniform(size=1000)
    y = (x > 0.5).astype(int)
    w = np.ones_like(x)
    cuts = mdl(x, y, w, 2)
    assert len(cuts) == 1 and abs(cuts[0] - 0.5) < 0.01
    assert len(mdl(x, rng.randint(0, 2, 1000), w, 2)) == 0  # no information, no cut
    np.testing.assert_allclose(equal_width(np.array([0.0, 10.0]), None, None, 2, n_bins=5),
                               [2, 4, 6, 8])
    counts = np.bincount(np.searchsorted(equal_frequency(x, y, w, 2, n_bins=4), x, "right"))
    assert np.all(np.abs(counts - 250) <= 2)


def test_missing_values_are_marginalised():
    X, y = load_iris(return_X_y=True)
    X = X.copy()
    rng = np.random.RandomState(0)
    X[rng.uniform(size=X.shape) < 0.2] = np.nan
    for structure in ("naive_bayes", "tan", "kdb", "aode"):
        clf = WhiBoBayesClassifier(structure=structure).fit(X, y)
        proba = clf.predict_proba(X)
        assert np.isfinite(proba).all()
        assert clf.score(X, y) > 0.8
    # A row with every value missing gets the class prior.
    clf = WhiBoBayesClassifier().fit(X, y)
    np.testing.assert_allclose(clf.predict_proba(np.full((1, 4), np.nan))[0],
                               np.exp(clf.class_log_prior_))


def test_pandas_categorical_and_unseen_values():
    pd = pytest.importorskip("pandas")
    rng = np.random.RandomState(0)
    n = 300
    color = rng.choice(["red", "green", "blue"], n)
    size = rng.normal(size=n)
    y = np.where(color == "red", 1, 0) ^ (size > 1.5)
    df = pd.DataFrame({"color": color, "size": size})
    clf = WhiBoBayesClassifier(structure="tan").fit(df, y)
    assert clf.categorical_features_.tolist() == [True, False]
    assert clf.score(df, y) > 0.8
    test = pd.DataFrame({"color": ["purple", None], "size": [0.0, np.nan]})
    assert np.isfinite(clf.predict_proba(test)).all()
    text = clf.export_text()
    assert "color" in text and "size" in text


def test_density_attributes_cannot_have_parents():
    X, y = load_iris(return_X_y=True)

    def bad(ctx):
        return [(), (0,), (), ()]

    with pytest.raises(ValueError, match="class only"):
        WhiBoBayesClassifier(structure=bad, discretization="gaussian").fit(X, y)
    # With discretization the same custom structure is fine.
    assert WhiBoBayesClassifier(structure=bad).fit(X, y).structure_["x1"] == ["x0"]


def test_determinism_and_export():
    X, y = load_breast_cancer(return_X_y=True)
    a = WhiBoBayesClassifier(structure="kdb").fit(X, y).predict_proba(X)
    b = WhiBoBayesClassifier(structure="kdb").fit(X, y).predict_proba(X)
    np.testing.assert_array_equal(a, b)
    text = WhiBoBayesClassifier(structure="aode").fit(X, y).export_text()
    assert "super-parents" in text


def test_invalid_parameters():
    X, y = load_iris(return_X_y=True)
    for params in (dict(n_bins=1), dict(kdb_k=-1), dict(fan_alpha=0.0), dict(alpha=-1),
                   dict(structure="nope"), dict(discretization="nope")):
        with pytest.raises(ValueError):
            WhiBoBayesClassifier(**params).fit(X, y)


@parametrize_with_checks(
    [
        WhiBoBayesClassifier(),
        WhiBoBayesClassifier(structure="tan", parameter_estimation="backoff"),
        WhiBoBayesClassifier(structure="aode", discretization="equal_frequency"),
        WhiBoBayesClassifier(structure="kdb", discretization="gaussian"),
        WhiBoBayesClassifier(structure="selective_nb", discretization="kde"),
    ]
)
def test_sklearn_compatible(estimator, check):
    check(estimator)
