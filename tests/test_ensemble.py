"""Tests of the component-based ensemble."""

import numpy as np
import pytest
from sklearn.datasets import load_breast_cancer, load_iris, load_wine, make_classification
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score
from sklearn.tree import DecisionTreeClassifier
from sklearn.utils.estimator_checks import parametrize_with_checks

from pywhibo.ensemble import (
    COMBINATION,
    ENSEMBLE_PRESETS,
    ENSEMBLE_PRUNING,
    FEATURE_SAMPLING,
    REWEIGHTING,
    SAMPLING,
    WhiBoEnsembleClassifier,
    ensemble_component_grid,
)
from pywhibo.ensemble._components import kappa_pruning, reduce_error_pruning, rotation

FAST_TREE = DecisionTreeClassifier(max_depth=4)


@pytest.fixture(scope="module")
def iris():
    return load_iris(return_X_y=True)


@pytest.fixture(scope="module")
def imbalanced():
    return make_classification(n_samples=300, n_features=6, weights=[0.9, 0.1], random_state=0)


@pytest.mark.parametrize("sampling", [n for n in SAMPLING.names()
                                      if not getattr(SAMPLING.get(n), "gradient_based", False)])
def test_sampling_components(iris, sampling):
    X, y = iris
    clf = WhiBoEnsembleClassifier(FAST_TREE, n_estimators=5, sampling=sampling, random_state=0)
    assert clf.fit(X, y).score(X, y) > 0.85


@pytest.mark.parametrize("feature_sampling", [None] + FEATURE_SAMPLING.names())
def test_feature_sampling_components(iris, feature_sampling):
    X, y = iris
    clf = WhiBoEnsembleClassifier(FAST_TREE, n_estimators=5, feature_sampling=feature_sampling,
                                  random_state=0)
    assert clf.fit(X, y).score(X, y) > 0.85


# The gradient steps fit regression trees; they have tests of their own
# (test_ensemble_gradient_classifier.py).
@pytest.mark.parametrize("reweighting", ["adaboost", "samme_r"])
@pytest.mark.parametrize("base", [DecisionTreeClassifier(max_depth=1),
                                  "no_sample_weight"])
def test_reweighting_components(reweighting, base):
    X, y = load_breast_cancer(return_X_y=True)
    if base == "no_sample_weight":
        # kNN's fit has no sample_weight, so boosting resamples by weight. SAMME.R needs
        # soft probabilities; kNN's 0/1 votes make it diverge, as is known for SAMME.R.
        if reweighting == "samme_r":
            pytest.skip("SAMME.R needs a base learner with soft probabilities")
        from sklearn.neighbors import KNeighborsClassifier

        X = (X - X.mean(0)) / X.std(0)
        base = KNeighborsClassifier(n_neighbors=15)
    clf = WhiBoEnsembleClassifier(base, n_estimators=10, sampling="none",
                                  reweighting=reweighting, random_state=0).fit(X, y)
    assert 1 <= len(clf.estimators_) <= 10
    assert clf.score(X, y) > 0.9


def test_adaboost_improves_stumps():
    X, y = load_breast_cancer(return_X_y=True)
    stump = DecisionTreeClassifier(max_depth=1)
    single = cross_val_score(stump, X, y, cv=5).mean()
    boosted = cross_val_score(
        WhiBoEnsembleClassifier(stump, n_estimators=30, sampling="none", reweighting="adaboost",
                                random_state=0), X, y, cv=5).mean()
    assert boosted > single + 0.02


@pytest.mark.parametrize("combination", COMBINATION.names())
def test_combination_components(iris, combination):
    X, y = iris
    clf = WhiBoEnsembleClassifier(FAST_TREE, n_estimators=5, combination=combination,
                                  random_state=0).fit(X, y)
    proba = clf.predict_proba(X)
    assert proba.shape == (len(y), 3)
    np.testing.assert_allclose(proba.sum(axis=1), 1.0)
    assert clf.score(X, y) > 0.85


def test_custom_combination(iris):
    X, y = iris
    clf = WhiBoEnsembleClassifier(FAST_TREE, n_estimators=5, random_state=0,
                                  combination=lambda p, w: p.max(axis=0))
    assert clf.fit(X, y).score(X, y) > 0.85


@pytest.mark.parametrize("pruning", [None] + ENSEMBLE_PRUNING.names())
def test_pruning_components(iris, pruning):
    X, y = iris
    clf = WhiBoEnsembleClassifier(FAST_TREE, n_estimators=10, ensemble_pruning=pruning,
                                  pruning_fraction=0.4, random_state=0).fit(X, y)
    expected = 10 if pruning in (None, "none") else 4
    assert len(clf.estimators_) == expected == len(clf.estimator_weights_)
    assert clf.score(X, y) > 0.85


def test_pruning_functions_directly():
    y = np.array([0, 1, 0, 1, 0, 1])
    preds = np.array([y, y, 1 - y, [0] * 6])
    acc = (preds == y).mean(axis=1)
    assert set(kappa_pruning(preds, y, acc, 2)) == {0, 2}  # the disagreeing pair
    assert reduce_error_pruning(preds, y, acc, 1).tolist() == [0]


def test_rotation_is_orthogonal():
    X = np.random.RandomState(0).normal(size=(50, 7))
    fmap = rotation(X, np.random.RandomState(1), rotation_group_size=3)
    np.testing.assert_allclose(fmap.rotation.T @ fmap.rotation, np.eye(7), atol=1e-10)


@pytest.mark.parametrize("preset", sorted(ENSEMBLE_PRESETS))
@pytest.mark.parametrize("loader", [load_iris, load_wine, load_breast_cancer])
def test_presets_with_whibo_trees(preset, loader):
    X, y = loader(return_X_y=True)
    # gradient boosting presets keep their 100 rounds (their learning rate is 0.1-0.3)
    size = {} if preset in ("gbm", "stochastic_gbm", "xgboost") else {"n_estimators": 10}
    clf = WhiBoEnsembleClassifier.from_preset(preset, random_state=0, **size)
    assert cross_val_score(clf, X, y, cv=3).mean() > 0.85


def test_bagging_not_worse_than_single_tree():
    from pywhibo.tree import WhiBoTreeClassifier

    X, y = load_breast_cancer(return_X_y=True)
    single = cross_val_score(WhiBoTreeClassifier(), X, y, cv=5).mean()
    bagged = cross_val_score(WhiBoEnsembleClassifier.from_preset("bagging", n_estimators=15,
                                                                 random_state=0),
                             X, y, cv=5).mean()
    assert bagged >= single - 0.01


def test_from_preset_base_params_and_unknown():
    clf = WhiBoEnsembleClassifier.from_preset("bagging", base_params={"max_depth": 3},
                                              base_estimator=DecisionTreeClassifier())
    assert clf.base_estimator.max_depth == 3
    with pytest.raises(ValueError, match="Unknown preset"):
        WhiBoEnsembleClassifier.from_preset("gradient_boosting")


def test_logistic_regression_base():
    X, y = load_wine(return_X_y=True)
    X = (X - X.mean(0)) / X.std(0)
    clf = WhiBoEnsembleClassifier(LogisticRegression(max_iter=500), n_estimators=5,
                                  feature_sampling="random_subspace", random_state=0)
    assert clf.fit(X, y).score(X, y) > 0.9


def test_determinism_and_n_jobs(iris):
    X, y = iris
    kw = dict(base_estimator=DecisionTreeClassifier(), n_estimators=8, max_features=0.5,
              feature_sampling="random_subspace", random_state=3)
    a = WhiBoEnsembleClassifier(**kw).fit(X, y).predict_proba(X)
    b = WhiBoEnsembleClassifier(**kw).fit(X, y).predict_proba(X)
    c = WhiBoEnsembleClassifier(n_jobs=2, **kw).fit(X, y).predict_proba(X)
    np.testing.assert_array_equal(a, b)
    np.testing.assert_array_equal(a, c)


def test_oob_score(iris):
    X, y = iris
    clf = WhiBoEnsembleClassifier(FAST_TREE, n_estimators=20, random_state=0).fit(X, y)
    assert 0.85 < clf.oob_score_ <= 1.0
    assert clf.oob_decision_function_.shape == (len(y), 3)
    boosted = WhiBoEnsembleClassifier(FAST_TREE, n_estimators=3, sampling="none",
                                      random_state=0).fit(X, y)
    assert not hasattr(boosted, "oob_score_")


def test_balanced_bootstrap_helps_minority(imbalanced):
    X, y = imbalanced
    clf = WhiBoEnsembleClassifier(DecisionTreeClassifier(max_depth=3), n_estimators=15,
                                  sampling="balanced_bootstrap", random_state=0).fit(X, y)
    idx = clf.estimators_[0]  # members saw balanced samples: both classes predicted
    assert set(np.unique(clf.predict(X))) == {0, 1}
    assert idx is not None


def test_string_labels_and_sample_weight(iris):
    X, y = iris
    labels = np.array(["a", "b", "c"])[y]
    clf = WhiBoEnsembleClassifier(DecisionTreeClassifier(), n_estimators=4, random_state=0)
    clf.fit(X, labels, sample_weight=np.ones(len(y)))
    assert set(clf.predict(X)) <= {"a", "b", "c"}


def test_parameter_validation(iris):
    X, y = iris
    for bad in (dict(n_estimators=0), dict(pruning_fraction=0), dict(learning_rate=0),
                dict(stacking_cv=1), dict(max_features=1.5, feature_sampling="random_subspace")):
        with pytest.raises(ValueError):
            WhiBoEnsembleClassifier(FAST_TREE, **bad).fit(X, y)
    with pytest.raises(ValueError, match="Unknown component"):
        WhiBoEnsembleClassifier(FAST_TREE, sampling="nope").fit(X, y)


def test_grid_and_catalogue():
    grid = ensemble_component_grid()
    size = np.prod([len(v) for v in grid.values()])
    assert size == 720
    from pywhibo._registry import registries

    names = {r.parameter for r in registries("ensemble")}
    assert names == {"sampling", "feature_sampling", "reweighting", "combination",
                     "ensemble_pruning", "loss", "boosting"}
    for registry in registries("ensemble"):
        for info in registry:
            assert info.description and info.source and info.reference


def _expected_failures(estimator):
    return {
        "check_sample_weight_equivalence_on_dense_data":
            "members are trained on random resamples, so weighting a case is not the same "
            "as repeating it (as for scikit-learn's BaggingClassifier and AdaBoostClassifier)",
    }


@parametrize_with_checks([
    WhiBoEnsembleClassifier(n_estimators=3, random_state=0),
    WhiBoEnsembleClassifier(DecisionTreeClassifier(), n_estimators=3, sampling="none",
                            reweighting="adaboost", random_state=0),
    WhiBoEnsembleClassifier(DecisionTreeClassifier(), n_estimators=3,
                            feature_sampling="rotation", combination="stacking",
                            ensemble_pruning="kappa", random_state=0),
], expected_failed_checks=_expected_failures)
def test_sklearn_compatible(estimator, check):
    check(estimator)
