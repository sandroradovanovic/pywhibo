"""Gradient boosting in WhiBoEnsembleClassifier, with parity against scikit-learn's
GradientBoostingClassifier and XGBoost's XGBClassifier."""

import numpy as np
import pytest
from sklearn.datasets import load_iris
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.linear_model import LinearRegression
from sklearn.neighbors import KNeighborsRegressor
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from sklearn.utils.estimator_checks import parametrize_with_checks

from pywhibo import (
    ComponentSearchCV,
    WhiBoEnsembleClassifier,
    WhiBoTreeRegressor,
    search_space_from_catalogue,
)


@pytest.fixture(scope="module")
def data():
    rng = np.random.default_rng(0)
    n = 400
    # float32-representable features: scikit-learn and XGBoost split on float32 values
    X = rng.random((n, 5)).astype(np.float32).astype(float)
    s = np.sin(4 * X[:, 0]) + X[:, 1] ** 2 + 0.5 * rng.standard_normal(n)
    binary = (s > 0.8).astype(int)
    multi = np.digitize(s, [0.4, 1.0])
    w = rng.uniform(0.5, 2.0, n)
    return X, binary, multi, w


def _rounds_agree(reference, ours, tol):
    count = 0
    for a, b in zip(reference, ours):
        if np.abs(a - b).max() > tol:
            break
        count += 1
    return count


# ---------------------------------------------------------------------------
# Parity
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("task,loss", [("binary", "log_loss"), ("binary", "exponential"),
                                       ("multi", "log_loss")])
@pytest.mark.parametrize("weighted", [False, True])
def test_gbm_matches_sklearn(data, task, loss, weighted):
    X, binary, multi, w = data
    y = binary if task == "binary" else multi
    sw = w if weighted else None
    reference = GradientBoostingClassifier(loss=loss, n_estimators=40, max_depth=3,
                                           learning_rate=0.1, random_state=0)
    reference.fit(X, y, sample_weight=sw)
    ours = WhiBoEnsembleClassifier.from_preset("gbm", loss=loss, n_estimators=40,
                                               random_state=0).fit(X, y, sample_weight=sw)
    assert _rounds_agree(reference.staged_predict_proba(X), ours.staged_predict_proba(X),
                         1e-10) == 40
    assert np.allclose(reference.decision_function(X), ours.decision_function(X))


@pytest.mark.parametrize("task", ["binary", "multi"])
@pytest.mark.parametrize("weighted", [False, True])
def test_xgboost_preset_matches_xgboost(data, task, weighted):
    xgb = pytest.importorskip("xgboost")
    X, binary, multi, w = data
    y = binary if task == "binary" else multi
    sw = w if weighted else None
    reference = xgb.XGBClassifier(n_estimators=30, tree_method="exact").fit(
        X, y, sample_weight=sw)
    ours = WhiBoEnsembleClassifier.from_preset("xgboost", n_estimators=30).fit(
        X, y, sample_weight=sw)
    staged = (reference.predict_proba(X, iteration_range=(0, k)) for k in range(1, 31))
    assert _rounds_agree(staged, ours.staged_predict_proba(X), 1e-5) == 30


def test_softprob_differs_from_log_loss_only_for_multiclass(data):
    X, binary, multi, _ = data

    def fit(y, loss):
        return WhiBoEnsembleClassifier.from_preset("xgboost", loss=loss, n_estimators=5).fit(
            X, y).predict_proba(X)

    assert np.allclose(fit(binary, "log_loss"), fit(binary, "softprob"))
    assert not np.allclose(fit(multi, "log_loss"), fit(multi, "softprob"))


# ---------------------------------------------------------------------------
# Behaviour
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("step", ["gradient", "treeboost", "newton"])
@pytest.mark.parametrize("loss", ["log_loss", "softprob", "exponential"])
def test_steps_and_losses(data, step, loss):
    X, binary, multi, _ = data
    for y in (binary, multi):
        clf = WhiBoEnsembleClassifier(reweighting=step, loss=loss, sampling="none",
                                      n_estimators=15, learning_rate=0.3, random_state=0)
        if loss == "exponential" and len(np.unique(y)) > 2:
            with pytest.raises(ValueError, match="binary"):
                clf.fit(X, y)
            continue
        clf.fit(X, y)
        assert clf.train_score_[-1] < clf.train_score_[0]
        assert clf.score(X, y) > 0.7
        k = len(np.unique(y))
        assert clf.n_trees_per_round_ == (1 if k == 2 else k)
        assert len(clf.estimators_) == clf.n_estimators_ * clf.n_trees_per_round_
        proba = clf.predict_proba(X)
        assert proba.shape == (len(y), k) and np.allclose(proba.sum(axis=1), 1)


def test_string_labels_and_decision_function(data):
    X, binary, multi, _ = data
    labels = np.array(["low", "mid", "high"])[multi]
    clf = WhiBoEnsembleClassifier.from_preset("gbm", n_estimators=10).fit(X, labels)
    assert set(clf.predict(X)) <= set(labels)
    assert clf.decision_function(X).shape == (len(X), 3)
    binary_clf = WhiBoEnsembleClassifier.from_preset("gbm", n_estimators=10).fit(X, binary)
    assert binary_clf.decision_function(X).shape == (len(X),)
    stages = list(binary_clf.staged_predict(X))
    assert len(stages) == 10 and np.array_equal(stages[-1], binary_clf.predict(X))


def test_early_stopping_is_stratified(data):
    X, _, multi, _ = data
    clf = WhiBoEnsembleClassifier.from_preset("gbm", n_estimators=400, learning_rate=0.5,
                                              n_iter_no_change=3, random_state=0).fit(X, multi)
    assert clf.n_estimators_ < 400
    assert len(clf.validation_score_) == clf.n_estimators_


def test_refit_switches_between_kinds(data):
    X, binary, _, _ = data
    clf = WhiBoEnsembleClassifier(reweighting="newton", n_estimators=3).fit(X, binary)
    assert hasattr(clf, "decision_function")
    clf.set_params(reweighting=None).fit(X, binary)
    assert not hasattr(clf, "decision_function")
    assert not hasattr(clf, "init_")
    assert hasattr(clf, "combiner_")


def test_stochastic_and_feature_sampling(data):
    X, binary, _, _ = data
    clf = WhiBoEnsembleClassifier.from_preset("stochastic_gbm", n_estimators=20,
                                              feature_sampling="rotation",
                                              random_state=0).fit(X, binary)
    assert clf.score(X, binary) > 0.7


def test_any_regressor_as_member(data):
    X, binary, _, _ = data
    clf = WhiBoEnsembleClassifier(base_estimator=DecisionTreeRegressor(max_depth=2),
                                  reweighting="treeboost", n_estimators=10,
                                  sampling="none").fit(X, binary)
    assert clf.score(X, binary) > 0.7


@pytest.mark.parametrize("kw,match", [
    ({"reweighting": "gradient", "combination": "majority_vote"}, "additive"),
    ({"reweighting": "gradient", "ensemble_pruning": "kappa"}, "pruned"),
    ({"reweighting": "gradient", "base_estimator": DecisionTreeClassifier()}, "regressor"),
    ({"reweighting": "treeboost", "base_estimator": LinearRegression()}, "apply"),
    ({"reweighting": "newton", "base_estimator": KNeighborsRegressor()}, "sample_weight"),
    ({"reweighting": "gradient", "loss": "hinge"}, "Unknown component"),
    ({"reweighting": "gradient", "init": "prior"}, "init"),
    ({"reweighting": "gradient", "n_iter_no_change": 0}, "n_iter_no_change"),
])
def test_invalid_configurations(data, kw, match):
    X, binary, _, _ = data
    with pytest.raises(ValueError, match=match):
        WhiBoEnsembleClassifier(n_estimators=2, **kw).fit(X, binary)


# ---------------------------------------------------------------------------
# Search
# ---------------------------------------------------------------------------


def test_search_space_nests_combination_under_classic_reweighting():
    genes = {g.name: g for g in search_space_from_catalogue(WhiBoEnsembleClassifier())}
    assert "combination" not in genes and "ensemble_pruning" not in genes
    step = genes["reweighting"]
    for allele, cond in zip(step.alleles, step.conditional):
        if allele in ("gradient", "treeboost", "newton"):
            assert "combination" not in cond and "ensemble_pruning" not in cond
            assert set(cond["loss"]) == {"log_loss", "softprob"}
        else:
            assert "combination" in cond and "ensemble_pruning" in cond


def test_component_search_over_all_ensembles():
    X, y = load_iris(return_X_y=True)
    search = ComponentSearchCV(WhiBoEnsembleClassifier(n_estimators=4), strategy="random",
                               n_iter=25, cv=3, random_state=0).fit(X, y)
    scores = [e["score"] for e in search.evaluations_ if "score" in e]
    assert scores and np.all(np.isfinite(scores))
    assert np.isfinite(search.best_score_)


# ---------------------------------------------------------------------------
# scikit-learn conformance
# ---------------------------------------------------------------------------


@parametrize_with_checks([
    WhiBoEnsembleClassifier.from_preset("gbm", n_estimators=5, random_state=0),
    WhiBoEnsembleClassifier.from_preset("xgboost", n_estimators=3),
    WhiBoEnsembleClassifier(reweighting="gradient", n_estimators=4,
                            base_estimator=WhiBoTreeRegressor(max_depth=2), random_state=0),
], expected_failed_checks=lambda est: {
    "check_sample_weight_equivalence_on_dense_data":
        "bootstrap sampling draws cases, so weighting a case is not the same as repeating it"}
    if est.sampling != "none" else {})
def test_sklearn_compatible(estimator, check):
    check(estimator)
