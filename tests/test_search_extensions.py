"""Random search, multi-fidelity search (halving, Hyperband, BOHB), racing,
tournament selection, model-guided offspring, ensemble selection, time
budget and callbacks."""

import pickle

import numpy as np
import pytest
from sklearn.base import clone
from sklearn.datasets import load_iris, make_blobs, make_classification, make_regression
from sklearn.model_selection import StratifiedKFold
from sklearn.tree import DecisionTreeClassifier

from pywhibo import (
    BayesianComponentSearchCV,
    ComponentSearchCV,
    EarlyStopping,
    MultiFidelityComponentSearchCV,
    WhiBoClustering,
    WhiBoTreeClassifier,
    WhiBoTreeRegressor,
)
from pywhibo._fitness import _friedman_losers, _paired_t_losers
from pywhibo.search import FULL


@pytest.fixture(scope="module")
def data():
    return make_classification(n_samples=240, n_features=6, n_informative=4, flip_y=0.1,
                               random_state=0)


# 2 x (1 + 4 + 4) = 18 algorithms
TUNED_SPACE = {
    "split_evaluation": ["gini", "gain_ratio"],
    "pruning": {None: {}, "error_based": {"pruning_confidence": [0.05, 0.1, 0.25, 0.4]},
                "cost_complexity": {"ccp_alpha": [0.0, 0.005, 0.01, 0.02]}},
}
RACE_SPACE = {"max_depth": [1, None], "criterion": ["gini", "entropy"]}


def _cv():
    return StratifiedKFold(3, shuffle=True, random_state=0)


def _tree():
    return WhiBoTreeClassifier(random_state=0)


# ---------------------------------------------------------------------------
# Random search
# ---------------------------------------------------------------------------


def test_random_search(data):
    X, y = data
    search = ComponentSearchCV(_tree(), search_space=TUNED_SPACE, strategy="random", n_iter=10,
                               population_size=4, cv=_cv(), random_state=0).fit(X, y)
    assert search.n_evaluations_ == 10
    assert [len(h["population"]) for h in search.history_] == [4, 4, 2]
    keys = {tuple(sorted((k, repr(v)) for k, v in e.items()
                         if k in ("split_evaluation", "pruning", "pruning_confidence",
                                  "ccp_alpha")))
            for e in search.evaluations_}
    assert len(keys) == 10
    # all batches share the folds, so the scores are comparable
    assert {e["generation"] for e in search.evaluations_} == {0, 1, 2}
    again = ComponentSearchCV(_tree(), search_space=TUNED_SPACE, strategy="random", n_iter=10,
                              population_size=4, cv=_cv(), random_state=0).fit(X, y)
    assert again.best_params_ == search.best_params_


def test_random_search_with_surrogate_screens_then_rechecks(data):
    X, y = data
    search = ComponentSearchCV(_tree(), search_space=TUNED_SPACE, strategy="random", n_iter=8,
                               surrogate={"sample_size": 0.5, "cv": 2}, final_evaluation=3,
                               cv=3, random_state=0).fit(X, y)
    final = [e for e in search.evaluations_ if e["final"]]
    assert len(final) == 3 and all(e["level"] == FULL for e in final)


# ---------------------------------------------------------------------------
# Multi-fidelity search
# ---------------------------------------------------------------------------


def _mf(**kw):
    params = {"search_space": TUNED_SPACE, "cv": _cv(), "random_state": 0}
    params.update(kw)
    return MultiFidelityComponentSearchCV(_tree(), **params)


@pytest.mark.parametrize("method", ["halving", "hyperband", "bohb"])
def test_multi_fidelity_methods_run(data, method):
    X, y = data
    search = _mf(method=method, n_iter=12, n_initial_points=3).fit(X, y)
    assert np.isfinite(search.best_score_)
    assert {h["phase"] for h in search.history_} == {method}
    full = [e for e in search.evaluations_ if e["level"] == FULL]
    assert any(all(e[k] == v for k, v in search.best_params_.items()) for e in full)
    assert search.predict(X).shape == y.shape
    again = _mf(method=method, n_iter=12, n_initial_points=3).fit(X, y)
    assert again.best_params_ == search.best_params_


def test_successive_halving_rounds(data):
    X, y = data
    search = _mf(method="halving", n_iter=9, eta=3, min_resource=1 / 9, resample_cv=False,
                 final_evaluation=0).fit(X, y)
    assert [len(h["population"]) for h in search.history_] == [9, 3, 1]
    assert [h["resource"] for h in search.history_] == pytest.approx([1 / 9, 1 / 3, 1.0])
    assert [h["level"] for h in search.history_] == ["r=0.1111", "r=0.3333", FULL]
    assert set(search.surrogates_) == {"r=0.1111", "r=0.3333"}
    n = {e["level"]: e["n_samples"] for e in search.evaluations_}
    assert n["r=0.1111"] < n["r=0.3333"] < n[FULL]


def test_hyperband_brackets(data):
    X, y = data
    search = _mf(method="hyperband", n_iter=17, eta=3, min_resource=1 / 9,
                 final_evaluation=0).fit(X, y)
    # s_max = 2: brackets of 9 (9 -> 3 -> 1), 5 (5 -> 1) and 3 algorithms, 17 in total
    assert [len(h["population"]) for h in search.history_] == [9, 3, 1, 5, 1, 3]
    assert [h["bracket"] for h in search.history_] == [2, 2, 2, 1, 1, 0]
    assert [h["resource"] for h in search.history_] == pytest.approx(
        [1 / 9, 1 / 3, 1, 1 / 3, 1, 1])


def test_bohb_uses_the_model_after_enough_points(data):
    X, y = data
    search = _mf(method="bohb", n_iter=30, n_initial_points=5, random_fraction=0.0,
                 min_resource=1 / 9).fit(X, y)
    assert np.isfinite(search.best_score_)
    hyperband = _mf(method="hyperband", n_iter=30, min_resource=1 / 9).fit(X, y)
    # the first bracket is random in both; later brackets differ
    assert search.history_[0]["population"] == hyperband.history_[0]["population"]
    assert ([h["population"] for h in search.history_]
            != [h["population"] for h in hyperband.history_])


def test_multi_fidelity_for_clustering():
    X, y = make_blobs(n_samples=180, centers=3, random_state=0)
    search = MultiFidelityComponentSearchCV(
        WhiBoClustering(n_clusters=3, random_state=0),
        search_space={"distance": ["euclidean", "manhattan"], "update": ["mean", "median"]},
        method="halving", n_iter=4, eta=2, min_resource=0.5, random_state=0).fit(X, y)
    assert search.best_score_ > 0.5


def test_bayesian_search_is_a_different_class():
    # the two Bayesian optimizations have different names and parameters
    assert "method" not in BayesianComponentSearchCV(_tree()).get_params()
    assert MultiFidelityComponentSearchCV(_tree(), method="bohb").get_params()["method"] == "bohb"


# ---------------------------------------------------------------------------
# Racing
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("racing", ["friedman", "t-test"])
def test_racing_drops_clearly_worse_algorithms(racing):
    X, y = load_iris(return_X_y=True)

    def search(**kw):
        return ComponentSearchCV(DecisionTreeClassifier(random_state=0), search_space=RACE_SPACE,
                                 strategy="exhaustive", cv=10, random_state=0, **kw).fit(X, y)

    raced, plain = search(racing=racing), search()
    stumps = [e for e in raced.evaluations_ if e["max_depth"] == 1]
    assert all(3 <= e["n_folds"] < 10 for e in stumps)
    assert raced.n_fold_fits_ < plain.n_fold_fits_ == 40
    assert raced.best_params_["max_depth"] is None
    assert raced.best_score_ == pytest.approx(plain.best_score_)


def test_racing_against_the_incumbent_in_bayesian_search():
    X, y = load_iris(return_X_y=True)
    search = BayesianComponentSearchCV(DecisionTreeClassifier(random_state=0),
                                       search_space=RACE_SPACE, n_iter=4, n_initial_points=2,
                                       cv=10, racing="t-test", resample_cv=False,
                                       random_state=0).fit(X, y)
    assert search.best_params_["max_depth"] is None
    assert search.n_fold_fits_ < 40


def test_racing_tests():
    M = np.array([[0.9, 0.92, 0.91, 0.93, 0.9],
                  [0.5, 0.52, 0.49, 0.5, 0.51],
                  [0.9, 0.91, 0.92, 0.92, 0.91]])
    assert _paired_t_losers(M, 0, 0.05) == {1}
    assert _friedman_losers(M, 0, 0.05) == {1}
    assert _friedman_losers(np.ones((3, 5)), 0, 0.05) == set()
    assert _friedman_losers(np.array([[1.0, 1, 1], [1, 1, 1]]), 0, 0.05) == set()


def test_friedman_statistic_matches_scipy():
    from scipy.stats import friedmanchisquare, rankdata

    rng = np.random.default_rng(0)
    M = np.round(rng.random((4, 6)), 1)  # with ties
    k, b = M.shape
    R = rankdata(M, axis=0)
    A1, C1 = (R**2).sum(), b * k * (k + 1) ** 2 / 4
    T1 = (k - 1) * ((R.sum(axis=1) ** 2).sum() - b * C1) / (A1 - C1)
    assert T1 == pytest.approx(friedmanchisquare(*M).statistic)


# ---------------------------------------------------------------------------
# Genetic algorithm: tournament selection, model-guided offspring
# ---------------------------------------------------------------------------


def test_tournament_selection(data):
    search = ComponentSearchCV(_tree(), population_size=4, elitism=1, selection="tournament",
                               tournament_size=4)
    elites, rest = search._select(["a", "b", "c", "d"], np.array([0.1, 0.9, 0.5, 0.3]),
                                  np.random.default_rng(0))
    assert elites == ["b"] and len(rest) == 3
    X, y = data
    fitted = ComponentSearchCV(_tree(), search_space=TUNED_SPACE, population_size=6,
                               n_generations=3, cv=3, selection="tournament",
                               random_state=0).fit(X, y)
    assert np.isfinite(fitted.best_score_)


def test_model_guided_offspring(data):
    X, y = data

    def search():
        return ComponentSearchCV(_tree(), search_space=TUNED_SPACE, population_size=6,
                                 n_generations=4, offspring_factor=4, cv=3,
                                 random_state=0).fit(X, y)

    first, second = search(), search()
    assert all(len(h["population"]) == 6 for h in first.history_)
    assert first.best_params_ == second.best_params_


# ---------------------------------------------------------------------------
# Ensemble selection
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("scoring", [None, "roc_auc", "neg_log_loss"])
@pytest.mark.parametrize("cls", [ComponentSearchCV, BayesianComponentSearchCV,
                                 MultiFidelityComponentSearchCV])
def test_ensemble_selection(data, scoring, cls):
    X, y = data
    budget = {"strategy": "random", "n_iter": 6} if cls is ComponentSearchCV else {"n_iter": 6}
    if cls is BayesianComponentSearchCV:
        budget["n_initial_points"] = 3
    search = cls(_tree(), search_space=TUNED_SPACE, cv=_cv(), scoring=scoring, ensemble_size=5,
                 random_state=0, **budget).fit(X, y)
    assert search.ensemble_weights_.sum() == pytest.approx(1.0)
    assert len(search.ensemble_members_) == len(search.ensemble_weights_)
    assert np.allclose(search.predict_proba(X).sum(axis=1), 1.0)
    assert set(search.predict(X)) <= set(np.unique(y))
    assert np.isfinite(search.ensemble_score_)
    assert 0.0 <= search.score(X, y) <= 1.0


def test_ensemble_for_regression():
    X, y = make_regression(n_samples=120, n_features=4, noise=5.0, random_state=0)
    search = ComponentSearchCV(WhiBoTreeRegressor(random_state=0), strategy="random", n_iter=5,
                               cv=3, ensemble_size=4, random_state=0).fit(X, y)
    assert search.predict(X).shape == y.shape
    assert np.isfinite(search.ensemble_score_)


def test_ensemble_needs_supervised_estimator():
    X, _ = make_blobs(n_samples=60, random_state=0)
    with pytest.raises(ValueError, match="supervised"):
        ComponentSearchCV(WhiBoClustering(), ensemble_size=3).fit(X)


# ---------------------------------------------------------------------------
# Time budget and callbacks
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("cls,kw", [
    (ComponentSearchCV, {"population_size": 3, "n_generations": 10}),
    (BayesianComponentSearchCV, {"n_iter": 10, "n_initial_points": 3}),
    (MultiFidelityComponentSearchCV, {"n_iter": 30}),
])
def test_max_time(data, cls, kw):
    X, y = data
    search = cls(_tree(), search_space=TUNED_SPACE, cv=3, max_time=1e-9, random_state=0,
                 **kw).fit(X, y)
    assert search.stop_reason_ == "max_time"
    assert len(search.history_) == 1
    assert np.isfinite(search.best_score_)


def test_callbacks(data):
    X, y = data
    calls = []

    def stop_after_two(search, entry):
        calls.append(entry)
        return len(calls) == 2

    stopped = ComponentSearchCV(_tree(), search_space=TUNED_SPACE, population_size=4,
                                n_generations=10, cv=3, callbacks=stop_after_two,
                                random_state=0).fit(X, y)
    assert stopped.stop_reason_ == "callback" and len(stopped.history_) == 2
    assert {"best_so_far", "n_evaluations"} <= set(calls[0])
    full = ComponentSearchCV(_tree(), search_space=TUNED_SPACE, population_size=4,
                             n_generations=3, cv=3, random_state=0).fit(X, y)
    assert full.stop_reason_ is None


def test_early_stopping():
    class Fake:
        def __init__(self, history):
            self.history_ = history

    improving = Fake([{"best_so_far": 0.8, "n_evaluations": 5},
                      {"best_so_far": 0.9, "n_evaluations": 10},
                      {"best_so_far": 0.9, "n_evaluations": 30}])
    assert EarlyStopping(patience=20)(improving, None)
    assert not EarlyStopping(patience=21)(improving, None)
    assert not EarlyStopping(patience=1)(Fake([{"best_so_far": float("nan"),
                                                "n_evaluations": 9}]), None)


def test_early_stopping_in_a_search(data):
    X, y = data
    search = BayesianComponentSearchCV(_tree(), search_space=TUNED_SPACE, n_iter=18,
                                       n_initial_points=3, cv=3,
                                       callbacks=[EarlyStopping(patience=4)],
                                       random_state=0).fit(X, y)
    assert search.stop_reason_ in ("callback", None)
    pickle.loads(pickle.dumps(search))
    clone(search)


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("cls,kw", [
    (ComponentSearchCV, {"strategy": "grid"}),
    (ComponentSearchCV, {"n_iter": 0}),
    (ComponentSearchCV, {"selection": "rank"}),
    (ComponentSearchCV, {"tournament_size": 0}),
    (ComponentSearchCV, {"offspring_factor": 0}),
    (ComponentSearchCV, {"racing": "anova"}),
    (ComponentSearchCV, {"racing_alpha": 1.0}),
    (ComponentSearchCV, {"racing_min_folds": 1}),
    (ComponentSearchCV, {"ensemble_size": -1}),
    (ComponentSearchCV, {"max_time": 0}),
    (BayesianComponentSearchCV, {"racing": "anova"}),
    (MultiFidelityComponentSearchCV, {"method": "bayesian"}),
    (MultiFidelityComponentSearchCV, {"eta": 1}),
    (MultiFidelityComponentSearchCV, {"min_resource": 0.0}),
    (MultiFidelityComponentSearchCV, {"min_resource": 1.5}),
    (MultiFidelityComponentSearchCV, {"random_fraction": 2.0}),
    (MultiFidelityComponentSearchCV, {"model": "svm"}),
])
def test_parameters_are_validated(data, cls, kw):
    X, y = data
    with pytest.raises(ValueError):
        cls(_tree(), search_space=TUNED_SPACE, **kw).fit(X, y)


def test_callbacks_must_be_callable(data):
    X, y = data
    with pytest.raises(TypeError):
        ComponentSearchCV(_tree(), search_space=TUNED_SPACE, callbacks=[1]).fit(X, y)
