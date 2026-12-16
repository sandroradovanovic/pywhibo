import pickle

import numpy as np
import pytest
from sklearn.base import clone
from sklearn.datasets import load_iris, make_blobs, make_classification
from sklearn.model_selection import StratifiedKFold

from pywhibo import WhiBoClustering, WhiBoTreeClassifier
from pywhibo.search import ComponentSearchCV, Gene, search_space_from_catalogue


@pytest.fixture(scope="module")
def data():
    return make_classification(n_samples=240, n_features=6, n_informative=4, flip_y=0.1,
                               random_state=0)


SPACE = {
    "split_evaluation": ["information_gain", "gain_ratio", "gini", "distance", "chi_square"],
    "pruning": [None, "pessimistic", "error_based"],
}
TUNED_SPACE = {
    "split_evaluation": ["gini", "gain_ratio"],
    "pruning": {None: {}, "error_based": {"pruning_confidence": [0.05, 0.1, 0.25, 0.4]},
                "cost_complexity": {"ccp_alpha": [0.0, 0.005, 0.01, 0.02]}},
}


def _fixed_cv():
    return StratifiedKFold(3, shuffle=True, random_state=0)


def test_catalogue_space_is_generic():
    genes = search_space_from_catalogue(WhiBoTreeClassifier())
    names = {g.name for g in genes}
    assert "split_evaluation" in names
    for gene in genes:
        assert len(gene.alleles) == len(gene.conditional)
        params = WhiBoTreeClassifier().get_params()
        for cond in gene.conditional:
            assert set(cond) <= set(params)
    only = search_space_from_catalogue(WhiBoTreeClassifier(), include=["split_evaluation"])
    assert [g.name for g in only] == ["split_evaluation"]
    without = search_space_from_catalogue(WhiBoTreeClassifier(), exclude=["split_evaluation"])
    assert "split_evaluation" not in {g.name for g in without}
    bare = search_space_from_catalogue(WhiBoTreeClassifier(), with_parameters=False)
    assert all(not c for g in bare for c in g.conditional)


def test_catalogue_space_for_clustering():
    # WhiBoClustering defines _search_parameters as a classmethod, not a dict.
    genes = search_space_from_catalogue(WhiBoClustering())
    names = [g.name for g in genes]
    assert len(names) == len(set(names))
    params = WhiBoClustering().get_params()
    assert set(names) <= set(params)


def test_ga_finds_exhaustive_optimum(data):
    X, y = data
    common = dict(search_space=SPACE, cv=_fixed_cv(), resample_cv=False, refit=False)
    exhaustive = ComponentSearchCV(WhiBoTreeClassifier(), strategy="exhaustive", **common).fit(X, y)
    assert exhaustive.n_evaluations_ == 15
    ga = ComponentSearchCV(WhiBoTreeClassifier(), population_size=8, n_generations=15,
                           random_state=1, **common).fit(X, y)
    assert ga.best_score_ == pytest.approx(exhaustive.best_score_)
    assert ga.n_evaluations_ <= 15  # every distinct algorithm is evaluated once


def test_cache_counters(data):
    X, y = data
    fixed = ComponentSearchCV(WhiBoTreeClassifier(), search_space=SPACE, cv=_fixed_cv(),
                              resample_cv=False, population_size=6, n_generations=5,
                              refit=False, random_state=0).fit(X, y)
    assert fixed.n_evaluations_ + fixed.n_cache_hits_ == 6 * 5
    assert fixed.n_evaluations_ == len(fixed.evaluations_)
    distinct = {tuple(sorted(p.items())) for h in fixed.history_ for p in h["population"]}
    assert fixed.n_evaluations_ == len(distinct)

    resampled = ComponentSearchCV(WhiBoTreeClassifier(), search_space=SPACE, cv=3,
                                  population_size=6, n_generations=5, refit=False,
                                  random_state=0).fit(X, y)
    per_generation = sum(len({tuple(sorted(p.items())) for p in h["population"]})
                         for h in resampled.history_)
    assert resampled.n_evaluations_ == per_generation
    assert resampled.n_evaluations_ + resampled.n_cache_hits_ == 30

    no_cache = ComponentSearchCV(WhiBoTreeClassifier(), search_space=SPACE, cv=_fixed_cv(),
                                 resample_cv=False, cache=False, population_size=6,
                                 n_generations=5, refit=False, random_state=0).fit(X, y)
    fixed_per_generation = sum(len({tuple(sorted(p.items())) for p in h["population"]})
                               for h in no_cache.history_)
    assert no_cache.n_evaluations_ == fixed_per_generation >= fixed.n_evaluations_


def test_reproducible_and_clone_pickle(data):
    X, y = data
    search = ComponentSearchCV(WhiBoTreeClassifier(), search_space=TUNED_SPACE, cv=3,
                               population_size=5, n_generations=4, random_state=3)
    a = clone(search).fit(X, y)
    b = clone(search).fit(X, y)
    assert a.best_params_ == b.best_params_
    assert a.best_score_ == b.best_score_
    assert [h["fitness"] for h in a.history_] == [h["fitness"] for h in b.history_]
    restored = pickle.loads(pickle.dumps(a))
    np.testing.assert_array_equal(restored.predict(X), a.predict(X))
    assert a.predict_proba(X).shape == (len(X), 2)
    assert 0.0 <= a.score(X, y) <= 1.0
    assert "split" in a.describe().lower()


def test_surrogate_phase_is_used(data):
    X, y = data
    search = ComponentSearchCV(WhiBoTreeClassifier(), search_space=SPACE, cv=3,
                               population_size=5, n_generations=4, surrogate_generations=0.5,
                               surrogate_size=0.3, refit=False, random_state=0).fit(X, y)
    phases = [h["phase"] for h in search.history_]
    assert phases == ["surrogate", "surrogate", "full", "full"]
    flags = {e["generation"]: e["surrogate"] for e in search.evaluations_}
    assert flags[0] is True and flags[2] is False
    # best is chosen from full-data fitness only
    full = [e for e in search.evaluations_ if not e["surrogate"]]
    assert any({k: e[k] for k in SPACE} == search.best_params_ for e in full)


def test_parameter_phase_mutates_only_parameters(data):
    X, y = data
    search = ComponentSearchCV(WhiBoTreeClassifier(), search_space=TUNED_SPACE, cv=3,
                               population_size=6, n_generations=6, parameter_phase=0.5,
                               mutation_rate=0.9, refit=False, random_state=0).fit(X, y)
    assert [h["parameters_only"] for h in search.history_] == [False] * 3 + [True] * 3
    for prev, cur in zip(search.history_[2:], search.history_[3:]):
        for name in TUNED_SPACE:
            before = {repr(p[name]) for p in prev["population"]}
            after = {repr(p[name]) for p in cur["population"]}
            assert after <= before


def test_component_only_mutation(data):
    X, y = data
    search = ComponentSearchCV(WhiBoTreeClassifier(), search_space=TUNED_SPACE, cv=3,
                               population_size=6, n_generations=4, mutate_parameters=False,
                               mutation_rate=0.9, crossover_rate=0.0, refit=False,
                               random_state=0).fit(X, y)
    assert search.n_evaluations_ > 0


def test_gene_list_and_errors(data):
    X, y = data
    genes = [Gene("split_evaluation", ["gini", "gain_ratio"]),
             Gene("max_depth", [2, 4, None], kind="parameter")]
    search = ComponentSearchCV(WhiBoTreeClassifier(), search_space=genes, cv=3,
                               population_size=4, n_generations=2, random_state=0).fit(X, y)
    assert set(search.best_params_) == {"split_evaluation", "max_depth"}
    with pytest.raises(ValueError):
        ComponentSearchCV(WhiBoTreeClassifier(), search_space={"nope": [1]}).fit(X, y)
    with pytest.raises(ValueError):
        ComponentSearchCV(WhiBoTreeClassifier(), search_space=SPACE, strategy="grid").fit(X, y)
    failing = ComponentSearchCV(WhiBoTreeClassifier(), search_space={"max_depth": [-5, 3]},
                                cv=3, strategy="exhaustive").fit(X, y)
    assert failing.best_params_ == {"max_depth": 3}


def test_clustering_search():
    X, y = make_blobs(n_samples=150, centers=3, cluster_std=1.0, random_state=0)
    space = {"distance": ["euclidean", "manhattan", "cosine"],
             "initialization": ["kmeans++", "random"]}
    supervised = ComponentSearchCV(WhiBoClustering(n_clusters=3, random_state=0),
                                   search_space=space, population_size=4, n_generations=3,
                                   random_state=0).fit(X, y)
    assert supervised.best_score_ > 0.5
    assert supervised.predict(X).shape == (150,)
    unsupervised = ComponentSearchCV(WhiBoClustering(n_clusters=3, random_state=0),
                                     search_space=space, strategy="exhaustive").fit(X)
    assert unsupervised.n_evaluations_ == 6
    assert -1.0 <= unsupervised.best_score_ <= 1.0
    custom = ComponentSearchCV(
        WhiBoClustering(n_clusters=3, random_state=0), search_space=space, strategy="exhaustive",
        scoring=lambda est, X, y: -est.inertia_ if hasattr(est, "inertia_") else 0.0,
    ).fit(X)
    assert np.isfinite(custom.best_score_)


def test_catalogue_search_end_to_end():
    X, y = load_iris(return_X_y=True)
    search = ComponentSearchCV(WhiBoTreeClassifier(), cv=3, population_size=4, n_generations=2,
                               random_state=0).fit(X, y)
    assert search.best_score_ > 0.8
    assert len(search.evaluations_) == search.n_evaluations_


# ---------------------------------------------------------------------------
# Surrogate fitness (sample size, folds, hold-out, schedule, final evaluation)
# ---------------------------------------------------------------------------

from pywhibo import FitnessEvaluator, FitnessSurrogate  # noqa: E402


def test_fitness_surrogate_validation():
    assert FitnessSurrogate.coerce({"sample_size": 0.5, "cv": 3}) == FitnessSurrogate(0.5, 3)
    assert FitnessSurrogate.coerce(None) is None
    for bad in (dict(sample_size=0.0), dict(sample_size=1.5), dict(sample_size=1),
                dict(cv=1), dict(test_size=1.0), dict(sample_size=True)):
        with pytest.raises(ValueError):
            FitnessSurrogate(**bad)
    with pytest.raises(TypeError):
        FitnessSurrogate.coerce(0.3)


def test_evaluator_data_respects_surrogate(data):
    X, y = data
    surrogates = {"small": FitnessSurrogate(sample_size=0.25, cv=3),
                  "count": FitnessSurrogate(sample_size=60),
                  "holdout": FitnessSurrogate(test_size=0.2)}
    ev = FitnessEvaluator(WhiBoTreeClassifier(), scoring=None, cv=10, classifier=True,
                          clusterer=False, surrogates=surrogates, seed=0)
    Xg, yg, splits, key = ev.data(X, y, 0, "small")
    assert len(Xg) == 60 and len(splits) == 3 and key == ("small", 0)
    assert np.bincount(yg).min() >= 25  # stratified sample
    Xg, _, splits, _ = ev.data(X, y, 0, "count")
    assert len(Xg) == 60 and len(splits) == 10  # the search's cv
    Xg, _, splits, _ = ev.data(X, y, 0, "holdout")
    assert len(Xg) == len(X) and len(splits) == 1 and len(splits[0][1]) == 48
    Xg, _, splits, _ = ev.data(X, y, 0)
    assert len(Xg) == len(X) and len(splits) == 10
    # new folds and a new sample in every step
    a = ev.data(X, y, 0, "small")[2][0][1]
    b = ev.data(X, y, 1, "small")[2][0][1]
    assert not np.array_equal(a, b)
    with pytest.raises(ValueError):
        FitnessEvaluator(WhiBoTreeClassifier(), scoring=None, cv=3, classifier=True,
                         clusterer=False, surrogates={"full": FitnessSurrogate()})


def test_evaluator_is_reusable_without_the_ga(data):
    X, y = data
    ev = FitnessEvaluator(WhiBoTreeClassifier(), scoring=None, cv=3, classifier=True,
                          clusterer=False, surrogates={"s": FitnessSurrogate(0.5, cv=2)},
                          seed=1)
    cands = ["gini", "gain_ratio", "gini"]
    decode = lambda c: {"split_evaluation": c}  # noqa: E731
    f = ev.evaluate(cands, decode, X, y, 0, "s", note="x")
    assert f[0] == f[2] and ev.n_evaluations == 2 and ev.n_cache_hits == 1
    ev.evaluate(["gini"], decode, X, y, 0, "s")
    assert ev.n_evaluations == 2  # cached in the same step
    ev.evaluate(["gini"], decode, X, y, 1, "s")
    assert ev.n_scores("gini", "s") == 2  # re-drawn data in a new step
    ev.evaluate(cands, decode, X, y, 2)
    assert set(ev.levels()) == {"s", "full"}
    assert ev.best()[0] in {"gini", "gain_ratio"}
    assert ev.ranking("s")[0] in {"gini", "gain_ratio"}
    entry = ev.log[0]
    assert entry["level"] == "s" and entry["surrogate"] and entry["note"] == "x"
    assert entry["n_samples"] == 120 and entry["n_folds"] == 2 and entry["time"] >= 0
    assert set(ev.time_by_level()) == {"s", "full"}


def test_surrogate_with_fewer_folds(data):
    X, y = data
    search = ComponentSearchCV(
        WhiBoTreeClassifier(), search_space=SPACE, cv=5, population_size=5, n_generations=4,
        surrogate=FitnessSurrogate(sample_size=0.5, cv=2), surrogate_generations=0.5,
        refit=False, random_state=0).fit(X, y)
    assert [h["phase"] for h in search.history_] == ["surrogate"] * 2 + ["full"] * 2
    sur = [e for e in search.evaluations_ if e["surrogate"]]
    full = [e for e in search.evaluations_ if not e["surrogate"]]
    assert all(e["n_folds"] == 2 and e["n_samples"] == 120 for e in sur)
    assert all(e["n_folds"] == 5 and e["n_samples"] == 240 for e in full)
    assert search.n_full_evaluations_ == len(full)
    assert set(search.evaluation_time_) == {"surrogate", "full"}
    assert list(search.surrogates_) == ["surrogate"]


def test_surrogate_schedule(data):
    X, y = data
    schedule = [FitnessSurrogate(sample_size=0.3, test_size=0.3),
                {"sample_size": 0.6, "cv": 3}]
    search = ComponentSearchCV(
        WhiBoTreeClassifier(), search_space=SPACE, cv=5, population_size=4, n_generations=6,
        surrogate=schedule, surrogate_generations=[1 / 3, 1 / 3], refit=False,
        random_state=0).fit(X, y)
    assert [h["phase"] for h in search.history_] == (
        ["surrogate1"] * 2 + ["surrogate2"] * 2 + ["full"] * 2)
    folds = {e["level"]: e["n_folds"] for e in search.evaluations_}
    assert folds == {"surrogate1": 1, "surrogate2": 3, "full": 5}
    named = ComponentSearchCV(
        WhiBoTreeClassifier(), search_space=SPACE, cv=3, population_size=4, n_generations=2,
        surrogate=[FitnessSurrogate(0.5, name="half")], surrogate_generations=[0.5],
        refit=False, random_state=0).fit(X, y)
    assert [h["phase"] for h in named.history_] == ["half", "full"]


def test_final_evaluation_checks_surrogate_winners(data):
    X, y = data
    common = dict(search_space=TUNED_SPACE, cv=3, population_size=6, n_generations=3,
                  surrogate=FitnessSurrogate(0.4, cv=2), surrogate_generations=1.0,
                  refit=False, random_state=0)
    auto = ComponentSearchCV(WhiBoTreeClassifier(), **common).fit(X, y)
    final = [e for e in auto.evaluations_ if e["final"]]
    assert len(final) == 3  # max(3, 6 // 3)
    assert all(e["level"] == "full" and e["generation"] == 3 for e in final)
    assert auto.n_full_evaluations_ == 3
    chosen = {tuple(sorted(e.items())) for e in final}
    best = {k: v for k, v in auto.best_params_.items()}
    assert any(all(dict(c)[k] == v for k, v in best.items()) for c in chosen)
    assert auto.best_score_ == max(e["score"] for e in final)
    five = ComponentSearchCV(WhiBoTreeClassifier(), final_evaluation=5, **common).fit(X, y)
    assert sum(e["final"] for e in five.evaluations_) == 5
    none = ComponentSearchCV(WhiBoTreeClassifier(), final_evaluation=0, **common).fit(X, y)
    assert none.n_full_evaluations_ == 0  # chosen on the surrogate, as before
    # after full generations "auto" adds nothing, an int adds a re-check
    full = dict(common, surrogate_generations=0.5)
    assert not any(e["final"] for e in
                   ComponentSearchCV(WhiBoTreeClassifier(), **full).fit(X, y).evaluations_)
    extra = ComponentSearchCV(WhiBoTreeClassifier(), final_evaluation=2, **full).fit(X, y)
    assert sum(e["final"] for e in extra.evaluations_) == 2


def test_exhaustive_screening_with_surrogate(data):
    X, y = data
    search = ComponentSearchCV(WhiBoTreeClassifier(), search_space=SPACE, cv=5,
                               strategy="exhaustive", surrogate=FitnessSurrogate(0.5, cv=2),
                               final_evaluation=4, refit=False, random_state=0).fit(X, y)
    assert search.history_[0]["phase"] == "surrogate"
    assert search.n_evaluations_ == 15 + 4
    assert search.n_full_evaluations_ == 4


def test_surrogate_reproducible_and_backward_compatible(data):
    X, y = data
    kw = dict(search_space=SPACE, cv=3, population_size=5, n_generations=4, refit=False,
              random_state=3)
    old = ComponentSearchCV(WhiBoTreeClassifier(), surrogate_generations=0.5,
                            surrogate_size=0.3, **kw).fit(X, y)
    new = ComponentSearchCV(WhiBoTreeClassifier(), surrogate=FitnessSurrogate(0.3),
                            surrogate_generations=0.5, **kw).fit(X, y)
    assert [h["fitness"] for h in old.history_] == [h["fitness"] for h in new.history_]
    assert old.best_params_ == new.best_params_
    again = clone(new).fit(X, y)
    assert [h["fitness"] for h in again.history_] == [h["fitness"] for h in new.history_]


@pytest.mark.parametrize("bad", [
    dict(surrogate=FitnessSurrogate(0.5)),  # no generations
    dict(surrogate=[FitnessSurrogate(0.5), FitnessSurrogate(0.8)],
         surrogate_generations=0.5),  # one fraction for two stages
    dict(surrogate=[FitnessSurrogate(0.5), FitnessSurrogate(0.8)],
         surrogate_generations=[0.6, 0.6]),  # sum > 1
    dict(surrogate_generations=[0.5]),  # list without surrogates
    dict(surrogate=[FitnessSurrogate(0.5, name="a"), FitnessSurrogate(0.8, name="a")],
         surrogate_generations=[0.2, 0.2]),
    dict(surrogate=FitnessSurrogate(0.5, name="full"), surrogate_generations=0.5),
    dict(surrogate=0.5, surrogate_generations=0.5),
    dict(final_evaluation=-1),
    dict(final_evaluation="all"),
])
def test_surrogate_errors(data, bad):
    X, y = data
    with pytest.raises((ValueError, TypeError)):
        ComponentSearchCV(WhiBoTreeClassifier(), search_space=SPACE, cv=3, population_size=4,
                          n_generations=2, **bad).fit(X, y)
