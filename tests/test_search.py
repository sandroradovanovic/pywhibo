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
