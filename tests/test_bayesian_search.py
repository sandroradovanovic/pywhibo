import pickle

import numpy as np
import pytest
from sklearn.base import clone
from sklearn.datasets import load_iris, make_blobs, make_classification
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.model_selection import StratifiedKFold

from pywhibo import (
    BayesianComponentSearchCV,
    ComponentSearchCV,
    FitnessSurrogate,
    WhiBoClustering,
    WhiBoTreeClassifier,
)
from pywhibo._bayes_opt import INACTIVE, ChromosomeEncoder, FitnessModel, acquisition, neighbours
from pywhibo.search import Gene, search_space_from_catalogue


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


def _bo(**kw):
    kw.setdefault("refit", False)
    return BayesianComponentSearchCV(WhiBoTreeClassifier(), **kw)


# ---------------------------------------------------------------------------
# Building blocks
# ---------------------------------------------------------------------------


def _genes():
    return [
        Gene("pruning", [None, "error_based", "cost_complexity"],
             [{}, {"pruning_confidence": [0.1, 0.25, 0.4]}, {"ccp_alpha": [0.0, 0.01]}]),
        Gene("max_depth", [3, 5, 10], kind="parameter"),
        Gene("leaf_label", ["majority"]),  # one allele: no column
    ]


def test_encoder_columns_and_inactive_parameters():
    enc = ChromosomeEncoder(_genes())
    # 3 allele indicators + 2 conditional parameters + 1 ordinal parameter gene
    assert enc.n_columns == 6
    x = enc.transform([((1, (2,)), (2, ()), (0, ())), ((0, ()), (0, ()), (0, ()))])
    np.testing.assert_allclose(x[0], [0, 1, 0, 1.0, INACTIVE, 1.0])
    np.testing.assert_allclose(x[1], [1, 0, 0, INACTIVE, INACTIVE, 0.0])


def test_neighbours_differ_in_one_gene():
    genes = _genes()
    rng = np.random.default_rng(0)
    chrom = ((1, (0,)), (1, ()), (0, ()))
    nbs = neighbours(chrom, genes, rng)
    # 2 other prunings + 2 other confidences + 2 other depths
    assert len(nbs) == len(set(nbs)) == 6
    for nb in nbs:
        assert sum(a != b for a, b in zip(nb, chrom)) == 1
        assert nb != chrom


def test_model_and_acquisition():
    rng = np.random.default_rng(0)
    X = rng.random((30, 3))
    y = X[:, 0] + 0.01 * rng.random(30)
    y[0] = -np.inf  # a failed algorithm
    for name in ("random_forest", "extra_trees", "gaussian_process"):
        model = FitnessModel(name, random_state=0).fit(X, y)
        mu, sigma = model.predict(np.array([[0.9, 0.5, 0.5], [0.1, 0.5, 0.5]]))
        assert mu[0] > mu[1]
        assert np.all(sigma > 0)
    mu, sigma = np.array([0.0, 1.0, 1.0]), np.array([1.0, 1.0, 0.1])
    ei = acquisition(mu, sigma, best=1.0, kind="ei", xi=0.0)
    assert ei[1] > ei[0] and ei[1] > ei[2]
    assert np.all(acquisition(mu, sigma, 1.0, "pi") <= 1)
    np.testing.assert_allclose(acquisition(mu, sigma, 1.0, "ucb", kappa=2.0), mu + 2 * sigma)
    with pytest.raises(ValueError):
        acquisition(mu, sigma, 1.0, "lcb")
    with pytest.raises(ValueError):
        FitnessModel().fit(X[:2], [np.nan, -np.inf])


# ---------------------------------------------------------------------------
# The search
# ---------------------------------------------------------------------------


def test_budget_phases_and_log(data):
    X, y = data
    search = _bo(search_space=TUNED_SPACE, cv=3, n_iter=9, n_initial_points=4, batch_size=2,
                 random_state=0).fit(X, y)
    phases = [h["phase"] for h in search.history_]
    assert phases[0] == "initial" and set(phases[1:]) == {"model"}
    assert [len(h["population"]) for h in search.history_] == [4, 2, 2, 1]
    assert search.history_[-1]["n_evaluations"] == 9
    # 9 distinct algorithms, then max(3, 9 // 20) re-checked on new folds
    distinct = {tuple(sorted(e.items())) for e in search.evaluations_ if not e["final"]}
    assert sum(not e["final"] for e in search.evaluations_) == len(distinct) == 9
    final = [e for e in search.evaluations_ if e["final"]]
    assert len(final) == 3 and all(e["iteration"] == 4 for e in final)
    assert search.n_evaluations_ == len(search.evaluations_) == 12
    assert all(h["acquisition"] is not None for h in search.history_[1:])
    best = [h["best"] for h in search.history_]
    assert best == sorted(best)


def test_finds_exhaustive_optimum(data):
    X, y = data
    common = dict(search_space=SPACE, cv=_fixed_cv(), resample_cv=False)
    exhaustive = ComponentSearchCV(WhiBoTreeClassifier(), strategy="exhaustive", refit=False,
                                   **common).fit(X, y)
    # a budget beyond the space size stops once every algorithm is evaluated
    full = _bo(n_iter=40, n_initial_points=5, random_state=0, **common).fit(X, y)
    assert full.n_evaluations_ == 15
    assert full.best_score_ == pytest.approx(exhaustive.best_score_)
    # the model guides a smaller budget to the optimum
    hits = [_bo(n_iter=10, n_initial_points=4, random_state=s, **common).fit(X, y).best_score_
            == pytest.approx(exhaustive.best_score_) for s in range(4)]
    assert sum(hits) >= 2


def test_reproducible_clone_pickle(data):
    X, y = data
    search = BayesianComponentSearchCV(WhiBoTreeClassifier(), search_space=TUNED_SPACE, cv=3,
                                       n_iter=8, n_initial_points=3, random_state=4).fit(X, y)
    again = clone(search).fit(X, y)
    assert [h["fitness"] for h in again.history_] == [h["fitness"] for h in search.history_]
    assert again.best_params_ == search.best_params_
    restored = pickle.loads(pickle.dumps(search))
    np.testing.assert_array_equal(restored.predict(X), search.predict(X))
    assert search.score(X, y) > 0.7
    assert "split" in search.describe().lower()


def test_final_evaluation_chooses_among_rechecked(data):
    X, y = data
    kw = dict(search_space=TUNED_SPACE, cv=3, n_iter=8, n_initial_points=4, random_state=1)
    auto = _bo(**kw).fit(X, y)
    final = [e for e in auto.evaluations_ if e["final"]]
    keys = [{k: v for k, v in e.items() if k in auto.best_params_} for e in final]
    assert auto.best_params_ in keys
    none = _bo(final_evaluation=0, **kw).fit(X, y)
    assert not any(e["final"] for e in none.evaluations_)
    fixed = _bo(resample_cv=False, cv=_fixed_cv(),
                **{k: v for k, v in kw.items() if k != "cv"}).fit(X, y)
    assert not any(e["final"] for e in fixed.evaluations_)  # same folds: nothing to re-check


def test_surrogate_schedule_warm_starts_each_stage(data):
    X, y = data
    search = _bo(search_space=TUNED_SPACE, cv=4, n_iter=12, n_initial_points=3,
                 surrogate=[FitnessSurrogate(0.5, test_size=0.3), FitnessSurrogate(cv=2)],
                 surrogate_iterations=[0.5, 0.25], random_state=0).fit(X, y)
    levels = [h["level"] for h in search.history_]
    phases = [h["phase"] for h in search.history_]
    assert levels == ["surrogate1"] * 4 + ["surrogate2", "full"]
    starts = [i for i in range(len(levels)) if i == 0 or levels[i] != levels[i - 1]]
    assert [phases[i] for i in starts] == ["initial", "warm_start", "warm_start"]
    assert [levels[i] for i in starts] == ["surrogate1", "surrogate2", "full"]
    counts = {lv: sum(e["level"] == lv and not e["final"] for e in search.evaluations_)
              for lv in ("surrogate1", "surrogate2", "full")}
    assert counts == {"surrogate1": 6, "surrogate2": 3, "full": 3}
    # the warm start re-evaluates the best algorithms of the previous stage
    s2 = search.history_[starts[1]]["population"]
    s1_best = sorted((e for e in search.evaluations_ if e["level"] == "surrogate1"),
                     key=lambda e: -e["score"])[:3]
    assert all(any(all(e[k] == p[k] for k in p) for e in s1_best) for p in s2)
    assert search.n_full_evaluations_ == 3 + max(3, 12 // 20)


@pytest.mark.parametrize("model", ["extra_trees", "gaussian_process",
                                   GradientBoostingRegressor(n_estimators=10)])
def test_other_models_and_acquisitions(data, model):
    X, y = data
    for acq in ("ei", "ucb", "pi", "ei_per_second"):
        search = _bo(search_space=TUNED_SPACE, cv=3, n_iter=6, n_initial_points=3, model=model,
                     acquisition=acq, random_state=0).fit(X, y)
        assert np.isfinite(search.best_score_)


def test_catalogue_space_and_clustering():
    X, y = load_iris(return_X_y=True)
    genes = search_space_from_catalogue(WhiBoTreeClassifier(), exclude=["oblique_split"])
    search = BayesianComponentSearchCV(WhiBoTreeClassifier(), search_space=genes, cv=3,
                                       n_iter=8, n_initial_points=4, n_local_search=4,
                                       random_state=0).fit(X, y)
    assert search.best_score_ > 0.8
    Xb, yb = make_blobs(n_samples=150, centers=3, cluster_std=1.0, random_state=0)
    space = {"distance": ["euclidean", "manhattan", "cosine"],
             "initialization": ["kmeans++", "random"]}
    clusters = BayesianComponentSearchCV(WhiBoClustering(n_clusters=3, random_state=0),
                                         search_space=space, n_iter=5, n_initial_points=3,
                                         random_state=0).fit(Xb, yb)
    assert clusters.best_score_ > 0.5
    assert clusters.predict(Xb).shape == (150,)


@pytest.mark.parametrize("bad", [
    dict(n_iter=0), dict(n_initial_points=0), dict(batch_size=0), dict(n_candidates=0),
    dict(n_local_search=-1), dict(acquisition="lcb"), dict(model="svm"), dict(xi=-1),
    dict(kappa="big"), dict(surrogate=FitnessSurrogate(0.5)),
    dict(surrogate_iterations=[0.5]), dict(final_evaluation=-1), dict(surrogate_size=0),
])
def test_errors(data, bad):
    X, y = data
    with pytest.raises((ValueError, TypeError)):
        _bo(search_space=SPACE, cv=3, n_iter=4, n_initial_points=2, **bad).fit(X, y)


def test_ei_per_second_prefers_fast_algorithms(data):
    X, y = data
    from pywhibo import FitnessEvaluator
    from pywhibo.search import _TimeModel

    genes = [Gene("min_samples_leaf", list(range(1, 21)), kind="parameter")]
    enc = ChromosomeEncoder(genes)
    chroms = [((a, ()),) for a in range(20)]
    Xe = enc.transform(chroms)
    log_time = np.log([10.0] * 10 + [0.1] * 10)  # small leaves are slow
    model = _TimeModel("random_forest", 0).fit(Xe, log_time)
    pred = model.predict(Xe) * model.scale_ + model.mean_
    assert pred[:5].mean() > pred[-5:].mean() + 1
    ev = FitnessEvaluator(WhiBoTreeClassifier(), scoring=None, cv=3, classifier=True,
                          clusterer=False)
    ev.evaluate(chroms[:2], lambda c: {"min_samples_leaf": genes[0].alleles[c[0][0]]}, X, y, 0)
    assert ev.mean_time(chroms[0]) > 0
