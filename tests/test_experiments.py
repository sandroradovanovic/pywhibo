import numpy as np
import pytest
from scipy import stats
from sklearn.datasets import load_iris, make_classification

from pywhibo import WhiBoTreeClassifier
from pywhibo.experiments import (
    compare_two,
    extract_component_rules,
    five_by_two_cv_f_test,
    five_by_two_splits,
    fold_scores,
    run_component_experiment,
)


def test_f_test_hand_computed():
    a = np.array([[0.9, 0.8], [0.85, 0.8], [0.9, 0.9], [0.8, 0.75], [0.95, 0.85]])
    b = np.array([[0.8, 0.8], [0.8, 0.7], [0.85, 0.8], [0.8, 0.7], [0.9, 0.8]])
    # p = a - b: (.1,0) (.05,.1) (.05,.1) (0,.05) (.05,.05)
    # sum p^2 = .01+.0025+.01+.0025+.01+.0025+.0025+.0025 = .0425
    # s_i^2 = .005, .00125, .00125, .00125, 0 -> sum .00875 ; F = .0425 / .0175
    f, p = five_by_two_cv_f_test(a, b)
    assert f == pytest.approx(0.0425 / 0.0175)
    assert p == pytest.approx(stats.f.sf(0.0425 / 0.0175, 10, 5))


def test_f_test_identical_and_shape():
    a = np.full((5, 2), 0.8)
    assert five_by_two_cv_f_test(a, a) == (0.0, 1.0)
    f, p = five_by_two_cv_f_test(a, a - 0.1)  # constant difference, zero variance
    assert f == np.inf and p == 0.0
    with pytest.raises(ValueError):
        five_by_two_cv_f_test(np.zeros((2, 5)), np.zeros((2, 5)))


def test_shared_splits_and_compare_two():
    X, y = load_iris(return_X_y=True)
    splits = five_by_two_splits(X, y, random_state=0)
    assert len(splits) == 5 and all(len(r) == 2 for r in splits)
    for train, test in (pair for r in splits for pair in r):
        assert len(np.intersect1d(train, test)) == 0 and len(train) + len(test) == 150
    s = fold_scores(WhiBoTreeClassifier(), X, y, splits)
    assert s.shape == (5, 2) and np.all(s > 0.8)
    same = compare_two(WhiBoTreeClassifier(), WhiBoTreeClassifier(), X, y)
    assert same["p_value"] == 1.0 and not same["significant"] and same["winner"] is None


@pytest.fixture(scope="module")
def results():
    X1, y1 = make_classification(n_samples=120, n_features=5, n_informative=3, flip_y=0.05,
                                 random_state=0)
    rng = np.random.default_rng(0)
    X2 = rng.integers(0, 3, size=(120, 4)).astype(object)
    y2 = (X2[:, 0] == 1) | (X2[:, 1] == 2)
    datasets = {"numeric": (X1, y1), "categorical": (X2, y2.astype(int))}
    grid = {"categorical_split": ["binary", "multiway"],
            "split_evaluation": ["gini", "gain_ratio"],
            "pruning": [None, "pessimistic"]}
    return run_component_experiment(datasets, param_grid=grid, random_state=0)


def test_component_experiment(results):
    n = 8
    assert results.scores.shape == (2, n, 5, 2)
    assert results.p_values.shape == (2, n, n)
    assert all(name.count("-") == 3 for name in results.names)  # paper codes, e.g. !-B-G-!
    assert "!-B-G-!" in results.names
    pairs = n * (n - 1) / 2
    # points: every pair distributes exactly 2 points
    np.testing.assert_allclose(results.points.sum(axis=1), 2 * pairs)
    assert results.total_points.sum() == pytest.approx(2 * 2 * pairs)
    assert np.all((results.significant_fraction >= 0) & (results.significant_fraction <= 1))
    summary = results.to_frame()
    assert list(summary.index[:1]) == results.ranking()[:1]
    assert results.to_frame("pairs").shape[0] == 2 * pairs
    assert results.to_frame("scores").shape == (n, 2)
    assert results.to_frame("datasets").shape == (2, 1)


def test_non_tree_names():
    X, y = load_iris(return_X_y=True)
    res = run_component_experiment({"iris": (X, y)}, param_grid={"max_depth": [1, 3]})
    assert res.names == ["max_depth=1", "max_depth=3"]
    assert res.total_points[1] >= res.total_points[0]


def test_extract_component_rules(results):
    rules = extract_component_rules(results)
    assert isinstance(rules.rules, str) and rules.rules
    assert 0.0 <= rules.accuracy <= 1.0
    assert set(rules.labels.values()) <= {"best", "average", "worst"}
    gap = extract_component_rules(results, target="mean_score", scheme="gap", n_groups=2,
                                  dataset="numeric")
    assert set(gap.frame["label"]) <= {"group_1", "group_2"}
    assert gap.accuracy >= 0.5


# ---------------------------------------------------------------------------
# Named algorithms and presets
# ---------------------------------------------------------------------------


def test_preset_algorithms_lists_all_presets():
    from pywhibo import (
        WhiBoEnsembleClassifier,
        WhiBoEnsembleRegressor,
        WhiBoRuleClassifier,
    )
    from pywhibo.ensemble import ENSEMBLE_PRESETS, REGRESSION_PRESETS
    from pywhibo.experiments import preset_algorithms

    assert list(preset_algorithms(WhiBoEnsembleClassifier)) == list(ENSEMBLE_PRESETS)
    assert list(preset_algorithms(WhiBoEnsembleRegressor)) == list(REGRESSION_PRESETS)
    assert "ripper" in preset_algorithms(WhiBoRuleClassifier)
    algs = preset_algorithms(WhiBoEnsembleRegressor, ["gbm", "xgboost"], n_estimators=7)
    assert all(est.n_estimators == 7 for est in algs.values())
    with pytest.raises(TypeError, match="from_preset"):
        preset_algorithms(int)


def test_experiment_over_boosting_presets():
    from sklearn.datasets import make_friedman1

    from pywhibo import WhiBoEnsembleRegressor
    from pywhibo.experiments import preset_algorithms

    algs = preset_algorithms(WhiBoEnsembleRegressor, ["bagging", "gbm", "xgboost"],
                             n_estimators=10, random_state=0)
    data = {"f1": make_friedman1(200, random_state=0), "f1b": make_friedman1(200, random_state=1)}
    results = run_component_experiment(data, estimator=algs, scoring="r2")
    assert results.names == ["bagging", "gbm", "xgboost"]
    assert results.scores.shape == (2, 3, 5, 2) and np.isfinite(results.scores).all()
    summary = results.to_frame()
    assert summary.loc["xgboost", "reweighting"] == "newton"
    assert summary.loc["xgboost", "base_estimator__criterion"] == "newton_gain"
    assert summary.loc["gbm", "base_estimator"] == "WhiBoTreeRegressor"

    grid = run_component_experiment(data, estimator=algs, param_grid={"learning_rate": [0.1, 1.0]},
                                    scoring="r2")
    assert len(grid.names) == 6 and "gbm (learning_rate=0.1)" in grid.names
    rules = extract_component_rules(grid, target="mean_score")
    assert rules.accuracy > 0
    with pytest.raises(ValueError, match="empty"):
        run_component_experiment(data, estimator={})
