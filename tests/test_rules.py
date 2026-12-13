"""Tests of the component-based separate-and-conquer rule learner."""

import numpy as np
import pytest
from sklearn.datasets import load_breast_cancer, load_iris, load_wine
from sklearn.model_selection import cross_val_score
from sklearn.tree import DecisionTreeClassifier
from sklearn.utils.estimator_checks import parametrize_with_checks

from pywhibo._registry import registries
from pywhibo.rules import (
    MODEL_TYPE,
    POST_PROCESSING,
    REFINEMENT,
    RULE_PRESETS,
    RULE_PRUNING,
    RULE_STOPPING,
    SEARCH_HEURISTIC,
    SEARCH_STRATEGY,
    THEORY_STOPPING,
    Rule,
    WhiBoRuleClassifier,
    rule_component_grid,
)


@pytest.fixture(scope="module")
def iris():
    return load_iris(return_X_y=True)


@pytest.mark.parametrize("preset", sorted(RULE_PRESETS))
def test_presets_fit_iris(iris, preset):
    X, y = iris
    clf = WhiBoRuleClassifier.from_preset(preset, random_state=0).fit(X, y)
    assert clf.score(X, y) > 0.85
    assert clf.n_rules_ == len(clf.rules_) >= 1
    assert all(isinstance(r, Rule) for r in clf.rules_)


def test_unknown_preset():
    with pytest.raises(ValueError, match="Unknown preset"):
        WhiBoRuleClassifier.from_preset("aq15")


@pytest.mark.parametrize("loader", [load_iris, load_wine, load_breast_cancer])
@pytest.mark.parametrize("preset", ["cn2_unordered", "cn2_ordered", "ripper", "prism"])
def test_accuracy_close_to_decision_tree(loader, preset):
    X, y = loader(return_X_y=True)
    tree = cross_val_score(DecisionTreeClassifier(random_state=0), X, y, cv=5).mean()
    rules = cross_val_score(WhiBoRuleClassifier.from_preset(preset, random_state=0), X, y,
                            cv=5).mean()
    assert rules > tree - 0.08


@pytest.mark.parametrize("heuristic", SEARCH_HEURISTIC.names())
@pytest.mark.parametrize("model_type", MODEL_TYPE.names())
def test_every_heuristic_and_model_type(iris, heuristic, model_type):
    X, y = iris
    clf = WhiBoRuleClassifier(search_heuristic=heuristic, model_type=model_type,
                              max_thresholds=8).fit(X, y)
    assert clf.score(X, y) > 0.6
    proba = clf.predict_proba(X)
    np.testing.assert_allclose(proba.sum(axis=1), 1.0)


@pytest.mark.parametrize("strategy", SEARCH_STRATEGY.names())
@pytest.mark.parametrize("refinement", REFINEMENT.names())
def test_strategies_and_refinements(iris, strategy, refinement):
    X, y = iris
    clf = WhiBoRuleClassifier(search_strategy=strategy, refinement=refinement, max_thresholds=8,
                              random_state=0).fit(X, y)
    assert clf.score(X, y) > 0.8
    if strategy == "exhaustive" and refinement == "top_down":
        assert max(r.n_conditions for r in clf.rules_) <= 2


@pytest.mark.parametrize("stopping", [None] + RULE_STOPPING.names())
@pytest.mark.parametrize("pruning", [None] + RULE_PRUNING.names())
def test_stopping_and_pruning(iris, stopping, pruning):
    X, y = iris
    clf = WhiBoRuleClassifier(rule_stopping=stopping, rule_pruning=pruning,
                              search_strategy="hill_climbing", random_state=0).fit(X, y)
    assert clf.score(X, y) > 0.7


@pytest.mark.parametrize("theory", [None] + THEORY_STOPPING.names())
@pytest.mark.parametrize("post", [None] + POST_PROCESSING.names())
@pytest.mark.parametrize("model_type", ["frequency_ordered", "ordered", "unordered"])
def test_theory_stopping_and_post_processing(iris, theory, post, model_type):
    X, y = iris
    clf = WhiBoRuleClassifier(theory_stopping=theory, post_processing=post,
                              model_type=model_type, rule_pruning="ripper", max_rules=2,
                              search_strategy="hill_climbing", search_heuristic="foil_gain",
                              random_state=0).fit(X, y)
    assert clf.score(X, y) > 0.6
    if theory == "max_rules":
        per_class = {}
        for r in clf.rules_:
            per_class[r.class_index] = per_class.get(r.class_index, 0) + 1
        if model_type == "ordered":
            assert clf.n_rules_ <= 2
        elif post is None:
            assert max(per_class.values()) <= 2


def test_rules_are_readable_and_consistent(iris):
    X, y = iris
    clf = WhiBoRuleClassifier.from_preset("cn2_ordered").fit(X, y)
    text = clf.export_text()
    assert text.splitlines()[0].strip().startswith("1: IF")
    assert "ELSE class =" in text
    # A decision list predicts the class of the first rule that fires.
    fires = clf._fires(X)
    first = np.argmax(fires, axis=1)
    hit = fires.any(axis=1)
    expected = np.where(hit, [clf.rules_[i].prediction for i in first],
                        clf.default_rule_.prediction)
    np.testing.assert_array_equal(clf.predict(X), expected)
    # Rule coverage counts add up to the training set for a decision list.
    total = sum(r.coverage for r in clf.rules_) + clf.default_rule_.coverage
    assert total == pytest.approx(len(y))


def test_feature_names_in_rules():
    pd = pytest.importorskip("pandas")
    data = load_iris(as_frame=True)
    clf = WhiBoRuleClassifier.from_preset("ripper", random_state=0).fit(data.data, data.target)
    assert "petal" in clf.export_text()


def test_categorical_data():
    pd = pytest.importorskip("pandas")
    rng = np.random.default_rng(0)
    n = 300
    colour = rng.choice(["red", "green", "blue"], n)
    size = rng.normal(size=n)
    y = np.where((colour == "red") & (size > 0), "yes", "no")
    X = pd.DataFrame({"colour": colour, "size": size})
    for preset in RULE_PRESETS:
        clf = WhiBoRuleClassifier.from_preset(preset, random_state=0).fit(X, y)
        assert clf.score(X, y) > 0.9, preset
    clf = WhiBoRuleClassifier(negated_conditions=True).fit(X, y)
    assert any(c.value == "red" for r in clf.rules_ for c in r.conditions)
    # Unknown and missing categories are covered by no categorical condition.
    X_new = pd.DataFrame({"colour": ["purple", None], "size": [1.0, 1.0]})
    assert len(clf.predict(X_new)) == 2


def test_categorical_by_index():
    rng = np.random.default_rng(1)
    X = np.column_stack([rng.integers(0, 4, 200), rng.normal(size=200)])
    y = (X[:, 0] == 2).astype(int)
    clf = WhiBoRuleClassifier(categorical_features=[0]).fit(X, y)
    assert clf.score(X, y) == 1.0
    assert any(c.op == "==" for r in clf.rules_ for c in r.conditions)


def test_missing_numerical_values(iris):
    X, y = iris
    X = X.copy()
    X[::7, 2] = np.nan
    clf = WhiBoRuleClassifier().fit(X, y)
    assert clf.score(X, y) > 0.85


def test_determinism(iris):
    X, y = iris
    for preset in RULE_PRESETS:
        a = WhiBoRuleClassifier.from_preset(preset, random_state=3).fit(X, y).export_text()
        b = WhiBoRuleClassifier.from_preset(preset, random_state=3).fit(X, y).export_text()
        assert a == b


def test_sample_weight_equals_repetition(iris):
    X, y = iris
    w = np.random.default_rng(0).integers(0, 3, len(y))
    weighted = WhiBoRuleClassifier().fit(X, y, sample_weight=w)
    repeated = WhiBoRuleClassifier().fit(np.repeat(X, w, axis=0), np.repeat(y, w))
    assert weighted.export_text() == repeated.export_text()


def test_conflict_resolution(iris):
    X, y = iris
    for how in ("coverage", "laplace"):
        clf = WhiBoRuleClassifier(conflict_resolution=how).fit(X, y)
        assert clf.score(X, y) > 0.9
    with pytest.raises(ValueError, match="conflict_resolution"):
        WhiBoRuleClassifier(conflict_resolution="vote").fit(X, y)


def test_invalid_component_names(iris):
    X, y = iris
    with pytest.raises(ValueError, match="Unknown component"):
        WhiBoRuleClassifier(search_heuristic="nope").fit(X, y)
    with pytest.raises(ValueError, match="Unknown component"):
        WhiBoRuleClassifier(model_type="nope").fit(X, y)


def test_custom_heuristic(iris):
    X, y = iris

    def coverage(p, n, P, N, p0, n0, counts, **_):
        return p - 2 * n

    clf = WhiBoRuleClassifier(search_heuristic=coverage).fit(X, y)
    assert clf.score(X, y) > 0.9


def test_catalogue_entries():
    regs = registries("rules")
    params = {r.parameter for r in regs}
    assert {"refinement", "search_strategy", "search_heuristic", "rule_stopping",
            "rule_pruning", "theory_stopping", "post_processing", "model_type",
            "default_rule"} <= params
    est_params = WhiBoRuleClassifier().get_params()
    for reg in regs:
        assert reg.parameter in est_params
        for info in reg:
            assert info.description and info.source and info.reference
            assert set(info.search) <= set(est_params)
    assert SEARCH_HEURISTIC.info("ccp").source == "CCPDT"


def test_component_grid_is_valid(iris):
    X, y = iris
    grid = rule_component_grid()
    params = WhiBoRuleClassifier().get_params()
    assert set(grid) <= set(params)
    # A corner of the grid fits.
    clf = WhiBoRuleClassifier(**{k: v[-1] for k, v in grid.items()}, random_state=0).fit(X, y)
    assert clf.n_rules_ >= 1


def test_single_class():
    X = np.arange(10.0).reshape(-1, 1)
    clf = WhiBoRuleClassifier().fit(X, np.zeros(10))
    assert clf.n_rules_ == 0
    assert (clf.predict(X) == 0).all()


def _expected_failures(estimator):
    # Randomised components draw grow/prune splits or seed examples by row, so a
    # weight of 2 is not the same random draw as a repeated row.
    randomised = estimator.rule_pruning is not None or estimator.refinement == "bottom_up"
    if randomised:
        return {"check_sample_weight_equivalence_on_dense_data":
                "random grow/prune split or seed example depends on row layout"}
    return {}


@parametrize_with_checks(
    [
        WhiBoRuleClassifier(),
        WhiBoRuleClassifier.from_preset("cn2_ordered"),
        WhiBoRuleClassifier.from_preset("ripper", random_state=0),
        WhiBoRuleClassifier(refinement="bottom_up", search_strategy="hill_climbing",
                            random_state=0),
    ],
    expected_failed_checks=_expected_failures,
)
def test_sklearn_compatible(estimator, check):
    check(estimator)
