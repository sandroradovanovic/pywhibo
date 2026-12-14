"""Tests of the tree components added from the literature survey (Tier 1)."""

import numpy as np
import pandas as pd
import pytest
from scipy.special import gammaln
from sklearn.datasets import load_breast_cancer, load_diabetes, load_iris
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import cross_val_score

from pywhibo import catalogue
from pywhibo.tree import (
    ATTRIBUTE_SELECTION,
    PRUNING,
    SPLIT_EVALUATION,
    WhiBoTreeClassifier,
    WhiBoTreeRegressor,
    gini,
    information_gain,
)
from pywhibo.tree._components import (
    asymmetric_entropy,
    auc_split,
    bayes_split,
    binary_split,
    grassberger,
    grassberger_entropy,
    guide_selection,
    pca_ordering_split,
    renyi,
    tsallis,
)
from pywhibo.tree._pruning import _leaf_errors, _optimal_tables, iter_nodes
from pywhibo.tree._regression import ATTRIBUTE_SELECTION_REG, PRUNING_REG

X_BC, Y_BC = load_breast_cancer(return_X_y=True)
X_IRIS, Y_IRIS = load_iris(return_X_y=True)


def _binary_candidates(parent, seed=0, n=40):
    rng = np.random.default_rng(seed)
    left = np.floor(rng.random((n, len(parent))) * (parent + 1))
    return np.stack([left, parent - left], axis=1)


# ---------------------------------------------------------------------------
# Split evaluations
# ---------------------------------------------------------------------------


def test_tsallis_contains_gini_and_information_gain():
    parent = np.array([30.0, 20.0, 10.0])
    children = _binary_candidates(parent)
    assert np.allclose(tsallis(parent, children, entropy_order=2.0), gini(parent, children))
    nats = information_gain(parent, children) * np.log(2)
    assert np.allclose(tsallis(parent, children, entropy_order=1.0), nats)
    assert np.allclose(renyi(parent, children, entropy_order=1.0),
                       information_gain(parent, children))


@pytest.mark.parametrize("order", [0.5, 1.5, 3.0])
def test_entropy_families_are_gains(order):
    parent = np.array([30.0, 20.0, 10.0])
    children = _binary_candidates(parent)
    for criterion in (tsallis, renyi):
        scores = criterion(parent, children, entropy_order=order)
        no_split = criterion(parent, np.array([[parent, np.zeros(3)]]), entropy_order=order)
        assert np.allclose(no_split, 0.0)
        perfect = np.array([[[30.0, 0, 0], [0, 20.0, 10.0]]])
        assert criterion(parent, perfect, entropy_order=order)[0] > 0
        assert np.isfinite(scores).all()
    # Tsallis is concave, so its gain is never negative
    assert (tsallis(parent, children, entropy_order=order) >= -1e-12).all()


def test_grassberger_corrects_small_samples():
    big = np.array([5000.0, 5000.0])
    assert np.isclose(grassberger_entropy(big), np.log(2), atol=1e-3)
    # Over many small samples the corrected estimate is less biased than the plug-in one.
    rng = np.random.default_rng(0)
    p = np.array([0.4, 0.3, 0.2, 0.1])
    truth = -(p * np.log(p)).sum()
    samples = rng.multinomial(12, p, size=4000).astype(float)
    plug = samples / 12.0
    plug_in = -np.where(plug > 0, plug * np.log(np.where(plug > 0, plug, 1)), 0).sum(axis=1)
    corrected = grassberger_entropy(samples)
    assert abs(corrected.mean() - truth) < abs(plug_in.mean() - truth) / 2
    parent = np.array([40.0, 40.0])
    assert np.isfinite(grassberger(parent, _binary_candidates(parent))).all()


def test_grassberger_prefers_fewer_small_pure_branches():
    # A many-way split into tiny pure branches looks perfect to plug-in gain;
    # Grassberger's estimate charges for the small branches.
    parent = np.array([8.0, 8.0])
    tiny = np.array([[[1.0, 0]] * 8 + [[0, 1.0]] * 8])
    two = np.array([[[8.0, 0], [0, 8.0]] + [[0, 0]] * 14])
    assert np.isclose(information_gain(parent, tiny), information_gain(parent, two))
    assert grassberger(parent, two)[0] > grassberger(parent, tiny)[0]


def test_asymmetric_entropy_uniform_prior_is_proportional_to_gini():
    parent = np.array([30.0, 50.0])
    children = _binary_candidates(parent)
    a = asymmetric_entropy(parent, children, prior=np.array([0.5, 0.5]))
    g = gini(parent, children)
    mask = np.abs(g) > 1e-9
    ratios = a[mask] / g[mask]
    assert np.allclose(ratios, ratios[0])


def test_asymmetric_entropy_rewards_the_rare_class():
    # With a 10% minority, a branch at 30% minority is a clear gain for the asymmetric
    # entropy (it moves away from the base rate).
    parent = np.array([90.0, 10.0])
    children = np.array([[[63.0, 7.0], [27.0, 3.0]],      # both branches at the base rate
                         [[84.0, 4.0], [6.0, 6.0]]])      # one branch enriched to 50%
    scores = asymmetric_entropy(parent, children, prior=np.array([0.9, 0.1]))
    assert abs(scores[0]) < 1e-12 and scores[1] > 0


def test_auc_matches_roc_auc_score():
    rng = np.random.default_rng(3)
    for _ in range(20):
        children = rng.integers(0, 20, size=(1, 3, 2)).astype(float)
        if (children.sum(axis=(0, 1)) == 0).any():
            continue
        parent = children[0].sum(axis=0)
        # cases: score = branch positive rate
        y_true, score = [], []
        for b in range(3):
            neg, pos = children[0, b]
            rate = pos / (pos + neg) if pos + neg else 0.0
            y_true += [1] * int(pos) + [0] * int(neg)
            score += [rate] * int(pos + neg)
        expected = roc_auc_score(y_true, score) - 0.5
        assert np.isclose(auc_split(parent, children)[0], expected)


def test_auc_extremes():
    parent = np.array([10.0, 10.0])
    assert np.isclose(auc_split(parent, np.array([[[10.0, 0], [0, 10.0]]]))[0], 0.5)
    assert np.isclose(auc_split(parent, np.array([[[5.0, 5.0], [5.0, 5.0]]]))[0], 0.0)


def test_bayes_split_matches_marginal_likelihoods():
    def log_ml(counts):
        counts = np.asarray(counts, float)
        k = len(counts)
        return gammaln(k) - gammaln(counts.sum() + k) + gammaln(counts + 1).sum()

    parent = np.array([12.0, 8.0])
    children = np.array([[[10.0, 1.0], [2.0, 7.0]]])
    expected = log_ml(children[0, 0]) + log_ml(children[0, 1]) - log_ml(parent)
    assert np.isclose(bayes_split(parent, children)[0], expected)
    assert expected > 0
    noise = np.array([[[6.0, 4.0], [6.0, 4.0]]])
    assert bayes_split(parent, noise)[0] < 0  # the data do not favour the split


@pytest.mark.parametrize("name", ["tsallis", "renyi", "grassberger", "asymmetric_entropy", "auc",
                                  "bayes"])
def test_new_criteria_fit(name):
    clf = WhiBoTreeClassifier(split_evaluation=name, max_depth=5)
    assert cross_val_score(clf, X_BC, Y_BC, cv=3).mean() > 0.88
    assert cross_val_score(clf, X_IRIS, Y_IRIS, cv=3).mean() > 0.88


def test_entropy_order_parameter():
    a = WhiBoTreeClassifier(split_evaluation="tsallis", entropy_order=2.0).fit(X_BC, Y_BC)
    b = WhiBoTreeClassifier(split_evaluation="gini").fit(X_BC, Y_BC)
    assert a.export_text() == b.export_text()
    with pytest.raises(ValueError, match="entropy_order"):
        WhiBoTreeClassifier(split_evaluation="tsallis", entropy_order=0).fit(X_IRIS, Y_IRIS)


def test_custom_criterion_receives_prior():
    seen = []

    def criterion(parent, children, *, prior=None):
        seen.append(prior)
        return gini(parent, children)

    WhiBoTreeClassifier(split_evaluation=criterion, max_depth=1).fit(X_IRIS, Y_IRIS)
    assert seen and np.allclose(seen[0], [1 / 3] * 3)


# ---------------------------------------------------------------------------
# Categorical split
# ---------------------------------------------------------------------------


def test_pca_ordering_two_classes_finds_optimal_partition():
    rng = np.random.default_rng(1)
    for _ in range(10):
        counts = rng.integers(1, 30, size=(7, 2)).astype(float)
        parent = counts.sum(axis=0)

        def best(candidates):
            children = np.array([[counts[g].sum(axis=0) for g in c] for c in candidates])
            return gini(parent, children).max()

        assert np.isclose(best(pca_ordering_split(counts)), best(binary_split(counts, 10)))


def test_pca_ordering_multiclass_close_to_exhaustive():
    rng = np.random.default_rng(2)
    ratios = []
    for _ in range(10):
        counts = rng.integers(0, 30, size=(8, 4)).astype(float) + 1
        parent = counts.sum(axis=0)

        def best(candidates):
            children = np.array([[counts[g].sum(axis=0) for g in c] for c in candidates])
            return gini(parent, children).max()

        candidates = pca_ordering_split(counts)
        assert len(candidates) == 7
        ratios.append(best(candidates) / best(binary_split(counts, 10)))
    assert np.mean(ratios) > 0.9 and max(ratios) <= 1 + 1e-12


def test_pca_ordering_in_a_tree():
    rng = np.random.default_rng(0)
    cats = rng.integers(0, 15, 800)
    y = cats % 4
    df = pd.DataFrame({"c": cats.astype(str)})
    clf = WhiBoTreeClassifier(categorical_split="pca_ordering").fit(df, y)
    assert clf.score(df, y) == 1.0


# ---------------------------------------------------------------------------
# Attribute selection
# ---------------------------------------------------------------------------


def test_guide_selects_the_informative_attribute():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(300, 4))
    y = (X[:, 2] > 0.3).astype(int)
    chosen = guide_selection(X, y, 2, np.zeros(4, bool), np.arange(4))
    assert chosen.tolist() == [2]


def test_guide_is_less_biased_than_exhaustive_search():
    # Pure noise: a two-valued attribute vs a continuous one. An exhaustive Gini search
    # almost always prefers the continuous attribute (many cut points); GUIDE does not.
    rng = np.random.default_rng(0)
    guide_picks, search_picks = [], []
    for _ in range(60):
        X = np.column_stack([rng.integers(0, 2, 120).astype(float), rng.normal(size=120)])
        y = rng.integers(0, 2, 120)
        guide_picks.append(guide_selection(X, y, 2, np.zeros(2, bool), np.arange(2))[0])
        root = WhiBoTreeClassifier(max_depth=1).fit(X, y).tree_
        if not root.is_leaf:
            search_picks.append(root.feature)
    assert np.mean(np.array(search_picks) == 1) > 0.8
    assert 0.2 < np.mean(np.array(guide_picks) == 1) < 0.8


def test_guide_handles_categorical_and_missing():
    rng = np.random.default_rng(0)
    df = pd.DataFrame({"num": rng.normal(size=300), "cat": rng.choice(list("abcd"), 300)})
    y = (df["cat"].isin(["a", "b"])).astype(int).to_numpy()
    df.loc[::10, "num"] = np.nan
    clf = WhiBoTreeClassifier(attribute_selection="guide", missing_values="majority",
                              max_depth=2).fit(df, y)
    assert clf.tree_.feature == 1 and clf.score(df, y) == 1.0


def test_guide_regression_and_classification():
    X, y = load_diabetes(return_X_y=True)
    reg = WhiBoTreeRegressor(attribute_selection="guide", max_depth=3).fit(X, y)
    assert reg.get_depth() == 3
    clf = WhiBoTreeClassifier(attribute_selection="guide", max_depth=4)
    assert cross_val_score(clf, X_BC, Y_BC, cv=3).mean() > 0.88


def test_permutation_selection_stops_on_noise_and_splits_on_signal():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(150, 3))
    noise_y = rng.integers(0, 2, 150)
    noise = WhiBoTreeClassifier(attribute_selection="permutation", random_state=0).fit(X, noise_y)
    assert noise.get_n_leaves() <= 3
    y = (X[:, 1] > 0).astype(int)
    signal = WhiBoTreeClassifier(attribute_selection="permutation", random_state=0).fit(X, y)
    assert signal.tree_.feature == 1 and signal.score(X, y) == 1.0


def test_permutation_selection_validates_permutations():
    with pytest.raises(ValueError, match="n_permutations"):
        WhiBoTreeClassifier(attribute_selection="permutation", n_permutations=19).fit(
            X_IRIS, Y_IRIS)
    WhiBoTreeClassifier(attribute_selection="permutation", n_permutations=19,
                        selection_alpha=0.1, random_state=0).fit(X_IRIS, Y_IRIS)


def test_permutation_selection_is_reproducible():
    a = WhiBoTreeClassifier(attribute_selection="permutation", random_state=4).fit(X_IRIS, Y_IRIS)
    b = WhiBoTreeClassifier(attribute_selection="permutation", random_state=4).fit(X_IRIS, Y_IRIS)
    assert a.export_text() == b.export_text()


def test_permutation_regression():
    X, y = load_diabetes(return_X_y=True)
    full = WhiBoTreeRegressor().fit(X, y)
    reg = WhiBoTreeRegressor(attribute_selection="permutation", random_state=0).fit(X, y)
    assert reg.get_n_leaves() < full.get_n_leaves() / 5


# ---------------------------------------------------------------------------
# Pruning
# ---------------------------------------------------------------------------


def test_mdl_pruning_shrinks_and_keeps_accuracy():
    full = WhiBoTreeClassifier().fit(X_BC, Y_BC)
    pruned = WhiBoTreeClassifier(pruning="mdl").fit(X_BC, Y_BC)
    assert pruned.get_n_leaves() < full.get_n_leaves() / 2
    assert cross_val_score(WhiBoTreeClassifier(pruning="mdl"), X_BC, Y_BC, cv=5).mean() > 0.9


def test_mdl_pruning_collapses_noise():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(300, 4))
    y = rng.integers(0, 2, 300)
    assert WhiBoTreeClassifier(pruning="mdl").fit(X, y).get_n_leaves() <= 3


def _brute_force_errors(root):
    """Least training error for every number of leaves, by enumerating all prunings."""
    def options(node):
        here = {1: _leaf_errors(node)}
        if node.is_leaf:
            return here
        combos = {0: 0.0}
        for child in node.children:
            new = {}
            for a, ea in combos.items():
                for b, eb in options(child).items():
                    new[a + b] = min(new.get(a + b, np.inf), ea + eb)
            combos = new
        for s, e in combos.items():
            here[s] = min(here.get(s, np.inf), e)
        return here
    return options(root)


def test_optimal_size_dynamic_programming_is_exact():
    clf = WhiBoTreeClassifier(max_depth=4).fit(X_IRIS, Y_IRIS)
    train = _optimal_tables(clf.tree_)[id(clf.tree_)][0]
    brute = _brute_force_errors(clf.tree_)
    for s, e in brute.items():
        assert np.isclose(train[s], e)


@pytest.mark.parametrize("budget", [1, 2, 3, 5])
def test_optimal_size_budget(budget):
    clf = WhiBoTreeClassifier(pruning="optimal_size", pruning_leaves=budget).fit(X_BC, Y_BC)
    assert clf.get_n_leaves() <= budget and clf.pruning_leaves_ == clf.get_n_leaves()
    full = WhiBoTreeClassifier().fit(X_BC, Y_BC)
    brute = _brute_force_errors(full.tree_) if full.get_n_leaves() < 30 else None
    errors = sum(_leaf_errors(n) for n in iter_nodes(clf.tree_) if n.is_leaf)
    if brute is not None:
        assert np.isclose(errors, min(e for s, e in brute.items() if s <= budget))


def test_optimal_size_never_worse_than_cost_complexity():
    full = WhiBoTreeClassifier(max_depth=5).fit(X_BC, Y_BC)
    train = _optimal_tables(full.tree_)[id(full.tree_)][0]
    for alpha in [0.001, 0.003, 0.01, 0.02]:
        ccp = WhiBoTreeClassifier(max_depth=5, pruning="cost_complexity",
                                  ccp_alpha=alpha).fit(X_BC, Y_BC)
        leaves = [n for n in iter_nodes(ccp.tree_) if n.is_leaf]
        assert train[len(leaves)] <= sum(_leaf_errors(n) for n in leaves) + 1e-9


def test_optimal_size_cross_validated():
    clf = WhiBoTreeClassifier(pruning="optimal_size", random_state=0)
    assert cross_val_score(clf, X_BC, Y_BC, cv=5).mean() > 0.9
    clf.fit(X_BC, Y_BC)
    assert 1 <= clf.pruning_leaves_ < WhiBoTreeClassifier().fit(X_BC, Y_BC).get_n_leaves()


def test_optimal_size_regression():
    X, y = load_diabetes(return_X_y=True)
    reg = WhiBoTreeRegressor(pruning="optimal_size", pruning_leaves=6).fit(X, y)
    assert reg.get_n_leaves() <= 6
    cv = WhiBoTreeRegressor(pruning="optimal_size", random_state=0)
    assert cross_val_score(cv, X, y, cv=5).mean() > 0.2


# ---------------------------------------------------------------------------
# Registries and catalogue
# ---------------------------------------------------------------------------


def test_registries_and_catalogue():
    for name in ["tsallis", "renyi", "grassberger", "asymmetric_entropy", "auc", "bayes"]:
        assert name in SPLIT_EVALUATION
    assert {"guide", "permutation"} <= set(ATTRIBUTE_SELECTION.names())
    assert {"mdl", "optimal_size"} <= set(PRUNING.names())
    assert {"guide", "permutation", "random"} == set(ATTRIBUTE_SELECTION_REG.names())
    assert "optimal_size" in PRUNING_REG.names() and "mdl" not in PRUNING_REG.names()
    # "guide" now names GUIDE itself, not the QUEST-style significance selection
    assert ATTRIBUTE_SELECTION.canonical("guide") == "guide"
    names = {c.name for c in catalogue("tree")}
    assert {"pca_ordering", "bayes", "optimal_size"} <= names
    for info in catalogue("tree"):
        assert info.description and info.source and info.reference
