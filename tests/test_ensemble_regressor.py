"""WhiBoEnsembleRegressor: independent members and gradient boosting, with parity
against scikit-learn's GradientBoostingRegressor and XGBoost."""

import numpy as np
import pytest
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from sklearn.utils.estimator_checks import parametrize_with_checks

from pywhibo import (
    ComponentSearchCV,
    WhiBoEnsembleRegressor,
    WhiBoTreeRegressor,
    describe,
)
from pywhibo.ensemble._gradient import weighted_percentile


@pytest.fixture(scope="module")
def data():
    rng = np.random.default_rng(0)
    n = 400
    # float32-representable features: scikit-learn and XGBoost split on float32 values
    X = rng.random((n, 5)).astype(np.float32).astype(float)
    y = np.sin(4 * X[:, 0]) + X[:, 1] ** 2 + 0.3 * rng.standard_normal(n)
    y[::17] += 4.0  # outliers for the robust losses
    w = rng.uniform(0.5, 2.0, n)
    return X, y, w


def _gbm(**kw):
    return WhiBoEnsembleRegressor.from_preset("gbm", random_state=0, **kw)


def _sklearn(**kw):
    return GradientBoostingRegressor(max_depth=3, learning_rate=0.1, random_state=0, **kw)


def _rounds_agree(reference, ours, X, tol):
    """Number of leading boosting rounds whose staged predictions agree within ``tol``."""
    count = 0
    for a, b in zip(reference, ours.staged_predict(X)):
        if np.abs(a - b).max() > tol:
            break
        count += 1
    return count


# ---------------------------------------------------------------------------
# Parity with scikit-learn's GradientBoostingRegressor (the gbm preset)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("weighted", [False, True])
def test_gbm_squared_error_matches_sklearn(data, weighted):
    X, y, w = data
    sw = w if weighted else None
    reference = _sklearn(n_estimators=50).fit(X, y, sample_weight=sw)
    ours = _gbm(n_estimators=50).fit(X, y, sample_weight=sw)
    assert np.allclose(reference.predict(X), ours.predict(X), atol=1e-10)
    assert ours.init_ == pytest.approx(reference.init_.constant_.item())


def test_gbm_huber_matches_sklearn(data):
    X, y, w = data
    reference = _sklearn(n_estimators=50, loss="huber", alpha=0.8).fit(X, y, sample_weight=w)
    ours = _gbm(n_estimators=50, loss="huber", alpha=0.8).fit(X, y, sample_weight=w)
    assert np.allclose(reference.predict(X), ours.predict(X), atol=1e-10)


@pytest.mark.parametrize("loss", ["absolute_error", "huber", "quantile"])
@pytest.mark.parametrize("weighted", [False, True])
def test_gbm_robust_losses_match_sklearn_until_a_tie(data, loss, weighted):
    # Gradients of +-1 (absolute, quantile) give splits with exactly equal gains, which
    # scikit-learn breaks by a random feature order; the models agree up to the first tie.
    X, y, w = data
    sw = w if weighted else None
    reference = _sklearn(n_estimators=30, loss=loss, alpha=0.8).fit(X, y, sample_weight=sw)
    ours = _gbm(n_estimators=30, loss=loss, alpha=0.8).fit(X, y, sample_weight=sw)
    assert _rounds_agree(reference.staged_predict(X), ours, X, 1e-10) >= 3
    assert ours.init_ == pytest.approx(reference.init_.predict(X[:1]).item())


def test_treeboost_with_a_sklearn_tree_is_sklearn_gbm(data):
    X, y, _ = data
    base = DecisionTreeRegressor(criterion="friedman_mse", max_depth=3)
    ours = WhiBoEnsembleRegressor(base_estimator=base, reweighting="treeboost",
                                  sampling="none", n_estimators=30, learning_rate=0.1,
                                  loss="huber", alpha=0.8, random_state=0).fit(X, y)
    reference = _sklearn(n_estimators=30, loss="huber", alpha=0.8).fit(X, y)
    assert _rounds_agree(reference.staged_predict(X), ours, X, 1e-10) >= 10


# ---------------------------------------------------------------------------
# Parity with XGBoost (the xgboost preset, exact splits)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("weighted", [False, True])
def test_xgboost_preset_matches_xgboost(data, weighted):
    xgb = pytest.importorskip("xgboost")
    X, y, w = data
    sw = w if weighted else None
    reference = xgb.XGBRegressor(n_estimators=40, tree_method="exact", base_score=0.5)
    reference.fit(X, y, sample_weight=sw)
    ours = WhiBoEnsembleRegressor.from_preset("xgboost", n_estimators=40, init=0.5)
    ours.fit(X, y, sample_weight=sw)
    staged = (reference.predict(X, iteration_range=(0, k)) for k in range(1, 41))
    # Exact until float32 rounding decides a near tie between two thresholds.
    assert _rounds_agree(staged, ours, X, 1e-5) >= 15
    assert abs(reference.score(X, y) - ours.score(X, y)) < 0.01


def test_xgboost_default_base_score_is_the_mean(data):
    xgb = pytest.importorskip("xgboost")
    X, y, _ = data
    reference = xgb.XGBRegressor(n_estimators=5, tree_method="exact").fit(X, y)
    ours = WhiBoEnsembleRegressor.from_preset("xgboost", n_estimators=5).fit(X, y)
    assert np.abs(reference.predict(X) - ours.predict(X)).max() < 1e-5


def test_xgboost_regularization_and_gamma(data):
    xgb = pytest.importorskip("xgboost")
    X, y, _ = data
    params = {"reg_lambda": 3.0, "reg_alpha": 0.5, "min_child_weight": 5}
    reference = xgb.XGBRegressor(n_estimators=10, tree_method="exact", base_score=0.0,
                                 max_depth=4, gamma=0.5, **params).fit(X, y)
    ours = WhiBoEnsembleRegressor.from_preset(
        "xgboost", n_estimators=10, init=0.0,
        base_params={"max_depth": 4, "critical_gain": 0.5, "reg_lambda": 3.0,
                     "reg_alpha": 0.5, "min_weight_leaf": 5}).fit(X, y)
    assert np.abs(reference.predict(X) - ours.predict(X)).max() < 1e-5


# ---------------------------------------------------------------------------
# Losses and steps
# ---------------------------------------------------------------------------


def test_weighted_percentile():
    v = np.array([3.0, 1.0, 2.0, 4.0])
    assert weighted_percentile(v, np.ones(4), 50) == 2.0  # inverted CDF: the lower middle
    assert weighted_percentile(v, None, 50) == 2.5  # np.percentile
    assert weighted_percentile(v, np.array([1.0, 1.0, 1.0, 5.0]), 50) == 4.0
    assert weighted_percentile(v, np.array([0.0, 1.0, 1.0, 1.0]), 0) == 1.0


@pytest.mark.parametrize("step", ["gradient", "treeboost", "newton"])
@pytest.mark.parametrize("loss", ["squared_error", "huber", "poisson", "absolute_error",
                                  "quantile"])
def test_steps_and_losses_reduce_the_training_loss(data, step, loss):
    X, y, _ = data
    if loss == "poisson":
        y = np.exp(y / 3)
    reg = WhiBoEnsembleRegressor(reweighting=step, loss=loss, sampling="none",
                                 n_estimators=20, learning_rate=0.2, random_state=0)
    if step == "newton" and loss in ("absolute_error", "quantile"):
        with pytest.raises(ValueError, match="second derivative"):
            reg.fit(X, y)
        return
    reg.fit(X, y)
    assert reg.train_score_[-1] < reg.train_score_[0]
    if loss == "poisson":
        assert (reg.predict(X) > 0).all()


def test_quantile_loss_covers_the_quantile(data):
    X, y, _ = data
    for alpha in (0.1, 0.9):
        reg = _gbm(n_estimators=60, loss="quantile", alpha=alpha).fit(X, y)
        assert abs(np.mean(y <= reg.predict(X)) - alpha) < 0.08


def test_newton_and_treeboost_coincide_for_squared_error(data):
    X, y, w = data
    a = WhiBoEnsembleRegressor(reweighting="newton", sampling="none", n_estimators=15,
                               learning_rate=0.3, random_state=0).fit(X, y, sample_weight=w)
    b = WhiBoEnsembleRegressor(reweighting="treeboost", sampling="none", n_estimators=15,
                               learning_rate=0.3, random_state=0).fit(X, y, sample_weight=w)
    assert np.allclose(a.predict(X), b.predict(X))


def test_init_options(data):
    X, y, _ = data
    zero = WhiBoEnsembleRegressor(reweighting="gradient", init="zero", n_estimators=1).fit(X, y)
    assert zero.init_ == 0.0
    fixed = WhiBoEnsembleRegressor(reweighting="gradient", init=2.5, n_estimators=1).fit(X, y)
    assert fixed.init_ == 2.5
    median = WhiBoEnsembleRegressor(reweighting="gradient", loss="absolute_error",
                                    n_estimators=1).fit(X, y)
    assert median.init_ == pytest.approx(np.median(y))


# ---------------------------------------------------------------------------
# Sampling, feature sampling, early stopping, staged predictions
# ---------------------------------------------------------------------------


def test_stochastic_gbm_is_reproducible(data):
    X, y, _ = data
    a = WhiBoEnsembleRegressor.from_preset("stochastic_gbm", n_estimators=20,
                                           random_state=3).fit(X, y)
    b = WhiBoEnsembleRegressor.from_preset("stochastic_gbm", n_estimators=20,
                                           random_state=3).fit(X, y)
    c = WhiBoEnsembleRegressor.from_preset("stochastic_gbm", n_estimators=20,
                                           random_state=4).fit(X, y)
    assert np.array_equal(a.predict(X), b.predict(X))
    assert not np.array_equal(a.predict(X), c.predict(X))


@pytest.mark.parametrize("feature_sampling", ["random_subspace", "rotation"])
def test_boosting_with_feature_sampling(data, feature_sampling):
    X, y, _ = data
    reg = _gbm(n_estimators=20, feature_sampling=feature_sampling, max_features=0.6).fit(X, y)
    assert reg.score(X, y) > 0.3
    if feature_sampling == "random_subspace":
        assert all(len(f.columns) == 3 for f in reg.estimators_features_)


def test_early_stopping(data):
    X, y, _ = data
    reg = _gbm(n_estimators=500, learning_rate=0.3, n_iter_no_change=5).fit(X, y)
    assert reg.n_estimators_ < 500
    assert len(reg.validation_score_) == reg.n_estimators_
    assert len(reg.train_score_) == reg.n_estimators_


def test_staged_predict(data):
    X, y, _ = data
    reg = _gbm(n_estimators=12).fit(X, y)
    stages = list(reg.staged_predict(X))
    assert len(stages) == 12
    assert np.allclose(stages[-1], reg.predict(X))
    bagging = WhiBoEnsembleRegressor(n_estimators=3, random_state=0).fit(X, y)
    with pytest.raises(AttributeError):
        next(bagging.staged_predict(X))


# ---------------------------------------------------------------------------
# Independent members
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("preset", ["bagging", "random_forest", "random_subspace",
                                    "rotation_forest"])
def test_independent_presets(data, preset):
    X, y, _ = data
    reg = WhiBoEnsembleRegressor.from_preset(preset, n_estimators=8, random_state=0).fit(X, y)
    assert reg.n_estimators_ == 8
    assert reg.score(X, y) > 0.3
    assert not hasattr(reg, "init_")


def test_bagging_oob_and_median(data):
    X, y, _ = data
    reg = WhiBoEnsembleRegressor(n_estimators=15, random_state=0).fit(X, y)
    assert -1 < reg.oob_score_ < 1
    med = WhiBoEnsembleRegressor(n_estimators=15, combination="median", random_state=0).fit(X, y)
    preds = np.array([e.predict(X) for e in med.estimators_])
    assert np.allclose(med.predict(X), np.median(preds, axis=0))


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("kw", [
    {"reweighting": "gradient", "combination": "average"},
    {"reweighting": None, "combination": "additive"},
    {"reweighting": "adaboost"},
    {"loss": "hinge", "reweighting": "gradient"},
    {"alpha": 1.0, "reweighting": "gradient"},
    {"init": "mean", "reweighting": "gradient"},
    {"learning_rate": 0},
    {"n_iter_no_change": 0, "reweighting": "gradient"},
    {"validation_fraction": 1.0, "reweighting": "gradient"},
    {"sampling": "balanced_bootstrap"},
    {"base_estimator": DecisionTreeClassifier()},
    {"base_estimator": LinearRegression(), "reweighting": "treeboost"},
])
def test_parameters_are_validated(data, kw):
    X, y, _ = data
    with pytest.raises(ValueError):
        WhiBoEnsembleRegressor(n_estimators=2, **kw).fit(X, y)


def test_gradient_step_with_any_regressor(data):
    X, y, _ = data
    reg = WhiBoEnsembleRegressor(base_estimator=LinearRegression(), reweighting="gradient",
                                 n_estimators=3, sampling="none").fit(X, y)
    assert reg.score(X, y) > 0


def test_poisson_target_is_checked(data):
    X, y, _ = data
    with pytest.raises(ValueError, match="non-negative"):
        WhiBoEnsembleRegressor(reweighting="newton", loss="poisson", n_estimators=2).fit(X, y)


# ---------------------------------------------------------------------------
# Catalogue and search
# ---------------------------------------------------------------------------


def test_catalogue_and_search(data):
    from pywhibo import search_space_from_catalogue

    genes = {g.name: g for g in search_space_from_catalogue(WhiBoEnsembleRegressor())}
    step = genes["reweighting"]
    assert step.alleles[0] is None and "newton" in step.alleles
    assert "loss" in step.conditional[step.alleles.index("treeboost")]
    assert "combination" not in genes and "loss" not in genes
    assert "newton" in describe(WhiBoEnsembleRegressor.from_preset("xgboost"))
    X, y, _ = data
    search = ComponentSearchCV(WhiBoEnsembleRegressor(n_estimators=5,
                                                      base_estimator=WhiBoTreeRegressor(
                                                          max_depth=3)),
                               strategy="random", n_iter=6, cv=3, random_state=0).fit(X, y)
    assert np.isfinite(search.best_score_)


# ---------------------------------------------------------------------------
# scikit-learn conformance
# ---------------------------------------------------------------------------


@parametrize_with_checks([
    WhiBoEnsembleRegressor(n_estimators=3, random_state=0),
    WhiBoEnsembleRegressor.from_preset("gbm", n_estimators=5, random_state=0),
    WhiBoEnsembleRegressor.from_preset("xgboost", n_estimators=3),
    WhiBoEnsembleRegressor.from_preset("stochastic_gbm", n_estimators=5, random_state=0),
], expected_failed_checks=lambda est: {
    "check_sample_weight_equivalence_on_dense_data":
        "sampling draws cases, so weighting a case is not the same as repeating it"}
    if est.sampling != "none" else {})
def test_sklearn_compatible(estimator, check):
    check(estimator)
