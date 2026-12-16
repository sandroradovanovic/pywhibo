"""WhiBo generic ensembles built from reusable components."""

from ._components import (
    COMBINATION,
    ENSEMBLE_PRUNING,
    FEATURE_SAMPLING,
    REWEIGHTING,
    SAMPLING,
    FeatureMap,
)
from ._ensemble import (
    ENSEMBLE_PRESETS,
    WhiBoEnsembleClassifier,
    ensemble_component_grid,
)
from ._gradient import LOSS_REG, REWEIGHTING_REG, GradientStep
from ._regressor import REGRESSION_PRESETS, WhiBoEnsembleRegressor

__all__ = [
    "COMBINATION",
    "ENSEMBLE_PRESETS",
    "ENSEMBLE_PRUNING",
    "FEATURE_SAMPLING",
    "LOSS_REG",
    "REGRESSION_PRESETS",
    "REWEIGHTING",
    "REWEIGHTING_REG",
    "SAMPLING",
    "FeatureMap",
    "GradientStep",
    "WhiBoEnsembleClassifier",
    "WhiBoEnsembleRegressor",
    "ensemble_component_grid",
]
