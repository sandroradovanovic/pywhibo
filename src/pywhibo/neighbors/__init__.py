"""WhiBo generic nearest-neighbour algorithms built from reusable components."""

from ._components import (
    DISTANCE,
    FEATURE_WEIGHTING,
    NEIGHBOURHOOD,
    NORMALIZATION,
    PROTOTYPE_GENERATION,
    PROTOTYPE_SELECTION,
    VOTE_WEIGHTING,
    allknn_selection,
    cluster_centres_generation,
    cnn_selection,
    enn_selection,
    lvq1_generation,
    mutual_information_weights,
    relief_weights,
    renn_selection,
)
from ._neighbors import (
    NEIGHBORS_PRESETS,
    WhiBoKNNClassifier,
    WhiBoKNNRegressor,
    neighbors_component_grid,
)

__all__ = [
    "WhiBoKNNClassifier",
    "WhiBoKNNRegressor",
    "NEIGHBORS_PRESETS",
    "neighbors_component_grid",
    "NORMALIZATION",
    "DISTANCE",
    "NEIGHBOURHOOD",
    "VOTE_WEIGHTING",
    "PROTOTYPE_SELECTION",
    "PROTOTYPE_GENERATION",
    "FEATURE_WEIGHTING",
    "enn_selection",
    "renn_selection",
    "allknn_selection",
    "cnn_selection",
    "cluster_centres_generation",
    "lvq1_generation",
    "mutual_information_weights",
    "relief_weights",
]
