"""WhiBo generic representative-based clustering built from reusable components."""

from ._adaptive import CLUSTER_SHAPE, FEATURE_WEIGHTING
from ._clustering import WhiBoClustering, cluster_component_grid
from ._constraints import CONSTRAINTS
from ._density import BORDER, DENSITY, EXTRACTION, WhiBoDensityClustering
from ._hierarchical import CUT, LINKAGE, WhiBoHierarchicalClustering
from ._representation import REPRESENTATION
from ._components import (
    ASSIGNMENT,
    CATEGORICAL_DISTANCE,
    CLUSTER_SELECTION,
    DISTANCE,
    EMPTY_CLUSTER,
    EVALUATION,
    INITIALIZATION,
    MERGE,
    NORMALIZATION,
    REFINEMENT,
    SPLIT_DECISION,
    UPDATE,
)

__all__ = [
    "WhiBoClustering",
    "WhiBoHierarchicalClustering",
    "WhiBoDensityClustering",
    "cluster_component_grid",
    "NORMALIZATION",
    "INITIALIZATION",
    "DISTANCE",
    "CATEGORICAL_DISTANCE",
    "ASSIGNMENT",
    "UPDATE",
    "EMPTY_CLUSTER",
    "REFINEMENT",
    "CLUSTER_SELECTION",
    "SPLIT_DECISION",
    "MERGE",
    "EVALUATION",
    "FEATURE_WEIGHTING",
    "CLUSTER_SHAPE",
    "CONSTRAINTS",
    "REPRESENTATION",
    "LINKAGE",
    "CUT",
    "DENSITY",
    "EXTRACTION",
    "BORDER",
]
