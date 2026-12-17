"""pywhibo: white-box, component-based machine learning for scikit-learn.

A Python port and extension of the WhiBo framework (Faculty of
Organizational Sciences, University of Belgrade): algorithms are assembled
from reusable components, one per sub-problem, so known algorithms can be
reproduced and new ones built by swapping a single component.

Families: decision trees (classification and regression), clustering,
separate-and-conquer rule induction, ensembles, nearest neighbours and
Bayesian network classifiers. :mod:`pywhibo.catalogue` describes every
component, :class:`ComponentSearchCV` searches the component space and
:mod:`pywhibo.experiments` reproduces the component experiments of the
WhiBo papers. :mod:`pywhibo.plot` draws fitted models, clusterings, searches
and experiments (with matplotlib, an optional dependency).
"""

from .bayes import WhiBoBayesClassifier, bayes_component_grid
from . import catalogue  # a module that is also callable: pywhibo.catalogue('tree')
from . import plot  # matplotlib is imported only when a plot function is called
from .catalogue import catalogue_frame, describe
from .cluster import (
    WhiBoClusterExplainer,
    WhiBoClustering,
    WhiBoConsensusClustering,
    WhiBoDensityClustering,
    WhiBoHierarchicalClustering,
    cluster_component_grid,
)
from .ensemble import WhiBoEnsembleClassifier, WhiBoEnsembleRegressor, ensemble_component_grid
from .experiments import (
    compare_two,
    extract_component_rules,
    five_by_two_cv_f_test,
    fold_scores,
    preset_algorithms,
    run_component_experiment,
)
from .neighbors import WhiBoKNNClassifier, WhiBoKNNRegressor, neighbors_component_grid
from .rules import WhiBoRuleClassifier, rule_component_grid
from .search import (
    BayesianComponentSearchCV,
    ComponentSearchCV,
    EarlyStopping,
    FitnessEvaluator,
    FitnessSurrogate,
    MultiFidelityComponentSearchCV,
    search_space_from_catalogue,
)
from .tree import WhiBoTreeClassifier, WhiBoTreeRegressor, tree_component_grid

__version__ = "0.8.0"

__all__ = [
    "WhiBoTreeClassifier",
    "WhiBoTreeRegressor",
    "WhiBoClustering",
    "WhiBoHierarchicalClustering",
    "WhiBoDensityClustering",
    "WhiBoConsensusClustering",
    "WhiBoClusterExplainer",
    "WhiBoRuleClassifier",
    "WhiBoEnsembleClassifier",
    "WhiBoEnsembleRegressor",
    "WhiBoKNNClassifier",
    "WhiBoKNNRegressor",
    "WhiBoBayesClassifier",
    "tree_component_grid",
    "cluster_component_grid",
    "rule_component_grid",
    "ensemble_component_grid",
    "neighbors_component_grid",
    "bayes_component_grid",
    "BayesianComponentSearchCV",
    "ComponentSearchCV",
    "EarlyStopping",
    "FitnessEvaluator",
    "FitnessSurrogate",
    "MultiFidelityComponentSearchCV",
    "search_space_from_catalogue",
    "catalogue",
    "plot",
    "catalogue_frame",
    "describe",
    "compare_two",
    "extract_component_rules",
    "five_by_two_cv_f_test",
    "fold_scores",
    "preset_algorithms",
    "run_component_experiment",
    "__version__",
]
