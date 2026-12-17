"""Plots of fitted WhiBo estimators, searches and component experiments.

Every function draws on a matplotlib ``Axes`` (``ax``, or a new figure when
omitted) and returns it. matplotlib is an optional dependency
(``pip install "pywhibo[plot]"``); it is imported when a function is called,
not when this module is imported.

Models
    :func:`plot_tree`, :func:`plot_decision_boundary`
Clustering
    :func:`plot_clusters`, :func:`plot_dendrogram`, :func:`plot_condensed_tree`,
    :func:`plot_coassociation`, :func:`plot_feature_weights`,
    :func:`plot_evaluation_history`
Cluster profiles
    :func:`plot_cluster_lines`, :func:`plot_cluster_radar`,
    :func:`plot_cluster_heatmap`, :func:`cluster_profiles`
Bayesian network classifiers
    :func:`plot_bayes_network`
Search and experiments
    :func:`plot_search_history`, :func:`plot_component_frequencies`,
    :func:`plot_points`, :func:`plot_critical_difference`
"""

from ._bayes import plot_bayes_network
from ._cluster import (
    plot_clusters,
    plot_coassociation,
    plot_condensed_tree,
    plot_dendrogram,
    plot_evaluation_history,
    plot_feature_weights,
)
from ._experiments import (
    nemenyi_critical_difference,
    plot_critical_difference,
    plot_points,
)
from ._profiles import (
    cluster_profiles,
    plot_cluster_heatmap,
    plot_cluster_lines,
    plot_cluster_radar,
)
from ._search import plot_component_frequencies, plot_search_history
from ._tree import plot_decision_boundary, plot_tree

__all__ = [
    "cluster_profiles",
    "nemenyi_critical_difference",
    "plot_bayes_network",
    "plot_cluster_heatmap",
    "plot_cluster_lines",
    "plot_cluster_radar",
    "plot_clusters",
    "plot_coassociation",
    "plot_component_frequencies",
    "plot_condensed_tree",
    "plot_critical_difference",
    "plot_decision_boundary",
    "plot_dendrogram",
    "plot_evaluation_history",
    "plot_feature_weights",
    "plot_points",
    "plot_search_history",
    "plot_tree",
]
