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
Bayesian network classifiers
    :func:`plot_bayes_network`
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
from ._tree import plot_decision_boundary, plot_tree

__all__ = [
    "plot_bayes_network",
    "plot_clusters",
    "plot_coassociation",
    "plot_condensed_tree",
    "plot_decision_boundary",
    "plot_dendrogram",
    "plot_evaluation_history",
    "plot_feature_weights",
    "plot_tree",
]
