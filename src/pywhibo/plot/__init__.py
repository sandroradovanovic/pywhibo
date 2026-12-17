"""Plots of fitted WhiBo estimators, searches and component experiments.

Every function draws on a matplotlib ``Axes`` (``ax``, or a new figure when
omitted) and returns it. matplotlib is an optional dependency
(``pip install "pywhibo[plot]"``); it is imported when a function is called,
not when this module is imported.

Models
    :func:`plot_tree`, :func:`plot_decision_boundary`
"""

from ._tree import plot_decision_boundary, plot_tree

__all__ = [
    "plot_decision_boundary",
    "plot_tree",
]
