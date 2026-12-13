Custom components
=================

Every component parameter accepts a callable with the signature of its
sub-problem, documented in the module docstring of each family's
``_components`` module. For example, a split evaluation receives the parent
class counts ``(n_classes,)`` and the candidate children counts
``(n_candidates, n_branches, n_classes)`` and returns one score per candidate:

.. code-block:: python

   import numpy as np
   from pywhibo import WhiBoTreeClassifier

   def balanced_error(parent, children):
       rates = children / np.maximum(children.sum(axis=-2, keepdims=True), 1)
       return rates.max(axis=-1).sum(axis=-1)

   WhiBoTreeClassifier(split_evaluation=balanced_error).fit(X, y)

Custom components work with :class:`~pywhibo.ComponentSearchCV` when passed in
an explicit ``search_space``.
