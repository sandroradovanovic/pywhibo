Concepts
========

Sub-problems and reusable components
------------------------------------

A WhiBo algorithm family is described by a *generic algorithm*: a fixed
sequence of sub-problems, such as "evaluate split" or "prune tree" for decision
trees. Each sub-problem is solved by one *reusable component*, chosen through an
estimator parameter:

.. code-block:: python

   WhiBoTreeClassifier(
       categorical_split="multiway",       # create split (categorical)
       split_evaluation="gain_ratio",      # evaluate split
       pruning="error_based",              # prune tree
   )                                       # = C4.5

Components are registered in *registries*, one per sub-problem. Each component
is catalogued with a description, the algorithm it comes from, a reference and
the search range of the parameters that only matter when it is selected. The
optional sub-problems accept ``None`` (the "!" of the WhiBo papers).

Every component parameter also accepts a callable with the component's
signature, so new components plug in without changing the library (see
:doc:`user_guide/custom_components`).

The catalogue
-------------

.. code-block:: python

   from pywhibo import catalogue, catalogue_frame, describe

   catalogue("tree", sub_problem="evaluate split")   # ComponentInfo entries
   catalogue_frame("cluster")                         # as a pandas DataFrame
   print(describe(WhiBoTreeClassifier.from_preset("c45"), format="markdown"))

Families
--------

=============================================  ==========================================
Estimator                                       Family (catalogue name)
=============================================  ==========================================
:class:`~pywhibo.WhiBoTreeClassifier`           ``tree``
:class:`~pywhibo.WhiBoTreeRegressor`            ``tree_regression``
:class:`~pywhibo.WhiBoClustering`               ``cluster``
:class:`~pywhibo.WhiBoHierarchicalClustering`   ``hierarchical``
:class:`~pywhibo.WhiBoDensityClustering`        ``density``
:class:`~pywhibo.WhiBoConsensusClustering`      ``consensus``
:class:`~pywhibo.WhiBoClusterExplainer`         ``explanation``
:class:`~pywhibo.WhiBoRuleClassifier`           ``rules``
:class:`~pywhibo.WhiBoEnsembleClassifier`       ``ensemble``
:class:`~pywhibo.WhiBoEnsembleRegressor`        ``ensemble_regression``
:class:`~pywhibo.WhiBoKNNClassifier`            ``neighbors``
:class:`~pywhibo.WhiBoKNNRegressor`             ``neighbors``
:class:`~pywhibo.WhiBoBayesClassifier`          ``bayes``
=============================================  ==========================================

Because the estimators follow the scikit-learn API, the component space can be
searched with :class:`~sklearn.model_selection.GridSearchCV` (each family has a
``*_component_grid()`` helper) or with the evolutionary
:class:`~pywhibo.ComponentSearchCV`.
