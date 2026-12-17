API reference
=============

.. currentmodule:: pywhibo

Estimators
----------

.. autosummary::
   :toctree: generated/api
   :nosignatures:

   WhiBoTreeClassifier
   WhiBoTreeRegressor
   WhiBoClustering
   WhiBoHierarchicalClustering
   WhiBoDensityClustering
   WhiBoConsensusClustering
   WhiBoClusterExplainer
   WhiBoRuleClassifier
   WhiBoEnsembleClassifier
   WhiBoEnsembleRegressor
   WhiBoKNNClassifier
   WhiBoKNNRegressor
   WhiBoBayesClassifier

Component search
----------------

.. autosummary::
   :toctree: generated/api
   :nosignatures:

   ComponentSearchCV
   BayesianComponentSearchCV
   MultiFidelityComponentSearchCV
   EarlyStopping
   FitnessSurrogate
   FitnessEvaluator
   search_space_from_catalogue

Catalogue
---------

.. autosummary::
   :toctree: generated/api
   :nosignatures:

   catalogue
   catalogue_frame
   describe

Experiments
-----------

.. autosummary::
   :toctree: generated/api
   :nosignatures:

   five_by_two_cv_f_test
   compare_two
   fold_scores
   preset_algorithms
   run_component_experiment
   extract_component_rules

Component grids
---------------

.. autosummary::
   :toctree: generated/api
   :nosignatures:

   tree_component_grid
   cluster_component_grid
   rule_component_grid
   ensemble_component_grid
   neighbors_component_grid
   bayes_component_grid

Tree building blocks
--------------------

.. currentmodule:: pywhibo.tree

.. autosummary::
   :toctree: generated/api
   :nosignatures:

   TreeNode
   ObliqueProblem
