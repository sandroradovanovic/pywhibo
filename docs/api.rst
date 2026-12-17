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

Visualization
-------------

.. currentmodule:: pywhibo.plot

Needs matplotlib (``pip install "pywhibo[plot]"``); see :doc:`user_guide/visualization`.

.. autosummary::
   :toctree: generated/api
   :nosignatures:

   plot_tree
   plot_decision_boundary
   plot_clusters
   plot_dendrogram
   plot_condensed_tree
   plot_coassociation
   plot_feature_weights
   plot_evaluation_history
   plot_cluster_lines
   plot_cluster_radar
   plot_cluster_heatmap
   cluster_profiles
   plot_bayes_network
   plot_search_history
   plot_component_frequencies
   plot_points
   plot_critical_difference
   nemenyi_critical_difference
