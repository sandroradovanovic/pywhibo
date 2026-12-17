pywhibo
=======

White-box, component-based machine learning for scikit-learn: a Python port and
extension of the `WhiBo <https://whibo.fon.bg.ac.rs>`_ framework (Faculty of
Organizational Sciences, University of Belgrade).

In WhiBo an algorithm is not a black box. It is an assembly of *reusable
components*, one per sub-problem. Classic algorithms (ID3, C4.5, CART, CHAID,
k-means, X-means, Gaussian mixtures, spectral clustering, Ward, DBSCAN,
HDBSCAN, CN2, RIPPER, Random Forest, XGBoost, LightGBM, CatBoost, TAN, ...) are
particular choices of components, and a new algorithm is one parameter away. Every estimator is a
regular scikit-learn estimator.

.. code-block:: python

   from pywhibo import WhiBoTreeClassifier, describe

   clf = WhiBoTreeClassifier(split_evaluation="hellinger", missing_values="c45",
                             pruning="error_based").fit(X, y)
   print(describe(clf))
   print(clf.export_text())

.. toctree::
   :maxdepth: 2
   :caption: Getting started

   installation
   concepts

.. toctree::
   :maxdepth: 2
   :caption: User guide

   user_guide/trees
   user_guide/clustering
   user_guide/hierarchical
   user_guide/density
   user_guide/consensus
   user_guide/explainable_clustering
   user_guide/rules
   user_guide/ensembles
   user_guide/gradient_boosting
   user_guide/neighbors
   user_guide/bayes
   user_guide/search
   user_guide/experiments
   user_guide/visualization
   user_guide/custom_components

.. toctree::
   :maxdepth: 2
   :caption: Reference

   auto_examples/index
   api
   references
