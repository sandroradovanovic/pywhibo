Component experiments
=====================

:mod:`pywhibo.experiments` reproduces the experimental protocol of the WhiBo
papers.

* :func:`~pywhibo.five_by_two_cv_f_test` and :func:`~pywhibo.compare_two`: the
  combined 5x2cv F test of Alpaydin (1999).
* :func:`~pywhibo.run_component_experiment`: every algorithm of a grid on several
  datasets, on shared 5x2 folds, with win/draw/loss points (2/1/0) from the F test.
* :func:`~pywhibo.extract_component_rules`: a decision tree over the component
  choices that explains which components make algorithms good or bad (Table 7
  of Delibasic et al., 2011).

.. code-block:: python

   from pywhibo import run_component_experiment, extract_component_rules

   results = run_component_experiment({"iris": (X1, y1), "wine": (X2, y2)})
   results.to_frame()               # points and mean score per algorithm
   print(extract_component_rules(results).rules)

Comparing presets and named algorithms
--------------------------------------

``estimator`` can also be a dict of named algorithms, which are compared as
they are; ``param_grid`` is then applied to each of them (all combinations).
:func:`~pywhibo.preset_algorithms` builds such a dict from the presets of a
WhiBo estimator, so the known algorithms and new component combinations can
be compared with the same 5x2cv design, for example the boosting presets:

.. code-block:: python

   from pywhibo import WhiBoEnsembleRegressor, preset_algorithms

   algorithms = preset_algorithms(WhiBoEnsembleRegressor, ["bagging", "gbm", "xgboost"],
                                  n_estimators=100, random_state=0)
   algorithms["xgboost_rotation"] = WhiBoEnsembleRegressor.from_preset(
       "xgboost", feature_sampling="rotation", n_estimators=100, random_state=0)
   results = run_component_experiment(datasets, estimator=algorithms, scoring="r2")
   results.ranking()

The summary and the component rules describe each algorithm by its
parameters; a base estimator by its class and the parameters that differ from
its defaults (``base_estimator__criterion``, ``base_estimator__max_depth``, ...).
