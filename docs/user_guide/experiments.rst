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
