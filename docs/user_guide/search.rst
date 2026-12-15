Automatic algorithm design
==========================

:class:`~pywhibo.ComponentSearchCV` searches the component space of any WhiBo
estimator with the genetic algorithm of Jovanovic et al. (2014): one gene per
sub-problem, whose allele is a component together with its own parameters.
Uniform crossover, component or parameter mutation, roulette selection with
elitism, a fitness cache, an optional surrogate phase on a sample of the data
and cross-validation folds re-drawn each generation keep the search affordable.

.. code-block:: python

   from pywhibo import ComponentSearchCV, WhiBoTreeClassifier

   search = ComponentSearchCV(WhiBoTreeClassifier(), population_size=15,
                              n_generations=30, surrogate_generations=0.3,
                              random_state=0).fit(X, y)
   search.best_params_, search.best_score_
   print(search.describe())

By default the search space comes from the catalogue
(:func:`~pywhibo.search_space_from_catalogue`); pass ``search_space`` to
restrict it, or ``strategy="exhaustive"`` to evaluate every combination.

Surrogate fitness
-----------------

The fitness of an algorithm is its cross-validated score (``cv=10`` by
default), which dominates the cost of the search. A *surrogate* is a cheaper
approximation of it, described by :class:`~pywhibo.FitnessSurrogate`:

* ``sample_size`` evaluates on a random (stratified) sample of the data,
  given as a fraction or a number of samples;
* ``cv`` uses fewer folds than the full fitness;
* ``test_size`` uses a single hold-out split instead of cross-validation.

``surrogate_generations`` is the fraction of the first generations evaluated
with the surrogate; the rest use the full fitness. A list of surrogates with
one fraction each is a schedule of growing fidelity:

.. code-block:: python

   from pywhibo import ComponentSearchCV, FitnessSurrogate, WhiBoTreeClassifier

   # 30 % of the data with 3 folds in the first half of the search
   search = ComponentSearchCV(
       WhiBoTreeClassifier(), surrogate=FitnessSurrogate(sample_size=0.3, cv=3),
       surrogate_generations=0.5, random_state=0).fit(X, y)

   # hold-out on half of the data, then 3 folds on all data, then full 10-fold CV
   search = ComponentSearchCV(
       WhiBoTreeClassifier(),
       surrogate=[FitnessSurrogate(sample_size=0.5, test_size=0.3), FitnessSurrogate(cv=3)],
       surrogate_generations=[0.35, 0.35], random_state=0).fit(X, y)

Without ``surrogate``, ``surrogate_size`` gives the earlier sample-only
surrogate. When the last generation is evaluated with a surrogate (e.g.
``surrogate_generations=1.0``), the best ``final_evaluation`` algorithms are
evaluated with the full fitness at the end and the winner is chosen among
them. With ``strategy="exhaustive"``, a surrogate screens every combination
and ``final_evaluation`` re-checks the best ones.

``search.evaluations_`` logs the ``level`` (``"full"`` or the surrogate
label), ``n_samples``, ``n_folds`` and ``time`` of every evaluation, and
``search.evaluation_time_`` sums the time per level, so the saving and the
agreement of a surrogate with the full fitness can be checked.

The fitness function itself is :class:`~pywhibo.FitnessEvaluator`, which
other search methods can reuse: it draws the data and folds of each step,
caches values and keeps the log.
