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

Bayesian optimization
---------------------

:class:`~pywhibo.BayesianComponentSearchCV` is an alternative to the genetic
algorithm over the same search space. It is a sequential model-based
optimization in the style of SMAC (Hutter et al. 2011):

1. an initial design of ``n_initial_points`` random algorithms, in which every
   component of a sub-problem appears about equally often, is evaluated;
2. a regression model of the fitness is fitted on the evaluated algorithms.
   The default ``model="random_forest"`` works on a numeric encoding of the
   chromosome (one indicator per component, one column per conditional
   parameter, ``-1`` when its component is not selected) and takes its
   uncertainty from the spread of the trees; ``"extra_trees"``,
   ``"gaussian_process"`` or any scikit-learn regressor can be used instead;
3. the next algorithm maximizes the acquisition function (``"ei"`` expected
   improvement by default, or ``"pi"``, ``"ucb"``) among ``n_candidates``
   random algorithms and a local search over one-component (or one-parameter)
   changes of the best ones;
4. steps 2 and 3 repeat until ``n_iter`` algorithms have been evaluated.

.. code-block:: python

   from pywhibo import BayesianComponentSearchCV, WhiBoTreeClassifier

   search = BayesianComponentSearchCV(WhiBoTreeClassifier(), n_iter=60,
                                      n_initial_points=10, random_state=0).fit(X, y)
   search.best_params_, search.best_score_

Run times of component combinations differ by orders of magnitude (a few
take minutes where most take a second). ``acquisition="ei_per_second"``
divides the expected improvement by the run time predicted by a second
model (Snoek et al. 2012), so slow algorithms are tried only when they look
clearly better.

The budget is counted in fitness evaluations, so ``n_iter=100`` is comparable
with a genetic algorithm of 10 individuals over 10 generations. With
``batch_size > 1`` several algorithms are proposed per step (the "constant
liar" heuristic) and evaluated in parallel with ``n_jobs``.

Since the folds are re-drawn in every step (``resample_cv=True``), an algorithm
can win because of a lucky split. Bayesian optimization evaluates each
algorithm only once, so at the end the best ``final_evaluation`` algorithms
(``"auto"``: ``max(3, n_iter // 20)``) are evaluated once more with the full
fitness and the winner is chosen among them.

Surrogate fitness works as for the genetic algorithm, with
``surrogate_iterations`` (fractions of the budget) in place of
``surrogate_generations``. The model is fitted on one fitness level at a time;
each new stage starts by re-evaluating the best ``n_initial_points``
algorithms of the previous one.

``search.history_`` lists every step with its ``phase`` (``"initial"``,
``"model"``, ``"warm_start"``), the evaluated algorithms, their fitness and
acquisition values and the best fitness so far.
