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
