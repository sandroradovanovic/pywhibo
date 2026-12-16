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
restrict it.

An estimator can tie sub-problems together in its space. In the ensembles,
the gradient boosting steps (``gradient``, ``treeboost``, ``newton``) are
alleles of *reweight instances* that carry ``learning_rate`` and ``loss``; the
classifier's combination and ensemble pruning are nested under the other
reweighting alleles, because a boosted sum is always additive and never
pruned. A search therefore chooses between bagging, AdaBoost and gradient
boosting and only builds valid ensembles:

.. code-block:: python

   from pywhibo import ComponentSearchCV, WhiBoEnsembleRegressor

   search = ComponentSearchCV(WhiBoEnsembleRegressor(n_estimators=50, random_state=0),
                              scoring="r2", random_state=0).fit(X, y)

Which search to use
-------------------

Three classes search the same space with the same fitness (cross-validated
score, or a clustering score), fitness cache and re-drawn folds. They differ in
which algorithms they evaluate and on how much data.

.. list-table::
   :header-rows: 1
   :widths: 30 70

   * - Class
     - Method
   * - :class:`~pywhibo.ComponentSearchCV`
     - ``strategy="evolutionary"`` (default): the genetic algorithm of
       Jovanovic et al. (2014). ``"exhaustive"``: every combination of
       components. ``"random"``: ``n_iter`` distinct random algorithms
       (Bergstra & Bengio, 2012), a baseline that is hard to beat when only a
       few sub-problems matter.
   * - :class:`~pywhibo.BayesianComponentSearchCV`
     - Bayesian optimization in the style of SMAC: a model of the fitness
       proposes every next algorithm, which is evaluated with the full fitness
       (or a fixed schedule of surrogates).
   * - :class:`~pywhibo.MultiFidelityComponentSearchCV`
     - Successive halving, Hyperband and BOHB: many algorithms are scored on
       small samples of the data and only the best move on to larger samples.

``ComponentSearchCV(strategy="random")`` evaluates its ``n_iter`` algorithms
(default ``population_size * n_generations``) in batches of
``population_size``, all on the same folds so that their scores are
comparable; ``"exhaustive"`` does the same with every combination.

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

Multi-fidelity search: halving, Hyperband and BOHB
--------------------------------------------------

:class:`~pywhibo.MultiFidelityComponentSearchCV` spends most of its budget on
samples of the data. Its ``method`` is one of:

``"halving"``
   Successive halving (Jamieson & Talwalkar, 2016). ``n_iter`` random
   algorithms are scored on a sample of ``min_resource`` of the data (default
   ``eta ** -3``); the best ``1/eta`` move on to a sample ``eta`` times larger,
   until the survivors are scored on the full data.

``"hyperband"`` (default)
   Hyperband (Li et al., 2018). Successive halving assumes that the ranking on
   a small sample predicts the ranking on the full data; Hyperband hedges by
   running brackets that start at every sample size, from ``min_resource``
   (many algorithms) to the full data (few algorithms, no halving). The
   brackets repeat until ``n_iter`` algorithms have been sampled.

``"bohb"``
   Hyperband whose brackets are filled by a model of the fitness instead of at
   random, after BOHB (Falkner, Klein & Hutter, 2018). The original uses a
   tree-structured Parzen estimator; here the ``model`` of
   :class:`~pywhibo.BayesianComponentSearchCV` (a random forest by default) and
   its acquisition function are used. The model learns from the largest sample
   on which at least ``n_initial_points`` algorithms have been scored, and a
   fraction ``random_fraction`` (default 1/3) of every bracket stays random so
   that the model cannot lock the search into one region.

BOHB and :class:`~pywhibo.BayesianComponentSearchCV` are both Bayesian
optimization, but they spend the budget differently: the latter evaluates
every proposed algorithm with the full fitness, while BOHB proposes many
algorithms and lets successive halving discard most of them on small samples.
BOHB pays off when the data are large and the ranking on a sample is
informative; with small data, :class:`~pywhibo.BayesianComponentSearchCV` is
the better choice.

.. code-block:: python

   from pywhibo import MultiFidelityComponentSearchCV, WhiBoTreeClassifier

   # screen 600 algorithms, most of them on 1/27 of the data
   MultiFidelityComponentSearchCV(WhiBoTreeClassifier(), method="halving",
                                  n_iter=600, eta=3, random_state=0).fit(X, y)

   # BOHB
   MultiFidelityComponentSearchCV(WhiBoTreeClassifier(), method="bohb",
                                  n_iter=300, random_state=0).fit(X, y)

``n_iter`` counts the sampled algorithms, most of which are only scored on a
sample. ``history_`` records every round with its ``phase`` (the method),
``bracket``, ``resource`` and ``level`` (``"r=<fraction>"`` or ``"full"``).
The best algorithm is chosen among those scored on the full data; scores on
samples only decide which algorithms move on. With re-drawn folds, the best
three are evaluated once more at the end (``final_evaluation="auto"``).
Samples are never smaller than the number of folds times the number of
classes.

Options shared by all searches
------------------------------

The following options work in all three classes.

**Racing** (``racing="friedman"`` or ``"t-test"``). Instead of running the full
cross-validation of every algorithm, the algorithms of a generation (step,
round) are cross-validated fold by fold, as in F-Race (Birattari et al.,
2002). After ``racing_min_folds`` folds (default 3), every algorithm that is
significantly worse than the best one at level ``racing_alpha`` (default 0.05)
is dropped, and its fitness is its mean over the folds it ran.

* ``"friedman"`` treats the folds as blocks. It runs the Friedman test (with
  ties) and, if it rejects, Conover's (1999) pairwise comparisons of rank sums
  against the best algorithm. With two algorithms it uses the Wilcoxon
  signed-rank test.
* ``"t-test"`` runs paired t-tests of each algorithm against the best.

Algorithms already evaluated on the same folds (the cached ones, and the best
algorithm so far) take part in the tests without being run again. Most poor
algorithms stop after a few folds; ``n_fold_fits_`` counts the fits, and the
``n_folds`` column of ``evaluations_`` shows how far each algorithm got.
Racing applies only to supervised estimators.

**Ensemble of the best algorithms** (``ensemble_size=k``). After the search,
greedy forward selection with replacement (Caruana et al., 2004) combines the
20 best algorithms. In each of ``k`` steps it adds the algorithm that most
improves the cross-validated score of the averaged out-of-fold predictions
(class probabilities for classifiers). An algorithm can be selected several
times, which gives it a larger weight. ``ensemble_`` is the refitted ensemble,
used by ``predict``, ``predict_proba`` and ``score``.
``ensemble_members_``, ``ensemble_weights_`` and ``ensemble_score_`` describe
it. The best single algorithm remains available as ``best_estimator_``. This
option is for supervised estimators only.

**Time budget and callbacks.** ``max_time`` (seconds) stops the search after
the generation (step, round) in which the time runs out. ``callbacks`` are
called as ``callback(search, entry)`` after every generation, with ``entry``
the new record of ``history_``, which includes ``best_so_far`` and
``n_evaluations``. A callback that returns ``True`` stops the search.
:class:`~pywhibo.EarlyStopping` stops after ``patience`` evaluations without
an improvement of more than ``min_delta``. ``stop_reason_`` tells why a search
stopped early (``"max_time"`` or ``"callback"``). The final re-evaluation and
the ensemble are still computed.

Genetic algorithm options
~~~~~~~~~~~~~~~~~~~~~~~~~

**Tournament selection** (``selection="tournament"``,
``tournament_size=3``). The genetic algorithm normally selects parents in
proportion to their fitness (roulette wheel). When the scores are close to each
other, as they usually are among reasonable algorithms, this hardly favours the
better ones. A tournament picks ``tournament_size`` random individuals and keeps
the best; it depends only on the ranking.

**Model-guided evolution** (``offspring_factor=f``). Every generation creates
``f`` times more children than it needs, by the usual selection, crossover and
mutation. A random-forest model of the fitness then keeps those with the
highest expected improvement, and only they are evaluated. The search remains
the genetic algorithm of Jovanovic et al. (2014), but fewer evaluations are
spent on children the model already expects to be poor.

.. code-block:: python

   from pywhibo import ComponentSearchCV, EarlyStopping, WhiBoTreeClassifier

   search = ComponentSearchCV(
       WhiBoTreeClassifier(), selection="tournament", offspring_factor=4,
       racing="friedman", ensemble_size=20, max_time=600,
       callbacks=[EarlyStopping(patience=100)], random_state=0,
   ).fit(X, y)

References
----------

* Bergstra, J., Bengio, Y. (2012). Random search for hyper-parameter
  optimization. *Journal of Machine Learning Research* 13:281-305.
* Birattari, M., Stuetzle, T., Paquete, L., Varrentrapp, K. (2002). A racing
  algorithm for configuring metaheuristics. *Proceedings of GECCO 2002*,
  pp. 11-18.
* Caruana, R., Niculescu-Mizil, A., Crew, G., Ksikes, A. (2004). Ensemble
  selection from libraries of models. *Proceedings of ICML 2004*.
* Conover, W. J. (1999). *Practical Nonparametric Statistics* (3rd ed.).
  Wiley.
* Falkner, S., Klein, A., Hutter, F. (2018). BOHB: robust and efficient
  hyperparameter optimization at scale. *Proceedings of ICML 2018*, PMLR
  80:1437-1446.
* Hutter, F., Hoos, H. H., Leyton-Brown, K. (2011). Sequential model-based
  optimization for general algorithm configuration. *Learning and Intelligent
  Optimization (LION 5)*, LNCS 6683:507-523.
* Jamieson, K., Talwalkar, A. (2016). Non-stochastic best arm identification
  and hyperparameter optimization. *AISTATS*, PMLR 51:240-248.
* Jovanovic, M., Delibasic, B., Vukicevic, M., Suknovic, M., Martic, M.
  (2014). Evolutionary approach for automated component-based decision tree
  algorithm design. *Intelligent Data Analysis* 18(1):63-77.
* Li, L., Jamieson, K., DeSalvo, G., Rostamizadeh, A., Talwalkar, A. (2018).
  Hyperband: a novel bandit-based approach to hyperparameter optimization.
  *Journal of Machine Learning Research* 18(185):1-52.
* Snoek, J., Larochelle, H., Adams, R. P. (2012). Practical Bayesian
  optimization of machine learning algorithms. *NeurIPS 2012*.
