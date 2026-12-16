Ensembles
=========

:class:`~pywhibo.WhiBoEnsembleClassifier` combines many classifiers (the
*members*) into one. It decomposes ensemble learning into five sub-problems:
which training cases each member sees (**instance sampling**), which features it
sees (**feature sampling**), how case weights change between members
(**instance reweighting**, i.e. boosting), how member outputs become one
prediction (**combination**) and which members are kept (**ensemble pruning**).
Bagging, Random Forest, AdaBoost, the Random Subspace Method, Rotation Forest,
balanced bagging and gradient boosting (scikit-learn's and XGBoost's) are
particular choices, and every other combination is a valid ensemble too.

Members default to :class:`~pywhibo.WhiBoTreeClassifier`, so the ensemble and
its base algorithm can be designed together from components. Any scikit-learn
classifier can be used as well.

.. contents:: On this page
   :local:
   :depth: 2


Overview
--------

The generic algorithm
~~~~~~~~~~~~~~~~~~~~~

.. code-block:: text

   w = uniform case weights (or sample_weight)
   for m = 1 .. n_estimators:
       rows_m     = sample training cases               [sampling, max_samples]
       features_m = sample / transform features         [feature_sampling]
       member_m   = clone(base_estimator).fit(rows_m, features_m, w)
       if boosting:                                     [reweighting]
           alpha_m, w = update weights from member_m's errors
           stop early if member_m is perfect or no better than chance
   keep a subset of the members                         [ensemble_pruning]
   fit the combiner on the members' outputs             [combination]

   predict(x) = combine(member_1(x), ..., member_M(x); weights)

Without reweighting the members are independent and can be trained in parallel
(``n_jobs``, threads). With reweighting they are trained one after the other.

What every ensemble relies on is *diversity*: members that make different
errors. Sampling cases, sampling or rotating features and reweighting are three
ways to create it. The combination turns diverse members into a better
classifier, and pruning drops members that add little.

.. figure:: ../_static/figures/ensembles/decision_boundaries.png
   :alt: Decision boundaries of a single tree and four ensembles on two-moons data.
   :width: 100%

   Decision boundaries (black) and predicted probabilities (shading) on noisy
   two-moons data. Bagging smooths the jagged boundary of a single tree.
   Rotation forest produces oblique boundaries. AdaBoost with decision stumps
   builds a staircase from many one-split trees. The random subspace method
   fails here: with two features and ``max_features=0.5`` every member sees a
   single feature, which cannot separate the moons.

A minimal example
~~~~~~~~~~~~~~~~~

.. code-block:: python

   from sklearn.datasets import load_breast_cancer
   from sklearn.model_selection import train_test_split
   from pywhibo import WhiBoEnsembleClassifier, describe

   X, y = load_breast_cancer(return_X_y=True)
   X_train, X_test, y_train, y_test = train_test_split(X, y, random_state=0, stratify=y)

   clf = WhiBoEnsembleClassifier.from_preset("random_forest", n_estimators=100,
                                             random_state=0).fit(X_train, y_train)
   print(clf.score(X_test, y_test), clf.oob_score_)    # 0.951 0.965
   print(describe(clf))

Any combination of components, and any base estimator, is a parameter away:

.. code-block:: python

   from pywhibo import WhiBoTreeClassifier

   clf = WhiBoEnsembleClassifier(
       base_estimator=WhiBoTreeClassifier.from_preset("c45"),
       sampling="bootstrap", feature_sampling="rotation",
       combination="average_proba", random_state=0,
   ).fit(X_train, y_train)

The default estimator (no arguments) is bagging of 10 unpruned
:class:`~pywhibo.WhiBoTreeClassifier` trees (Gini, binary splits) with
bootstrap samples, no feature sampling, no boosting and
``combination="auto"`` (here: averaged probabilities).


Instance sampling (``sampling``)
--------------------------------

Instance sampling decides which training cases each member is trained on. The
size of the sample is ``max_samples`` (default 1.0): an int, or a fraction of
the training set (of the smallest class for ``balanced_bootstrap``).

``none``
   Every member sees the whole training set. Use it when diversity comes from
   elsewhere: boosting (the weights change), random subspaces or rotations.
   *Drawback*: with independent members and no feature sampling all members
   are identical (for deterministic base learners), so the ensemble is a single
   model repeated. No out-of-bag estimate.

``bootstrap`` (bagging; Breiman, 1996), default
   Draw ``max_samples`` cases *with replacement*. With ``max_samples=1.0`` a
   bootstrap sample contains on average

   .. math:: 1 - (1 - 1/n)^n \approx 1 - e^{-1} \approx 63.2\,\%

   of the distinct cases; the remaining 36.8 % are *out-of-bag* (OOB) and give a
   free validation set for each member. *Gains*: reduces the variance of
   unstable learners (unpruned trees, rule learners, neural networks) and
   rarely hurts; OOB estimates of accuracy (``oob_score_``) and of member
   accuracy. *Drawbacks*: little effect on stable learners (naive Bayes, k-NN,
   linear models); each member sees fewer distinct cases. Searched values of
   ``max_samples``: 0.5, 0.75, 1.0.

``subsample`` (subagging; Buhlmann & Yu, 2002)
   Draw ``max_samples`` cases *without replacement*. Set ``max_samples``
   explicitly (for example 0.632, the expected share of distinct cases in a
   bootstrap sample; searched over 0.5, 0.632, 0.8); with 1.0 every member sees
   all cases. *Gains*: similar to bagging, with no duplicated cases (some
   learners and ``sample_weight`` interpretations behave better without them),
   faster with small fractions, and OOB estimates. *Drawbacks*: one more
   parameter.

``balanced_bootstrap`` (balanced bagging / balanced random forest; Chen, Liaw & Breiman, 2004)
   Bootstrap the same number of cases from every class: ``max_samples`` times
   the size of the smallest class (with an int ``max_samples``, at most the size
   of the smallest class per class). *Gains*: every member is trained on
   balanced data, which raises recall of minority classes on imbalanced data
   without discarding majority cases from the ensemble as a whole.
   *Drawbacks*: each member sees few majority cases; overall accuracy on
   balanced test data can drop; probabilities are calibrated to balanced
   priors. Searched values: 0.5, 1.0.

.. list-table:: Instance sampling
   :header-rows: 1
   :widths: 22 18 20 40

   * - Component
     - Replacement
     - Out-of-bag cases
     - Typical use
   * - ``none``
     - -
     - no
     - boosting, random subspace, rotation
   * - ``bootstrap``
     - yes
     - yes
     - bagging, random forest
   * - ``subsample``
     - no
     - if ``max_samples < 1``
     - subagging, large data
   * - ``balanced_bootstrap``
     - yes, per class
     - yes
     - imbalanced classes

**How to choose**: ``bootstrap`` for unstable base learners, ``none`` for
boosting and feature-based ensembles, ``balanced_bootstrap`` for imbalanced
data, ``subsample`` with a small ``max_samples`` to speed up large data.


.. _ensembles-feature-sampling:

Feature sampling (``feature_sampling``)
---------------------------------------

Feature sampling decides which features (or which transformation of them) each
member sees. The member's view is stored in ``estimators_features_`` and applied
again at prediction time.

``None`` / ``"none"`` (default)
   Every member sees all features.

``random_subspace`` (Random Subspace Method; Ho, 1998)
   Each member is trained on a random subset of ``max_features`` features
   (default 0.5; an int, a fraction, ``"sqrt"`` or ``"log2"``; searched over 0.3,
   0.5, 0.7, ``"sqrt"``). *Gains*: strong diversity, faster members, and
   robustness when many features are redundant or noisy (for example
   high-dimensional data with few cases). *Drawbacks*: when only a few features
   matter, many members miss them all; when the class depends on an interaction
   between features, members that see only part of it are useless. With very
   few features the subsets are tiny (see the two-moons figure above: one
   feature per member).

``rotation`` (Rotation Forest; Rodriguez, Kuncheva & Alonso, 2006)
   The features are split at random into groups of ``rotation_group_size``
   (default 3; searched over 2, 3, 5). For each group, principal components are
   computed on a bootstrap of 75 % of the member's cases, and all components are
   kept. The member is trained on the rotated features

   .. math:: z = (x - \bar{x})\, R, \qquad R = \mathrm{blockdiag}(V_1, \ldots, V_G)

   *Gains*: oblique decision boundaries from axis-parallel trees, while keeping
   all the information (every component is kept); often more accurate than
   bagging and random forest with fewer members. *Drawbacks*: members are no
   longer interpretable in terms of the original features; PCA is sensitive to
   feature scales, so standardise features with very different ranges first.
   A simplification of the original: all classes are kept in the PCA sample
   (the original also draws a random subset of classes).

**How to choose**: ``None`` for bagging and boosting; ``random_subspace`` for
wide data with redundant features; ``rotation`` for numerical data where the
class boundary is oblique.

.. note::

   Breiman's Random Forest samples features **at every node** of a tree, not
   once per tree. That is a property of the base learner, so it is set on the
   base tree (``attribute_selection="random"`` in
   :class:`~pywhibo.WhiBoTreeClassifier`), not in the ensemble:

   .. code-block:: python

      WhiBoEnsembleClassifier.from_preset(
          "bagging", combination="average_proba",
          base_params={"attribute_selection": "random", "max_features": "sqrt"})

   The ``random_forest`` preset instead uses ``feature_sampling="random_subspace"``
   with ``max_features="sqrt"``: one feature subset **per tree**. With few
   features this is very restrictive (with 3 features ``"sqrt"`` gives 1 feature
   per tree), so prefer the per-node version there.


Instance reweighting (``reweighting``)
--------------------------------------

Reweighting turns the ensemble into **boosting**: members are trained one after
the other, and after each member the weights of the cases it got wrong are
increased so that the next member focuses on them. ``None`` (default) trains
independent members.

Members receive the weights through ``sample_weight`` when the base estimator
supports it, and by weighted resampling of the cases otherwise (for example
:class:`~sklearn.neighbors.KNeighborsClassifier`). Note that the instance
sampling component is applied too: with the default ``sampling="bootstrap"``
every boosting round also draws a bootstrap sample. Use ``sampling="none"`` for
classic AdaBoost.

``adaboost`` (discrete AdaBoost, SAMME; Freund & Schapire, 1997; Zhu et al., 2009)
   With ``err`` the weighted error of member ``m`` and ``K`` classes:

   .. math::

      \alpha_m = \eta \left( \log \frac{1 - \mathrm{err}}{\mathrm{err}} + \log (K - 1) \right),
      \qquad w_i \leftarrow w_i\, e^{\alpha_m [\hat y_i \neq y_i]}

   followed by normalisation, with ``eta`` the ``learning_rate`` (default 1.0;
   searched over 0.1, 0.5, 1.0). A member's ``alpha`` is its vote weight. Boosting
   stops early when a member is perfect (``err = 0``) or no better than random
   guessing (``err >= 1 - 1/K``; that member is discarded unless it is the first).

   *Gains*: reduces bias as well as variance, so weak learners (decision stumps,
   shallow trees) become strong; often the most accurate ensemble on clean data.
   *Drawbacks*: sensitive to label noise and outliers, which get ever larger
   weights; sequential, hence not parallel; needs a *weak* base learner.
   **A fully grown tree has zero training error, so SAMME stops after one member.**
   The ``adaboost`` preset therefore uses a decision stump (``max_depth=1``) when
   no base estimator is given.

``samme_r`` (real AdaBoost, SAMME.R; Friedman, Hastie & Tibshirani, 2000; Zhu et al., 2009)
   Uses the members' class probabilities ``p`` instead of their hard
   predictions. With ``y_i`` coded as 1 for the true class and ``-1/(K-1)``
   otherwise:

   .. math::

      w_i \leftarrow w_i \exp\!\left( -\eta \frac{K - 1}{K}\, y_i^\top \log p(x_i) \right),
      \qquad h_k(x) = (K - 1) \left( \log p_k(x) - \tfrac{1}{K} \textstyle\sum_j \log p_j(x) \right)

   Every member has vote weight ``eta``; the votes ``h_k`` are summed by
   ``combination="log_proba_sum"`` (the automatic choice). Boosting stops when a
   member makes no training error. *Gains*: uses confidence information, usually
   converges in fewer rounds than discrete AdaBoost. *Drawbacks*: needs
   reasonably calibrated probabilities; trees with pure leaves output 0/1
   probabilities, which are clipped and give extreme weights; use shallow trees
   with smoothed leaves (for example ``leaf_label="laplace"`` in
   :class:`~pywhibo.WhiBoTreeClassifier`) or another probabilistic learner.

.. figure:: ../_static/figures/ensembles/adaboost_weights.png
   :alt: AdaBoost member weights and case weights.
   :width: 100%

   Left: vote weights of 50 decision stumps on the breast cancer data. The first
   stumps have low error and large weights; later stumps fit the hard cases and
   get smaller weights. A smaller ``learning_rate`` shrinks all weights. Right:
   case weights after 30 rounds of SAMME on two-moons data. Boosting
   concentrates the weight on the cases near the class boundary and on
   mislabelled cases.

The gradient steps ``gradient``, ``treeboost`` and ``newton`` are reweighting
components too: they turn the ensemble into gradient boosting of regression
trees and are described in :ref:`ensemble-gradient-classification`.

**How to choose**: ``None`` with bagging/feature sampling for robust,
parallel ensembles; ``adaboost`` with stumps or shallow trees (``max_depth`` 1-3)
on clean data; ``samme_r`` with a probabilistic base learner; a gradient step
(``treeboost``, ``newton``) for the most accurate model on tabular data. Lower
the ``learning_rate`` and raise ``n_estimators`` together.


Combination (``combination``)
-----------------------------

The combination turns the members' class probabilities into one prediction.
Each member's output is a vector of class probabilities (one-hot for members
without ``predict_proba``).

``"auto"`` (default)
   ``average_proba`` without boosting, ``weighted_vote`` with ``adaboost``,
   ``log_proba_sum`` with ``samme_r`` and ``additive`` with a gradient step.

``majority_vote`` (Breiman, 1996)
   Each member votes for its most probable class; the ensemble probability is
   the share of votes. *Gains*: simple and robust. *Drawbacks*: throws away the
   members' confidence; probabilities are coarse (multiples of ``1/M``) and ties
   are possible with an even number of members.

``weighted_vote`` (AdaBoost)
   Votes weighted by ``estimator_weights_``: the boosting ``alpha`` with
   reweighting, otherwise each member's out-of-bag accuracy (training accuracy
   when it has no out-of-bag cases). *Gains*: the correct combiner for discrete
   AdaBoost. *Drawbacks*: without boosting the accuracies of members are
   similar, so it behaves like majority voting; with ``sampling="none"`` the
   training accuracies of unpruned trees are all 1.

``average_proba`` (soft voting; scikit-learn's Random Forest)
   .. math:: P(k \mid x) = \frac{1}{M} \sum_m p_{mk}(x)

   *Gains*: uses the members' confidence, gives smoother and better-calibrated
   probabilities than voting. *Drawbacks*: members with poorly calibrated or
   0/1 probabilities (unpruned trees) make it equal to majority voting.

``log_proba_sum`` (SAMME.R)
   .. math:: P(k \mid x) \propto \exp\Big( \tfrac{1}{K-1} \sum_m w_m h_{mk}(x) \Big)

   with ``h`` the centred log-probabilities above. *Gains*: the correct combiner
   for ``samme_r``. *Drawbacks*: a member's 0/1 probability becomes a huge log
   vote, so with ordinary members the predicted probabilities are extreme and
   the log loss is poor (see the figure).

``stacking`` (stacked generalisation; Wolpert, 1992; Ting & Witten, 1999)
   A multinomial :class:`~sklearn.linear_model.LogisticRegression` is trained on
   the members' concatenated class probabilities. To avoid overfitting, these
   come from ``stacking_cv``-fold cross-validation (default 3; searched over 3,
   5): each kept member is refitted on the folds of the training set.
   *Gains*: learns how much to trust each member and each member's
   probabilities; the best-calibrated probabilities in the figure below.
   *Drawbacks*: ``stacking_cv`` times more member fits; the out-of-fold refits
   use the whole training set without the boosting weights or the members'
   bootstrap samples, so the meta-learner sees members that differ from the
   boosted ones; do not combine it with boosting.

A callable ``f(probas, weights) -> proba`` is accepted as a custom combination,
with ``probas`` of shape ``(n_members, n_samples, n_classes)`` and ``weights``
of shape ``(n_members,)``.

.. figure:: ../_static/figures/ensembles/combination_methods.png
   :alt: Accuracy and log loss of the five combination methods.
   :width: 100%

   Five combinations of the same members on a noisy three-class problem. For
   bagging the accuracy barely depends on the combination, but the quality of
   the probabilities does: stacking and averaging give the lowest log loss,
   ``log_proba_sum`` the highest. For AdaBoost the weighted vote (its own
   combiner) is clearly best, and stacking is worst because its out-of-fold
   refits ignore the boosting weights.

.. list-table:: Combination methods
   :header-rows: 1
   :widths: 20 25 55

   * - Component
     - Uses
     - Best with
   * - ``majority_vote``
     - predicted classes
     - bagging, random subspace
   * - ``weighted_vote``
     - classes and member weights
     - ``adaboost``
   * - ``average_proba``
     - probabilities
     - bagging and forests of smoothed trees, rotation forest
   * - ``log_proba_sum``
     - log-probabilities and weights
     - ``samme_r``
   * - ``stacking``
     - out-of-fold probabilities
     - independent, diverse members when calibrated probabilities matter

**How to choose**: keep ``"auto"``. Choose ``stacking`` when you need good
probabilities from independent members and can afford the extra fits.


Ensemble pruning (``ensemble_pruning``)
---------------------------------------

Ensemble pruning keeps a subset of ``round(pruning_fraction * n_estimators)``
members (``pruning_fraction`` default 0.5; searched over 0.25, 0.5, 0.75).
``None`` (default) keeps all members. Pruning makes the ensemble smaller and
faster to predict with and sometimes more accurate.

``accuracy_ordering`` (ordered aggregation; Martinez-Munoz et al., 2009)
   Keep the members with the best out-of-bag accuracy (training accuracy when
   there are no out-of-bag cases). *Gains*: cheap; with bagging uses honest OOB
   estimates. *Drawbacks*: ignores diversity, so the kept members may make the
   same errors; without OOB cases unpruned trees all have accuracy 1 and the
   choice is arbitrary.

``kappa`` (kappa pruning; Margineantu & Dietterich, 1997)
   Measure the agreement of every pair of members by Cohen's kappa of their
   predictions on the training set,

   .. math:: \kappa = \frac{\theta_{\mathrm{obs}} - \theta_{\mathrm{chance}}}{1 - \theta_{\mathrm{chance}}}

   and add the members of the least-agreeing pairs first. *Gains*: maximises
   diversity. *Drawbacks*: ignores accuracy, so poor members that disagree with
   everyone are favoured; the number of pairs grows quadratically with
   ``n_estimators``.

``reduce_error`` (reduce-error pruning; Margineantu & Dietterich, 1997)
   Start from the most accurate member and greedily add the member that most
   improves the majority-vote accuracy (without back-fitting). *Gains*: directly
   optimises the vote; balances accuracy and diversity. *Drawbacks*: cost grows
   with ``n_estimators`` squared times the number of cases.

``kappa`` and ``reduce_error`` measure agreement and accuracy **on the training
set**, which is optimistic for members that saw those cases; the effect of
pruning is therefore modest and data-dependent.

.. figure:: ../_static/figures/ensembles/ensemble_pruning.png
   :alt: Accuracy of pruned sub-ensembles against ensembles trained with fewer members.
   :width: 100%

   Bagging of 40 trees pruned to 4-40 members (5-fold cross-validation), against
   ensembles trained with that many members (dashed). With fully grown trees,
   pruned sub-ensembles beat equally small ensembles and can match or slightly
   exceed the full ensemble with 20-30 members. With shallow trees the
   differences are within noise.

**How to choose**: prune when prediction time or model size matters, keeping
25-50 % of a large ensemble; ``reduce_error`` or ``accuracy_ordering`` with
bagging. Pruning disables ``oob_score_``.


How many members?
-----------------

``n_estimators`` (default 10) is the number of members trained (before
pruning; boosting may stop earlier). Independent ensembles do not overfit as
members are added, but returns diminish quickly; boosting keeps improving for
longer and can eventually overfit noisy data.

.. figure:: ../_static/figures/ensembles/n_estimators.png
   :alt: Accuracy as a function of the number of members.
   :width: 80%

   Accuracy of five ensembles on the breast cancer data as members are added.
   Ensembles of trees beat the single tree from about 3 members on; most of the
   gain is reached with 10-30 members. AdaBoost with stumps starts low (one
   stump is a weak classifier) and is the best ensemble after 50 members.

Typical values: 50-200 members for bagging and forests, 50-500 for boosting with
stumps (with a lower ``learning_rate`` for more members).


Interactions between components
-------------------------------

* **Boosting needs a weak learner.** ``adaboost`` with a fully grown tree stops
  after one member (zero training error). Use ``max_depth=1``-``3``, or the
  ``adaboost`` preset.
* **Boosting and sampling.** Reweighting is combined with the instance sampling
  component: the default ``sampling="bootstrap"`` draws a bootstrap sample in
  every round. Classic AdaBoost uses ``sampling="none"``.
* **Boosting and combination.** ``weighted_vote`` belongs to ``adaboost`` and
  ``log_proba_sum`` to ``samme_r`` (``"auto"`` chooses them); ``stacking``
  should not be used with boosting.
* **No sampling and no diversity.** ``sampling="none"`` with
  ``feature_sampling=None`` and no reweighting trains identical members (for a
  deterministic base learner).
* **Out-of-bag estimates** (``oob_score_``, ``oob_decision_function_``) exist
  only when every member has out-of-bag cases (``bootstrap``,
  ``balanced_bootstrap``, ``subsample`` with ``max_samples < 1``), with no
  reweighting and no ensemble pruning. With ``stacking`` they are computed
  with averaged probabilities.
* **Member accuracies** (used by ``weighted_vote`` without boosting and by
  ``accuracy_ordering``) are out-of-bag when possible and training accuracies
  otherwise.
* **Random subspace with few features** leaves every member with a fraction of
  the information; check ``max_features`` against the number of features.
* **Rotation and scaling.** PCA depends on scales; standardise first when
  features have very different ranges.
* **Base estimators.** Members are cloned; a ``random_state`` parameter of the
  base estimator is set per member. ``sample_weight`` is passed to the members
  when they support it. With boosting, members without ``sample_weight`` are
  trained on weighted resamples.

For regression, see :ref:`ensemble-regression` below. Invalid component names raise ``ValueError``
listing the available components; ``n_estimators`` must be an integer >= 1,
``pruning_fraction`` in (0, 1], ``learning_rate`` > 0 and ``stacking_cv`` an
integer >= 2.


Reproducing known algorithms
----------------------------

:meth:`~pywhibo.WhiBoEnsembleClassifier.from_preset` returns a classic ensemble.
Keyword arguments override components, and ``base_params`` sets parameters of
the base estimator:

.. code-block:: python

   WhiBoEnsembleClassifier.from_preset("adaboost", n_estimators=200, learning_rate=0.5)
   WhiBoEnsembleClassifier.from_preset("bagging", base_params={"pruning": "error_based"})

.. list-table:: Presets
   :header-rows: 1
   :widths: 18 16 20 14 16 16

   * - Preset
     - Sampling
     - Feature sampling
     - Reweighting
     - Combination
     - Accuracy
   * - ``bagging``
     - ``bootstrap``
     - -
     - -
     - ``majority_vote``
     - 0.958
   * - ``random_forest``
     - ``bootstrap``
     - ``random_subspace``, ``"sqrt"`` per tree
     - -
     - ``average_proba``
     - 0.961
   * - ``adaboost``
     - ``none``
     - -
     - ``adaboost``
     - ``weighted_vote``
     - 0.967
   * - ``random_subspace``
     - ``none``
     - ``random_subspace``, 0.5
     - -
     - ``majority_vote``
     - 0.946
   * - ``rotation_forest``
     - ``none``
     - ``rotation``, groups of 3
     - -
     - ``average_proba``
     - 0.944
   * - ``balanced_bagging``
     - ``balanced_bootstrap``
     - -
     - -
     - ``majority_vote``
     - 0.951

The accuracy column is 5-fold cross-validation on the breast cancer data with
the preset defaults: 10 members, except ``adaboost`` with 50 decision stumps.

Approximations and equivalences:

* ``random_forest`` samples features per tree, not per node (see the note in
  :ref:`ensembles-feature-sampling` for Breiman's per-node version).
* ``rotation`` keeps all classes in the PCA sample.
* ``kappa`` and ``reduce_error`` pruning measure on the training set, and
  reduce-error pruning does not back-fit.
* ``adaboost`` follows SAMME, which equals Freund & Schapire's AdaBoost.M1 for
  two classes; ``samme_r`` follows SAMME.R. Their weight updates are those of
  :class:`~sklearn.ensemble.AdaBoostClassifier`, but the members are
  :class:`~pywhibo.WhiBoTreeClassifier` trees, so the results are not identical.


Practical guidance
------------------

Data preparation
~~~~~~~~~~~~~~~~

The ensemble passes the data to its members as a float matrix, so string
columns must be encoded first. **Missing values** are passed on when the base
estimator accepts them (for example a WhiBo tree with
``missing_values="learned_direction"``, as in the ``xgboost`` presets) and the
feature sampling is not ``rotation`` (a rotation would spread one missing value
over every rotated feature); otherwise they are rejected: impute first, for
example in a pipeline.

.. code-block:: python

   import numpy as np
   import pandas as pd
   from sklearn.compose import make_column_transformer
   from sklearn.impute import SimpleImputer
   from sklearn.pipeline import make_pipeline
   from sklearn.preprocessing import OneHotEncoder

   rng = np.random.RandomState(0)
   df = pd.DataFrame({"colour": rng.choice(["red", "green", "blue"], 300),
                      "size": rng.normal(size=300)})
   df.loc[::10, "size"] = np.nan
   target = ((df.colour == "red") ^ (df["size"].fillna(0) > 0)).astype(int)

   pre = make_column_transformer((OneHotEncoder(), ["colour"]), (SimpleImputer(), ["size"]))
   model = make_pipeline(pre, WhiBoEnsembleClassifier.from_preset(
       "random_forest", n_estimators=50, random_state=0)).fit(df, target)

Scaling does not matter for tree members, except with ``rotation``.
``sample_weight`` is supported and passed on to the members.

Speed
~~~~~

* Independent members train in parallel with ``n_jobs`` (threads).
* Boosting is sequential; ``stacking`` refits every kept member
  ``stacking_cv`` times; ``kappa`` compares all pairs of members.
* ``subsample`` with a small ``max_samples`` and ``random_subspace`` make each
  member cheaper.
* Prediction time grows linearly with the number of kept members; ensemble
  pruning reduces it.

Inspecting the model
~~~~~~~~~~~~~~~~~~~~

* ``estimators_``: the kept members, each a fitted estimator you can inspect
  (for trees, ``export_text()``). Members are trained on encoded labels
  ``0 .. n_classes - 1`` and on the member's feature view.
* ``estimators_features_``: each member's view. ``columns`` lists the features
  of a random subspace, ``rotation`` holds a rotation matrix.
* ``estimator_weights_``: vote weights (boosting ``alpha`` or accuracy);
  ``estimator_accuracies_``: out-of-bag (or training) accuracy of each member;
  ``pruned_members_``: indices of the kept members.
* ``oob_score_`` and ``oob_decision_function_`` when available.
* :func:`~pywhibo.describe` lists the components. ``combination="auto"`` is
  shown as ``auto``; the resolved combiner is ``combiner_``.

.. code-block:: python

   ada = WhiBoEnsembleClassifier.from_preset("adaboost", random_state=0).fit(X_train, y_train)
   print(len(ada.estimators_), ada.estimator_weights_[:3].round(2))   # 50 [2.58 2.03 1.59]
   print(ada.estimators_[0].export_text())

Searching the component space
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

:func:`~pywhibo.ensemble_component_grid` returns 4 instance sampling x 3 feature
sampling x 3 reweighting x 5 combination x 4 pruning = 720 algorithms (the
gradient steps are left out: they fix the combination and allow no pruning).
Narrow it before a grid search:

.. code-block:: python

   from sklearn.model_selection import GridSearchCV
   from pywhibo import ensemble_component_grid

   grid = ensemble_component_grid()
   grid.update(reweighting=[None], combination=["average_proba"], ensemble_pruning=[None])
   search = GridSearchCV(WhiBoEnsembleClassifier(n_estimators=10, random_state=0),
                         grid, cv=3).fit(X, y)                 # 12 combinations

:class:`~pywhibo.ComponentSearchCV` searches the components and their
parameters (``max_samples``, ``max_features``, ``learning_rate``,
``pruning_fraction``, ...) with an evolutionary algorithm. The base estimator is
not part of its space (nested ``base_estimator__...`` parameters are not
accepted there):

.. code-block:: python

   from pywhibo import ComponentSearchCV

   search = ComponentSearchCV(WhiBoEnsembleClassifier(n_estimators=10, random_state=0),
                              population_size=6, n_generations=3, cv=3,
                              random_state=0).fit(X, y)
   print(search.best_params_)

To design the members and the ensemble together, pass an explicit base
estimator and use scikit-learn's nested parameter names in a grid search:

.. code-block:: python

   from pywhibo import WhiBoTreeClassifier

   boosted = WhiBoEnsembleClassifier(base_estimator=WhiBoTreeClassifier(), sampling="none",
                                     reweighting="adaboost", n_estimators=20, random_state=0)
   grid = {"base_estimator__max_depth": [1, 2, 3],
           "base_estimator__split_evaluation": ["gini", "gain_ratio"],
           "learning_rate": [0.5, 1.0]}
   search = GridSearchCV(boosted, grid, cv=3).fit(X, y)

Common errors and surprises
~~~~~~~~~~~~~~~~~~~~~~~~~~~

* ``ValueError: Input X contains NaN`` or ``could not convert string to
  float``: impute and encode before the ensemble.
* *AdaBoost has a single member*: the base learner is too strong (zero training
  error); use stumps or shallow trees.
* ``AttributeError`` for ``oob_score_``: the configuration has no out-of-bag
  cases, uses boosting, or prunes the ensemble.
* *Random subspace is worse than one tree*: too few features per member.
* *Extreme probabilities*: ``log_proba_sum`` with members that are not
  SAMME.R-boosted.


.. _ensemble-regression:

Regression ensembles and gradient boosting
------------------------------------------

:class:`~pywhibo.WhiBoEnsembleRegressor` is the regression counterpart. Its
members default to :class:`~pywhibo.WhiBoTreeRegressor`, and it shares instance
sampling (``none``, ``bootstrap``, ``subsample``) and feature sampling with the
classifier. With ``reweighting=None`` the members are independent and
``combination`` is ``"average"`` (default) or ``"median"``; ``oob_score_`` is
the out-of-bag :math:`R^2`.

When *reweight instances* is a **gradient step**, the ensemble is gradient
boosting (Friedman, 2001). It builds an additive model

.. math::

   F_M(x) = F_0 + \eta \sum_{m=1}^{M} f_m(x),

where :math:`F_0` is ``init`` (the optimal constant of the loss by default),
:math:`\eta` is ``learning_rate`` and every member :math:`f_m` is a regression
tree fitted to the derivatives of ``loss`` at the current predictions
:math:`F_{m-1}`: the gradients :math:`g_i` and the second derivatives
:math:`h_i`. The steps differ in how the tree is fitted:

``gradient`` (Friedman, 2001)
   The tree is fitted by least squares to the negative gradient
   :math:`-g_i` and keeps its own leaf values. Works with any regressor as
   base estimator.

``treeboost`` (Friedman, 2001; scikit-learn's gradient boosting)
   The same tree, but each leaf :math:`R_j` gets the constant that minimizes the
   loss on its cases, :math:`\gamma_j = \arg\min_\gamma \sum_{i \in R_j}
   L(y_i, F_{m-1}(x_i) + \gamma)`: the mean residual for squared error, the
   median for absolute error, the quantile for the pinball loss and Friedman's
   approximation for Huber. Needs a tree with an ``apply`` method.

``newton`` (Chen & Guestrin, 2016; XGBoost)
   A second-order step: the tree is fitted with weights :math:`h_i` and
   targets :math:`-g_i/h_i`. Then every node has :math:`\sum w = H` and
   :math:`\sum w y = -G`, so a :class:`~pywhibo.WhiBoTreeRegressor` with
   ``criterion="newton_gain"`` and ``leaf_prediction="newton"`` grows exactly
   XGBoost's trees (see :doc:`trees`). Needs a loss with a positive second
   derivative.

The combination of a gradient step is always ``"additive"`` (``"auto"``
chooses it); averaging or a median raises ``ValueError``. The losses:

.. list-table::
   :header-rows: 1
   :widths: 18 32 25 25

   * - ``loss``
     - Use
     - Initial value
     - Steps
   * - ``squared_error``
     - mean regression
     - mean
     - all (Newton = TreeBoost)
   * - ``absolute_error``
     - robust, median regression
     - median
     - ``gradient``, ``treeboost``
   * - ``huber``
     - robust; quadratic below the ``alpha`` quantile of the absolute
       residuals (re-set each round), linear above
     - median
     - all
   * - ``quantile``
     - the ``alpha`` quantile (prediction intervals)
     - ``alpha`` quantile
     - ``gradient``, ``treeboost``
   * - ``poisson``
     - counts, log link
     - log of the mean
     - all

``subsample`` sampling gives Friedman's (2002) stochastic gradient boosting;
``random_subspace`` is XGBoost's ``colsample_bytree``, and the base tree's
``attribute_selection="random"`` is ``colsample_bynode``. ``n_iter_no_change``
stops early when the loss on a held-out ``validation_fraction`` has not
improved by ``tol`` for that many rounds; ``staged_predict`` yields the
predictions after every round, and ``train_score_`` (``validation_score_``)
the loss.

.. code-block:: python

   from pywhibo import WhiBoEnsembleRegressor

   gbm = WhiBoEnsembleRegressor.from_preset("gbm")              # Friedman (2001)
   sgb = WhiBoEnsembleRegressor.from_preset("stochastic_gbm")   # Friedman (2002)
   xgb = WhiBoEnsembleRegressor.from_preset("xgboost")          # Chen & Guestrin (2016)

   # a new combination: Newton boosting of rotated, Huber-robust depth-4 trees
   WhiBoEnsembleRegressor.from_preset(
       "xgboost", loss="huber", feature_sampling="rotation",
       base_params={"max_depth": 4}).fit(X, y)

How close the presets are to the original implementations, on continuous data
(the parity tests of the package):

* ``gbm`` equals scikit-learn's ``GradientBoostingRegressor`` (same depth,
  learning rate and loss) to rounding error for squared error and Huber. With
  absolute error and quantile loss the trees are fitted to gradients of
  :math:`\pm 1`, splits often tie exactly, and scikit-learn breaks ties by a
  random feature order: the models agree until the first tie.
* ``xgboost`` equals ``XGBRegressor(tree_method="exact")`` (depth 6,
  ``eta=0.3``, ``lambda=1``, ``min_child_weight=1``, ``gamma=0``; ``base_score``
  the mean) to XGBoost's float32 precision, until float32 rounding decides a
  near tie between two thresholds (after about 20 rounds on 400 cases); the
  accuracy of the two models is then the same. ``reg_alpha``, ``gamma``
  (``critical_gain``) and ``min_child_weight`` (``min_weight_leaf``) are set on
  the base tree. Missing values are handled as in XGBoost
  (``missing_values="learned_direction"`` in the base tree): with 20-30 % of
  the values missing, in training and in new data, the presets agree to
  float32 precision until the same kind of near tie. XGBoost's histogram
  method is not reproduced yet.
* ``random_forest`` draws one feature subset per tree; use the base tree's
  ``attribute_selection="random"`` for per-node sampling.

The gradient steps, with the losses and learning rates they search, are part
of :func:`~pywhibo.search_space_from_catalogue`, so
:class:`~pywhibo.ComponentSearchCV` can choose between independent members and
gradient boosting.


.. _ensemble-gradient-classification:

Gradient boosting classification
--------------------------------

With a gradient step as ``reweighting``, :class:`~pywhibo.WhiBoEnsembleClassifier`
is a gradient boosting classifier. The model is a raw score per class,

.. math::

   F_k(x) = F_{0,k} + \eta \sum_{m=1}^{M} f_{m,k}(x), \qquad
   p(x) = \mathrm{softmax}(F(x)) \quad (\text{binary: } p = \sigma(F)),

and every round fits one **regression** tree per class (one tree in total for
binary problems) to the derivatives of the ``loss``, exactly as in
:ref:`ensemble-regression`. The members are therefore regressors: the default
base estimator becomes :class:`~pywhibo.WhiBoTreeRegressor` with
``max_depth=3``, and any scikit-learn regressor can be passed instead
(``newton`` needs one that accepts ``sample_weight``, ``treeboost`` one with an
``apply`` method).

.. list-table:: Classification losses
   :header-rows: 1
   :widths: 18 40 42

   * - ``loss``
     - Hessian
     - Notes
   * - ``log_loss`` (default)
     - :math:`p_k (1 - p_k)`
     - binomial / multinomial deviance; scikit-learn's leaf values, with the
       :math:`(K-1)/K` factor for :math:`K > 2` classes
   * - ``softprob``
     - :math:`2 p_k (1 - p_k)` for :math:`K > 2`
     - the same deviance with XGBoost's ``multi:softprob`` Hessian; equals
       ``log_loss`` for binary problems
   * - ``exponential``
     - :math:`e^{-y' F}`
     - AdaBoost's loss (binary only), :math:`p = \sigma(2F)`

``init="auto"`` starts from the (weighted) class prior: its logit for binary
problems, the centred log prior :math:`\log p_k - \frac{1}{K}\sum_j \log p_j`
for more classes, half the logit for ``exponential``. The combination is always
``additive`` (``combination`` must be ``"auto"`` or ``"additive"``), and
ensemble pruning is not allowed: members of a boosted sum cannot be dropped.

Presets: ``gbm`` (``treeboost``, ``log_loss``, learning rate 0.1, 100 rounds of
depth-3 trees), ``stochastic_gbm`` (the same with half-samples) and ``xgboost``
(``newton``, ``softprob``, learning rate 0.3, 100 rounds of depth-6 Newton
trees with ``reg_lambda=1`` and ``min_weight_leaf=1``). Everything else
combines freely, for example Newton boosting with rotations or random
subspaces.

.. code-block:: python

   from pywhibo import WhiBoEnsembleClassifier

   gbc = WhiBoEnsembleClassifier.from_preset("gbm").fit(X, y)
   gbc.decision_function(X[:3])          # raw scores (1-D for binary problems)
   for proba in gbc.staged_predict_proba(X_test):
       ...                                # after 1, 2, ... rounds

   # early stopping on a stratified 10% validation split
   WhiBoEnsembleClassifier.from_preset("xgboost", n_estimators=1000,
                                       n_iter_no_change=10).fit(X, y).n_estimators_

Fitted attributes: ``estimators_`` holds the trees round by round
(``n_trees_per_round_`` per round), ``init_`` the initial raw scores, ``loss_``
the loss, ``n_estimators_`` the rounds kept and ``train_score_``
(``validation_score_``) the loss per round. ``decision_function``,
``staged_decision_function``, ``staged_predict`` and ``staged_predict_proba``
are available only after gradient boosting.

Parity (the tests of the package, on continuous data):

* ``gbm`` equals scikit-learn's ``GradientBoostingClassifier`` with the same
  settings to rounding error, on every round, for binary and multiclass
  ``log_loss`` and for ``exponential``, with and without sample weights.
* ``xgboost`` equals ``XGBClassifier(tree_method="exact")`` (``binary:logistic``
  and ``multi:softprob``) to XGBoost's float32 precision on every round tested,
  with and without sample weights, also with missing values in training and in
  new data (``missing_values="learned_direction"`` in the base tree).

In :func:`~pywhibo.search_space_from_catalogue` the gradient steps are alleles
of ``reweighting`` that search ``learning_rate`` and ``loss``; the combination
and ensemble pruning are nested under the other reweighting alleles, so
:class:`~pywhibo.ComponentSearchCV` only generates valid ensembles.


References
----------

* Breiman, L. (1996). Bagging predictors. *Machine Learning* 24:123-140.
* Breiman, L. (2001). Random forests. *Machine Learning* 45:5-32.
* Buhlmann, P., Yu, B. (2002). Analyzing bagging. *Annals of Statistics*
  30:927-961.
* Chen, C., Liaw, A., Breiman, L. (2004). Using random forest to learn
  imbalanced data. Technical Report 666, Department of Statistics, UC Berkeley.
* Chen, T., Guestrin, C. (2016). XGBoost: a scalable tree boosting system.
  *KDD*, pp. 785-794.
* Freund, Y., Schapire, R. E. (1997). A decision-theoretic generalization of
  on-line learning and an application to boosting. *Journal of Computer and
  System Sciences* 55:119-139.
* Friedman, J., Hastie, T., Tibshirani, R. (2000). Additive logistic regression:
  a statistical view of boosting. *Annals of Statistics* 28:337-407.
* Friedman, J. H. (2001). Greedy function approximation: a gradient boosting
  machine. *Annals of Statistics* 29:1189-1232.
* Friedman, J. H. (2002). Stochastic gradient boosting. *Computational
  Statistics & Data Analysis* 38:367-378.
* Ho, T. K. (1998). The random subspace method for constructing decision
  forests. *IEEE Transactions on Pattern Analysis and Machine Intelligence*
  20:832-844.
* Margineantu, D. D., Dietterich, T. G. (1997). Pruning adaptive boosting.
  *ICML*, pp. 211-218.
* Martinez-Munoz, G., Hernandez-Lobato, D., Suarez, A. (2009). An analysis of
  ensemble pruning techniques based on ordered aggregation. *IEEE Transactions
  on Pattern Analysis and Machine Intelligence* 31:245-259.
* Rodriguez, J. J., Kuncheva, L. I., Alonso, C. J. (2006). Rotation forest: a new
  classifier ensemble method. *IEEE Transactions on Pattern Analysis and Machine
  Intelligence* 28:1619-1630.
* Ting, K. M., Witten, I. H. (1999). Issues in stacked generalization. *Journal
  of Artificial Intelligence Research* 10:271-289.
* Wolpert, D. H. (1992). Stacked generalization. *Neural Networks* 5:241-259.
* Zhu, J., Zou, H., Rosset, S., Hastie, T. (2009). Multi-class AdaBoost.
  *Statistics and Its Interface* 2:349-360.


Component reference
-------------------

.. include:: ../generated/components_ensemble.rst

.. include:: ../generated/components_ensemble_regression.rst
