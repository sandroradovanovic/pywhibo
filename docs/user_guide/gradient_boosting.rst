=================
Gradient boosting
=================

Gradient boosting is not a separate estimator in pywhibo. It is what
:class:`~pywhibo.WhiBoEnsembleClassifier` and
:class:`~pywhibo.WhiBoEnsembleRegressor` become when the *reweight instances*
sub-problem is a **gradient step**. Friedman's gradient boosting machine, its
stochastic variant, XGBoost, DART, LightGBM and CatBoost are then particular
choices of components, available as presets, and every other combination of the
same components is an equally valid boosting algorithm.

.. contents:: On this page
   :local:
   :depth: 1


The idea
--------

Boosting builds an **additive model**

.. math::

   F_M(x) = F_0 + \eta \sum_{m=1}^{M} f_m(x),

where :math:`F_0` is a constant (``init``; the optimal constant of the loss by
default), :math:`\eta` is ``learning_rate`` and every member :math:`f_m` is a
regression tree. Friedman (2001) views the construction as **gradient descent
in function space**: at round :math:`m`, the loss
:math:`\sum_i L(y_i, F(x_i))` decreases fastest if each prediction
:math:`F_{m-1}(x_i)` moves against the gradient

.. math::

   g_i = \frac{\partial L(y_i, F)}{\partial F}\Big|_{F = F_{m-1}(x_i)}, \qquad
   h_i = \frac{\partial^2 L(y_i, F)}{\partial F^2}\Big|_{F = F_{m-1}(x_i)}.

A tree generalises the step from the training cases to the whole input space:
it is fitted to the derivatives, and its leaf values are the step. The learning
rate shrinks every step, so later trees can correct earlier ones; smaller
values need more rounds and usually generalise better.

.. figure:: ../_static/figures/ensembles/gradient_boosting_fit.png
   :width: 100%
   :alt: Three panels: the first tree, the residuals with the second tree, and the sum after 2, 5 and 50 rounds

   Squared-error boosting of depth-2 trees on one feature. Left: the first
   tree, shrunk by :math:`\eta = 0.5`, added to the mean. Middle: for squared
   error the negative gradient is the residual, and the second tree is fitted
   to it. Right: the sum after 2, 5 and 50 rounds approaches the true
   function (and, with more rounds, starts to fit the noise).

AdaBoost is the special case of the exponential loss (Friedman, Hastie &
Tibshirani, 2000), which is why both live in the same sub-problem.

Sub-problems and components
---------------------------

.. list-table::
   :header-rows: 1
   :widths: 22 20 58

   * - Sub-problem
     - Parameter
     - Components
   * - Reweight instances (the step)
     - ``reweighting``
     - ``gradient``, ``treeboost``, ``newton``
   * - Loss
     - ``loss``
     - regression: ``squared_error``, ``absolute_error``, ``huber``,
       ``quantile``, ``poisson``; classification: ``log_loss``, ``softprob``,
       ``exponential``
   * - Boost (the scheme)
     - ``boosting``
     - ``plain``, ``dart``, ``ordered``
   * - Sample instances
     - ``sampling``
     - ``none``, ``subsample`` (stochastic GBM), ``bootstrap``, ``goss``
   * - Sample features
     - ``feature_sampling``
     - ``None``, ``random_subspace`` (per tree), ``rotation``
   * - Base tree
     - ``base_estimator``
     - any regressor; by default :class:`~pywhibo.WhiBoTreeRegressor` with all
       its components, among them ``newton_gain``, ``learned_direction``,
       ``binned``, ``monotonic_cst`` and ``oblivious`` (see
       :ref:`gb-tree-components`)

The combination is always ``"additive"`` (``"auto"`` chooses it; averaging, a
vote or a median raises ``ValueError``) and ensemble pruning is not allowed:
members of a boosted sum cannot be dropped after the fact.


Gradient steps
--------------

The three steps differ in how the tree of a round is fitted:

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
   A second-order step. The loss is replaced by its quadratic approximation
   :math:`\sum_i (g_i f(x_i) + \tfrac12 h_i f(x_i)^2) + \tfrac{\lambda}{2}
   \sum_j w_j^2`, whose best leaf value is :math:`w_j = -G_j/(H_j + \lambda)`
   (:math:`G_j, H_j` the sums over the leaf). The tree is fitted with weights
   :math:`h_i` and targets :math:`-g_i/h_i`. Then every node has
   :math:`\sum w = H` and :math:`\sum w y = -G`, so a
   :class:`~pywhibo.WhiBoTreeRegressor` with ``criterion="newton_gain"`` and
   ``leaf_prediction="newton"`` grows exactly XGBoost's trees, with the gain

   .. math::

      \frac{T(G_L)^2}{H_L + \lambda} + \frac{T(G_R)^2}{H_R + \lambda}
      - \frac{T(G)^2}{H + \lambda}

   (:math:`T` the soft threshold by ``reg_alpha``). Needs a loss with a
   positive second derivative.


.. _ensemble-gradient-regression:

Regression
----------

:class:`~pywhibo.WhiBoEnsembleRegressor` with a gradient step boosts trees on
one of these losses:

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

``n_iter_no_change`` stops early when the loss on a held-out
``validation_fraction`` has not improved by ``tol`` for that many rounds;
``staged_predict`` yields the predictions after every round, and
``train_score_`` (``validation_score_``) the loss per round (half the mean
squared error for ``squared_error``, as in scikit-learn).

.. code-block:: python

   from pywhibo import WhiBoEnsembleRegressor

   gbm = WhiBoEnsembleRegressor.from_preset("gbm")              # Friedman (2001)
   sgb = WhiBoEnsembleRegressor.from_preset("stochastic_gbm")   # Friedman (2002)
   xgb = WhiBoEnsembleRegressor.from_preset("xgboost")          # Chen & Guestrin (2016)

   # a new combination: Newton boosting of rotated, Huber-robust depth-4 trees
   WhiBoEnsembleRegressor.from_preset(
       "xgboost", loss="huber", feature_sampling="rotation",
       base_params={"max_depth": 4}).fit(X, y)


.. _ensemble-gradient-classification:

Classification
--------------

With a gradient step as ``reweighting``, :class:`~pywhibo.WhiBoEnsembleClassifier`
is a gradient boosting classifier. The model is a raw score per class,

.. math::

   F_k(x) = F_{0,k} + \eta \sum_{m=1}^{M} f_{m,k}(x), \qquad
   p(x) = \mathrm{softmax}(F(x)) \quad (\text{binary: } p = \sigma(F)),

and every round fits one **regression** tree per class (one tree in total for
binary problems) to the derivatives of the ``loss``, exactly as for
regression. The members are therefore regressors: the default base estimator
becomes :class:`~pywhibo.WhiBoTreeRegressor` with ``max_depth=3``, and any
scikit-learn regressor can be passed instead (``newton`` needs one that accepts
``sample_weight``, ``treeboost`` one with an ``apply`` method).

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
for more classes, half the logit for ``exponential``.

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


Boosting schemes
----------------

The *boost* sub-problem (``boosting``) decides at which model the derivatives
of a round are taken and how the new tree enters the sum.

``plain`` (default; Friedman, 2001)
   The derivatives are taken at the current model :math:`F_{m-1}`, and every
   tree keeps its weight :math:`\eta` for good.

``dart`` (Rashmi & Gilad-Bachrach, 2015)
   Dropouts for boosted trees. Later trees of plain boosting tend to fix only a
   few cases, while the first trees dominate (*over-specialisation*). In every
   round DART drops each earlier tree with probability ``drop_rate`` (and no
   tree at all with probability ``skip_drop``), takes the derivatives at the
   model without the :math:`k` dropped trees, and then rescales, as XGBoost's
   ``normalize_type="tree"``:

   .. math::

      f_m \leftarrow \frac{\eta}{k + \eta} f_m, \qquad
      f_j \leftarrow \frac{k}{k + \eta} f_j \quad (j \text{ dropped}).

   The new tree and the dropped ones together then move the model by about as
   much as one dropped tree did. Searched ``drop_rate``: 0.05, 0.1, 0.2.

``ordered`` (Prokhorenkova et al., 2018; CatBoost)
   Plain boosting computes the derivatives of a case at a model that was fitted
   on that case's own target: the derivatives are biased towards the training
   data (*prediction shift*). Ordered boosting draws one random permutation
   :math:`\sigma` of the cases. The tree structure of a round is chosen with
   derivatives taken at a model whose leaf values are estimated only from the
   cases *before* each case in :math:`\sigma`, so no case sees its own target.
   The leaf values of the final model use the plain derivatives. Needs a base
   tree with an ``apply`` method.

``dart`` and ``ordered`` need a gradient step; with ``reweighting=None`` or
AdaBoost only ``plain`` is allowed.


Gradient-based one-side sampling (GOSS)
---------------------------------------

``sampling="goss"`` (Ke et al., 2017; LightGBM) samples cases by the size of
their derivatives instead of uniformly. Cases with small :math:`|g_i h_i|`
are already fitted well and carry little information for the next tree. GOSS
keeps the ``top_rate`` share :math:`a` of the cases with the largest
:math:`|g_i h_i|` and draws a share :math:`b` = ``other_rate`` of all cases at
random from the rest. The drawn cases get the weight :math:`(1 - a)/b`, so the
gradient sums of every node stay unbiased:

.. math::

   \tilde G = \sum_{i \in A} g_i + \frac{1 - a}{b} \sum_{i \in B} g_i
   \approx \sum_{i=1}^{n} g_i .

As in LightGBM, the first :math:`1/\eta` rounds use all cases. GOSS needs a
gradient step; ``top_rate + other_rate`` must not exceed 1. Searched values:
``top_rate`` 0.1, 0.2, 0.3 and ``other_rate`` 0.05, 0.1, 0.2.

``subsample`` sampling gives Friedman's (2002) stochastic gradient boosting
(XGBoost's ``subsample``); ``random_subspace`` is XGBoost's
``colsample_bytree``, and the base tree's ``attribute_selection="random"`` is
``colsample_bynode``.


.. _gb-tree-components:

Tree components for boosting
----------------------------

Most of what distinguishes XGBoost, LightGBM and CatBoost lies in the tree,
not in the ensemble. These components of :class:`~pywhibo.WhiBoTreeRegressor`
(see :doc:`trees`) were added for boosting, but are ordinary tree components
and combine with everything else:

.. list-table::
   :header-rows: 1
   :widths: 30 70

   * - Component
     - What it does
   * - ``criterion="newton_gain"``, ``leaf_prediction="newton"``
     - XGBoost's gain and leaf value with ``reg_lambda`` (L2) and ``reg_alpha``
       (L1); ``min_weight_leaf`` is ``min_child_weight`` and
       ``pruning="critical_gain"`` with ``critical_gain`` is ``gamma``
   * - ``missing_values="learned_direction"``
     - XGBoost's sparsity-aware split finding: every split learns the branch
       of the missing values (both directions are scored), and new data with
       missing values follows it
   * - ``numerical_split="binned"``
     - global bin edges once per tree (``n_quantiles`` bins per feature) and
       a histogram split search, as XGBoost's ``hist`` and LightGBM
   * - ``max_leaf_nodes``
     - best-first (leaf-wise) growth by gain, LightGBM's default growth
   * - ``monotonic_cst``
     - monotonic increase (``1``) or decrease (``-1``) in chosen features; the
       boosted sum of monotonic trees is monotonic
   * - ``oblivious=True``
     - CatBoost's symmetric trees: one split per level
   * - ``engine="auto"``
     - the compiled numba split search for ``squared_error``,
       ``friedman_mse`` and ``newton_gain``, when numba is installed

The ensembles accept missing values when their members do (with
``learned_direction`` or any other missing-value component), except with
``feature_sampling="rotation"``.


Presets
-------

.. list-table::
   :header-rows: 1
   :widths: 15 37 48

   * - Preset
     - Ensemble components
     - Base tree
   * - ``gbm``
     - ``treeboost``, learning rate 0.1, 100 rounds; ``squared_error`` /
       ``log_loss``
     - ``friedman_mse``, depth 3
   * - ``stochastic_gbm``
     - ``gbm`` with ``subsample`` of half the cases
     - as ``gbm``
   * - ``xgboost``
     - ``newton``, learning rate 0.3, 100 rounds; ``squared_error`` /
       ``softprob``
     - ``newton_gain``, ``newton`` leaf, ``reg_lambda=1``,
       ``min_weight_leaf=1``, depth 6, ``critical_gain`` 0,
       ``learned_direction``
   * - ``dart``
     - ``xgboost`` with ``boosting="dart"``, ``drop_rate=0.1``
     - as ``xgboost``
   * - ``lightgbm``
     - ``newton``, learning rate 0.1, 100 rounds; ``squared_error`` /
       ``log_loss``
     - ``newton_gain``, ``newton`` leaf, leaf-wise with 31 leaves, no depth
       limit, ``min_samples_leaf=20``, ``binned`` with 255 bins,
       ``learned_direction``
   * - ``catboost``
     - ``newton``, ``boosting="ordered"``, learning rate 0.1, 100 rounds;
       ``squared_error`` / ``log_loss``
     - ``newton_gain``, ``newton`` leaf, ``reg_lambda=3``, oblivious of
       depth 6, ``binned`` with 254 bins, ``learned_direction``

``from_preset`` accepts overrides of the ensemble parameters and
``base_params`` for the base tree, so a preset is a starting point:

.. code-block:: python

   from pywhibo import WhiBoEnsembleClassifier, WhiBoEnsembleRegressor

   # LightGBM's tree and GOSS, with CatBoost's ordered boosting
   WhiBoEnsembleRegressor.from_preset("lightgbm", sampling="goss", boosting="ordered")

   # XGBoost with oblivious trees
   WhiBoEnsembleClassifier.from_preset("xgboost", base_params={"oblivious": True})

   # XGBoost whose probabilities increase with the first of four features
   WhiBoEnsembleClassifier.from_preset("xgboost", base_params={"monotonic_cst": [1, 0, 0, 0]})

:func:`~pywhibo.preset_algorithms` turns the presets into named algorithms for
:func:`~pywhibo.run_component_experiment`, so the presets can be compared with
the 5x2cv design (see :doc:`experiments`).


How close the presets are to the originals
------------------------------------------

The parity tests of the package compare the presets with the reference
implementations on continuous data:

* ``gbm`` equals scikit-learn's ``GradientBoostingRegressor`` and
  ``GradientBoostingClassifier`` with the same settings to rounding error on
  every round: for squared error and Huber, binary and multiclass
  ``log_loss`` and ``exponential``, with and without sample weights. With
  absolute error and quantile loss the trees are fitted to gradients of
  :math:`\pm 1`, splits often tie exactly, and scikit-learn breaks ties by a
  random feature order: the models agree until the first tie.
* ``xgboost`` equals ``XGBRegressor`` and ``XGBClassifier`` with
  ``tree_method="exact"`` (depth 6, ``eta=0.3``, ``lambda=1``,
  ``min_child_weight=1``, ``gamma=0``; ``binary:logistic`` and
  ``multi:softprob``) to XGBoost's float32 precision, also with 20-50 % missing
  values in training and in new data and with sample weights. The classifiers
  agree on every round tested; the regressor agrees until float32 rounding
  decides a near tie between two thresholds (gains equal to about
  :math:`10^{-6}` relative), after which the accuracy of the two models is the
  same. ``base_score`` is the mean (regression) or the prior (classification),
  as set in the tests.
* ``dart`` follows XGBoost's drop rule and ``normalize_type="tree"``; the
  random drops are not the same draws as XGBoost's, so the models differ.
* ``lightgbm`` and ``catboost`` reproduce the **components** of LightGBM and
  CatBoost (leaf-wise growth, histogram splits, GOSS; oblivious trees, ordered
  boosting), not the libraries: their bin edges, CatBoost's cosine split score,
  its categorical target statistics and many defaults differ, and no parity is
  claimed.
* The ``random_forest`` preset draws one feature subset per tree; use the base
  tree's ``attribute_selection="random"`` for per-node sampling.

On ``make_friedman1`` (3000 cases, noise 1, 5-fold cross-validated
:math:`R^2`, default preset settings) the presets reach 0.925 (``gbm``), 0.930
(``stochastic_gbm``), 0.916 (``xgboost``), 0.922 (``dart``), 0.934
(``lightgbm``) and 0.948 (``catboost``). One data set says nothing general
about the libraries; it shows that the components matter, and that they are
worth searching.

.. figure:: ../_static/figures/ensembles/gradient_boosting_curves.png
   :width: 100%
   :alt: Validation error per round for four learning rates, and the validation error of five presets

   Left: validation error of ``gbm`` per round for four learning rates on
   ``make_friedman1`` (1000 training, 1000 validation cases). A large step
   overfits after a few rounds; small steps need more rounds and end lower.
   Right: the presets with their default settings on the same split.


Searching gradient boosting
---------------------------

In :func:`~pywhibo.search_space_from_catalogue` the gradient steps are alleles
of ``reweighting`` that search ``learning_rate`` and ``loss``. The
components that only make sense with a gradient step are **nested** under
them: ``goss`` sampling (with ``top_rate`` and ``other_rate``) and the boosting
schemes (with ``drop_rate``). The combination and ensemble pruning are nested
under the other reweighting alleles. :class:`~pywhibo.ComponentSearchCV`
therefore only generates valid ensembles and can choose between independent
members, AdaBoost and gradient boosting. A restricted space searches only the
boosting components:

.. code-block:: python

   from pywhibo import ComponentSearchCV, WhiBoEnsembleRegressor

   # the whole catalogue: independent members, AdaBoost-like and gradient boosting
   search = ComponentSearchCV(WhiBoEnsembleRegressor(n_estimators=100, random_state=0),
                              scoring="r2", random_state=0).fit(X, y)

   # only gradient boosting: step x scheme x sampling
   space = {"reweighting": ["treeboost", "newton"],
            "boosting": ["plain", "dart", "ordered"],
            "sampling": ["none", "subsample", "goss"]}
   search = ComponentSearchCV(WhiBoEnsembleRegressor(n_estimators=100, random_state=0),
                              search_space=space, strategy="exhaustive",
                              scoring="r2").fit(X, y)

To design the boosted tree as well, tune ``base_estimator`` parameters with
scikit-learn's ``GridSearchCV`` around a preset (``base_estimator__max_depth``,
``base_estimator__numerical_split``, ...).


Speed
-----

Gradient boosting fits hundreds of trees, so the tree's split search dominates.

* Install numba (``pip install pywhibo[fast]``): with ``engine="auto"`` the
  regression tree uses a compiled, multi-threaded search for
  ``squared_error``, ``friedman_mse`` and ``newton_gain``, with identical
  trees. On 20 000 x 20 data, 100 rounds of the ``xgboost`` preset take about
  11 s instead of 53 s, and the ``gbm`` preset about 6 s instead of 25 s
  (scikit-learn's ``GradientBoostingRegressor``: 11 s).
* ``numerical_split="binned"`` computes the bins once per tree and searches
  histograms; ``goss`` and ``subsample`` fit every tree on fewer cases.
* The rest of the time is Python node handling. The libraries themselves
  (XGBoost, LightGBM, CatBoost) remain much faster; pywhibo's purpose is to
  make their components explicit, recombinable and searchable.


Common errors and surprises
---------------------------

* ``ValueError`` about the combination: a gradient step needs
  ``combination="auto"`` or ``"additive"`` and no ensemble pruning.
* ``ValueError`` for ``sampling="goss"`` or ``boosting="dart"``: these need a
  gradient step (``reweighting="gradient"``, ``"treeboost"`` or ``"newton"``).
* ``newton`` with ``absolute_error`` or ``quantile`` raises ``ValueError``:
  these losses have no positive second derivative.
* ``ValueError: Input X contains NaN``: the base tree does not handle missing
  values (use ``missing_values="learned_direction"``), or
  ``feature_sampling="rotation"`` is set.
* *Training loss decreases but validation loss rises*: lower
  ``learning_rate``, shallower trees, or ``n_iter_no_change``.


References
----------

* Chen, T., Guestrin, C. (2016). XGBoost: a scalable tree boosting system.
  *KDD*, pp. 785-794.
* Friedman, J., Hastie, T., Tibshirani, R. (2000). Additive logistic regression:
  a statistical view of boosting. *Annals of Statistics* 28:337-407.
* Friedman, J. H. (2001). Greedy function approximation: a gradient boosting
  machine. *Annals of Statistics* 29:1189-1232.
* Friedman, J. H. (2002). Stochastic gradient boosting. *Computational
  Statistics & Data Analysis* 38:367-378.
* Ke, G., Meng, Q., Finley, T., Wang, T., Chen, W., Ma, W., Ye, Q., Liu, T.-Y.
  (2017). LightGBM: a highly efficient gradient boosting decision tree.
  *NeurIPS*, pp. 3146-3154.
* Prokhorenkova, L., Gusev, G., Vorobev, A., Dorogush, A. V., Gulin, A. (2018).
  CatBoost: unbiased boosting with categorical features. *NeurIPS*,
  pp. 6638-6648.
* Rashmi, K. V., Gilad-Bachrach, R. (2015). DART: dropouts meet multiple
  additive regression trees. *AISTATS*, PMLR 38:489-497.
