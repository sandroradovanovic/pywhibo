Bayesian network classifiers
============================

:class:`~pywhibo.WhiBoBayesClassifier` builds Bayesian network classifiers: the
class is a parent of every attribute, and the attributes may depend on each
other as well. Three sub-problems are components: how **numerical attributes**
are handled (discretized, or modelled by a class-conditional density), which
**structure** of attribute-to-attribute dependencies is learnt (naive Bayes,
selective naive Bayes, TAN, FAN, KDB, AODE), and how the conditional
probability tables are **estimated** (maximum likelihood, Laplace, Dirichlet,
m-estimate, back-off smoothing). Every combination is a valid classifier, so the
family spans the range from naive Bayes to AODE in single parameter changes.

.. contents:: On this page
   :local:
   :depth: 2


Overview
--------

The generic algorithm
~~~~~~~~~~~~~~~~~~~~~

A Bayesian network classifier predicts the class with the largest posterior

.. math::

   P(c \mid x) \;\propto\; P(c) \prod_{j} P(x_j \mid c, \mathrm{pa}_j)

where ``pa_j`` are the attribute parents of attribute ``j`` (none for naive
Bayes). Fitting follows three steps:

.. code-block:: text

   fit(X, y):
       for every numerical attribute:                        [discretization]
           find cut points (mdl, equal_width, equal_frequency)  -> discrete attribute
           or keep it numerical with a density (gaussian, kde)  -> class-only parent
       learn attribute parents among the discrete attributes   [structure]
       P(c) = relative class frequency
       for every discrete attribute:                          [parameter_estimation]
           estimate the table P(x_j | c, pa_j) from weighted counts
       for every density attribute: fit p(x_j | c)

   predict(x):
       log P(c) + sum_j log P(x_j | c, pa_j), normalised over classes
       (AODE: average of one model per super-parent)

The figure shows the structures learnt by the six structure components on the
iris data.

.. figure:: ../_static/figures/bayes/structures.png
   :alt: Network structures of naive Bayes, selective NB, TAN, KDB, FAN and AODE on iris.
   :width: 100%

   Structures on iris (equal-frequency bins). Grey arrows: the class is a parent
   of every attribute. Orange arrows: attribute dependencies. Selective naive
   Bayes dropped sepal length; FAN kept only the one significant edge of TAN;
   AODE averages one model per super-parent (one is drawn).

A minimal example
~~~~~~~~~~~~~~~~~

.. code-block:: python

   from sklearn.datasets import load_breast_cancer
   from sklearn.model_selection import cross_val_score
   from pywhibo import WhiBoBayesClassifier

   X, y = load_breast_cancer(return_X_y=True)
   for structure in ["naive_bayes", "tan", "aode"]:
       clf = WhiBoBayesClassifier(structure=structure, discretization="mdl")
       print(structure, cross_val_score(clf, X, y, cv=5).mean())
   # naive_bayes 0.946, tan 0.956, aode 0.956

   clf = WhiBoBayesClassifier(structure="tan").fit(X, y)
   print(clf.export_text())

Defaults: ``structure="naive_bayes"``, ``discretization="mdl"``,
``parameter_estimation="laplace"``.


Numerical attributes (``discretization``)
-----------------------------------------

Categorical attributes are used as they are. Numerical attributes are either
**discretized** into intervals, after which they are discrete attributes like
any other (they can have attribute parents and be parents), or **kept
numerical** with a class-conditional density, in which case they depend on the
class only.

Discretization
~~~~~~~~~~~~~~

``mdl`` (Fayyad & Irani, 1993), default
   Supervised and recursive: place the cut that minimises the class entropy of
   the two intervals, and keep it only when the information gain passes the
   minimum description length test

   .. math::

      \mathrm{Gain} > \frac{\log_2(N - 1) + \Delta}{N}, \qquad
      \Delta = \log_2(3^k - 2) - (k H - k_1 H_1 - k_2 H_2)

   (``k``, ``k1``, ``k2`` the number of classes present in the interval and its
   two halves, ``H`` their class entropies). Then recurse into both halves.
   *Gains*: few intervals exactly where the class changes, no parameter; an
   attribute unrelated to the class gets no cut at all (one interval), which
   acts as feature selection; the best default for naive Bayes, TAN, KDB and
   AODE (Dougherty, Kohavi & Sahami, 1995). *Drawbacks*: univariate, so an
   attribute that matters only in interaction with another (and has no marginal
   effect) gets no cut and is lost; coarse intervals can hide useful detail.

``equal_width``
   ``n_bins`` intervals of equal width between the smallest and largest
   training value (default 10; searched over 5, 10, 20). *Gains*: simple,
   unsupervised, keeps detail everywhere. *Drawbacks*: outliers stretch the
   range so most cases fall into a few bins; empty and nearly empty bins give
   unreliable probabilities.

``equal_frequency``
   ``n_bins`` intervals holding about the same (weighted) number of cases
   (default 10; searched over 5, 10, 20). Tied values are never split, so there
   may be fewer intervals. *Gains*: unsupervised, robust to outliers, every
   interval has enough cases; captures interactions that ``mdl`` misses
   because it ignores the class. *Drawbacks*: more intervals than needed, so
   larger tables, especially with attribute parents.

.. figure:: ../_static/figures/bayes/discretization.png
   :alt: Cut points of three discretization methods on iris petal length.
   :width: 90%

   Cut points (dashed) of the three methods on iris petal length. Equal width
   ignores where the cases are; equal frequency follows their density; MDL puts
   two cuts exactly between the classes.

Class-conditional densities
~~~~~~~~~~~~~~~~~~~~~~~~~~~

``gaussian`` (John & Langley, 1995)
   .. math::

      p(x_j \mid c) = \mathcal{N}(x_j;\, \mu_{jc},\, \sigma^2_{jc} + \epsilon)

   with weighted class means and variances and
   ``epsilon = var_smoothing * (largest attribute variance)`` (``var_smoothing``
   default 1e-9), exactly as :class:`~sklearn.naive_bayes.GaussianNB`.
   *Gains*: no information lost by binning, two parameters per class, smooth
   probabilities; good when attributes are roughly normal within each class.
   *Drawbacks*: a single bump per class cannot represent skewed or multi-modal
   distributions; outliers distort mean and variance; and the attribute can
   depend on the class only.

``kde`` (flexible Bayes; John & Langley, 1995)
   A Gaussian kernel density per class with Silverman's rule-of-thumb
   bandwidth:

   .. math::

      p(x_j \mid c) = \frac{1}{n_c} \sum_{i:\, y_i = c} \frac{1}{h}\,
      \varphi\!\left(\frac{x_j - x_{ij}}{h}\right), \qquad
      h = 1.06\, \hat\sigma_{jc}\, n_c^{-1/5}

   (weighted by ``sample_weight``). *Gains*: represents any shape, including
   multi-modal classes. *Drawbacks*: stores every training value and evaluates
   all of them at prediction, so it is slow for large data; Silverman's
   bandwidth oversmooths strongly multi-modal data; class-only dependence as for
   ``gaussian``.

.. figure:: ../_static/figures/bayes/densities.png
   :alt: Gaussian and kernel density estimates of a bimodal class.
   :width: 90%

   Class 1 is bimodal. The Gaussian density spreads one bump over both modes,
   the kernel density follows them.

.. list-table:: Handling numerical attributes
   :header-rows: 1
   :widths: 20 18 22 40

   * - Component
     - Supervised
     - Can join dependencies
     - Best for
   * - ``mdl``
     - yes
     - yes
     - default; TAN, KDB, AODE
   * - ``equal_width``
     - no
     - yes
     - roughly uniform attributes without outliers
   * - ``equal_frequency``
     - no
     - yes
     - skewed attributes, interactions without marginal effects
   * - ``gaussian``
     - -
     - no (class only)
     - normal-like attributes, naive Bayes, small data
   * - ``kde``
     - -
     - no (class only)
     - multi-modal attributes, naive Bayes on moderate data

**How to choose**: ``mdl`` unless you have a reason otherwise. ``gaussian`` to
reproduce Gaussian naive Bayes or when attributes are normal within classes;
``kde`` for multi-modal attributes; ``equal_frequency`` when interactions
matter more than marginal effects.


.. _bayes-mixed-data:

Mixed numerical and categorical data
------------------------------------

Real tables mix categorical columns (colour, region, product type) and numerical
ones (age, income). The classifier handles both in one model:

* **Which columns are categorical.** ``categorical_features="auto"`` (default)
  treats object, string, category and boolean columns of a pandas DataFrame as
  categorical; NumPy arrays are numerical. Alternatively pass a boolean mask,
  column indices or column names. Categories are stored in ``categories_``.
* **How numerical columns enter the network.** The ``discretization``
  component applies to *every* numerical column:

  - with ``mdl``, ``equal_width`` or ``equal_frequency`` the numerical columns
    become discrete attributes, and the structure component can make them
    parents and children of categorical attributes and of each other (TAN, FAN,
    KDB, AODE);
  - with ``gaussian`` or ``kde`` the numerical columns are modelled by
    densities and **depend on the class only**: the structure is learnt among
    the categorical attributes, and numerical columns can be neither parents
    nor children. With only numerical columns, TAN, FAN, KDB and AODE then
    reduce to naive Bayes.

This choice matters whenever the class depends on combinations of a
categorical and a numerical attribute. The example below has the interactions
"red and young", "blue and old" and "size L and high income":

.. code-block:: python

   import numpy as np
   import pandas as pd

   rng = np.random.default_rng(0)
   n = 1000
   df = pd.DataFrame({
       "colour": rng.choice(["red", "green", "blue"], n),
       "size": rng.choice(["S", "M", "L"], n),
       "age": rng.integers(18, 80, n).astype(float),
       "income": rng.lognormal(10, 0.5, n).round(-2),
   })
   y = (((df["colour"] == "red") & (df["age"] < 40))
        | ((df["colour"] == "blue") & (df["age"] >= 60))
        | ((df["size"] == "L") & (df["income"] > 30000))).astype(int).to_numpy()

   clf = WhiBoBayesClassifier(structure="tan", discretization="mdl").fit(df, y)
   print(clf.categorical_features_)     # [ True  True False False]
   print(clf.cut_points_)               # [None, None, array([39.5, 59.5]), array([30350.])]
   print(clf.export_text())

.. code-block:: text

   Bayesian network classifier: class -> every attribute (2 classes)
   Attribute dependencies:
     colour -> age  (weight 0.419)
     colour -> income  (weight 0.048)
     income -> size  (weight 0.111)
   Attributes:
     colour | class: categorical {blue, green, red}; table 2 x 1 x 3
     size | class, income: categorical {L, M, S}; table 2 x 2 x 3
     age | class, colour: 3 intervals (cuts 39.5, 59.5); table 2 x 3 x 3
     income | class, colour: 2 intervals (cuts 3.04e+04); table 2 x 3 x 2

MDL found the cuts of the generating rules (ages 40 and 60, income 30,000), and
TAN linked age to colour and size to income. With ``discretization="gaussian"``
the same TAN can only link colour and size, and age and income stay
class-only:

.. figure:: ../_static/figures/bayes/mixed_data.png
   :alt: Accuracy of structures and discretizations on mixed data.
   :width: 90%

   5-fold cross-validation on the mixed data above. With densities (``gaussian``,
   ``kde``) every structure stays at naive Bayes accuracy (about 0.74), because
   numerical attributes cannot join dependencies. With ``mdl`` the dependent
   structures reach 0.998. Naive Bayes cannot represent the interactions
   whatever the discretization.

**Recommendation for mixed data**: use ``discretization="mdl"`` with TAN, KDB or
AODE, so numerical and categorical attributes can depend on each other. Use
``gaussian``/``kde`` with naive Bayes when the attributes are close to
independent given the class, or when the numerical attributes are normal and
there are no interactions to capture. If an interaction has no marginal effect
(MDL finds no cut), try ``equal_frequency``.

Missing values (``NaN`` or ``None``) are allowed in both kinds of columns: they
are left out when counting, and a missing attribute is marginalised out at
prediction (its factor is dropped). When an attribute is known but one of its
attribute parents is missing, ``P(x | c)`` is used instead of
``P(x | c, parents)``, which approximates exact marginalisation. Categories
not seen in training are treated as missing.


Structure (``structure``)
-------------------------

The structure component decides the attribute parents. Dependencies are learnt
among *discrete* attributes only (categorical or discretized).

``naive_bayes`` (Duda & Hart, 1973; Langley, Iba & Thompson, 1992), default
   No attribute parents: attributes are independent given the class.

   *Gains*: fast (one pass of counting), few parameters, robust on small data and
   with many attributes; often competitive in accuracy even when the
   independence assumption is false, because classification needs only the
   right ranking of classes. *Drawbacks*: redundant attributes are counted
   twice, which makes probabilities overconfident; cannot represent
   interactions (XOR-like patterns).

``selective_nb`` (Langley & Sage, 1994)
   Naive Bayes over a subset of attributes chosen by forward selection: starting
   from the class prior, add the attribute that most increases the
   leave-one-out accuracy, while the accuracy strictly improves. Leave-one-out
   uses Laplace estimates for discrete attributes and in-sample Gaussian
   densities for numerical ones. Dropped attributes are shown as ``None`` in
   ``structure_``.

   *Gains*: removes redundant and irrelevant attributes, the main weakness of
   naive Bayes; smaller, more interpretable models. *Drawbacks*: greedy and
   univariate in its first step: if no single attribute helps on its own (pure
   interactions), nothing is selected and the model predicts the class prior
   (this happens on the mixed data above).

``tan`` (Tree-Augmented Naive Bayes; Friedman, Geiger & Goldszmidt, 1997)
   Each attribute gets at most one attribute parent. The weights of a complete
   graph over the discrete attributes are their conditional mutual information
   given the class,

   .. math::

      I(X_i; X_j \mid C) = \sum_{x_i, x_j, c} P(x_i, x_j, c)
      \log_2 \frac{P(x_i, x_j \mid c)}{P(x_i \mid c) P(x_j \mid c)}

   and a maximum spanning tree (Chow & Liu, 1968), directed away from the first
   attribute, gives the parents. *Gains*: captures the strongest pairwise
   dependencies at a modest cost (quadratic in the number of attributes); often
   clearly more accurate than naive Bayes. *Drawbacks*: a spanning tree always
   connects every attribute, so weak, spurious dependencies are added too; each
   edge multiplies a table by the parent's number of values, which needs data.

``fan`` (Forest-Augmented Naive Bayes; Lucas, 2004)
   TAN restricted to significant dependencies: an edge enters the spanning
   forest only when the likelihood-ratio test

   .. math:: G = 2 N \ln 2 \; I(X_i; X_j \mid C) \sim \chi^2_{(r_i - 1)(r_j - 1) K}

   rejects conditional independence at level ``fan_alpha`` (default 0.05;
   searched over 0.01, 0.05, 0.1). *Gains*: between naive Bayes and TAN: only
   dependencies the data support; fewer parameters on small data. *Drawbacks*:
   on small data few edges pass and it behaves like naive Bayes; one more
   parameter.

``kdb`` (k-Dependence Bayesian classifier; Sahami, 1996)
   Attributes are ranked by mutual information with the class, ``I(X; C)``. Each
   attribute takes as parents the (at most) ``kdb_k`` earlier-ranked attributes
   with the highest ``I(X_i; X_j | C)`` (default ``kdb_k=2``; searched over 1, 2,
   3; ``kdb_k=0`` is naive Bayes). *Gains*: a dial between naive Bayes (k = 0)
   and richer networks; k >= 2 captures three-way interactions TAN cannot.
   *Drawbacks*: table size grows exponentially with k (product of the parents'
   numbers of values), so large k overfits unless data are plentiful and the
   attributes coarsely discretized; parents are always added, significant or
   not.

``aode`` (Averaged One-Dependence Estimators; Webb, Boughton & Wang, 2005)
   No structure search. For every discrete attribute ``p`` (a *super-parent*) a
   one-dependence model is built in which all other attributes depend on the
   class and on ``p``, and the models are averaged:

   .. math::

      P(c, x) \approx \frac{1}{|S(x)|} \sum_{p \in S(x)} P(c, x_p)
      \prod_{j \neq p} P(x_j \mid c, x_p)

   ``S(x)`` holds the super-parents whose value in ``x`` occurs at least
   ``aode_min_frequency`` times in training (default 1; searched over 1, 30);
   a query without any falls back to naive Bayes. Density attributes contribute
   their class-only factor to every model. *Gains*: among the most accurate
   Bayesian classifiers on many data sets, with no structure search and low
   variance (averaging); robust choice when you do not want to tune.
   *Drawbacks*: one model per attribute, so memory and prediction time grow
   quadratically with the number of attributes; no single network to read
   (``structure_`` shows ``<super-parent>`` for every attribute).

.. list-table:: Structures
   :header-rows: 1
   :widths: 16 22 20 42

   * - Structure
     - Attribute parents
     - Cost
     - Use it for
   * - ``naive_bayes``
     - none
     - lowest
     - small data, many attributes, a baseline
   * - ``selective_nb``
     - none, subset of attributes
     - leave-one-out search
     - redundant or irrelevant attributes
   * - ``tan``
     - at most 1 (spanning tree)
     - quadratic in attributes
     - pairwise dependencies; a strong default
   * - ``fan``
     - at most 1 (significant only)
     - as TAN
     - small data, only real dependencies
   * - ``kdb``
     - at most ``kdb_k``
     - grows with ``kdb_k``
     - higher-order interactions, large data
   * - ``aode``
     - every attribute as super-parent, averaged
     - quadratic memory
     - accuracy without tuning

**How to choose**: start with ``tan`` or ``aode`` and ``mdl`` discretization;
``naive_bayes`` for very small data or as a baseline; ``selective_nb`` when many
attributes are redundant; ``kdb`` with ``kdb_k`` 2-3 on large data with
higher-order interactions; ``fan`` when TAN overfits.

A callable ``structure(context) -> Structure`` (see the component signatures in
``pywhibo.bayes``) can define its own parents; numerical density attributes
must not get attribute parents (``ValueError`` otherwise).


Parameter estimation (``parameter_estimation``)
-----------------------------------------------

The parameter estimation component turns the weighted counts ``N(x_j, c, pa)``
into the probability tables ``P(x_j | c, pa)``. With attribute parents many
parent configurations are rare, so smoothing matters most for TAN, KDB and
AODE. The class prior ``P(c)`` is always the (weighted) relative frequency.
Below ``N_pa`` is the number of cases in a class/parent configuration and ``r``
the number of values of the attribute.

``laplace`` (default)
   .. math:: \hat P = \frac{N + 1}{N_{pa} + r}

   *Gains*: never zero; parameter-free; reproduces
   :class:`~sklearn.naive_bayes.CategoricalNB` with ``alpha=1``. *Drawbacks*:
   with many values and few cases it pulls strongly towards uniform.

``mle`` (maximum likelihood)
   .. math:: \hat P = \frac{N}{N_{pa}}

   Empty configurations are uniform. *Gains*: unbiased with large counts.
   *Drawbacks*: a single unseen value gives probability 0, and the whole class
   posterior becomes 0 (log of zero is floored at 1e-300): never use it with
   small data or many parents.

``dirichlet`` (Lidstone; Heckerman, Geiger & Chickering, 1995)
   .. math:: \hat P = \frac{N + \alpha}{N_{pa} + \alpha r}

   ``alpha`` (default 1.0, which equals Laplace; searched over 0.1, 0.5, 1.0).
   *Gains*: smaller ``alpha`` trusts the data more; tune it to the data size.

``m_estimate`` (Cestnik, 1990)
   .. math:: \hat P = \frac{N + m\, P(x)}{N_{pa} + m}

   Shrinks towards the attribute's marginal ``P(x)`` (Laplace-estimated) with
   weight ``m`` (default 1.0; searched over 0.5, 1, 2, 5). *Gains*: the prior is
   informed by the data, not uniform; sensible for attributes with uneven value
   frequencies.

``backoff`` (Friedman, Geiger & Goldszmidt, 1997)
   .. math:: \hat P = \frac{N + n_0\, P(x \mid c)}{N_{pa} + n_0}

   Shrinks each conditional table towards the naive-Bayes estimate ``P(x | c)``
   (Laplace-estimated) with strength ``n0`` (default 5.0; searched over 1, 5,
   10). *Gains*: in rare parent configurations the model falls back to naive
   Bayes instead of to uniform, which is what makes TAN robust; the TAN
   preset uses it. *Drawbacks*: for attributes without parents it reduces to a
   mixture of the counts and their own Laplace estimate.

.. figure:: ../_static/figures/bayes/smoothing.png
   :alt: Five estimates of a four-valued attribute from four cases.
   :width: 90%

   Estimates of a four-valued attribute from 4 cases in one parent
   configuration. MLE gives zero to unseen values; Laplace pulls towards
   uniform; a small Dirichlet ``alpha`` stays near the data; back-off pulls
   towards ``P(x | c)`` (black marks).

**How to choose**: ``laplace`` for naive Bayes; ``backoff`` for TAN, FAN and KDB;
tune ``dirichlet`` or ``m_estimate`` when probabilities (log loss) matter;
avoid ``mle`` except with large counts.


Interactions between components
-------------------------------

* **Densities exclude dependencies.** With ``gaussian`` or ``kde``, numerical
  attributes depend on the class only; dependency structures work among the
  categorical attributes. On purely numerical data TAN, FAN, KDB and AODE then
  equal naive Bayes (see :ref:`bayes-mixed-data`).
* **Discretization granularity and parents.** Every attribute parent multiplies
  the table size by its number of values. Coarse supervised cuts (``mdl``) keep
  TAN/KDB tables small; ``equal_width``/``equal_frequency`` with many bins and
  ``kdb_k >= 2`` need a lot of data and strong smoothing.
* **MDL can remove attributes.** An attribute with no cut has one interval and
  carries no information; this is good for irrelevant attributes but loses
  attributes that only matter in interaction.
* **Smoothing for dependent structures.** ``mle`` with TAN/KDB/AODE yields zero
  probabilities in rare configurations; use ``backoff`` or ``laplace``.
* **Selective naive Bayes and interactions.** Forward selection may select no
  attribute when the class depends only on interactions.
* **AODE and super-parent frequency.** ``aode_min_frequency=30`` (Webb et al.'s
  choice) skips super-parent values that are too rare to give reliable
  estimates.
* **Errors.** Unknown component names raise ``ValueError`` listing the available
  components; ``n_bins`` must be an integer >= 2, ``kdb_k`` an integer >= 0,
  ``fan_alpha`` in (0, 1), and ``alpha``, ``m``, ``n0``, ``var_smoothing``,
  ``aode_min_frequency`` non-negative. A string column in a NumPy array raises
  ``ValueError``; pass a DataFrame or declare it in ``categorical_features``.

The estimator is a classifier only.


Reproducing known algorithms
----------------------------

**scikit-learn.** Two equivalences hold exactly (same probabilities):

.. code-block:: python

   import numpy as np
   from sklearn.naive_bayes import CategoricalNB, GaussianNB

   a = WhiBoBayesClassifier(discretization="gaussian").fit(X, y).predict_proba(X)
   b = GaussianNB().fit(X, y).predict_proba(X)
   print(np.allclose(a, b))   # True

   rng = np.random.RandomState(0)
   C = rng.randint(0, 4, (300, 5))
   yc = (C[:, 0] + C[:, 1] > 3).astype(int)
   a = WhiBoBayesClassifier(categorical_features=np.ones(5, bool)).fit(C, yc).predict_proba(C)
   b = CategoricalNB(alpha=1).fit(C, yc).predict_proba(C)
   print(np.allclose(a, b))   # True

``discretization="gaussian"`` with naive Bayes reproduces
:class:`~sklearn.naive_bayes.GaussianNB` (including ``var_smoothing``), and
categorical naive Bayes with ``parameter_estimation="laplace"`` reproduces
:class:`~sklearn.naive_bayes.CategoricalNB` with ``alpha=1`` (with
``"dirichlet"``, any ``alpha``).

**Presets.** :meth:`~pywhibo.WhiBoBayesClassifier.from_preset` gives the
classic classifiers, all with MDL discretization (keyword arguments override):

.. list-table:: Presets (breast cancer, 5-fold CV)
   :header-rows: 1
   :widths: 18 22 22 16 22

   * - Preset
     - Structure
     - Estimation
     - Accuracy
     - Fit + predict (s, 5 folds)
   * - ``naive_bayes``
     - ``naive_bayes``
     - ``laplace``
     - 0.946
     - 0.15
   * - ``selective_nb``
     - ``selective_nb``
     - ``laplace``
     - 0.944
     - 0.16
   * - ``tan``
     - ``tan``
     - ``backoff``
     - 0.951
     - 0.25
   * - ``kdb1``
     - ``kdb``, k = 1
     - ``laplace``
     - 0.951
     - 0.25
   * - ``kdb2``
     - ``kdb``, k = 2
     - ``laplace``
     - 0.953
     - 0.25
   * - ``aode``
     - ``aode``
     - ``laplace``
     - 0.956
     - 0.47

For comparison, Gaussian naive Bayes (``discretization="gaussian"``) reaches
0.939 on the same data.

**Approximations.** Missing attribute parents fall back to ``P(x | c)`` instead
of exact marginalisation. Selective naive Bayes uses in-sample Gaussian
densities in its leave-one-out estimate for numerical density attributes. The
``kde`` bandwidth is Silverman's rule of thumb, not cross-validated.


Practical guidance
------------------

Data preparation
~~~~~~~~~~~~~~~~

* Pass a pandas DataFrame with categorical columns as object, string or
  category dtype; no encoding or scaling is needed. With NumPy arrays declare
  the categorical columns (``categorical_features=[0, 1]``).
* Missing values need no imputation (see above).
* Integer-coded categorical columns in a DataFrame are numerical by default;
  declare them in ``categorical_features`` if they are codes.
* ``sample_weight`` is supported in counts, cut points and densities.

Speed and memory
~~~~~~~~~~~~~~~~

* Naive Bayes and selective NB are linear in rows and attributes.
* TAN, FAN and KDB compute ``I(X_i; X_j | C)`` for all pairs of discrete
  attributes: quadratic in the number of attributes.
* AODE stores one table per pair of attributes and evaluates all super-parents
  at prediction.
* ``kde`` stores all training values of each numerical attribute and is the
  slowest at prediction.

Inspecting the model
~~~~~~~~~~~~~~~~~~~~

* :meth:`~pywhibo.WhiBoBayesClassifier.export_text` prints the dependencies
  (with their conditional mutual information as weight) and, per attribute, its
  parents, its values or cut points, the table shape, or the density
  parameters.
* ``structure_`` maps every attribute to its attribute parents (``None`` if
  not used); ``edges_`` lists ``(parent, child, weight)``;
  ``super_parents_`` lists AODE's super-parents.
* ``cut_points_``, ``categories_``, ``categorical_features_`` and
  ``class_log_prior_`` describe the data handling.
* :func:`~pywhibo.describe` lists the components.

.. code-block:: python

   clf = WhiBoBayesClassifier(structure="tan", discretization="gaussian").fit(df, y)
   print(clf.structure_)   # {'colour': [], 'size': ['colour'], 'age': [], 'income': []}
   print(clf.export_text())

Searching the component space
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

:func:`~pywhibo.bayes_component_grid` returns 5 discretizations x 6 structures x
5 estimators = 150 algorithms, small enough for an exhaustive grid search on
moderate data:

.. code-block:: python

   from sklearn.model_selection import GridSearchCV
   from pywhibo import bayes_component_grid

   search = GridSearchCV(WhiBoBayesClassifier(), bayes_component_grid(), cv=5).fit(df, y)
   print(search.best_params_)

:class:`~pywhibo.ComponentSearchCV` additionally searches the component
parameters (``n_bins``, ``kdb_k``, ``fan_alpha``, ``aode_min_frequency``,
``alpha``, ``m``, ``n0``):

.. code-block:: python

   from pywhibo import ComponentSearchCV

   search = ComponentSearchCV(WhiBoBayesClassifier(), population_size=8,
                              n_generations=4, cv=5, random_state=0).fit(df, y)
   print(search.describe())

Common errors and surprises
~~~~~~~~~~~~~~~~~~~~~~~~~~~

* *TAN equals naive Bayes*: all attributes are numerical and the discretization
  is ``gaussian`` or ``kde``.
* *Selective naive Bayes predicts one class*: no single attribute improved the
  leave-one-out accuracy.
* *Probabilities of exactly 0 or 1*: ``mle`` estimation with unseen values.
* ``ValueError: could not convert string to float``: a string column in a NumPy
  array; pass a DataFrame or set ``categorical_features``.
* *An attribute shows "1 intervals"*: MDL found no informative cut; the
  attribute is effectively ignored.


References
----------

* Cestnik, B. (1990). Estimating probabilities: a crucial task in machine
  learning. *ECAI*, pp. 147-149.
* Chow, C., Liu, C. (1968). Approximating discrete probability distributions
  with dependence trees. *IEEE Transactions on Information Theory* 14:462-467.
* Dougherty, J., Kohavi, R., Sahami, M. (1995). Supervised and unsupervised
  discretization of continuous features. *ICML*, pp. 194-202.
* Duda, R. O., Hart, P. E. (1973). *Pattern Classification and Scene
  Analysis*. Wiley.
* Fayyad, U. M., Irani, K. B. (1993). Multi-interval discretization of
  continuous-valued attributes for classification learning. *IJCAI*,
  pp. 1022-1027.
* Friedman, N., Geiger, D., Goldszmidt, M. (1997). Bayesian network
  classifiers. *Machine Learning* 29:131-163.
* Heckerman, D., Geiger, D., Chickering, D. M. (1995). Learning Bayesian
  networks: the combination of knowledge and statistical data. *Machine
  Learning* 20:197-243.
* John, G. H., Langley, P. (1995). Estimating continuous distributions in
  Bayesian classifiers. *UAI*, pp. 338-345.
* Langley, P., Iba, W., Thompson, K. (1992). An analysis of Bayesian
  classifiers. *AAAI*, pp. 223-228.
* Langley, P., Sage, S. (1994). Induction of selective Bayesian classifiers.
  *UAI*, pp. 399-406.
* Lucas, P. J. F. (2004). Restricted Bayesian network structure learning. In
  *Advances in Bayesian Networks*, Studies in Fuzziness and Soft Computing 146,
  Springer, pp. 217-234.
* Sahami, M. (1996). Learning limited dependence Bayesian classifiers. *KDD*,
  pp. 335-338.
* Webb, G. I., Boughton, J. R., Wang, Z. (2005). Not so naive Bayes: aggregating
  one-dependence estimators. *Machine Learning* 58:5-24.


Component reference
-------------------

.. include:: ../generated/components_bayes.rst
