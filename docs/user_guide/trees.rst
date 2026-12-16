Decision trees
==============

:class:`~pywhibo.WhiBoTreeClassifier` and :class:`~pywhibo.WhiBoTreeRegressor`
implement the *generic decision tree* (GDT) of Delibasic et al. (2011). Tree
induction is cut into sub-problems (remove insignificant attributes, create a
split, evaluate a split, stop, prune, ...) and every sub-problem is solved by a
*reusable component* chosen by name through one estimator parameter. ID3, C4.5,
CART, CHAID and many later trees are particular assignments of components to
sub-problems, and every other assignment is a valid tree as well.

This page explains every component: how it works, what you gain and lose by
using it, its parameters, and how components interact. The complete list, with
one line per component, is in the :ref:`tree-component-reference` at the end.

.. contents:: On this page
   :local:
   :depth: 2


Overview
--------

The generic algorithm
~~~~~~~~~~~~~~~~~~~~~

A tree is grown top-down from the root, which holds all training cases. For
every node the estimator runs the same sequence of sub-problems:

1. **Stop criteria.** The node becomes a leaf if it is too small
   (``min_samples_split``), too deep (``max_depth``), pure (a single class, or a
   majority share of at least ``max_purity``), or if the best-first growth has
   reached ``max_leaf_nodes``.
2. **Remove insignificant attributes** (``remove_insignificant``). Optionally,
   only attributes significantly associated with the class *in this node* are
   kept.
3. **Select attribute** (``attribute_selection``). Optionally, the attribute is
   chosen before its split point (QUEST, conditional inference trees) or a
   random subset of attributes is drawn (Random Forest).
4. **Create split.** For each remaining attribute, candidate splits are built
   by ``numerical_split`` (numerical attributes) or ``categorical_split``
   (categorical attributes). With ``oblique_split``, a hyperplane over the
   numerical attributes is also proposed (:ref:`tree-oblique-splits`).
5. **Evaluate split** (``split_evaluation``; ``criterion`` for the regressor).
   Every candidate is scored, and the highest score wins. Ties (equal up to a
   relative tolerance of :math:`10^{-9}`) go to the attribute with the lowest
   index. The split is rejected if its score is not above ``min_gain``, if a
   branch would get fewer than ``min_samples_leaf`` cases, or (with
   ``stop_alpha``) if its branch x class table is not significant.
6. **Handle missing values** (``missing_values``). The cases are routed to the
   children; cases whose split value is missing are imputed, sent to the
   largest branch, split fractionally (C4.5) or routed by surrogate splits
   (CART).

Steps 1-6 are repeated for every child. When no node can be split any more, the
whole tree is **pruned** (``pruning``) and every leaf is **labelled**
(``leaf_label``): it gets class probabilities, or a small model fitted on its
cases.

.. figure:: ../_static/figures/trees/gdt_flow.png
   :alt: Flow chart of the generic decision tree. A node passes the stop
         criteria, attribute removal, attribute selection, split creation,
         split evaluation and missing value routing, and every child is grown
         again; afterwards the tree is pruned and the leaves are labelled.
   :width: 95%

   The generic decision tree. Blue boxes run for every node during growth,
   orange boxes once for the grown tree. The parameter that selects the
   component of each step is given in brackets.

The tree is grown from per-case *statistics*: weighted class indicators for
classification and :math:`(w, wy, wy^2)` for regression. Split creation and
split evaluation components only see these statistics, so the same generic
algorithm serves both estimators, and ``sample_weight`` and ``class_weight``
enter every component through the weighted counts.

A minimal example
~~~~~~~~~~~~~~~~~

.. code-block:: python

   from sklearn.datasets import load_breast_cancer
   from sklearn.model_selection import cross_val_score
   from pywhibo import WhiBoTreeClassifier

   X, y = load_breast_cancer(return_X_y=True)

   # C4.5 rebuilt from components, and one parameter changed
   c45 = WhiBoTreeClassifier.from_preset("c45")
   c45_distance = WhiBoTreeClassifier.from_preset("c45", split_evaluation="distance")

   for name, clf in [("c45", c45), ("c45 + Mantaras distance", c45_distance)]:
       print(name, cross_val_score(clf, X, y, cv=5).mean().round(3))

   clf = WhiBoTreeClassifier(split_evaluation="gain_ratio", categorical_split="multiway",
                             pruning="error_based", min_samples_leaf=2).fit(X, y)
   print(clf.get_n_leaves(), clf.get_depth())
   print(clf.export_text()[:300])

``from_preset("c45")`` and the explicit parameters in the last call build the
same algorithm. Every component parameter also accepts a callable with the
component's signature, see :doc:`custom_components`.


Remove insignificant attributes
-------------------------------

``remove_insignificant=None`` (default) or ``"chi2_anova"``.

**How it works.** At every node, each candidate attribute is tested for
association with the class on the node's cases: categorical attributes with
Pearson's chi-square test of the category x class table, numerical attributes
with the one-way ANOVA F test of the attribute's means across the classes (Loh
& Shih, 1997). Only attributes with a p-value below ``ria_alpha`` (default
0.05) remain candidates for the split. If none passes, the most significant
attribute is kept (``fallback="best"``), so the filter alone never stops
growth.

For finer control pass a ``pywhibo.tree.SignificanceFilter`` object
instead of the name:

* ``SignificanceFilter(alpha=0.01)``: a stricter threshold;
* ``SignificanceFilter(remove_fraction=0.4)``: drop the 40 % least significant
  attributes at every node, whatever their p-values (the 40/60/80 % experiments
  of the WhiBo papers);
* ``SignificanceFilter(keep_best_only=True)``: keep only the single most
  significant attribute;
* ``SignificanceFilter(fallback="none")``: if no attribute is significant, the
  node becomes a leaf (a significance-based stop criterion).

.. code-block:: python

   from sklearn.datasets import load_breast_cancer
   from pywhibo import WhiBoTreeClassifier
   from pywhibo.tree import SignificanceFilter

   X, y = load_breast_cancer(return_X_y=True)
   for ria in [None, "chi2_anova", SignificanceFilter(remove_fraction=0.6),
               SignificanceFilter(alpha=0.001, fallback="none")]:
       clf = WhiBoTreeClassifier(remove_insignificant=ria).fit(X, y)
       print(repr(ria), clf.get_n_leaves())

**What you gain.** Fewer attributes per node means a faster split search and
less chance of picking an attribute that only looks good by accident in a
small node, which can make deep nodes more stable. With ``fallback="none"``
the filter is also a pre-pruning rule. Whether it helps depends on the data,
which is why it is one of the four sub-problems of
:func:`~pywhibo.tree_component_grid`.

**Drawbacks and pitfalls.**

* The ANOVA F test only sees differences of class *means*. A numerical
  attribute whose classes differ in spread or in a non-monotone way (class 1
  at both ends of the range) can be removed even though a threshold split on
  it would be excellent.
* The tests assume reasonably large samples; in small nodes nearly every
  attribute becomes "insignificant" and only the fallback keeps growth going.
* With many attributes and ``alpha=0.05`` several useless attributes pass by
  chance (no multiple-testing correction). Use ``attribute_selection="ctree"``
  if you want a Bonferroni-corrected test.

Sensible values: ``ria_alpha`` in 0.01-0.1 (searched values 0.01, 0.05, 0.1);
``remove_fraction`` 0.4-0.8.


Select attribute
----------------

``attribute_selection=None`` (default), ``"significance"``, ``"guide"``,
``"ctree"``, ``"permutation"`` or ``"random"``. It runs after
``remove_insignificant``, on the attributes that filter kept.

``None``: joint search
   Every attribute and every split point are searched jointly, and the best
   (attribute, split) pair wins. This is what ID3, C4.5 and CART do. It finds
   the split with the best score, but it is *biased* towards attributes that
   offer many candidate splits (many distinct values or categories), because
   the maximum over more candidates is larger even when the attribute is
   unrelated to the class.

``"significance"`` (QUEST)
   The attribute with the smallest p-value (chi-square for categorical, ANOVA
   F for numerical attributes) is chosen first; the split point is then
   searched on that attribute only, with the configured split evaluation
   (Loh & Shih, 1997; Loh, 2002). Separating *which* attribute from *where*
   removes the selection bias, and the split search is done on one attribute
   instead of all, which is faster. The price: the chosen attribute is the one
   with the strongest *mean* difference, not necessarily the one with the best
   split, so trees can be slightly less accurate on data where the best split
   is non-monotone.

``"guide"`` (GUIDE's curvature tests; Loh, 2002, 2009)
   Every numerical attribute is cut into four groups at its sample quartiles
   (an attribute with at most four distinct values keeps its values;
   categorical attributes keep their categories; missing values form a group
   of their own), and a chi-square test of the group x class table gives its
   p-value. The attribute with the smallest p-value is split, at the split
   point found by the split components. Because every attribute is reduced to
   a few groups, attributes with many values have no advantage (see the figure
   below), and unlike the ANOVA F test of ``"significance"`` the test also
   detects non-monotone relations ("curvature"). For the regressor the class
   is replaced by the sign of the residual from the node mean (Loh, 2002).
   GUIDE's pairwise interaction tests and its bootstrap bias calibration are
   not included.

``"ctree"`` (conditional inference trees)
   As ``"significance``, but the p-values are Bonferroni-adjusted,
   :math:`\min(1, m\,p)` for :math:`m` candidate attributes, and the node
   becomes a leaf when even the best adjusted p-value is not below
   ``selection_alpha`` (default 0.05). This builds statistically motivated
   stopping into the tree, so ``ctree`` trees usually need no pruning and are
   small. Hothorn, Hornik & Zeileis (2006) use permutation tests; pywhibo uses
   the chi-square and ANOVA F tests instead.

``"permutation"`` (permutation tests; Frank & Witten, 1998)
   For each attribute, the best split score (by ``split_evaluation``) is
   compared with the best scores after randomly permuting the class labels of
   the node ``n_permutations`` times (default 99); the p-value is the share of
   permutations that score at least as well, :math:`(1 + \#\{\text{perm}
   \ge \text{observed}\}) / (n_\text{perm} + 1)`. The attribute with the
   smallest p-value is split; when that p-value is not below
   ``selection_alpha`` the node becomes a leaf. This turns *any* split
   evaluation into an unbiased one with a significance stop, and the test is
   exact at small nodes where chi-square approximations fail. The price is
   computation: up to ``n_permutations`` split searches per attribute and
   node. An attribute stops being permuted as soon as it cannot become
   significant, which saves most of the work on noise attributes. The smallest
   possible p-value is :math:`1/(n_\text{perm}+1)`, so ``n_permutations`` must
   be at least :math:`1/\alpha` (checked at fit time). Set ``random_state``
   for reproducible trees.

``"random"`` (random subspace, Random Forest)
   A random subset of ``max_features`` attributes is drawn at every node and
   the split is searched among them only. ``max_features`` accepts an int, a
   fraction of the attributes, ``"sqrt"`` or ``"log2"``; ``None`` means
   ``"sqrt"``. A single random tree is less accurate than a full tree, but
   random trees are diverse, which is what an ensemble needs (see
   :doc:`ensembles`). Set ``random_state`` for reproducible trees.

.. code-block:: python

   from sklearn.datasets import load_breast_cancer
   from pywhibo import WhiBoTreeClassifier

   X, y = load_breast_cancer(return_X_y=True)
   ctree = WhiBoTreeClassifier(attribute_selection="ctree", selection_alpha=0.01).fit(X, y)
   rf_tree = WhiBoTreeClassifier(attribute_selection="random", max_features=0.3,
                                 random_state=0).fit(X, y)
   print(ctree.get_n_leaves(), rf_tree.get_n_leaves())

   guide = WhiBoTreeClassifier(attribute_selection="guide", pruning="optimal_size",
                               random_state=0).fit(X, y)
   perm = WhiBoTreeClassifier(attribute_selection="permutation", split_evaluation="gain_ratio",
                              random_state=0).fit(X, y)  # unbiased gain ratio with a stop

.. figure:: ../_static/figures/trees/selection_bias.png
   :alt: Bar chart of how often each of four noise attributes (2, 4 and 10 values,
         continuous) is chosen at the root; the joint search picks the continuous
         attribute 65 percent of the time, the significance, guide and permutation
         selections stay near one quarter each.
   :width: 90%

   Selection bias on pure noise (no attribute is related to the class). The
   joint search (``None``, Gini) chooses the continuous attribute in about two
   thirds of the data sets and the two-valued one almost never, simply because
   the continuous attribute offers more cut points. ``significance``,
   ``guide`` and ``permutation`` choose each attribute about equally often.
   (For this figure the permutation stop was switched off; with it, the trees
   on noise are mostly single leaves.)

.. list-table:: Choosing the attribute selection
   :header-rows: 1
   :widths: 18 27 27 28

   * - Component
     - Gain
     - Cost
     - Use it when
   * - ``None``
     - Best split by the evaluation measure
     - Bias towards many-valued attributes; full search per node
     - Default; attributes of similar type and cardinality
   * - ``"significance"``
     - Unbiased attribute choice; one split search per node
     - Misses non-monotone relations
     - Mixed attributes with very different numbers of values or categories
   * - ``"guide"``
     - Unbiased; detects non-monotone relations; one split search per node
     - Coarse (quartile) test; no interaction tests
     - Mixed attributes; the GUIDE family of algorithms
   * - ``"permutation"``
     - Makes any split evaluation unbiased; exact significance stop
     - Many extra split searches (slowest)
     - Small or medium data where an unbiased, self-stopping tree matters
   * - ``"ctree"``
     - Unbiased, built-in significance stop, small trees
     - Can stop early on weak signals
     - Interpretability matters; you do not want a separate pruning step
   * - ``"random"``
     - Diversity, speed
     - Single trees are weaker
     - Building ensembles


Create split
------------

Split creation turns one attribute into *candidate splits*. Numerical and
categorical attributes have separate components, and both parameters accept a
single name, a callable, or a list of these; with a list, the candidates of
all listed components compete in the evaluation. Which attributes are
categorical is decided by ``categorical_features`` (see
:ref:`tree-data-preparation`).

Numerical attributes
~~~~~~~~~~~~~~~~~~~~

A split on a numerical attribute is a list of thresholds :math:`t_1 < \dots <
t_{B-1}`; a case with value :math:`x` goes to branch 0 if :math:`x \le t_1`,
to branch 1 if :math:`t_1 < x \le t_2`, and so on. Thresholds are placed
halfway between consecutive distinct values.

``"binary"`` (default; C4.5, CART)
   All cut points between distinct values of the node are scored and the best
   one is kept. This finds the optimal binary split and is the reference for
   accuracy. Its cost is one sort per attribute and node, which the numba
   engine makes fast (see :ref:`tree-speed`).

``"quantile"`` (histogram trees)
   Only the cut points at ``n_quantiles - 1`` quantiles (default
   ``n_quantiles=32``) of the node's values are scored. On large nodes this is
   far fewer candidates, and the selected threshold is usually close to the
   best one. On small nodes the quantiles coincide with most cut points anyway.
   Searched values: 8, 16, 32, 64. The coarser the grid, the more often the
   best threshold is missed (in the figure below, 8 quantiles miss the cut
   between classes 0 and 1).

``"binned"`` (global histograms; XGBoost's ``hist``, LightGBM)
   The bin edges are computed **once per tree**, from the quantiles of each
   feature over the whole training set (at most ``n_quantiles`` bins), and
   every node scores only the bin boundaries. The node statistics are summed
   per bin (a histogram), so a node costs one pass over its cases instead of a
   sort. With at least as many bins as distinct values the splits are those of
   ``"binary"``; on large data sets the bins lose little and the trees grow
   about twice as fast. Searched values: 32, 64, 255.

``"random"`` (Extra-Trees)
   One threshold is drawn uniformly between the node's minimum and maximum
   (Geurts, Ernst & Wehenkel, 2006). The only optimisation left is the choice
   among attributes. A single random-threshold tree is large and weak, but very
   fast to grow and very diverse, which makes it a good ensemble member. Use
   with ``attribute_selection="random"`` (the ``extra_tree`` preset).

``"multiway_mdl"`` (Fayyad & Irani, 1993)
   The attribute is discretised by recursive entropy splitting: the best
   binary cut (by information gain) of an interval is accepted while its gain
   exceeds the MDL threshold

   .. math::

      \mathrm{Gain} > \frac{\log_2(N - 1) + \Delta}{N}, \qquad
      \Delta = \log_2(3^k - 2) - \left[k H - k_1 H_1 - k_2 H_2\right],

   with :math:`N` cases, :math:`k` classes and entropy :math:`H` in the
   interval and :math:`k_i, H_i` in the two halves. The intervals (at most
   ``max_intervals=16``) form one branch each, and the whole multiway split is
   scored with the configured ``split_evaluation``. You gain a compact tree
   that reads like a discretisation ("low / medium / high") and often uses an
   attribute only once on a path. You lose some flexibility: the intervals are
   fixed by entropy, not by the evaluation measure, and multiway splits
   fragment the data faster than binary ones. Classification only.

``"chaid"`` (Kass, 1980)
   The node's values are cut into ``chaid_bins`` (default 10) equal-frequency
   bins; then the pair of *adjacent* bins whose class distributions differ
   least is merged while the chi-square p-value of that pair exceeds
   ``chaid_alpha_merge`` (default 0.05). Bins with fewer than
   ``min_samples_leaf`` cases are merged with a neighbour first. The remaining
   intervals become branches. This is CHAID's treatment of ordinal and
   numerical predictors: interpretable multiway splits whose number of
   branches is chosen by significance. Thresholds can only lie on the initial
   bin edges, so the split is coarse; raise ``chaid_bins`` (searched: 5, 10,
   20) for finer thresholds on large data. Classification only.

``"all"`` is shorthand for the list of all five.

.. figure:: ../_static/figures/trees/numerical_splits.png
   :alt: Five strips of the same one-dimensional, three-class data with the
         thresholds chosen by each numerical split component.
   :width: 95%

   The numerical split components on one attribute with three classes (Gini
   evaluation). Dotted lines: candidate thresholds (``quantile``), random
   draws (``random``) or initial bins (``chaid``); solid lines: the chosen
   thresholds. ``binary`` and ``quantile`` produce two branches and need a
   second split further down to separate all three classes; ``multiway_mdl``
   finds both class boundaries at once; ``chaid`` keeps five intervals because
   adjacent bins with different class mixtures are not merged.

.. code-block:: python

   from sklearn.datasets import load_iris
   from pywhibo import WhiBoTreeClassifier

   X, y = load_iris(return_X_y=True)
   clf = WhiBoTreeClassifier(numerical_split="multiway_mdl",
                             split_evaluation="gain_ratio").fit(X, y)
   print(clf.export_text(feature_names=["sepal length", "sepal width",
                                        "petal length", "petal width"]))

   # binary and MDL candidates compete in the evaluation
   both = WhiBoTreeClassifier(numerical_split=["binary", "multiway_mdl"]).fit(X, y)

Categorical attributes
~~~~~~~~~~~~~~~~~~~~~~

A categorical split is a partition of the categories present in the node into
groups, one branch per group. Categories not seen in a node during training go
to that node's largest branch at prediction time.

``"binary"`` (default; CART)
   The best partition of the categories into two groups. Up to
   ``max_exhaustive_categories`` (default 10) categories, all
   :math:`2^{m-1} - 1` partitions are tried. Above that, categories are sorted
   by their share of the node's most frequent class and only the :math:`m - 1`
   cuts along this order are tried; this is exact for two classes (Breiman et
   al., 1984) and a heuristic otherwise. Binary splits keep enough cases in
   every branch, so the tree can split the same attribute again further down.
   The exhaustive search doubles in cost with each extra category, which is
   why the limit exists.

``"multiway"`` (ID3, C4.5)
   One branch per category. Simple, fast and easy to read, but every category
   gets its own subtree, so rare categories produce tiny branches. With
   ``min_samples_leaf > 1`` a multiway split is not allowed at all if any
   category in the node has fewer cases than ``min_samples_leaf``.

``"significant"`` (CHAID)
   Categories are grouped by significance: the pair of groups whose class
   distributions differ least is merged while its chi-square p-value exceeds
   ``chaid_alpha_merge``; a merged group of three or more categories is split
   again into its most significant binary partition when that partition's
   p-value is below ``chaid_alpha_split`` (both default 0.05; searched 0.01,
   0.05, 0.1). The result has as many branches as there are significantly
   different groups of categories: fewer, larger branches than ``multiway``,
   more than two when the data supports it.

``"all"``
   The union of the three; the evaluation measure picks the winner per node.

.. code-block:: python

   import numpy as np
   import pandas as pd
   from pywhibo import WhiBoTreeClassifier

   rng = np.random.default_rng(0)
   X = pd.DataFrame({"colour": rng.choice(["red", "green", "blue", "grey"], 300),
                     "size": rng.normal(size=300)})
   y = (X["colour"].isin(["red", "blue"]) ^ (X["size"] > 1)).astype(int)

   for split in ["binary", "multiway", "significant"]:
       clf = WhiBoTreeClassifier(categorical_split=split, max_depth=2).fit(X, y)
       print(split, clf.categorical_features_, clf.get_n_leaves())
   print(clf.export_text())

The ``colour`` column (dtype object) is detected as categorical automatically.
``binary`` and ``significant`` find the groups {blue, red} and {green, grey};
``multiway`` gives every colour its own branch and repeats the ``size`` split
four times.

.. note::

   With ``information_gain`` or ``gini``, merging branches never increases the
   score, so a multiway split scores at least as high as any grouping of its
   categories. ``categorical_split="all"`` combined with these measures
   therefore effectively always chooses ``multiway``. Combine ``"all"`` with
   ``gain_ratio``, ``distance``, ``chi_square`` or ``g_statistic``, which
   penalise many branches, if you want the grouping components to compete.

.. list-table:: Choosing split creation
   :header-rows: 1
   :widths: 20 25 25 30

   * - Component
     - Tree shape
     - Speed
     - Use it when
   * - numerical ``binary``
     - Deep, binary
     - Exact search, one sort per attribute and node
     - Default
   * - numerical ``quantile``
     - As binary
     - Fewer candidates
     - Large nodes, many attributes
   * - numerical ``random``
     - Large, irregular
     - Fastest
     - Ensembles (Extra-Trees)
   * - numerical ``multiway_mdl``
     - Shallow, multiway intervals
     - Recursive discretisation per node
     - Readable "low / medium / high" rules
   * - numerical ``chaid``
     - Multiway, coarse thresholds
     - Pairwise tests of adjacent bins
     - CHAID-style reports
   * - categorical ``binary``
     - Binary groups
     - Exponential up to 10 categories
     - Default; few categories
   * - categorical ``multiway``
     - One branch per category
     - Fastest
     - Few, frequent categories
   * - categorical ``significant``
     - Significant groups
     - Pairwise tests
     - Many categories, interpretable groups
   * - categorical ``pca_ordering``
     - Binary groups
     - Linear in the number of categories
     - Many categories and more than two classes

``categorical_split="pca_ordering"`` (Coppersmith, Hong & Hosking, 1999)
gives near-optimal binary partitions when ``binary`` would be exponential or
inexact. Each category is represented by its class distribution; these
vectors are projected on their first principal component (weighted by
category size), and only the :math:`m - 1` cuts along that order are scored.
With two classes the order is the order of the class proportions, so it finds
the optimal partition exactly like CART's ordering trick; with more classes
CART's trick (ordering by the share of one class) can miss good partitions,
while the principal component keeps most of the differences between the
categories.

.. _tree-oblique-splits:

Oblique splits
~~~~~~~~~~~~~~

Every split above tests *one* attribute, so the decision regions are boxes
with sides parallel to the axes. When the classes are separated by a
diagonal, such a tree needs a staircase of many splits to follow it. An
*oblique* (multivariate, linear-combination) split tests a hyperplane

.. math::

   w_1 x_1 + w_2 x_2 + \dots + w_d x_d \le t,

so one split can follow the diagonal. Finding :math:`w` and :math:`t` is
the sub-problem *Create split (oblique)*, selected by ``oblique_split``. With
the default ``None`` the tree is purely axis-parallel, exactly as before.
With a component name, each node also looks for the best hyperplane over its
**complete numerical attributes**, and the oblique split is used only where it
scores *higher* than the best axis-parallel split (ties go to the simpler
split). Everything else (split evaluation, stop criteria, missing values,
leaf labels, pruning) stays the same, so an oblique split is scored by
``split_evaluation`` just like any other candidate.

How it works at a node:

1. The numerical attributes without missing values at the node are
   standardised (centred and scaled by their weighted mean and standard
   deviation), so the hyperplane does not depend on the units of the
   attributes. Constant attributes are left out.
2. The component proposes hyperplanes in the standardised space.
3. For each proposed direction the threshold is chosen by an exact search:
   every case is projected onto the direction and all distinct cut points are
   scored with ``split_evaluation`` (as for a binary numerical split).
4. With ``max_oblique_features=k``, a hyperplane that uses more than ``k``
   attributes keeps the ``k`` with the largest standardised weights, and its
   coefficients and threshold are re-optimised.
5. The best hyperplane is converted back to the original units and stored in
   the node; it competes with the axis-parallel candidates.

The components fall into two groups. *Search* components move the
hyperplane through coefficient space and score every move with the split
evaluation; *direction* components derive directions from the geometry of
the data and leave only the threshold to the split evaluation.

.. list-table::
   :header-rows: 1
   :widths: 18 12 70

   * - ``oblique_split``
     - Kind
     - What it does
   * - ``"cart_lc"``
     - search
     - Starts from the best axis-parallel split and improves one coefficient
       (or the threshold) at a time, taking the best value of each, until no
       change helps. Each coefficient is optimised exactly: every case
       changes sides at one value of the coefficient, so all distinct
       partitions are scored (the coefficient perturbation of OC1; Breiman et
       al. 1984 used a three-point step search). Deterministic, and can stop
       in a local optimum.
   * - ``"oc1"``
     - search
     - OC1 (Murthy, Kasif & Salzberg, 1994): ``cart_lc``'s coordinate search,
       plus up to five random jumps out of each local optimum (a random
       direction with an exact line search) and ``oblique_trials - 1``
       further restarts from random hyperplanes. The best result wins. Uses
       ``random_state``.
   * - ``"householder"``
     - direction
     - HHCART (Wickramarachchi et al., 2016): for each class, a Householder
       reflection turns the dominant eigenvector of the class's covariance
       into a coordinate axis; the reflected axes (:math:`d` per class) are
       the candidate directions. Classification only.
   * - ``"lda"``
     - direction
     - Fisher's linear discriminant directions of the node's classes (up to
       :math:`k - 1` for :math:`k` classes), as in FACT/QUEST's linear
       splits. Fast and effective when the classes are roughly Gaussian with
       a common covariance. Classification only.
   * - ``"logistic"``
     - direction
     - The coefficients of a logistic regression fitted at the node (one
       direction per class, one-vs-rest; one for two classes). The threshold
       is then chosen by the split evaluation, not taken from the model's
       intercept. Classification only.
   * - ``"linear"``
     - direction
     - The direction of a weighted least-squares fit of the target. Regression
       only (it replaces ``"lda"``, ``"householder"`` and ``"logistic"`` in
       :class:`~pywhibo.WhiBoTreeRegressor`; ``"lda"`` is accepted as an
       alias).
   * - ``"random_projection"``
     - direction
     - ``oblique_trials * d`` sparse random directions, each combining
       between 1 and ``max_oblique_features`` (default all) attributes with
       weights :math:`\pm 1`, as in Breiman's Forest-RC and SPORF (Tomita et
       al., 2020). Cheap, and diverse across trees: the natural choice
       inside an ensemble. Uses ``random_state``.

.. figure:: ../_static/figures/trees/oblique_boundaries.png
   :alt: Decision regions of axis-parallel and oblique trees on data whose
         class region is a wedge bounded by two oblique lines.
   :width: 95%

   The positive class is a wedge bounded by two oblique lines (400 cases, 5%
   label noise); every tree uses ``min_samples_leaf=5`` and
   ``cv_cost_complexity`` pruning. The axis-parallel tree approximates the
   diagonals with steps; the oblique trees follow them with fewer leaves and
   similar or better cross-validated accuracy. The last panel combines OC1
   with ``gain_ratio``: the search optimises whatever ``split_evaluation``
   is set.

.. code-block:: python

   from sklearn.datasets import load_breast_cancer
   from sklearn.model_selection import cross_val_score
   from pywhibo import WhiBoTreeClassifier

   X, y = load_breast_cancer(return_X_y=True)
   for component in [None, "lda", "oc1"]:
       clf = WhiBoTreeClassifier(oblique_split=component, random_state=0)
       print(component, cross_val_score(clf, X, y, cv=5).mean())
   # None 0.914, lda 0.961, oc1 0.938

   # readable oblique splits: at most two attributes per split
   clf = WhiBoTreeClassifier(oblique_split="oc1", max_oblique_features=2,
                             max_depth=3, random_state=0).fit(X, y)
   print(clf.export_text(decimals=3))

``export_text`` prints an oblique split as its linear combination in the
original units, for example on the iris data::

   |--- -0.298*sepal length - 0.503*sepal width + 1.025*petal length + 1.123*petal width <= 3.599

The fitted node stores the split in ``node.oblique = (features, coef,
shares)`` and ``node.threshold``: ``X[:, features] @ coef <= threshold``
goes to the first child. ``shares`` is each attribute's share of the
standardised weights. It is used to divide the split's contribution to
``feature_importances_`` among its attributes, and ``node.feature`` is the
attribute with the largest share.

Things to know:

* **When it helps.** Oblique splits pay off when the class boundary (or the
  regression surface) depends on *combinations* of correlated numerical
  attributes: measurements on a common scale, sensor data, ratios. On data
  where single attributes already separate the classes, or that are mostly
  categorical, an oblique split rarely beats the axis-parallel one and the tree
  stays the same.
* **Interpretability.** A split over many attributes is hard to read. Use
  ``max_oblique_features`` (2 or 3 keeps splits readable), shallow trees or
  pruning. Coefficients are in the original units, so their size also
  reflects the attributes' scales. Compare attributes by ``shares``, not by
  the coefficients.
* **Categorical attributes** are never combined. One-hot encode them (and
  declare them numerical) to include them. Categorical attributes still get
  ordinary splits and compete with the oblique split.
* **Missing values.** Only attributes complete at the node are combined.
  When a case to be routed (at prediction time, or deeper in the tree)
  misses one of the split's attributes, the ``missing_values`` component
  decides: the largest branch (``majority``), fractional routing (``c45``)
  or surrogate splits on single attributes (``surrogate``).
* **Attribute selection** runs first. ``attribute_selection="random"``
  restricts the combination to the drawn attributes (a random-subspace
  oblique tree), and components that pick a single attribute
  (``"significance"``, ``"ctree"``) leave nothing to combine.
* **Cost.** ``lda``, ``logistic`` and ``linear`` add one small model fit per
  node. ``householder`` scores :math:`d` directions per class.
  ``random_projection`` scores ``oblique_trials * d`` directions. ``cart_lc``
  and ``oc1`` run an exact line search (a sort of the node's cases) per
  coefficient and pass, so ``oc1`` with many attributes on large data is the
  slowest; lower ``oblique_trials`` or set ``max_oblique_features``. The
  numba engine accelerates only the axis-parallel search.
* **Ensembles.** :class:`~pywhibo.WhiBoEnsembleClassifier` with
  ``base_estimator=WhiBoTreeClassifier(oblique_split="random_projection")``
  and bootstrap samples gives an oblique random forest in the spirit of
  Forest-RC.
* **Custom components** receive an :class:`~pywhibo.tree.ObliqueProblem`
  (the standardised data, the node statistics, exact
  :meth:`~pywhibo.tree.ObliqueProblem.line_search` and
  :meth:`~pywhibo.tree.ObliqueProblem.coordinate_search`) and the random
  generator. They return a list of hyperplanes ``h = (w_1, ..., w_d, t)``
  in the standardised space:

  .. code-block:: python

     import numpy as np

     def pca_direction(problem, rng, init=None, **options):
         # first principal component of the node's cases
         _, _, vt = np.linalg.svd(problem.Z, full_matrices=False)
         return [np.append(vt[0], 0.0)]

     WhiBoTreeClassifier(oblique_split=pca_direction)


Evaluate split
--------------

``split_evaluation`` (default ``"gini"``) scores every candidate from its
class counts: the parent's counts :math:`c_k` (:math:`n` cases, class shares
:math:`p_k`) and the counts :math:`c_{bk}` of class :math:`k` in branch
:math:`b` (:math:`n_b` cases). Higher is better. Most measures are the
*decrease* of an impurity :math:`I`,

.. math::

   \Delta I = I(\text{parent}) - \sum_b \frac{n_b}{n} I(b),

and differ in the impurity used.

.. figure:: ../_static/figures/trees/impurity_curves.png
   :alt: Entropy, Gini, misclassification and Kearns-Mansour impurity as a
         function of the class share of a two-class node.
   :width: 95%

   Impurity of a two-class node as a function of the class share :math:`p`.
   All are zero for pure nodes and maximal at :math:`p = 0.5`. The concave
   curves (entropy, Gini, DKM) reward splits that make one branch purer even
   if the majority class does not change; misclassification is linear on each
   side and does not.

Impurity-based measures
~~~~~~~~~~~~~~~~~~~~~~~

``"information_gain"`` (ID3; Quinlan, 1986)
   Decrease of the class entropy :math:`H = -\sum_k p_k \log_2 p_k` (bits).

   .. math:: \mathrm{IG} = H(C) - \sum_b \frac{n_b}{n} H(C \mid b)

   Sensitive and well understood, but strongly biased towards splits with many
   branches: a multiway split on an ID-like attribute has maximal gain.
   Use it with binary splits or a fixed number of branches.

``"gain_ratio"`` (C4.5; Quinlan, 1993)
   Information gain divided by the *split information*, the entropy of the
   branch sizes:

   .. math::

      \mathrm{GR} = \frac{\mathrm{IG}}{-\sum_b \frac{n_b}{n}\log_2 \frac{n_b}{n}}.

   This removes most of the multiway bias. Pitfall: a very unbalanced split
   has small split information and can get a large ratio from a tiny gain.
   C4.5 additionally requires the gain to be at least the average gain of all
   candidates; pywhibo's ``gain_ratio`` is the plain ratio, so
   ``min_samples_leaf`` (2 in the ``c45`` preset) is the guard against such
   splits. A candidate with split information 0 scores 0.

``"gini"`` (CART; Breiman et al., 1984)
   Decrease of the Gini impurity :math:`G = 1 - \sum_k p_k^2`, the
   probability that two random cases of the node have different classes.
   Behaves very much like information gain (see the figure), is cheap to
   compute, and is the default. Same multiway bias as information gain.

``"misclassification"``
   Decrease of the training error rate,
   :math:`\left(\sum_b \max_k c_{bk} - \max_k c_k\right)/n`. It is the measure
   that is "really" minimised, but as a split criterion it is weak: a split
   that does not change the majority class in any branch scores 0 even if it
   isolates a nearly pure group, so growth stops too early. Mostly of didactic
   value.

``"dkm"`` (Kearns & Mansour, 1996; Dietterich, Kearns & Mansour, 1996)
   Decrease of :math:`\sum_k \sqrt{p_k(1-p_k)}`, which equals
   :math:`2\sqrt{p(1-p)}` for two classes (for more classes the one-vs-rest
   sum is used). It is the most concave of the four curves, and for two
   classes Kearns & Mansour (1996) show boosting-style guarantees for
   top-down growth with it. As the figure on imbalanced data below shows,
   the ranking of two-class splits by ``dkm`` does not change with the class
   prior.

Distance and normalised measures
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

``"distance"`` (Mantaras, 1991)
   One minus de Mantaras' normalised distance between the class partition and
   the branch partition, which equals the information gain divided by the
   *joint* entropy of class and branch:

   .. math:: 1 - d_N = \frac{\mathrm{IG}}{H(C, B)}.

   Like the gain ratio it removes the multiway bias, but it does not favour
   very unbalanced splits: the joint entropy is at least the class entropy,
   so the denominator cannot become small the way the split information
   can.

``"twoing"`` (CART)
   For binary splits only:

   .. math::

      \frac{n_L n_R}{4 n^2}\left(\sum_k \lvert p(k \mid L) - p(k \mid R)\rvert\right)^2.

   It looks for the split that best separates two *groups of classes*, which
   gives balanced, interpretable top splits on many-class problems.
   Candidates with more than two branches score :math:`-\infty`, i.e. are not
   eligible (see :ref:`tree-interactions`).

``"kolmogorov_smirnov"`` (Friedman, 1977)
   For binary splits only: the largest difference between the
   class-conditional probabilities of the left branch,
   :math:`\max_{j,k} \lvert P(L \mid j) - P(L \mid k)\rvert`. It depends only on
   the class-conditional distributions, so it is insensitive to the class
   priors.

Statistical tests
~~~~~~~~~~~~~~~~~

``"chi_square"`` (CHAID; Kass, 1980)
   Pearson's chi-square test of independence of the branch x class table,
   :math:`\chi^2 = \sum_{b,k} (c_{bk} - E_{bk})^2 / E_{bk}`, with
   :math:`(B-1)(K-1)` degrees of freedom over the non-empty rows and columns.
   The score is :math:`-\log_{10} p`, so splits with different numbers of
   branches are compared fairly through the degrees of freedom, and a score of
   1.3 means :math:`p = 0.05`. Tests become very significant on large nodes,
   so the score grows with the node size.

``"g_statistic"`` (Mingers, 1989a)
   The likelihood-ratio (G) test of the same table, :math:`G = 2 n \ln 2 \cdot
   \mathrm{IG}`, also reported as :math:`-\log_{10} p`. Information gain with a
   significance scale; close to ``chi_square`` in practice.

Imbalance-insensitive measures
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

With a rare class, impurity measures are dominated by the majority class: a
split that isolates half of the minority cases changes the overall impurity
very little. Two components replace class *shares* by class-*conditional*
rates.

``"hellinger"`` (HDDT; Cieslak & Chawla, 2008; Cieslak et al., 2012)
   The Hellinger distance between the branch distributions of the two
   classes,

   .. math::

      d_H = \sqrt{\sum_b \left(\sqrt{P(b \mid +)} - \sqrt{P(b \mid -)}\right)^2},

   where :math:`P(b \mid +)` is the share of the positive class that goes to
   branch :math:`b`. It does not depend on the class priors at all. For more
   than two classes the mean over one-vs-rest problems is used (Cieslak et
   al., 2012). Because only class-conditional rates enter, ``class_weight``
   does not change which split ``hellinger`` chooses.

``"ccp"`` and ``"ccp_gini"`` (CCPDT; Liu, Chawla, Cieslak & Chawla, 2010)
   The *class confidence proportion* :math:`\mathrm{CCP}(b \to k) = P(b \mid
   k) / \sum_j P(b \mid j)` replaces the rule confidence :math:`P(k \mid b)`
   inside the entropy (``ccp``) or the Gini impurity (``ccp_gini``):

   .. math::

      \mathrm{CCP\text{-}IG} = \log_2 K - \sum_b \frac{n_b}{n}
      \, H\big(\mathrm{CCP}(b \to \cdot)\big).

   The parent's CCP distribution is uniform over its :math:`K` classes, and
   branches are weighted by their share of the cases.

   .. note::

      The ``ccp`` components were implemented from the description in Liu et
      al. (2010) without access to the reference implementation. The
      weighting of branches by :math:`n_b/n` and the uniform parent
      distribution are not verified against the paper. Because :math:`n_b/n`
      depends on the class priors, ``ccp`` is less prior-insensitive than
      ``hellinger`` (see the figure).

.. figure:: ../_static/figures/trees/imbalance.png
   :alt: Two panels. Left: the score of one split relative to its score at a
         balanced prior, as the minority share falls from 0.5 to 0.01; Gini,
         information gain and gain ratio fall towards zero, Hellinger and
         Kolmogorov-Smirnov stay constant. Right: the ratio of the scores of
         two candidate splits; for Gini and gain ratio it grows strongly as the
         minority class becomes rare, for Hellinger it stays constant.
   :width: 95%

   The same splits under changing class priors (the class-conditional branch
   rates are fixed, only the minority share changes). Left: Gini, information
   gain and gain ratio lose almost all of their score when the minority class
   is rare, ``hellinger`` and ``kolmogorov_smirnov`` do not change, and
   ``ccp`` changes slightly through its branch weights. Right: which of two
   candidate splits is preferred. For ``hellinger``, ``kolmogorov_smirnov``
   and ``dkm`` the ratio is constant, so the preference never depends on the
   prior; for Gini and gain ratio it changes with the prior.

Entropy families, ranking and Bayesian measures
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

``"tsallis"`` and ``"renyi"`` (Maszczyk & Duch, 2008)
   Gains in parametric entropies of order :math:`q` = ``entropy_order``
   (default 2):

   .. math::

      S_q(p) = \frac{1 - \sum_k p_k^q}{q - 1}, \qquad
      H_q(p) = \frac{\log_2 \sum_k p_k^q}{1 - q}.

   Both become Shannon entropy as :math:`q \to 1`, and the Tsallis entropy
   of order 2 is the Gini impurity, so ``"tsallis"`` interpolates between
   information gain (:math:`q = 1`) and Gini (:math:`q = 2`) and goes beyond
   them: small orders weigh rare classes more, large orders the majority
   class. Treat ``entropy_order`` as a hyperparameter (searched 0.5, 1.5, 2,
   3); the gains reported by Wang, Song & Xia (2015) come from tuning it.

``"grassberger"`` (Nowozin, 2012)
   Information gain with Grassberger's bias-corrected entropy estimate
   :math:`\hat H = \log n - \frac1n \sum_k n_k G(n_k)`, where
   :math:`G(n) = \psi(n) + \tfrac12 (-1)^n (\psi(\tfrac{n+1}{2}) -
   \psi(\tfrac n2))` and :math:`\psi` is the digamma function. The usual
   plug-in entropy underestimates the entropy of small samples, so small,
   apparently pure branches look better than they are; the corrected estimate
   reduces that optimism at no extra cost and matters most deep in the tree
   and with many classes.

``"asymmetric_entropy"`` (Zighed, Ritschard & Marcellin, 2010)
   An entropy whose maximum is not the uniform distribution but a chosen
   distribution :math:`w` (here the class distribution of the training
   data),

   .. math:: h_w(p) = \sum_k \frac{p_k (1 - p_k)}{(1 - 2 w_k)\,p_k + w_k^2}.

   A node is "most uncertain" when it looks like the data as a whole, so a
   branch that raises a rare class above its base rate counts as a clear
   gain even though its majority class does not change. With balanced
   classes it is proportional to Gini. An alternative to ``hellinger`` and
   ``ccp`` for imbalanced data.

``"auc"`` (AUCsplit; Ferri, Flach & Hernandez-Orallo, 2002)
   The branches are ranked by their share of the positive class; ranking the
   cases by their branch gives a ROC curve, and the score is its area minus
   0.5 (cases in the same branch count as ties). 0 means the split does not
   separate the classes, 0.5 that it separates them perfectly. For more than
   two classes the one-vs-rest AUCs are averaged with the class frequencies
   as weights. It optimises the ranking quality of the tree, which is what
   matters for probability estimates and ROC analysis; pair it with
   ``leaf_label="laplace"``.

``"bayes"`` (Buntine, 1992)
   The log Bayes factor of the split against keeping the node as a leaf:

   .. math::

      \sum_b \log \mathrm{ML}(c_b) - \log \mathrm{ML}(c), \qquad
      \mathrm{ML}(c) = \frac{\Gamma(K)}{\Gamma(n + K)} \prod_k \Gamma(c_k + 1),

   the Dirichlet-multinomial marginal likelihood of the class counts under a
   uniform prior. Every additional branch costs probability, so multiway and
   many-valued splits are penalised without an ad hoc normalisation such as
   the split information of gain ratio. The score is positive when the data
   favour the split, but since the best of many thresholds is kept, it does
   not stop growth on noise by itself (Buntine also places a prior on tree
   structures); combine it with pruning.

.. code-block:: python

   from sklearn.datasets import load_breast_cancer
   from sklearn.model_selection import cross_val_score
   from pywhibo import WhiBoTreeClassifier

   X, y = load_breast_cancer(return_X_y=True)
   for evaluation in ["gini", "tsallis", "grassberger", "asymmetric_entropy", "auc", "bayes"]:
       clf = WhiBoTreeClassifier(split_evaluation=evaluation)
       print(evaluation, cross_val_score(clf, X, y, cv=5).mean())
   # one data set: gini 0.914, tsallis (order 2 = gini) 0.914, grassberger 0.940,
   # asymmetric_entropy 0.926, auc 0.928, bayes 0.930

Comparison
~~~~~~~~~~

.. list-table::
   :header-rows: 1
   :widths: 20 14 26 20 20

   * - Component
     - Branches
     - Multiway bias
     - Class priors
     - numba engine
   * - ``information_gain``
     - any
     - strong
     - sensitive
     - yes
   * - ``gain_ratio``
     - any
     - corrected (favours unbalanced splits)
     - sensitive
     - yes
   * - ``gini``
     - any
     - strong
     - sensitive
     - yes
   * - ``distance``
     - any
     - corrected
     - sensitive
     - yes
   * - ``chi_square``
     - any
     - corrected by degrees of freedom
     - sensitive
     - yes
   * - ``g_statistic``
     - any
     - corrected by degrees of freedom
     - sensitive
     - no
   * - ``misclassification``
     - any
     - weak
     - sensitive
     - no
   * - ``dkm``
     - any
     - strong
     - ranking insensitive (two classes)
     - no
   * - ``twoing``
     - binary only
     - n/a
     - sensitive
     - no
   * - ``kolmogorov_smirnov``
     - binary only
     - n/a
     - insensitive
     - no
   * - ``hellinger``
     - any
     - moderate
     - insensitive
     - no
   * - ``ccp``, ``ccp_gini``
     - any
     - moderate
     - largely insensitive
     - no
   * - ``tsallis``, ``renyi``
     - any
     - strong
     - sensitive (less for small orders)
     - no
   * - ``grassberger``
     - any
     - reduced (small branches cost)
     - sensitive
     - no
   * - ``asymmetric_entropy``
     - any
     - strong
     - designed for imbalance
     - no
   * - ``auc``
     - any
     - weak
     - insensitive (rank-based)
     - no
   * - ``bayes``
     - any
     - corrected (each branch costs)
     - sensitive
     - no

**How to choose.**

* Start with ``gini`` (CART) or ``gain_ratio`` (C4.5); with binary splits the
  differences between the impurity measures are usually small.
* With multiway categorical or numerical splits, use ``gain_ratio``,
  ``distance`` or ``chi_square`` to counter the bias towards many branches.
* With a rare class, use ``hellinger`` (with ``leaf_label="laplace"``, as in
  the ``hddt`` preset) or ``ccp`` (with ``pruning="fisher"``, the ``ccpdt``
  preset), or keep ``gini`` and set ``class_weight="balanced"``.
* ``chi_square`` and ``g_statistic`` have a natural significance scale: set
  ``min_gain=1.3`` to require :math:`p < 0.05` for every split.
* The scale of the score differs between measures, so ``min_gain`` and the
  values of ``feature_importances_`` (the sum of ``n_samples * score`` over a
  feature's splits, normalised) are only comparable within one measure.

A custom measure is any callable ``f(parent_counts, children_counts)`` with
shapes ``(n_classes,)`` and ``(n_candidates, n_branches, n_classes)`` that
returns one score per candidate. Keyword-only arguments named
``entropy_order`` or ``prior`` (the class distribution of the training data)
are filled in by the tree:

.. code-block:: python

   import numpy as np
   from sklearn.datasets import load_breast_cancer
   from pywhibo import WhiBoTreeClassifier

   def balanced_purity(parent, children):
       """Mean over branches of the largest class-conditional rate."""
       rates = children / np.maximum(children.sum(axis=-2, keepdims=True), 1e-12)
       return rates.max(axis=-1).mean(axis=-1)

   X, y = load_breast_cancer(return_X_y=True)
   clf = WhiBoTreeClassifier(split_evaluation=balanced_purity, max_depth=4).fit(X, y)
   print(clf.score(X, y))


Stop criteria
-------------

Stop criteria are plain estimator parameters (pre-pruning). They act during
growth, so they also make fitting faster.

.. list-table::
   :header-rows: 1
   :widths: 20 12 40 28

   * - Parameter
     - Default
     - Effect
     - Typical values
   * - ``max_depth``
     - None
     - Nodes at this depth are not split.
     - 3-10; None for fully grown trees
   * - ``min_samples_split``
     - 2
     - Nodes with fewer cases are not split.
     - 2-20
   * - ``min_samples_leaf``
     - 1
     - Every branch of a split must receive at least this many cases;
       candidates that violate it are discarded.
     - 1-10; 2 in C4.5
   * - ``min_weight_leaf``
     - 0.0
     - Every branch of a split must receive at least this total sample
       weight (XGBoost's ``min_child_weight`` for Newton trees).
     - 0-20
   * - ``min_gain``
     - 0.0
     - The best split must score above this value (on the scale of the
       split evaluation).
     - 0-0.01 for impurity decreases; 1.3 for ``chi_square``
   * - ``stop_alpha``
     - None
     - The chosen split is made only if its branch x class table is
       significant at this level (chi-square test; ANOVA F test for the
       regressor).
     - 0.01-0.05
   * - ``max_leaf_nodes``
     - None
     - The tree is grown best-first and stops at this many leaves.
     - 8-32
   * - ``max_purity``
     - None
     - Nodes whose majority class has at least this share of the
       (weighted) cases are not split.
     - 0.95-0.99

``min_samples_split`` and ``min_samples_leaf`` count *cases* (rows), not
weights. ``max_leaf_nodes`` switches growth from depth-first to *best-first*:
the frontier node whose best split has the largest ``score * n_samples`` is
split next (the largest ``score`` for an absolute gain such as
``newton_gain``, as in LightGBM's leaf-wise growth), and a multiway split that would exceed the limit is skipped. This
gives the most informative tree of a given size, which is a convenient way to
get a small readable tree without choosing a depth.

.. code-block:: python

   from sklearn.datasets import load_breast_cancer
   from pywhibo import WhiBoTreeClassifier

   X, y = load_breast_cancer(return_X_y=True)
   small = WhiBoTreeClassifier(max_leaf_nodes=6).fit(X, y)
   significant = WhiBoTreeClassifier(split_evaluation="chi_square", stop_alpha=0.01).fit(X, y)
   print(small.get_n_leaves(), significant.get_n_leaves())

Pre-pruning is cheap but short-sighted: a split that looks useless can enable
very good splits below it (the XOR problem). Post-pruning (next sections)
first grows the full tree and then removes what does not pay off, which is
usually more accurate but slower.


Handle missing values
---------------------

``missing_values`` decides how missing values (``NaN``, or ``None`` / ``NaN``
in categorical columns) are treated, at fit and at prediction time.

``"error"`` (default)
   Missing values raise a ``ValueError``. Choose this to make sure the data
   is complete.

``"impute"``
   Missing values are replaced by the training mean (numerical) or mode
   (categorical) before growing; the same values are used at prediction.
   Simple and fast, but every missing case is pushed to the branch of the
   mean, and the tree cannot learn that "missing" itself carries
   information.

``"majority"`` (Quinlan, 1989)
   Each split is scored on the cases whose value is known; cases with a
   missing value then follow the largest branch (by training weight), during
   training and prediction. Cheap and robust; works well when values are
   missing completely at random and not too often.

``"c45"`` (C4.5; Quinlan, 1993)
   The score of a split on an attribute with missing values is multiplied by
   the fraction of known (weighted) cases, which penalises attributes that are
   often missing. A case with a missing value is sent down *every* branch with
   a weight proportional to the branch size, at fit and at prediction; the
   predicted class probabilities are the weighted mixture of the reached
   leaves. This uses all the information and gives smooth probabilities, but
   fractional cases keep many nodes "alive" (``min_samples_split`` counts
   rows, including fractional ones), so unpruned trees can become much larger.
   Combine it with pruning; the ``c45_missing`` preset uses error-based
   pruning and ``min_samples_leaf=2``.

``"surrogate"`` (CART; Breiman et al., 1984)
   At every split, up to ``max_surrogates`` (default 5) *surrogate splits* on
   other attributes are stored, ranked by how often they send the training
   cases to the same branch as the primary split; a surrogate is kept only if
   it agrees more often than "always go to the largest branch". A case whose
   primary value is missing follows the first surrogate whose value is known,
   and the largest branch if none is. Numerical surrogates are only built for
   binary primary splits; categorical surrogates for any split. You gain the
   most accurate routing when attributes are correlated; you pay a full
   surrogate search at every node.

``"learned_direction"`` (XGBoost's sparsity-aware split finding; Chen & Guestrin, 2016)
   Every split learns where missing values go. Each candidate binary
   threshold is scored twice, with the node's missing cases in the left and
   in the right child, and the split of the known from the missing cases is a
   candidate as well; the best of all decides both the threshold and the
   *default branch*. For a categorical split the missing cases join the group
   where they score best. A split that saw no missing value sends them left,
   or right when the attribute had missing values elsewhere in the training
   data (XGBoost's convention). Missingness that carries information (values
   missing *not* at random) is used directly; you pay two scorings per
   threshold. It is the missing value component of the ``xgboost`` ensemble
   presets, and with it a Newton tree reproduces an XGBoost tree
   (``tree_method="exact"``) on data with missing values.

.. figure:: ../_static/figures/trees/missing_values.png
   :alt: Accuracy against the share of missing values for the four strategies;
         surrogate splits stay highest, C4.5 fractional cases fall most at high
         missing rates.
   :width: 80%

   Missing values injected completely at random into six correlated
   attributes, in training and test data (error-based pruning,
   ``min_samples_leaf=5``). Surrogate splits exploit the correlation and lose
   least. The ranking of the other strategies depends on the data; here
   fractional cases suffer most at high missing rates.

.. code-block:: python

   import numpy as np
   from sklearn.datasets import load_breast_cancer
   from sklearn.model_selection import cross_val_score
   from pywhibo import WhiBoTreeClassifier

   X, y = load_breast_cancer(return_X_y=True)
   X = X.copy()
   X[np.random.default_rng(0).random(X.shape) < 0.2] = np.nan

   for strategy in ["impute", "majority", "c45", "surrogate"]:
       clf = WhiBoTreeClassifier(missing_values=strategy, pruning="error_based",
                                 random_state=0)
       print(strategy, cross_val_score(clf, X, y, cv=5).mean().round(3))

Pitfalls: a model trained with ``missing_values="error"`` also refuses missing
values at prediction; choose a strategy if they can occur later. If values are
missing *not* at random (missingness depends on the class), use
``"learned_direction"``, or encode "missing" as its own category or add an
indicator column; the other strategies cannot use the missingness itself.


Label leaves
------------

``leaf_label`` turns the training cases of a leaf into class probabilities
(``predict_proba``); ``predict`` returns the most probable class. With
:math:`c_k` cases of class :math:`k` among :math:`n` in the leaf and
:math:`K` classes:

``"majority"`` (default)
   Relative frequencies :math:`c_k / n`. Unbiased, but a pure leaf of 2 cases
   predicts probability 1, so probabilities are extreme and badly calibrated
   in deep trees.

``"laplace"`` (Provost & Domingos, 2003)
   :math:`(c_k + 1)/(n + K)`. Small leaves are shrunk towards the uniform
   distribution: a pure leaf of 2 cases gives 0.75 for two classes. Improves
   the ranking of cases (ROC AUC) and probability estimates of unpruned trees
   at no cost.

``"m_estimate"`` (Cestnik, 1990)
   :math:`(c_k + m\,\pi_k)/(n + m)`, with :math:`\pi_k` the class distribution
   at the root and :math:`m` = ``leaf_m`` (default 2; searched 1, 2, 10).
   Shrinks towards the class *prior* rather than the uniform distribution,
   which is better for imbalanced data; larger :math:`m` means stronger
   smoothing.

``"naive_bayes"`` (NBTree; Kohavi, 1996)
   A Gaussian naive Bayes model is fitted on the cases of each leaf (numerical
   attributes; categorical attributes one-hot encoded) and gives the leaf's
   probabilities per case.

``"logistic"`` (LMT; Landwehr, Hall & Frank, 2005)
   A standardised logistic regression is fitted per leaf (a functional tree).

Model leaves are only fitted in leaves with at least 10 cases and at least 5
cases of every class present; other leaves keep the class frequencies. They
therefore only matter in combination with large leaves (``min_samples_leaf``,
pruning, ``max_depth``); the ``nbtree`` preset uses ``min_samples_leaf=10``.
pywhibo fits the models in the leaves of a normally grown tree; it does not
choose splits by the utility of the leaf models as the original NBTree does.

.. figure:: ../_static/figures/trees/leaf_labels.png
   :alt: Brier score and ROC AUC on a test set against min_samples_leaf for
         five leaf labels; Laplace and m-estimate are much better than
         majority for small leaves, model leaves only differ from majority for
         large leaves.
   :width: 95%

   The same Gini trees with five leaf labels. For small leaves, ``laplace`` and
   ``m_estimate`` give much better probabilities (Brier score) and rankings
   (AUC) than ``majority``. Model leaves fall back to ``majority`` while
   leaves are small and only pay off once leaves are large (here at
   ``min_samples_leaf=100``).

.. code-block:: python

   from sklearn.datasets import load_breast_cancer
   from pywhibo import WhiBoTreeClassifier

   X, y = load_breast_cancer(return_X_y=True)
   for label in ["majority", "laplace", "m_estimate"]:
       clf = WhiBoTreeClassifier(leaf_label=label, leaf_m=10.0).fit(X, y)
       print(label, clf.predict_proba(X[:1]).round(3))

``leaf_label`` never changes the structure of the tree.


Prune tree
----------

``pruning`` (default None) simplifies the fully grown tree. Every method
replaces subtrees by leaves when the subtree does not pay off by some estimate
of its error; they differ in that estimate.

``"pessimistic"`` (PEP; Quinlan, 1987)
   Top-down. The training errors are corrected by 1/2 per leaf (a continuity
   correction); a subtree with corrected error :math:`E_T = \sum (e_l +
   \tfrac12)` is replaced by a leaf with error :math:`e + \tfrac12` if

   .. math:: e + \tfrac12 \le E_T + \sqrt{E_T (n - E_T) / n}.

   No extra data needed, fast, moderate pruning. Used in the 80-algorithm
   space of Delibasic et al. (2011).

``"error_based"`` (EBP, C4.5; Quinlan, 1993)
   Bottom-up. The error of a leaf with :math:`e` errors on :math:`n` cases is
   estimated by :math:`n \cdot U_{CF}(e, n)`, the upper limit of the binomial
   confidence interval at confidence ``pruning_confidence`` (default 0.25;
   searched 0.05, 0.1, 0.25, 0.4). A subtree is replaced by a leaf when the
   leaf's estimate is not larger than the sum of its children's estimates
   plus 0.1. Smaller confidence means more pruning. Only subtree replacement
   is done (no subtree raising).

``"reduced_error"`` (REP; Quinlan, 1987)
   ``pruning_fraction`` (default 1/3; searched 0.2, 1/3, 0.5) of the training
   cases are held out (stratified); the tree is grown on the rest and,
   bottom-up, a subtree is replaced by a leaf unless that increases the errors
   on the held-out cases. Prunes according to real out-of-sample errors and
   usually gives small, accurate trees on large data; on small data the tree
   is grown on less data and the result varies with ``random_state``.

``"cost_complexity"`` (CART; Breiman et al., 1984)
   Weakest-link pruning. For every internal node :math:`t` with subtree
   :math:`T_t`,

   .. math::

      g(t) = \frac{R(t) - R(T_t)}{\lvert\mathrm{leaves}(T_t)\rvert - 1},

   the increase of the training error rate :math:`R` (squared error per unit
   weight for the regressor) per removed leaf. Nodes with the smallest
   :math:`g` are collapsed repeatedly while :math:`g \le` ``ccp_alpha``.
   With the default ``ccp_alpha=0`` only splits that do not reduce the
   training error at all are removed. ``ccp_alpha`` is on the scale of the
   error rate per leaf: 0.005 means a leaf must reduce the training error by
   half a percent of all cases (searched 0, 0.001, 0.005, 0.01, 0.02).

``"cv_cost_complexity"`` (CART with cross-validation)
   The sequence of ``ccp_alpha`` values of the full tree is computed; in
   ``pruning_folds`` (default 5) folds, a tree grown on the other folds is
   pruned along its own sequence and its error is measured on the fold. The
   largest ``ccp_alpha`` whose mean error is within one standard error of the
   minimum is used (the 1-SE rule) and stored in ``ccp_alpha_``. The most
   principled choice of the tree size, at the cost of ``pruning_folds``
   additional trees; the 1-SE rule deliberately prefers small trees.

``"minimum_error"`` (Niblett & Bratko, 1986)
   Bottom-up. The expected error rate of a leaf is the Laplace estimate
   :math:`(n - n_c + K - 1)/(n + K)`; a subtree is replaced by a leaf when
   this is not larger than the size-weighted expected error of its (already
   pruned) children. Prunes little when classes are many.

``"critical_value"`` (Mingers, 1987)
   Bottom-up. A node whose children are all leaves is collapsed when its
   size-weighted split score (``score * n_samples``) is below the critical
   value, the ``critical_quantile`` (default 0.25; searched 0.1, 0.25, 0.5)
   quantile of these scores over the lowest splits of the grown tree.
   Collapsing cascades upwards. Using a quantile makes the rule independent of
   the scale of the split evaluation; it always removes roughly that share of
   the lowest splits, whether they are noise or not.

``"critical_gain"`` (XGBoost; Chen & Guestrin, 2016)
   Critical value pruning with a fixed critical value: bottom-up, a node whose
   children are all leaves is collapsed when its split score is below
   ``critical_gain`` (default 0; searched 0, 0.1, 1). Collapsing cascades
   upwards, so a weak split survives when a split below it is strong. With
   ``newton_gain`` this is XGBoost's ``gamma`` (``min_split_loss``) with
   exact splits; ``min_gain`` applies the same threshold during growth, which
   is how XGBoost's histogram method uses ``gamma``.

``"fisher"`` (CCPDT; Liu et al., 2010)
   Bottom-up. A node whose children are all leaves is collapsed when its
   branch x class table is not significant at ``pruning_alpha`` (default
   0.05; searched 0.01, 0.05, 0.1), by Fisher's exact test for 2 x 2 tables
   and the chi-square test otherwise. A significance test does not depend on
   the class priors the way error rates do, which suits imbalanced data.

``"mdl"`` (minimum description length; Mehta, Rissanen & Agrawal, 1995)
   Bottom-up. Every node is charged the bits needed to transmit the tree and
   the class labels: one bit for the node type; for a leaf, the stochastic
   complexity of its class labels,
   :math:`\sum_k n_k \log_2 \frac{n}{n_k} + \frac{K-1}{2} \log_2 \frac n2
   + \log_2 \frac{\pi^{K/2}}{\Gamma(K/2)}`; for an internal node, its test
   (:math:`\log_2` of the number of attributes, plus :math:`\log_2 n` per
   threshold or :math:`\log_2(\text{branches})` per category) and its
   children. A subtree becomes a leaf when the leaf is not more expensive.
   No parameter, no hold-out data, no extra trees; it prunes about as much as
   cross-validated pruning (see the figure). The test costs are a simple code
   for pywhibo's split types (Quinlan & Rivest, 1989, use the same principle).

``"optimal_size"`` (OPT; Bohanec & Bratko, 1994)
   Dynamic programming finds, for every number of leaves :math:`s`, the
   pruned subtree with the fewest training errors: a node with :math:`s`
   leaves is either a leaf or distributes :math:`s` leaves over its
   children. The size is ``pruning_leaves`` when given, a budget ("the most
   accurate tree with at most 8 leaves", a common interpretability
   requirement); otherwise it is chosen by ``pruning_folds``-fold
   cross-validation with the 1-SE rule, like ``cv_cost_complexity``. The
   chosen size is stored in ``pruning_leaves_``. Cost-complexity pruning only
   visits the sizes on its weakest-link sequence; OPT considers every size,
   and at each size it is never worse on the training data.

.. figure:: ../_static/figures/trees/pruning_methods.png
   :alt: Bar charts of tree size and cross-validated accuracy for nine pruning
         settings on noisy data; reduced error and cost-complexity pruning give
         the smallest and most accurate trees.
   :width: 95%

   Pruning a Gini tree on noisy data (15 % flipped labels, 1000 cases). The
   unpruned tree (black) fits the noise. ``reduced_error`` and
   ``cost_complexity`` cut it to a few dozen leaves or less and gain most
   accuracy; ``cv_cost_complexity`` gives the smallest tree, as its 1-SE rule
   intends. ``minimum_error`` and ``critical_value`` prune little here.
   ``mdl`` and ``optimal_size`` give the smallest trees without any
   parameter; ``optimal_size`` (cross-validated) is among the most accurate.

.. code-block:: python

   from sklearn.datasets import load_breast_cancer
   from pywhibo import WhiBoTreeClassifier

   X, y = load_breast_cancer(return_X_y=True)
   for pruning in [None, "pessimistic", "error_based", "reduced_error",
                   "cv_cost_complexity", "fisher"]:
       clf = WhiBoTreeClassifier(pruning=pruning, random_state=0).fit(X, y)
       print(pruning, clf.get_n_leaves())
   print("chosen ccp_alpha:", clf.set_params(pruning="cv_cost_complexity").fit(X, y).ccp_alpha_)

**How to choose.** ``cv_cost_complexity`` when you can afford the extra
trees and want a small, reliable tree; ``reduced_error`` on large data;
``error_based`` or ``pessimistic`` for C4.5-like trees on small data without
extra fits; ``mdl`` for small trees without parameters or extra fits;
``optimal_size`` with ``pruning_leaves`` when the number of leaves is
prescribed; ``fisher`` for imbalanced data; no pruning for ensembles and for
``ctree``, ``permutation`` or ``stop_alpha`` trees, which are already stopped
by significance.


Regression trees
----------------

:class:`~pywhibo.WhiBoTreeRegressor` is the same generic tree with node
statistics :math:`(w, wy, wy^2)`. Its components:

* ``oblique_split``: ``"cart_lc"``, ``"oc1"``, ``"linear"`` (least-squares
  direction) or ``"random_projection"``; see :ref:`tree-oblique-splits`.
* ``criterion`` (*evaluate split*):

  * ``"squared_error"`` (default; CART): decrease of the weighted sum of
    squared errors per unit of node weight (variance reduction);
  * ``"friedman_mse"`` (Friedman, 2001): Friedman's improvement
    :math:`\propto w_L w_R (\bar y_L - \bar y_R)^2`; binary splits only;
  * ``"poisson"``: decrease of the half Poisson deviance, for non-negative
    count targets (``y`` must be non-negative with a positive sum; a branch
    whose mean target is 0 is not allowed);
  * ``"anova_f"``: :math:`-\log_{10} p` of the one-way ANOVA F test of the
    branch means (CHAID for continuous targets);
  * ``"newton_gain"`` (XGBoost; Chen & Guestrin, 2016): for gradient
    boosting. A tree fitted with weights :math:`h_i` (second derivatives of
    the loss) and targets :math:`-g_i/h_i` (:math:`g_i` the first
    derivatives) has :math:`\sum w = H` and :math:`\sum w y = -G` in every
    node, and the gain is

    .. math::

       \frac{T(G_L)^2}{H_L + \lambda} + \frac{T(G_R)^2}{H_R + \lambda}
       - \frac{T(G)^2}{H + \lambda},

    with :math:`\lambda` = ``reg_lambda`` and :math:`T` the soft threshold by
    ``reg_alpha`` (L1). As in the xgboost package it has no factor 1/2, and it
    is an absolute loss reduction, not one per unit of node weight. Without
    regularization it is the squared-error reduction, so the tree equals the
    ``"squared_error"`` tree.

* ``leaf_prediction``: ``"mean"`` (default), ``"median"`` (robust to
  outliers), ``"newton"`` (the Newton step :math:`-T(G)/(H + \lambda)`, the
  mean when ``reg_lambda = reg_alpha = 0``), or a callable
  ``f(y, sample_weight)``.
* ``numerical_split``: ``"binary"``, ``"quantile"``, ``"binned"``,
  ``"random"`` (or a list); ``categorical_split``: ``"binary"`` (categories ordered by their mean
  target, exact for squared error) or ``"multiway"``.
* ``attribute_selection``: None, ``"random"``, ``"guide"`` (curvature tests
  on the signs of the residuals) or ``"permutation"``; ``missing_values``: as
  for the classifier.
* ``pruning``: None, ``"reduced_error"``, ``"cost_complexity"``,
  ``"cv_cost_complexity"``, ``"optimal_size"`` (with squared error as the
  error measure) or ``"critical_gain"``.
* Stop criteria as for the classifier; ``stop_alpha`` uses the ANOVA F test.
* ``monotonic_cst``: one value per feature, ``1`` (predictions may only
  increase with the feature), ``-1`` (only decrease) or ``0`` (free), as in
  scikit-learn's and LightGBM's histogram boosting. A split on a constrained
  feature is kept only if its child values are in the right order; the
  children are then bounded by the midpoint of the two values, so every leaf
  below respects the constraint. Numerical features with ``"binary"`` or
  ``"binned"`` splits and the ``"mean"`` or ``"newton"`` leaf only; not with
  oblique or oblivious trees. An ensemble of such trees is monotonic too.
* ``oblivious=True``: CatBoost's symmetric (oblivious) trees. All nodes of a
  level share one split, chosen by the summed gain over the level, so a tree
  of depth :math:`d` is a table of :math:`2^d` leaves indexed by :math:`d`
  binary tests. Needs ``max_depth``; not with ``max_leaf_nodes`` or oblique
  splits. Oblivious trees are weak alone, but very regular and fast to
  evaluate, and a good member of a boosted ensemble.

With ``criterion="newton_gain"``, ``leaf_prediction="newton"``,
``min_weight_leaf`` (``min_child_weight``) and ``pruning="critical_gain"``
(``gamma``), one tree of XGBoost with ``tree_method="exact"`` is reproduced
to its float32 precision:

.. code-block:: python

   tree = WhiBoTreeRegressor(criterion="newton_gain", leaf_prediction="newton",
                             reg_lambda=1.0, min_weight_leaf=1, max_depth=6,
                             pruning="critical_gain", critical_gain=0.0)
   # equals xgboost.XGBRegressor(n_estimators=1, tree_method="exact",
   #                             learning_rate=1, base_score=0) on the same data

.. code-block:: python

   from sklearn.datasets import load_diabetes
   from sklearn.model_selection import cross_val_score
   from pywhibo import WhiBoTreeRegressor

   X, y = load_diabetes(return_X_y=True)
   for kw in [dict(), dict(pruning="cv_cost_complexity", random_state=0),
              dict(criterion="anova_f", stop_alpha=0.01),
              dict(leaf_prediction="median", min_samples_leaf=10)]:
       reg = WhiBoTreeRegressor(**kw)
       print(kw, cross_val_score(reg, X, y, cv=5, scoring="r2").mean().round(3))

The regressor has no ``remove_insignificant``, ``leaf_label`` or
``class_weight`` parameter, and the classification-only
components (``multiway_mdl``, ``chaid``, the significance-based attribute
selections and the PEP, EBP, minimum error, critical value (by quantile) and Fisher
pruning)
are not available.


.. _tree-interactions:

Interactions between components
-------------------------------

Components are designed to combine freely, but some combinations matter more
than others.

**Evaluation x number of branches.** ``twoing`` and ``kolmogorov_smirnov``
give multiway candidates the score :math:`-\infty`. With
``numerical_split="multiway_mdl"`` or ``"chaid"``, or
``categorical_split="multiway"`` or ``"significant"``, those candidates are
never chosen, and if *only* multiway candidates exist the node becomes a leaf
(``twoing`` with ``numerical_split="multiway_mdl"`` on iris gives a single
leaf). No error is raised. ``information_gain``, ``gini``, ``dkm`` and
``misclassification`` favour more branches (see the note on
``categorical_split="all"`` above); combine multiway splits with
``gain_ratio``, ``distance``, ``chi_square`` or ``g_statistic``.

**Statistical evaluations and stopping.** ``chi_square`` and ``g_statistic``
pair naturally with ``min_gain`` (a significance threshold on the
:math:`-\log_{10} p` scale), ``stop_alpha``, ``attribute_selection="ctree"``
and ``pruning="fisher"``. Combining several significance rules stops growth
early; that is the CHAID / ctree philosophy, but do not also add strong
post-pruning.

**Missing values and pruning.** ``missing_values="c45"`` grows larger trees
because fractional cases reach many nodes; prune (``error_based``) or raise
``min_samples_leaf``. ``reduced_error`` and ``cv_cost_complexity`` route the
held-out cases with the configured strategy, so they also judge the missing
value handling.

**Leaf models and tree size.** ``naive_bayes`` and ``logistic`` leaves need
leaves of at least 10 cases with 5 per class; use them with
``min_samples_leaf`` of 10 or more, ``max_depth`` or strong pruning.

**Class weights.** ``class_weight`` (and ``sample_weight``) multiply the
counts seen by every component: impurity measures, tests, stop criteria based
on purity, pruning errors and leaf labels. ``hellinger`` and
``kolmogorov_smirnov`` only use class-conditional rates, so their *split
choice* is unaffected by class weights, but pruning and leaf labels are.

**Attribute selection.** ``remove_insignificant`` runs first, then
``attribute_selection`` on what is left; ``"significance"`` and ``"ctree"``
reduce the split search to a single attribute, so ``numerical_split`` and
``categorical_split`` then only choose the split point.

**Errors you may meet.**

* An unknown component name raises ``ValueError`` listing the available
  components of that sub-problem (aliases such as ``"entropy"`` for
  ``information_gain`` or ``"ebp"`` for ``error_based`` are accepted).
* Classification-only components in the regressor (for example
  ``numerical_split="multiway_mdl"`` or ``pruning="pessimistic"``) raise the
  same ``ValueError``; ``remove_insignificant`` is not a regressor parameter
  (``TypeError``).
* ``criterion="poisson"`` with negative targets raises ``ValueError``.
* ``engine="numba"`` without numba installed raises ``ImportError``.


Reproducing known algorithms
----------------------------

Presets
~~~~~~~

:meth:`~pywhibo.WhiBoTreeClassifier.from_preset` builds a known algorithm;
keyword arguments override single components.

.. list-table::
   :header-rows: 1
   :widths: 14 50 36

   * - Preset
     - Components (everything else at its default)
     - Notes
   * - ``id3``
     - multiway categorical, ``information_gain``, no pruning
     - Numerical attributes get binary splits.
   * - ``c45``
     - multiway categorical, ``gain_ratio``, ``error_based``,
       ``min_samples_leaf=2``
     - Plain gain ratio; subtree replacement only.
   * - ``c45_missing``
     - ``c45`` + ``missing_values="c45"``
     - Fractional cases.
   * - ``cart``
     - binary categorical, ``gini``, ``cost_complexity``
     - Set ``ccp_alpha``; with the default 0 almost nothing is pruned.
   * - ``cart_cv``
     - binary categorical, ``gini``, ``cv_cost_complexity``, surrogate splits
     - CART as published (1-SE rule).
   * - ``chaid``
     - ``significant`` categorical, ``chi_square``, no pruning
     - Add ``numerical_split="chaid"`` and ``stop_alpha=0.05`` for CHAID's
       treatment of numerical attributes and its significance stop.
   * - ``ctree``
     - ``attribute_selection="ctree"``, ``chi_square``, no pruning
     - Chi-square / ANOVA tests instead of permutation tests.
   * - ``quest``
     - ``attribute_selection="significance"``, ``gini``,
       ``cv_cost_complexity``
     - Split point by Gini search on the chosen attribute.
   * - ``hddt``
     - ``hellinger``, no pruning, ``laplace`` leaves
     - Imbalanced data.
   * - ``ccpdt``
     - ``ccp``, ``fisher`` pruning
     - Imbalanced data; see the note on ``ccp``.
   * - ``extra_tree``
     - ``random`` numerical split, ``random`` attribute selection,
       ``max_features="sqrt"``
     - Ensemble member.
   * - ``random_tree``
     - ``random`` attribute selection, ``max_features="sqrt"``
     - Random Forest member.
   * - ``nbtree``
     - ``gain_ratio``, ``naive_bayes`` leaves, ``min_samples_leaf=10``
     - NB models in the leaves of a normally grown tree.
   * - ``cart_lc``
     - ``oblique_split="cart_lc"``, ``gini``, ``cv_cost_complexity``
     - CART with linear-combination splits; coefficient search as described
       in :ref:`tree-oblique-splits`.
   * - ``oc1``
     - ``oblique_split="oc1"``, ``twoing``, ``cv_cost_complexity``
     - OC1's search and its default twoing rule; OC1 itself prunes with a
       hold-out set.
   * - ``hhcart``
     - ``oblique_split="householder"``, ``gini``, ``cv_cost_complexity``
     - HHCART with the dominant eigenvector of each class.

.. figure:: ../_static/figures/trees/preset_boundaries.png
   :alt: Decision regions of eight presets on the two-moons data, with the
         number of leaves and cross-validated accuracy of each.
   :width: 95%

   Decision regions of eight presets on noisy two-moons data (300 cases).
   Unpruned ``id3`` and ``extra_tree`` produce many small regions; pruned and
   significance-stopped trees (``c45``, ``cart_cv``, ``ctree``, ``quest``)
   are much simpler at similar or better accuracy.

The paper notation and the 80-algorithm space
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Delibasic et al. (2011) name an algorithm by its components in the order
RIA-CSC-ES-PT (remove insignificant attributes, create split for categorical
attributes, evaluate split, prune tree). :meth:`~pywhibo.WhiBoTreeClassifier.from_code`
reads this notation:

.. list-table::
   :header-rows: 1
   :widths: 25 75

   * - Part
     - Codes
   * - RIA
     - ``C`` = ``"chi2_anova"``, ``!`` = none
   * - CSC
     - ``B`` = binary, ``M`` = multiway, ``S`` = significant, ``A`` = all
   * - ES
     - ``C`` = chi_square, ``I`` = information_gain, ``GR`` = gain_ratio,
       ``G`` = gini, ``D`` = distance
   * - PT
     - ``P`` = pessimistic, ``E`` = error_based, ``R`` = reduced_error,
       ``CCP`` = cost_complexity, ``!`` = none

For example ``"!-B-G-!"`` is CART without pruning, ``"!-M-GR-P"`` C4.5 with
pessimistic pruning and ``"C-S-D-!"`` the significance filter with CHAID
grouping and the Mantaras distance. :func:`~pywhibo.tree_component_grid`
returns the parameter grid of the 80 algorithms of the paper: 2 RIA x 4 CSC x
5 ES x 2 PT (none or pessimistic).

.. code-block:: python

   from sklearn.datasets import load_iris
   from sklearn.model_selection import GridSearchCV, ParameterGrid
   from pywhibo import WhiBoTreeClassifier, describe, tree_component_grid

   print(describe(WhiBoTreeClassifier.from_code("C-S-D-!")))
   print(len(ParameterGrid(tree_component_grid())))      # 80

   X, y = load_iris(return_X_y=True)
   search = GridSearchCV(WhiBoTreeClassifier(), tree_component_grid(), cv=3).fit(X, y)
   print(search.best_params_, round(search.best_score_, 3))

The paper's statistical comparison of these algorithms over many data sets is
reproduced by :doc:`experiments`.


Practical guidance
------------------

.. _tree-data-preparation:

Data preparation
~~~~~~~~~~~~~~~~

* **Scaling** is not needed: thresholds are invariant to monotone
  transformations of an attribute.
* **Categorical attributes** are handled natively. With a pandas DataFrame,
  columns of dtype object, string, category and bool are categorical
  automatically (``categorical_features="auto"``); otherwise pass
  ``categorical_features`` as indices, column names or a boolean mask. A NumPy
  array of strings is not detected; ``fit`` then fails with "could not convert
  string to float", so pass ``categorical_features`` explicitly. Categories are
  stored in ``categories_``. Do not one-hot encode categorical attributes for
  a tree: it turns one multiway or grouped split into many weak binary ones.
* **Missing values** need ``missing_values`` (see above); the default refuses
  them.
* **Weights**: ``fit(X, y, sample_weight=...)`` and ``class_weight`` (dict or
  ``"balanced"``) are supported by every component.

.. _tree-speed:

Speed
~~~~~

* The binary numerical split search is the hot loop. With numba installed
  (``pip install pywhibo[fast]``), ``engine="auto"`` uses a compiled,
  multi-threaded kernel for the ``information_gain``, ``gain_ratio``,
  ``gini``, ``chi_square`` and ``distance`` evaluations, and in the
  regression tree for ``squared_error``, ``friedman_mse`` and ``newton_gain``
  (with ``min_weight_leaf``, ``reg_lambda`` and ``reg_alpha``); both engines
  build the same trees. Other evaluations and split components use NumPy.
  Gradient boosting fits hundreds of regression trees, so it gains most: the
  ``xgboost`` ensemble preset (100 rounds, 20 000 x 20) takes about 11 s
  instead of 53 s, and the ``gbm`` preset about 6 s instead of 25 s.
* ``numerical_split="quantile"`` reduces the candidates on large nodes;
  ``"binned"`` computes the bins once per tree and searches histograms;
  ``attribute_selection="significance"`` searches one attribute per node.
* ``categorical_split="binary"`` is exponential up to
  ``max_exhaustive_categories``; lower it for attributes with many categories.
* ``cv_cost_complexity`` grows ``pruning_folds`` extra trees, ``surrogate``
  searches surrogates at every node, model leaves fit one model per leaf.
* Oblique splits add a search per node; ``lda`` is cheap and ``oc1`` is the
  most expensive (see :ref:`tree-oblique-splits`).

Inspection
~~~~~~~~~~

.. code-block:: python

   from sklearn.datasets import load_iris
   from pywhibo import WhiBoTreeClassifier, describe

   iris = load_iris()
   clf = WhiBoTreeClassifier.from_preset("cart_cv", random_state=0).fit(iris.data, iris.target)

   print(describe(clf))                    # components, sources, parameters
   print(clf.export_text(feature_names=iris.feature_names, decimals=2))
   print(clf.get_depth(), clf.get_n_leaves(), clf.weighted_average_tree_depth())
   print(clf.feature_importances_.round(3))

   root = clf.tree_                        # TreeNode
   print(root.feature, root.threshold, root.counts, [c.n_samples for c in root.children])

* :func:`~pywhibo.describe` lists the component of every sub-problem with its
  source (``format="markdown"`` gives a table).
* ``export_text`` prints the rules; leaves show the predicted class and the
  training counts per class.
* ``weighted_average_tree_depth()`` is the WATD complexity measure of the
  WhiBo papers: the depth of the leaves averaged over the training cases,
  i.e. the expected number of tests to classify a training case.
* ``tree_`` is the root ``pywhibo.tree.TreeNode``; every node has
  ``counts``, ``depth``, ``feature``, ``threshold`` / ``thresholds`` /
  ``groups``, ``children``, ``score``, ``default_child`` and, for leaves,
  ``value``.
* :func:`~pywhibo.catalogue` (``catalogue("tree")``) returns every component
  with its description and reference; :func:`~pywhibo.catalogue_frame` gives
  the same as a DataFrame.

Searching the component space
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Instead of choosing components by hand, :class:`~pywhibo.ComponentSearchCV`
searches the space built from the catalogue with the evolutionary algorithm of
Jovanovic et al. (2014); see :doc:`search`.

.. code-block:: python

   from sklearn.datasets import load_iris
   from pywhibo import ComponentSearchCV, WhiBoTreeClassifier

   X, y = load_iris(return_X_y=True)
   search = ComponentSearchCV(WhiBoTreeClassifier(), population_size=6, n_generations=3,
                              cv=3, random_state=0).fit(X, y)
   print(round(search.best_score_, 3))
   print(search.describe())


References
----------

* Bohanec, M., Bratko, I. (1994). Trading accuracy for simplicity in
  decision trees. *Machine Learning* 15:223-250.
* Breiman, L. (2001). Random forests. *Machine Learning* 45:5-32.
* Breiman, L., Friedman, J. H., Olshen, R. A., Stone, C. J. (1984).
  *Classification and Regression Trees*. Wadsworth.
* Buntine, W. (1992). Learning classification trees. *Statistics and
  Computing* 2(2):63-73.
* Cestnik, B. (1990). Estimating probabilities: a crucial task in machine
  learning. *ECAI*, pp. 147-149.
* Chen, T., Guestrin, C. (2016). XGBoost: a scalable tree boosting system.
  *KDD*, pp. 785-794.
* Cieslak, D. A., Chawla, N. V. (2008). Learning decision trees for
  unbalanced data. *ECML PKDD*.
* Cieslak, D. A., Hoens, T. R., Chawla, N. V., Kegelmeyer, W. P. (2012).
  Hellinger distance decision trees are robust and skew-insensitive. *Data
  Mining and Knowledge Discovery* 24:136-158.
* Coppersmith, D., Hong, S. J., Hosking, J. R. M. (1999). Partitioning
  nominal attributes in decision trees. *Data Mining and Knowledge Discovery*
  3(2):197-217.
* de Mantaras, R. L. (1991). A distance-based attribute selection measure for
  decision tree induction. *Machine Learning* 6:81-92.
* Delibasic, B., Jovanovic, M., Vukicevic, M., Suknovic, M., Obradovic, Z.
  (2011). Component-based decision trees for classification. *Intelligent
  Data Analysis* 15(5).
* Dietterich, T., Kearns, M., Mansour, Y. (1996). Applying the weak learning
  framework to understand and improve C4.5. *ICML*.
* Fayyad, U. M., Irani, K. B. (1993). Multi-interval discretization of
  continuous-valued attributes for classification learning. *IJCAI*,
  pp. 1022-1027.
* Ferri, C., Flach, P., Hernandez-Orallo, J. (2002). Learning decision trees
  using the area under the ROC curve. *ICML*, pp. 139-146.
* Frank, E., Witten, I. H. (1998). Using a permutation test for attribute
  selection in decision trees. *ICML*, pp. 152-160.
* Friedman, J. H. (1977). A recursive partitioning decision rule for
  nonparametric classification. *IEEE Transactions on Computers*
  C-26:404-408.
* Friedman, J. H. (2001). Greedy function approximation: a gradient boosting
  machine. *Annals of Statistics* 29:1189-1232.
* Geurts, P., Ernst, D., Wehenkel, L. (2006). Extremely randomized trees.
  *Machine Learning* 63:3-42.
* Hothorn, T., Hornik, K., Zeileis, A. (2006). Unbiased recursive
  partitioning: a conditional inference framework. *Journal of Computational
  and Graphical Statistics* 15:651-674.
* Jovanovic, M., Delibasic, B., Vukicevic, M., Suknovic, M., Martic, M.
  (2014). Evolutionary approach for automated component-based decision tree
  algorithm design. *Intelligent Data Analysis* 18(1):63-77.
* Kass, G. V. (1980). An exploratory technique for investigating large
  quantities of categorical data. *Applied Statistics* 29:119-127.
* Kearns, M., Mansour, Y. (1996). On the boosting ability of top-down
  decision tree learning algorithms. *STOC*.
* Kohavi, R. (1996). Scaling up the accuracy of naive-Bayes classifiers: a
  decision-tree hybrid. *KDD*, pp. 202-207.
* Landwehr, N., Hall, M., Frank, E. (2005). Logistic model trees. *Machine
  Learning* 59:161-205.
* Liu, W., Chawla, S., Cieslak, D. A., Chawla, N. V. (2010). A robust
  decision tree algorithm for imbalanced data sets. *SIAM SDM*, pp. 766-777.
* Loh, W.-Y. (2002). Regression trees with unbiased variable selection and
  interaction detection. *Statistica Sinica* 12:361-386.
* Loh, W.-Y. (2009). Improving the precision of classification trees.
  *Annals of Applied Statistics* 3(4):1710-1737.
* Loh, W.-Y., Shih, Y.-S. (1997). Split selection methods for classification
  trees. *Statistica Sinica* 7:815-840.
* Loh, W.-Y., Vanichsetakul, N. (1988). Tree-structured classification via
  generalized discriminant analysis. *Journal of the American Statistical
  Association* 83(403):715-725.
* Maszczyk, T., Duch, W. (2008). Comparison of Shannon, Renyi and Tsallis
  entropy used in decision trees. *ICAISC*, LNCS, pp. 643-651.
* Mehta, M., Rissanen, J., Agrawal, R. (1995). MDL-based decision tree
  pruning. *KDD*, pp. 216-221.
* Mingers, J. (1987). *Journal of the Operational Research Society*
  38:303-311 (critical value pruning).
* Mingers, J. (1989a). An empirical comparison of selection measures for
  decision-tree induction. *Machine Learning* 3:319-342.
* Mingers, J. (1989b). An empirical comparison of pruning methods for
  decision tree induction. *Machine Learning* 4:227-243.
* Murthy, S. K., Kasif, S., Salzberg, S. (1994). A system for induction of
  oblique decision trees. *Journal of Artificial Intelligence Research*
  2:1-32.
* Niblett, T., Bratko, I. (1986). Learning decision rules in noisy domains.
  *Research and Development in Expert Systems III*, pp. 25-34.
* Nowozin, S. (2012). Improved information gain estimates for decision tree
  induction. *ICML*.
* Provost, F., Domingos, P. (2003). Tree induction for probability-based
  ranking. *Machine Learning* 52:199-215.
* Quinlan, J. R. (1986). Induction of decision trees. *Machine Learning*
  1:81-106.
* Quinlan, J. R. (1987). Simplifying decision trees. *International Journal
  of Man-Machine Studies* 27:221-234.
* Quinlan, J. R. (1989). Unknown attribute values in induction. *Proc. 6th
  International Workshop on Machine Learning*, pp. 164-168.
* Quinlan, J. R. (1993). *C4.5: Programs for Machine Learning*. Morgan
  Kaufmann.
* Quinlan, J. R., Rivest, R. L. (1989). Inferring decision trees using the
  minimum description length principle. *Information and Computation*
  80(3):227-248.
* Tomita, T. M., Browne, J., Shen, C., et al. (2020). Sparse projection
  oblique randomer forests. *Journal of Machine Learning Research*
  21(104):1-39.
* Wang, Y., Song, C., Xia, S.-T. (2015). Unifying decision trees split
  criteria using Tsallis entropy. arXiv:1511.08136.
* Wickramarachchi, D. C., Robertson, B. L., Reale, M., Price, C. J., Brown,
  J. (2016). HHCART: an oblique decision tree. *Computational Statistics &
  Data Analysis* 96:12-23.
* Zighed, D. A., Ritschard, G., Marcellin, S. (2010). Asymmetric and sample
  size sensitive entropy measures for supervised learning. In *Advances in
  Intelligent Information Systems*, Springer, pp. 27-42.


.. _tree-component-reference:

Component reference (classification)
------------------------------------

Generated from the catalogue (:func:`~pywhibo.catalogue`).

.. include:: ../generated/components_tree.rst

Component reference (regression)
--------------------------------

.. include:: ../generated/components_tree_regression.rst
