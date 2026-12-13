Rule induction
==============

:class:`~pywhibo.WhiBoRuleClassifier` learns classification rules of the form
``IF condition AND condition ... THEN class``. It decomposes the family of
*separate-and-conquer* (covering) rule learners surveyed by Fuernkranz (1999)
into nine sub-problems. CN2, RIPPER, IREP, FOIL and PRISM are particular choices
of components, and every other combination is a valid learner too.

This page explains the generic algorithm, then every component of every
sub-problem: how it works, what it buys you, what it costs and when to choose
it. The last sections cover the interactions between components, the classic
presets, and practical advice.

.. contents:: On this page
   :local:
   :depth: 2


Overview
--------

The generic algorithm
~~~~~~~~~~~~~~~~~~~~~

A separate-and-conquer learner repeats two steps. It *conquers* a group of
examples by finding one rule that covers many examples of a class and few of the
others. It then *separates* those examples from the training set and learns the
next rule on what is left. In pseudo-code, with the parameter that selects each
component in brackets:

.. code-block:: text

   for each class (or for all classes at once)          [model_type]
       repeat                                            # the covering loop
           split the remaining examples into grow/prune  (only with rule_pruning)
           rule = initial rule                           [refinement]
           search for the best rule on the grow set:
               generate refinements of the current rule(s) [refinement]
               score every refinement                    [search_heuristic]
               discard rules that may not be emitted      [rule_stopping]
               keep the best one or the best few          [search_strategy]
           simplify the rule on the prune set             [rule_pruning]
           if the theory should stop: break               [theory_stopping]
           add the rule, remove the examples it covers
       optimise the rules of this class                  [post_processing]
   add a default rule for examples no rule covers        [default_rule]

The figure below shows the covering loop on a two-class problem. Each panel
learns one rule for class 1 (orange box), and the examples it covers are removed
(grey) before the next rule is learned. Class 0 is the largest class, so it is
predicted by the default rule.

.. figure:: ../_static/figures/rules/covering_loop.png
   :alt: Three steps of the covering loop and the final rule set.
   :width: 100%

   The covering loop (``model_type="frequency_ordered"``, beam search with the
   Laplace heuristic). Every rule is an axis-parallel box; later rules are
   learned only on the examples that earlier rules did not cover.

Conditions
~~~~~~~~~~

Rules are conjunctions of conditions over single features:

* a **numerical** feature gives ``feature <= t`` and ``feature > t``. The
  candidate thresholds ``t`` are midpoints between neighbouring distinct values;
  when there are more than ``max_thresholds`` (default 32) of them, an evenly
  spread subset is used;
* a **categorical** feature gives ``feature == value`` for every category, and
  with ``negated_conditions=True`` also ``feature != value`` (only for features
  with more than two categories).

All conditions are evaluated once, into a boolean table of examples by
conditions, so the cost of learning grows with the number of conditions:
roughly ``2 * max_thresholds`` per numerical feature plus one or two per
category.

A minimal example
~~~~~~~~~~~~~~~~~

.. code-block:: python

   from sklearn.datasets import load_breast_cancer
   from sklearn.model_selection import train_test_split
   from pywhibo import WhiBoRuleClassifier

   X, y = load_breast_cancer(return_X_y=True, as_frame=True)
   X_train, X_test, y_train, y_test = train_test_split(X, y, random_state=0, stratify=y)

   clf = WhiBoRuleClassifier.from_preset("ripper", random_state=0).fit(X_train, y_train)
   print(clf.export_text())
   print(clf.n_rules_, clf.score(X_test, y_test))

.. code-block:: text

     1: IF worst radius > 16.98 AND mean texture > 18.48 THEN class = 0  [109, 0]
     2: ELSE IF worst concave points > 0.1327 AND worst texture > 25.52 THEN class = 0  [24, 1]
     3: ELSE IF worst perimeter > 117.5 THEN class = 0  [20, 1]
     4: ELSE IF worst concave points > 0.1641 THEN class = 0  [2, 1]
        ELSE class = 1  [4, 264]
   4 0.937

The numbers in brackets are the weighted training examples of each class that
reach and satisfy the rule. Any other learner is a parameter change away:

.. code-block:: python

   clf = WhiBoRuleClassifier(
       search_strategy="beam", beam_width=3,
       search_heuristic="m_estimate", m=5,
       rule_stopping="min_coverage", min_coverage=5,
       model_type="unordered", conflict_resolution="laplace",
   ).fit(X_train, y_train)

The default estimator (no arguments) is a CN2-like unordered learner: beam
search of width 5, the Laplace heuristic, the likelihood-ratio significance test
with ``stopping_alpha=0.05``, no pruning and an unordered rule set with
``conflict_resolution="coverage"``.


Refinement operator (``refinement``)
------------------------------------

The refinement operator decides in which direction the space of rules is
searched.

``top_down`` (default)
   Start from the empty rule ``IF TRUE``, which covers everything, and add one
   condition at a time. Each step makes the rule more specific. This is the
   operator of CN2, RIPPER, FOIL and PRISM.

   *Gains*: cheap, because the coverage of all refinements of a rule is a single
   matrix product over the examples the rule covers; predictable; works with
   every search strategy and every rule pruning method. Rules come out short
   when the stopping criteria are sensible.

   *Drawbacks*: greedy specialisation can miss conditions that only help in
   combination (for example XOR-like interactions), because no single first
   condition looks good.

``bottom_up``
   Pick a random *seed* example of the target class, build the most specific
   rule that covers it (one equality per categorical value, and the tightest
   ``<=``/``>`` thresholds around every numerical value), then drop one
   condition at a time. Each step makes the rule more general. This is the
   AQ-style seeding of Michalski (1969).

   *Gains*: starts from a rule that is guaranteed to cover a real example, so
   it can find small, specific regions that top-down search walks past.

   *Drawbacks*: the initial rule has up to two conditions per feature, and each
   step evaluates the removal of every one of them on all remaining examples,
   so it is much slower and uses much more memory than top-down refinement on
   wide data. Results depend on the seed (set ``random_state``). With hill
   climbing, generalisation stops as soon as the score would decrease. The
   ``ripper_optimization`` post-processing cannot *revise* rules found
   bottom-up (it only tries replacements).

**How to choose**: use ``top_down``. Try ``bottom_up`` on small data with few
features when top-down rules miss small pockets of a class.


Search strategy (``search_strategy``)
-------------------------------------

The search strategy decides how many candidate rules are kept while a rule is
refined, and which rule is returned.

``hill_climbing``
   Keep one rule. At each step take the best refinement that the rule stopping
   criterion allows, until the rule is *complete* (covers no negatives, or
   reaches ``purity_threshold`` with ``rule_stopping="purity"``), no valid
   refinement is left, or ``max_conditions`` is reached. The **last** rule of
   the path is returned.

   *Gains*: the fastest strategy; one refinement step per condition. Combined
   with rule pruning (RIPPER, IREP) it is the standard design: grow greedily,
   then cut back.

   *Drawbacks*: because the last rule is returned, hill climbing without rule
   stopping or rule pruning grows rules until they are pure, which overfits
   noisy data.

``beam`` (default)
   Keep the ``beam_width`` best rules at each step (default 5, sensible range
   3-10), refine all of them, and return the **best valid rule seen** at any
   length. This is CN2's search.

   *Gains*: less myopic than hill climbing, and since the best rule seen is
   returned, a longer rule is kept only when it scores better than its shorter
   ancestors, which is a natural brake on overfitting for heuristics such as
   Laplace or the m-estimate.

   *Drawbacks*: cost grows linearly with ``beam_width``. With pure-precision
   heuristics, any rule that covers a single positive and no negative scores
   the maximum, so beam search finds many tiny rules unless rule stopping
   prevents it.

``exhaustive``
   Enumerate every conjunction of up to ``max_conditions`` conditions (2 when
   unset) and return the best valid one, in the spirit of OPUS (Webb, 1995).

   *Gains*: the optimal rule for the heuristic within the length limit; useful
   to study a heuristic without search effects.

   *Drawbacks*: the number of candidates grows as (number of conditions)
   raised to ``max_conditions``. With 30 numerical features and 32 thresholds
   there are about 2,000 conditions and two million pairs per rule. Keep
   ``max_conditions`` at 1 or 2, data small, and do not combine it with
   cross-validated grid searches.

``max_conditions`` (default ``None``) caps the length of rules for every
strategy; values of 2-5 give short, readable rules.

.. list-table:: Search strategies
   :header-rows: 1
   :widths: 18 22 20 40

   * - Strategy
     - Rule returned
     - Cost per rule
     - Typical use
   * - ``hill_climbing``
     - last on the path
     - lowest
     - RIPPER, IREP, FOIL, PRISM; with pruning
   * - ``beam``
     - best seen
     - ``beam_width`` times more
     - CN2; heuristics that trade coverage against precision
   * - ``exhaustive``
     - best of all up to ``max_conditions``
     - combinatorial
     - small studies of heuristics

**How to choose**: ``hill_climbing`` with rule pruning when you want few,
short rules quickly; ``beam`` with a corrected heuristic (``laplace``,
``m_estimate``) and a significance test when you want a robust rule set without
a pruning set.


Search heuristic (``search_heuristic``)
---------------------------------------

The heuristic scores candidate rules; larger is better. Every heuristic is a
function of the (weighted) number of positives ``p`` and negatives ``n`` a rule
covers, the positives ``P`` and negatives ``N`` of the current training set, and
for FOIL gain the counts ``p0``, ``n0`` of the rule being refined. *Positive*
means the rule's target class. For ``model_type="ordered"`` the rule has no
fixed target: each candidate is scored for every class and takes the class with
the best score (ties go to the class it covers most).

A useful picture is *coverage space* (Fuernkranz & Flach, 2005): plot ``n`` on
the x-axis and ``p`` on the y-axis. Every rule is a point; the empty rule is the
top-right corner ``(N, P)`` and the perfect rule the top-left corner ``(0, P)``.
A heuristic is characterised by its *isometrics*, the lines of equal score.

.. figure:: ../_static/figures/rules/heuristic_isometrics.png
   :alt: Isometrics of six heuristics in coverage space.
   :width: 100%

   Isometrics of six heuristics. Precision-like heuristics (top row) rotate
   around the origin: they ignore coverage, so a rule with ``p=1, n=0`` is as
   good as one with ``p=40, n=0``. WRAcc and the correlation have isometrics
   parallel to (or bending around) the diagonal and reward coverage. FOIL gain
   (here for the empty parent rule) rewards covering many positives.

Precision family
~~~~~~~~~~~~~~~~

``precision`` (PRISM; Cendrowska, 1987)
   .. math:: h = \frac{p}{p + n}

   The share of positives among the covered examples. *Gains*: simple, yields
   pure rules. *Drawbacks*: does not care about coverage, so it overfits: a rule
   covering one positive scores 1.0. Pair it with ``min_coverage`` or a
   significance test, or accept many small rules (as PRISM does).

``laplace`` (CN2 unordered; Clark & Boswell, 1991), default
   .. math:: h = \frac{p + 1}{p + n + k}

   with ``k`` the number of classes (2 when a target class is fixed). Precision
   pulled towards ``1/k``: a rule covering 1 positive scores 2/3, one covering
   20 positives scores 21/22. *Gains*: a cheap correction for small coverage,
   the standard choice for CN2-style learners. *Drawbacks*: the pull is fixed
   and weak for large data.

``m_estimate`` (Cestnik, 1990; Dzeroski et al., 1993)
   .. math:: h = \frac{p + m \cdot P / (P + N)}{p + n + m}

   Precision shrunk towards the class prior with weight ``m`` (default 2.0;
   searched over 1, 2, 5, 10, 22.466). *Gains*: one knob that moves the
   heuristic from precision (``m=0``) towards weighted relative accuracy (large
   ``m``), so it can be tuned to the noise level; it is often among the best
   heuristics in empirical comparisons. *Drawbacks*: one more parameter to tune.

``ccp`` (Class Confidence Proportion; Liu et al., 2010)
   .. math:: h = \frac{p/P}{p/P + n/N}

   Precision computed on true- and false-positive *rates* instead of counts.
   *Gains*: insensitive to the class distribution, so rules for a minority class
   are not penalised by the many majority examples; a good choice for imbalanced
   data. *Drawbacks*: like precision it ignores coverage.

Coverage-aware heuristics
~~~~~~~~~~~~~~~~~~~~~~~~~

``wracc`` (weighted relative accuracy; CN2-SD, Lavrac et al., 1999, 2004)
   .. math:: h = \frac{p + n}{P + N} \left( \frac{p}{p + n} - \frac{P}{P + N} \right)

   Coverage times the gain in precision over the prior. *Gains*: strongly
   prefers general rules; few, large rules; the standard heuristic for subgroup
   discovery. *Drawbacks*: the rules are often impure, so accuracy can be lower
   than with precision-like heuristics on clean data.

``correlation`` (Fossil; Fuernkranz, 1994)
   .. math:: h = \frac{p N - P n}{\sqrt{P N (p + n)(P + N - p - n)}}

   The phi coefficient between "covered" and "positive". *Gains*: balances
   precision and coverage without a parameter; symmetric in classes.
   *Drawbacks*: on very imbalanced data it behaves like coverage.

``accuracy`` (Fuernkranz, 1999)
   .. math:: h = \frac{p + N - n}{P + N}

   The accuracy of the rule if it were the whole theory, equivalent to
   ``p - n``. *Gains*: simple; prefers large rules. *Drawbacks*: covering one
   more positive and one more negative scores the same, so rules are often
   impure.

``relative_cost`` (Fuernkranz & Flach, 2005)
   .. math:: h = c \cdot \frac{p}{P} - (1 - c) \cdot \frac{n}{N}

   A weighted difference of true- and false-positive rates with ``cost`` ``c``
   (default 0.5; searched over 0.3, 0.5, 0.7). *Gains*: one parameter sets the
   slope of the isometrics: larger ``c`` rewards coverage, smaller ``c`` rewards
   purity; with ``c=0.5`` it is insensitive to class imbalance.
   *Drawbacks*: needs tuning.

Information-based heuristics
~~~~~~~~~~~~~~~~~~~~~~~~~~~~

``entropy`` (CN2; Clark & Niblett, 1989)
   .. math:: h = \sum_k \pi_k \log_2 \pi_k

   The negative entropy of the whole class distribution ``pi`` that the rule
   covers. It does not single out the target class, so it is the natural
   heuristic for ``model_type="ordered"``, where a rule's class is chosen after
   the fact. *Gains*: prefers rules dominated by any one class. *Drawbacks*:
   like precision it ignores coverage and favours tiny pure rules; use it with
   the likelihood-ratio test, as CN2 does.

``foil_gain`` (FOIL, RIPPER; Quinlan, 1990)
   .. math:: h = p \left( \log_2 \frac{p}{p + n} - \log_2 \frac{p_0}{p_0 + n_0} \right)

   The information gained by the refinement over the rule it refines
   (``p0``, ``n0``), weighted by the positives kept. *Gains*: prefers
   refinements that keep many positives while removing negatives, which suits
   greedy growth; the standard choice with hill climbing and pruning.
   *Drawbacks*: it is *relative* to the parent rule, so scores of rules of
   different lengths are not comparable. Use it with ``hill_climbing``; with
   ``beam`` or ``exhaustive`` search the "best rule seen" mixes scores of
   different lengths.

.. list-table:: Search heuristics at a glance
   :header-rows: 1
   :widths: 18 18 16 48

   * - Heuristic
     - Rewards coverage
     - Parameter
     - Use it for
   * - ``precision``
     - no
     - -
     - PRISM; pure rules on clean data
   * - ``laplace``
     - weakly
     - -
     - CN2 unordered; robust default
   * - ``m_estimate``
     - tunable
     - ``m``
     - best accuracy after tuning ``m``
   * - ``ccp``
     - no
     - -
     - imbalanced classes
   * - ``wracc``
     - strongly
     - -
     - subgroup discovery, few general rules
   * - ``correlation``
     - yes
     - -
     - parameter-free trade-off
   * - ``accuracy``
     - yes
     - -
     - large, impure rules
   * - ``relative_cost``
     - tunable
     - ``cost``
     - controlling the purity/coverage trade-off
   * - ``entropy``
     - no
     - -
     - ordered decision lists (CN2)
   * - ``foil_gain``
     - yes
     - -
     - hill climbing with pruning (FOIL, RIPPER, IREP)

**How to choose**: start with ``laplace`` (beam) or ``foil_gain`` (hill
climbing with pruning). Tune ``m_estimate`` when accuracy matters most. Use
``ccp`` or ``relative_cost`` for imbalanced data and ``wracc`` when you want a
handful of descriptive rules.

A heuristic can also be any callable with the signature
``h(p, n, P, N, p0, n0, counts, **options)`` that returns one score per
candidate (arrays in, array out; ``options`` holds ``n_classes``, ``m`` and
``cost``):

.. code-block:: python

   import numpy as np

   def lift(p, n, P, N, p0, n0, counts, **options):
       precision = np.where(p + n > 0, p / np.maximum(p + n, 1e-12), 0.0)
       return precision / (P / (P + N))

   WhiBoRuleClassifier(search_heuristic=lift, rule_stopping="min_coverage")


Rule stopping (``rule_stopping``)
---------------------------------

Rule stopping (pre-pruning) decides which candidate rules may be emitted. A
candidate that fails the criterion is *invalid*: hill climbing never moves to it
and beam search never returns it. ``None`` accepts every rule that covers at
least one positive.

``min_coverage``
   The rule must cover at least ``min_coverage`` weighted positives (default 2;
   searched over 1, 2, 5). Because specialisation can only shrink coverage, beam
   search also drops such candidates from the beam. *Gains*: the simplest and
   cheapest guard against tiny rules; easy to explain. *Drawbacks*: a fixed
   count ignores data size and noise level; scale it with the data (for example
   1-2 % of the training set).

``likelihood_ratio`` (CN2; Clark & Niblett, 1989), default
   The covered class counts ``f_k`` are compared with the counts ``e_k``
   expected under the class distribution of the current training set:

   .. math:: \mathrm{LRS} = 2 \sum_k f_k \ln \frac{f_k}{e_k}

   and the rule is valid when the chi-square p-value (``k - 1`` degrees of
   freedom) is below ``stopping_alpha`` (default 0.05; searched over 0.01, 0.05,
   0.1). *Gains*: adapts to sample size, so rules for small groups must be
   very pure while rules for large groups may be less so; the best-studied
   pre-pruning criterion. *Drawbacks*: the significance threshold is a heuristic
   (the many tests are not corrected for multiplicity); with small data it can
   reject every rule, and you get only the default rule.

``mdl`` (FOIL; Quinlan, 1990)
   A rule must save more bits than it costs. Without the rule the labels of the
   ``p + n`` covered examples cost ``(p + n) H(P/(P + N))`` bits, with it
   ``(p + n) H(p/(p + n))`` bits, and the rule costs
   ``n_conditions * log2(number of candidate conditions)`` bits:

   .. math:: (p + n)\,[H(\tfrac{P}{P+N}) - H(\tfrac{p}{p+n})] > L \log_2 C

   *Gains*: parameter-free; longer rules must earn their extra conditions.
   *Drawbacks*: an approximation in the spirit of FOIL and RIPPER, not their
   exact encoding; on data with many thresholds ``log2 C`` is large and few
   rules qualify.

``purity``
   Every candidate is valid, but refinement stops once the rule's precision
   reaches ``purity_threshold`` (default 0.9; searched over 0.8, 0.9, 0.95).
   *Gains*: shorter rules than growing to full purity, with a transparent
   meaning ("90 % of the covered cases are of this class"). *Drawbacks*: does
   not prevent small rules; on noisy data the threshold may never be reached.

**How to choose**: ``likelihood_ratio`` for CN2-style beam search,
``min_coverage`` for a simple size guard, and none at all when rule pruning and
theory stopping do the work (RIPPER, IREP).


.. _rules-rule-pruning:

Rule pruning (``rule_pruning``)
-------------------------------

Rule pruning (post-pruning of single rules) needs a pruning set. Before each
rule is learned, a random stratified fraction ``prune_fraction`` (default 1/3;
searched over 1/4, 1/3, 1/2) of the remaining examples is held out. The rule is
grown on the rest and then simplified on the pruning set. If the pruned rule is
empty or no longer covers its class at a higher rate than the class prior on all
remaining examples, the grown rule is kept instead. ``None`` (default) does not
prune.

``rep`` (Reduced Error Pruning; Brunk & Pazzani, 1991)
   Repeatedly delete the condition, anywhere in the rule, whose deletion does
   not lower the rule's accuracy ``(p + N - n)/(P + N)`` on the pruning set.

``irep`` (IREP; Fuernkranz & Widmer, 1994)
   Delete a *final sequence* of conditions: keep the prefix that maximises
   ``(p + N - n)/(P + N)`` on the pruning set (shorter on ties).

``ripper`` (RIPPER; Cohen, 1995)
   Keep the prefix that maximises

   .. math:: v = \frac{p - n}{p + n}

   on the pruning set (shorter on ties). Unlike the accuracy metric this does
   not reward a rule for the negatives it leaves uncovered, so it prunes less
   aggressively on imbalanced data.

*Gains of rule pruning*: much shorter, more general rules; robustness to label
noise; the grow-then-prune design makes hill climbing usable on noisy data.

*Drawbacks*: a third of the data is not used to grow each rule, which hurts on
small data sets; results depend on ``random_state``. Most importantly, **rule
pruning alone does not stop the covering loop**. Without a theory stopping
criterion the loop continues until every positive is covered, and the last rules
are learned on a handful of positives with tiny pruning sets, so they are pruned
to one or two conditions and cover many negatives. On noisy data this can be
much worse than not pruning at all:

.. figure:: ../_static/figures/rules/pruning_effect.png
   :alt: Number of rules and accuracy of rule stopping and rule pruning variants.
   :width: 100%

   Hill climbing with FOIL gain and a frequency-ordered list on 600 examples
   with 15 % flipped labels (5-fold cross-validation). Rule stopping (blue)
   shrinks the theory moderately. Pruning without theory stopping (vermilion)
   is the worst variant. Pruning combined with its theory stopping criterion
   (orange) gives 4-8 rules and the best accuracy; the full RIPPER preset is
   best.

**How to choose**: always pair rule pruning with theory stopping, as the
original algorithms do: ``irep`` with ``accuracy_on_prune_set`` (IREP),
``ripper`` with ``mdl`` (RIPPER). ``rep`` prunes most thoroughly but evaluates
every deletion, so it is slower; use it on small data or when rules must be
very short.


.. _rules-theory-stopping:

Theory stopping (``theory_stopping``)
-------------------------------------

Theory stopping decides when the covering loop ends before all positives are
covered. It is checked after a rule has been grown and pruned, and if it fires
the rule is discarded. ``None`` (default) runs the loop until all positives
are covered or no valid rule can be found.

``max_rules``
   Stop after ``max_rules`` rules (per class; per model for
   ``model_type="ordered"``; searched over 3, 5, 10, 20). *Gains*: a hard
   bound on model size, for example to fit a rule list on a slide. *Drawbacks*:
   ignores the quality of the rules.

``accuracy_on_prune_set`` (IREP)
   Stop when the new rule's precision on the pruning set is below 50 % (on the
   grow set when there is no pruning set). *Gains*: cheap, stops as soon as the
   rules become worse than guessing. *Drawbacks*: on small classes the pruning
   set is small and the test is noisy; IREP is known to stop too early on some
   data sets (Cohen, 1995).

``mdl`` (RIPPER)
   After each rule, compute the description length of the class's rule set:
   bits for the rules plus bits for their exceptions (false positives among the
   covered and false negatives among the uncovered examples). Stop when it
   exceeds the smallest description length seen so far by more than
   ``mdl_slack`` bits (default 64; searched over 32, 64). Each rule of ``k``
   conditions out of ``C`` candidates costs

   .. math:: \tfrac{1}{2}\left(\log_2(k + 1) + S(C, k, k/C)\right)

   bits, with ``S`` the bits to encode a subset of ``k`` of ``C`` items. *Gains*:
   balances rule set size against errors without a pruning set, and is less
   prone to stopping early than IREP's test. *Drawbacks*: an approximation of
   RIPPER's encoding; the slack is a heuristic.

**How to choose**: use the criterion that belongs to the pruning method (see
above); use ``max_rules`` when you need a size bound.


.. _rules-post-processing:

Post-processing (``post_processing``)
-------------------------------------

Post-processing revisits the finished rule set of one class.

``ripper_optimization`` (RIPPER; Cohen, 1995)
   For ``optimization_rounds`` rounds (default 2; searched over 1, 2), every rule
   is compared with a *replacement* (a new rule grown and pruned from scratch)
   and a *revision* (the rule grown further, then pruned), both learned on the
   class data not covered by the other rules. The variant that gives the whole
   rule set the smallest description length is kept. Rules are then added for
   positives that are still uncovered, and finally rules whose removal shortens
   the description length are deleted.

   *Gains*: repairs the greedy, one-rule-at-a-time construction; in RIPPER this
   step is responsible for much of the accuracy gain over IREP. *Drawbacks*:
   several times slower than the covering loop itself. This is a simplified
   version: the variants are pruned with the configured rule pruning on a
   random pruning set, not with RIPPER's whole-rule-set pruning metric.

Post-processing has **no effect with** ``model_type="ordered"`` (it is applied
per class).


Model type (``model_type``)
---------------------------

The model type decides for which classes rules are learned, which examples are
removed after each rule, and how a prediction is made.

``frequency_ordered`` (RIPPER)
   Classes are processed from the least to the most frequent. For each class a
   rule set is learned against all remaining classes; then the examples of that
   class and the examples covered by its rules are removed. The most frequent
   class gets no rules and becomes the default. Prediction: the first rule that
   fires decides (a decision list).

   *Gains*: few rules, because the largest class is described only by the
   default rule; a natural fit for two-class problems with a "positive" minority
   class. *Drawbacks*: rules of later classes are only valid after the earlier
   rules failed, so they cannot be read alone; the class order is fixed by
   frequency.

``ordered`` (CN2)
   Rules are learned for all classes at once: each rule predicts the class that
   scores best, all examples it covers (of any class) are removed, and the loop
   continues until one class is left. Prediction: the first rule that fires.

   *Gains*: compact and accurate decision lists; each rule can pick whichever
   class is easiest to describe next. *Drawbacks*: as with every decision list,
   rule ``i`` means "conditions of rule ``i`` AND none of the earlier rules";
   ``post_processing`` is ignored; best used with the class-neutral ``entropy``
   heuristic.

``unordered`` (CN2 unordered, PRISM, FOIL), default
   An independent rule set is learned for every class against all the others,
   removing only the covered *positives* after each rule. Prediction combines all
   rules that fire, by ``conflict_resolution``:

   * ``"coverage"`` (default): sum the class counts of all firing rules and
     apply the Laplace correction (CN2 unordered);
   * ``"laplace"``: use the firing rule with the highest Laplace accuracy
     (PRISM).

   *Gains*: every rule is a stand-alone statement that can be read and checked
   on its own, the most interpretable representation; all classes are described.
   *Drawbacks*: more rules (one set per class), slower, and the overlaps between
   rules of different classes need conflict resolution.

.. figure:: ../_static/figures/rules/model_types.png
   :alt: Decision regions of three model types on three-class data.
   :width: 100%

   Decision regions of the three model types on the same three-class data. The
   unordered rule set needs the most rules; the frequency-ordered list the
   fewest, because the largest class is the default.

.. list-table:: Model types
   :header-rows: 1
   :widths: 20 22 18 40

   * - Model type
     - Classes with rules
     - Removed after a rule
     - Prediction
   * - ``frequency_ordered``
     - all but the largest
     - all covered examples
     - first firing rule
   * - ``ordered``
     - any, rule by rule
     - all covered examples
     - first firing rule
   * - ``unordered``
     - every class
     - covered positives only
     - all firing rules, ``conflict_resolution``

**How to choose**: ``unordered`` when each rule must be readable alone;
``frequency_ordered`` for the smallest models and two-class problems;
``ordered`` for compact multi-class lists.


Default rule (``default_rule``)
-------------------------------

The default rule predicts for examples that no rule covers.

``uncovered`` (CN2), default
   The class distribution of the training examples that no rule covers. If every
   training example is covered, the whole training distribution is used.
   *Gains*: for decision lists this is the natural "else" class.

``majority``
   The class distribution of the whole training set (PRISM). *Gains*: stable
   when very few examples are left uncovered.

Every rule (including the default) predicts Laplace-corrected class
frequencies, ``(counts + 1) / (total + n_classes)``, so
:meth:`~pywhibo.WhiBoRuleClassifier.predict_proba` is never exactly 0 or 1.
``default_rule`` is not part of the automatic search space
(:func:`~pywhibo.search_space_from_catalogue` skips it unless included).


Interactions between components
-------------------------------

* **Rule pruning needs theory stopping.** See the figure in :ref:`rules-rule-pruning`. ``irep`` + ``accuracy_on_prune_set`` and ``ripper`` + ``mdl``
  are the designed pairs.
* **Hill climbing needs a brake.** It returns the last rule of its path, so with
  neither rule stopping nor rule pruning it grows rules until they are pure.
  Beam search is safer, as it returns the best rule seen.
* **Precision-like heuristics need rule stopping.** ``precision``, ``entropy``
  and ``ccp`` score a one-example pure rule as highly as any; combine them with
  ``min_coverage`` or ``likelihood_ratio``.
* **FOIL gain belongs to hill climbing.** Its scores are relative to the parent
  rule and are not comparable across rule lengths.
* **Heuristics for ordered lists.** With ``model_type="ordered"`` each candidate
  is scored for every class; class-neutral ``entropy`` is the natural choice,
  and class-specific heuristics such as ``laplace`` work as well.
* **Post-processing and ordered lists.** ``post_processing`` has no effect with
  ``model_type="ordered"``. Its revision step needs ``refinement="top_down"``.
* **Exhaustive search and bottom-up refinement** are expensive. Do not put them in
  cross-validated searches over large data.
* **conflict_resolution** is used only by ``model_type="unordered"``;
  ``max_rules`` counts rules per class except for ordered lists.
* Invalid names raise ``ValueError`` listing the available components;
  numerical parameters are checked (``prune_fraction`` and ``stopping_alpha`` in
  (0, 1), ``purity_threshold`` in (0, 1], integers for ``beam_width``,
  ``max_conditions``, ``max_rules``, ``optimization_rounds`` and
  ``max_thresholds``).

The estimator is a classifier only; there is no rule regressor.


Reproducing known algorithms
----------------------------

:meth:`~pywhibo.WhiBoRuleClassifier.from_preset` returns a classic learner;
keyword arguments override any component:

.. code-block:: python

   WhiBoRuleClassifier.from_preset("ripper", random_state=0)
   WhiBoRuleClassifier.from_preset("cn2_unordered", beam_width=10)

.. list-table:: Presets
   :header-rows: 1
   :widths: 14 15 13 13 14 15 16

   * - Preset
     - Search
     - Heuristic
     - Rule stopping
     - Rule pruning
     - Theory stopping / post-processing
     - Model type
   * - ``cn2_ordered``
     - beam, width 5
     - ``entropy``
     - ``likelihood_ratio``, alpha 0.01
     - -
     - -
     - ``ordered``
   * - ``cn2_unordered``
     - beam, width 5
     - ``laplace``
     - ``likelihood_ratio``, alpha 0.01
     - -
     - -
     - ``unordered``, coverage
   * - ``ripper``
     - hill climbing
     - ``foil_gain``
     - -
     - ``ripper``, 1/3
     - ``mdl`` (slack 64) / ``ripper_optimization`` (2 rounds)
     - ``frequency_ordered``
   * - ``irep``
     - hill climbing
     - ``foil_gain``
     - -
     - ``irep``, 1/3
     - ``accuracy_on_prune_set``
     - ``frequency_ordered``
   * - ``foil``
     - hill climbing
     - ``foil_gain``
     - ``mdl``
     - -
     - -
     - ``unordered``, coverage
   * - ``prism``
     - hill climbing
     - ``precision``
     - -
     - -
     - -
     - ``unordered``, laplace; ``majority`` default

On the breast cancer data (569 examples, 30 numerical features, 5-fold
cross-validation) the presets give:

.. list-table::
   :header-rows: 1
   :widths: 25 25 25 25

   * - Preset
     - Accuracy
     - Rules
     - Fit time (s)
   * - ``cn2_ordered``
     - 0.926
     - 17
     - 0.76
   * - ``cn2_unordered``
     - 0.953
     - 31
     - 3.0
   * - ``ripper``
     - 0.938
     - 4
     - 1.36
   * - ``irep``
     - 0.902
     - 3
     - 0.24
   * - ``foil``
     - 0.889
     - 3
     - 0.56
   * - ``prism``
     - 0.951
     - 44
     - 2.06

The trade-off is typical: unordered CN2 and PRISM are accurate but large; RIPPER
is almost as accurate with a tenth of the rules.

**How close are the presets?** They follow the published designs, with these
known approximations:

* RIPPER's description length and its optimisation phase are simplified (see
  :ref:`rules-theory-stopping` and :ref:`rules-post-processing`).
* FOIL is propositional: it learns from a feature table, not first-order
  relations, and its stopping criterion is the approximate ``mdl`` rule stopping.
* Numerical features use at most ``max_thresholds`` candidate thresholds, while
  the original programs use all of them.
* The original CN2 and RIPPER handle missing values in their own ways; here a
  missing value never satisfies a condition (see below).


Practical guidance
------------------

Data preparation
~~~~~~~~~~~~~~~~

* **Categorical features** are used directly, without encoding. Columns of a
  pandas DataFrame with object, string or boolean dtype are categorical
  (``categorical_features="auto"``); otherwise pass a boolean mask, indices or
  column names.
* **Missing values** (``NaN`` or ``None``) are allowed. A missing value never
  satisfies a condition, so such an example is not covered by rules that test
  that feature and ends up with a rule that does not test it, or with the
  default rule. **Unseen categories** at prediction time behave the same.
* **Scaling** is not needed: thresholds are taken from the data.
* ``sample_weight`` is supported; all counts are weighted.

.. code-block:: python

   import numpy as np
   import pandas as pd

   rng = np.random.RandomState(0)
   X = pd.DataFrame({
       "outlook": rng.choice(["sunny", "overcast", "rain"], 200),
       "windy": rng.choice(["yes", "no"], 200),
       "temperature": rng.normal(20, 5, 200).round(1),
   })
   y = np.where((X.outlook == "overcast") | ((X.outlook == "rain") & (X.windy == "no")),
                "play", "stay")
   X.loc[::17, "temperature"] = np.nan

   clf = WhiBoRuleClassifier.from_preset("cn2_unordered").fit(X, y)
   print(clf.categorical_features_)   # [ True  True False]
   print(clf.export_text())

.. code-block:: text

     1: IF outlook == overcast THEN class = play  [64, 0]
     2: IF outlook == rain AND windy == no THEN class = play  [38, 0]
     3: IF outlook == sunny THEN class = stay  [0, 74]
     4: IF windy == yes AND outlook == rain THEN class = stay  [0, 24]
        DEFAULT class = play  [102, 98]

Speed and memory
~~~~~~~~~~~~~~~~

* The condition table has one column per condition. Lower ``max_thresholds``
  (8 or 16) for large or wide data; it rarely costs accuracy.
* ``max_conditions`` bounds the depth of the search.
* Hill climbing is the fastest strategy; the cost of beam search grows with
  ``beam_width``. ``unordered`` models learn one rule set per class and are the
  slowest model type; ``ripper_optimization`` multiplies the fit time.
* Avoid ``exhaustive`` search and ``bottom_up`` refinement on more than a few
  hundred examples or a few dozen conditions, and never inside large grid
  searches.

Inspecting the model
~~~~~~~~~~~~~~~~~~~~

* :meth:`~pywhibo.WhiBoRuleClassifier.export_text` prints the rules in
  prediction order, with ``ELSE`` for decision lists and the default rule last.
* ``rules_`` is a list of ``Rule`` objects with ``conditions`` (each with
  ``feature``, ``feature_name``, ``op`` and ``value``), ``prediction``,
  ``counts``, ``coverage``, ``n_conditions`` and the Laplace-corrected
  ``proba``. For decision lists ``counts`` are the examples *reaching* the
  rule. ``default_rule_``, ``n_rules_``, ``categorical_features_`` and
  ``categories_`` complete the picture.
* :func:`~pywhibo.describe` lists the components in use.

.. code-block:: python

   from pywhibo import describe

   rule = clf.rules_[0]
   print(rule.prediction, rule.n_conditions, rule.coverage)
   for condition in rule.conditions:
       print(condition.feature_name, condition.op, condition.value)
   print(describe(clf))

Searching the component space
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

:func:`~pywhibo.rule_component_grid` returns a scikit-learn parameter grid of
3 model types x 2 search strategies x 10 heuristics x 3 rule stopping criteria
(none, ``min_coverage``, ``likelihood_ratio``) x 3 rule pruning methods (none,
``irep``, ``ripper``) = 540 algorithms. Narrow it before searching:

.. code-block:: python

   from sklearn.datasets import load_iris
   from sklearn.model_selection import GridSearchCV
   from pywhibo import WhiBoRuleClassifier, rule_component_grid

   X, y = load_iris(return_X_y=True)
   grid = rule_component_grid()
   grid["model_type"] = ["unordered"]
   grid["search_strategy"] = ["hill_climbing"]        # 90 combinations
   search = GridSearchCV(WhiBoRuleClassifier(random_state=0), grid, cv=3).fit(X, y)
   print(search.best_params_)

:class:`~pywhibo.ComponentSearchCV` searches the full catalogue (including
theory stopping, post-processing and component parameters such as ``m`` or
``beam_width``) with an evolutionary algorithm:

.. code-block:: python

   from pywhibo import ComponentSearchCV, search_space_from_catalogue

   space = search_space_from_catalogue(WhiBoRuleClassifier(),
                                       exclude=["refinement", "search_strategy"])
   search = ComponentSearchCV(WhiBoRuleClassifier(search_strategy="hill_climbing",
                                                  random_state=0),
                              search_space=space, population_size=6,
                              n_generations=4, cv=3, random_state=0).fit(X, y)
   print(search.describe())

Excluding ``refinement`` and ``search_strategy`` keeps bottom-up refinement and
exhaustive search out of the search, which keeps it fast.

Common errors and surprises
~~~~~~~~~~~~~~~~~~~~~~~~~~~

* *Only the default rule is learned*: the stopping criterion is too strict for
  the data size (``likelihood_ratio`` with a small ``stopping_alpha``,
  ``mdl`` with many conditions). Relax ``stopping_alpha`` or use
  ``min_coverage``.
* *Hundreds of tiny rules*: a precision-like heuristic with no rule stopping, or
  hill climbing without a brake.
* *Pruning made it worse*: add the matching theory stopping criterion.
* *Results change between runs*: rule pruning, ``bottom_up`` and
  ``ripper_optimization`` are random; set ``random_state``.
* ``ValueError: Feature j is not numerical``: a string column in a NumPy array;
  pass a DataFrame or declare it in ``categorical_features``.


References
----------

* Brunk, C., Pazzani, M. (1991). An investigation of noise-tolerant relational
  concept learning algorithms. *Machine Learning Workshop*, pp. 389-393.
* Cendrowska, J. (1987). PRISM: An algorithm for inducing modular rules.
  *International Journal of Man-Machine Studies* 27:349-370.
* Cestnik, B. (1990). Estimating probabilities: a crucial task in machine
  learning. *ECAI*, pp. 147-149.
* Clark, P., Niblett, T. (1989). The CN2 induction algorithm. *Machine
  Learning* 3:261-283.
* Clark, P., Boswell, R. (1991). Rule induction with CN2: some recent
  improvements. *EWSL*, pp. 151-163.
* Cohen, W. W. (1995). Fast effective rule induction. *ICML*, pp. 115-123.
* Dzeroski, S., Cestnik, B., Petrovski, I. (1993). Using the m-estimate in rule
  induction. *Journal of Computing and Information Technology* 1:37-46.
* Fuernkranz, J. (1994). Fossil: A robust relational learner. *ECML*,
  pp. 101-117.
* Fuernkranz, J. (1999). Separate-and-conquer rule learning. *Artificial
  Intelligence Review* 13:3-54.
* Fuernkranz, J., Flach, P. A. (2005). ROC 'n' rule learning: towards a better
  understanding of covering algorithms. *Machine Learning* 58:39-77.
* Fuernkranz, J., Widmer, G. (1994). Incremental reduced error pruning. *ICML*,
  pp. 70-77.
* Lavrac, N., Flach, P., Zupan, B. (1999). Rule evaluation measures: a unifying
  view. *ILP*, pp. 174-185.
* Lavrac, N., Kavsek, B., Flach, P., Todorovski, L. (2004). Subgroup discovery
  with CN2-SD. *Journal of Machine Learning Research* 5:153-188.
* Liu, W., Chawla, S., Cieslak, D. A., Chawla, N. V. (2010). A robust decision
  tree algorithm for imbalanced data sets. *SIAM SDM*, pp. 766-777.
* Michalski, R. S. (1969). On the quasi-minimal solution of the general covering
  problem. *International Symposium on Information Processing*, pp. 125-128.
* Quinlan, J. R. (1990). Learning logical definitions from relations. *Machine
  Learning* 5:239-266.
* Webb, G. I. (1995). OPUS: An efficient admissible algorithm for unordered
  search. *Journal of Artificial Intelligence Research* 3:431-465.


Component reference
-------------------

.. include:: ../generated/components_rules.rst
