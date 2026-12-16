"""Reusable components (RCs) of the generic ensemble.

Sub-problems of :class:`~pywhibo.WhiBoEnsembleClassifier`:

* Sample instances  (``sampling``)          - which training cases each member sees
* Sample features   (``feature_sampling``)  - which (transformed) features it sees
* Reweight instances (``reweighting``)      - boosting weight update between members
* Combine members   (``combination``)       - how member outputs become one prediction
* Prune ensemble    (``ensemble_pruning``)  - which members are kept

Component signatures
--------------------
``sampling(y, rng, max_samples) -> indices`` (in-bag row indices, repeats allowed).

``feature_sampling(X, rng, max_features=..., rotation_group_size=...) -> FeatureMap``.

``reweighting(y, proba, weights, n_classes, learning_rate) -> (weights, alpha, stop)``
where ``proba`` are the member's training probabilities and ``alpha`` its vote weight.

``combination`` is a class with ``fit(oof_probas, y, n_classes)`` and
``combine(probas, weights)``; ``probas`` has shape ``(n_members, n_samples,
n_classes)`` and ``weights`` shape ``(n_members,)`` or ``(n_members,
n_samples)`` (zeros exclude a member for a sample, used for out-of-bag
estimates). A plain callable ``f(probas, weights) -> proba`` also works.

``ensemble_pruning(predictions, y, accuracies, n_keep) -> member indices``
where ``predictions`` has shape ``(n_members, n_samples)``.
"""

from __future__ import annotations

import numbers

import numpy as np

from .._registry import Registry

_EPS = 1e-12


# ----------------------------------------------------------------------
# Helpers
# ----------------------------------------------------------------------


def resolve_count(value, total, name):
    """Number of items given an int, a fraction in (0, 1], ``"sqrt"`` or ``"log2"``."""
    if isinstance(value, str):
        if value == "sqrt":
            return max(1, int(np.sqrt(total)))
        if value == "log2":
            return max(1, int(np.log2(total))) if total > 1 else 1
        raise ValueError(f"{name} must be an int, a float in (0, 1], 'sqrt' or 'log2'.")
    if isinstance(value, numbers.Integral) and not isinstance(value, bool):
        if value < 1:
            raise ValueError(f"{name} must be >= 1, got {value}.")
        return min(int(value), total)
    if isinstance(value, numbers.Real) and 0.0 < value <= 1.0:
        return max(1, int(round(value * total)))
    raise ValueError(f"{name} must be an int, a float in (0, 1], 'sqrt' or 'log2', got {value!r}.")


def one_hot_votes(probas):
    """Turn probabilities into one-hot votes for the most probable class."""
    probas = np.asarray(probas)
    votes = np.zeros_like(probas, dtype=float)
    np.put_along_axis(votes, probas.argmax(axis=-1)[..., None], 1.0, axis=-1)
    return votes


def _member_weights(weights, probas):
    w = np.asarray(weights, dtype=float)
    if w.ndim == 1:
        w = np.broadcast_to(w[:, None], probas.shape[:2])
    return w


def _normalize_rows(scores):
    total = scores.sum(axis=-1, keepdims=True)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(total > 0, scores / np.where(total > 0, total, 1.0), np.nan)


# ----------------------------------------------------------------------
# Sample instances
# ----------------------------------------------------------------------


def no_sampling(y, rng, max_samples=1.0):
    """Every member is trained on the whole training set."""
    return np.arange(len(y))


def bootstrap(y, rng, max_samples=1.0):
    """Draw ``max_samples`` cases with replacement (Breiman, 1996)."""
    n = len(y)
    return rng.randint(0, n, size=resolve_count(max_samples, n, "max_samples"))


def subsample(y, rng, max_samples=0.632):
    """Draw ``max_samples`` cases without replacement (subagging)."""
    n = len(y)
    return np.sort(rng.choice(n, size=resolve_count(max_samples, n, "max_samples"), replace=False))


def balanced_bootstrap(y, rng, max_samples=1.0):
    """Bootstrap the same number of cases from every class.

    Each class contributes ``max_samples`` times the size of the smallest class,
    drawn with replacement, as in balanced bagging / balanced random forests
    (Chen, Liaw & Breiman, 2004).
    """
    y = np.asarray(y)
    classes, counts = np.unique(y, return_counts=True)
    size = resolve_count(max_samples, int(counts.min()), "max_samples")
    parts = [rng.choice(np.flatnonzero(y == c), size=size, replace=True) for c in classes]
    return np.concatenate(parts)


def goss(y, rng, max_samples=1.0, *, gradients=None, hessians=None, top_rate=0.2,
         other_rate=0.1, iteration=None, learning_rate=None):
    """Gradient-based one-side sampling (LightGBM; Ke et al., 2017).

    Keeps the ``top_rate`` share of cases with the largest ``|g h|`` (summed over the
    outputs) and draws ``other_rate`` of all cases from the rest, whose weights are
    multiplied by ``(1 - top_rate) / other_rate`` so that the gradient sums stay unbiased.
    As in LightGBM, the first ``1 / learning_rate`` rounds use every case. Needs the
    gradients, i.e. a gradient boosting step. Returns ``(indices, weight_multipliers)``.
    """
    if gradients is None:
        raise ValueError("sampling='goss' samples by gradient: use it with a gradient boosting "
                         "step (reweighting='gradient', 'treeboost' or 'newton').")
    n = len(y)
    everything = np.arange(n)
    if iteration is not None and learning_rate and iteration < int(1.0 / learning_rate):
        return everything, np.ones(n)
    top_k, other_k = int(n * top_rate), int(n * other_rate)
    if other_k < 1 or top_k + other_k >= n:
        return everything, np.ones(n)
    g = np.asarray(gradients, dtype=float).reshape(n, -1)
    h = np.ones_like(g) if hessians is None else np.asarray(hessians, dtype=float).reshape(n, -1)
    score = np.abs(g * h).sum(axis=1)
    order = np.argsort(-score, kind="mergesort")
    other = rng.choice(order[top_k:], size=other_k, replace=False)
    idx = np.sort(np.concatenate([order[:top_k], other]))
    amplify = np.ones(n)
    amplify[other] = (n - top_k) / other_k
    return idx, amplify[idx]


goss.gradient_based = True


SAMPLING = Registry("sample instances", family="ensemble", parameter="sampling")
SAMPLING.add(
    "none", no_sampling, ("all", "!"),
    description="Every member sees the whole training set.",
    source="Boosting, Random Subspace", reference="Freund & Schapire (1997), JCSS 55:119-139.",
)
SAMPLING.add(
    "bootstrap", bootstrap, ("bagging", "b"),
    description="Draw cases with replacement; leaves out-of-bag cases for validation.",
    source="Bagging", reference="Breiman (1996), Machine Learning 24:123-140.",
    search={"max_samples": [0.5, 0.75, 1.0]},
)
SAMPLING.add(
    "subsample", subsample, ("subagging", "without_replacement", "s"),
    description="Draw a fraction of the cases without replacement.",
    source="Subagging", reference="Buhlmann & Yu (2002), Annals of Statistics 30:927-961.",
    search={"max_samples": [0.5, 0.632, 0.8]},
)
SAMPLING.add(
    "balanced_bootstrap", balanced_bootstrap, ("balanced", "balanced_bagging"),
    description="Bootstrap equally many cases from every class (for imbalanced data).",
    source="Balanced Random Forest",
    reference="Chen, Liaw & Breiman (2004), Tech. Rep. 666, Dept. of Statistics, UC Berkeley.",
    search={"max_samples": [0.5, 1.0]},
)
SAMPLING.add(
    "goss", goss, ("gradient_one_side", "lightgbm_goss"),
    description="Gradient-based one-side sampling: keep the cases with the largest gradients "
                "(top_rate) and a random share of the rest (other_rate), up-weighted to stay "
                "unbiased. Gradient boosting only.",
    source="LightGBM", reference="Ke et al. (2017), LightGBM: a highly efficient gradient "
                                 "boosting decision tree, NeurIPS, pp. 3146-3154.",
    search={"top_rate": [0.1, 0.2, 0.3], "other_rate": [0.05, 0.1, 0.2]},
)


# ----------------------------------------------------------------------
# Sample features
# ----------------------------------------------------------------------


class FeatureMap:
    """Feature view of one member: a column subset, optionally rotated.

    ``transform(X) = (X[:, columns] - center) @ rotation`` (the parts that are
    None are skipped).
    """

    def __init__(self, columns=None, center=None, rotation=None):
        self.columns = columns
        self.center = center
        self.rotation = rotation

    def transform(self, X):
        Z = X if self.columns is None else X[:, self.columns]
        if self.rotation is not None:
            Z = (Z - self.center) @ self.rotation
        return Z

    def __repr__(self):
        kind = "identity" if self.columns is None and self.rotation is None else (
            "rotation" if self.rotation is not None else f"subspace({len(self.columns)})")
        return f"FeatureMap({kind})"


def no_feature_sampling(X, rng, **_):
    """Every member sees all features."""
    return FeatureMap()


def random_subspace(X, rng, max_features=0.5, **_):
    """Train the member on a random subset of ``max_features`` features (Ho, 1998)."""
    d = X.shape[1]
    k = resolve_count(max_features, d, "max_features")
    return FeatureMap(columns=np.sort(rng.choice(d, size=k, replace=False)))


def rotation(X, rng, rotation_group_size=3, **_):
    """Rotation Forest feature extraction (Rodriguez, Kuncheva & Alonso, 2006).

    The features are split at random into groups of ``rotation_group_size``;
    for each group, principal components are computed on a 75% bootstrap of
    the member's cases, and all components are kept. The member is trained on
    the rotated (block-diagonal) features.

    Simplification: the original algorithm also draws a random non-empty
    subset of classes before the 75% sample; here every class is kept.
    """
    n, d = X.shape
    if not isinstance(rotation_group_size, numbers.Integral) or rotation_group_size < 1:
        raise ValueError("rotation_group_size must be an integer >= 1.")
    center = X.mean(axis=0)
    rot = np.zeros((d, d))
    perm = rng.permutation(d)
    for start in range(0, d, rotation_group_size):
        group = perm[start:start + rotation_group_size]
        size = max(2, int(round(0.75 * n)))
        sample = X[rng.randint(0, n, size=size)][:, group]
        sample = sample - sample.mean(axis=0)
        _, _, vt = np.linalg.svd(sample, full_matrices=True)
        rot[np.ix_(group, group)] = vt.T
    return FeatureMap(center=center, rotation=rot)


FEATURE_SAMPLING = Registry("sample features", family="ensemble", parameter="feature_sampling",
                            optional=True)
FEATURE_SAMPLING.add(
    "none", no_feature_sampling, ("all", "!"),
    description="Every member sees all features.",
    source="Bagging, AdaBoost", reference="Breiman (1996), Machine Learning 24:123-140.",
)
FEATURE_SAMPLING.add(
    "random_subspace", random_subspace, ("subspace", "rs"),
    description="Each member sees a random subset of the features.",
    source="Random Subspace Method",
    reference="Ho (1998), IEEE Trans. Pattern Anal. Mach. Intell. 20:832-844.",
    search={"max_features": [0.3, 0.5, 0.7, "sqrt"]},
)
FEATURE_SAMPLING.add(
    "rotation", rotation, ("rotation_forest", "pca"),
    description="Each member sees features rotated by PCA on random feature groups "
                "(all classes kept in the PCA sample).",
    source="Rotation Forest",
    reference="Rodriguez, Kuncheva & Alonso (2006), IEEE Trans. Pattern Anal. Mach. Intell. "
              "28:1619-1630.",
    search={"rotation_group_size": [2, 3, 5]},
)


# ----------------------------------------------------------------------
# Reweight instances (boosting)
# ----------------------------------------------------------------------


def samme(y, proba, weights, n_classes, learning_rate=1.0):
    """Discrete multi-class AdaBoost, SAMME (Zhu, Zou, Rosset & Hastie, 2009).

    ``alpha = lr (log((1 - err) / err) + log(K - 1))``; misclassified cases
    are multiplied by ``exp(alpha)``. Boosting stops when a member is perfect
    or no better than random guessing.
    """
    miss = proba.argmax(axis=1) != y
    total = weights.sum()
    err = float(weights[miss].sum() / total) if total > 0 else 0.0
    if err <= 0.0:
        return weights, 1.0, True
    if err >= 1.0 - 1.0 / n_classes:
        return weights, None, True  # discard the member and stop
    alpha = learning_rate * (np.log((1.0 - err) / err) + np.log(n_classes - 1.0))
    new = weights * np.exp(alpha * miss)
    return new / new.sum(), float(alpha), False


def samme_r(y, proba, weights, n_classes, learning_rate=1.0):
    """Real multi-class AdaBoost, SAMME.R (Zhu et al., 2009), using class probabilities.

    Members vote with ``h_k(x) = (K - 1)(log p_k - mean_j log p_j)``; combine
    them with ``combination="log_proba_sum"`` (the default for this component).
    """
    p = np.clip(proba, _EPS, None)
    p = p / p.sum(axis=1, keepdims=True)
    coded = np.full(proba.shape, -1.0 / (n_classes - 1))
    coded[np.arange(len(y)), y] = 1.0
    factor = -learning_rate * (n_classes - 1.0) / n_classes * (coded * np.log(p)).sum(axis=1)
    new = weights * np.exp(np.clip(factor, -50, 50))
    stop = not np.any(proba.argmax(axis=1) != y)
    return new / new.sum(), float(learning_rate), stop


REWEIGHTING = Registry("reweight instances", family="ensemble", parameter="reweighting",
                       optional=True)
REWEIGHTING.add(
    "adaboost", samme, ("samme", "discrete_adaboost", "ada"),
    description="Discrete AdaBoost (SAMME): up-weight misclassified cases; members vote with "
                "log-odds of their weighted accuracy.",
    source="AdaBoost / SAMME",
    reference="Freund & Schapire (1997), JCSS 55:119-139; Zhu, Zou, Rosset & Hastie (2009), "
              "Statistics and Its Interface 2:349-360.",
    search={"learning_rate": [0.1, 0.5, 1.0]},
)
REWEIGHTING.add(
    "samme_r", samme_r, ("real_adaboost", "real"),
    description="Real AdaBoost (SAMME.R): reweight using the members' class probabilities.",
    source="Real AdaBoost / SAMME.R",
    reference="Friedman, Hastie & Tibshirani (2000), Annals of Statistics 28:337-407; "
              "Zhu et al. (2009).",
    search={"learning_rate": [0.1, 0.5, 1.0]},
)


# ----------------------------------------------------------------------
# Combine members
# ----------------------------------------------------------------------


class MajorityVote:
    """Each member votes for its most probable class; ties of weights ignored."""

    needs_meta = False

    def fit(self, oof_probas, y, n_classes):
        return self

    def combine(self, probas, weights):
        mask = (_member_weights(weights, probas) > 0).astype(float)
        return _normalize_rows(np.einsum("mn,mnk->nk", mask, one_hot_votes(probas)))


class WeightedVote(MajorityVote):
    """Votes weighted by the member weights (boosting alphas or validation accuracy)."""

    def combine(self, probas, weights):
        w = np.clip(_member_weights(weights, probas), 0.0, None)
        return _normalize_rows(np.einsum("mn,mnk->nk", w, one_hot_votes(probas)))


class AverageProba(MajorityVote):
    """Mean of the members' class probabilities (soft voting)."""

    def combine(self, probas, weights):
        mask = (_member_weights(weights, probas) > 0).astype(float)
        return _normalize_rows(np.einsum("mn,mnk->nk", mask, probas))


class LogProbaSum(MajorityVote):
    """SAMME.R combination: ``sum_m w_m (K-1)(log p_mk - mean_j log p_mj)``, soft-maxed."""

    def combine(self, probas, weights):
        w = np.clip(_member_weights(weights, probas), 0.0, None)
        k = probas.shape[-1]
        logp = np.log(np.clip(probas, _EPS, None))
        h = (k - 1) * (logp - logp.mean(axis=-1, keepdims=True))
        decision = np.einsum("mn,mnk->nk", w, h) / max(k - 1, 1)
        decision -= decision.max(axis=1, keepdims=True)
        out = np.exp(decision)
        out /= out.sum(axis=1, keepdims=True)
        out[w.sum(axis=0) <= 0] = np.nan
        return out


class Stacking:
    """A multinomial logistic regression trained on out-of-fold member probabilities."""

    needs_meta = True

    def __init__(self, meta_estimator=None):
        self.meta_estimator = meta_estimator

    def fit(self, oof_probas, y, n_classes):
        from sklearn.base import clone
        from sklearn.linear_model import LogisticRegression

        meta = (LogisticRegression(max_iter=1000) if self.meta_estimator is None
                else clone(self.meta_estimator))
        self.n_classes_ = n_classes
        self.meta_ = meta.fit(self._design(oof_probas), y)
        return self

    @staticmethod
    def _design(probas):
        return np.transpose(probas, (1, 0, 2)).reshape(probas.shape[1], -1)

    def combine(self, probas, weights):
        out = np.zeros((probas.shape[1], self.n_classes_))
        out[:, self.meta_.classes_] = self.meta_.predict_proba(self._design(probas))
        return out


class FunctionCombination(MajorityVote):
    """Wrap a user callable ``f(probas, weights) -> proba``."""

    def __init__(self, function):
        self.function = function

    def combine(self, probas, weights):
        return np.asarray(self.function(probas, weights), dtype=float)


COMBINATION = Registry("combine members", family="ensemble", parameter="combination")
COMBINATION.add(
    "majority_vote", MajorityVote, ("vote", "majority", "mv"),
    description="Plurality vote of the members' predicted classes.",
    source="Bagging", reference="Breiman (1996), Machine Learning 24:123-140.",
)
COMBINATION.add(
    "weighted_vote", WeightedVote, ("weighted", "wv"),
    description="Vote weighted by boosting alphas, or by out-of-bag (else training) accuracy.",
    source="AdaBoost", reference="Freund & Schapire (1997), JCSS 55:119-139.",
)
COMBINATION.add(
    "average_proba", AverageProba, ("soft_vote", "mean", "average"),
    description="Average of the members' class probabilities.",
    source="Random Forest (scikit-learn)",
    reference="Breiman (2001), Machine Learning 45:5-32.",
)
COMBINATION.add(
    "log_proba_sum", LogProbaSum, ("samme_r", "real"),
    description="Sum of the members' centred log-probabilities, as in SAMME.R.",
    source="Real AdaBoost / SAMME.R", reference="Zhu, Zou, Rosset & Hastie (2009).",
)
COMBINATION.add(
    "stacking", Stacking, ("stack", "stacked_generalization"),
    description="Logistic regression meta-learner on out-of-fold member probabilities.",
    source="Stacked generalization",
    reference="Wolpert (1992), Neural Networks 5:241-259; Ting & Witten (1999), JAIR 10:271-289.",
    search={"stacking_cv": [3, 5]},
)


def resolve_combination(spec):
    if callable(spec) and not isinstance(spec, (str, type)):
        return FunctionCombination(spec)
    component = COMBINATION.get(spec)
    return component() if isinstance(component, type) else FunctionCombination(component)


# ----------------------------------------------------------------------
# Prune ensemble
# ----------------------------------------------------------------------


def no_pruning(predictions, y, accuracies, n_keep):
    """Keep every member."""
    return np.arange(len(predictions))


def accuracy_ordering(predictions, y, accuracies, n_keep):
    """Keep the ``n_keep`` members with the best validation accuracy."""
    order = np.argsort(-np.asarray(accuracies), kind="stable")
    return np.sort(order[:n_keep])


def _kappa(a, b, n_classes):
    table = np.zeros((n_classes, n_classes))
    np.add.at(table, (a, b), 1.0)
    n = table.sum()
    observed = np.trace(table) / n
    expected = (table.sum(0) * table.sum(1)).sum() / (n * n)
    return 1.0 if expected >= 1.0 else (observed - expected) / (1.0 - expected)


def kappa_pruning(predictions, y, accuracies, n_keep):
    """Kappa pruning (Margineantu & Dietterich, 1997).

    Member pairs are taken in order of increasing agreement (Cohen's kappa of
    their predictions on the training set); both members of each pair are
    added until ``n_keep`` members are selected.
    """
    predictions = np.asarray(predictions)
    m = len(predictions)
    n_classes = int(max(predictions.max(), np.max(y))) + 1
    pairs = sorted(
        (_kappa(predictions[i], predictions[j], n_classes), i, j)
        for i in range(m) for j in range(i + 1, m)
    )
    chosen = []
    for _, i, j in pairs:
        for member in (i, j):
            if member not in chosen and len(chosen) < n_keep:
                chosen.append(member)
        if len(chosen) >= n_keep:
            break
    if not chosen:
        chosen = [int(np.argmax(accuracies))]
    return np.sort(np.array(chosen))


def reduce_error_pruning(predictions, y, accuracies, n_keep):
    """Reduce-error pruning (Margineantu & Dietterich, 1997), without back-fitting.

    Starts from the most accurate member and greedily adds the member that
    most improves the majority-vote accuracy on the training set.
    """
    predictions = np.asarray(predictions)
    m, n = predictions.shape
    n_classes = int(max(predictions.max(), np.max(y))) + 1
    votes = np.zeros((n, n_classes))
    chosen = [int(np.argmax(accuracies))]
    votes[np.arange(n), predictions[chosen[0]]] += 1
    while len(chosen) < n_keep:
        best, best_acc = None, -1.0
        for j in range(m):
            if j in chosen:
                continue
            trial = votes.copy()
            trial[np.arange(n), predictions[j]] += 1
            acc = float(np.mean(trial.argmax(axis=1) == y))
            if acc > best_acc:
                best, best_acc = j, acc
        if best is None:
            break
        chosen.append(best)
        votes[np.arange(n), predictions[best]] += 1
    return np.sort(np.array(chosen))


ENSEMBLE_PRUNING = Registry("prune ensemble", family="ensemble", parameter="ensemble_pruning",
                            optional=True)
ENSEMBLE_PRUNING.add(
    "none", no_pruning, ("!",),
    description="Keep every member.",
    source="Bagging", reference="Breiman (1996), Machine Learning 24:123-140.",
)
ENSEMBLE_PRUNING.add(
    "accuracy_ordering", accuracy_ordering, ("accuracy", "best_first"),
    description="Keep the most accurate members (out-of-bag accuracy when available).",
    source="Ordered aggregation",
    reference="Martinez-Munoz, Hernandez-Lobato & Suarez (2009), IEEE TPAMI 31:245-259.",
    search={"pruning_fraction": [0.25, 0.5, 0.75]},
)
ENSEMBLE_PRUNING.add(
    "kappa", kappa_pruning, ("kappa_pruning",),
    description="Keep the most diverse members: pairs with the lowest kappa agreement first.",
    source="Kappa pruning",
    reference="Margineantu & Dietterich (1997), ICML, pp. 211-218.",
    search={"pruning_fraction": [0.25, 0.5, 0.75]},
)
ENSEMBLE_PRUNING.add(
    "reduce_error", reduce_error_pruning, ("reduce_error_pruning", "rep"),
    description="Greedy forward selection of members that most improve the vote's accuracy.",
    source="Reduce-error pruning",
    reference="Margineantu & Dietterich (1997), ICML, pp. 211-218.",
    search={"pruning_fraction": [0.25, 0.5, 0.75]},
)
