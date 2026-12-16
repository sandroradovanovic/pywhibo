"""Experiment harness for component-based algorithms.

Reproduces the experimental design of Delibašić et al. (2011): every
component-based algorithm of a grid is run on every dataset with 5×2
cross-validation, each pair of algorithms is compared with the combined
5×2cv F test (Alpaydin, 1999), the algorithms collect points for wins (2),
draws (1) and losses (0), and a decision tree learned on the component
choices explains which components lead to good or bad algorithms.

References
----------
Delibašić B., Jovanović M., Vukićević M., Suknović M., Obradović Z. (2011).
Component-based decision trees for classification. Intelligent Data
Analysis 15(5):671-693. doi:10.3233/IDA-2011-0489.

Alpaydin E. (1999). Combined 5×2 cv F test for comparing supervised
classification learning algorithms. Neural Computation 11(8):1885-1892.

Dietterich T. G. (1998). Approximate statistical tests for comparing
supervised classification learning algorithms. Neural Computation
10(7):1895-1923.
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass, field

import numpy as np
from joblib import Parallel, delayed
from scipy import stats
from sklearn.base import clone
from sklearn.metrics import check_scoring
from sklearn.model_selection import KFold, ParameterGrid, StratifiedKFold
from sklearn.utils._indexing import _safe_indexing

__all__ = [
    "ComponentExperimentResults",
    "ComponentRules",
    "compare_two",
    "extract_component_rules",
    "five_by_two_cv_f_test",
    "five_by_two_splits",
    "fold_scores",
    "preset_algorithms",
    "run_component_experiment",
]


# ---------------------------------------------------------------------------
# 5x2 cross-validation and the combined F test
# ---------------------------------------------------------------------------


def five_by_two_cv_f_test(scores_a, scores_b):
    """Combined 5×2cv F test of Alpaydin (1999).

    Parameters
    ----------
    scores_a, scores_b : array-like of shape (5, 2)
        Scores of two algorithms on the same 5 replications × 2 folds.

    Returns
    -------
    f_statistic : float
        ``F = Σ_i Σ_j p_ij² / (2 Σ_i s_i²)`` with ``p_ij`` the score
        difference on fold ``j`` of replication ``i`` and
        ``s_i² = Σ_j (p_ij − p̄_i)²``.
    p_value : float
        ``P(F(10, 5) >= F)``. Identical results (``0/0``) give ``F = 0`` and
        ``p = 1``; differences with zero variance give ``F = inf``, ``p = 0``.
    """
    a = np.asarray(scores_a, dtype=float)
    b = np.asarray(scores_b, dtype=float)
    if a.shape != (5, 2) or b.shape != (5, 2):
        raise ValueError(f"Scores must have shape (5, 2), got {a.shape} and {b.shape}.")
    if not (np.isfinite(a).all() and np.isfinite(b).all()):
        return float("nan"), float("nan")
    p = a - b
    numerator = float(np.sum(p**2))
    s2 = np.sum((p - p.mean(axis=1, keepdims=True)) ** 2, axis=1)
    denominator = float(2.0 * np.sum(s2))
    scale = max(1.0, np.abs(a).max(), np.abs(b).max())
    if numerator <= 1e-24 * scale**2:
        return 0.0, 1.0
    if denominator <= 1e-24 * scale**2:
        return float("inf"), 0.0
    f = numerator / denominator
    return float(f), float(stats.f.sf(f, 10, 5))


def five_by_two_splits(X, y=None, random_state=0):
    """Shared splits of 5×2 cross-validation.

    Five replications of a (stratified, when ``y`` allows it) 2-fold split,
    replication ``i`` shuffled with seed ``random_state + i``.

    Returns
    -------
    list of 5 lists of 2 ``(train_index, test_index)`` pairs
    """
    n = X.shape[0] if hasattr(X, "shape") else len(X)
    base = 0 if random_state is None else int(random_state)
    stratify = False
    if y is not None:
        _, counts = np.unique(np.asarray(y), return_counts=True)
        stratify = len(counts) > 1 and counts.min() >= 2
    replications = []
    for i in range(5):
        if stratify:
            splitter = StratifiedKFold(2, shuffle=True, random_state=base + i)
        else:
            splitter = KFold(2, shuffle=True, random_state=base + i)
        replications.append(list(splitter.split(np.zeros((n, 1)), y if stratify else None)))
    return replications


def fold_scores(estimator, X, y, splits, scoring="accuracy"):
    """Scores of one estimator on shared 5×2 splits.

    Parameters
    ----------
    estimator : estimator
    X, y : data
    splits : list of 5 lists of 2 (train, test) pairs
        From :func:`five_by_two_splits`; the same splits must be used for all
        compared algorithms.
    scoring : str or callable, default="accuracy"

    Returns
    -------
    ndarray of shape (5, 2)
        Test score of each fold; ``nan`` where the fit failed.
    """
    scorer = check_scoring(estimator, scoring=scoring)
    out = np.full((len(splits), len(splits[0])), np.nan)
    for i, replication in enumerate(splits):
        for j, (train, test) in enumerate(replication):
            try:
                est = clone(estimator).fit(_safe_indexing(X, train), _safe_indexing(y, train))
                out[i, j] = scorer(est, _safe_indexing(X, test), _safe_indexing(y, test))
            except Exception:
                out[i, j] = np.nan
    return out


def compare_two(est_a, est_b, X, y, random_state=0, scoring="accuracy", alpha=0.05):
    """Compare two algorithms with the combined 5×2cv F test.

    Returns
    -------
    dict
        ``mean_a``, ``mean_b``, ``f_statistic``, ``p_value``, ``significant``
        (``p < alpha``), ``winner`` (``"a"``, ``"b"`` or ``None``),
        ``scores_a``, ``scores_b``.
    """
    splits = five_by_two_splits(X, y, random_state)
    a = fold_scores(est_a, X, y, splits, scoring)
    b = fold_scores(est_b, X, y, splits, scoring)
    f, p = five_by_two_cv_f_test(a, b)
    significant = bool(np.isfinite(p) and p < alpha)
    winner = None
    if significant:
        winner = "a" if a.mean() > b.mean() else "b"
    return dict(mean_a=float(np.mean(a)), mean_b=float(np.mean(b)), f_statistic=f,
                p_value=p, significant=significant, winner=winner, scores_a=a, scores_b=b)


# ---------------------------------------------------------------------------
# Algorithm names
# ---------------------------------------------------------------------------


def _tree_code(estimator, params):
    """Paper code RIA-CSC-ES-PT of a WhiBoTreeClassifier setting, or None."""
    try:
        from .tree import _tree
    except Exception:  # pragma: no cover - tree package unavailable
        return None
    if not isinstance(estimator, getattr(_tree, "WhiBoTreeClassifier", ())):
        return None
    tables = [
        ("remove_insignificant", getattr(_tree, "_CODE_RIA", None)),
        ("categorical_split", getattr(_tree, "_CODE_CSC", None)),
        ("split_evaluation", getattr(_tree, "_CODE_ES", None)),
        ("pruning", getattr(_tree, "_CODE_PT", None)),
    ]
    if any(t is None for _, t in tables):
        return None
    if set(params) - {name for name, _ in tables}:
        return None
    full = {**estimator.get_params(deep=False), **params}
    parts = []
    for name, table in tables:
        reverse = {v: k for k, v in table.items()}
        value = full.get(name)
        if value not in reverse:
            return None
        parts.append(reverse[value])
    return "-".join(parts)


def _value_str(value):
    if value is None:
        return "!"
    if isinstance(value, (list, tuple)):
        return "+".join(_value_str(v) for v in value)
    if isinstance(value, float):
        return f"{value:g}"
    return str(value)


def _is_simple(value):
    if isinstance(value, (list, tuple)):
        return all(_is_simple(v) for v in value)
    return value is None or isinstance(value, (str, bool, int, float, np.integer, np.floating))


def _components_of(estimator):
    """Simple-valued parameters of a named algorithm, for the summary and the rules.

    A base estimator is described by its class and the parameters that differ from
    the class defaults (``base_estimator__max_depth``, ...).
    """
    out = {}
    for key, value in estimator.get_params(deep=False).items():
        if _is_simple(value):
            out[key] = value
        elif hasattr(value, "get_params"):
            out[key] = type(value).__name__
            defaults = type(value)().get_params(deep=False)
            for sub, v in value.get_params(deep=False).items():
                if _is_simple(v) and defaults.get(sub, object()) != v:
                    out[f"{key}__{sub}"] = v
    return out


def preset_algorithms(estimator_class, presets=None, **params):
    """Named algorithms from the presets of a WhiBo estimator, for the experiments.

    Parameters
    ----------
    estimator_class : class with ``from_preset``
        For example :class:`~pywhibo.WhiBoEnsembleClassifier`.
    presets : list of str, optional
        Preset names (default: all presets of the class).
    **params
        Passed to every ``from_preset`` call (e.g. ``n_estimators=50``,
        ``random_state=0``).

    Returns
    -------
    dict of name -> estimator
        Pass it as ``estimator`` to :func:`run_component_experiment`.

    Examples
    --------
    >>> from pywhibo import WhiBoEnsembleClassifier
    >>> from pywhibo.experiments import preset_algorithms
    >>> sorted(preset_algorithms(WhiBoEnsembleClassifier, ["gbm", "xgboost"], n_estimators=20))
    ['gbm', 'xgboost']
    """
    if not hasattr(estimator_class, "from_preset"):
        raise TypeError(f"{getattr(estimator_class, '__name__', estimator_class)!r} has no "
                        "from_preset method.")
    if presets is None:
        presets = _class_presets(estimator_class)
    return {name: estimator_class.from_preset(name, **params) for name in presets}


def _class_presets(estimator_class):
    """Names of the presets of a class: the module-level ``*_PRESETS`` table it accepts."""
    import sys

    module = sys.modules[estimator_class.__module__]
    for attr, table in vars(module).items():
        if not (attr.endswith("PRESETS") and isinstance(table, dict) and table):
            continue
        try:
            for name in table:
                estimator_class.from_preset(name)
        except (ValueError, TypeError):
            continue
        return list(table)
    raise ValueError(f"Cannot list the presets of {estimator_class.__name__}; pass presets.")


def _algorithm_name(estimator, params):
    code = _tree_code(estimator, params)
    if code is not None:
        return code
    if not params:
        return type(estimator).__name__
    return ", ".join(f"{k}={_value_str(v)}" for k, v in params.items())


# ---------------------------------------------------------------------------
# The experiment
# ---------------------------------------------------------------------------


@dataclass
class ComponentExperimentResults:
    """Results of :func:`run_component_experiment`.

    Attributes
    ----------
    datasets : list of str
    algorithms : list of dict
        Parameter settings, in grid order.
    names : list of str
        Paper codes (e.g. ``"!-B-G-!"``) where possible, else ``"k=v"``.
    scores : ndarray of shape (n_datasets, n_algorithms, 5, 2)
    mean_scores : ndarray of shape (n_datasets, n_algorithms)
    f_statistics, p_values : ndarray of shape (n_datasets, n_algorithms, n_algorithms)
    significant : ndarray of bool, same shape
        ``p < alpha``.
    points : ndarray of shape (n_datasets, n_algorithms)
        2 per significant win, 1 per draw, 0 per significant loss, summed over
        all other algorithms.
    total_points : ndarray of shape (n_algorithms,)
    significant_fraction : ndarray of shape (n_datasets,)
        Fraction of algorithm pairs that differ significantly (paper Table 5).
    alpha : float
    """

    datasets: list
    algorithms: list
    names: list
    scores: np.ndarray
    mean_scores: np.ndarray
    f_statistics: np.ndarray
    p_values: np.ndarray
    significant: np.ndarray
    points: np.ndarray
    total_points: np.ndarray
    significant_fraction: np.ndarray
    alpha: float = 0.05
    estimator: object = field(default=None, repr=False)

    def ranking(self):
        """Algorithm names sorted by total points (then mean score)."""
        avg = np.nanmean(self.mean_scores, axis=0)
        order = sorted(range(len(self.names)), key=lambda i: (-self.total_points[i], -avg[i]))
        return [self.names[i] for i in order]

    def to_frame(self, kind="summary"):
        """Results as a :class:`pandas.DataFrame`.

        kind : {"summary", "scores", "points", "pairs", "datasets"}
            ``"summary"``: one row per algorithm with its components, total
            points and mean score; ``"scores"`` / ``"points"``: algorithms ×
            datasets; ``"pairs"``: one row per dataset and pair of algorithms
            with F, p and the outcome; ``"datasets"``: fraction of
            significantly different pairs per dataset.
        """
        import pandas as pd

        index = pd.Index(self.names, name="algorithm")
        if kind == "summary":
            frame = pd.DataFrame(
                [{k: _value_str(v) for k, v in a.items()} for a in self.algorithms], index=index
            )
            frame["total_points"] = self.total_points
            frame["mean_score"] = np.nanmean(self.mean_scores, axis=0)
            return frame.sort_values(["total_points", "mean_score"], ascending=False)
        if kind == "scores":
            return pd.DataFrame(self.mean_scores.T, index=index, columns=self.datasets)
        if kind == "points":
            return pd.DataFrame(self.points.T, index=index, columns=self.datasets)
        if kind == "datasets":
            return pd.DataFrame(
                {"significant_fraction": self.significant_fraction},
                index=pd.Index(self.datasets, name="dataset"),
            )
        if kind == "pairs":
            rows = []
            for d, name in enumerate(self.datasets):
                for i, j in itertools.combinations(range(len(self.names)), 2):
                    sig = bool(self.significant[d, i, j])
                    winner = None
                    if sig:
                        winner = self.names[i] if self.mean_scores[d, i] > self.mean_scores[d, j] \
                            else self.names[j]
                    rows.append(dict(dataset=name, algorithm_a=self.names[i],
                                     algorithm_b=self.names[j],
                                     mean_a=self.mean_scores[d, i], mean_b=self.mean_scores[d, j],
                                     f_statistic=self.f_statistics[d, i, j],
                                     p_value=self.p_values[d, i, j], significant=sig,
                                     winner=winner))
            return pd.DataFrame(rows)
        raise ValueError("kind must be 'summary', 'scores', 'points', 'pairs' or 'datasets'.")


def _default_estimator():
    from .tree import WhiBoTreeClassifier

    return WhiBoTreeClassifier()


def _default_grid():
    from .tree import tree_component_grid

    return tree_component_grid()


def _points(mean_scores, significant):
    n = len(mean_scores)
    points = np.zeros(n)
    for i, j in itertools.combinations(range(n), 2):
        if significant[i, j] and mean_scores[i] != mean_scores[j]:
            winner = i if mean_scores[i] > mean_scores[j] else j
            points[winner] += 2
        else:
            points[i] += 1
            points[j] += 1
    return points


def run_component_experiment(datasets, estimator=None, param_grid=None, alpha=0.05,
                             scoring="accuracy", n_jobs=None, random_state=0):
    """Run every algorithm of a grid on every dataset and compare them.

    The design of Delibašić et al. (2011): 5×2 cross-validation with splits
    shared by all algorithms (each algorithm is fitted 10 times per dataset),
    the combined 5×2cv F test for every pair, and points for significant
    wins (2), draws (1) and significant losses (0).

    Parameters
    ----------
    datasets : dict of name -> (X, y)
    estimator : estimator or dict of name -> estimator, default=WhiBoTreeClassifier()
        One estimator whose ``param_grid`` settings are the algorithms, or
        named algorithms (for example :func:`preset_algorithms`), compared as
        they are; ``param_grid`` is then applied to each of them (default: as
        they are).
    param_grid : dict or list of dict, default=tree_component_grid()
        The algorithms (the 80 of the paper by default).
    alpha : float, default=0.05
    scoring : str or callable, default="accuracy"
    n_jobs : int, default=None
        Parallel (dataset, algorithm) runs.
    random_state : int, default=0
        Seed of the 5×2 splits.

    Returns
    -------
    ComponentExperimentResults
    """
    if not isinstance(datasets, dict) or not datasets:
        raise ValueError("datasets must be a non-empty dict of name -> (X, y).")
    if isinstance(estimator, dict):
        if not estimator:
            raise ValueError("estimator must not be an empty dict.")
        settings = list(ParameterGrid({} if param_grid is None else param_grid))
        models, algorithms, names = [], [], []
        for name, est in estimator.items():
            for setting in settings:
                model = clone(est).set_params(**setting)
                models.append(model)
                algorithms.append(_components_of(model))
                names.append(str(name) if not setting
                             else f"{name} ({_algorithm_name(model, setting)})")
        estimator = None
    else:
        estimator = _default_estimator() if estimator is None else estimator
        param_grid = _default_grid() if param_grid is None else param_grid
        algorithms = list(ParameterGrid(param_grid))
        names = [_algorithm_name(estimator, a) for a in algorithms]
        models = [clone(estimator).set_params(**a) for a in algorithms]
    data = list(datasets.items())
    splits = [five_by_two_splits(X, y, random_state) for _, (X, y) in data]

    jobs = [(d, a) for d in range(len(data)) for a in range(len(algorithms))]
    results = Parallel(n_jobs=n_jobs)(
        delayed(fold_scores)(clone(models[a]), data[d][1][0], data[d][1][1], splits[d], scoring)
        for d, a in jobs
    )
    n_d, n_a = len(data), len(algorithms)
    scores = np.empty((n_d, n_a, 5, 2))
    for (d, a), s in zip(jobs, results):
        scores[d, a] = s

    f_stat = np.full((n_d, n_a, n_a), np.nan)
    p_val = np.ones((n_d, n_a, n_a))
    for d in range(n_d):
        for i, j in itertools.combinations(range(n_a), 2):
            f, p = five_by_two_cv_f_test(scores[d, i], scores[d, j])
            f_stat[d, i, j] = f_stat[d, j, i] = f
            p_val[d, i, j] = p_val[d, j, i] = p
        np.fill_diagonal(f_stat[d], 0.0)
    significant = np.nan_to_num(p_val, nan=1.0) < alpha
    mean_scores = np.nanmean(scores.reshape(n_d, n_a, -1), axis=2) if n_a else np.empty((n_d, 0))
    points = np.array([_points(mean_scores[d], significant[d]) for d in range(n_d)])
    n_pairs = n_a * (n_a - 1) / 2
    fraction = np.array([
        np.triu(significant[d], k=1).sum() / n_pairs if n_pairs else 0.0 for d in range(n_d)
    ])
    return ComponentExperimentResults(
        datasets=[name for name, _ in data], algorithms=algorithms, names=names,
        scores=scores, mean_scores=mean_scores, f_statistics=f_stat, p_values=p_val,
        significant=significant, points=points, total_points=points.sum(axis=0),
        significant_fraction=fraction, alpha=alpha, estimator=estimator,
    )


# ---------------------------------------------------------------------------
# Rules on components
# ---------------------------------------------------------------------------


@dataclass
class ComponentRules:
    """Output of :func:`extract_component_rules`.

    Attributes
    ----------
    rules : str
        ``export_text()`` of the decision tree over the component choices.
    accuracy : float
        Training accuracy of that tree on the algorithm labels.
    labels : dict of algorithm name -> label
    frame : pandas.DataFrame
        Component columns, the target value and the label of each algorithm.
    tree : WhiBoTreeClassifier
    """

    rules: str
    accuracy: float
    labels: dict
    frame: object
    tree: object

    def __str__(self):
        return f"{self.rules}\naccuracy: {self.accuracy:.3f}"


def _label(values, scheme, n_groups):
    values = np.asarray(values, dtype=float)
    if scheme == "mean_sd":
        mean, sd = values.mean(), values.std(ddof=1) if len(values) > 1 else 0.0
        return np.where(values > mean + sd, "best",
                        np.where(values < mean - sd, "worst", "average")).astype(object)
    if scheme == "gap":
        order = np.argsort(-values, kind="stable")
        sorted_values = values[order]
        gaps = sorted_values[:-1] - sorted_values[1:]
        k = min(n_groups, len(np.unique(values))) - 1
        cuts = np.sort(np.argsort(-gaps, kind="stable")[:k]) if k > 0 else np.array([], int)
        group = np.zeros(len(values), dtype=int)
        for c in cuts:
            group[order[c + 1:]] += 1
        if n_groups == 3 and k == 2:
            names = np.array(["best", "average", "worst"], dtype=object)
        else:
            names = np.array([f"group_{g + 1}" for g in range(max(k + 1, 1))], dtype=object)
        return names[group]
    raise ValueError("scheme must be 'mean_sd' or 'gap'.")


def extract_component_rules(results, target="total_points", dataset=None, scheme="mean_sd",
                            n_groups=3, max_depth=None, min_samples_leaf=1):
    """Explain which components make algorithms good or bad.

    Each algorithm is labelled from ``target`` (``"best"`` / ``"average"`` /
    ``"worst"`` above / within / below one standard deviation of the mean,
    or groups separated by the largest gaps), then a WhiBo decision tree with
    binary categorical splits is learned on the component columns. Its rules
    correspond to Tables 7, 9 and 10 of Delibašić et al. (2011).

    Parameters
    ----------
    results : ComponentExperimentResults
    target : {"total_points", "mean_score"}, default="total_points"
    dataset : str, optional
        Use the points / scores of one dataset instead of all.
    scheme : {"mean_sd", "gap"}, default="mean_sd"
    n_groups : int, default=3
        Groups of the ``"gap"`` scheme.
    max_depth : int, optional
    min_samples_leaf : int, default=1

    Returns
    -------
    ComponentRules
    """
    import pandas as pd

    from .tree import WhiBoTreeClassifier

    if target not in ("total_points", "mean_score"):
        raise ValueError("target must be 'total_points' or 'mean_score'.")
    if dataset is None:
        values = (results.total_points if target == "total_points"
                  else np.nanmean(results.mean_scores, axis=0))
    else:
        d = results.datasets.index(dataset)
        values = results.points[d] if target == "total_points" else results.mean_scores[d]
    labels = _label(values, scheme, n_groups)

    columns = list(dict.fromkeys(k for a in results.algorithms for k in a))
    table = pd.DataFrame(
        [{c: _value_str(a.get(c, "default")) for c in columns} for a in results.algorithms],
        index=pd.Index(results.names, name="algorithm"),
    )
    varying = [c for c in columns if table[c].nunique() > 1]
    frame = table.copy()
    frame[target] = values
    frame["label"] = labels
    if not varying or len(np.unique(labels)) < 2:
        rules = f"class: {labels[0] if len(labels) else ''}"
        return ComponentRules(rules, 1.0, dict(zip(results.names, labels)), frame, None)

    X = table[varying].to_numpy(dtype=object)
    tree = WhiBoTreeClassifier(
        categorical_split="binary", split_evaluation="gini", pruning=None,
        categorical_features=list(range(len(varying))), max_depth=max_depth,
        min_samples_leaf=min_samples_leaf, min_samples_split=2,
    ).fit(X, labels)
    accuracy = float(np.mean(tree.predict(X) == labels))
    rules = tree.export_text(feature_names=varying)
    return ComponentRules(rules, accuracy, dict(zip(results.names, labels)), frame, tree)
