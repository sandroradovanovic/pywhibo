"""WhiBo generic decision tree (GDT) as scikit-learn estimators.

The tree is grown from per-sample statistics: weighted class indicators for
classification and ``(w, w y, w y^2)`` for regression. Split evaluations and
split creation components see only these statistics, so the same generic
algorithm serves both tasks.
"""

from __future__ import annotations

import functools
import heapq
import inspect
import numbers

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin, RegressorMixin
from sklearn.model_selection import train_test_split
from sklearn.utils import check_random_state
from sklearn.utils.class_weight import compute_sample_weight
from sklearn.utils.multiclass import check_classification_targets
from sklearn.utils.validation import _check_sample_weight, check_is_fitted, validate_data

from . import _numba
from ._components import (
    ATTRIBUTE_SELECTION,
    CLASSIFICATION_ONLY_NUMERICAL,
    MISSING_VALUES,
    SPLIT_EVALUATION,
    contingency_pvalue,
    resolve_attribute_filter,
    resolve_categorical_split,
    resolve_numerical_split,
)
from ._leaves import LEAF_LABEL
from ._oblique import OBLIQUE_SPLIT, ObliqueProblem, find_oblique_split
from ._pruning import PRUNING, iter_nodes

#: Relative tolerance under which two split scores count as tied.
TIE_TOLERANCE = 1e-9


def _branch_index(col, threshold, thresholds, lut):
    """Branch of each value of a split column; -1 for missing or unseen values."""
    if threshold is not None or thresholds is not None:
        child = np.full(len(col), -1, dtype=np.intp)
        known = ~np.isnan(col)
        if threshold is not None:
            child[known] = col[known] > threshold
        else:
            child[known] = np.searchsorted(thresholds, col[known], side="left")
        return child
    codes = col.astype(np.intp)
    valid = (codes >= 0) & (codes < len(lut))
    child = np.full(len(codes), -1, dtype=np.intp)
    child[valid] = lut[codes[valid]]
    return child


class TreeNode:
    """A node of a fitted WhiBo tree.

    Attributes
    ----------
    counts : ndarray
        Training statistics of the node: (weighted) class counts for
        classification, ``(w, w y, w y^2)`` for regression.
    depth : int
        Depth of the node (root is 0).
    feature : int or None
        Index of the split feature (None for leaves).
    threshold : float or None
        Binary numerical split: ``x <= threshold`` goes to child 0, the rest
        to child 1.
    thresholds : ndarray or None
        Multiway numerical split: ``x <= thresholds[0]`` goes to child 0,
        ``thresholds[0] < x <= thresholds[1]`` to child 1, and so on.
    groups : list of ndarray or None
        For a categorical split, the category codes sent to each child.
    children : list of TreeNode or None
        Child nodes (None for leaves).
    score : float
        Split evaluation score of the chosen split.
    default_child : int
        Child (largest by training weight) receiving missing values and
        categories not seen at this node during training.
    surrogates : list or None
        Surrogate splits ``(feature, threshold, flip, lut)`` used for missing
        values (``missing_values="surrogate"``).
    value : ndarray or float or None
        Prediction of a leaf: class probabilities or the regression value.
    model : tuple or None
        ``(estimator, class_indices)`` of a model-based leaf.
    error : float or None
        Training squared error of a regression node.
    oblique : tuple or None
        Oblique split ``(features, coef, shares)``: ``X[:, features] @ coef <=
        threshold`` goes to child 0. ``shares`` is each feature's share of the
        combination on the standardised scale (used for importances).
        ``feature`` is then the feature with the largest share.
    """

    __slots__ = ("counts", "depth", "feature", "threshold", "thresholds", "groups", "children",
                 "score", "default_child", "lut", "surrogates", "value", "model", "error",
                 "oblique", "bounds")

    def __init__(self, counts, depth):
        self.counts = counts
        self.depth = depth
        self.feature = None
        self.threshold = None
        self.thresholds = None
        self.groups = None
        self.children = None
        self.score = 0.0
        self.default_child = 0
        self.lut = None
        self.surrogates = None
        self.value = None
        self.model = None
        self.error = None
        self.oblique = None
        self.bounds = None  # (lower, upper) of the leaf values under monotonic constraints

    @property
    def is_leaf(self):
        return self.children is None

    @property
    def n_samples(self):
        """Training weight of the node (the number of cases for unit weights)."""
        if self.error is not None:
            return float(self.counts[0])
        return float(self.counts.sum())

    def make_leaf(self):
        self.feature = self.threshold = self.thresholds = self.groups = None
        self.children = self.lut = self.surrogates = self.oblique = None
        self.score = 0.0
        self.default_child = 0

    def branch(self, X):
        """Child of each row of ``X``, or -1 when the split value is missing or unseen."""
        if self.oblique is not None:
            features, coef, _ = self.oblique
            projection = X[:, features] @ coef
            child = (projection > self.threshold).astype(np.intp)
            child[np.isnan(projection)] = -1
            return child
        return _branch_index(X[:, self.feature], self.threshold, self.thresholds, self.lut)

    def apply_surrogates(self, X):
        """Child of each row of ``X`` according to the first applicable surrogate split."""
        child = np.full(X.shape[0], -1, dtype=np.intp)
        for feature, threshold, flip, lut in self.surrogates or ():
            todo = child < 0
            if not todo.any():
                break
            col = X[todo, feature]
            if lut is None:
                pred = np.full(len(col), -1, dtype=np.intp)
                known = ~np.isnan(col)
                pred[known] = (col[known] > threshold) ^ flip
            else:
                pred = _branch_index(col, None, None, lut)
            child[np.flatnonzero(todo)] = pred
        return child

    def route(self, X):
        """Index of the child each row of ``X`` goes to (missing values resolved)."""
        child = self.branch(X)
        missing = child < 0
        if missing.any():
            if self.surrogates:
                child[missing] = self.apply_surrogates(X[missing])
                missing = child < 0
            child[missing] = self.default_child
        return child

    def __repr__(self):
        if self.is_leaf:
            return f"TreeNode(leaf, n={self.n_samples:g}, depth={self.depth})"
        if self.oblique is not None:
            return (f"TreeNode(oblique features={self.oblique[0].tolist()}, "
                    f"n={self.n_samples:g}, depth={self.depth})")
        return f"TreeNode(feature={self.feature}, n={self.n_samples:g}, depth={self.depth})"


# Paper notation, e.g. "C-S-D-!" = RIA chs/anf, CSC significant, ES distance, no pruning.
_CODE_RIA = {"C": "chi2_anova", "!": None}
_CODE_CSC = {"B": "binary", "M": "multiway", "S": "significant", "A": "all"}
_CODE_ES = {"C": "chi_square", "I": "information_gain", "GR": "gain_ratio", "G": "gini",
            "D": "distance"}
_CODE_PT = {"P": "pessimistic", "E": "error_based", "R": "reduced_error",
            "CCP": "cost_complexity", "!": None}

TREE_PRESETS = {
    "id3": dict(categorical_split="multiway", split_evaluation="information_gain", pruning=None),
    "c45": dict(categorical_split="multiway", split_evaluation="gain_ratio",
                pruning="error_based", min_samples_leaf=2),
    "cart": dict(categorical_split="binary", split_evaluation="gini", pruning="cost_complexity"),
    "chaid": dict(categorical_split="significant", split_evaluation="chi_square", pruning=None),
    "c45_missing": dict(categorical_split="multiway", split_evaluation="gain_ratio",
                        pruning="error_based", min_samples_leaf=2, missing_values="c45"),
    "cart_cv": dict(categorical_split="binary", split_evaluation="gini",
                    pruning="cv_cost_complexity", missing_values="surrogate"),
    "ctree": dict(attribute_selection="ctree", split_evaluation="chi_square", pruning=None),
    "quest": dict(attribute_selection="significance", split_evaluation="gini",
                  pruning="cv_cost_complexity"),
    "hddt": dict(split_evaluation="hellinger", pruning=None, leaf_label="laplace"),
    "ccpdt": dict(split_evaluation="ccp", pruning="fisher"),
    "extra_tree": dict(numerical_split="random", attribute_selection="random",
                       max_features="sqrt"),
    "random_tree": dict(attribute_selection="random", max_features="sqrt"),
    "nbtree": dict(split_evaluation="gain_ratio", leaf_label="naive_bayes", min_samples_leaf=10),
    "cart_lc": dict(oblique_split="cart_lc", split_evaluation="gini",
                    pruning="cv_cost_complexity"),
    "oc1": dict(oblique_split="oc1", split_evaluation="twoing", pruning="cv_cost_complexity"),
    "hhcart": dict(oblique_split="householder", split_evaluation="gini",
                   pruning="cv_cost_complexity"),
}


def tree_component_grid():
    """Parameter grid of the 80 component-based algorithms of Delibasic et al. (2011).

    Use it with :class:`~sklearn.model_selection.GridSearchCV` to search for
    the best component interplay on a dataset.
    """
    return {
        "remove_insignificant": [None, "chi2_anova"],
        "categorical_split": ["multiway", "binary", "significant", "all"],
        "split_evaluation": ["gain_ratio", "information_gain", "gini", "distance", "chi_square"],
        "pruning": [None, "pessimistic"],
    }


def _bind_options(component, options):
    """Bind the keyword options a component declares (e.g. ``entropy_order``, ``prior``)."""
    try:
        params = inspect.signature(component).parameters
    except (TypeError, ValueError):
        return component
    bound = {k: v for k, v in options.items() if k in params}
    return functools.partial(component, **bound) if bound else component


def _is_missing(value):
    return value is None or (isinstance(value, float) and value != value)


def _check_int(name, value, low, allow_none=False):
    if value is None and allow_none:
        return
    if not isinstance(value, numbers.Integral) or isinstance(value, bool) or value < low:
        raise ValueError(f"{name} must be an integer >= {low}, got {value!r}.")


def _check_fraction(name, value, low=0.0, high=1.0, allow_none=False, closed=False):
    if value is None and allow_none:
        return
    if not isinstance(value, numbers.Real) or not (
        (low <= value <= high) if closed else (low < value < high)
    ):
        bounds = f"[{low}, {high}]" if closed else f"({low}, {high})"
        raise ValueError(f"{name} must be in {bounds}, got {value!r}.")


class _BaseWhiBoTree(BaseEstimator):
    """Input handling, growth, missing values and inspection shared by WhiBo trees."""

    _whibo_family = "tree"

    # ------------------------------------------------------------------
    # Input handling
    # ------------------------------------------------------------------

    def _allow_missing(self):
        return MISSING_VALUES.canonical(self.missing_values) != "error"

    def _auto_categorical(self, X):
        dtypes = getattr(X, "dtypes", None)
        if dtypes is None or not hasattr(X, "columns"):
            return None
        return np.array([getattr(dt, "kind", "O") in "OSUb" for dt in dtypes], dtype=bool)

    def _resolve_categorical(self, spec, n_features):
        if spec is None:
            return np.zeros(n_features, dtype=bool)
        spec = np.asarray(spec)
        if spec.dtype == bool:
            if spec.shape != (n_features,):
                raise ValueError(
                    f"categorical_features mask has shape {spec.shape}, expected ({n_features},)."
                )
            return spec.copy()
        mask = np.zeros(n_features, dtype=bool)
        for item in spec.ravel():
            if isinstance(item, str):
                names = getattr(self, "feature_names_in_", None)
                if names is None or item not in list(names):
                    raise ValueError(f"categorical feature {item!r} is not a column name of X.")
                mask[list(names).index(item)] = True
            elif isinstance(item, numbers.Integral):
                if not -n_features <= item < n_features:
                    raise ValueError(f"categorical feature index {item} is out of range.")
                mask[item] = True
            else:
                raise ValueError(f"Invalid categorical feature specification {item!r}.")
        return mask

    def _encode(self, X_obj, reset):
        """Turn validated input into a float matrix with category codes (-1: missing/unseen)."""
        n, d = X_obj.shape
        allow_missing = self._allow_missing()
        out = np.empty((n, d), dtype=np.float64)
        if reset:
            self._category_maps = [None] * d
            self.categories_ = [None] * d
        for j in range(d):
            col = X_obj[:, j]
            if self.categorical_features_[j]:
                missing = [_is_missing(v) for v in col]
                if reset:
                    if any(missing) and not allow_missing:
                        raise ValueError(
                            f"Categorical feature {j} contains missing values; impute them, "
                            "encode them as their own category, or set missing_values."
                        )
                    values = list(dict.fromkeys(v for v, m in zip(col.tolist(), missing) if not m))
                    try:
                        values = sorted(values)
                    except TypeError:
                        values = sorted(values, key=str)
                    self.categories_[j] = np.array(values, dtype=object)
                    self._category_maps[j] = {v: i for i, v in enumerate(values)}
                mapping = self._category_maps[j]
                out[:, j] = [
                    -1 if m else mapping.get(v, -1) for v, m in zip(col.tolist(), missing)
                ]
            else:
                try:
                    out[:, j] = col.astype(np.float64)
                except (TypeError, ValueError) as exc:
                    raise ValueError(
                        f"Feature {j} is not numerical; declare it in categorical_features. ({exc})"
                    ) from None
                bad = np.isinf(out[:, j]) if allow_missing else ~np.isfinite(out[:, j])
                if bad.any():
                    raise ValueError(f"Input X contains NaN or infinity in feature {j}.")
        return out

    def _validate_X(self, X, y=None, reset=True):
        if reset:
            auto = None
            if isinstance(self.categorical_features, str):
                if self.categorical_features != "auto":
                    raise ValueError("categorical_features must be 'auto', None, or a list/mask.")
                auto = self._auto_categorical(X)
                any_cat = auto is not None and bool(auto.any())
            else:
                any_cat = self.categorical_features is not None
        else:
            any_cat = bool(self.categorical_features_.any())

        finite = "allow-nan" if self._allow_missing() else True
        kwargs = (dict(dtype=None, ensure_all_finite=False) if any_cat
                  else dict(dtype=np.float64, ensure_all_finite=finite))
        if y is not None or reset:
            X_val, y = validate_data(self, X, y, reset=reset, y_numeric=not hasattr(
                self, "_is_classifier"), **kwargs)
        else:
            X_val = validate_data(self, X, reset=reset, **kwargs)

        if reset:
            if isinstance(self.categorical_features, str):
                self.categorical_features_ = (
                    auto if auto is not None else np.zeros(X_val.shape[1], dtype=bool)
                )
            else:
                self.categorical_features_ = self._resolve_categorical(
                    self.categorical_features, X_val.shape[1]
                )
        if self.categorical_features_.any():
            X_val = self._encode(np.asarray(X_val, dtype=object), reset)
        elif reset:
            self.categories_ = [None] * X_val.shape[1]
        return self._impute(np.asarray(X_val, dtype=np.float64), reset), y

    def _impute(self, X, reset):
        if MISSING_VALUES.canonical(self.missing_values) != "impute":
            return X
        if reset:
            fill = np.zeros(X.shape[1])
            for j in range(X.shape[1]):
                col = X[:, j]
                if self.categorical_features_[j]:
                    codes = col[col >= 0].astype(np.intp)
                    fill[j] = np.bincount(codes).argmax() if len(codes) else -1
                else:
                    known = col[~np.isnan(col)]
                    fill[j] = known.mean() if len(known) else 0.0
            self.impute_values_ = fill
        X = X.copy()
        for j in range(X.shape[1]):
            col = X[:, j]
            gap = (col < 0) if self.categorical_features_[j] else np.isnan(col)
            col[gap] = self.impute_values_[j]
        return X

    # ------------------------------------------------------------------
    # Common parameter checks and component resolution
    # ------------------------------------------------------------------

    def _check_common_params(self):
        _check_int("max_depth", self.max_depth, 1, allow_none=True)
        _check_int("min_samples_split", self.min_samples_split, 2)
        _check_int("min_samples_leaf", self.min_samples_leaf, 1)
        _check_int("max_leaf_nodes", self.max_leaf_nodes, 2, allow_none=True)
        _check_int("n_quantiles", self.n_quantiles, 2)
        _check_int("max_surrogates", self.max_surrogates, 0)
        _check_int("pruning_folds", self.pruning_folds, 2)
        _check_int("oblique_trials", self.oblique_trials, 1)
        _check_int("max_oblique_features", self.max_oblique_features, 1, allow_none=True)
        _check_int("n_permutations", self.n_permutations, 1)
        _check_int("pruning_leaves", self.pruning_leaves, 1, allow_none=True)
        _check_fraction("selection_alpha", self.selection_alpha)
        if (isinstance(self.attribute_selection, str) and self.attribute_selection in (
                "permutation", "permutation_test")
                and 1.0 / (self.n_permutations + 1) >= self.selection_alpha):
            raise ValueError(
                f"n_permutations={self.n_permutations} cannot give a p-value below "
                f"selection_alpha={self.selection_alpha}: the smallest p-value is "
                f"1 / (n_permutations + 1). Use n_permutations >= "
                f"{int(np.ceil(1.0 / self.selection_alpha))}.")
        _check_fraction("pruning_fraction", self.pruning_fraction)
        _check_fraction("stop_alpha", self.stop_alpha, allow_none=True)
        if not isinstance(self.ccp_alpha, numbers.Real) or self.ccp_alpha < 0:
            raise ValueError("ccp_alpha must be >= 0.")
        if (not isinstance(self.min_weight_leaf, numbers.Real) or isinstance(
                self.min_weight_leaf, bool) or not self.min_weight_leaf >= 0):
            raise ValueError("min_weight_leaf must be >= 0.")
        if not isinstance(self.critical_gain, numbers.Real) or not np.isfinite(self.critical_gain):
            raise ValueError("critical_gain must be a finite number.")
        MISSING_VALUES.canonical(self.missing_values)

    def _sample_weights(self, n, sample_weight, extra=None):
        w = _check_sample_weight(sample_weight, np.empty((n, 0)), dtype=np.float64)
        if (w < 0).any():
            raise ValueError("sample_weight must be non-negative.")
        if extra is not None:
            w = w * extra
        if not (w > 0).any():
            raise ValueError("At least one sample must have a positive weight.")
        return w

    # ------------------------------------------------------------------
    # Fitting (generic)
    # ------------------------------------------------------------------

    def _fit_tree(self, X, y, w):
        """Grow, prune and label the tree. ``y`` are class codes or regression targets."""
        self._missing = MISSING_VALUES.canonical(self.missing_values)
        self._rng = check_random_state(self.random_state)
        self._n_categories = [0 if c is None else len(c) for c in self.categories_]
        self._has_missing = bool(np.isnan(X).any() or (
            X[:, self.categorical_features_] < 0).any()) if self._missing in (
            "majority", "c45", "surrogate", "learned_direction") else False
        # Columns with a missing value anywhere in the training data (learned_direction's
        # default for splits that saw no missing value, as in XGBoost).
        self._column_missing = np.isnan(X).any(axis=0) | (
            self.categorical_features_ & (X < 0).any(axis=0))
        self._unit_weights = bool(np.all(w == 1.0))
        self._class_prior = (np.bincount(y, weights=w, minlength=self._n_targets) / w.sum()
                             if self._is_classifier_tree else None)
        self._setup_components()
        self._absolute_gain = bool(getattr(self._criterion, "absolute_gain", False))
        options = dict(entropy_order=getattr(self, "entropy_order", 2.0), prior=self._class_prior,
                       reg_lambda=getattr(self, "reg_lambda", 0.0),
                       reg_alpha=getattr(self, "reg_alpha", 0.0))
        self._criterion = _bind_options(self._criterion, options)
        if not self._is_classifier_tree:  # classification leaves carry attributes of their own
            self._leaf_fn = _bind_options(self._leaf_fn, options)
        self._plain_criterion = self._criterion
        self._setup_bins(X, w)
        self._setup_monotonic()
        if self.min_weight_leaf > 0:
            self._criterion = self._with_min_weight_leaf(self._criterion)
            if self._is_classifier_tree:
                self._numba_criterion = None  # the classification kernel lacks min_weight_leaf

        index = np.flatnonzero(w > 0)
        grow_idx, prune_idx = index, None
        prune = self._prune_fn
        if prune is not None and prune is PRUNING.get("reduced_error"):
            strata = y[index] if self._is_classifier_tree else None
            try:
                grow_idx, prune_idx = train_test_split(
                    index, test_size=self.pruning_fraction, random_state=self._rng, stratify=strata
                )
            except ValueError:
                grow_idx, prune_idx = train_test_split(
                    index, test_size=self.pruning_fraction, random_state=self._rng
                )
            grow_idx, prune_idx = np.sort(grow_idx), np.sort(prune_idx)

        self.tree_ = self._grow(X, y, w, grow_idx)

        if prune is not None:
            context = dict(
                tree=self,
                confidence=getattr(self, "pruning_confidence", 0.25),
                ccp_alpha=self.ccp_alpha,
                pruning_alpha=getattr(self, "pruning_alpha", 0.05),
                critical_quantile=getattr(self, "critical_quantile", 0.25),
                pruning_folds=self.pruning_folds,
                pruning_leaves=self.pruning_leaves,
                critical_gain=self.critical_gain,
                random_state=self._rng,
                grow=lambda idx: self._grow(X, y, w, idx),
                holdout_node_errors=lambda root, idx: self._node_errors(root, X, y, w, idx),
                index=grow_idx,
                strata=y[grow_idx] if self._is_classifier_tree else None,
            )
            if prune_idx is not None:
                context["prune_errors"] = self._node_errors(self.tree_, X, y, w, prune_idx)
            prune(self.tree_, **context)

        self._label_leaves(X, y, w, grow_idx)
        self.feature_importances_ = self._importances()
        for attr in ("_criterion", "_numba_criterion", "_cat_splitters", "_num_splitters", "_ria",
                     "_selection", "_rng", "_prune_fn", "_leaf_fn", "_has_missing",
                     "_unit_weights", "_oblique", "_class_prior", "_absolute_gain",
                     "_plain_criterion", "_bin_edges", "_bin_codes", "_monotonic",
                     "_node_bounds", "_leaf_rule"):
            if hasattr(self, attr):
                delattr(self, attr)
        return self

    # ------------------------------------------------------------------
    # Global bins (numerical_split="binned") and monotonic constraints
    # ------------------------------------------------------------------

    def _binned(self):
        return getattr(self, "_bin_edges", None) is not None

    def _setup_bins(self, X, w):
        """Bin edges of every numerical feature, once per tree (``numerical_split="binned"``)."""
        self._bin_edges = self._bin_codes = None
        if not any(name == "binned" for name, _ in self._num_splitters):
            return
        rows = w > 0
        n_bins = int(self.n_quantiles)
        edges = []
        for j in range(X.shape[1]):
            if self.categorical_features_[j]:
                edges.append(None)
                continue
            col = X[rows, j]
            col = col[~np.isnan(col)]
            uniq = np.unique(col)
            if len(uniq) < 2:
                edges.append(np.empty(0))
                continue
            if len(uniq) > n_bins:
                q = np.quantile(col, np.linspace(0.0, 1.0, n_bins + 1)[1:-1])
                pos = np.unique(np.clip(np.searchsorted(uniq, q, side="right") - 1, 0,
                                        len(uniq) - 2))
            else:
                pos = np.arange(len(uniq) - 1)
            lo, hi = uniq[pos], uniq[pos + 1]
            mid = lo + (hi - lo) / 2.0
            edges.append(np.where(mid >= hi, lo, mid))
        self._bin_edges = edges
        self._bin_codes = np.zeros(X.shape, dtype=np.intp)
        for j, e in enumerate(edges):
            if e is not None and len(e):
                # code c: e[c - 1] < x <= e[c]; missing values get the last code (unused)
                self._bin_codes[:, j] = np.searchsorted(e, X[:, j], side="left")

    def _setup_monotonic(self):
        self._monotonic = None
        self._node_bounds = None
        cst = getattr(self, "monotonic_cst", None)
        if cst is None:
            return
        cst = np.asarray(cst)
        if cst.shape != (self.n_features_in_,) or not np.isin(cst, (-1, 0, 1)).all():
            raise ValueError("monotonic_cst must have one value in {-1, 0, 1} per feature.")
        cst = cst.astype(np.intp)
        if not cst.any():
            return
        if (cst[self.categorical_features_] != 0).any():
            raise ValueError("monotonic_cst applies to numerical features only.")
        if any(name not in ("binary", "binned") for name, _ in self._num_splitters):
            raise ValueError("monotonic_cst needs numerical_split='binary' or 'binned'.")
        if self._oblique is not None:
            raise ValueError("monotonic_cst cannot be combined with oblique splits.")
        if getattr(self, "oblivious", False):
            raise ValueError("monotonic_cst cannot be combined with oblivious trees.")
        rule = self._leaf_rule_name()
        if rule not in ("mean", "newton"):
            raise ValueError("monotonic_cst needs leaf_prediction='mean' or 'newton'.")
        self._monotonic = cst

    def _leaf_rule_name(self):
        from ._regression import LEAF_PREDICTION

        spec = getattr(self, "leaf_prediction", None)
        return LEAF_PREDICTION.canonical(spec) if isinstance(spec, str) else None

    def _stats_value(self, stats, bounds=None):
        """Leaf value (mean or Newton step) of regression statistics, clipped to ``bounds``."""
        stats = np.asarray(stats, dtype=float)
        if self._leaf_rule_name() == "newton":
            from ._regression import _soft_threshold

            num = _soft_threshold(stats[..., 1], self.reg_alpha)
            den = stats[..., 0] + self.reg_lambda
        else:
            num, den = stats[..., 1], stats[..., 0]
        value = np.divide(num, den, out=np.zeros(np.broadcast(num, den).shape), where=den > 0)
        if bounds is not None:
            value = np.clip(value, bounds[0], bounds[1])
        return value

    def _monotone_ok(self, j, left, right):
        """Where splitting on ``j`` into ``left`` / ``right`` keeps ``monotonic_cst``; or None."""
        if self._monotonic is None or self._monotonic[j] == 0:
            return None
        bounds = self._node_bounds
        vl, vr = self._stats_value(left, bounds), self._stats_value(right, bounds)
        return vl <= vr if self._monotonic[j] > 0 else vl >= vr

    def _with_min_weight_leaf(self, criterion):
        """``criterion`` scoring -inf every split with a branch lighter than ``min_weight_leaf``."""
        limit = self.min_weight_leaf

        def constrained(parent, children):
            children = np.asarray(children, dtype=float)
            scores = np.asarray(criterion(parent, children), dtype=float)
            light = (self._branch_weights(children) < limit).any(axis=-1)
            return np.where(light, -np.inf, scores)

        return constrained

    def _new_node(self, y, idx, wn, depth):
        node = TreeNode(self._stats(y, idx, wn), depth)
        if not self._is_classifier_tree:
            node.error = float(max(node.counts[2] - node.counts[1] ** 2 / node.counts[0], 0.0)
                               if node.counts[0] > 0 else 0.0)
        return node

    def _grow(self, X, y, w, idx):
        if getattr(self, "oblivious", False):
            return self._grow_oblivious(X, y, w, idx)
        root = self._new_node(y, idx, w[idx], 0)
        if self.max_leaf_nodes is None:
            stack = [(root, idx, w[idx])]
            while stack:
                node, idx, wn = stack.pop()
                split = self._best_split(X, y, idx, wn, node)
                if split is not None:
                    stack.extend(self._apply_split(X, y, idx, wn, node, split))
            return root
        # Best-first growth: always expand the frontier node with the largest weighted score.
        heap, counter = [], 0

        def push(node, idx, wn):
            nonlocal counter
            split = self._best_split(X, y, idx, wn, node)
            if split is not None:
                # Gains per unit of node weight are scaled by the node size; absolute gains
                # (newton_gain) are compared as they are, as LightGBM's leaf-wise growth does.
                priority = split[0] if self._absolute_gain else split[0] * node.n_samples
                heapq.heappush(heap, (-priority, counter, node, idx, wn, split))
                counter += 1

        push(root, idx, w[idx])
        n_leaves = 1
        while heap and n_leaves < self.max_leaf_nodes:
            _, _, node, idx, wn, split = heapq.heappop(heap)
            n_branches = (len(split[2]) + 1) if split[2] is not None else len(split[3])
            if n_leaves + n_branches - 1 > self.max_leaf_nodes:
                continue
            children = self._apply_split(X, y, idx, wn, node, split)
            n_leaves += len(children) - 1
            for item in children:
                push(*item)
        return root

    def _grow_oblivious(self, X, y, w, idx):
        """Oblivious (symmetric) tree: one split, the best by total gain, for a whole level.

        CatBoost's tree structure. Every node of a level is split on the same feature and
        threshold (a node whose cases all fall on one side gets an empty child); missing
        values go left. ``min_samples_leaf`` and ``min_weight_leaf`` do not apply.
        """
        root = self._new_node(y, idx, w[idx], 0)
        level = [(root, idx, w[idx])]
        numeric = np.flatnonzero(~self.categorical_features_)
        criterion = self._plain_criterion
        for _depth in range(self.max_depth):
            nodes = [item for item in level if len(item[1]) > 0]
            if not nodes or not len(numeric):
                break
            all_idx = np.concatenate([item[1] for item in nodes])
            all_w = np.concatenate([item[2] for item in nodes])
            node_of = np.repeat(np.arange(len(nodes)), [len(item[1]) for item in nodes])
            stats = self._sample_stats(y, all_idx, all_w)
            parents = [item[0].counts for item in nodes]
            weights = np.array([item[0].n_samples for item in nodes])
            best = None
            binned = (np.array([j for j in numeric if len(self._bin_edges[j])], dtype=np.intp)
                      if self._binned() else np.empty(0, dtype=np.intp))
            if len(binned):
                best = self._oblivious_binned(X, all_idx, node_of, stats, parents, weights,
                                              criterion, binned)
            for j in numeric:
                if j in binned:
                    continue
                found = self._oblivious_candidate(X, all_idx, node_of, stats, parents, weights,
                                                  criterion, j)
                if found is not None and (best is None or found[0] > best[0] + TIE_TOLERANCE
                                          * max(1.0, abs(best[0]))
                                          or (found[0] >= best[0] - TIE_TOLERANCE
                                              * max(1.0, abs(best[0])) and found[1] < best[1])):
                    best = found
            if best is None:
                break
            total, j, threshold, node_scores = best
            gain = total if self._absolute_gain else total / max(weights.sum(), 1e-300)
            if not gain > self.min_gain:
                break
            next_level = []
            for (node, nidx, nwn), score in zip(nodes, node_scores):
                next_level += self._apply_split(X, y, nidx, nwn, node,
                                                (float(score), int(j), [threshold], None, None, 0))
            for node, nidx, nwn in level:  # empty nodes are split too, to keep the symmetry
                if len(nidx) == 0:
                    next_level += self._apply_split(X, y, nidx, nwn, node,
                                                    (0.0, int(j), [threshold], None, None, 0))
            level = next_level
        return root

    def _oblivious_binned(self, X, all_idx, node_of, stats, parents, weights, criterion,
                          features):
        """Best bin edge over binned ``features`` for a whole level, from (node, feature, bin)
        histograms: ``(total, j, threshold, scores)`` or None. Missing values go left."""
        n_nodes, n_f, dim = len(parents), len(features), stats.shape[1]
        n_edges = np.array([len(self._bin_edges[j]) for j in features])
        width = int(n_edges.max()) + 1
        codes = self._bin_codes[np.ix_(all_idx, features)]
        codes = np.where(np.isnan(X[np.ix_(all_idx, features)]), 0, codes)
        cells = ((node_of[:, None] * n_f + np.arange(n_f)) * width + codes).ravel()
        size = n_nodes * n_f * width
        hist = np.empty((n_nodes, n_f, width, dim))
        for c in range(dim):
            hist[..., c] = np.bincount(cells, weights=np.repeat(stats[:, c], n_f),
                                       minlength=size).reshape(n_nodes, n_f, width)
        sizes = np.bincount(cells, minlength=size).reshape(n_nodes, n_f, width).sum(axis=0)
        left = np.cumsum(hist, axis=2)[:, :, :-1]        # (nodes, features, width - 1, dim)
        total = np.zeros((n_f, width - 1))
        node_scores = np.empty((n_nodes, n_f, width - 1))
        for k, parent in enumerate(parents):
            right = parent - left[k]
            sc = np.asarray(criterion(parent, np.stack([left[k], right], axis=-2).reshape(
                -1, 2, dim)), dtype=np.float64).reshape(n_f, width - 1)
            sc = np.where(np.isfinite(sc), sc, 0.0)
            node_scores[k] = sc
            total += sc if self._absolute_gain else sc * weights[k]
        left_sizes = np.cumsum(sizes, axis=1)[:, :-1]
        ok = ((sizes[:, :-1] > 0) & (left_sizes < len(all_idx))
              & (np.arange(width - 1)[None, :] < n_edges[:, None]))
        total[~ok] = -np.inf
        top = total.max()
        if not np.isfinite(top):
            return None
        hits = np.argwhere(total >= top - TIE_TOLERANCE * max(1.0, abs(top)))
        f, t = hits[0]                                     # lowest feature, then lowest edge
        return (float(total[f, t]), int(features[f]), float(self._bin_edges[features[f]][t]),
                node_scores[:, f, t])

    def _oblivious_candidate(self, X, all_idx, node_of, stats, parents, weights, criterion, j):
        """Best threshold of feature ``j`` for a whole level: ``(total, j, threshold, scores)``."""
        col = X[all_idx, j]
        missing = np.isnan(col)
        if self._binned() and len(self._bin_edges[j]):
            key = np.where(missing, -1, self._bin_codes[all_idx, j]).astype(float)
        else:
            key = np.where(missing, -np.inf, col)
        order = np.argsort(key, kind="mergesort")
        key = key[order]
        n, n_nodes, dim = len(order), len(parents), stats.shape[1]
        if n < 2:
            return None
        ok = (key[:-1] < key[1:]) & (key[:-1] > -np.inf) & (key[:-1] >= 0 if self._binned()
                                                          and len(self._bin_edges[j]) else True)
        if not ok.any():
            return None
        cum = np.zeros((n, n_nodes, dim))
        cum[np.arange(n), node_of[order]] = stats[order]
        left = np.cumsum(cum, axis=0)[:-1]
        total = np.zeros(n - 1)
        node_scores = np.empty((n - 1, n_nodes))
        for k, parent in enumerate(parents):
            right = parent - left[:, k]
            sc = np.asarray(criterion(parent, np.stack([left[:, k], right], axis=-2)),
                            dtype=np.float64).reshape(-1)
            sc = np.where(np.isfinite(sc), sc, 0.0)
            node_scores[:, k] = sc
            total += sc if self._absolute_gain else sc * weights[k]
        total[~ok] = -np.inf
        top = total.max()
        if not np.isfinite(top):
            return None
        t = int(np.argmax(total >= top - TIE_TOLERANCE * max(1.0, abs(top))))
        if self._binned() and len(self._bin_edges[j]):
            threshold = float(self._bin_edges[j][int(key[t])])
        else:
            lo, hi = col[order[t]], col[order[t + 1]]
            threshold = lo + (hi - lo) / 2.0
            if threshold >= hi:
                threshold = lo
            threshold = float(threshold)
        return float(top), int(j), threshold, node_scores[t]

    def _stop(self, node, n):
        if n < self.min_samples_split:
            return True
        if self.max_depth is not None and node.depth >= self.max_depth:
            return True
        return self._is_pure(node)

    def _candidate_features(self, X, y, idx, wn, node):
        features = np.arange(X.shape[1])
        if self._ria is None and self._selection is None:
            return features
        X_node, y_node = X[idx], y[idx]
        if self._ria is not None:
            features = np.asarray(self._ria.select(
                X_node, y_node, self._n_targets, self.categorical_features_, features))
        if self._selection is not None and len(features):
            features = np.asarray(self._selection(
                X_node, y_node, self._n_targets, self.categorical_features_, features,
                rng=self._rng, alpha=getattr(self, "selection_alpha", 0.05),
                max_features=self.max_features, n_permutations=self.n_permutations,
                score_feature=lambda j, perm: self._feature_score(X, y, idx, wn, j, perm),
            ), dtype=np.intp)
        return features

    def _feature_score(self, X, y, idx, wn, j, permutation=None):
        """Best split score of feature ``j`` at the node, with the node's labels permuted."""
        if permutation is not None:
            y = y.copy()
            y[idx] = y[idx[permutation]]
            wn = wn[permutation]
        col = X[idx, j]
        known = (col >= 0) if self.categorical_features_[j] else ~np.isnan(col)
        kidx, kw = idx[known], wn[known]
        if len(kidx) < 2:
            return -np.inf
        counts = self._stats(y, kidx, kw)
        if self.categorical_features_[j]:
            found = self._categorical_candidates(X[kidx, j], j, y, kidx, kw, counts)
        else:
            found = self._numerical_candidates(X, y, kidx, kw, counts, [j])
        scores = [c[0] for c in found if np.isfinite(c[0])]
        return max(scores) if scores else -np.inf

    def _best_split(self, X, y, idx, wn, node):
        n = len(idx)
        if self._stop(node, n):
            return None
        self._node_bounds = node.bounds
        features = self._candidate_features(X, y, idx, wn, node)
        if len(features) == 0:
            return None
        is_cat = self.categorical_features_[features]
        numeric, categorical = features[~is_cat], features[is_cat]
        candidates = []
        if self._has_missing:
            incomplete = np.isnan(X[np.ix_(idx, numeric)]).any(axis=0) if len(numeric) else []
            complete_numeric = numeric[~np.asarray(incomplete, dtype=bool)]
            candidates += self._numerical_candidates(X, y, idx, wn, node.counts, complete_numeric)
            total = wn.sum()
            for j in numeric[np.asarray(incomplete, dtype=bool)]:
                if self._missing == "learned_direction":
                    candidates += self._learned_direction_split(X, y, idx, wn, node.counts, j)
                    continue
                known = ~np.isnan(X[idx, j])
                if known.sum() < 2:
                    continue
                kidx, kw = idx[known], wn[known]
                found = self._numerical_candidates(X, y, kidx, kw, self._stats(y, kidx, kw), [j])
                candidates += self._scale_for_missing(found, kw.sum() / total)
            for j in categorical:
                known = X[idx, j] >= 0
                if known.all():
                    candidates += self._categorical_candidates(X[idx, j], j, y, idx, wn,
                                                               node.counts)
                elif known.sum() >= 2:
                    kidx, kw = idx[known], wn[known]
                    found = self._categorical_candidates(X[kidx, j], j, y, kidx, kw,
                                                         self._stats(y, kidx, kw))
                    if self._missing == "learned_direction":
                        found = self._categorical_direction(found, X, y, idx, wn, node.counts,
                                                            known)
                    candidates += self._scale_for_missing(found, kw.sum() / total)
        else:
            candidates += self._numerical_candidates(X, y, idx, wn, node.counts, numeric)
            for j in categorical:
                candidates += self._categorical_candidates(X[idx, j], j, y, idx, wn, node.counts)
        split = None
        candidates = [c for c in candidates if np.isfinite(c[0])]
        if candidates:
            # Highest score wins. Scores equal up to rounding error (e.g. two features that
            # induce the same branch table) are ties, broken by the lowest feature index.
            top = max(c[0] for c in candidates)
            tolerance = TIE_TOLERANCE * max(1.0, abs(top))
            best = min((c for c in candidates if c[0] >= top - tolerance), key=lambda c: c[1])
            # A fifth element is the child that missing values follow (learned_direction).
            split = (float(best[0]), int(best[1]), best[2], best[3], None, *best[4:])
        if self._oblique is not None:
            oblique = self._oblique_candidate(X, y, idx, wn, node, numeric, candidates)
            # An oblique split must beat the best axis-parallel one (simpler splits win ties).
            if oblique is not None and (split is None or oblique[0] > split[0] + TIE_TOLERANCE * max(
                    1.0, abs(split[0]))):
                split = oblique
        if split is None or split[0] <= self.min_gain:
            return None
        if self.stop_alpha is not None:
            child = self._configure(TreeNode(None, 0), split).branch(X[idx])
            known = child >= 0
            n_branches = int(child.max()) + 1
            children = np.array([self._stats(y, idx[known & (child == b)], wn[known & (child == b)])
                                 for b in range(n_branches)])
            if self._split_pvalue(node.counts, children) >= self.stop_alpha:
                return None
        return split

    def _oblique_candidate(self, X, y, idx, wn, node, numeric, candidates):
        """Best oblique split of the node's complete numerical features, or None."""
        if len(numeric) < 2 or len(idx) < 2 * self.min_samples_leaf:
            return None
        Xn = X[np.ix_(idx, numeric)]
        complete = ~np.isnan(Xn).any(axis=0)
        features, Xn = numeric[complete], Xn[:, complete]
        total = wn.sum()
        if total <= 0 or len(features) < 2:
            return None
        mean = wn @ Xn / total
        std = np.sqrt(np.maximum(wn @ (Xn - mean) ** 2 / total, 0.0))
        varies = std > 1e-12 * np.maximum(1.0, np.abs(mean))
        features, Xn, mean, std = features[varies], Xn[:, varies], mean[varies], std[varies]
        if len(features) < 2:
            return None
        problem = ObliqueProblem((Xn - mean) / std, y[idx], wn, self._sample_stats(y, idx, wn),
                                 node.counts, self._criterion, self.min_samples_leaf,
                                 self._is_classifier_tree, self._n_targets)
        # Search components start from the best axis-parallel split of the same features.
        init = None
        axis = [c for c in candidates if c[3] is None and c[2] is not None and len(c[2]) == 1
                and c[1] in features]
        if axis:
            score, j, thresholds, _ = max(axis, key=lambda c: (c[0], -c[1]))
            pos = int(np.flatnonzero(features == j)[0])
            init = np.zeros(len(features) + 1)
            init[pos] = 1.0
            init[-1] = (thresholds[0] - mean[pos]) / std[pos]
        found = find_oblique_split(problem, self._oblique, self._rng, init,
                                   trials=self.oblique_trials,
                                   max_features=self.max_oblique_features)
        if found is None:
            return None
        score, h = found
        w = h[:-1]
        norm = np.linalg.norm(w)
        if norm == 0:
            return None
        w, t = w / norm, h[-1] / norm
        used = np.flatnonzero(np.abs(w) > 1e-12)
        if len(used) < 2:
            return None  # axis-parallel: left to the numerical split components
        coef = w[used] / std[used]
        threshold = float(t + np.sum(w[used] * mean[used] / std[used]))
        # Re-score the partition as it is routed in the original units: a case lying on the
        # hyperplane up to rounding may change sides, and a split that sends every case to one
        # child would be found again and again.
        side = (X[np.ix_(idx, features[used])] @ coef > threshold).astype(np.intp)
        sizes = np.bincount(side, minlength=2)
        if sizes.min() < self.min_samples_leaf:
            return None
        children = np.array([[self._stats(y, idx[side == b], wn[side == b]) for b in (0, 1)]])
        score = float(np.asarray(self._criterion(node.counts, children), dtype=float)[0])
        if not np.isfinite(score):
            return None
        shares = np.abs(w[used]) / np.abs(w[used]).sum()
        main = int(features[used][int(np.argmax(shares))])
        return (score, main, [threshold], None,
                (features[used].astype(np.intp), coef, shares))

    def _configure(self, node, split):
        """Store ``split`` in ``node``; returns the node."""
        score, feature, thresholds, groups, oblique = split[:5]
        node.feature, node.score, node.oblique = feature, score, oblique
        if thresholds is not None:
            if len(thresholds) == 1:
                node.threshold = float(thresholds[0])
            else:
                node.thresholds = np.asarray(thresholds, dtype=float)
        else:
            node.groups = groups
            node.lut = np.full(self._n_categories[feature], -1, dtype=np.intp)
            for g, codes in enumerate(groups):
                node.lut[codes] = g
        return node

    def _learned_direction_split(self, X, y, idx, wn, counts, j):
        """Best binary split of numerical feature ``j`` with a learned missing-value direction.

        Every threshold is scored twice, with the node's missing values in the left and in
        the right child, and once more the split of the known from the missing values
        (sparsity-aware split finding; Chen & Guestrin, 2016). Ties are resolved as in
        XGBoost's exact method: missing right with the lowest threshold first, then the
        known/missing split, then missing left with the highest threshold.
        Returns ``[(score, j, [threshold], None, default_child)]`` or ``[]``.
        """
        col = X[idx, j]
        known = ~np.isnan(col)
        n_missing = int((~known).sum())
        kidx, kw = idx[known], wn[known]
        order = np.argsort(col[known], kind="mergesort")
        values = col[known][order]
        nk = len(values)
        if nk == 0:
            return []
        stats = self._sample_stats(y, kidx[order], kw[order])
        missing_stats = self._sample_stats(y, idx[~known], wn[~known])
        missing = missing_stats.sum(axis=0)
        known_total = stats.sum(axis=0)
        n, min_leaf = len(idx), self.min_samples_leaf
        left = np.cumsum(stats, axis=0)[:-1]            # t + 1 smallest known values
        sizes = np.arange(1, nk)
        edges = self._bin_edges[j] if self._binned() else None
        codes = self._bin_codes[kidx[order], j] if edges is not None else None
        # Statistics that cannot be negative (class counts) are kept so despite rounding.
        nonnegative = bool((stats >= 0).all() and (missing_stats >= 0).all())
        # Missing right (default 1), missing left (default 0), known left / missing right.
        lefts = [left, left + missing, known_total[None, :]]
        rights = [counts - left, known_total - left, missing[None, :]]
        left_sizes = [sizes, sizes + n_missing, np.array([nk])]
        valid_t = values[:-1] < values[1:] if codes is None else codes[:-1] < codes[1:]
        valids = [valid_t, valid_t, np.array([n_missing > 0])]
        scores = []
        for lft, rgt, ls, ok in zip(lefts, rights, left_sizes, valids):
            if nonnegative:
                rgt = np.maximum(rgt, 0.0)
            ok = ok & (ls >= min_leaf) & (n - ls >= min_leaf)
            if len(lft) == 0:
                scores.append(np.empty(0))
                continue
            sc = np.asarray(self._criterion(counts, np.stack([lft, rgt], axis=-2)),
                            dtype=np.float64).reshape(-1)
            sc[~ok | np.isnan(sc)] = -np.inf
            keep = self._monotone_ok(j, lft, rgt)
            if keep is not None:
                sc[~keep] = -np.inf
            scores.append(sc)
        right_first, left_first, known_split = scores
        # XGBoost's enumeration order; the first candidate that reaches the best score wins.
        ordered = np.concatenate([right_first, known_split, left_first[::-1]])
        if not np.isfinite(ordered).any():
            return []
        top = ordered.max()
        tolerance = TIE_TOLERANCE * max(1.0, abs(top))
        k = int(np.argmax(ordered >= top - tolerance))
        m = len(right_first)
        if k < m:
            t, default = k, 1
        elif k == m:
            # Known values left, missing right. XGBoost puts the threshold |max| + 1e-6 above
            # the largest known value; new values in between follow the known ones.
            top_value = float(values[-1])
            return [(float(top), int(j), [top_value + abs(top_value) + 1e-6], None, 1)]
        else:
            t, default = m - 1 - (k - m - 1), 0
        if codes is not None:
            return [(float(ordered[k]), int(j), [float(edges[codes[t]])], None, default)]
        lo, hi = values[t], values[t + 1]
        threshold = lo + (hi - lo) / 2.0
        if threshold >= hi:
            threshold = lo
        return [(float(ordered[k]), int(j), [float(threshold)], None, default)]

    def _categorical_direction(self, found, X, y, idx, wn, counts, known):
        """Re-score categorical candidates with the missing values sent to their best group."""
        out = []
        missing = self._sample_stats(y, idx[~known], wn[~known]).sum(axis=0)
        n_missing = int((~known).sum())
        for score, j, thresholds, groups, *_ in found:
            col = X[idx, j]
            groups_stats = np.array([self._stats(y, idx[known & np.isin(col, g)],
                                                 wn[known & np.isin(col, g)]) for g in groups])
            sizes = np.array([(known & np.isin(col, g)).sum() for g in groups])
            children = np.repeat(groups_stats[None], len(groups), axis=0)
            children[np.arange(len(groups)), np.arange(len(groups))] += missing
            child_sizes = np.repeat(sizes[None], len(groups), axis=0)
            child_sizes[np.arange(len(groups)), np.arange(len(groups))] += n_missing
            sc = np.asarray(self._criterion(counts, children), dtype=float)
            sc[np.isnan(sc) | (child_sizes < self.min_samples_leaf).any(axis=-1)] = -np.inf
            g = int(np.argmax(sc))
            if np.isfinite(sc[g]):
                out.append((float(sc[g]), j, thresholds, groups, g))
        return out

    def _scale_for_missing(self, candidates, fraction):
        if self._missing != "c45":
            return candidates
        return [(score * fraction, *rest) for score, *rest in candidates]

    #: Cap on the size of the (samples x features x statistics) array built per batch.
    _BATCH_ELEMENTS = 2_000_000

    def _numerical_candidates(self, X, y, idx, wn, counts, features):
        features = np.asarray(features, dtype=np.intp)
        if len(features) == 0 or len(idx) < 2:
            return []
        out = []
        options = dict(n_quantiles=self.n_quantiles, chaid_bins=getattr(self, "chaid_bins", 10),
                       alpha_merge=getattr(self, "chaid_alpha_merge", 0.05))
        for name, splitter in self._num_splitters:
            if name == "binary":
                out += self._best_binary_splits(X, y, idx, wn, counts, features)
                continue
            if name == "binned" and self._binned():
                out += self._binned_splits(y, idx, wn, counts, features)
                continue
            for j in features:
                values = X[idx, j]
                order = np.argsort(values, kind="mergesort")
                found = splitter(values[order], self._sample_stats(y, idx[order], wn[order]),
                                 self._criterion, self.min_samples_leaf, rng=self._rng, **options)
                out += [(score, int(j), list(thr), None) for score, thr in found]
        return out

    def _best_binary_splits(self, X, y, idx, wn, counts, features):
        """Best binary threshold of every numerical feature, scored in batches of features."""
        n = len(idx)
        min_leaf = self.min_samples_leaf
        sizes = np.arange(1, n)
        size_ok = (sizes >= min_leaf) & (n - sizes >= min_leaf)
        if not size_ok.any():
            return []
        if self._monotonic is not None and self._numba_criterion is not None:
            constrained = self._monotonic[features] != 0
            if constrained.any():  # the kernel does not know the constraints
                numba_criterion, self._numba_criterion = self._numba_criterion, None
                try:
                    out = self._best_binary_splits(X, y, idx, wn, counts, features[constrained])
                finally:
                    self._numba_criterion = numba_criterion
                return out + self._best_binary_splits(X, y, idx, wn, counts,
                                                      features[~constrained])
        if self._numba_criterion is not None:
            weights = None if self._unit_weights else wn
            if self._is_classifier_tree:
                scores, thresholds = _numba.best_numerical_splits(
                    X, idx, features, y[idx], counts, min_leaf, self._numba_criterion,
                    TIE_TOLERANCE, weights,
                )
            else:
                clamp = not self._unit_weights and bool(
                    (self._sample_stats(y, idx, wn) >= 0).all())
                scores, thresholds = _numba.best_regression_splits(
                    X, idx, features, y[idx], counts, min_leaf, self._numba_criterion,
                    TIE_TOLERANCE, weights, min_weight=self.min_weight_leaf,
                    reg_lambda=self.reg_lambda, reg_alpha=self.reg_alpha, clamp=clamp,
                )
            return [
                (scores[i], int(features[i]), [float(thresholds[i])], None)
                for i in np.flatnonzero(np.isfinite(scores))
            ]
        out = []
        stats_node = self._sample_stats(y, idx, wn)
        dim = stats_node.shape[1]
        nonnegative = not self._unit_weights and bool((stats_node >= 0).all())
        per_batch = max(1, self._BATCH_ELEMENTS // max(n * dim, 1))
        for start in range(0, len(features), per_batch):
            batch = features[start:start + per_batch]
            values = X[np.ix_(idx, batch)]
            order = np.argsort(values, axis=0, kind="mergesort")
            values = np.take_along_axis(values, order, axis=0)
            ok = (values[:-1] < values[1:]) & size_ok[:, None]  # (n - 1, n_batch)
            if not ok.any():
                continue
            # left[t, f]: statistics of the t + 1 smallest values of feature f. Every
            # (threshold, feature) cell is scored; invalid cells are masked afterwards.
            left = np.cumsum(stats_node[order], axis=0)[:-1]
            right = counts - left
            if nonnegative:  # rounding of fractional weights must not create negative counts
                np.maximum(right, 0.0, out=right)
            children = np.stack([left, right], axis=-2).reshape(-1, 2, dim)
            scores = np.asarray(self._criterion(counts, children), dtype=np.float64)
            scores = scores.reshape(ok.shape)
            scores[~ok | np.isnan(scores)] = -np.inf
            if self._monotonic is not None:
                for f, j in enumerate(batch):
                    keep = self._monotone_ok(j, left[:, f], right[:, f])
                    if keep is not None:
                        scores[~keep, f] = -np.inf
            # Lowest threshold whose score ties with the feature's best (same rule as numba).
            top = scores.max(axis=0)
            tolerance = np.where(np.isfinite(top), TIE_TOLERANCE * np.maximum(1.0, np.abs(top)), 0.0)
            best_t = np.argmax(scores >= (top - tolerance)[None, :], axis=0)
            for f in np.flatnonzero(ok.any(axis=0) & np.isfinite(top)):
                t = best_t[f]
                lo, hi = values[t, f], values[t + 1, f]
                threshold = lo + (hi - lo) / 2.0
                if threshold >= hi:
                    threshold = lo
                out.append((scores[t, f], int(batch[f]), [float(threshold)], None))
        return out

    def _binned_splits(self, y, idx, wn, counts, features):
        """Best bin edge of every numerical feature, from the node's bin histograms.

        All features at once: one weighted ``bincount`` per statistic over
        (feature, bin) cells, one call of the split evaluation.
        """
        features = np.asarray([j for j in features if self._bin_edges[j] is not None
                               and len(self._bin_edges[j])], dtype=np.intp)
        n = len(idx)
        if len(features) == 0 or n < 2:
            return []
        min_leaf = self.min_samples_leaf
        stats = self._sample_stats(y, idx, wn)
        dim = stats.shape[1]
        nonnegative = not self._unit_weights and bool((stats >= 0).all())
        n_edges = np.array([len(self._bin_edges[j]) for j in features])
        width = int(n_edges.max()) + 1
        n_f = len(features)
        cells = (self._bin_codes[np.ix_(idx, features)] + np.arange(n_f) * width).ravel()
        hist = np.empty((n_f, width, dim))
        for c in range(dim):
            hist[:, :, c] = np.bincount(cells, weights=np.repeat(stats[:, c], n_f),
                                        minlength=n_f * width).reshape(n_f, width)
        sizes = np.bincount(cells, minlength=n_f * width).reshape(n_f, width)
        left = np.cumsum(hist, axis=1)[:, :-1]                  # (n_f, width - 1, dim)
        left_sizes = np.cumsum(sizes, axis=1)[:, :-1]
        right = counts - left
        if nonnegative:
            np.maximum(right, 0.0, out=right)
        # an edge after an empty bin repeats the previous partition
        ok = ((sizes[:, :-1] > 0) & (left_sizes >= min_leaf) & (n - left_sizes >= min_leaf)
              & (np.arange(width - 1)[None, :] < n_edges[:, None]))
        if not ok.any():
            return []
        scores = np.asarray(self._criterion(counts, np.stack([left, right], axis=-2).reshape(
            -1, 2, dim)), dtype=np.float64).reshape(n_f, width - 1)
        scores[~ok | np.isnan(scores)] = -np.inf
        out = []
        for f, j in enumerate(features):
            keep = self._monotone_ok(j, left[f], right[f])
            if keep is not None:
                scores[f, ~keep] = -np.inf
            top = scores[f].max()
            if not np.isfinite(top):
                continue
            t = int(np.argmax(scores[f] >= top - TIE_TOLERANCE * max(1.0, abs(top))))
            out.append((float(scores[f, t]), int(j), [float(self._bin_edges[j][t])], None))
        return out

    def _categorical_candidates(self, col, j, y, idx, wn, counts):
        """Best split of a categorical feature for every categorical split component."""
        present, inverse = np.unique(col.astype(np.intp), return_inverse=True)
        if len(present) < 2:
            return []
        stats_node = self._sample_stats(y, idx, wn)
        cat_stats = np.zeros((len(present), stats_node.shape[1]))
        np.add.at(cat_stats, inverse, stats_node)
        cat_n = np.bincount(inverse, minlength=len(present))
        options = dict(
            alpha_merge=getattr(self, "chaid_alpha_merge", 0.05),
            alpha_split=getattr(self, "chaid_alpha_split", 0.05),
            max_exhaustive_categories=getattr(self, "max_exhaustive_categories", 10),
        )
        best_score, best_groups = -np.inf, None
        for splitter in self._cat_splitters:
            by_branches = {}
            for groups in splitter(cat_stats, **options):
                by_branches.setdefault(len(groups), []).append(groups)
            for batch in by_branches.values():
                children = np.array([[cat_stats[g].sum(axis=0) for g in groups] for groups in batch])
                sizes = np.array([[cat_n[g].sum() for g in groups] for groups in batch])
                scores = np.asarray(self._criterion(counts, children), dtype=float)
                scores[np.isnan(scores) | (sizes < self.min_samples_leaf).any(axis=-1)] = -np.inf
                i = int(np.argmax(scores))
                if scores[i] > best_score:
                    best_score, best_groups = scores[i], [present[g] for g in batch[i]]
        if best_groups is None:
            return []
        return [(best_score, j, None, best_groups)]

    def _apply_split(self, X, y, idx, wn, node, split):
        """Turn ``node`` into an internal node; return ``(child, idx, weights)`` items."""
        _, feature, thresholds, groups, oblique = split[:5]
        self._configure(node, split)
        n_children = len(thresholds) + 1 if thresholds is not None else len(groups)
        child_of = node.branch(X[idx])
        known = child_of >= 0
        child_w = np.bincount(child_of[known], weights=wn[known], minlength=n_children)
        node.default_child = int(np.argmax(child_w))
        if len(split) > 5:
            node.default_child = int(split[5])
        elif (self._missing == "learned_direction" and oblique is None
              and thresholds is not None and len(thresholds) == 1):
            # No missing value reached this split: XGBoost sends them left, or right when the
            # feature had missing values elsewhere in the training data.
            node.default_child = int(self._column_missing[feature])
        if self._missing == "surrogate":
            node.surrogates = self._surrogates(X, idx, wn, feature, child_of, n_children)
        missing = ~known
        fractions = None
        if missing.any():
            if self._missing == "c45":
                fractions = child_w / child_w.sum()
            else:
                rows = np.flatnonzero(missing)
                if node.surrogates:
                    child_of[rows] = node.apply_surrogates(X[idx[rows]])
                child_of[child_of < 0] = node.default_child
        node.children = []
        items = []
        for c in range(n_children):
            if fractions is not None:
                sel = (child_of == c) | missing
                cw = np.where(child_of == c, wn, wn * fractions[c])[sel]
            else:
                sel = child_of == c
                cw = wn[sel]
            cidx = idx[sel]
            child = self._new_node(y, cidx, cw, node.depth + 1)
            child.bounds = node.bounds
            node.children.append(child)
            items.append((child, cidx, cw))
        if (self._monotonic is not None and oblique is None and thresholds is not None
                and self._monotonic[feature] != 0):
            lo, hi = node.bounds if node.bounds is not None else (-np.inf, np.inf)
            vl, vr = (float(self._stats_value(c.counts, (lo, hi))) for c in node.children)
            mid = (vl + vr) / 2.0
            low, high = node.children if self._monotonic[feature] > 0 else node.children[::-1]
            low.bounds, high.bounds = (lo, mid), (mid, hi)
        return items

    def _surrogates(self, X, idx, wn, feature, child_of, n_children):
        """Surrogate splits that best mimic the primary split (CART)."""
        if self.max_surrogates == 0:
            return None
        found = []
        primary_known = child_of >= 0
        for f in range(X.shape[1]):
            if f == feature:
                continue
            col = X[idx, f]
            if self.categorical_features_[f]:
                rows = primary_known & (col >= 0)
                if rows.sum() < 2:
                    continue
                codes = col[rows].astype(np.intp)
                table = np.zeros((self._n_categories[f], n_children))
                np.add.at(table, (codes, child_of[rows]), wn[rows])
                total = table.sum()
                baseline = table.sum(axis=0).max() / total
                seen = table.sum(axis=1) > 0
                agreement = table.max(axis=1)[seen].sum() / total
                if agreement > baseline + 1e-12:
                    lut = np.where(seen, table.argmax(axis=1), -1).astype(np.intp)
                    found.append((agreement, f, None, False, lut))
                continue
            if n_children != 2:
                continue
            rows = primary_known & ~np.isnan(col)
            if rows.sum() < 2:
                continue
            order = np.argsort(col[rows], kind="mergesort")
            values = col[rows][order]
            target = child_of[rows][order]
            ww = wn[rows][order]
            right = np.cumsum(ww * (target == 1))
            left = np.cumsum(ww * (target == 0))
            total0, total1 = left[-1], right[-1]
            total = total0 + total1
            baseline = max(total0, total1) / total
            agree = (left[:-1] + total1 - right[:-1]) / total  # x <= s -> child 0
            flipped = (right[:-1] + total0 - left[:-1]) / total
            valid = values[:-1] < values[1:]
            if not valid.any():
                continue
            best = np.where(valid, np.maximum(agree, flipped), -np.inf)
            t = int(np.argmax(best))
            if best[t] > baseline + 1e-12:
                threshold = values[t] + (values[t + 1] - values[t]) / 2.0
                if threshold >= values[t + 1]:
                    threshold = values[t]
                found.append((float(best[t]), f, float(threshold), bool(flipped[t] > agree[t]),
                              None))
        found.sort(key=lambda s: (-s[0], s[1]))
        return [s[1:] for s in found[:self.max_surrogates]] or None

    # ------------------------------------------------------------------
    # Holdout errors (reduced error and cross-validated pruning)
    # ------------------------------------------------------------------

    def _node_errors(self, root, X, y, w, idx):
        """Error of every node on (X[idx], y[idx]) if the node were a leaf, keyed by node id."""
        result = {}
        stack = [(root, np.asarray(idx))]
        while stack:
            node, rows = stack.pop()
            result[id(node)] = self._leaf_error_on(node, y[rows], w[rows])
            if node.is_leaf or len(rows) == 0:
                continue
            child_of = node.route(X[rows])
            for c, child in enumerate(node.children):
                stack.append((child, rows[child_of == c]))
        return result

    def _tree_error(self, root, X, y, w, idx):
        errors = self._node_errors(root, X, y, w, idx)
        return sum(errors.get(id(node), 0.0) for node in iter_nodes(root) if node.is_leaf)

    # ------------------------------------------------------------------
    # Prediction (generic)
    # ------------------------------------------------------------------

    def _accumulate(self, X, out, leaf_output):
        """Add every row's leaf output (times its routing weight) into ``out``."""
        fractional = MISSING_VALUES.canonical(self.missing_values) == "c45"
        stack = [(self.tree_, np.arange(X.shape[0]), np.ones(X.shape[0]))]
        while stack:
            node, rows, weight = stack.pop()
            if node.is_leaf:
                out[rows] += weight.reshape((-1,) + (1,) * (out.ndim - 1)) * leaf_output(node,
                                                                                        X[rows])
                continue
            if fractional:
                child_of = node.branch(X[rows])
                missing = child_of < 0
                sizes = np.array([c.n_samples for c in node.children], dtype=float)
                fractions = sizes / sizes.sum()
                for c, child in enumerate(node.children):
                    sel = (child_of == c) | missing
                    if sel.any():
                        wt = np.where(missing, weight * fractions[c], weight)[sel]
                        stack.append((child, rows[sel], wt))
            else:
                child_of = node.route(X[rows])
                for c, child in enumerate(node.children):
                    sel = child_of == c
                    if sel.any():
                        stack.append((child, rows[sel], weight[sel]))
        return out

    def _leaf_rows(self, X, idx):
        """Training rows (by routing, missing values to the default branch) of every leaf."""
        result = {}
        stack = [(self.tree_, np.asarray(idx))]
        while stack:
            node, rows = stack.pop()
            if node.is_leaf:
                result[id(node)] = rows
                continue
            child_of = node.route(X[rows])
            for c, child in enumerate(node.children):
                stack.append((child, rows[child_of == c]))
        return result

    # ------------------------------------------------------------------
    # Inspection (the "white box")
    # ------------------------------------------------------------------

    def _importances(self):
        imp = np.zeros(self.n_features_in_)
        for node in iter_nodes(self.tree_):
            if node.is_leaf:
                continue
            gain = max(node.score, 0.0)
            if not getattr(self, "_absolute_gain", False):
                gain *= node.n_samples
            if node.oblique is not None:
                imp[node.oblique[0]] += gain * node.oblique[2]
            else:
                imp[node.feature] += gain
        total = imp.sum()
        return imp / total if total > 0 else imp

    def get_depth(self):
        """Depth of the fitted tree."""
        check_is_fitted(self)
        return max(node.depth for node in iter_nodes(self.tree_))

    def get_n_leaves(self):
        """Number of leaves of the fitted tree."""
        check_is_fitted(self)
        return sum(node.is_leaf for node in iter_nodes(self.tree_))

    def apply(self, X):
        """Index of the leaf each sample ends up in.

        Nodes are numbered in the order of :func:`~pywhibo.tree._pruning.iter_nodes`
        (root first). A missing value follows the surrogate splits or the
        default branch (the largest, or the learned one), also with ``missing_values="c45"``, so every
        sample reaches exactly one leaf. Gradient boosting uses it to set the
        value of each leaf (TreeBoost).
        """
        check_is_fitted(self)
        X, _ = self._validate_X(X, reset=False)
        number = {id(node): i for i, node in enumerate(iter_nodes(self.tree_))}
        out = np.empty(X.shape[0], dtype=np.intp)
        stack = [(self.tree_, np.arange(X.shape[0]))]
        while stack:
            node, rows = stack.pop()
            if node.is_leaf:
                out[rows] = number[id(node)]
                continue
            if len(rows) == 0:
                continue
            child_of = node.route(X[rows])
            for c, child in enumerate(node.children):
                stack.append((child, rows[child_of == c]))
        return out

    def weighted_average_tree_depth(self):
        """WATD of the paper: leaf depth averaged over training cases."""
        check_is_fitted(self)
        leaves = [n for n in iter_nodes(self.tree_) if n.is_leaf]
        cases = np.array([leaf.n_samples for leaf in leaves], dtype=float)
        depths = np.array([leaf.depth for leaf in leaves], dtype=float)
        return float((cases * depths).sum() / cases.sum())

    def _branch_labels(self, node, names, decimals):
        name = names[node.feature]
        if node.oblique is not None:
            features, coef, _ = node.oblique
            terms = []
            for k, (j, c) in enumerate(zip(features, coef)):
                sign = ("-" if c < 0 else "") if k == 0 else (" - " if c < 0 else " + ")
                terms.append(f"{sign}{abs(c):.{decimals}f}*{names[j]}")
            name = "".join(terms)
        if node.threshold is not None:
            thr = f"{node.threshold:.{decimals}f}"
            return [f"{name} <= {thr}", f"{name} >  {thr}"]
        if node.thresholds is not None:
            t = [f"{v:.{decimals}f}" for v in node.thresholds]
            labels = [f"{name} <= {t[0]}"]
            labels += [f"{t[i - 1]} < {name} <= {t[i]}" for i in range(1, len(t))]
            return labels + [f"{name} >  {t[-1]}"]
        cats = self.categories_[node.feature]
        return [f"{name} in {{{', '.join(str(cats[c]) for c in codes)}}}" for codes in node.groups]

    def export_text(self, feature_names=None, decimals=4):
        """Human-readable rules of the fitted tree."""
        check_is_fitted(self)
        if feature_names is None:
            names = getattr(self, "feature_names_in_", None)
            feature_names = (
                list(names) if names is not None
                else [f"feature_{j}" for j in range(self.n_features_in_)]
            )
        lines = []
        # Stack items: a ready text line, or a node to expand at an indentation level.
        stack = [(self.tree_, 0)]
        while stack:
            item, level = stack.pop()
            if isinstance(item, str):
                lines.append(item)
                continue
            node, indent = item, "|   " * level
            if node.is_leaf:
                lines.append(f"{indent}|--- {self._leaf_text(node, decimals)}")
                continue
            labels = self._branch_labels(node, feature_names, decimals)
            for child, label in reversed(list(zip(node.children, labels))):
                stack.append((child, level + 1))
                stack.append((f"{indent}|--- {label}", level))
        return "\n".join(lines)

    def __sklearn_tags__(self):
        tags = super().__sklearn_tags__()
        tags.input_tags.categorical = True
        tags.input_tags.allow_nan = MISSING_VALUES.canonical(self.missing_values) != "error"
        return tags


def _design_matrix(tree, X):
    """Numerical design matrix for leaf models: numbers (NaN -> training mean) + one-hot codes."""
    blocks = []
    for j in range(X.shape[1]):
        col = X[:, j]
        if tree.categorical_features_[j]:
            k = len(tree.categories_[j])
            onehot = np.zeros((len(col), k))
            valid = col >= 0
            onehot[np.flatnonzero(valid), col[valid].astype(np.intp)] = 1.0
            blocks.append(onehot)
        else:
            blocks.append(np.where(np.isnan(col), tree._design_means[j], col)[:, None])
    return np.hstack(blocks) if blocks else np.zeros((X.shape[0], 0))


class WhiBoTreeClassifier(ClassifierMixin, _BaseWhiBoTree):
    """White-box decision tree built from reusable components.

    The tree follows the generic decision tree (GDT) of the WhiBo framework
    (Delibasic, Jovanovic, Vukicevic, Suknovic & Obradovic, 2011). Each
    sub-problem of tree induction is a parameter that takes the name of a
    reusable component (or a callable implementing it), so classic
    algorithms and new combinations are one parameter change apart. See
    :func:`pywhibo.catalogue.catalogue` for every component and its source.

    Parameters
    ----------
    remove_insignificant : None, "chi2_anova" or SignificanceFilter, default=None
        Sub-problem *Remove insignificant attributes* (RIA). ``"chi2_anova"``
        keeps, at each node, only the attributes significantly associated with
        the class (chi-square for categorical, ANOVA F for numerical).
    ria_alpha : float, default=0.05
        Significance level for ``remove_insignificant="chi2_anova"``.
    attribute_selection : None, "significance", "ctree", "random" or callable, default=None
        Sub-problem *Select attribute*. ``None`` searches the best split over
        all attributes jointly. ``"significance"`` (QUEST/GUIDE) first picks the
        attribute most associated with the class, then its split point;
        ``"ctree"`` does the same with a Bonferroni-adjusted test and stops
        when no attribute is significant at ``selection_alpha``; ``"random"``
        searches a random subset of ``max_features`` attributes per node.
    selection_alpha : float, default=0.05
        Significance level of ``attribute_selection="ctree"`` and
        ``"permutation"`` (the node is not split when no attribute is
        significant).
    n_permutations : int, default=99
        Label permutations per attribute for ``attribute_selection="permutation"``.
    max_features : int, float, "sqrt", "log2" or None, default=None
        Number of attributes drawn per node by ``attribute_selection="random"``
        (None means "sqrt").
    numerical_split : str, callable or list, default="binary"
        Sub-problem *Create split (numerical)*: ``"binary"`` (all thresholds),
        ``"quantile"`` (thresholds at ``n_quantiles`` quantiles), ``"random"``
        (Extra-Trees), ``"multiway_mdl"`` (Fayyad-Irani intervals) or
        ``"chaid"`` (merged quantile bins), or a list of these.
    n_quantiles : int, default=32
        Candidate thresholds of the ``"quantile"`` numerical split.
    chaid_bins : int, default=10
        Initial bins of the ``"chaid"`` numerical split.
    oblique_split : None, "oc1", "cart_lc", "householder", "lda", "logistic", \
"random_projection" or callable, default=None
        Sub-problem *Create split (oblique)*. ``None`` makes only
        axis-parallel splits (``x_j <= t``). Otherwise the named component
        also looks for a hyperplane ``w . x <= t`` over the node's complete
        numerical features, and the oblique split is used where it scores
        higher than the best axis-parallel split: ``"oc1"`` (OC1),
        ``"cart_lc"`` (CART linear combinations), ``"householder"`` (HHCART),
        ``"lda"`` (Fisher's discriminant), ``"logistic"`` (logistic
        regression directions) or ``"random_projection"`` (sparse random
        combinations, as in Forest-RC/SPORF). Categorical features are not
        combined (one-hot encode them to include them).
    oblique_trials : int, default=5
        Random restarts of ``"oc1"``; ``"random_projection"`` draws
        ``oblique_trials * n_features`` directions.
    max_oblique_features : int, default=None
        Most features one oblique split may combine (None: no limit). Small
        values keep the tree readable.
    categorical_split : str, callable or list, default="binary"
        Sub-problem *Create split (categorical)*: ``"binary"`` (CART),
        ``"multiway"`` (ID3, C4.5), ``"significant"`` (CHAID), ``"all"`` (the
        union of the three), or a list of these.
    split_evaluation : str or callable, default="gini"
        Sub-problem *Evaluate split*, e.g. ``"information_gain"`` (ID3),
        ``"gain_ratio"`` (C4.5), ``"gini"`` (CART), ``"chi_square"`` (CHAID),
        ``"distance"`` (Mantaras), ``"hellinger"`` (HDDT), ``"ccp"`` (CCPDT),
        ``"twoing"``, ``"dkm"``, ``"g_statistic"``, ``"kolmogorov_smirnov"``,
        ``"misclassification"``, ``"tsallis"`` and ``"renyi"`` (entropy
        families of order ``entropy_order``), ``"grassberger"``
        (bias-corrected information gain), ``"asymmetric_entropy"``,
        ``"auc"`` (AUCsplit) or ``"bayes"`` (Buntine's Bayes factor). A
        callable receives ``(parent_counts, children_counts)`` with shapes
        ``(n_classes,)`` and ``(n_candidates, n_branches, n_classes)`` and
        returns one score per candidate (higher is better); keyword-only
        arguments named ``entropy_order`` or ``prior`` (the training class
        distribution) are filled in by the tree.
    entropy_order : float, default=2.0
        Order ``q`` of ``"tsallis"`` and ``alpha`` of ``"renyi"`` (1 gives
        Shannon entropy; ``"tsallis"`` at 2 is the Gini decrease).
    missing_values : {"error", "impute", "majority", "c45", "surrogate", "learned_direction"}, \
default="error"
        Sub-problem *Handle missing values* (NaN, or None in categorical
        columns): refuse them, impute the training mean/mode, send them to
        the largest branch, distribute them fractionally over all branches
        (C4.5), use surrogate splits (CART), or learn the best branch for
        them at every split (XGBoost).
    max_surrogates : int, default=5
        Surrogate splits kept per node for ``missing_values="surrogate"``.
    max_depth : int, default=None
        Stop criterion *maximal tree depth*.
    min_samples_split : int, default=2
        Stop criterion *minimal node size* (in cases).
    min_samples_leaf : int, default=1
        Stop criterion *minimal leaf size*: every branch of a split must
        receive at least this many cases.
    min_weight_leaf : float, default=0.0
        Stop criterion *minimal leaf weight*: every branch of a split must
        receive at least this total sample weight.
    min_gain : float, default=0.0
        Stop criterion *minimal gain*: a node is split only if the best split
        scores above this value (on the scale of ``split_evaluation``).
    stop_alpha : float, default=None
        Stop criterion *significance*: a split is made only if its branch x
        class table is significant (chi-square test) at this level.
    max_leaf_nodes : int, default=None
        Stop criterion *maximal number of leaves*; the tree is then grown
        best-first.
    max_purity : float, default=None
        Stop criterion *purity*: nodes whose majority class has at least this
        share of the (weighted) cases are not split.
    leaf_label : str or callable, default="majority"
        Sub-problem *Label leaf*: ``"majority"``, ``"laplace"``,
        ``"m_estimate"``, ``"naive_bayes"`` (NBTree) or ``"logistic"`` (LMT).
    leaf_m : float, default=2.0
        The ``m`` of ``leaf_label="m_estimate"``.
    pruning : str or callable, default=None
        Sub-problem *Prune tree*: ``None``, ``"pessimistic"`` (PEP),
        ``"error_based"`` (C4.5 EBP), ``"reduced_error"`` (REP, uses a hold-out
        set), ``"cost_complexity"`` (CART), ``"cv_cost_complexity"`` (CART with
        cross-validation and the 1-SE rule), ``"minimum_error"``,
        ``"critical_value"``, ``"critical_gain"``, ``"fisher"`` (CCPDT),
        ``"mdl"`` (minimum description length) or ``"optimal_size"`` (OPT).
    pruning_leaves : int, default=None
        Leaf budget of ``pruning="optimal_size"``: the best subtree with at
        most this many leaves. None chooses the size by cross-validation.
    pruning_confidence : float, default=0.25
        Confidence factor of error-based pruning.
    pruning_fraction : float, default=1/3
        Share of the training data held out for reduced error pruning.
    ccp_alpha : float, default=0.0
        Complexity parameter of cost-complexity pruning.
    pruning_folds : int, default=5
        Folds of ``pruning="cv_cost_complexity"``.
    pruning_alpha : float, default=0.05
        Significance level of ``pruning="fisher"``.
    critical_quantile : float, default=0.25
        Critical value of ``pruning="critical_value"``, as a quantile of the
        tree's split scores.
    critical_gain : float, default=0.0
        Critical value of ``pruning="critical_gain"``: splits scoring below it
        are collapsed bottom-up, unless a split below them is kept.
    chaid_alpha_merge : float, default=0.05
        Merge threshold of the ``"significant"`` categorical and ``"chaid"``
        numerical splits.
    chaid_alpha_split : float, default=0.05
        Re-split threshold of the ``"significant"`` categorical split.
    max_exhaustive_categories : int, default=10
        Up to this many categories the ``"binary"`` split tries every
        partition; above it, an ordering heuristic is used.
    class_weight : dict, "balanced" or None, default=None
        Weights of the classes, multiplied into ``sample_weight``.
    categorical_features : "auto", None, array-like of int, str or bool, default="auto"
        Which features are categorical. ``"auto"`` treats object, string,
        category and boolean columns of a pandas DataFrame as categorical and
        all columns of a NumPy array as numerical.
    engine : {"auto", "numpy", "numba"}, default="auto"
        Implementation of the binary numerical split search. ``"numba"`` uses a
        compiled, multi-threaded kernel (requires ``numba``, e.g.
        ``pip install pywhibo[fast]``) for the ID3/C4.5/CART/CHAID/Mantaras
        split evaluations; ``"auto"`` uses it when numba is installed. Both
        engines build the same trees.
    random_state : int, RandomState instance or None, default=None
        Controls the hold-out and folds of pruning and the random components.

    Attributes
    ----------
    classes_ : ndarray of shape (n_classes,)
    n_features_in_ : int
    feature_names_in_ : ndarray of shape (n_features_in_,)
        Defined only when ``X`` has string feature names.
    categorical_features_ : ndarray of bool of shape (n_features_in_,)
    categories_ : list
        Categories of each categorical feature (None for numerical ones).
    tree_ : TreeNode
        Root of the fitted tree.
    feature_importances_ : ndarray of shape (n_features_in_,)
        Sum over the splits on a feature of ``n_samples * score``, normalised.
    ccp_alpha_ : float
        Complexity chosen by ``pruning="cv_cost_complexity"``.

    Examples
    --------
    >>> from sklearn.datasets import load_iris
    >>> from pywhibo import WhiBoTreeClassifier
    >>> X, y = load_iris(return_X_y=True)
    >>> clf = WhiBoTreeClassifier(split_evaluation="distance", pruning="pessimistic")
    >>> clf.fit(X, y).score(X, y) > 0.9
    True
    """

    _is_classifier = True
    _is_classifier_tree = True

    #: Global parameters for :class:`~pywhibo.ComponentSearchCV`.
    _search_parameters = {
        "max_depth": [None, 5, 10],
        "min_samples_leaf": [1, 2, 5, 10],
    }

    def __init__(
        self,
        remove_insignificant=None,
        ria_alpha=0.05,
        attribute_selection=None,
        selection_alpha=0.05,
        max_features=None,
        numerical_split="binary",
        n_quantiles=32,
        chaid_bins=10,
        entropy_order=2.0,
        n_permutations=99,
        pruning_leaves=None,
        oblique_split=None,
        oblique_trials=5,
        max_oblique_features=None,
        categorical_split="binary",
        split_evaluation="gini",
        missing_values="error",
        max_surrogates=5,
        max_depth=None,
        min_samples_split=2,
        min_samples_leaf=1,
        min_weight_leaf=0.0,
        min_gain=0.0,
        stop_alpha=None,
        max_leaf_nodes=None,
        max_purity=None,
        leaf_label="majority",
        leaf_m=2.0,
        pruning=None,
        pruning_confidence=0.25,
        pruning_fraction=1 / 3,
        ccp_alpha=0.0,
        pruning_folds=5,
        pruning_alpha=0.05,
        critical_quantile=0.25,
        critical_gain=0.0,
        chaid_alpha_merge=0.05,
        chaid_alpha_split=0.05,
        max_exhaustive_categories=10,
        class_weight=None,
        categorical_features="auto",
        engine="auto",
        random_state=None,
    ):
        self.remove_insignificant = remove_insignificant
        self.ria_alpha = ria_alpha
        self.attribute_selection = attribute_selection
        self.selection_alpha = selection_alpha
        self.max_features = max_features
        self.numerical_split = numerical_split
        self.n_quantiles = n_quantiles
        self.chaid_bins = chaid_bins
        self.entropy_order = entropy_order
        self.n_permutations = n_permutations
        self.pruning_leaves = pruning_leaves
        self.oblique_split = oblique_split
        self.oblique_trials = oblique_trials
        self.max_oblique_features = max_oblique_features
        self.categorical_split = categorical_split
        self.split_evaluation = split_evaluation
        self.missing_values = missing_values
        self.max_surrogates = max_surrogates
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.min_samples_leaf = min_samples_leaf
        self.min_weight_leaf = min_weight_leaf
        self.min_gain = min_gain
        self.stop_alpha = stop_alpha
        self.max_leaf_nodes = max_leaf_nodes
        self.max_purity = max_purity
        self.leaf_label = leaf_label
        self.leaf_m = leaf_m
        self.pruning = pruning
        self.pruning_confidence = pruning_confidence
        self.pruning_fraction = pruning_fraction
        self.ccp_alpha = ccp_alpha
        self.pruning_folds = pruning_folds
        self.pruning_alpha = pruning_alpha
        self.critical_quantile = critical_quantile
        self.critical_gain = critical_gain
        self.chaid_alpha_merge = chaid_alpha_merge
        self.chaid_alpha_split = chaid_alpha_split
        self.max_exhaustive_categories = max_exhaustive_categories
        self.class_weight = class_weight
        self.categorical_features = categorical_features
        self.engine = engine
        self.random_state = random_state

    # ------------------------------------------------------------------
    # Construction helpers
    # ------------------------------------------------------------------

    @classmethod
    def from_preset(cls, name, **overrides):
        """Reconstruct a known algorithm, e.g. ``"id3"``, ``"c45"``, ``"cart"``, ``"chaid"``.

        Also ``"c45_missing"``, ``"cart_cv"``, ``"ctree"``, ``"quest"``,
        ``"hddt"``, ``"ccpdt"``, ``"extra_tree"``, ``"random_tree"``,
        ``"nbtree"`` and the oblique ``"cart_lc"``, ``"oc1"`` and ``"hhcart"``
        (see ``TREE_PRESETS``).
        """
        key = name.strip().lower().replace(".", "").replace("-", "_")
        if key not in TREE_PRESETS:
            key = key.replace("_", "")
        if key not in TREE_PRESETS:
            raise ValueError(f"Unknown preset {name!r}. Available: {sorted(TREE_PRESETS)}.")
        return cls(**{**TREE_PRESETS[key], **overrides})

    @classmethod
    def from_code(cls, code, **overrides):
        """Build an algorithm from the paper's notation ``RIA-CSC-ES-PT``.

        For example ``"!-B-G-!"`` is CART without pruning, ``"!-M-GR-P"`` is
        C4.5 with pessimistic pruning and ``"C-S-D-!"`` uses the significance
        filter, CHAID category grouping and the Mantaras distance.
        """
        parts = [p.strip().upper() for p in code.split("-")]
        if len(parts) != 4:
            raise ValueError(f"Code {code!r} must have four parts RIA-CSC-ES-PT, e.g. '!-B-G-!'.")
        try:
            params = dict(
                remove_insignificant=_CODE_RIA[parts[0]],
                categorical_split=_CODE_CSC[parts[1]],
                split_evaluation=_CODE_ES[parts[2]],
                pruning=_CODE_PT[parts[3]],
            )
        except KeyError as exc:
            raise ValueError(f"Unknown component code {exc.args[0]!r} in {code!r}.") from None
        return cls(**{**params, **overrides})

    # ------------------------------------------------------------------
    # Fitting
    # ------------------------------------------------------------------

    def _check_params(self):
        self._check_common_params()
        _check_int("max_exhaustive_categories", self.max_exhaustive_categories, 2)
        _check_int("chaid_bins", self.chaid_bins, 2)
        _check_fraction("pruning_confidence", self.pruning_confidence)
        _check_fraction("selection_alpha", self.selection_alpha)
        _check_fraction("pruning_alpha", self.pruning_alpha)
        _check_fraction("critical_quantile", self.critical_quantile, closed=True)
        _check_fraction("max_purity", self.max_purity, closed=True, allow_none=True)
        if not isinstance(self.leaf_m, numbers.Real) or self.leaf_m < 0:
            raise ValueError("leaf_m must be >= 0.")
        if not isinstance(self.entropy_order, numbers.Real) or self.entropy_order <= 0:
            raise ValueError("entropy_order must be > 0.")
        if self.engine not in ("auto", "numpy", "numba"):
            raise ValueError("engine must be 'auto', 'numpy' or 'numba'.")
        if self.engine == "numba" and not _numba.AVAILABLE:
            raise ImportError("engine='numba' requires numba: pip install numba")

    def _setup_components(self):
        self._criterion = SPLIT_EVALUATION.get(self.split_evaluation)
        self._numba_criterion = None
        if self.engine != "numpy" and _numba.AVAILABLE and isinstance(self.split_evaluation, str):
            self._numba_criterion = _numba.CRITERION_IDS.get(
                SPLIT_EVALUATION.canonical(self.split_evaluation)
            )
        self._num_splitters = resolve_numerical_split(self.numerical_split)
        self._cat_splitters = resolve_categorical_split(self.categorical_split)
        self._ria = resolve_attribute_filter(self.remove_insignificant, self.ria_alpha)
        self._selection = (None if self.attribute_selection is None
                           else ATTRIBUTE_SELECTION.get(self.attribute_selection))
        self._prune_fn = None if self.pruning is None else PRUNING.get(self.pruning)
        self._leaf_fn = LEAF_LABEL.get(self.leaf_label)
        self._oblique = None if self.oblique_split is None else OBLIQUE_SPLIT.get(self.oblique_split)

    def fit(self, X, y, sample_weight=None):
        """Grow, prune and label the tree on ``X`` and ``y``."""
        self._check_params()
        X, y = self._validate_X(X, y, reset=True)
        check_classification_targets(y)
        self.classes_, y_enc = np.unique(y, return_inverse=True)
        self._n_targets = len(self.classes_)
        class_w = None if self.class_weight is None else compute_sample_weight(self.class_weight, y)
        w = self._sample_weights(len(y_enc), sample_weight, class_w)
        return self._fit_tree(X, y_enc, w)

    def _stats(self, y, idx, wn):
        return np.bincount(y[idx], weights=wn, minlength=self._n_targets).astype(float)

    @staticmethod
    def _branch_weights(children):
        return children.sum(axis=-1)

    def _sample_stats(self, y, idx, wn):
        out = np.zeros((len(idx), self._n_targets))
        out[np.arange(len(idx)), y[idx]] = wn
        return out

    def _is_pure(self, node):
        counts = node.counts
        if np.count_nonzero(counts) <= 1:
            return True
        if self.max_purity is not None and counts.max() >= self.max_purity * counts.sum():
            return True
        return False

    def _split_pvalue(self, parent, children):
        return contingency_pvalue(children)

    def _leaf_error_on(self, node, y, w):
        if len(y) == 0:
            return 0.0
        return float(w.sum() - w[y == int(np.argmax(node.counts))].sum())

    def _label_leaves(self, X, y, w, idx):
        prior = self.tree_.counts / self.tree_.counts.sum()
        leaves = [node for node in iter_nodes(self.tree_) if node.is_leaf]
        for leaf in leaves:
            leaf.value = np.asarray(self._leaf_fn(leaf.counts, prior=prior, m=self.leaf_m), float)
        if not getattr(self._leaf_fn, "fits_model", False):
            return
        self._design_means = np.array([
            0.0 if self.categorical_features_[j] or np.isnan(X[idx, j]).all()
            else float(np.nanmean(X[idx, j])) for j in range(X.shape[1])
        ])
        rows_of = self._leaf_rows(X, idx)
        for leaf in leaves:
            rows = rows_of.get(id(leaf), np.zeros(0, dtype=np.intp))
            classes, class_n = np.unique(y[rows], return_counts=True)
            if (len(rows) < self._leaf_fn.min_samples or len(classes) < 2
                    or class_n.min() < getattr(self._leaf_fn, "min_class_samples", 1)):
                continue
            model = self._leaf_fn.make_model()
            try:
                model.fit(_design_matrix(self, X[rows]), y[rows])
            except Exception:  # pragma: no cover - fall back to the class distribution
                continue
            leaf.model = (model, np.asarray(model.classes_, dtype=np.intp))

    def _leaf_output(self, node, X):
        if node.model is not None:
            model, cols = node.model
            out = np.zeros((X.shape[0], self._n_out))
            out[:, cols] = model.predict_proba(_design_matrix(self, X))
            return out
        return node.value

    @property
    def _n_out(self):
        return len(self.classes_)

    # ------------------------------------------------------------------
    # Prediction
    # ------------------------------------------------------------------

    def predict_proba(self, X):
        """Class probabilities of each sample's leaf (fractionally combined for C4.5 missing)."""
        check_is_fitted(self)
        X, _ = self._validate_X(X, reset=False)
        proba = self._accumulate(X, np.zeros((X.shape[0], len(self.classes_))), self._leaf_output)
        total = proba.sum(axis=1, keepdims=True)
        return np.divide(proba, total, out=np.full_like(proba, 1.0 / proba.shape[1]),
                         where=total > 0)

    def predict(self, X):
        """Most probable class of each sample."""
        proba = self.predict_proba(X)
        return self.classes_[np.argmax(proba, axis=1)]

    def _leaf_text(self, node, decimals):
        if node.model is not None:
            return f"model: {self.leaf_label}  [{', '.join(f'{c:g}' for c in node.counts)}]"
        value = node.value if node.value is not None else node.counts
        cls = self.classes_[int(np.argmax(value))]
        return f"class: {cls}  [{', '.join(f'{c:g}' for c in node.counts)}]"


class WhiBoTreeRegressor(RegressorMixin, _BaseWhiBoTree):
    """White-box regression tree built from reusable components.

    The same generic tree as :class:`WhiBoTreeClassifier`, with the nodes
    described by ``(w, w y, w y^2)`` instead of class counts.

    Parameters
    ----------
    criterion : {"squared_error", "friedman_mse", "poisson", "anova_f", "newton_gain"} or \
callable, default="squared_error"
        Sub-problem *Evaluate split*. A callable receives ``(parent_stats,
        children_stats)`` with shapes ``(3,)`` and ``(n_candidates,
        n_branches, 3)`` holding ``(w, w y, w y^2)``. ``"newton_gain"`` is
        XGBoost's gain for trees fitted with weights ``h`` and targets
        ``-g / h`` (gradient boosting); it is an absolute loss reduction, so
        ``min_gain`` and ``critical_gain`` act as XGBoost's ``gamma``.
    attribute_selection : None, "random", "guide", "permutation" or callable, default=None
        Sub-problem *Select attribute*: ``"random"`` (random subspace),
        ``"guide"`` (GUIDE's curvature tests on residual signs) or
        ``"permutation"`` (permutation test of the best split, with a stop).
    selection_alpha : float, default=0.05
        Significance level of ``attribute_selection="permutation"``.
    n_permutations : int, default=99
        Label permutations per attribute for ``attribute_selection="permutation"``.
    max_features : int, float, "sqrt", "log2" or None, default=None
        Attributes drawn per node by ``attribute_selection="random"``.
    numerical_split : {"binary", "quantile", "random"} or list, default="binary"
        Sub-problem *Create split (numerical)*.
    n_quantiles : int, default=32
        Candidate thresholds of the ``"quantile"`` numerical split.
    oblique_split : None, "oc1", "cart_lc", "linear", "random_projection" or callable, \
default=None
        Sub-problem *Create split (oblique)*, as in :class:`WhiBoTreeClassifier`;
        ``"linear"`` uses the direction of a least-squares fit at the node.
    oblique_trials : int, default=5
        Random restarts of ``"oc1"``; ``"random_projection"`` draws
        ``oblique_trials * n_features`` directions.
    max_oblique_features : int, default=None
        Most features one oblique split may combine (None: no limit).
    categorical_split : {"binary", "multiway"} or list, default="binary"
        Sub-problem *Create split (categorical)*. ``"binary"`` orders the
        categories by their mean target (exact for squared error).
    missing_values : {"error", "impute", "majority", "c45", "surrogate", "learned_direction"}, \
default="error"
        Sub-problem *Handle missing values*; ``"learned_direction"`` learns
        the branch of the missing values at every split, as XGBoost does.
    max_surrogates : int, default=5
        Surrogate splits kept per node for ``missing_values="surrogate"``.
    max_depth, min_samples_split, min_samples_leaf, min_weight_leaf, min_gain, max_leaf_nodes
        Stop criteria, as in :class:`WhiBoTreeClassifier`. With weights ``h``,
        ``min_weight_leaf`` is XGBoost's ``min_child_weight``.
    stop_alpha : float, default=None
        Stop criterion: split only if the ANOVA F test of the branches is
        significant at this level.
    leaf_prediction : {"mean", "median", "newton"} or callable, default="mean"
        Sub-problem *Label leaf*. A callable receives ``(y, sample_weight)``
        of the leaf's training cases. ``"newton"`` is the regularized Newton
        step ``T(sum w y) / (sum w + reg_lambda)``.
    reg_lambda : float, default=0.0
        L2 regularization of ``criterion="newton_gain"`` and
        ``leaf_prediction="newton"`` (XGBoost's ``lambda``).
    reg_alpha : float, default=0.0
        L1 regularization of the same components (XGBoost's ``alpha``).
    pruning : {None, "reduced_error", "cost_complexity", "cv_cost_complexity", \
"optimal_size", "critical_gain"}, default=None
        Sub-problem *Prune tree*, with squared error as the error measure.
        ``"critical_gain"`` collapses, bottom-up, splits scoring below
        ``critical_gain`` (XGBoost's ``gamma`` with exact splits).
    pruning_leaves : int, default=None
        Leaf budget of ``pruning="optimal_size"`` (None: cross-validation).
    pruning_fraction, ccp_alpha, pruning_folds, critical_gain
        Parameters of the pruning components.
    monotonic_cst : array-like of int of shape (n_features,), default=None
        Monotonic constraint of every feature: 1 increasing, -1 decreasing,
        0 none (XGBoost's ``monotone_constraints``, scikit-learn's
        ``monotonic_cst``). Splits whose children values violate a constraint
        are skipped, and children inherit bounds at the mid-point of their
        values, so the prediction is monotonic. Needs numerical features,
        ``numerical_split`` ``"binary"`` or ``"binned"`` and
        ``leaf_prediction`` ``"mean"`` or ``"newton"``.
    oblivious : bool, default=False
        Grow an oblivious (symmetric) tree, CatBoost's structure: every level
        uses one split, the one with the largest total gain over the level's
        nodes; missing values go left. Needs ``max_depth``;
        ``min_samples_leaf``, ``min_weight_leaf`` and ``max_leaf_nodes`` do
        not apply.
    categorical_features : "auto", None, array-like of int, str or bool, default="auto"
    engine : {"auto", "numpy", "numba"}, default="auto"
        Implementation of the binary numerical split search. ``"numba"`` uses a
        compiled, multi-threaded kernel (requires ``numba``, e.g.
        ``pip install pywhibo[fast]``) for ``squared_error``, ``friedman_mse``
        and ``newton_gain``; ``"auto"`` uses it when numba is installed. Both
        engines build the same trees.
    random_state : int, RandomState instance or None, default=None

    Examples
    --------
    >>> from sklearn.datasets import load_diabetes
    >>> from pywhibo import WhiBoTreeRegressor
    >>> X, y = load_diabetes(return_X_y=True)
    >>> reg = WhiBoTreeRegressor(max_depth=3).fit(X, y)
    >>> reg.get_depth()
    3
    """

    _whibo_family = "tree_regression"
    _is_classifier_tree = False

    _search_parameters = {
        "max_depth": [None, 3, 5, 10],
        "min_samples_leaf": [1, 5, 10, 20],
    }

    def __init__(
        self,
        criterion="squared_error",
        attribute_selection=None,
        selection_alpha=0.05,
        n_permutations=99,
        max_features=None,
        numerical_split="binary",
        n_quantiles=32,
        oblique_split=None,
        oblique_trials=5,
        max_oblique_features=None,
        categorical_split="binary",
        missing_values="error",
        max_surrogates=5,
        max_depth=None,
        min_samples_split=2,
        min_samples_leaf=1,
        min_weight_leaf=0.0,
        min_gain=0.0,
        stop_alpha=None,
        max_leaf_nodes=None,
        leaf_prediction="mean",
        reg_lambda=0.0,
        reg_alpha=0.0,
        pruning=None,
        pruning_fraction=1 / 3,
        ccp_alpha=0.0,
        pruning_folds=5,
        pruning_leaves=None,
        critical_gain=0.0,
        monotonic_cst=None,
        oblivious=False,
        categorical_features="auto",
        engine="auto",
        random_state=None,
    ):
        self.criterion = criterion
        self.attribute_selection = attribute_selection
        self.selection_alpha = selection_alpha
        self.n_permutations = n_permutations
        self.max_features = max_features
        self.numerical_split = numerical_split
        self.n_quantiles = n_quantiles
        self.oblique_split = oblique_split
        self.oblique_trials = oblique_trials
        self.max_oblique_features = max_oblique_features
        self.categorical_split = categorical_split
        self.missing_values = missing_values
        self.max_surrogates = max_surrogates
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.min_samples_leaf = min_samples_leaf
        self.min_weight_leaf = min_weight_leaf
        self.min_gain = min_gain
        self.stop_alpha = stop_alpha
        self.max_leaf_nodes = max_leaf_nodes
        self.leaf_prediction = leaf_prediction
        self.reg_lambda = reg_lambda
        self.reg_alpha = reg_alpha
        self.pruning = pruning
        self.pruning_fraction = pruning_fraction
        self.ccp_alpha = ccp_alpha
        self.pruning_folds = pruning_folds
        self.pruning_leaves = pruning_leaves
        self.critical_gain = critical_gain
        self.monotonic_cst = monotonic_cst
        self.oblivious = oblivious
        self.categorical_features = categorical_features
        self.engine = engine
        self.random_state = random_state

    def _setup_components(self):
        from ._regression import (
            ATTRIBUTE_SELECTION_REG,
            CATEGORICAL_SPLIT_REG,
            CRITERION,
            LEAF_PREDICTION,
            NUMERICAL_SPLIT_REG,
            PRUNING_REG,
        )

        self._criterion = CRITERION.get(self.criterion)
        self._numba_criterion = None
        if self.engine != "numpy" and _numba.AVAILABLE and isinstance(self.criterion, str):
            self._numba_criterion = _numba.REGRESSION_CRITERION_IDS.get(
                CRITERION.canonical(self.criterion))
        specs = self.numerical_split if isinstance(self.numerical_split, (list, tuple)) else [
            self.numerical_split]
        self._num_splitters = []
        for spec in specs:
            if callable(spec):
                self._num_splitters.append((None, spec))
            else:
                name = NUMERICAL_SPLIT_REG.canonical(spec)
                self._num_splitters.append((name, NUMERICAL_SPLIT_REG.get(name)))
        specs = self.categorical_split if isinstance(self.categorical_split, (list, tuple)) else [
            self.categorical_split]
        self._cat_splitters = [CATEGORICAL_SPLIT_REG.get(s) for s in specs]
        self._ria = None
        self._selection = (None if self.attribute_selection is None
                           else ATTRIBUTE_SELECTION_REG.get(self.attribute_selection))
        self._prune_fn = None if self.pruning is None else PRUNING_REG.get(self.pruning)
        self._leaf_fn = LEAF_PREDICTION.get(self.leaf_prediction)
        from ._oblique import OBLIQUE_SPLIT_REG

        self._oblique = (None if self.oblique_split is None
                         else OBLIQUE_SPLIT_REG.get(self.oblique_split))

    def fit(self, X, y, sample_weight=None):
        """Grow, prune and label the regression tree on ``X`` and ``y``."""
        self._check_common_params()
        if self.engine not in ("auto", "numpy", "numba"):
            raise ValueError("engine must be 'auto', 'numpy' or 'numba'.")
        if self.engine == "numba" and not _numba.AVAILABLE:
            raise ImportError("engine='numba' requires numba: pip install numba")
        if self.oblivious:
            if self.max_depth is None:
                raise ValueError("oblivious trees need max_depth.")
            if self.max_leaf_nodes is not None:
                raise ValueError("oblivious trees grow level by level; leave max_leaf_nodes=None.")
            if self.oblique_split is not None:
                raise ValueError("oblivious trees use axis-parallel splits only.")
        for name in ("reg_lambda", "reg_alpha"):
            value = getattr(self, name)
            if not isinstance(value, numbers.Real) or not value >= 0 or not np.isfinite(value):
                raise ValueError(f"{name} must be a finite number >= 0.")
        X, y = self._validate_X(X, y, reset=True)
        y = np.asarray(y, dtype=np.float64)
        if y.ndim != 1:
            y = y.ravel()
        if isinstance(self.criterion, str) and self.criterion in ("poisson", "poisson_deviance"):
            if (y < 0).any() or y.sum() <= 0:
                raise ValueError("criterion='poisson' needs non-negative y with a positive sum.")
        self._n_targets = 0
        w = self._sample_weights(len(y), sample_weight)
        return self._fit_tree(X, y, w)

    def _stats(self, y, idx, wn):
        yi = y[idx]
        return np.array([wn.sum(), (wn * yi).sum(), (wn * yi * yi).sum()])

    def _sample_stats(self, y, idx, wn):
        yi = y[idx]
        return np.column_stack([wn, wn * yi, wn * yi * yi])

    @staticmethod
    def _branch_weights(children):
        return children[..., 0]

    def _is_pure(self, node):
        w, s1, s2 = node.counts
        return w <= 0 or node.error <= 1e-12 * max(s2, 1e-300)

    def _split_pvalue(self, parent, children):
        from ._regression import anova_f

        return float(10.0 ** (-np.asarray(anova_f(parent, children[None]))[0]))

    def _leaf_error_on(self, node, y, w):
        if len(y) == 0:
            return 0.0
        mean = node.counts[1] / node.counts[0] if node.counts[0] > 0 else 0.0
        return float((w * (y - mean) ** 2).sum())

    def _label_leaves(self, X, y, w, idx):
        from ._regression import LEAF_PREDICTION

        leaves = [node for node in iter_nodes(self.tree_) if node.is_leaf]
        uses_mean = (isinstance(self.leaf_prediction, str)
                     and LEAF_PREDICTION.canonical(self.leaf_prediction) == "mean")
        rows_of = None if uses_mean else self._leaf_rows(X, idx)
        for leaf in leaves:
            if uses_mean:
                leaf.value = float(leaf.counts[1] / leaf.counts[0]) if leaf.counts[0] > 0 else 0.0
            else:
                rows = rows_of.get(id(leaf), np.zeros(0, dtype=np.intp))
                leaf.value = float(self._leaf_fn(y[rows], w[rows])) if len(rows) else float(
                    leaf.counts[1] / max(leaf.counts[0], 1e-300))
        if self.oblivious:
            # An empty leaf of a symmetric tree takes the value of its nearest non-empty ancestor.
            stack = [(self.tree_, 0.0)]
            while stack:
                node, inherited = stack.pop()
                own = (float(self._stats_value(node.counts)) if node.counts[0] > 0
                       else inherited)
                if node.is_leaf:
                    if node.counts[0] <= 0:
                        node.value = own
                else:
                    stack.extend((child, own) for child in node.children)
        for leaf in leaves:
            if leaf.bounds is not None:
                leaf.value = float(np.clip(leaf.value, *leaf.bounds))

    def predict(self, X):
        """Predicted value of each sample (fractionally combined for C4.5 missing)."""
        check_is_fitted(self)
        X, _ = self._validate_X(X, reset=False)
        return self._accumulate(X, np.zeros(X.shape[0]), lambda node, rows: node.value)

    def _leaf_text(self, node, decimals):
        return f"value: {node.value:.{decimals}f}  [n={node.n_samples:g}]"
