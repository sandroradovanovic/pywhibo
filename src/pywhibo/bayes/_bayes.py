"""Component-based Bayesian network classifiers as a scikit-learn estimator."""

from __future__ import annotations

import numbers

import numpy as np
from scipy.special import logsumexp
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.utils.multiclass import check_classification_targets
from sklearn.utils.validation import _check_sample_weight, check_is_fitted, validate_data

from ._components import (
    DISCRETIZATION,
    PARAMETER_ESTIMATION,
    STRUCTURE,
    ContinuousDensity,
    Structure,
    StructureContext,
    laplace,
)

BAYES_PRESETS = {
    "naive_bayes": dict(structure="naive_bayes", discretization="mdl",
                        parameter_estimation="laplace"),
    "selective_nb": dict(structure="selective_nb", discretization="mdl",
                         parameter_estimation="laplace"),
    "tan": dict(structure="tan", discretization="mdl", parameter_estimation="backoff"),
    "kdb1": dict(structure="kdb", kdb_k=1, discretization="mdl", parameter_estimation="laplace"),
    "kdb2": dict(structure="kdb", kdb_k=2, discretization="mdl", parameter_estimation="laplace"),
    "aode": dict(structure="aode", discretization="mdl", parameter_estimation="laplace"),
}

_LOG_FLOOR = 1e-300


def bayes_component_grid():
    """Parameter grid over the discretization, structure and estimation components."""
    return {
        "discretization": ["mdl", "equal_width", "equal_frequency", "gaussian", "kde"],
        "structure": ["naive_bayes", "selective_nb", "tan", "fan", "kdb", "aode"],
        "parameter_estimation": ["laplace", "mle", "dirichlet", "m_estimate", "backoff"],
    }


def _is_missing(value):
    return value is None or (isinstance(value, float) and value != value)


def _log(p):
    return np.log(np.maximum(p, _LOG_FLOOR))


class WhiBoBayesClassifier(ClassifierMixin, BaseEstimator):
    """Bayesian network classifier assembled from reusable components.

    The class is a parent of every attribute; the components decide how
    numerical attributes are handled, which attribute-to-attribute
    dependencies are added, and how the conditional probability tables are
    estimated. Naive Bayes, selective naive Bayes, TAN, FAN, KDB and AODE are
    single parameter changes apart.

    Parameters
    ----------
    structure : str or callable, default="naive_bayes"
        Sub-problem *Learn structure*: ``"naive_bayes"``, ``"selective_nb"``,
        ``"tan"``, ``"fan"``, ``"kdb"`` or ``"aode"``.
    discretization : str, default="mdl"
        Sub-problem *Discretize numerical attributes*: ``"mdl"``
        (Fayyad-Irani), ``"equal_width"``, ``"equal_frequency"``, or keep
        them numerical with a class-conditional ``"gaussian"`` or ``"kde"``
        density. Numerical attributes kept as densities depend on the class
        only: structure components add dependencies among discrete
        (categorical or discretized) attributes only.
    parameter_estimation : str or callable, default="laplace"
        Sub-problem *Estimate parameters* of the conditional probability
        tables: ``"laplace"``, ``"mle"``, ``"dirichlet"``, ``"m_estimate"`` or
        ``"backoff"``. The class prior is always the (weighted) relative
        frequency.
    n_bins : int, default=10
        Number of intervals of ``"equal_width"`` and ``"equal_frequency"``.
    kdb_k : int, default=2
        Maximal number of attribute parents of ``"kdb"``.
    fan_alpha : float, default=0.05
        Significance level of the dependency test of ``"fan"``.
    aode_min_frequency : int, default=1
        ``"aode"`` uses a super-parent only when its value occurs at least
        this often (weighted) in the training data.
    alpha : float, default=1.0
        Pseudo-count of ``"dirichlet"``.
    m : float, default=1.0
        Weight of the prior of ``"m_estimate"``.
    n0 : float, default=5.0
        Smoothing strength of ``"backoff"``.
    var_smoothing : float, default=1e-9
        Added to Gaussian variances, as a fraction of the largest variance of
        the numerical attributes (as in :class:`sklearn.naive_bayes.GaussianNB`).
    categorical_features : "auto", None, array-like of int, str or bool, default="auto"
        Which features are categorical. ``"auto"`` treats object, string,
        category and boolean columns of a pandas DataFrame as categorical.

    Missing values (NaN or None) are allowed: they are left out when
    counting, and a missing attribute is marginalised out at prediction (its
    factor is dropped). When an attribute is known but one of its attribute
    parents is missing, ``P(x | c)`` is used instead of ``P(x | c, parents)``,
    which approximates exact marginalisation.

    Attributes
    ----------
    classes_ : ndarray of shape (n_classes,)
    class_log_prior_ : ndarray of shape (n_classes,)
    categorical_features_ : ndarray of bool of shape (n_features_in_,)
    categories_ : list
        Categories of each categorical feature (None for numerical ones).
    cut_points_ : list
        Cut points of each discretized feature (None otherwise).
    structure_ : dict
        For every feature name, the list of its attribute parents (the class
        is always a parent too), or None if the feature is not used. For
        ``"aode"``, every feature maps to the list ``["<super-parent>"]``.
    edges_ : list of (str, str, float)
        Attribute-to-attribute edges ``(parent, child, weight)``.
    super_parents_ : list of int
        Super-parents of ``"aode"`` (empty otherwise).

    Examples
    --------
    >>> from sklearn.datasets import load_iris
    >>> from pywhibo.bayes import WhiBoBayesClassifier
    >>> X, y = load_iris(return_X_y=True)
    >>> clf = WhiBoBayesClassifier(structure="tan").fit(X, y)
    >>> clf.score(X, y) > 0.9
    True
    """

    _whibo_family = "bayes"

    def __init__(
        self,
        structure="naive_bayes",
        discretization="mdl",
        parameter_estimation="laplace",
        n_bins=10,
        kdb_k=2,
        fan_alpha=0.05,
        aode_min_frequency=1,
        alpha=1.0,
        m=1.0,
        n0=5.0,
        var_smoothing=1e-9,
        categorical_features="auto",
    ):
        self.structure = structure
        self.discretization = discretization
        self.parameter_estimation = parameter_estimation
        self.n_bins = n_bins
        self.kdb_k = kdb_k
        self.fan_alpha = fan_alpha
        self.aode_min_frequency = aode_min_frequency
        self.alpha = alpha
        self.m = m
        self.n0 = n0
        self.var_smoothing = var_smoothing
        self.categorical_features = categorical_features

    @classmethod
    def from_preset(cls, name, **overrides):
        """Classic classifier: ``naive_bayes``, ``selective_nb``, ``tan``, ``kdb1``, ``kdb2``, ``aode``."""
        key = name.strip().lower().replace("-", "_")
        if key not in BAYES_PRESETS:
            raise ValueError(f"Unknown preset {name!r}. Available: {sorted(BAYES_PRESETS)}.")
        return cls(**{**BAYES_PRESETS[key], **overrides})

    # ------------------------------------------------------------------
    # Input handling
    # ------------------------------------------------------------------

    def _check_params(self):
        if not isinstance(self.n_bins, numbers.Integral) or self.n_bins < 2:
            raise ValueError(f"n_bins must be an integer >= 2, got {self.n_bins!r}.")
        if not isinstance(self.kdb_k, numbers.Integral) or self.kdb_k < 0:
            raise ValueError(f"kdb_k must be an integer >= 0, got {self.kdb_k!r}.")
        if not 0.0 < self.fan_alpha < 1.0:
            raise ValueError("fan_alpha must be in (0, 1).")
        for name in ("aode_min_frequency", "alpha", "m", "n0", "var_smoothing"):
            if getattr(self, name) < 0:
                raise ValueError(f"{name} must be >= 0.")
        discretizer = DISCRETIZATION.get(self.discretization)
        if not isinstance(discretizer, ContinuousDensity) and not callable(discretizer):
            raise ValueError(f"Invalid discretization {self.discretization!r}.")
        return discretizer, STRUCTURE.get(self.structure), PARAMETER_ESTIMATION.get(
            self.parameter_estimation)

    def _resolve_categorical(self, X, n_features):
        spec = self.categorical_features
        if isinstance(spec, str):
            if spec != "auto":
                raise ValueError("categorical_features must be 'auto', None, or a list/mask.")
            dtypes = getattr(X, "dtypes", None)
            if dtypes is None or not hasattr(X, "columns"):
                return np.zeros(n_features, dtype=bool)
            return np.array([getattr(dt, "kind", "O") in "OSUb" for dt in dtypes], dtype=bool)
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
        names = getattr(self, "feature_names_in_", None)
        for item in spec.ravel():
            if isinstance(item, str):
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

    def _validate(self, X, y=None, reset=True):
        if reset:
            spec = self.categorical_features
            any_cat = (
                spec is not None and not isinstance(spec, str)
            ) or (spec == "auto" and getattr(X, "dtypes", None) is not None and any(
                getattr(dt, "kind", "O") in "OSUb" for dt in X.dtypes))
        else:
            any_cat = bool(self.categorical_features_.any())
        kwargs = (dict(dtype=None, ensure_all_finite=False) if any_cat
                  else dict(dtype=np.float64, ensure_all_finite="allow-nan"))
        if reset:
            X_val, y = validate_data(self, X, y, reset=True, **kwargs)
            self.categorical_features_ = self._resolve_categorical(X, X_val.shape[1])
        else:
            X_val = validate_data(self, X, reset=False, **kwargs)
        if not any_cat:
            if reset:
                self.categories_ = [None] * X_val.shape[1]
            return X_val, y
        X_obj = np.asarray(X_val, dtype=object)
        n, d = X_obj.shape
        out = np.empty((n, d), dtype=np.float64)
        if reset:
            self.categories_ = [None] * d
            self._category_maps = [None] * d
        for j in range(d):
            col = X_obj[:, j]
            if self.categorical_features_[j]:
                if reset:
                    values = list(dict.fromkeys(v for v in col.tolist() if not _is_missing(v)))
                    try:
                        values = sorted(values)
                    except TypeError:
                        values = sorted(values, key=str)
                    self.categories_[j] = np.array(values, dtype=object)
                    self._category_maps[j] = {v: i for i, v in enumerate(values)}
                mapping = self._category_maps[j]
                out[:, j] = [-1 if _is_missing(v) else mapping.get(v, -1) for v in col.tolist()]
            else:
                try:
                    out[:, j] = np.array([np.nan if _is_missing(v) else v for v in col.tolist()],
                                         dtype=np.float64)
                except (TypeError, ValueError) as exc:
                    raise ValueError(
                        f"Feature {j} is not numerical; declare it in categorical_features. ({exc})"
                    ) from None
                if np.isinf(out[:, j]).any():
                    raise ValueError(f"Input X contains infinity in feature {j}.")
        return out, y

    def _discrete_codes(self, X):
        """Discrete codes of every discrete feature (-1 = missing or unseen value)."""
        n, d = X.shape
        D = np.full((n, d), -1, dtype=np.intp)
        for j in range(d):
            if self.categorical_features_[j]:
                col = X[:, j]
                ok = (col >= 0) & (col < self._cards[j])
                D[ok, j] = col[ok].astype(np.intp)
            elif self.cut_points_[j] is not None:
                col = X[:, j]
                ok = ~np.isnan(col)
                D[ok, j] = np.searchsorted(self.cut_points_[j], col[ok], side="right")
        return D

    # ------------------------------------------------------------------
    # Fitting
    # ------------------------------------------------------------------

    def fit(self, X, y, sample_weight=None):
        """Discretize, learn the structure and estimate the probability tables."""
        discretizer, structure_fn, estimator = self._check_params()
        X, y = self._validate(X, y, reset=True)
        check_classification_targets(y)
        w = _check_sample_weight(sample_weight, X, dtype=np.float64)
        self.classes_, y = np.unique(y, return_inverse=True)
        K = len(self.classes_)
        n, d = X.shape

        # Discretization.
        self.cut_points_ = [None] * d
        self._density = np.zeros(d, dtype=bool)
        for j in range(d):
            if self.categorical_features_[j]:
                continue
            if isinstance(discretizer, ContinuousDensity):
                self._density[j] = True
                continue
            col = X[:, j]
            ok = ~np.isnan(col) & (w > 0)
            self.cut_points_[j] = np.asarray(
                discretizer(col[ok], y[ok], w[ok], K, n_bins=self.n_bins), dtype=float
            )
        is_discrete = ~self._density
        self._cards = np.array(
            [len(self.categories_[j]) if self.categorical_features_[j]
             else (len(self.cut_points_[j]) + 1 if is_discrete[j] else 0) for j in range(d)],
            dtype=np.intp,
        )
        D = self._discrete_codes(X)
        Xc = np.where(self._density[None, :], X, np.nan)

        # Structure.
        options = dict(kdb_k=self.kdb_k, fan_alpha=self.fan_alpha,
                       aode_min_frequency=self.aode_min_frequency)
        ctx = StructureContext(D=D, X=Xc, is_discrete=is_discrete, cards=self._cards, y=y, w=w,
                               n_classes=K, options=options)
        structure = structure_fn(ctx)
        if not isinstance(structure, Structure):
            structure = Structure(parents=list(structure))
        if len(structure.parents) != d:
            raise ValueError("The structure component must give the parents of every feature.")
        for j, parents in enumerate(structure.parents):
            if parents and (self._density[j] or any(self._density[p] for p in parents)):
                raise ValueError(
                    "Numerical attributes modelled by a density can depend on the class only; "
                    f"feature {j} has attribute parents {parents}."
                )
            if parents and j in parents:
                raise ValueError(f"Feature {j} cannot be its own parent.")
        self._parents = [None if p is None else tuple(int(v) for v in p)
                         for p in structure.parents]
        self._aode = bool(structure.aode)

        # Parameters.
        class_weight = np.bincount(y, weights=w, minlength=K)
        with np.errstate(divide="ignore"):
            self.class_log_prior_ = np.log(class_weight / class_weight.sum())
        self._est_kwargs = dict(alpha=self.alpha, m=self.m, n0=self.n0)
        self._estimator = estimator
        self._class_only = [None] * d
        self._tables = [None] * d
        self._backoff = [None] * d
        for j in range(d):
            if is_discrete[j]:
                self._class_only[j] = self._fit_table(D, y, w, K, j, ())
                parents = self._parents[j]
                if parents:
                    self._tables[j] = self._fit_table(D, y, w, K, j, parents)
        self._fit_densities(X, y, w, K)

        self.super_parents_ = []
        if self._aode:
            self._spode = {}
            for p in np.flatnonzero(is_discrete):
                x = D[:, p]
                ok = x >= 0
                joint = np.zeros((1, 1, K * self._cards[p]))
                np.add.at(joint, (0, 0, y[ok] * self._cards[p] + x[ok]), w[ok])
                value_freq = np.bincount(x[ok], weights=w[ok], minlength=self._cards[p])
                children = {
                    j: self._fit_table(D, y, w, K, j, (p,))
                    for j in np.flatnonzero(is_discrete) if j != p
                }
                log_joint = self._estimate(joint, None, None)[0, 0].reshape(K, self._cards[p])
                self._spode[int(p)] = (log_joint, value_freq, children)
                self.super_parents_.append(int(p))

        self._set_inspection(structure)
        del self._estimator
        return self

    def _estimate(self, counts, marginal, class_conditional):
        probs = self._estimator(counts, marginal=marginal, class_conditional=class_conditional,
                                **self._est_kwargs)
        return _log(np.asarray(probs, dtype=float))

    def _fit_table(self, D, y, w, K, j, parents):
        """Log conditional table of shape (n_classes, n_configurations, r_j)."""
        r = self._cards[j]
        x = D[:, j]
        ok = x >= 0
        config = np.zeros(len(x), dtype=np.intp)
        n_config = 1
        for p in parents:
            ok &= D[:, p] >= 0
            config = config * self._cards[p] + D[:, p]
            n_config *= self._cards[p]
        counts = np.zeros((K, max(n_config, 1), r))
        np.add.at(counts, (y[ok], config[ok], x[ok]), w[ok])
        known = x >= 0
        class_counts = np.zeros((K, r))
        np.add.at(class_counts, (y[known], x[known]), w[known])
        marginal = laplace(class_counts.sum(axis=0)[None, None, :])[0, 0]
        class_conditional = laplace(class_counts[:, None, :])[:, 0, :]
        return self._estimate(counts, marginal, class_conditional)

    def _fit_densities(self, X, y, w, K):
        d = X.shape[1]
        self._gauss = {}
        self._kde = {}
        dens = np.flatnonzero(self._density)
        if len(dens) == 0:
            return
        kind = DISCRETIZATION.get(self.discretization).kind
        with np.errstate(invalid="ignore"):
            spread = np.nanvar(X[:, dens], axis=0)
        spread = spread[np.isfinite(spread)]
        epsilon = self.var_smoothing * (spread.max() if len(spread) else 0.0)
        for j in dens:
            col = X[:, j]
            ok = ~np.isnan(col)
            means = np.zeros(K)
            variances = np.ones(K)
            if (ok & (w > 0)).any():
                overall_mu = np.average(col[ok], weights=w[ok]) if w[ok].sum() > 0 else 0.0
            else:
                overall_mu = 0.0
            points = []
            for c in range(K):
                sel = ok & (y == c)
                wc = w[sel]
                if wc.sum() > 0:
                    mu = np.average(col[sel], weights=wc)
                    var = np.average((col[sel] - mu) ** 2, weights=wc)
                else:
                    mu, var = overall_mu, 0.0
                var += epsilon
                if not var > 0:
                    var = 1e-9
                means[c], variances[c] = mu, var
                keep = sel & (w > 0)
                points.append((col[keep], w[keep]))
            self._gauss[int(j)] = (means, variances)
            if kind == "kde":
                kernels = []
                for c, (pts, pw) in enumerate(points):
                    if len(pts) == 0:
                        kernels.append(None)
                        continue
                    n_eff = max(pw.sum(), 1.0)  # frequency weights
                    std = np.sqrt(max(variances[c] - epsilon, 0.0))
                    h = 1.06 * std * n_eff ** (-0.2)
                    if not h > 0:
                        h = 1e-3 * (1.0 + abs(means[c]))
                    kernels.append((pts, np.log(pw / pw.sum()), h))
                self._kde[int(j)] = kernels

    def _set_inspection(self, structure):
        names = getattr(self, "feature_names_in_", None)
        names = list(names) if names is not None else [f"x{j}" for j in range(self.n_features_in_)]
        self._names = names
        if self._aode:
            self.structure_ = {names[j]: ["<super-parent>"] for j in range(len(names))}
        else:
            self.structure_ = {
                names[j]: (None if p is None else [names[i] for i in p])
                for j, p in enumerate(self._parents)
            }
        self.edges_ = [(names[i], names[j], float(s)) for i, j, s in structure.edges]

    # ------------------------------------------------------------------
    # Prediction
    # ------------------------------------------------------------------

    def _discrete_term(self, D, j, table):
        """log P(x_j | c, parents) of every row, shape (n, n_classes); 0 where x_j is missing."""
        n = D.shape[0]
        K = len(self.classes_)
        out = np.zeros((n, K))
        x = D[:, j]
        known = x >= 0
        parents = () if table is None else table[0]
        if not parents:
            out[known] = self._class_only[j][:, 0, x[known]].T
            return out
        logs = table[1]
        config = np.zeros(n, dtype=np.intp)
        full = known.copy()
        for p in parents:
            full &= D[:, p] >= 0
            config = config * self._cards[p] + np.maximum(D[:, p], 0)
        out[full] = logs[:, config[full], x[full]].T
        partial = known & ~full
        out[partial] = self._class_only[j][:, 0, x[partial]].T
        return out

    def _density_term(self, X, j):
        n = X.shape[0]
        K = len(self.classes_)
        out = np.zeros((n, K))
        col = X[:, j]
        ok = ~np.isnan(col)
        if not ok.any():
            return out
        x = col[ok][:, None]
        if int(j) in self._kde:
            for c, kernel in enumerate(self._kde[int(j)]):
                if kernel is None:
                    mu, var = self._gauss[int(j)][0][c], self._gauss[int(j)][1][c]
                    out[ok, c] = -0.5 * np.log(2 * np.pi * var) - 0.5 * (x[:, 0] - mu) ** 2 / var
                    continue
                pts, log_w, h = kernel
                vals = np.empty(len(x))
                for start in range(0, len(x), 512):
                    z = (x[start:start + 512] - pts[None, :]) / h
                    vals[start:start + 512] = logsumexp(log_w[None, :] - 0.5 * z * z, axis=1)
                out[ok, c] = vals - np.log(h * np.sqrt(2 * np.pi))
            return out
        means, variances = self._gauss[int(j)]
        out[ok] = -0.5 * np.log(2 * np.pi * variances)[None, :] - 0.5 * (
            (x - means[None, :]) ** 2 / variances[None, :]
        )
        return out

    def _joint_log_likelihood(self, X):
        D = self._discrete_codes(X)
        n, d = X.shape
        density_terms = {j: self._density_term(X, j) for j in np.flatnonzero(self._density)}
        if not self._aode:
            jll = np.tile(self.class_log_prior_, (n, 1))
            for j in range(d):
                if self._parents[j] is None:
                    continue
                if self._density[j]:
                    jll += density_terms[j]
                elif self._parents[j]:
                    jll += self._discrete_term(D, j, (self._parents[j], self._tables[j]))
                else:
                    jll += self._discrete_term(D, j, None)
            return jll
        terms, eligible = [], []
        density_sum = sum(density_terms.values()) if density_terms else 0.0
        for p in self.super_parents_:
            log_joint, value_freq, children = self._spode[p]
            x = D[:, p]
            ok = x >= 0
            ok[ok] = value_freq[x[ok]] >= max(self.aode_min_frequency, 1e-12)
            term = np.full((n, len(self.classes_)), -np.inf)
            t = log_joint[:, np.maximum(x, 0)].T + density_sum
            for j, table in children.items():
                t = t + self._discrete_term(D, j, ((p,), table))
            term[ok] = t[ok]
            terms.append(term)
            eligible.append(ok)
        # Rows without an eligible super-parent fall back to naive Bayes.
        jll = np.tile(self.class_log_prior_, (n, 1)) + density_sum
        for j in range(d):
            if not self._density[j]:
                jll += self._discrete_term(D, j, None)
        if not terms:
            return jll
        stacked = np.stack(terms)
        any_ok = np.any(np.stack(eligible), axis=0)
        with np.errstate(invalid="ignore"):
            jll[any_ok] = logsumexp(stacked[:, any_ok], axis=0)
        return jll

    def predict_log_proba(self, X):
        """Log class probabilities."""
        check_is_fitted(self)
        X, _ = self._validate(X, reset=False)
        jll = self._joint_log_likelihood(X)
        bad = ~np.isfinite(jll).any(axis=1)
        jll[bad] = 0.0
        return jll - logsumexp(jll, axis=1, keepdims=True)

    def predict_proba(self, X):
        """Class probabilities."""
        return np.exp(self.predict_log_proba(X))

    def predict(self, X):
        """Most probable class."""
        log_proba = self.predict_log_proba(X)
        return self.classes_[np.argmax(log_proba, axis=1)]

    # ------------------------------------------------------------------
    # Inspection
    # ------------------------------------------------------------------

    def export_text(self, decimals=3):
        """The network structure and a summary of every attribute's model."""
        check_is_fitted(self)
        names = self._names
        lines = [f"Bayesian network classifier: class -> every attribute "
                 f"({len(self.classes_)} classes)"]
        if self._aode:
            lines.append("AODE super-parents: " + ", ".join(names[p] for p in self.super_parents_))
        if self.edges_:
            lines.append("Attribute dependencies:")
            lines += [f"  {a} -> {b}  (weight {s:.{decimals}f})" for a, b, s in self.edges_]
        lines.append("Attributes:")
        for j, name in enumerate(names):
            parents = self._parents[j]
            if parents is None and not self._aode:
                lines.append(f"  {name}: not used")
                continue
            given = ["class"] + ([names[p] for p in parents] if parents else [])
            if self._density[j]:
                kind = "kernel density" if j in self._kde else "Gaussian"
                means, variances = self._gauss[int(j)]
                stats_txt = "; ".join(
                    f"{cls}: mean {mu:.{decimals}g}, sd {np.sqrt(v):.{decimals}g}"
                    for cls, mu, v in zip(self.classes_, means, variances)
                )
                lines.append(f"  {name} | {', '.join(given)}: {kind} ({stats_txt})")
                continue
            if self.categorical_features_[j]:
                values = ", ".join(str(v) for v in self.categories_[j])
                kind = f"categorical {{{values}}}"
            else:
                cuts = ", ".join(f"{c:.{decimals}g}" for c in self.cut_points_[j])
                kind = f"{self._cards[j]} intervals" + (f" (cuts {cuts})" if cuts else "")
            table = self._tables[j] if parents else self._class_only[j]
            lines.append(f"  {name} | {', '.join(given)}: {kind}; table "
                         f"{table.shape[0]} x {table.shape[1]} x {table.shape[2]}")
        return "\n".join(lines)

    def __sklearn_tags__(self):
        tags = super().__sklearn_tags__()
        tags.input_tags.allow_nan = True
        tags.input_tags.categorical = True
        return tags
