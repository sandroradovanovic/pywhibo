"""Building blocks of Bayesian optimization over component-based algorithms.

Used by :class:`~pywhibo.search.BayesianComponentSearchCV`. An algorithm is a
chromosome: one ``(allele index, parameter value indices)`` pair per gene of
the search space. This module encodes chromosomes as numeric vectors, fits a
probabilistic regression model of the fitness on them (random forest as in
SMAC, Hutter et al. 2011, or a Gaussian process), computes acquisition values
and lists the one-gene neighbours of a chromosome for local search.

References
----------
Hutter F., Hoos H. H., Leyton-Brown K. (2011). Sequential model-based
optimization for general algorithm configuration. LION 5, LNCS 6683:507-523.

Jones D. R., Schonlau M., Welch W. J. (1998). Efficient global optimization of
expensive black-box functions. Journal of Global Optimization 13:455-492.
"""

from __future__ import annotations

import numbers
import warnings

import numpy as np
from scipy.stats import norm
from sklearn.base import clone
from sklearn.exceptions import ConvergenceWarning

__all__ = ["ChromosomeEncoder", "FitnessModel", "acquisition", "neighbours"]

#: Value of the column of a conditional parameter whose component is not selected.
INACTIVE = -1.0


def _is_number(value):
    return isinstance(value, numbers.Real) and not isinstance(value, bool)


class ChromosomeEncoder:
    """Numeric encoding of chromosomes for a regression model.

    * a component gene becomes one indicator column per allele (none for a
      gene with one allele);
    * a parameter gene with numeric values becomes one ordinal column (the
      value's rank scaled to [0, 1]); with other values, indicator columns;
    * every conditional parameter (per gene and allele) with more than one
      value becomes one ordinal column, :data:`INACTIVE` when its component
      is not selected.
    """

    def __init__(self, genes):
        self.genes = genes
        columns = []
        for gi, gene in enumerate(genes):
            n = len(gene.alleles)
            ordinal = gene.kind == "parameter" and all(_is_number(a) for a in gene.alleles)
            if ordinal and n > 1:
                columns.append(("ordinal", gi, None, None, n))
            elif not ordinal and n > 1:
                columns.extend(("allele", gi, a, None, n) for a in range(n))
            for a in range(n):
                for j, p in enumerate(gene.parameter_names(a)):
                    m = len(gene.conditional[a][p])
                    if m > 1:
                        columns.append(("parameter", gi, a, j, m))
        self.columns = columns
        # an all-constant encoding (one-point space) still needs a column
        self.n_columns = max(1, len(columns))

    def transform(self, chromosomes):
        out = np.zeros((len(chromosomes), self.n_columns))
        for r, chrom in enumerate(chromosomes):
            for c, (kind, gi, a, j, n) in enumerate(self.columns):
                allele, values = chrom[gi]
                if kind == "ordinal":
                    out[r, c] = allele / (n - 1)
                elif kind == "allele":
                    out[r, c] = float(allele == a)
                elif allele == a and values is not None and j < len(values):
                    out[r, c] = values[j] / (n - 1)
                else:
                    out[r, c] = INACTIVE
        return out


def _default_model(name, random_state):
    if name == "random_forest":
        from sklearn.ensemble import RandomForestRegressor

        # Settings of SMAC's random forest (more trees, as fitting is cheap).
        return RandomForestRegressor(n_estimators=50, max_features=5 / 6, min_samples_split=3,
                                     min_samples_leaf=3, bootstrap=True,
                                     random_state=random_state)
    if name == "extra_trees":
        from sklearn.ensemble import ExtraTreesRegressor

        return ExtraTreesRegressor(n_estimators=50, min_samples_split=3, min_samples_leaf=2,
                                   bootstrap=True, random_state=random_state)
    if name == "gaussian_process":
        from sklearn.gaussian_process import GaussianProcessRegressor
        from sklearn.gaussian_process.kernels import ConstantKernel, Matern, WhiteKernel

        kernel = (ConstantKernel(1.0, (1e-3, 1e3)) * Matern(1.0, (1e-3, 1e3), nu=2.5)
                  + WhiteKernel(0.1, (1e-6, 1.0)))
        return GaussianProcessRegressor(kernel, normalize_y=False, n_restarts_optimizer=2,
                                        random_state=random_state)
    raise ValueError(f"Unknown model {name!r}; use 'random_forest', 'extra_trees', "
                     "'gaussian_process' or a regressor.")


class FitnessModel:
    """Probabilistic regression model of the fitness: mean and standard deviation.

    ``model`` is a name (``"random_forest"``, ``"extra_trees"``,
    ``"gaussian_process"``) or a scikit-learn regressor. The standard
    deviation is the spread of the trees' predictions for tree ensembles
    (``estimators_``), or ``predict(X, return_std=True)`` otherwise.

    Scores are standardized before fitting; non-finite scores (failed
    algorithms) are set to the lowest finite score.
    """

    def __init__(self, model="random_forest", random_state=None):
        self.model = model
        self.random_state = random_state

    def fit(self, X, y):
        y = np.asarray(y, dtype=float)
        finite = np.isfinite(y)
        if not finite.any():
            raise ValueError("No finite fitness value to fit the model on.")
        y = np.where(finite, y, y[finite].min())
        self.mean_ = y.mean()
        self.scale_ = y.std() or 1.0
        z = (y - self.mean_) / self.scale_
        if isinstance(self.model, str):
            self.estimator_ = _default_model(self.model, self.random_state)
        else:
            self.estimator_ = clone(self.model)
        with warnings.catch_warnings():  # e.g. GP hyper-parameters at a bound
            warnings.simplefilter("ignore", ConvergenceWarning)
            self.estimator_.fit(X, z)
        self.best_ = z.max()
        return self

    def predict(self, X):
        """Standardized mean and standard deviation of the fitness at ``X``."""
        est = self.estimator_
        trees = getattr(est, "estimators_", None)
        if trees is not None and len(np.ravel(trees)) > 1:
            pred = np.stack([t.predict(X) for t in np.ravel(trees)])
            mu, sigma = pred.mean(axis=0), pred.std(axis=0)
        else:
            try:
                mu, sigma = est.predict(X, return_std=True)
            except TypeError:
                mu, sigma = est.predict(X), np.zeros(len(X))
        return np.asarray(mu, dtype=float), np.maximum(np.asarray(sigma, dtype=float), 1e-9)


def acquisition(mu, sigma, best, kind="ei", xi=0.01, kappa=1.96):
    """Acquisition values (higher is better) for maximizing the fitness.

    ``mu``, ``sigma`` and ``best`` are on the standardized scale of
    :class:`FitnessModel`. ``"ei"`` expected improvement over ``best + xi``,
    ``"pi"`` probability of improvement, ``"ucb"`` upper confidence bound
    ``mu + kappa * sigma``.
    """
    if kind == "ucb":
        return mu + kappa * sigma
    improvement = mu - best - xi
    z = improvement / sigma
    if kind == "pi":
        return norm.cdf(z)
    if kind == "ei":
        return improvement * norm.cdf(z) + sigma * norm.pdf(z)
    raise ValueError(f"Unknown acquisition {kind!r}; use 'ei', 'pi' or 'ucb'.")


def neighbours(chromosome, genes, rng):
    """Chromosomes that differ from ``chromosome`` in one gene.

    Per gene: every other allele (its own parameters drawn at random) and,
    for the current allele, every other value of one of its parameters.
    """
    out = []
    for gi, gene in enumerate(genes):
        a, values = chromosome[gi]
        values = tuple(values or ())
        for b in range(len(gene.alleles)):
            if b == a:
                continue
            new = tuple(int(rng.integers(len(gene.conditional[b][p])))
                        for p in gene.parameter_names(b))
            out.append(chromosome[:gi] + ((b, new),) + chromosome[gi + 1:])
        for j, p in enumerate(gene.parameter_names(a)):
            if j >= len(values):
                continue
            for v in range(len(gene.conditional[a][p])):
                if v != values[j]:
                    changed = values[:j] + (v,) + values[j + 1:]
                    out.append(chromosome[:gi] + ((a, changed),) + chromosome[gi + 1:])
    return out
