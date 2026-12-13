"""Label leaf (LL) reusable components.

A leaf component turns the training cases that reach a leaf into class
probabilities. Count-based components are callables::

    proba = component(counts, prior=..., m=...)

``counts`` are the (weighted) class counts of the leaf, ``prior`` the class
distribution at the root. Model-based components (:class:`LeafModel`) fit a
classifier on the leaf's cases (functional trees such as NBTree or LMT); a
leaf that is too small or pure falls back to the class distribution.
"""

from __future__ import annotations

import numpy as np

from .._registry import Registry


def majority_leaf(counts, **_):
    """Relative class frequencies of the leaf (prediction: majority class)."""
    counts = np.asarray(counts, dtype=float)
    total = counts.sum()
    return counts / total if total > 0 else np.full(len(counts), 1.0 / len(counts))


def laplace_leaf(counts, **_):
    """Laplace-corrected frequencies ``(c_k + 1) / (n + K)``."""
    counts = np.asarray(counts, dtype=float)
    return (counts + 1.0) / (counts.sum() + len(counts))


def m_estimate_leaf(counts, prior=None, m=2.0, **_):
    """m-estimate ``(c_k + m p_k) / (n + m)`` with the root class distribution as prior."""
    counts = np.asarray(counts, dtype=float)
    if prior is None:
        prior = np.full(len(counts), 1.0 / len(counts))
    return (counts + m * np.asarray(prior)) / (counts.sum() + m)


class LeafModel:
    """A leaf component that fits a classifier on the cases reaching the leaf.

    Parameters
    ----------
    factory : callable
        Returns a fresh, unfitted scikit-learn classifier.
    min_samples : int
        Smallest leaf (in cases) that gets a model; others keep the class
        distribution.
    min_class_samples : int
        Every class of the leaf needs at least this many cases; otherwise
        the leaf keeps the class distribution (a model of one or two cases of
        a class is degenerate).
    """

    fits_model = True

    def __init__(self, factory, min_samples=10, min_class_samples=5, name="model"):
        self.factory = factory
        self.min_samples = min_samples
        self.min_class_samples = min_class_samples
        self.__name__ = name

    def __call__(self, counts, **kwargs):
        return majority_leaf(counts)

    def make_model(self):
        return self.factory()

    def __repr__(self):
        return f"LeafModel({self.__name__})"


def _naive_bayes():
    from sklearn.naive_bayes import GaussianNB

    return GaussianNB()


def _logistic():
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    return make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))


naive_bayes_leaf = LeafModel(_naive_bayes, name="naive_bayes")
logistic_leaf = LeafModel(_logistic, name="logistic")

LEAF_LABEL = Registry("label leaf", family="tree", parameter="leaf_label")
LEAF_LABEL.add(
    "majority", majority_leaf, ("frequency", "mle"),
    description="Class frequencies of the leaf; predicts the majority class.",
    source="ID3 / C4.5 / CART", reference="Quinlan (1986), Machine Learning 1:81-106.",
)
LEAF_LABEL.add(
    "laplace", laplace_leaf, ("laplace_correction",),
    description="Laplace-corrected class frequencies (better calibrated probabilities).",
    source="Probability estimation trees",
    reference="Provost & Domingos (2003), Machine Learning 52:199-215.",
)
LEAF_LABEL.add(
    "m_estimate", m_estimate_leaf, ("m",),
    description="m-estimate of the class probabilities shrunk towards the root distribution.",
    source="m-estimate", reference="Cestnik (1990), ECAI, pp. 147-149.",
    search={"leaf_m": [1.0, 2.0, 10.0]},
)
LEAF_LABEL.add(
    "naive_bayes", naive_bayes_leaf, ("nb", "nbtree"),
    description="A naive Bayes classifier fitted on the leaf's cases.",
    source="NBTree", reference="Kohavi (1996), KDD, pp. 202-207.",
)
LEAF_LABEL.add(
    "logistic", logistic_leaf, ("lmt", "logistic_regression"),
    description="A logistic regression fitted on the leaf's cases (functional tree).",
    source="LMT", reference="Landwehr, Hall & Frank (2005), Machine Learning 59:161-205.",
)
