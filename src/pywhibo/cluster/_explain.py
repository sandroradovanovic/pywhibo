"""Explainable clusters: threshold trees that explain a clustering.

A partition is explained by a decision tree whose internal nodes test one
feature against a threshold and whose leaves are clusters. Every cluster is
then a union of axis-parallel boxes, described by short rules on the original
features. Methods (sub-problem *Explain clusters*, ``method``):

* ``"imm"``: Iterative Mistake Minimization (Dasgupta et al., 2020): a tree
  with exactly one leaf per cluster, every split chosen to separate the
  representatives while misplacing the fewest objects;
* ``"exkmc"``: IMM, then greedily split leaves while that most reduces the
  k-means cost with the original representatives, up to ``max_leaves``
  (Frost, Moshkovitz & Rashtchian, 2020);
* ``"surrogate"``: any classification tree fitted to the cluster labels,
  by default a :class:`~pywhibo.WhiBoTreeClassifier` with ``max_leaf_nodes``.
"""

from __future__ import annotations

import numbers

import numpy as np
from sklearn.base import BaseEstimator, ClusterMixin, clone
from sklearn.utils.validation import check_is_fitted, validate_data

from .._registry import Registry


class _Node:
    __slots__ = ("cluster", "feature", "idx", "left", "n_samples", "right", "threshold")

    def __init__(self, idx, cluster=-1):
        self.feature = -1
        self.threshold = np.nan
        self.left = None
        self.right = None
        self.cluster = cluster
        self.idx = idx
        self.n_samples = 0

    @property
    def is_leaf(self):
        return self.left is None


def _best_imm_split(X, centers, own):
    """Feature and threshold that separate the centers with the fewest mistakes.

    ``own`` holds the center coordinates of every object's own cluster. Mistakes
    at threshold t: #{x <= t} + #{c <= t} - 2 #{max(x, c) <= t}.
    """
    best = (np.inf, -1, np.nan)
    for j in range(X.shape[1]):
        a, b = X[:, j], own[:, j]
        lo, hi = centers[:, j].min(), centers[:, j].max()
        if not lo < hi:
            continue
        values = np.unique(np.r_[a, b, centers[:, j]])
        cand = values[(values >= lo) & (values < hi)]
        if not cand.size:
            continue
        sa, sb, sm = np.sort(a), np.sort(b), np.sort(np.maximum(a, b))
        mistakes = (np.searchsorted(sa, cand, side="right")
                    + np.searchsorted(sb, cand, side="right")
                    - 2 * np.searchsorted(sm, cand, side="right"))
        t = int(np.argmin(mistakes))
        if mistakes[t] < best[0]:
            following = values[np.searchsorted(values, cand[t], side="right")]
            best = (int(mistakes[t]), j, 0.5 * (cand[t] + following))
    return best


def build_imm(X, labels, centers):
    """IMM threshold tree; returns the root and the number of mistakes during the build."""
    own = centers[labels]
    root = _Node(np.arange(len(X)))
    total = 0

    def grow(node, points, ids):
        nonlocal total
        if len(ids) == 1:
            node.cluster = int(ids[0])
            return
        mistakes, j, thr = _best_imm_split(X[points], centers[ids], own[points])
        if j < 0:  # identical centers: no split separates them
            node.cluster = int(ids[0])
            return
        total += mistakes
        node.feature, node.threshold = j, thr
        go_left = X[points, j] <= thr
        center_left = own[points, j] <= thr
        kept = go_left == center_left
        left_ids = ids[centers[ids, j] <= thr]
        right_ids = ids[centers[ids, j] > thr]
        node.left = _Node(None)
        node.right = _Node(None)
        grow(node.left, points[kept & go_left], left_ids)
        grow(node.right, points[kept & ~go_left], right_ids)

    grow(root, np.arange(len(X)), np.arange(len(centers)))
    return root, total


def _leaves(node):
    stack, out = [node], []
    while stack:
        x = stack.pop()
        if x.is_leaf:
            out.append(x)
        else:
            stack.extend((x.right, x.left))
    return out


def _count(node, X):
    """Store the number of rows of ``X`` reaching each node in ``n_samples``."""

    def descend(n, rows):
        n.n_samples = len(rows)
        if n.is_leaf:
            return
        left = X[rows, n.feature] <= n.threshold
        descend(n.left, rows[left])
        descend(n.right, rows[~left])

    descend(node, np.arange(len(X)))


def _route(node, X):
    """Leaf index of every row of ``X``, and the leaves."""
    leaves = _leaves(node)
    position = {id(leaf): i for i, leaf in enumerate(leaves)}
    out = np.empty(len(X), dtype=np.intp)

    def descend(n, rows):
        if n.is_leaf:
            out[rows] = position[id(n)]
            return
        left = X[rows, n.feature] <= n.threshold
        descend(n.left, rows[left])
        descend(n.right, rows[~left])

    descend(node, np.arange(len(X)))
    return out, leaves


def _best_leaf_split(P, centers):
    """Best split of the objects ``P`` of a leaf by surrogate cost with fixed centers."""
    cost = ((P[:, None, :] - centers[None, :, :]) ** 2).sum(axis=2)  # (m, k)
    current = cost.sum(axis=0).min()
    best = (0.0, -1, np.nan, -1, -1)
    for j in range(P.shape[1]):
        order = np.argsort(P[:, j], kind="mergesort")
        v = P[order, j]
        prefix = np.cumsum(cost[order], axis=0)  # cost of the first t+1 objects
        total = prefix[-1]
        valid = np.flatnonzero(v[:-1] < v[1:])  # split after position t
        if not valid.size:
            continue
        left = prefix[valid]
        right = total[None, :] - left
        new = left.min(axis=1) + right.min(axis=1)
        t = int(np.argmin(new))
        gain = current - new[t]
        if gain > best[0] + 1e-12 * max(abs(current), 1.0):
            pos = valid[t]
            best = (gain, j, 0.5 * (v[pos] + v[pos + 1]), int(np.argmin(left[t])),
                    int(np.argmin(right[t])))
    return best


def expand_exkmc(root, X, centers, max_leaves):
    """ExKMC: greedily split the leaf whose split most reduces the surrogate cost."""
    while len(_leaves(root)) < max_leaves:
        assign, leaves = _route(root, X)
        best = None
        for i, leaf in enumerate(leaves):
            P = X[assign == i]
            if len(P) < 2:
                continue
            gain, j, thr, cl, cr = _best_leaf_split(P, centers)
            if j >= 0 and (best is None or gain > best[0]):
                best = (gain, leaf, j, thr, cl, cr)
        if best is None:
            break
        _, leaf, j, thr, cl, cr = best
        leaf.feature, leaf.threshold = j, thr
        leaf.left, leaf.right = _Node(None, cl), _Node(None, cr)
        leaf.cluster = -1
    return root


METHOD = Registry("explain clusters", family="explanation", parameter="method")
METHOD.add("imm", "imm", ("iterative_mistake_minimization",),
           description="A threshold tree with one leaf per cluster: each split separates the "
                       "cluster means of its node and misplaces the fewest objects. The cost is "
                       "at most O(k^2) times the k-means cost (k-medians: O(k)).",
           source="IMM",
           reference="Dasgupta, Frost, Moshkovitz & Rashtchian (2020), Explainable k-means and "
                     "k-medians clustering, ICML, PMLR 119:7055-7065.")
METHOD.add("exkmc", "exkmc", ("expanding",),
           description="IMM, then up to max_leaves leaves: each step splits the leaf whose split "
                       "most reduces the k-means cost with the original cluster means; several "
                       "leaves may explain one cluster.",
           source="ExKMC",
           reference="Frost, Moshkovitz & Rashtchian (2020), ExKMC: expanding explainable "
                     "k-means clustering, arXiv:2006.02399.",
           search={"max_leaves": [None, 2.0, 3.0]})
METHOD.add("surrogate", "surrogate", ("classifier", "tree"),
           description="A classification tree fitted to the cluster labels (surrogate): by "
                       "default WhiBoTreeClassifier(max_leaf_nodes=max_leaves), or any "
                       "classifier with export_text.",
           source="Surrogate tree",
           reference="Molnar (2022), Interpretable Machine Learning, 2nd ed., section 8.6 "
                     "(global surrogate models).")


class WhiBoClusterExplainer(ClusterMixin, BaseEstimator):
    """Explain a clustering by a tree of threshold rules.

    Parameters
    ----------
    clusterer : clusterer, default=None
        The clustering to explain; None means ``WhiBoClustering(n_clusters=3)``
        (k-means). Fitted on ``X`` by ``fit`` unless ``prefit``.
    method : {"imm", "exkmc", "surrogate"}, default="imm"
        Sub-problem *Explain clusters*.
    max_leaves : int or float, default=None
        Leaves of ``"exkmc"`` and ``"surrogate"``: an int, or a multiple of the
        number of clusters; None means one leaf per cluster.
    surrogate : classifier, default=None
        Tree of ``method="surrogate"``; None means ``WhiBoTreeClassifier``
        with ``max_leaf_nodes``.
    prefit : bool, default=False
        Use the fitted ``clusterer`` as it is; the reference labels of ``X``
        are then ``clusterer.predict(X)``.
    random_state : int, RandomState instance or None, default=None
        Set as the clusterer's ``random_state`` when it has one (and this is
        not None).

    Attributes
    ----------
    labels_ : ndarray of shape (n_samples,)
        Clusters of the tree.
    reference_labels_ : ndarray of shape (n_samples,)
        Clusters of the explained clustering (-1 objects are not explained).
    cluster_means_ : ndarray of shape (n_clusters_, n_features)
        Means of the reference clusters.
    n_clusters_, n_leaves_ : int
    agreement_ : float
        Share of the (non-noise) objects the tree puts in their reference cluster.
    price_ : float
        k-means cost of the tree's partition divided by that of the reference
        partition (each with its own means): the price of explainability.
    clusterer_ : clusterer
    n_features_in_ : int

    Examples
    --------
    >>> from sklearn.datasets import make_blobs
    >>> from pywhibo import WhiBoClusterExplainer
    >>> X, _ = make_blobs(n_samples=300, centers=[[0, 0], [8, 0], [4, 7]], random_state=0)
    >>> explainer = WhiBoClusterExplainer(method="imm", random_state=0).fit(X)
    >>> explainer.n_leaves_, explainer.agreement_
    (3, 1.0)
    """

    _whibo_family = "explanation"

    def __init__(self, clusterer=None, method="imm", max_leaves=None, surrogate=None,
                 prefit=False, random_state=None):
        self.clusterer = clusterer
        self.method = method
        self.max_leaves = max_leaves
        self.surrogate = surrogate
        self.prefit = prefit
        self.random_state = random_state

    def _reference(self, X):
        from ._clustering import WhiBoClustering

        if self.prefit:
            if self.clusterer is None:
                raise ValueError("prefit=True needs a fitted clusterer.")
            self.clusterer_ = self.clusterer
            return np.asarray(self.clusterer_.predict(X), dtype=np.intp)
        base = clone(WhiBoClustering(n_clusters=3) if self.clusterer is None
                     else self.clusterer)
        if self.random_state is not None and "random_state" in base.get_params():
            base.set_params(random_state=self.random_state)
        self.clusterer_ = base.fit(X)
        return np.asarray(self.clusterer_.labels_, dtype=np.intp)

    def _n_leaves(self, k):
        if self.max_leaves is None:
            return k
        if isinstance(self.max_leaves, numbers.Integral):
            value = int(self.max_leaves)
        elif isinstance(self.max_leaves, numbers.Real):
            value = round(self.max_leaves * k)
        else:
            raise ValueError(  # noqa: TRY004 - scikit-learn reports bad parameters as ValueError
                "max_leaves must be None, an int or a multiple of the clusters.")
        if value < k:
            raise ValueError(f"max_leaves={self.max_leaves!r} gives {value} leaves, fewer than "
                             f"the {k} clusters.")
        return value

    def fit(self, X, y=None):
        """Cluster ``X`` with ``clusterer`` (unless ``prefit``) and explain the clusters."""
        raw = X
        X = validate_data(self, X, dtype=np.float64)
        method = METHOD.canonical(self.method)
        labels = self._reference(raw)
        clustered = labels >= 0
        if not clustered.any():
            raise ValueError("The clusterer put every object in noise: nothing to explain.")
        used, codes = np.unique(labels[clustered], return_inverse=True)
        k = len(used)
        Xc = X[clustered]
        means = np.array([Xc[codes == c].mean(axis=0) for c in range(k)])
        leaves = self._n_leaves(k)
        self._tree, self._model = None, None
        if method == "surrogate":
            from ..tree import WhiBoTreeClassifier

            model = WhiBoTreeClassifier(max_leaf_nodes=leaves) if self.surrogate is None \
                else clone(self.surrogate)
            if self.random_state is not None and "random_state" in model.get_params():
                model.set_params(random_state=self.random_state)
            self._model = model.fit(Xc, codes)
            self.n_leaves_ = int(getattr(model, "get_n_leaves", lambda: leaves)())
        else:
            root, _ = build_imm(Xc, codes, means)
            if method == "exkmc" and leaves > k:
                expand_exkmc(root, Xc, means, leaves)
            _count(root, Xc)
            self._tree = root
            self.n_leaves_ = len(_leaves(root))
        self._used = used
        self.reference_labels_ = labels
        self.cluster_means_ = means
        self.n_clusters_ = k
        tree_codes = self._predict_codes(X)
        self.labels_ = used[tree_codes].astype(np.intp)
        self.agreement_ = float(np.mean(tree_codes[clustered] == codes))
        self.price_ = self._cost(Xc, tree_codes[clustered]) / max(self._cost(Xc, codes), 1e-300)
        return self

    @staticmethod
    def _cost(X, labels):
        return float(sum(((X[labels == c] - X[labels == c].mean(axis=0)) ** 2).sum()
                         for c in np.unique(labels)))

    def _predict_codes(self, X):
        if self._model is not None:
            return np.asarray(self._model.predict(X), dtype=np.intp)
        assign, leaves = _route(self._tree, X)
        clusters = np.array([leaf.cluster for leaf in leaves], dtype=np.intp)
        return clusters[assign]

    def predict(self, X):
        """Cluster of new objects by the tree."""
        check_is_fitted(self)
        X = validate_data(self, X, dtype=np.float64, reset=False)
        return self._used[self._predict_codes(X)].astype(np.intp)

    def _names(self, feature_names):
        if feature_names is not None:
            return list(feature_names)
        names = getattr(self, "feature_names_in_", None)
        return list(names) if names is not None else [f"x{j}" for j in range(self.n_features_in_)]

    def rules(self, feature_names=None, decimals=3):
        """One rule per leaf: ``(cluster, [conditions])``.

        The tests of a path are merged into one interval per feature, e.g.
        ``"-0.43 < x0 <= 4.2"``.
        """
        check_is_fitted(self)
        if self._tree is None:
            raise AttributeError("rules() is available for 'imm' and 'exkmc'; use "
                                 "export_text() for a surrogate tree.")
        names = self._names(feature_names)
        out = []

        def text(j, lo, hi):
            lo_s = None if lo == -np.inf else round(float(lo), decimals)
            hi_s = None if hi == np.inf else round(float(hi), decimals)
            if lo_s is not None and hi_s is not None:
                return f"{lo_s} < {names[j]} <= {hi_s}"
            return f"{names[j]} <= {hi_s}" if lo_s is None else f"{names[j]} > {lo_s}"

        def walk(node, bounds):
            if node.is_leaf:
                conditions = [text(j, lo, hi) for j, (lo, hi) in sorted(bounds.items())]
                out.append((int(self._used[node.cluster]), conditions))
                return
            j, thr = node.feature, float(node.threshold)
            lo, hi = bounds.get(j, (-np.inf, np.inf))
            walk(node.left, {**bounds, j: (lo, min(hi, thr))})
            walk(node.right, {**bounds, j: (max(lo, thr), hi)})

        walk(self._tree, {})
        return out

    def export_text(self, feature_names=None, decimals=3):
        """The explanation as text: one line per leaf, or the surrogate tree's own text."""
        check_is_fitted(self)
        if self._model is not None:
            return self._model.export_text(feature_names=self._names(feature_names),
                                           decimals=decimals)
        lines = []
        for cluster, conditions in self.rules(feature_names, decimals):
            body = " and ".join(conditions) if conditions else "always"
            lines.append(f"cluster {cluster} if {body}")
        return "\n".join(lines)
