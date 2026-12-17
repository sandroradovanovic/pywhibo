"""Semi-supervised clustering: pairwise constraints and seeds.

Constraints come from ``fit(X, y=None, must_link=None, cannot_link=None)``:
``must_link`` and ``cannot_link`` are ``(m, 2)`` arrays of object indices, and
partial labels ``y`` (``-1`` or NaN for unlabelled objects) add a must-link
between objects with the same label and a cannot-link between objects with
different labels. The *apply constraints* sub-problem decides how they are
used:

* ``"cop"``: hard constraints in the assignment (COP-k-means);
* ``"pck"``: penalised constraints in the assignment (PCK-means);
* ``"seeded"``: labelled objects seed the representatives (Seeded-KMeans);
* ``"seed_constrained"``: seeds, and labelled objects keep their label
  (Constrained-KMeans).
"""

from __future__ import annotations

import numpy as np

from .._registry import Registry


class _UnionFind:
    def __init__(self, n):
        self.parent = np.arange(n)

    def find(self, i):
        root = i
        while self.parent[root] != root:
            root = self.parent[root]
        while self.parent[i] != root:
            self.parent[i], i = root, self.parent[i]
        return root

    def union(self, a, b):
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[max(ra, rb)] = min(ra, rb)


def _pairs(links, n, name):
    if links is None:
        return np.empty((0, 2), dtype=np.intp)
    links = np.asarray(links)
    if links.size == 0:
        return np.empty((0, 2), dtype=np.intp)
    if links.ndim != 2 or links.shape[1] != 2:
        raise ValueError(f"{name} must be an array of shape (n_pairs, 2) of object indices.")
    if not np.issubdtype(links.dtype, np.integer):
        raise ValueError(f"{name} must hold integer object indices.")
    if links.min() < 0 or links.max() >= n:
        raise ValueError(f"{name} refers to objects outside 0..{n - 1}.")
    return links.astype(np.intp)


def partial_labels(y, n):
    """Labelled mask and integer classes of partial labels (-1 / NaN / None = unlabelled)."""
    if y is None:
        return np.zeros(n, dtype=bool), np.full(n, -1, dtype=np.intp), np.array([])
    y = np.asarray(y, dtype=object).ravel()
    if len(y) != n:
        raise ValueError(f"y has {len(y)} labels for {n} objects.")

    def missing(v):
        return v is None or (isinstance(v, (float, np.floating)) and v != v) or (
            isinstance(v, (int, np.integer)) and not isinstance(v, bool) and v == -1)

    labelled = np.array([not missing(v) for v in y])
    classes = list(dict.fromkeys(y[labelled].tolist()))
    try:
        classes = sorted(classes)
    except TypeError:
        classes = sorted(classes, key=str)
    index = {c: i for i, c in enumerate(classes)}
    codes = np.full(n, -1, dtype=np.intp)
    codes[labelled] = [index[v] for v in y[labelled].tolist()]
    return labelled, codes, np.array(classes, dtype=object)


class Constraints:
    """Must-link components and cannot-links between them."""

    def __init__(self, n, must_link=None, cannot_link=None, codes=None):
        must = _pairs(must_link, n, "must_link")
        cannot = _pairs(cannot_link, n, "cannot_link")
        uf = _UnionFind(n)
        for a, b in must:
            uf.union(a, b)
        if codes is not None:  # same label -> must-link
            first = {}
            for i in np.flatnonzero(codes >= 0):
                c = int(codes[i])
                if c in first:
                    uf.union(first[c], i)
                else:
                    first[c] = i
        roots = np.array([uf.find(i) for i in range(n)])
        _, self.component = np.unique(roots, return_inverse=True)
        self.n_components = int(self.component.max()) + 1 if n else 0
        self.members = [[] for _ in range(self.n_components)]
        for i, c in enumerate(self.component):
            self.members[c].append(i)
        self.members = [np.array(m, dtype=np.intp) for m in self.members]
        cl = set()
        for a, b in cannot:
            ca, cb = self.component[a], self.component[b]
            if ca == cb:
                raise ValueError(f"Objects {a} and {b} are both must-linked (directly or through "
                                 "other objects or labels) and cannot-linked.")
            cl.add((min(ca, cb), max(ca, cb)))
        if codes is not None:  # different labels -> cannot-link
            comp_class = {}
            for i in np.flatnonzero(codes >= 0):
                comp_class[int(self.component[i])] = int(codes[i])
            items = sorted(comp_class.items())
            for x, (ca, a) in enumerate(items):
                for cb, b in items[x + 1:]:
                    if a != b:
                        cl.add((min(ca, cb), max(ca, cb)))
        self.cannot = [[] for _ in range(self.n_components)]
        for a, b in cl:
            self.cannot[a].append(b)
            self.cannot[b].append(a)
        self.n_must = len(must)
        self.n_cannot_pairs = len(cl)
        # objects in components of size > 1 or with a cannot-link are constrained
        self.constrained = np.array([len(self.members[c]) > 1 or bool(self.cannot[c])
                                     for c in range(self.n_components)])

    @property
    def empty(self):
        return not self.constrained.any()

    def violations(self, labels):
        """Violated must-link components (split) plus violated cannot-links."""
        split = sum(len(np.unique(labels[m])) > 1 for m in self.members if len(m) > 1)
        comp_label = [np.bincount(labels[m][labels[m] >= 0]).argmax()
                      if (labels[m] >= 0).any() else -1 for m in self.members]
        clash = sum(1 for a in range(self.n_components) for b in self.cannot[a]
                    if a < b and comp_label[a] >= 0 and comp_label[a] == comp_label[b])
        return int(split + clash)


class ConstrainedAssignment:
    """Assignment ``f(D) -> labels`` that respects (``cop``) or penalises (``pck``) constraints.

    Must-linked objects form one unit with the summed cost of its members. Units
    are visited breadth-first over the cannot-link graph from random starts (new
    every call); a unit goes to the cheapest
    cluster that contains none of its cannot-link partners (``cop``; with no
    such cluster, the one with the fewest violations), or to the cluster with
    the smallest cost plus ``weight`` x the mean nearest distance per violated
    cannot-link (``pck``). Unconstrained objects go to their nearest
    representative.
    """

    def __init__(self, constraints, kind, rng, weight=1.0, fixed=None):
        self.c = constraints
        self.kind = kind
        self.rng = rng
        self.weight = float(weight)
        self.fixed = fixed  # (objects, clusters) kept fixed, for seed_constrained
        self.previous = None

    def _order(self, units):
        """Breadth-first over the cannot-link graph from random starts.

        Every group after the first of its connected component has an assigned
        cannot-link partner when it is visited, which avoids most dead ends of the
        greedy assignment (none for two clusters and satisfiable constraints).
        """
        seen = np.zeros(self.c.n_components, dtype=bool)
        order = []
        for start in self.rng.permutation(units):
            if seen[start]:
                continue
            seen[start] = True
            queue = [start]
            while queue:
                u = queue.pop(0)
                order.append(u)
                for v in self.rng.permutation(np.asarray(self.c.cannot[u], dtype=np.intp)):
                    if not seen[v]:
                        seen[v] = True
                        queue.append(v)
        return order

    def __call__(self, D):
        D = np.asarray(D, dtype=np.float64)
        labels = np.argmin(D, axis=1).astype(np.intp)
        if self.fixed is not None:
            objects, clusters = self.fixed
            labels[objects] = clusters
        if self.kind not in ("cop", "pck") or self.c.empty:
            return labels
        k = D.shape[1]
        finite = np.where(np.isfinite(D), D, np.nan)
        scale = float(np.nanmean(np.nanmin(finite, axis=1))) if np.isfinite(finite).any() else 1.0
        penalty = self.weight * (scale if scale > 0 else 1.0)
        units = np.flatnonzero(self.c.constrained)
        comp_label = np.full(self.c.n_components, -1, dtype=np.intp)
        if self.kind == "pck" and self.previous is not None and len(self.previous) == len(D):
            for u in units:  # ICM: start from the previous assignment
                comp_label[u] = self.previous[self.c.members[u][0]]
        for u in self._order(units):
            members = self.c.members[u]
            cost = D[members].sum(axis=0)
            partners = comp_label[self.c.cannot[u]]
            clashes = np.bincount(partners[partners >= 0], minlength=k)[:k]
            if self.kind == "cop":
                order = np.lexsort((cost, clashes))  # fewest violations, then cheapest
                comp_label[u] = order[0]
            else:
                comp_label[u] = int(np.argmin(cost + penalty * clashes))
        for u in units:
            labels[self.c.members[u]] = comp_label[u]
        if self.fixed is not None:
            objects, clusters = self.fixed
            labels[objects] = clusters
        self.previous = labels.copy()
        return labels


def seed_centers(X, codes, n_classes, update, metric):
    """Representatives of the labelled classes (the ``update`` of their objects)."""
    return np.array([update(X[codes == c], metric) for c in range(n_classes)])


CONSTRAINTS = Registry("apply constraints", family="cluster", parameter="constraints",
                       searchable=False, optional=True)
CONSTRAINTS.add(
    "cop", "cop", ("cop_kmeans", "hard_constraints"),
    description="Hard constraints in the assignment: must-linked objects are assigned together "
                "(by the sum of their costs), and a group goes to the cheapest cluster holding "
                "none of its cannot-link partners. When no cluster is feasible, the one with "
                "the fewest violations is used (COP-k-means stops instead).",
    source="COP-k-means",
    reference="Wagstaff, Cardie, Rogers & Schroedl (2001), Constrained k-means clustering "
              "with background knowledge, ICML, 577-584.")
CONSTRAINTS.add(
    "pck", "pck", ("pck_means", "pckmeans", "soft_constraints"),
    description="Penalised constraints: a group of must-linked objects goes to the cluster "
                "minimising its cost plus constraint_weight (in units of the mean "
                "object-to-representative distance) per violated cannot-link; groups are "
                "updated in random order, starting from the previous assignment.",
    source="PCK-means",
    reference="Basu, Banerjee & Mooney (2004), Active semi-supervision for pairwise "
              "constrained clustering, SIAM SDM, 333-344.",
    search={"constraint_weight": [0.5, 1.0, 2.0]})
CONSTRAINTS.add(
    "seeded", "seeded", ("seeded_kmeans", "seeds"),
    description="The labelled objects (partial labels y) give the first representatives, one "
                "per class; the remaining ones come from the initialization. Labels are not "
                "enforced afterwards.",
    source="Seeded-KMeans",
    reference="Basu, Banerjee & Mooney (2002), Semi-supervised clustering by seeding, ICML, "
              "27-34.")
CONSTRAINTS.add(
    "seed_constrained", "seed_constrained", ("constrained_kmeans", "constrained_seeds"),
    description="As seeded, and the labelled objects keep the cluster of their class in every "
                "assignment.",
    source="Constrained-KMeans",
    reference="Basu, Banerjee & Mooney (2002), Semi-supervised clustering by seeding, ICML, "
              "27-34.")
