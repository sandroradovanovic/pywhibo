"""
Decision trees: oblique splits
==============================

An oblique split tests a linear combination of numerical attributes,
``w . x <= t``, instead of a single attribute. ``oblique_split`` selects the
component that finds the hyperplane (OC1, CART-LC, HHCART, Fisher's
discriminant, logistic regression or random projections); the split
evaluation, stop criteria, pruning and leaf labels stay the same, so oblique
splits combine with every other component.
"""

# %%
import time

import matplotlib.pyplot as plt
import numpy as np
from sklearn.datasets import load_breast_cancer, load_diabetes
from sklearn.model_selection import KFold, StratifiedKFold, cross_val_score

from pywhibo import WhiBoEnsembleClassifier, WhiBoTreeClassifier, WhiBoTreeRegressor

# %%
# A diagonal boundary
# -------------------
# Two classes separated by the line ``x0 + x1 = 0``. An axis-parallel tree
# approximates it with a staircase; one oblique split is enough.

rng = np.random.default_rng(0)
X = rng.uniform(-1, 1, (400, 2))
y = (X[:, 0] + X[:, 1] > 0).astype(int)

xx, yy = np.meshgrid(np.linspace(-1, 1, 200), np.linspace(-1, 1, 200))
grid = np.c_[xx.ravel(), yy.ravel()]
fig, axes = plt.subplots(1, 3, figsize=(9, 3.2), sharey=True)
for ax, component in zip(axes, [None, "oc1", "lda"]):
    clf = WhiBoTreeClassifier(oblique_split=component, random_state=0).fit(X, y)
    ax.contourf(xx, yy, clf.predict(grid).reshape(xx.shape), alpha=0.3, cmap="coolwarm")
    ax.scatter(X[:, 0], X[:, 1], c=y, s=6, cmap="coolwarm")
    ax.set_title(f"oblique_split={component!r}\n{clf.get_n_leaves()} leaves")
plt.tight_layout()

# %%
# The oblique split is printed in the original units of the attributes.

clf = WhiBoTreeClassifier(oblique_split="oc1", random_state=0).fit(X, y)
print(clf.export_text(feature_names=["x0", "x1"], decimals=3))

# %%
# Comparing the components
# ------------------------
# On the breast cancer data, where many measurements are correlated, the
# oblique components are compared with the axis-parallel tree.

data = load_breast_cancer()
X, y, names = data.data, data.target, list(data.feature_names)
cv = StratifiedKFold(5, shuffle=True, random_state=0)
for component in [None, "cart_lc", "oc1", "householder", "lda", "logistic",
                  "random_projection"]:
    start = time.perf_counter()
    clf = WhiBoTreeClassifier(oblique_split=component, random_state=0)
    score = cross_val_score(clf, X, y, cv=cv).mean()
    print(f"{component!s:18s} {score:.3f}  ({time.perf_counter() - start:.1f} s)")

# %%
# Readable oblique splits
# -----------------------
# ``max_oblique_features`` caps the number of attributes per split; with
# pruning, the tree stays small enough to read.

clf = WhiBoTreeClassifier(oblique_split="oc1", max_oblique_features=2, max_depth=3,
                          random_state=0).fit(X, y)
print(clf.export_text(feature_names=names, decimals=3))

# %%
# Components combine freely
# -------------------------
# The search optimises whatever split evaluation is set, so OC1 can be paired
# with the Hellinger distance for imbalanced data, or with pruning methods
# and leaf labels of other algorithms. The ``oc1`` preset uses the twoing
# rule of the original OC1.

for name, clf in [
    ("oc1 preset (twoing)", WhiBoTreeClassifier.from_preset("oc1", random_state=0)),
    ("oc1 + hellinger + laplace", WhiBoTreeClassifier(
        oblique_split="oc1", split_evaluation="hellinger", leaf_label="laplace",
        random_state=0)),
    ("lda + C4.5 pruning", WhiBoTreeClassifier(
        oblique_split="lda", split_evaluation="gain_ratio", pruning="error_based")),
]:
    print(f"{name:28s} {cross_val_score(clf, X, y, cv=cv).mean():.3f}")

# %%
# Oblique random forest and regression
# ------------------------------------
# Random projections in bagged trees give an oblique random forest; the
# regressor has the same sub-problem (``"linear"`` is the least-squares
# direction).

forest = WhiBoEnsembleClassifier(
    base_estimator=WhiBoTreeClassifier(oblique_split="random_projection", oblique_trials=2),
    n_estimators=25, random_state=0)
print("oblique forest       ", round(cross_val_score(forest, X, y, cv=cv).mean(), 3))

Xd, yd = load_diabetes(return_X_y=True)
kf = KFold(5, shuffle=True, random_state=0)
for component in [None, "linear", "oc1"]:
    reg = WhiBoTreeRegressor(oblique_split=component, max_depth=3, random_state=0)
    print(f"regression {component!s:10s} R2 = "
          f"{cross_val_score(reg, Xd, yd, cv=kf).mean():.3f}")
