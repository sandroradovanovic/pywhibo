"""
Decision trees: the extended component space
============================================

Beyond the original WhiBo sub-problems, the tree has components for attribute
selection, numerical splits, missing values, leaf labels, stop criteria and
more pruning methods. This example compares them, including the imbalance-
insensitive split evaluations (Hellinger distance, Class Confidence
Proportion).
"""

# %%
import time

import matplotlib.pyplot as plt
import numpy as np
from sklearn.datasets import load_breast_cancer, load_diabetes, make_classification
from sklearn.model_selection import StratifiedKFold, cross_val_score

from pywhibo import WhiBoTreeClassifier, WhiBoTreeRegressor

X, y = load_breast_cancer(return_X_y=True)
cv = StratifiedKFold(5, shuffle=True, random_state=0)


def evaluate(name, clf, X=X, y=y, scoring="accuracy"):
    start = time.perf_counter()
    score = cross_val_score(clf, X, y, cv=cv, scoring=scoring).mean()
    print(f"{name:28s} {score:.3f}  ({time.perf_counter() - start:.2f} s)")
    return score


# %%
# Split evaluation on imbalanced data
# -----------------------------------
# Balanced accuracy on a 95/5 problem.
Xi, yi = make_classification(3000, 10, n_informative=4, weights=[0.95], flip_y=0.02,
                             random_state=0)
scores = {}
for criterion in ["gini", "gain_ratio", "hellinger", "ccp", "dkm", "twoing"]:
    scores[criterion] = evaluate(criterion, WhiBoTreeClassifier(
        split_evaluation=criterion, min_samples_leaf=5), Xi, yi, "balanced_accuracy")
fig, ax = plt.subplots(figsize=(6, 3))
ax.bar(list(scores), list(scores.values()), color="#4C72B0")
ax.set_ylim(min(scores.values()) - 0.05, 1)
ax.set_ylabel("balanced accuracy")
ax.set_title("Split evaluation on imbalanced data")
fig.tight_layout()

# %%
# Numerical splits and attribute selection
# ----------------------------------------
for split in ["binary", "quantile", "random", "multiway_mdl", "chaid"]:
    evaluate(f"numerical_split={split}", WhiBoTreeClassifier(numerical_split=split,
                                                             random_state=0))
for selection in ["significance", "ctree", "random"]:
    evaluate(f"attribute_selection={selection}",
             WhiBoTreeClassifier(attribute_selection=selection, random_state=0))

# %%
# Missing values
# --------------
X_missing = X.copy()
X_missing[np.random.default_rng(0).random(X.shape) < 0.2] = np.nan
for strategy in ["impute", "majority", "c45", "surrogate"]:
    evaluate(f"missing_values={strategy}", WhiBoTreeClassifier(missing_values=strategy),
             X_missing)

# %%
# Leaf labels and pruning
# -----------------------
for leaf in ["majority", "laplace", "naive_bayes", "logistic"]:
    evaluate(f"leaf_label={leaf}", WhiBoTreeClassifier(leaf_label=leaf, min_samples_leaf=10))
leaves = {}
for pruning in [None, "pessimistic", "error_based", "reduced_error", "cv_cost_complexity",
                "minimum_error", "critical_value", "fisher"]:
    clf = WhiBoTreeClassifier(pruning=pruning, random_state=0)
    evaluate(f"pruning={pruning}", clf)
    leaves[str(pruning)] = clf.fit(X, y).get_n_leaves()
print("leaves per pruning method:", leaves)

# %%
# Stop criteria
# -------------
for params in [dict(max_leaf_nodes=8), dict(stop_alpha=0.01), dict(max_purity=0.95)]:
    evaluate(str(params), WhiBoTreeClassifier(**params))

# %%
# Regression trees
# ----------------
Xd, yd = load_diabetes(return_X_y=True)
for params in [dict(), dict(max_leaf_nodes=10), dict(criterion="anova_f", stop_alpha=0.01),
               dict(pruning="cost_complexity", ccp_alpha=150.0),
               dict(leaf_prediction="median", min_samples_leaf=20)]:
    reg = WhiBoTreeRegressor(**params)
    print(f"{str(params):45s} R2 {cross_val_score(reg, Xd, yd, cv=5).mean():.3f}")
print(WhiBoTreeRegressor(max_depth=2).fit(Xd, yd).export_text())
