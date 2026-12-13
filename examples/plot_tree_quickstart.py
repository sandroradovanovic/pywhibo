"""
Decision trees: quickstart
==========================

A :class:`~pywhibo.WhiBoTreeClassifier` is assembled from one reusable component
per sub-problem. Classic algorithms are presets, the WhiBo papers' notation
``RIA-CSC-ES-PT`` builds the 80 algorithms of Delibasic et al. (2011), and every
fitted tree can be printed as rules.
"""

# %%
# Fit a classic algorithm
# -----------------------
from sklearn.datasets import load_breast_cancer, load_iris
from sklearn.model_selection import cross_val_score

from pywhibo import WhiBoTreeClassifier, describe

X, y = load_breast_cancer(return_X_y=True)
for preset in ["id3", "c45", "cart", "chaid"]:
    clf = WhiBoTreeClassifier.from_preset(preset, random_state=0)
    print(f"{preset:6s} accuracy {cross_val_score(clf, X, y, cv=5).mean():.3f}")

# %%
# Build an algorithm from the paper's code
# ----------------------------------------
# ``C-S-D-!``: significance filter, CHAID category grouping, Mantaras distance,
# no pruning.
clf = WhiBoTreeClassifier.from_code("C-S-D-!")
print(describe(clf))

# %%
# Change one component at a time
# ------------------------------
clf = WhiBoTreeClassifier(split_evaluation="gain_ratio", pruning="error_based", max_depth=3)
iris = load_iris()
clf.fit(iris.data, iris.target)
print(clf.export_text(feature_names=iris.feature_names))
print("depth", clf.get_depth(), "leaves", clf.get_n_leaves(),
      "WATD", round(clf.weighted_average_tree_depth(), 2))

# %%
# Categorical data
# ----------------
# Object, string, category and boolean columns of a DataFrame are categorical.
import numpy as np
import pandas as pd

rng = np.random.default_rng(0)
df = pd.DataFrame({"colour": rng.choice(["red", "green", "blue", "white"], 500),
                   "size": rng.normal(size=500)})
target = ((df.colour.isin(["red", "blue"])) ^ (df["size"] > 0.5)).astype(int)
for split in ["binary", "multiway", "significant"]:
    tree = WhiBoTreeClassifier(categorical_split=split, max_depth=3).fit(df, target)
    print(f"{split:12s} train accuracy {tree.score(df, target):.3f}")
print(WhiBoTreeClassifier(categorical_split="significant", max_depth=2).fit(df, target)
      .export_text())
