"""
Automatic algorithm design and the component catalogue
======================================================

Every component carries a description, its source algorithm and the search
range of its own parameters. :class:`~pywhibo.ComponentSearchCV` uses this
catalogue to run the evolutionary search of Jovanovic et al. (2014) over the
component space.
"""

# %%
# The catalogue
# -------------
from sklearn.datasets import load_breast_cancer

from pywhibo import ComponentSearchCV, WhiBoTreeClassifier, catalogue_frame, describe

frame = catalogue_frame("tree")
print(frame.groupby("sub_problem").size())
print(frame.loc[frame.sub_problem == "evaluate split", ["name", "source"]].to_string(index=False))

# %%
# Evolutionary search (small budget)
# ----------------------------------
X, y = load_breast_cancer(return_X_y=True)
search = ComponentSearchCV(
    WhiBoTreeClassifier(),
    search_space={
        "split_evaluation": ["gini", "gain_ratio", "hellinger", "distance"],
        "numerical_split": ["binary", "quantile"],
        "pruning": {None: {}, "error_based": {"pruning_confidence": [0.1, 0.25]},
                    "cost_complexity": {"ccp_alpha": [0.005, 0.01]}},
        "min_samples_leaf": [1, 5],
    },
    population_size=8, n_generations=4, cv=3, random_state=0,
).fit(X, y)
print("best score", round(search.best_score_, 3), "after", search.n_evaluations_,
      "evaluations and", search.n_cache_hits_, "cache hits")
print(describe(search.best_estimator_))

# %%
# Fitness by generation
# ---------------------
import matplotlib.pyplot as plt

best = [g["best"] for g in search.history_]
mean = [g["mean"] for g in search.history_]
fig, ax = plt.subplots(figsize=(5, 3))
ax.plot(best, marker="o", label="best")
ax.plot(mean, marker="o", label="mean")
ax.set_xlabel("generation")
ax.set_ylabel("CV accuracy")
ax.legend()
fig.tight_layout()
