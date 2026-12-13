"""
Component experiments: 5x2cv F test and component rules
=======================================================

The WhiBo papers compare many component-based algorithms with the combined
5x2cv F test (Alpaydin, 1999), score them with wins, draws and losses, and
extract rules that tell which components make algorithms good.
"""

# %%
# Compare two algorithms
# ----------------------
from sklearn.datasets import load_breast_cancer, load_wine

from pywhibo import (
    WhiBoTreeClassifier,
    compare_two,
    extract_component_rules,
    run_component_experiment,
)

X, y = load_breast_cancer(return_X_y=True)
result = compare_two(WhiBoTreeClassifier.from_preset("cart"),
                     WhiBoTreeClassifier.from_preset("c45"), X, y)
print({k: result[k] for k in ["mean_a", "mean_b", "f_statistic", "p_value", "winner"]})

# %%
# A small component experiment
# ----------------------------
datasets = {"breast_cancer": (X, y), "wine": load_wine(return_X_y=True)}
grid = {"split_evaluation": ["gini", "gain_ratio", "distance"],
        "pruning": [None, "pessimistic"]}
results = run_component_experiment(datasets, param_grid=grid, random_state=0)
print(results.to_frame().head(10).to_string())
print(results.to_frame("datasets").to_string())

# %%
# Which components win?
# ---------------------
rules = extract_component_rules(results, max_depth=3)
print(rules.rules)
