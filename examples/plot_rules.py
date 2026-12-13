"""
Rule induction: separate-and-conquer
====================================

:class:`~pywhibo.WhiBoRuleClassifier` decomposes covering rule learners
(Fuernkranz, 1999) into refinement, search strategy, search heuristic, rule
stopping, rule pruning, theory stopping, post-processing and model type.
"""

# %%
from sklearn.datasets import load_breast_cancer, load_iris
from sklearn.model_selection import cross_val_score

from pywhibo import WhiBoRuleClassifier

X, y = load_breast_cancer(return_X_y=True)
for preset in ["cn2_unordered", "cn2_ordered", "ripper", "prism"]:
    clf = WhiBoRuleClassifier.from_preset(preset, random_state=0)
    print(f"{preset:14s} {cross_val_score(clf, X, y, cv=5).mean():.3f}")

# %%
# A readable rule set
# -------------------
iris = load_iris(as_frame=True)
# With a DataFrame, the rules use the column names.
clf = WhiBoRuleClassifier.from_preset("ripper", random_state=0)
clf.fit(iris.data, iris.target)
print(clf.export_text())
print("number of rules:", clf.n_rules_)

# %%
# A new combination of components
# -------------------------------
clf = WhiBoRuleClassifier(search_strategy="beam", beam_width=3, search_heuristic="ccp",
                          rule_pruning="irep", model_type="unordered", random_state=0)
print("beam + CCP + IREP:", round(cross_val_score(clf, X, y, cv=5).mean(), 3))
