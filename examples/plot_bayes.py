"""
Bayesian network classifiers
============================

:class:`~pywhibo.WhiBoBayesClassifier` builds naive Bayes, TAN, KDB and AODE
from discretization, structure learning and parameter estimation components.
"""

# %%
from sklearn.datasets import load_breast_cancer, load_iris
from sklearn.model_selection import cross_val_score

from pywhibo import WhiBoBayesClassifier

X, y = load_breast_cancer(return_X_y=True)
for preset in ["naive_bayes", "tan", "kdb1", "aode"]:
    clf = WhiBoBayesClassifier.from_preset(preset)
    print(f"{preset:12s} {cross_val_score(clf, X, y, cv=5).mean():.3f}")

for discretization in ["mdl", "equal_frequency", "gaussian"]:
    clf = WhiBoBayesClassifier(discretization=discretization)
    print(f"naive Bayes + {discretization:16s} {cross_val_score(clf, X, y, cv=5).mean():.3f}")

# %%
# Inspect a learnt network
# ------------------------
iris = load_iris(as_frame=True)
tan = WhiBoBayesClassifier(structure="tan", discretization="mdl").fit(iris.data, iris.target)
print(tan.export_text())
