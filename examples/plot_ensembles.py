"""
Ensembles of WhiBo trees
========================

:class:`~pywhibo.WhiBoEnsembleClassifier` assembles bagging, random forests,
boosting and their hybrids from sampling, feature sampling, reweighting,
combination and ensemble pruning components.
"""

# %%
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import cross_val_score

from pywhibo import WhiBoEnsembleClassifier, WhiBoTreeClassifier

X, y = load_breast_cancer(return_X_y=True)
print("single tree", round(cross_val_score(WhiBoTreeClassifier(), X, y, cv=5).mean(), 3))
for preset in ["bagging", "random_forest", "adaboost", "rotation_forest"]:
    base = {"max_depth": 1} if preset == "adaboost" else None
    clf = WhiBoEnsembleClassifier.from_preset(preset, base_params=base, n_estimators=15,
                                              random_state=0)
    print(f"{preset:16s} {cross_val_score(clf, X, y, cv=5).mean():.3f}")

# %%
# Members can be any WhiBo algorithm
# ----------------------------------
clf = WhiBoEnsembleClassifier(
    base_estimator=WhiBoTreeClassifier.from_preset("c45"), n_estimators=15,
    sampling="bootstrap", feature_sampling="random_subspace", combination="average_proba",
    ensemble_pruning="kappa", random_state=0)
print("bagged C4.5 + random subspace + kappa pruning",
      round(cross_val_score(clf, X, y, cv=5).mean(), 3))
