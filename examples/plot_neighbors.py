"""
Nearest neighbours from components
==================================

:class:`~pywhibo.WhiBoKNNClassifier` combines normalization, feature weighting,
distance, prototype selection and generation, neighbourhood and vote
weighting. With the defaults it equals scikit-learn's ``KNeighborsClassifier``.
"""

# %%
import numpy as np
from sklearn.datasets import load_wine
from sklearn.model_selection import cross_val_score
from sklearn.neighbors import KNeighborsClassifier

from pywhibo import WhiBoKNNClassifier

X, y = load_wine(return_X_y=True)
same = np.array_equal(WhiBoKNNClassifier().fit(X, y).predict(X),
                      KNeighborsClassifier().fit(X, y).predict(X))
print("identical to KNeighborsClassifier:", same)

for params in [dict(), dict(normalization="z"),
               dict(normalization="z", vote_weighting="gaussian", n_neighbors=7),
               dict(normalization="z", distance="manhattan", feature_weighting="relief")]:
    score = cross_val_score(WhiBoKNNClassifier(**params), X, y, cv=5).mean()
    print(f"{str(params):80s} {score:.3f}")

# %%
# Prototype selection keeps a fraction of the training set
# --------------------------------------------------------
for selection in ["enn", "cnn"]:
    clf = WhiBoKNNClassifier(normalization="z", prototype_selection=selection,
                             n_neighbors=1 if selection == "cnn" else 5, random_state=0)
    clf.fit(X, y)
    print(f"{selection}: {len(clf.prototypes_)} of {len(X)} cases kept, CV accuracy "
          f"{cross_val_score(clf, X, y, cv=5).mean():.3f}")
