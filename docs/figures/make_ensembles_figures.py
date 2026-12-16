"""Figures of the ensembles user guide (docs/user_guide/ensembles.rst).

Run from the project root::

    PYTHONPATH=src MPLBACKEND=Agg python docs/figures/make_ensembles_figures.py

The PNGs are written to docs/_static/figures/ensembles/. Everything is seeded, so the
figures are reproducible.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from sklearn.datasets import (
    load_breast_cancer,
    make_classification,
    make_friedman1,
    make_moons,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score, cross_validate

from pywhibo import (
    WhiBoEnsembleClassifier,
    WhiBoEnsembleRegressor,
    WhiBoTreeClassifier,
    WhiBoTreeRegressor,
)
from pywhibo.ensemble import REWEIGHTING

OUT = Path(__file__).resolve().parent.parent / "_static" / "figures" / "ensembles"
OUT.mkdir(parents=True, exist_ok=True)

# Okabe-Ito colour-blind-friendly palette.
PALETTE = ["#0072B2", "#E69F00", "#009E73", "#CC79A7", "#56B4E9", "#D55E00", "#F0E442",
           "#000000"]
plt.rcParams.update({
    "figure.dpi": 120, "savefig.dpi": 120, "font.size": 10, "axes.titlesize": 10,
    "axes.grid": True, "grid.alpha": 0.3, "grid.linestyle": "-", "axes.axisbelow": True,
    "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
})


def save(fig, name):
    fig.tight_layout()
    fig.savefig(OUT / name, bbox_inches="tight")
    plt.close(fig)
    print("wrote", OUT / name)


def member_probas(clf, X):
    """Probabilities of every kept member, shape (n_members, n_samples, n_classes)."""
    return np.array([
        np.column_stack([e.predict_proba(f.transform(X))[:, list(e.classes_).index(k)]
                         if k in e.classes_ else np.zeros(len(X))
                         for k in range(len(clf.classes_))])
        for e, f in zip(clf.estimators_, clf.estimators_features_)
    ])


def decision_boundaries():
    X, y = make_moons(n_samples=300, noise=0.3, random_state=0)
    configs = [
        ("single tree", WhiBoTreeClassifier(random_state=0)),
        ("bagging", WhiBoEnsembleClassifier.from_preset("bagging", n_estimators=50)),
        ("random subspace\n(1 of 2 features)",
         WhiBoEnsembleClassifier.from_preset("random_subspace", n_estimators=50)),
        ("rotation forest", WhiBoEnsembleClassifier.from_preset("rotation_forest",
                                                                n_estimators=50,
                                                                rotation_group_size=2)),
        ("AdaBoost (stumps)", WhiBoEnsembleClassifier.from_preset("adaboost")),
    ]
    lo, hi = X.min(axis=0) - 0.4, X.max(axis=0) + 0.4
    gx, gy = np.meshgrid(np.linspace(lo[0], hi[0], 250), np.linspace(lo[1], hi[1], 250))
    grid = np.c_[gx.ravel(), gy.ravel()]
    fig, axes = plt.subplots(1, len(configs), figsize=(12, 2.9), sharey=True)
    cv = StratifiedKFold(5, shuffle=True, random_state=0)
    for ax, (title, clf) in zip(axes, configs):
        clf.set_params(random_state=0)
        acc = cross_val_score(clf, X, y, cv=cv).mean()
        clf.fit(X, y)
        z = clf.predict_proba(grid)[:, 1].reshape(gx.shape)
        ax.imshow(z, origin="lower", extent=(lo[0], hi[0], lo[1], hi[1]), aspect="auto",
                  cmap="RdBu_r", vmin=0, vmax=1, alpha=0.35, interpolation="nearest")
        label = clf.predict(grid).reshape(gx.shape)
        ax.contour(gx, gy, label, levels=[0.5], colors="k", linewidths=1)
        ax.scatter(*X[y == 0].T, s=8, c=PALETTE[0])
        ax.scatter(*X[y == 1].T, s=8, c=PALETTE[5], marker="^")
        ax.set_title(f"{title}\nCV accuracy {acc:.3f}")
        ax.set_xlabel("$x_1$")
        ax.grid(False)
    axes[0].set_ylabel("$x_2$")
    save(fig, "decision_boundaries.png")


def n_estimators_curve():
    X, y = load_breast_cancer(return_X_y=True)
    sizes = [1, 2, 3, 5, 7, 10, 15, 20, 30, 50, 75, 100]
    configs = [
        ("bagging", lambda: WhiBoEnsembleClassifier.from_preset("bagging", n_estimators=100),
         0),
        ("random forest (per tree)",
         lambda: WhiBoEnsembleClassifier.from_preset("random_forest", n_estimators=100), 2),
        ("random forest (per node)",
         lambda: WhiBoEnsembleClassifier.from_preset(
             "bagging", n_estimators=100, combination="average_proba",
             base_params={"attribute_selection": "random", "max_features": "sqrt"}), 4),
        ("rotation forest",
         lambda: WhiBoEnsembleClassifier.from_preset("rotation_forest", n_estimators=100), 3),
        ("AdaBoost (stumps)",
         lambda: WhiBoEnsembleClassifier.from_preset("adaboost", n_estimators=100), 5),
    ]
    cv = StratifiedKFold(5, shuffle=True, random_state=0)
    fig, ax = plt.subplots(figsize=(6.5, 3.6))
    tree_acc = cross_val_score(WhiBoTreeClassifier(random_state=0), X, y, cv=cv).mean()
    ax.axhline(tree_acc, color="grey", ls="--", lw=1)
    ax.text(60, tree_acc + 0.001, "single tree", color="grey", fontsize=8, va="bottom")
    for label, make, colour in configs:
        curve = np.zeros(len(sizes))
        for train, test in cv.split(X, y):
            clf = make().set_params(random_state=0).fit(X[train], y[train])
            probas = member_probas(clf, X[test])
            for i, k in enumerate(sizes):
                k = min(k, len(probas))
                proba = clf.combiner_.combine(probas[:k], clf.estimator_weights_[:k])
                proba = np.nan_to_num(proba, nan=0.5)
                curve[i] += np.mean(clf.classes_[proba.argmax(axis=1)] == y[test]) / 5
        ax.plot(sizes, curve, marker="o", ms=3, color=PALETTE[colour], label=label)
    ax.set_xscale("log")
    ax.set_xticks(sizes[::2], [str(s) for s in sizes[::2]])
    ax.set_xlabel("number of members (n_estimators)")
    ax.set_ylabel("5-fold CV accuracy")
    ax.set_title("Breast cancer data: accuracy as members are added")
    ax.legend(fontsize=8, loc="lower right")
    save(fig, "n_estimators.png")


def adaboost_weights():
    X, y = load_breast_cancer(return_X_y=True)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9, 3.4),
                                   gridspec_kw={"width_ratios": [1.2, 1]})
    for lr, colour in ((1.0, 0), (0.5, 1)):
        clf = WhiBoEnsembleClassifier.from_preset("adaboost", learning_rate=lr,
                                                  random_state=0).fit(X, y)
        ax1.plot(np.arange(1, len(clf.estimator_weights_) + 1), clf.estimator_weights_,
                 marker="o", ms=3, color=PALETTE[colour], label=f"learning_rate={lr}")
    ax1.set_xlabel("member (in training order)")
    ax1.set_ylabel(r"vote weight $\alpha_m$")
    ax1.set_title("Breast cancer, decision stumps: member weights")
    ax1.legend(fontsize=8)

    # Replay the SAMME weight updates of a boosted ensemble on 2-D data.
    Xm, ym = make_moons(n_samples=200, noise=0.25, random_state=1)
    clf = WhiBoEnsembleClassifier.from_preset("adaboost", n_estimators=30,
                                              random_state=0).fit(Xm, ym)
    samme = REWEIGHTING.get("adaboost")
    w = np.full(len(ym), 1.0 / len(ym))
    for est, fmap in zip(clf.estimators_, clf.estimators_features_):
        proba = est.predict_proba(fmap.transform(Xm))
        w, _, _ = samme(ym, proba, w, 2, 1.0)
    size = 4 + 600 * w / w.max()
    ax2.scatter(*Xm[ym == 0].T, s=size[ym == 0], c=PALETTE[0], alpha=0.6,
                edgecolors="none", label="class 0")
    ax2.scatter(*Xm[ym == 1].T, s=size[ym == 1], c=PALETTE[5], alpha=0.6, marker="^",
                edgecolors="none", label="class 1")
    ax2.set_title(f"Case weights after {len(clf.estimators_)} rounds\n(marker area ~ weight)")
    ax2.set_xlabel("$x_1$")
    ax2.set_ylabel("$x_2$")
    ax2.legend(fontsize=8, loc="lower left", markerscale=0.5)
    ax2.grid(False)
    save(fig, "adaboost_weights.png")


def combination_methods():
    X, y = make_classification(n_samples=600, n_features=10, n_informative=5, n_classes=3,
                               n_clusters_per_class=1, flip_y=0.1, random_state=0)
    cv = StratifiedKFold(5, shuffle=True, random_state=0)
    methods = ["majority_vote", "weighted_vote", "average_proba", "log_proba_sum", "stacking"]
    setups = [
        ("bagging (trees, min_samples_leaf=5)",
         dict(sampling="bootstrap", base_estimator=WhiBoTreeClassifier(min_samples_leaf=5))),
        ("AdaBoost (trees, max_depth=2)",
         dict(sampling="none", reweighting="adaboost",
              base_estimator=WhiBoTreeClassifier(max_depth=2))),
    ]
    acc = np.zeros((len(setups), len(methods)))
    loss = np.zeros_like(acc)
    for i, (_, kw) in enumerate(setups):
        for j, method in enumerate(methods):
            clf = WhiBoEnsembleClassifier(n_estimators=25, combination=method, random_state=0,
                                          **kw)
            r = cross_validate(clf, X, y, cv=cv, scoring=["accuracy", "neg_log_loss"])
            acc[i, j] = r["test_accuracy"].mean()
            loss[i, j] = -r["test_neg_log_loss"].mean()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9, 3.4))
    width = 0.38
    pos = np.arange(len(methods))
    for i, (label, _) in enumerate(setups):
        ax1.bar(pos + (i - 0.5) * width, acc[i], width, color=PALETTE[i], label=label)
        shown = np.minimum(loss[i], 2.0)
        ax2.bar(pos + (i - 0.5) * width, shown, width, color=PALETTE[i], label=label)
        for j in np.flatnonzero(loss[i] > 2.0):
            ax2.text(pos[j] + (i - 0.5) * width, 2.02, f"{loss[i, j]:.1f}", ha="center",
                     fontsize=7)
    ax1.set_ylim(acc.min() - 0.05, acc.max() + 0.03)
    ax1.set_ylabel("5-fold CV accuracy")
    ax2.set_ylim(0, 2.2)
    ax2.set_ylabel("5-fold CV log loss (lower is better)")
    for ax in (ax1, ax2):
        ax.set_xticks(pos, methods, rotation=30, ha="right", fontsize=8)
    ax1.legend(fontsize=8, loc="upper left")
    fig.suptitle("Three-class synthetic data (10% flipped labels), 25 members", fontsize=10)
    save(fig, "combination_methods.png")


def ensemble_pruning():
    X, y = make_classification(n_samples=600, n_features=10, n_informative=5, flip_y=0.1,
                               random_state=1)
    cv = StratifiedKFold(5, shuffle=True, random_state=0)
    fractions = [0.1, 0.2, 0.3, 0.5, 0.75, 1.0]
    n = 40
    bases = [("fully grown trees", WhiBoTreeClassifier()),
             ("trees with max_depth=3", WhiBoTreeClassifier(max_depth=3))]
    methods = [("accuracy_ordering", 0), ("kappa", 2), ("reduce_error", 5)]
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.4), sharey=False)
    for ax, (title, base) in zip(axes, bases):
        sizes = [max(1, int(round(f * n))) for f in fractions]
        smaller = [cross_val_score(WhiBoEnsembleClassifier(base, n_estimators=k,
                                                           combination="majority_vote",
                                                           random_state=0),
                                   X, y, cv=cv).mean() for k in sizes]
        ax.plot(sizes, smaller, color="grey", ls="--", marker="o", ms=3,
                label="no pruning, k members trained")
        for method, colour in methods:
            scores = [cross_val_score(WhiBoEnsembleClassifier(
                base, n_estimators=n, combination="majority_vote", ensemble_pruning=method,
                pruning_fraction=f, random_state=0), X, y, cv=cv).mean() for f in fractions]
            ax.plot(sizes, scores, color=PALETTE[colour], marker="o", ms=3,
                    label=f"{method} (from {n})")
        ax.set_xlabel("members kept")
        ax.set_title(f"bagging, {title}")
    axes[0].set_ylabel("5-fold CV accuracy")
    axes[1].legend(fontsize=7.5, loc="lower right")
    save(fig, "ensemble_pruning.png")


def gradient_boosting_fit():
    """1-D squared-error boosting: each tree fits the residuals of the model so far."""
    rng = np.random.RandomState(0)
    x = np.sort(rng.uniform(0, 6, 120))
    y = np.sin(x) + 0.25 * rng.randn(120)
    X = x[:, None]
    grid = np.linspace(0, 6, 600)[:, None]
    gb = WhiBoEnsembleRegressor(WhiBoTreeRegressor(max_depth=2), reweighting="treeboost",
                                sampling="none", learning_rate=0.5, n_estimators=50,
                                random_state=0).fit(X, y)
    staged_train = list(gb.staged_predict(X))
    staged_grid = list(gb.staged_predict(grid))
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.1))
    ax = axes[0]
    ax.scatter(x, y, s=8, color=PALETTE[7], alpha=0.5, label="data")
    ax.axhline(gb.init_, color=PALETTE[1], lw=1.5, label=r"$F_0$ (mean)")
    ax.plot(grid, staged_grid[0], color=PALETTE[0], lw=1.8, label=r"$F_1 = F_0 + \eta f_1$")
    ax.set_title("round 1: a depth-2 tree, shrunk by $\\eta = 0.5$")
    ax.legend(fontsize=7.5, loc="lower left")
    ax = axes[1]
    resid = y - staged_train[0]
    ax.scatter(x, resid, s=8, color=PALETTE[5], alpha=0.6, label=r"residuals $y - F_1$")
    tree = gb.estimators_[1]
    ax.plot(grid, tree.predict(grid), color=PALETTE[2], lw=1.8, label=r"tree $f_2$")
    ax.axhline(0, color="0.5", lw=0.8)
    ax.set_title("round 2: the next tree fits the residuals")
    ax.legend(fontsize=7.5, loc="lower left")
    ax = axes[2]
    ax.scatter(x, y, s=8, color=PALETTE[7], alpha=0.35)
    for m, colour in ((2, 1), (5, 4), (50, 0)):
        ax.plot(grid, staged_grid[m - 1], color=PALETTE[colour], lw=1.6, label=f"$F_{{{m}}}$")
    ax.plot(grid, np.sin(grid), color="0.3", ls="--", lw=1, label="true function")
    ax.set_title("the sum after 2, 5 and 50 rounds")
    ax.legend(fontsize=7.5, loc="lower left")
    save(fig, "gradient_boosting_fit.png")


def gradient_boosting_curves():
    """Validation loss per round: learning rates, and the boosting schemes."""
    X, y = make_friedman1(n_samples=2000, noise=1.0, random_state=0)
    X_tr, X_va, y_tr, y_va = X[:1000], X[1000:], y[:1000], y[1000:]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.3))
    ax = axes[0]
    rounds = 300
    for lr, colour in ((1.0, 5), (0.3, 1), (0.1, 0), (0.03, 2)):
        gb = WhiBoEnsembleRegressor.from_preset("gbm", learning_rate=lr, n_estimators=rounds,
                                                random_state=0).fit(X_tr, y_tr)
        mse = [np.mean((y_va - p) ** 2) for p in gb.staged_predict(X_va)]
        ax.plot(range(1, rounds + 1), mse, color=PALETTE[colour], lw=1.5,
                label=f"$\\eta$ = {lr}")
    ax.set_ylim(1.5, 6)
    ax.set_xlabel("boosting round")
    ax.set_ylabel("validation MSE")
    ax.set_title("shrinkage: smaller steps, more rounds, lower error")
    ax.legend(fontsize=7.5)
    ax = axes[1]
    labels = {"gbm": "gbm (TreeBoost)", "xgboost": "xgboost (Newton)", "dart": "dart",
              "lightgbm": "lightgbm (leaf-wise, bins)", "catboost": "catboost (ordered)"}
    names = ["gbm", "xgboost", "dart", "lightgbm", "catboost"]
    scores = []
    for name in names:
        gb = WhiBoEnsembleRegressor.from_preset(name, random_state=0).fit(X_tr, y_tr)
        scores.append(np.mean((y_va - gb.predict(X_va)) ** 2))
    ax.barh(range(len(names)), scores, color=PALETTE[0])
    ax.set_yticks(range(len(names)), [labels[n] for n in names])
    ax.invert_yaxis()
    for i, v in enumerate(scores):
        ax.text(v, i, f" {v:.2f}", va="center", fontsize=8)
    ax.set_xlabel("validation MSE (100 rounds)")
    ax.set_title("presets on the same data")
    save(fig, "gradient_boosting_curves.png")


if __name__ == "__main__":
    decision_boundaries()
    n_estimators_curve()
    adaboost_weights()
    combination_methods()
    ensemble_pruning()
    gradient_boosting_fit()
    gradient_boosting_curves()
