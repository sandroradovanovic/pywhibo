"""Figures of the Bayesian network classifier user guide (docs/user_guide/bayes.rst).

Run from the project root::

    PYTHONPATH=src MPLBACKEND=Agg python docs/figures/make_bayes_figures.py

Writes PNGs to docs/_static/figures/bayes/. Deterministic.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.datasets import load_iris
from sklearn.model_selection import cross_val_score

from pywhibo import WhiBoBayesClassifier
from pywhibo.bayes import backoff, dirichlet, equal_frequency, equal_width, laplace, m_estimate, mdl, mle

OUT = Path(__file__).resolve().parents[1] / "_static" / "figures" / "bayes"
OUT.mkdir(parents=True, exist_ok=True)

# Okabe-Ito colour-blind-friendly palette.
PALETTE = ["#0072B2", "#E69F00", "#009E73", "#CC79A7", "#56B4E9", "#D55E00", "#F0E442",
           "#000000"]
plt.rcParams.update({
    "figure.dpi": 120, "savefig.dpi": 120, "font.size": 10, "axes.titlesize": 11,
    "axes.grid": True, "grid.alpha": 0.3, "axes.spines.top": False,
    "axes.spines.right": False, "savefig.bbox": "tight",
})


def save(fig, name):
    fig.savefig(OUT / name)
    plt.close(fig)
    print("wrote", OUT / name)


def iris():
    data = load_iris(as_frame=True)
    X = data.data.rename(columns=lambda c: c.replace(" (cm)", "").replace(" ", "_"))
    return X, data.target.to_numpy(), list(data.target_names)


# ---------------------------------------------------------------------------
# Network structures
# ---------------------------------------------------------------------------


def _draw_network(ax, clf, title):
    names = list(clf.structure_)
    d = len(names)
    angles = np.linspace(np.pi, 0, d)
    pos = {n: (1.6 * np.cos(a), -0.4 + 1.1 * np.sin(a) - 1.4) for n, a in zip(names, angles)}
    pos = {n: (x, y) for n, (x, y) in pos.items()}
    cls = (0.0, 1.0)

    def arrow(a, b, colour, style="-", rad=0.0):
        ax.annotate("", xy=b, xytext=a,
                    arrowprops=dict(arrowstyle="-|>", color=colour, lw=1.2, ls=style,
                                    shrinkA=14, shrinkB=14,
                                    connectionstyle=f"arc3,rad={rad}"))

    aode = bool(clf.super_parents_)
    for name in names:
        parents = clf.structure_[name]
        if parents is None:
            continue
        arrow(cls, pos[name], "0.65")
        if not aode:
            for p in parents:
                arrow(pos[p], pos[name], PALETTE[5], rad=0.25)
    if aode:  # one SPODE drawn: the first super-parent
        sp = names[clf.super_parents_[0]]
        for name in names:
            if name != sp:
                arrow(pos[sp], pos[name], PALETTE[5], style="--", rad=0.25)
    ax.scatter(*cls, s=900, color=PALETTE[1], zorder=3)
    ax.text(*cls, "class", ha="center", va="center", fontsize=8, zorder=4)
    for name in names:
        used = clf.structure_[name] is not None
        ax.scatter(*pos[name], s=900, color=PALETTE[4] if used else "0.85", zorder=3)
        ax.text(*pos[name], name.replace("_", "\n"), ha="center", va="center", fontsize=7,
                zorder=4)
    ax.set_title(title)
    ax.set_xlim(-2.3, 2.3)
    ax.set_ylim(-2.5, 1.6)
    ax.axis("off")


def fig_structures():
    X, y, _ = iris()
    models = [
        ("naive Bayes", dict(structure="naive_bayes")),
        ("selective NB (grey = dropped)", dict(structure="selective_nb")),
        ("TAN", dict(structure="tan")),
        ("KDB (k = 2)", dict(structure="kdb", kdb_k=2)),
        ("FAN (alpha = 0.05)", dict(structure="fan")),
        ("AODE: one of the SPODEs", dict(structure="aode")),
    ]
    fig, axes = plt.subplots(2, 3, figsize=(8, 5.2))
    for ax, (title, params) in zip(axes.ravel(), models):
        clf = WhiBoBayesClassifier(discretization="equal_frequency", n_bins=5, **params)
        _draw_network(ax, clf.fit(X, y), title)
    fig.suptitle("Structures learnt on iris (equal-frequency bins); orange = attribute "
                 "dependencies", fontsize=10)
    fig.tight_layout()
    save(fig, "structures.png")


# ---------------------------------------------------------------------------
# Discretization
# ---------------------------------------------------------------------------


def fig_discretization():
    X, y, labels = iris()
    x = X["petal_length"].to_numpy()
    w = np.ones_like(x)
    cuts = {
        "equal_width (5 bins)": equal_width(x, y, w, 3, n_bins=5),
        "equal_frequency (5 bins)": equal_frequency(x, y, w, 3, n_bins=5),
        "mdl (supervised)": mdl(x, y, w, 3),
    }
    fig, axes = plt.subplots(3, 1, figsize=(7.5, 5.0), sharex=True)
    bins = np.linspace(x.min(), x.max(), 40)
    for ax, (title, c) in zip(axes, cuts.items()):
        ax.hist([x[y == k] for k in range(3)], bins=bins, stacked=True,
                color=PALETTE[:3], label=labels)
        for cut in c:
            ax.axvline(cut, color="k", lw=1.2, ls="--")
        ax.set_title(f"{title}: cuts {', '.join(f'{v:.2f}' for v in c)}", fontsize=9)
        ax.set_ylabel("count")
    axes[0].legend(fontsize=8, frameon=False)
    axes[-1].set_xlabel("iris petal length (cm)")
    fig.tight_layout()
    save(fig, "discretization.png")


def fig_densities():
    rng = np.random.default_rng(0)
    # Class 1 is bimodal: a Gaussian cannot represent it, a kernel density can.
    x0 = rng.normal(0, 1, 300)
    x1 = np.r_[rng.normal(-3, 0.6, 150), rng.normal(3, 0.6, 150)]
    X = pd.DataFrame({"x": np.r_[x0, x1]})
    y = np.r_[np.zeros(300, int), np.ones(300, int)]
    grid = pd.DataFrame({"x": np.linspace(-6, 6, 400)})
    fig, axes = plt.subplots(1, 2, figsize=(8, 3.0), sharey=True)
    for ax, disc in zip(axes, ["gaussian", "kde"]):
        clf = WhiBoBayesClassifier(discretization=disc).fit(X, y)
        for c, colour in enumerate(PALETTE[:2]):
            ax.hist(X["x"][y == c], bins=40, density=True, alpha=0.3, color=colour)
            dens = np.exp(clf._density_term(grid.to_numpy(), 0)[:, c])
            ax.plot(grid["x"], dens, color=colour, lw=1.8, label=f"p(x | class {c})")
        acc = cross_val_score(WhiBoBayesClassifier(discretization=disc), X, y, cv=5).mean()
        ax.set_title(f'discretization="{disc}"  (CV acc. {acc:.2f})')
        ax.set_xlabel("x")
    axes[0].set_ylabel("density")
    axes[0].legend(fontsize=8, frameon=False)
    fig.tight_layout()
    save(fig, "densities.png")


# ---------------------------------------------------------------------------
# Parameter estimation
# ---------------------------------------------------------------------------


def fig_smoothing():
    # One parent configuration with few cases: counts of a 4-valued attribute.
    counts = np.array([[[3.0, 1.0, 0.0, 0.0]]])
    class_conditional = np.array([[0.1, 0.2, 0.3, 0.4]])  # P(x | c) of the backoff prior
    marginal = np.array([0.25, 0.25, 0.25, 0.25])
    estimates = {
        "mle": mle(counts),
        "laplace": laplace(counts),
        "dirichlet a=0.1": dirichlet(counts, alpha=0.1),
        "m_estimate m=2": m_estimate(counts, marginal=marginal, m=2.0),
        "backoff n0=5": backoff(counts, class_conditional=class_conditional, n0=5.0),
    }
    fig, ax = plt.subplots(figsize=(7.5, 3.0))
    width = 0.16
    xs = np.arange(4)
    for i, (name, p) in enumerate(estimates.items()):
        ax.bar(xs + (i - 2) * width, p[0, 0], width, label=name, color=PALETTE[i])
    ax.plot(xs, class_conditional[0], "k_", ms=28, mew=2, label="P(x | c) (backoff target)")
    ax.set_xticks(xs, [f"x = v{v}  (N = {int(n)})" for v, n in enumerate(counts[0, 0])])
    ax.set_ylabel("estimated P(x | c, parents)")
    ax.set_title("Estimates from 4 cases in one parent configuration")
    ax.legend(fontsize=8, frameon=False, ncol=2)
    fig.tight_layout()
    save(fig, "smoothing.png")


# ---------------------------------------------------------------------------
# Mixed data
# ---------------------------------------------------------------------------


def mixed_data(n=1000, seed=0):
    rng = np.random.default_rng(seed)
    df = pd.DataFrame({
        "colour": rng.choice(["red", "green", "blue"], n),
        "size": rng.choice(["S", "M", "L"], n),
        "age": rng.integers(18, 80, n).astype(float),
        "income": rng.lognormal(10, 0.5, n).round(-2),
    })
    y = (((df["colour"] == "red") & (df["age"] < 40))
         | ((df["colour"] == "blue") & (df["age"] >= 60))
         | ((df["size"] == "L") & (df["income"] > 30000))).astype(int).to_numpy()
    return df, y


def fig_mixed():
    df, y = mixed_data()
    rows = []
    for structure in ["naive_bayes", "tan", "kdb", "aode"]:
        for disc in ["gaussian", "kde", "mdl", "equal_frequency"]:
            clf = WhiBoBayesClassifier(structure=structure, discretization=disc)
            rows.append((structure, disc, cross_val_score(clf, df, y, cv=5).mean()))
    res = pd.DataFrame(rows, columns=["structure", "discretization", "accuracy"])
    table = res.pivot(index="structure", columns="discretization", values="accuracy")
    table = table.loc[["naive_bayes", "tan", "kdb", "aode"],
                      ["gaussian", "kde", "mdl", "equal_frequency"]]
    fig, ax = plt.subplots(figsize=(7.5, 3.2))
    width = 0.2
    xs = np.arange(len(table.index))
    for i, disc in enumerate(table.columns):
        ax.bar(xs + (i - 1.5) * width, table[disc], width, label=disc, color=PALETTE[i])
    ax.set_xticks(xs, table.index)
    ax.set_ylim(0.6, 1.01)
    ax.set_ylabel("5-fold CV accuracy")
    ax.set_title("Mixed data with colour x age and size x income interactions")
    ax.legend(title="discretization", fontsize=8, title_fontsize=8, frameon=False, ncol=4,
              loc="upper center", bbox_to_anchor=(0.5, -0.1))
    fig.tight_layout()
    save(fig, "mixed_data.png")
    print(table.round(3))


if __name__ == "__main__":
    fig_structures()
    fig_discretization()
    fig_densities()
    fig_smoothing()
    fig_mixed()
