"""Plots of component searches."""

from __future__ import annotations

import numpy as np

from ._utils import get_ax, palette, require

FULL = "full"


def _level(entry):
    if "level" in entry:
        return entry["level"]
    return FULL if entry.get("phase", FULL) == FULL else entry["phase"]


def plot_search_history(search, *, ax=None):
    """Fitness of every evaluated algorithm per step of a component search.

    Points are the fitness values of each generation (iteration);
    the lines are the best and mean of each step and the best full fitness
    found so far. Steps evaluated with a surrogate or on a lower fidelity
    (a sample of the data) are drawn in grey: their fitness is not
    comparable with the full one.

    Parameters
    ----------
    search : ComponentSearchCV, BayesianComponentSearchCV or MultiFidelityComponentSearchCV
        Fitted.
    ax : matplotlib Axes, optional

    Returns
    -------
    ax : matplotlib Axes
    """
    history = require(search, "history_", "plot_search_history")
    if not history:
        raise ValueError("The search history is empty.")
    key = "generation" if "generation" in history[0] else "iteration"
    full_color, other_color = palette(1)[0], "#9e9e9e"
    steps, best, mean, so_far = [], [], [], []
    other_steps, other_best = [], []
    seen_other = False
    ax = get_ax(ax, figsize=(7, 4))
    for entry in history:
        step = entry[key]
        fitness = np.asarray(entry["fitness"], dtype=float)
        fitness = fitness[np.isfinite(fitness)]
        full = _level(entry) == FULL
        if len(fitness):
            ax.scatter(np.full(len(fitness), step), fitness, s=10, alpha=0.35,
                       color=full_color if full else other_color, edgecolors="none")
            if full:
                steps.append(step)
                best.append(fitness.max())
                mean.append(fitness.mean())
            else:
                seen_other = True
                other_steps.append(step)
                other_best.append(fitness.max())
        so_far.append((step, entry.get("best_so_far", np.nan)))
    if steps:
        ax.plot(steps, best, marker="o", ms=3, color=full_color, label="best of the step")
        ax.plot(steps, mean, ls="--", color=full_color, lw=1.0, label="mean of the step")
    if seen_other:
        ax.plot(other_steps, other_best, marker="o", ms=3, ls=":", color=other_color,
                label="surrogate / lower fidelity")
    so_far = np.array(so_far, dtype=float)
    finite = np.isfinite(so_far[:, 1])
    if finite.any():
        ax.step(so_far[finite, 0], so_far[finite, 1], where="post", color="black", lw=1.5,
                label="best so far")
    ax.set_xlabel(key)
    ax.set_ylabel("fitness (cross-validated score)")
    ax.xaxis.get_major_locator().set_params(integer=True)
    ax.legend(fontsize="small", frameon=False)
    return ax


def _allele_text(value):
    if value is None:
        return "None"
    if callable(value):
        return getattr(value, "__name__", type(value).__name__)
    return str(value)


def plot_component_frequencies(search, *, top=0.1, sub_problems=None, ax=None):
    """How often each component appears among the best algorithms of a search.

    For every component sub-problem of the search space, the share of each
    component among all evaluated algorithms (grey) and among the best
    ``top`` fraction of them (colour). Components favoured by the search have
    a longer coloured bar. Only evaluations of the full fitness are used when
    there are any.

    Parameters
    ----------
    search : fitted component search
    top : float, default=0.1
        Fraction of the best evaluations (at least one).
    sub_problems : list of str, optional
        Parameter names of the sub-problems to show (default: all component
        sub-problems of ``search_space_``).
    ax : matplotlib Axes, optional

    Returns
    -------
    ax : matplotlib Axes
    """
    if not 0 < top <= 1:
        raise ValueError("top must be in (0, 1].")
    space = require(search, "search_space_", "plot_component_frequencies")
    genes = [g for g in space if g.kind == "component"]
    if sub_problems is not None:
        wanted = list(sub_problems)
        unknown = set(wanted) - {g.name for g in genes}
        if unknown:
            raise ValueError(f"unknown sub-problems: {sorted(unknown)}; the search has "
                             f"{[g.name for g in genes]}.")
        genes = [g for g in genes if g.name in wanted]
    if not genes:
        raise ValueError("The search space has no component sub-problems.")
    log = [e for e in search.evaluations_ if np.isfinite(e.get("score", np.nan))]
    full = [e for e in log if e.get("level", FULL) == FULL]
    log = full or log
    if not log:
        raise ValueError("The search has no finite evaluations.")
    scores = np.array([e["score"] for e in log], dtype=float)
    n_best = max(1, round(top * len(log)))
    best = [log[i] for i in np.argsort(-scores, kind="stable")[:n_best]]

    rows = []  # (sub-problem, component, share among all, share among best)
    for gene in genes:
        values_all = [_allele_text(e.get(gene.name)) for e in log]
        values_best = [_allele_text(e.get(gene.name)) for e in best]
        order = []
        for v in [_allele_text(a) for a in gene.alleles] + values_all:
            if v not in order and v in values_all:
                order.append(v)
        for v in order:
            rows.append((gene.name, v, values_all.count(v) / len(values_all),
                         values_best.count(v) / len(values_best)))

    ax = get_ax(ax, figsize=(7, max(3.0, 0.28 * len(rows) + 0.4 * len(genes) + 1)))
    color = palette(1)[0]
    y, ticks, labels, separators = 0.0, [], [], []
    for i, (gene, component, share_all, share_best) in enumerate(rows):
        if i and rows[i - 1][0] != gene:
            separators.append(y + 0.35)
            y += 0.7
        ax.barh(y - 0.18, share_all, height=0.34, color="#bdbdbd",
                label="all evaluations" if i == 0 else None)
        ax.barh(y + 0.18, share_best, height=0.34, color=color,
                label=f"best {top:.0%} ({n_best})" if i == 0 else None)
        ticks.append(y)
        labels.append(component)
        if i == 0 or rows[i - 1][0] != gene:
            ax.text(1.01, y, gene, transform=ax.get_yaxis_transform(), va="center",
                    fontsize="small", fontweight="bold")
        y += 1.0
    for s in separators:
        ax.axhline(s, color="#e0e0e0", lw=0.8)
    ax.set_yticks(ticks, labels, fontsize="small")
    ax.invert_yaxis()
    ax.set_xlim(0, 1)
    ax.set_xlabel("share of the evaluations")
    ax.legend(fontsize="small", frameon=False, loc="lower right")
    return ax


__all__ = ["plot_component_frequencies", "plot_search_history"]
