"""Plots of component experiments."""

from __future__ import annotations

import numpy as np

from ._utils import get_ax


def _order(results):
    """Algorithm indices by total points, then mean score (as ``ranking()``)."""
    mean = np.nanmean(results.mean_scores, axis=0)
    return np.lexsort((-mean, -np.asarray(results.total_points)))


def plot_points(results, *, top=None, cmap="RdYlGn", ax=None):
    """Win/draw/loss points of a component experiment per algorithm and dataset.

    Each cell holds the points of an algorithm on a dataset (2 per significant
    win, 1 per draw, 0 per significant loss against every other algorithm),
    coloured from the fewest to the most possible points. Algorithms are
    sorted by their total points, shown in their labels.

    Parameters
    ----------
    results : ComponentExperimentResults
        From :func:`~pywhibo.run_component_experiment`.
    top : int, optional
        Show only the ``top`` best algorithms.
    cmap : str, default="RdYlGn"
    ax : matplotlib Axes, optional

    Returns
    -------
    ax : matplotlib Axes
    """
    points = np.asarray(results.points, dtype=float)
    order = _order(results)
    if top is not None:
        order = order[: int(top)]
    shown = points[:, order].T  # algorithms x datasets
    a, d = shown.shape
    most = 2 * (points.shape[1] - 1)
    ax = get_ax(ax, figsize=(max(4.0, 0.9 * d + 3.5), max(2.5, 0.32 * a + 1.5)))
    image = ax.imshow(shown, cmap=cmap, vmin=0, vmax=max(most, 1), aspect="auto")
    ax.figure.colorbar(image, ax=ax, label="points")
    if a * d <= 400:
        for i in range(a):
            for j in range(d):
                value = shown[i, j]
                ax.text(j, i, f"{value:g}", ha="center", va="center", fontsize="x-small",
                        color="white" if abs(value - most / 2) > 0.35 * most else "black")
    total = np.asarray(results.total_points)[order]
    ax.set_yticks(range(a), [f"{results.names[i]}  ({t:g})" for i, t in zip(order, total)],
                  fontsize="small")
    ax.set_xticks(range(d), results.datasets, rotation=30 if d > 4 else 0,
                  ha="right" if d > 4 else "center", fontsize="small")
    ax.set_title("points per dataset (total)", fontsize="medium")
    return ax


def nemenyi_critical_difference(n_algorithms, n_datasets, alpha=0.05):
    """Critical difference of average ranks of the Nemenyi test (Demšar, 2006).

    ``q_alpha * sqrt(k (k + 1) / (6 N))`` with ``q_alpha`` the studentized range
    quantile divided by ``sqrt(2)``.
    """
    from scipy.stats import studentized_range

    k, n = int(n_algorithms), int(n_datasets)
    if k < 2 or n < 1:
        raise ValueError("Needs at least two algorithms and one dataset.")
    q = studentized_range.ppf(1.0 - alpha, k, np.inf) / np.sqrt(2.0)
    return float(q * np.sqrt(k * (k + 1) / (6.0 * n)))


def _cliques(ranks, cd):
    """Maximal groups of consecutive algorithms (by rank) whose ranks differ by less than cd."""
    out, reach = [], -1
    for i in range(len(ranks)):
        j = i
        while j + 1 < len(ranks) and ranks[j + 1] - ranks[i] < cd:
            j += 1
        if j > i and j > reach:
            out.append((i, j))
            reach = j
    return out


def plot_critical_difference(results, *, names=None, alpha=0.05, greater_is_better=True,
                             ax=None):
    """Critical-difference diagram of average ranks over datasets (Demšar, 2006).

    Algorithms are ranked on every dataset (1 = best, ties share the average
    rank); the axis shows their average ranks. A bar joins algorithms whose
    average ranks differ by less than the Nemenyi critical difference (CD),
    i.e. that are not significantly different at ``alpha``. The title gives
    the p-value of the Friedman test.

    Parameters
    ----------
    results : ComponentExperimentResults or array-like of shape (n_datasets, n_algorithms)
        Experiment results (their ``mean_scores`` are ranked) or a score matrix.
    names : list of str, optional
        Algorithm names; the results' names by default.
    alpha : float, default=0.05
    greater_is_better : bool, default=True
        Whether a higher score is better (accuracy) or worse (error).
    ax : matplotlib Axes, optional

    Returns
    -------
    ax : matplotlib Axes
    """
    from scipy.stats import friedmanchisquare, rankdata

    if hasattr(results, "mean_scores"):
        scores = np.asarray(results.mean_scores, dtype=float)
        names = list(results.names) if names is None else list(names)
    else:
        scores = np.asarray(results, dtype=float)
        names = ([f"algorithm {i}" for i in range(scores.shape[1])] if names is None
                 else list(names))
    if scores.ndim != 2:
        raise ValueError("scores must be a (n_datasets, n_algorithms) matrix.")
    n, k = scores.shape
    if n < 2 or k < 2:
        raise ValueError(f"Needs at least two datasets and two algorithms; got {n} and {k}.")
    if len(names) != k:
        raise ValueError(f"names has {len(names)} entries; expected {k}.")
    ranks = rankdata(-scores if greater_is_better else scores, axis=1).mean(axis=0)
    cd = nemenyi_critical_difference(k, n, alpha)
    order = np.argsort(ranks, kind="stable")
    sorted_ranks = ranks[order]
    cliques = _cliques(sorted_ranks, cd)
    p_value = friedmanchisquare(*scores.T).pvalue if k >= 3 else np.nan

    n_left = (k + 1) // 2
    height = max(2.2, 0.32 * n_left + 0.18 * len(cliques) + 1.4)
    ax = get_ax(ax, figsize=(9, height))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_axis_off()

    def x_of(rank):
        return 0.25 + 0.5 * (rank - 1) / (k - 1)

    axis_y = 0.80
    ax.plot([x_of(1), x_of(k)], [axis_y, axis_y], color="black", lw=1.0)
    for r in range(1, k + 1):
        ax.plot([x_of(r)] * 2, [axis_y, axis_y + 0.03], color="black", lw=1.0)
        ax.text(x_of(r), axis_y + 0.05, str(r), ha="center", va="bottom", fontsize="small")
    cd_end = min(1 + cd, k)
    ax.plot([x_of(1), x_of(cd_end)], [0.97, 0.97], color="black", lw=1.5)
    for r in (1, cd_end):
        ax.plot([x_of(r)] * 2, [0.955, 0.985], color="black", lw=1.0)
    ax.text(x_of(cd_end) + 0.01, 0.97, f"CD = {cd:.2f}", va="center", fontsize="small")

    gap = 0.045
    bottom_cliques = axis_y - 0.03 - gap * len(cliques)
    for c, (i, j) in enumerate(cliques):
        y = axis_y - 0.03 - gap * c
        ax.plot([x_of(sorted_ranks[i]) - 0.005, x_of(sorted_ranks[j]) + 0.005], [y, y],
                color="black", lw=3.0, solid_capstyle="round")
    start = bottom_cliques - 0.05
    step = (start - 0.03) / max(n_left, 1)
    for position, a in enumerate(order):
        rank = ranks[a]
        left = position < n_left
        row = position if left else k - 1 - position
        y = start - step * row
        x_end = 0.22 if left else 0.78
        ax.plot([x_of(rank), x_of(rank), x_end], [axis_y, y, y], color="black", lw=0.8)
        ax.text(x_end + (-0.01 if left else 0.01), y, f"{names[a]} ({rank:.2f})",
                ha="right" if left else "left", va="center", fontsize="small")
    title = f"Friedman p = {p_value:.3g}" if np.isfinite(p_value) else ""
    title += f"{'; ' if title else ''}Nemenyi CD at α = {alpha:g}"
    ax.set_title(title, fontsize="medium")
    return ax


__all__ = ["nemenyi_critical_difference", "plot_critical_difference", "plot_points"]
