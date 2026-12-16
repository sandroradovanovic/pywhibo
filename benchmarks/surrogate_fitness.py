"""Benchmark: surrogate fitness in the evolutionary design of decision trees.

Two experiments on :class:`~pywhibo.WhiBoTreeClassifier`:

1. **Rank fidelity.** Random algorithms from the component catalogue are
   evaluated with the full fitness (10-fold CV on all data) and with each
   surrogate. Spearman / Kendall rank correlation with the full fitness,
   overlap of the top 5 and the cost of one evaluation tell how good and how
   cheap each surrogate is.
2. **Search.** :class:`~pywhibo.ComponentSearchCV` runs on 70 % of the data
   with each surrogate configuration; search time, number of full and
   surrogate evaluations and the accuracy of the designed tree on the
   remaining 30 % are compared with a search that uses only the full fitness.

Datasets: scikit-learn's built-in ones and, if ``--data-dir`` holds them,
some UCI datasets as headerless CSV files with the class in the last column
(mirrored at https://github.com/jbrownlee/Datasets).

Usage::

    python benchmarks/surrogate_fitness.py --data-dir data --out results
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import kendalltau, spearmanr
from sklearn.datasets import load_breast_cancer, load_digits, load_wine
from sklearn.model_selection import train_test_split

from pywhibo import (
    ComponentSearchCV,
    FitnessEvaluator,
    FitnessSurrogate,
    WhiBoTreeClassifier,
    search_space_from_catalogue,
)

UCI = {
    "banknote": "banknote_authentication.csv",
    "pima": "pima-indians-diabetes.csv",
    "ionosphere": "ionosphere.csv",
    "sonar": "sonar.csv",
    "wine-quality-white": "winequality-white.csv",
}

# Surrogates compared (label -> FitnessSurrogate). Full fitness: 10-fold CV.
SURROGATES = {
    "sample30": FitnessSurrogate(sample_size=0.3),
    "cv3": FitnessSurrogate(cv=3),
    "holdout30": FitnessSurrogate(test_size=0.3),
    "sample30_cv3": FitnessSurrogate(sample_size=0.3, cv=3),
    "sample50_holdout": FitnessSurrogate(sample_size=0.5, test_size=0.3),
}

# Search configurations: ComponentSearchCV keyword arguments.
CONFIGS = {
    "full": {},
    "sample30 (50%)": dict(surrogate_generations=0.5, surrogate_size=0.3),
    "cv3 (50%)": dict(surrogate=SURROGATES["cv3"], surrogate_generations=0.5),
    "holdout30 (50%)": dict(surrogate=SURROGATES["holdout30"], surrogate_generations=0.5),
    "sample30_cv3 (50%)": dict(surrogate=SURROGATES["sample30_cv3"],
                               surrogate_generations=0.5),
    "schedule": dict(surrogate=[SURROGATES["sample50_holdout"], SURROGATES["cv3"]],
                     surrogate_generations=[0.35, 0.35]),
    "sample30_cv3 (all) + top-k": dict(surrogate=SURROGATES["sample30_cv3"],
                                       surrogate_generations=1.0),
}


def load_datasets(data_dir, names=None):
    data = {
        "breast_cancer": load_breast_cancer(return_X_y=True),
        "wine": load_wine(return_X_y=True),
        "digits": load_digits(return_X_y=True),
    }
    if data_dir is not None:
        for name, file in UCI.items():
            path = Path(data_dir) / file
            if path.exists():
                frame = pd.read_csv(path, header=None)
                X = frame.iloc[:, :-1].to_numpy(dtype=float)
                y = pd.factorize(frame.iloc[:, -1])[0]
                data[name] = (X, y)
    if names:
        data = {k: v for k, v in data.items() if k in names}
    return data


def space(exclude):
    return search_space_from_catalogue(WhiBoTreeClassifier(), exclude=exclude)


def rank_fidelity(X, y, genes, n_algorithms, seed, n_jobs):
    """Rank correlation of each surrogate with the full fitness."""
    # random algorithms drawn and decoded as the search does it
    helper = ComponentSearchCV(WhiBoTreeClassifier(), search_space=genes)
    helper.search_space_ = genes
    rng = np.random.default_rng(seed)
    cands = list(dict.fromkeys(helper._random_chromosome(rng) for _ in range(n_algorithms)))
    ev = FitnessEvaluator(WhiBoTreeClassifier(), scoring=None, cv=10, classifier=True,
                          clusterer=False, surrogates=SURROGATES, n_jobs=n_jobs, seed=seed)
    full = ev.evaluate(cands, helper._decode, X, y, 0)
    rows = []
    t_full = ev.time_by_level()["full"]
    top_full = set(np.argsort(-full)[:5])
    for label in SURROGATES:
        s = ev.evaluate(cands, helper._decode, X, y, 0, label)
        ok = np.isfinite(full) & np.isfinite(s)
        t = ev.time_by_level()[label]
        rows.append(dict(
            surrogate=label,
            spearman=spearmanr(full[ok], s[ok]).statistic,
            kendall=kendalltau(full[ok], s[ok]).statistic,
            top5_overlap=len(top_full & set(np.argsort(-s)[:5])) / 5,
            regret_top1=float(full[np.argmax(s)] - full.max()),
            relative_cost=t / t_full,
        ))
    return pd.DataFrame(rows), len(cands)


def run_search(X, y, genes, config, seed, n_jobs, population_size, n_generations):
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.3, stratify=y,
                                              random_state=seed)
    search = ComponentSearchCV(WhiBoTreeClassifier(), search_space=genes, cv=10,
                               population_size=population_size, n_generations=n_generations,
                               n_jobs=n_jobs, random_state=seed, **config)
    start = time.perf_counter()
    search.fit(X_tr, y_tr)
    elapsed = time.perf_counter() - start
    return dict(
        time=elapsed,
        fitness_time=sum(search.evaluation_time_.values()),
        n_full=search.n_full_evaluations_,
        n_surrogate=search.n_evaluations_ - search.n_full_evaluations_,
        best_cv=search.best_score_,
        test_accuracy=search.score(X_te, y_te),
        best=json.dumps(search.best_params_, default=str),
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data-dir", default=None)
    parser.add_argument("--out", default="surrogate_results")
    parser.add_argument("--datasets", nargs="*", default=None)
    parser.add_argument("--seeds", type=int, default=3)
    parser.add_argument("--n-algorithms", type=int, default=40)
    parser.add_argument("--population-size", type=int, default=15)
    parser.add_argument("--n-generations", type=int, default=20)
    parser.add_argument("--exclude", nargs="*", default=["oblique_split"],
                        help="sub-problems left out of the catalogue search space")
    parser.add_argument("--n-jobs", type=int, default=-1)
    parser.add_argument("--skip-fidelity", action="store_true")
    parser.add_argument("--skip-search", action="store_true")
    args = parser.parse_args(argv)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    genes = space(args.exclude)
    datasets = load_datasets(args.data_dir, args.datasets)
    fidelity, searches = [], []
    for name, (X, y) in datasets.items():
        print(f"== {name}: {X.shape[0]} x {X.shape[1]}, {len(np.unique(y))} classes", flush=True)
        if not args.skip_fidelity:
            for seed in range(args.seeds):
                frame, n = rank_fidelity(X, y, genes, args.n_algorithms, seed, args.n_jobs)
                frame.insert(0, "seed", seed)
                frame.insert(0, "dataset", name)
                fidelity.append(frame)
            pd.concat(fidelity).to_csv(out / "fidelity.csv", index=False)
            print(pd.concat(fidelity).query("dataset == @name").groupby("surrogate").mean(
                numeric_only=True).round(3).drop(columns="seed"), flush=True)
        if not args.skip_search:
            for seed in range(args.seeds):
                for label, config in CONFIGS.items():
                    row = run_search(X, y, genes, config, seed, args.n_jobs,
                                     args.population_size, args.n_generations)
                    searches.append(dict(dataset=name, seed=seed, config=label, **row))
                    print(f"  seed {seed} {label:28s} time={row['time']:7.1f}s "
                          f"full={row['n_full']:4d} surrogate={row['n_surrogate']:4d} "
                          f"cv={row['best_cv']:.4f} test={row['test_accuracy']:.4f}",
                          flush=True)
                pd.DataFrame(searches).to_csv(out / "search.csv", index=False)
    if searches:
        frame = pd.DataFrame(searches)
        base = frame[frame.config == "full"].set_index(["dataset", "seed"])
        frame["time_vs_full"] = [
            r.time / base.loc[(r.dataset, r.seed), "time"] for r in frame.itertuples()]
        frame["test_vs_full"] = [
            r.test_accuracy - base.loc[(r.dataset, r.seed), "test_accuracy"]
            for r in frame.itertuples()]
        frame.to_csv(out / "search.csv", index=False)
        summary = frame.groupby("config", sort=False)[
            ["time_vs_full", "test_vs_full", "n_full", "n_surrogate"]].mean()
        print(summary.round(3))
        summary.to_csv(out / "search_summary.csv")
    if fidelity:
        summary = pd.concat(fidelity).groupby("surrogate", sort=False).mean(
            numeric_only=True).drop(columns="seed")
        print(summary.round(3))
        summary.to_csv(out / "fidelity_summary.csv")


if __name__ == "__main__":
    main()
