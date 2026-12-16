"""Benchmark: Bayesian optimization vs. the genetic algorithm for decision trees.

:class:`~pywhibo.BayesianComponentSearchCV` and :class:`~pywhibo.ComponentSearchCV`
design a :class:`~pywhibo.WhiBoTreeClassifier` from the component catalogue on
70 % of each dataset (full fitness: 10-fold CV, re-drawn in every step). The
designed tree is scored on the remaining 30 %. Compared per run: accuracy on
the held-out 30 %, the CV fitness of the chosen algorithm, the number of
fitness evaluations, search time, and the best CV fitness observed after a
given number of evaluations (an anytime curve; optimistic, as it is the
maximum of noisy estimates).

Runs are independent processes (``--processes``), each with ``n_jobs=1``, so
times are comparable.

Datasets: scikit-learn's built-in ones and, if ``--data-dir`` holds them, UCI
datasets as headerless CSV files with the class in the last column (mirrored
at https://github.com/jbrownlee/Datasets).

Usage::

    python benchmarks/bayesian_vs_ga.py --data-dir data --out results --seeds 3
"""

from __future__ import annotations

import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.datasets import load_breast_cancer, load_digits, load_wine
from sklearn.model_selection import train_test_split

from pywhibo import (
    BayesianComponentSearchCV,
    ComponentSearchCV,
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

# label -> (search class, keyword arguments). GA 10 x 10 uses ~95 full
# evaluations; BO n_iter=90 plus max(3, 90 // 20) = 4 final re-checks is ~94.
CONFIGS = {
    "ga_10x10": (ComponentSearchCV, dict(population_size=10, n_generations=10)),
    "bo_rf_90": (BayesianComponentSearchCV, dict(n_iter=90, n_initial_points=10)),
    "bo_rf_45": (BayesianComponentSearchCV, dict(n_iter=45, n_initial_points=10)),
    "bo_eips_90": (BayesianComponentSearchCV, dict(n_iter=90, n_initial_points=10,
                                                   acquisition="ei_per_second")),
    "bo_gp_90": (BayesianComponentSearchCV, dict(n_iter=90, n_initial_points=10,
                                                 model="gaussian_process")),
    "bo_rf_90_cv3": (BayesianComponentSearchCV, dict(
        n_iter=90, n_initial_points=10, surrogate=FitnessSurrogate(cv=3),
        surrogate_iterations=0.5)),
}

CHECKPOINTS = (10, 25, 45, 90)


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


def anytime(evaluations):
    """Best full CV fitness observed after each checkpoint number of evaluations."""
    scores = [e["score"] for e in evaluations if e["level"] == "full" and not e["final"]]
    best = np.maximum.accumulate(scores) if scores else np.array([])
    return {f"best_at_{k}": (float(best[k - 1]) if len(best) >= k else np.nan)
            for k in CHECKPOINTS}


def run(dataset, X, y, label, seed, exclude):
    cls, config = CONFIGS[label]
    genes = search_space_from_catalogue(WhiBoTreeClassifier(), exclude=exclude)
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.3, stratify=y,
                                              random_state=seed)
    search = cls(WhiBoTreeClassifier(), search_space=genes, cv=10, n_jobs=1,
                 random_state=seed, **config)
    start = time.perf_counter()
    search.fit(X_tr, y_tr)
    elapsed = time.perf_counter() - start
    fitness_time = sum(search.evaluation_time_.values())
    return dict(
        dataset=dataset, seed=seed, config=label,
        time=elapsed,
        overhead=elapsed - fitness_time,
        n_evaluations=search.n_evaluations_,
        n_full=search.n_full_evaluations_,
        best_cv=search.best_score_,
        test_accuracy=search.score(X_te, y_te),
        best=json.dumps(search.best_params_, default=str),
        **anytime(search.evaluations_),
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data-dir", default=None)
    parser.add_argument("--out", default="bo_results")
    parser.add_argument("--datasets", nargs="*", default=None)
    parser.add_argument("--configs", nargs="*", default=list(CONFIGS))
    parser.add_argument("--seeds", type=int, nargs="*", default=[0, 1, 2])
    parser.add_argument("--exclude", nargs="*", default=["oblique_split"],
                        help="sub-problems left out of the catalogue search space")
    parser.add_argument("--processes", type=int, default=4)
    args = parser.parse_args(argv)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    path = out / "runs.csv"
    done = pd.read_csv(path) if path.exists() else pd.DataFrame()
    finished = set() if done.empty else set(zip(done.dataset, done.seed, done.config))
    datasets = load_datasets(args.data_dir, args.datasets)
    jobs = [(name, seed, label) for name in datasets for seed in args.seeds
            for label in args.configs if (name, seed, label) not in finished]
    rows = done.to_dict("records")
    with ProcessPoolExecutor(args.processes) as pool:
        futures = {pool.submit(run, name, *datasets[name], label, seed, args.exclude):
                   (name, seed, label) for name, seed, label in jobs}
        for future in as_completed(futures):
            row = future.result()
            rows.append(row)
            pd.DataFrame(rows).to_csv(path, index=False)
            print(f"{row['dataset']:14s} seed {row['seed']} {row['config']:13s} "
                  f"time={row['time']:7.1f}s evals={row['n_evaluations']:3d} "
                  f"cv={row['best_cv']:.4f} test={row['test_accuracy']:.4f}", flush=True)
    summarize(pd.DataFrame(rows), out)


def summarize(frame, out):
    base = frame[frame.config == "ga_10x10"].set_index(["dataset", "seed"])
    keyed = frame.set_index(["dataset", "seed"]).index
    ok = keyed.isin(base.index)
    frame = frame[ok].copy()
    ref = base.loc[frame.set_index(["dataset", "seed"]).index]
    frame["test_vs_ga"] = frame.test_accuracy.to_numpy() - ref.test_accuracy.to_numpy()
    frame["time_vs_ga"] = frame.time.to_numpy() / ref.time.to_numpy()
    frame["win"] = np.sign(frame.test_vs_ga.round(10))
    cols = ["test_accuracy", "test_vs_ga", "best_cv", "time_vs_ga", "time", "overhead",
            "n_full", "n_evaluations"] + [f"best_at_{k}" for k in CHECKPOINTS]
    summary = frame.groupby("config", sort=False)[cols].mean()
    summary["median_time_vs_ga"] = frame.groupby("config", sort=False).time_vs_ga.median()
    summary["wins/ties/losses"] = frame.groupby("config", sort=False).win.apply(
        lambda w: f"{(w > 0).sum()}/{(w == 0).sum()}/{(w < 0).sum()}")
    summary["runs"] = frame.groupby("config", sort=False).size()
    summary.to_csv(out / "summary.csv")
    per_dataset = frame.pivot_table(index="dataset", columns="config",
                                    values=["test_accuracy", "best_cv", "time"], aggfunc="mean")
    per_dataset.to_csv(out / "per_dataset.csv")
    with pd.option_context("display.width", 200, "display.max_columns", 30):
        print(summary.round(3))
        print(per_dataset.round(3))
    return summary


if __name__ == "__main__":
    main()
