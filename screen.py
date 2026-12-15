"""Five fictional repetitions with filtered history/random samples, never TGB scores."""

import json
from itertools import groupby
from statistics import mean, stdev

import numpy as np

from learning import evaluate, examples, fit, historical, sample
from protocol import SECONDS, Day
from trial import fixture


def run(seed, pattern):
    n = 48
    days = []
    for ts, rows in groupby(fixture(seed, pattern), lambda edge: edge[0]):
        keys, counts = np.unique(
            np.array([s * n + d for _, s, d in rows], np.int32), return_counts=True
        )
        days.append(Day(ts, keys, counts, "train" if ts < 42 * SECONDS else "val"))
    x, names = examples(days[:42], n, warmup=14, period=14, per_day=50, width=8, seed=seed)
    models = {
        kind: fit(x, names, 8, seed, rounds=50, objective=kind, threads=2)
        for kind in ("binary", "lambdarank")
    }
    history = historical(np.unique(np.concatenate([d.keys for d in days[:42]])), n)
    rng = np.random.default_rng(777 + seed)

    def panels(d):
        ix = np.arange(len(d.keys))
        yield ix, sample(d.keys, n, history, rng, 8, ix)

    return evaluate(days, n, panels, models)["mrr"]


if __name__ == "__main__":
    results = {}
    for key, pattern in [("weekly", True), ("random", False), ("shift", "shift")]:
        runs = [run(seed, pattern) for seed in range(5)]
        results[key] = {}
        for model in runs[0]:
            values = [r[model] for r in runs]
            results[key][model] = {"mean": mean(values), "sd": stdev(values), "runs": values}
    print(json.dumps({"synthetic": results}, indent=2))
