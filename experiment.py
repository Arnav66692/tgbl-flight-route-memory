"""Offline model fitting and validation. No test file is opened here."""

import argparse
import json
import os
import platform
import resource
import time
from hashlib import sha256
from importlib.metadata import version

import lightgbm as lgb
import numpy as np

from fetch import ROOT
from learning import evaluate, examples, fit
from prepare import Panels, days
from protocol import NODES

SOURCE = [
    "protocol.py",
    "prepare.py",
    "learning.py",
    "routes.py",
    "experiment.py",
    "requirements.lock",
    "fetch.py",
]


def digest(path):
    h = sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def provenance():
    return {
        "source": {f: digest(f) for f in SOURCE},
        "python": platform.python_version(),
        "tgb": version("py-tgb"),
        "lightgbm": lgb.__version__,
        "numpy": np.__version__,
        "archive": json.loads((ROOT / "val.meta.json").read_text())["archive_sha256"],
    }


def train(config, seed):
    started = time.monotonic()
    x, names = examples(
        days(train_only=True),
        NODES,
        seed=seed,
        **{k: config[k] for k in ("warmup", "period", "per_day", "width")},
    )
    print("train", seed, "examples", x.shape, "seconds", time.monotonic() - started, flush=True)
    model = fit(
        x,
        names,
        config["width"],
        seed,
        rounds=config["rounds"],
        leaves=config["leaves"],
        objective=config["objective"],
    )
    print("fit", seed, "seconds", time.monotonic() - started, flush=True)
    return model


def train_models(folder, config, seeds):
    models = {}
    for seed in seeds:
        path = folder / f"seed{seed}.txt"
        model = train(config, seed)
        model.save_model(str(path))
        models[f"seed{seed}"] = lgb.Booster(model_file=str(path))
    return models


def score(models, split="val", baselines=False):
    started = time.monotonic()
    with Panels(split) as panels:
        result = evaluate(days(split), NODES, panels, models, split, baselines)
    result["score_seconds"] = time.monotonic() - started
    result["peak_rss_native"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if len(models) > 1:
        vals = [result["mrr"][k] for k in models]
        result["mean"] = float(np.mean(vals))
        result["sample_sd"] = float(np.std(vals, ddof=1))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("label")
    parser.add_argument("--seeds", type=int, choices=[0, 1, 5], default=1)
    parser.add_argument("--warmup", type=int, default=350)
    parser.add_argument("--period", type=int, default=140)
    parser.add_argument("--per-day", type=int, default=240)
    parser.add_argument("--width", type=int, default=10)
    parser.add_argument("--leaves", type=int, default=31)
    parser.add_argument("--rounds", type=int, default=100)
    parser.add_argument("--objective", choices=["binary", "lambdarank"], default="binary")
    parser.add_argument("--baselines", action="store_true")
    config = vars(parser.parse_args())
    os.umask(0o077)
    label = config.pop("label")
    if not label.replace("-", "").replace("_", "").isalnum():
        parser.error("use an alphanumeric experiment identifier")
    folder = ROOT / label
    folder.mkdir()
    start = time.monotonic()
    seeds = list(range(config.pop("seeds")))
    baselines = config.pop("baselines") or not seeds
    evidence = {
        "provenance": provenance(),
        "split": "val",
        "seeds": seeds,
        "config": config,
        "baselines": baselines,
    }
    (folder / "run.json").write_text(json.dumps(evidence, indent=2))
    models = train_models(folder, config, seeds)
    evidence["models"] = {k: digest(folder / (k + ".txt")) for k in models}
    evidence["num_leaves"] = {
        k: sum(t["num_leaves"] for t in model.dump_model()["tree_info"])
        for k, model in models.items()
    }
    evidence["result"] = score(models, baselines=baselines)
    evidence["seconds"] = time.monotonic() - start
    (folder / "validation.json").write_text(json.dumps(evidence, indent=2))
    print(json.dumps(evidence, indent=2), flush=True)


if __name__ == "__main__":
    main()
