"""Freeze a five-seed validation result, then evaluate those exact models once."""

import argparse
import json
import os

import lightgbm as lgb

from experiment import digest, provenance, score
from fetch import ROOT
from prepare import prepare

FROZEN = ROOT / "frozen.json"
STARTED = ROOT / "final-started.json"
COMPLETE = ROOT / "final.json"


def verify_frozen(record):
    val = record["validation"]
    if val["split"] != "val" or val["seeds"] != list(range(5)):
        raise ValueError("need five validation runs")
    if val["provenance"] != provenance() or record["driver"] != digest("finalize.py"):
        raise ValueError("environment, data or code changed since validation and freeze")
    names = {f"seed{i}" for i in range(5)}
    if set(val["models"]) != names or not names.issubset(val["result"]["mrr"]):
        raise ValueError("incomplete run set")
    models = {}
    for name in sorted(names):
        path = ROOT / record["label"] / (name + ".txt")
        if digest(path) != val["models"][name]:
            raise ValueError("selected model changed")
        models[name] = lgb.Booster(model_file=str(path))
    return models


def freeze(label):
    if not label.replace("-", "").replace("_", "").isalnum():
        raise ValueError("invalid validation identifier")
    val = json.loads((ROOT / label / "validation.json").read_text())
    record = {"validation": val, "label": label, "driver": digest("finalize.py")}
    verify_frozen(record)
    with FROZEN.open("x") as f:
        json.dump(record, f, indent=2)
    print("Frozen model set SHA256", digest(FROZEN))


def final(expected):
    if STARTED.exists() or COMPLETE.exists():
        raise ValueError("final evaluation already started")
    if digest(FROZEN) != expected:
        raise ValueError("incorrect frozen digest")
    record = json.loads(FROZEN.read_text())
    models = verify_frozen(record)
    prepare("test")
    if digest(FROZEN) != expected:
        raise ValueError("frozen selection changed")
    # Ensure the training and validation history is byte-identical.
    with (ROOT / "val.days").open("rb") as prefix, (ROOT / "test.days").open("rb") as all_days:
        for part in iter(lambda: prefix.read(1 << 20), b""):
            if part != all_days.read(len(part)):
                raise ValueError("history differs from validation")
    with STARTED.open("x") as f:
        json.dump({"frozen": expected}, f)
    result = score(models, "test", baselines=False)
    report = {"frozen": expected, "split": "test", "result": result}
    with COMPLETE.open("x") as f:
        json.dump(report, f, indent=2)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_mutually_exclusive_group(required=True)
    actions.add_argument("--freeze", metavar="VALIDATION_LABEL")
    actions.add_argument("--final", metavar="FROZEN_SHA256")
    args = parser.parse_args()
    if args.freeze:
        freeze(args.freeze)
    else:
        final(args.final)
