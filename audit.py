"""Offline consistency checks on public aggregate evidence, independent of private data."""

import argparse
import json
from hashlib import sha256
from math import isclose, isfinite
from pathlib import Path
from statistics import mean, stdev


def require(check, message):
    if not check:
        raise ValueError(message)


def digest(path):
    return sha256(Path(path).read_bytes()).hexdigest()


def stats(result):
    scores = [result["mrr"][f"seed{i}"] for i in range(5)]
    require(all(isfinite(x) and 0 < x <= 1 for x in scores), "invalid MRR")
    for key, computed in (("mean", mean(scores)), ("sample_sd", stdev(scores))):
        require(isclose(result[key], computed, rel_tol=0, abs_tol=1e-14), "inconsistent " + key)
    return mean(scores), stdev(scores)


def audit(folder, final=False):
    frozen = folder / "frozen.json"
    entry = json.loads(frozen.read_text())
    val = entry["validation"]
    require(val["seeds"] == list(range(5)) and val["split"] == "val", "unexpected seed set")
    require(
        val["result"]["events"] == 10_099_015 and val["result"]["days"] == 179,
        "incomplete validation",
    )
    for name, fingerprint in val["provenance"]["source"].items():
        require(digest(name) == fingerprint, "source mismatch for " + name)
    require(entry["driver"] == digest("finalize.py"), "final evaluation driver changed")
    require(set(val["models"]) == {f"seed{i}" for i in range(5)}, "model set mismatch")
    print("Validation mean and sample SD", *stats(val["result"]))
    print("Frozen SHA-256", digest(frozen))
    if final:
        report = json.loads((folder / "final.json").read_text())
        require(
            report["split"] == "test" and report["frozen"] == digest(frozen),
            "final evaluation has a different freeze",
        )
        require(
            report["result"]["events"] + val["result"]["events"] + 47_043_612 == 67_169_570,
            "event count mismatch",
        )
        require(set(report["result"]["mrr"]) == set(val["models"]), "unexpected final methods")
        print("Test mean and sample SD", *stats(report["result"]))
    print("Aggregate evidence is consistent. No leaderboard rank was checked by this script.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", type=Path, default=Path("evidence"))
    parser.add_argument("--final", action="store_true")
    args = parser.parse_args()
    audit(args.folder, args.final)
