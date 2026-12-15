"""Offline, day-atomic tgbl-flight v2 primitives. Never downloads any dataset."""

import csv
import pickle
from dataclasses import dataclass
from io import TextIOWrapper
from itertools import groupby
from pathlib import PurePosixPath

import numpy as np
from tgb.linkproppred.evaluate import Evaluator
from tgb.linkproppred.negative_sampler import NegativeEdgeSampler

SECONDS = 86_400
NODES = 18_143
EDGES = 67_169_570
DATASET = "tgbl-flight"
METRIC = Evaluator(DATASET)


@dataclass(frozen=True)
class Day:
    timestamp: int
    keys: np.ndarray
    counts: np.ndarray
    split: str

    @property
    def day(self):
        return self.timestamp // SECONDS

    def endpoints(self, n):
        return np.divmod(self.keys, n)


def split_limits(size):
    # In sorted timestamps <= linear quantile includes the entire day of
    # the lower order statistic, even when interpolation spans two days.
    return tuple(int((size - 1) * p) for p in (1 - 0.15 - 0.15, 1 - 0.15))


def read_days(binary, n=NODES, size=EDGES, through="val"):
    """Read only time and directed endpoints. Assign IDs in TGB encounter order.

    An unscored boundary row supplies only the timestamp needed to close a day.
    No future node catalog is consulted. Size comes from public metadata.
    """
    if through not in ("train", "val", "test") or not 1 < n < 46341 or size < 3:
        raise ValueError("invalid split or dimensions")
    rows = csv.reader(TextIOWrapper(binary, encoding="utf-8-sig", newline=""))
    header = next(rows)
    if len(header) < 3:
        raise ValueError("expected timestamp, source, destination")
    ids = {}
    train_end, val_end = split_limits(size)
    seen, previous = 0, -1
    for timestamp, group in groupby(rows, key=lambda r: int(r[0])):
        split = "train" if seen <= train_end else "val" if seen <= val_end else "test"
        if (through == "train" and split != "train") or (through == "val" and split == "test"):
            return
        if timestamp // SECONDS <= previous:
            raise ValueError("flight v2 must have one timestamp per day in ascending order")
        previous = timestamp // SECONDS
        pairs = []
        for row in group:
            src = ids.setdefault(row[1], len(ids))
            dst = ids.setdefault(row[2], len(ids))
            if len(ids) > n:
                raise ValueError("node count exceeds v2 dimensions")
            pairs.append(src * n + dst)
        seen += len(pairs)
        if seen > size:
            raise ValueError("excess events")
        keys, counts = np.unique(np.asarray(pairs, dtype=np.int32), return_counts=True)
        yield Day(timestamp, keys, counts.astype(np.int32), split)
    if seen != size or len(ids) != n:
        raise ValueError("incomplete edge stream or inconsistent dimensions")


def member(archive, basename):
    matches = [s for s in archive.namelist() if PurePosixPath(s).name == basename]
    if len(matches) != 1:
        raise ValueError("expected exactly one " + basename)
    return archive.open(matches[0])


class ArrayReader(pickle.Unpickler):
    """Narrow compatibility reader for TGB's trusted numeric NumPy pickles."""

    def find_class(self, module, name):
        normalized = module.replace("numpy.core.", "numpy._core.")
        if (normalized, name) not in {
            ("numpy", "ndarray"),
            ("numpy", "dtype"),
            ("numpy._core.multiarray", "scalar"),
            ("numpy._core.multiarray", "_reconstruct"),
            ("numpy._core.numeric", "_frombuffer"),
        }:
            raise pickle.UnpicklingError("unexpected non-array pickle global")
        return super().find_class(normalized, name)


def read_sampler(archive, split):
    if split not in ("val", "test"):
        raise ValueError("no supplied training negatives")
    with member(archive, f"{DATASET}_{split}_ns_v2.pkl") as binary:
        lookup = ArrayReader(binary).load()
    if type(lookup) is not dict or not lookup:
        raise ValueError("empty or invalid candidate dictionary")
    sampler = NegativeEdgeSampler(DATASET)
    sampler.eval_set[split] = lookup
    return sampler


def query(day, n, sampler):
    """Return a rectangular destination matrix per candidate width, preserving rows."""
    src, dst = day.endpoints(n)
    timestamps = np.full(len(src), day.timestamp, np.int64)
    rows = sampler.query_batch(src, dst, timestamps, split_mode=day.split)
    widths = np.fromiter(map(len, rows), dtype=np.int32)
    if len(rows) != len(src) or (widths == 0).any():
        raise ValueError("incomplete negatives")
    for width in np.unique(widths):
        ix = np.flatnonzero(widths == width)
        neg = np.asarray([rows[i] for i in ix], dtype=np.int32)
        if neg.min() < 0 or neg.max() >= n:
            raise ValueError("invalid candidate ID")
        if (np.diff(np.sort(neg, axis=1), axis=1) == 0).any():
            raise ValueError("negative repeated within query")
        candidate_keys = src[ix, None] * n + neg
        if np.isin(candidate_keys, day.keys, kind="sort").any():
            raise ValueError("negative collides with a same-day positive")
        yield ix, np.column_stack((day.keys[ix], candidate_keys))


def metric(scores, counts):
    """Use official MRR with multiplicities, audit using independent float64 midranks."""
    if (
        scores.ndim != 2
        or scores.shape[1] < 2
        or len(scores) != len(counts)
        or not len(counts)
        or not np.isfinite(scores).all()
        or np.any(counts < 1)
        or not np.issubdtype(counts.dtype, np.integer)
    ):
        raise ValueError("invalid score matrix or edge multiplicities")
    pos, neg = scores[:, :1], scores[:, 1:]
    twice = (neg > pos).sum(axis=1) + (neg >= pos).sum(axis=1)
    expected = np.average(2.0 / (2.0 + twice), weights=counts)
    expanded = np.repeat(scores, counts, axis=0)
    actual = float(
        METRIC.eval(
            {"y_pred_pos": expanded[:, 0], "y_pred_neg": expanded[:, 1:], "eval_metric": ["mrr"]}
        )["mrr"]
    )
    if abs(expected - actual) > 5e-7 or not np.isfinite(actual):
        raise ArithmeticError("TGB MRR audit failed")
    return actual
