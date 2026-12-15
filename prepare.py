"""Build private, aggregated daily streams for a TGB split. Validation only by default."""

import json
import os
import time
from collections import Counter
from itertools import islice
from struct import Struct
from zipfile import ZipFile

import numpy as np

from fetch import ARCHIVE, ROOT, verify
from protocol import DATASET, NODES, Day, member, query, read_days, read_sampler

HEADER = Struct("<qii")
ORDER = ("train", "val", "test")


def cache_days(z, through):
    path = ROOT / (through + ".days")
    temporary = path.with_suffix(".days.pending")
    stats = {s: Counter() for s in ORDER[: ORDER.index(through) + 1]}
    with member(z, DATASET + "_edgelist_v2.csv") as stream, temporary.open("wb") as out:
        for i, day in enumerate(read_days(stream, through=through)):
            s = stats[day.split]
            s["days"] += 1
            s["edges"] += int(day.counts.sum())
            s["pairs"] += len(day.keys)
            s["max_daily_pairs"] = max(s["max_daily_pairs"], len(day.keys))
            out.write(HEADER.pack(day.timestamp, ORDER.index(day.split), len(day.keys)))
            out.write(day.keys.astype("<i4", copy=False).tobytes())
            out.write(day.counts.astype("<i4", copy=False).tobytes())
            if i % 100 == 0:
                print("packed", i + 1, "days", flush=True)
    if not all(stats.values()):
        raise ValueError("missing requested split")
    temporary.replace(path)
    print(stats, flush=True)
    return stats


def days(through="val", train_only=False):
    with (ROOT / (through + ".days")).open("rb") as f:
        while header := f.read(HEADER.size):
            t, split, n = HEADER.unpack(header)
            if train_only and split != 0:
                return
            pairs = np.frombuffer(f.read(8 * n), dtype="<i4").reshape(2, n)
            yield Day(t, *pairs, ORDER[split])


def cache_candidates(z, split):
    """Convert one supplied dictionary at a time, with exact TGB key lookup."""
    sampler = read_sampler(z, split)
    print("candidate dictionary loaded", len(sampler.eval_set[split]), flush=True)
    path = ROOT / (split + ".candidates")
    temporary = path.with_suffix(".candidates.pending")
    widths = Counter()
    with temporary.open("wb") as out:
        i = 0
        for day in days(split):
            if day.split != split:
                continue
            groups = list(query(day, NODES, sampler))
            out.write(HEADER.pack(day.timestamp, len(groups), len(day.keys)))
            for ix, keys in groups:
                widths[int(keys.shape[1] - 1)] += len(ix)
                np.save(out, ix.astype(np.int32), allow_pickle=False)
                np.save(out, (keys % NODES).astype(np.uint16), allow_pickle=False)
            i += 1
            if i % 20 == 0:
                print("queried", i, "days", flush=True)
    if sum(widths.values()) != len(sampler.eval_set[split]):
        raise ValueError("candidate dictionary and positive keys do not match")
    temporary.replace(path)
    return widths


class Panels:
    def __init__(self, split):
        self.split = split

    def __enter__(self):
        self.f = (ROOT / (self.split + ".candidates")).open("rb")
        return self

    def __exit__(self, typ, exc, tb):
        extra = self.f.read(1)
        self.f.close()
        if typ is None and extra:
            raise ValueError("unconsumed evaluation rows")

    def __call__(self, day):
        ts, groups, size = HEADER.unpack(self.f.read(HEADER.size))
        if ts != day.timestamp or size != len(day.keys) or self.split != day.split:
            raise ValueError("day alignment mismatch")
        src, _ = day.endpoints(NODES)
        for _ in range(groups):
            ix = np.load(self.f, allow_pickle=False)
            dst = np.load(self.f, allow_pickle=False).astype(np.int32)
            yield ix, src[ix, None] * NODES + dst


def prepare(split):
    os.umask(0o077)
    started = time.monotonic()
    digest = verify(ARCHIVE)
    with ZipFile(ARCHIVE) as z:
        with member(z, DATASET + "_edgelist_v2.csv") as stream:
            prefix = list(islice(read_days(stream, through="train"), 7))
            print(
                "first week",
                len(prefix),
                "days",
                sum(len(d.keys) for d in prefix),
                "distinct daily pairs",
                flush=True,
            )
        stats = cache_days(z, split)
        metadata = {"archive_sha256": digest, "counts": stats}
        (ROOT / (split + ".meta.json")).write_text(json.dumps(metadata, indent=2))
        metadata["negative_widths"] = cache_candidates(z, split)
        metadata["seconds"] = time.monotonic() - started
        (ROOT / (split + ".meta.json")).write_text(json.dumps(metadata, indent=2))
        print(json.dumps(metadata, indent=2), flush=True)


if __name__ == "__main__":
    prepare("val")
