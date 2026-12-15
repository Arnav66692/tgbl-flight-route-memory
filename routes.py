"""Causal route memory. The scorer has no access to today's positive labels."""

import numpy as np

# Sentinel slot 0 represents a route with no past events. Unix day 0 is valid.
EMPTY = -100_000
LIMIT = 4096
LAGS = (1, 2, 3, 4, 5, 6, 7, 8, 14, 21, 28, 35, 42, 49, 56)
WEEK_MASK = sum(1 << (k - 1) for k in range(7, 64, 7))
ROUTE = np.dtype(
    [
        ("last", "i4"),
        ("first", "i4"),
        ("total", "i4"),
        ("days", "i4"),
        ("mask", "u8"),
        ("last_count", "i4"),
        ("gap", "i4"),
        ("volume", "f4", 3),
        ("service", "f4", 3),
        ("weekday", "i4", 7),
        ("weekly", "f4", 7),
        ("last_week", "i4", 7),
    ]
)
HALF = np.array([2.0, 14.0, 90.0], np.float32)


def decay(day, last):
    return np.exp2((last - day).astype(np.float32)[:, None] / HALF)


class Memory:
    def __init__(self, n):
        if not 1 < n < 46341:
            raise ValueError("invalid node count")
        self.n = n
        self.index = np.zeros(n * n, dtype=np.int32)
        self.data = np.zeros(1024, ROUTE)
        self.data[0]["last"] = self.data[0]["first"] = EMPTY
        self.data[0]["last_week"] = EMPTY
        self.size = 1
        self.last_day = -1
        self.dest = np.zeros((n, 3), np.float32)
        self.origin = np.zeros((n, 3), np.float32)
        self.inbound = np.zeros(n, np.int32)
        self.in_last = np.full(n, EMPTY, np.int32)
        self.out_last = np.full(n, EMPTY, np.int32)

    def update(self, batch):
        t, keys, counts = batch.day, batch.keys, batch.counts
        if t <= self.last_day:
            raise ValueError("observe one complete day at a time")
        if (
            not len(keys)
            or len(keys) != len(counts)
            or keys[0] < 0
            or keys[-1] >= self.n * self.n
            or (keys[1:] <= keys[:-1]).any()
            or (counts <= 0).any()
        ):
            raise ValueError("expected sorted distinct route keys and positive counts")
        slots = self.index[keys]
        fresh = slots == 0
        end = self.size + int(fresh.sum())
        if end > len(self.data):
            bigger = np.zeros(max(end, 2 * len(self.data)), ROUTE)
            bigger[: self.size] = self.data[: self.size]
            self.data = bigger
        slots[fresh] = np.arange(self.size, end)
        self.index[keys[fresh]] = slots[fresh]
        self.size = end
        row = self.data[slots]
        row["first"][fresh] = t
        row["last"][fresh] = EMPTY
        row["last_week"][fresh] = EMPTY
        gap = t - row["last"]
        row["mask"] = (row["mask"] << np.minimum(gap, 64).astype(np.uint64)) | 1
        row["gap"] = np.minimum(gap, LIMIT)
        factor = decay(t, row["last"])
        row["volume"] = row["volume"] * factor + counts[:, None]
        row["service"] = row["service"] * factor + 1
        row["total"] += counts
        row["days"] += 1
        row["last"] = t
        row["last_count"] = counts
        w = t % 7
        row["weekday"][:, w] += 1
        row["weekly"][:, w] *= np.exp2((row["last_week"][:, w] - t) / 28.0)
        row["weekly"][:, w] += 1
        row["last_week"][:, w] = t
        self.data[slots] = row
        src, dst = batch.endpoints(self.n)
        factor = np.exp2((self.last_day - t) / HALF)
        incoming = np.bincount(dst, counts, minlength=self.n).astype(np.int32)
        outgoing = np.bincount(src, counts, minlength=self.n).astype(np.int32)
        self.inbound += incoming
        self.dest *= factor
        self.dest += incoming[:, None]
        self.origin *= factor
        self.origin += outgoing[:, None]
        self.in_last[dst] = t
        self.out_last[src] = t
        self.last_day = t

    def features(self, t, keys):
        if t <= self.last_day:
            raise ValueError("prediction must precede all observations for this day")
        if keys.ndim != 1 or (keys < 0).any() or (keys >= self.n * self.n).any():
            raise ValueError("invalid route keys")
        n = self.n
        src, dst = np.divmod(keys.astype(np.int32, copy=False), n)
        i = self.index[keys]
        j = self.index[dst * n + src]
        h = self.data
        w = t % 7
        age = np.minimum(t - h["last"][i], LIMIT)
        back_age = np.minimum(t - h["last"][j], LIMIT)
        shift = np.minimum(age - 1, 64).astype(np.uint64)
        mask = h["mask"][i] << shift
        back_mask = h["mask"][j] << np.minimum(back_age - 1, 64).astype(np.uint64)
        total, days = h["total"][i], h["days"][i]
        weekday = h["weekday"][i, w]
        week_age = np.minimum(t - h["last_week"][i, w], LIMIT)
        weekly = h["weekly"][i, w] * np.exp2(-week_age / 28.0)
        service = h["service"][i] * decay(t, h["last"][i])
        volume = h["volume"][i] * decay(t, h["last"][i])
        out = {
            "age": age,
            "previous_gap": h["gap"][i],
            "last_count": h["last_count"][i],
            "first_age": np.minimum(t - h["first"][i], LIMIT),
            "events": total,
            "days": days,
            "per_day": total / np.maximum(1, days),
            "weekday_days": weekday,
            "weekday_age": week_age,
            "weekly": weekly,
            "weekday_share": weekday / np.maximum(1, days),
            "recent_weekdays": np.bitwise_count(mask & WEEK_MASK),
            "days_7": np.bitwise_count(mask & 127),
            "days_28": np.bitwise_count(mask & ((1 << 28) - 1)),
            "days_64": np.bitwise_count(mask),
            "reverse_age": back_age,
            "reverse_events": h["total"][j],
            "reverse_last": h["last_count"][j],
            "reverse_days": h["days"][j],
            "reverse_weekdays": np.bitwise_count(back_mask & WEEK_MASK),
            "reverse_recent": np.bitwise_count(back_mask & 127),
            "reverse_week": (back_mask >> 6) & 1,
            "inbound": self.inbound[dst],
            "dest_age": np.minimum(t - self.in_last[dst], LIMIT),
            "dest_out_age": np.minimum(t - self.out_last[dst], LIMIT),
            "origin_age": np.minimum(t - self.out_last[src], LIMIT),
            "loop": src == dst,
        }
        for lag in LAGS:
            out[f"lag_{lag}"] = (mask >> (lag - 1)) & 1
        factor = np.exp2((self.last_day - t) / HALF)
        for k, half in enumerate(HALF.astype(int)):
            out[f"events_{half}"] = volume[:, k]
            out[f"service_{half}"] = service[:, k]
            out[f"in_{half}"] = self.dest[dst, k] * factor[k]
            out[f"out_{half}"] = self.origin[src, k] * factor[k]
            out[f"return_{half}"] = self.origin[dst, k] * factor[k]
        return out


def baselines(f):
    # Exact lexicographic ordering for this dataset (< 2**27 events).
    lex = f["events"].astype(np.int64) - f["age"].astype(np.int64) * (1 << 27)
    base = 0.12 * np.log1p(f["inbound"]) + np.exp2(-f["age"] / 3.0)
    weekly = 0.65 * np.log1p(f["weekday_days"])
    # A recent occurrence on matching weekdays is evidence of active service.
    # The reverse direction helps when outbound observations are sparse.
    schedule = (
        np.log1p(f["events_14"])
        + 1.35 * np.log1p(f["weekly"])
        + 0.55 * np.log1p(f["events_2"])
        + 0.2 * np.log1p(f["reverse_recent"])
        + 0.5 * f["lag_7"]
        + 0.07 * np.log1p(f["in_14"])
    )
    return {"local": lex, "base": base, "weekday": base + weekly, "schedule": schedule}


def matrix(features):
    x = np.empty((len(features["age"]), len(features)), np.float32)
    for k, values in enumerate(features.values()):
        x[:, k] = values
    return x
