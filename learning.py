"""Train on historical windows, then score complete days with frozen trees."""

from collections import defaultdict

import lightgbm as lgb
import numpy as np

from protocol import metric
from routes import Memory, baselines, matrix


def historical(keys, n):
    """Sorted unique keys -> lists of previous destinations by source."""
    if not len(keys):
        return {}
    src, dst = np.divmod(keys, n)
    starts = np.r_[0, np.flatnonzero(np.diff(src)) + 1]
    return dict(zip(src[starts], np.split(dst, starts[1:])))


def sample(keys, n, prior, rng, width, positions):
    """Training/fixture only. Draw from prior history and its complement."""
    if width < 1:
        raise ValueError("expected at least one negative")
    active = historical(keys, n)
    panel = np.empty((len(positions), width + 1), np.int32)
    panel[:, 0] = keys[positions]
    pools = {}
    for row, src in enumerate(panel[:, 0] // n):
        if src not in pools:
            seen = prior.get(src, np.empty(0, np.int32))
            today = active[src]
            keep = np.setdiff1d(seen, today, assume_unique=True)
            take = min(len(keep), width // 2)
            blocked = set(seen.tolist()) | set(today.tolist())
            if n - len(blocked) < width - take:
                raise ValueError("insufficient random destinations")
            # Avoid rejection sampling for dense fixture sources.
            available = None
            if len(blocked) + width > n // 3:
                available = np.asarray([d for d in range(n) if d not in blocked])
            pools[src] = keep, take, blocked, available
        keep, take, blocked, available = pools[src]
        result = panel[row, 1:]
        if take:
            result[:take] = rng.choice(keep, take, replace=False)
        if available is not None:
            result[take:] = rng.choice(available, width - take, replace=False)
        else:
            chosen = set()
            while len(chosen) < width - take:
                for d in rng.integers(n, size=width):
                    if int(d) not in blocked:
                        chosen.add(int(d))
                    if len(chosen) == width - take:
                        break
            result[take:] = sorted(chosen)
        result += src * n
    return panel


def examples(days, n, *, warmup, period, per_day, width, seed):
    """Return compact, train-only data. Apply the same cutoff flag to all candidates."""
    if min(warmup, period, per_day) < 1:
        raise ValueError("non-positive training setting")
    rng = np.random.default_rng(seed)
    m = Memory(n)
    parts = []
    known = np.empty(0, np.int32)
    block = []
    cutoff = None
    for line, day in enumerate(days):
        if day.split != "train":
            raise ValueError("fitting requires train-only stream")
        if line >= warmup:
            if (line - warmup) % period == 0:
                known = np.union1d(known, np.concatenate(block))
                block = []
                prior = historical(known, n)
                cutoff = m.size
                nodes = int(max((known // n).max(), (known % n).max())) + 1
            positions = rng.choice(len(day.keys), size=per_day, p=day.counts / day.counts.sum())
            # Candidate universe is the declared set of IDs. For small
            # prefixes with unseen nodes, use a complete known-node universe.
            if nodes == n:
                panel = sample(day.keys, n, prior, rng, width, positions)
            else:
                src, dst = day.endpoints(n)
                valid = (src < nodes) & (dst < nodes)
                valid_ix = np.flatnonzero(valid)
                positions = positions[valid[positions]]
                if not len(positions):
                    m.update(day)
                    block.append(day.keys)
                    continue
                small_keys = src[valid] * nodes + dst[valid]
                panel = sample(
                    small_keys, nodes, prior, rng, width, np.searchsorted(valid_ix, positions)
                )
                panel = (panel // nodes) * n + panel % nodes
            flat = panel.ravel()
            f = m.features(day.day, flat)
            ix = m.index[flat]
            f["in_history"] = (ix != 0) & (ix < cutoff)
            parts.append(matrix(f))
        block.append(day.keys)
        m.update(day)
    if not parts:
        raise ValueError("empty training data")
    return np.vstack(parts), list(f)


def fit(x, names, width, seed, *, rounds=100, leaves=31, objective="binary", threads=6):
    if not 1 <= threads <= 8 or len(x) % (width + 1):
        raise ValueError("invalid training dimensions")
    y = np.zeros(len(x), dtype=np.int32)
    y[:: width + 1] = 1
    params = {
        "objective": objective,
        "learning_rate": 0.08,
        "num_leaves": leaves,
        "min_data_in_leaf": 60,
        "feature_fraction": 0.84,
        "bagging_fraction": 0.85,
        "bagging_freq": 1,
        "lambda_l2": 1.0,
        "max_bin": 127,
        "deterministic": True,
        "force_col_wise": True,
        "verbosity": -1,
        "num_threads": threads,
        "seed": seed,
    }
    groups = None
    if objective == "lambdarank":
        groups = np.full(len(x) // (width + 1), width + 1, np.int32)
        params["lambdarank_truncation_level"] = 4
    elif objective != "binary":
        raise ValueError("unsupported objective")
    train = lgb.Dataset(x, label=y, group=groups, feature_name=names)
    return lgb.train(params, train, num_boost_round=rounds)


def predict(m, t, keys, cutoff, models, include_baselines=True, chunk=100_000):
    """All rows share one pre-day memory. Deduplication only saves computation."""
    unique, inverse = np.unique(keys.ravel(), return_inverse=True)
    pieces = defaultdict(list)
    for start in range(0, len(unique), chunk):
        part = unique[start : start + chunk]
        f = m.features(t, part)
        ix = m.index[part]
        f["in_history"] = (ix != 0) & (ix < cutoff)
        if include_baselines:
            for name, values in baselines(f).items():
                pieces[name].append(values)
        if models:
            x = matrix(f)
            for name, model in models.items():
                if list(f) != model.feature_name():
                    raise ValueError("feature order changed")
                pieces[name].append(model.predict(x, raw_score=True, num_threads=6))
    return {k: np.concatenate(v)[inverse].reshape(keys.shape) for k, v in pieces.items()}


def evaluate(days, n, panels, models, split="val", include_baselines=True):
    m = Memory(n)
    cutoff = None
    totals = defaultdict(float)
    observed = 0
    n_days = 0
    by_age = defaultdict(lambda: defaultdict(float))
    for day in days:
        if day.split != "train" and cutoff is None:
            cutoff = m.size
        if day.split == split:
            covered = np.zeros(len(day.keys), np.int32)
            for ix, keys in panels(day):
                if not np.array_equal(keys[:, 0], day.keys[ix]):
                    raise ValueError("candidate alignment error")
                np.add.at(covered, ix, 1)
                count = day.counts[ix]
                scores = predict(m, day.day, keys, cutoff, models, include_baselines)
                total = int(count.sum())
                if include_baselines and split == "val":
                    age = day.day - m.data["last"][m.index[keys[:, 0]]]
                    bins = np.searchsorted([1, 6, 7, 28, 4096], age)
                    sizes = np.bincount(bins, weights=count, minlength=6)
                    for k, size in enumerate(sizes):
                        by_age[k]["events"] += size
                for name, values in scores.items():
                    totals[name] += total * metric(values, count)
                    if include_baselines and split == "val":
                        pos, neg = values[:, :1], values[:, 1:]
                        ranks = 1 + 0.5 * ((neg > pos).sum(1) + (neg >= pos).sum(1))
                        for k, value in enumerate(
                            np.bincount(bins, weights=count / ranks, minlength=6)
                        ):
                            by_age[k][name] += value
                observed += total
            if not (covered == 1).all():
                raise ValueError("missing or duplicated evaluation rows")
            n_days += 1
            if n_days % 30 == 0:
                print("scored", n_days, "days", flush=True)
        elif day.split != "train" and not (day.split == "val" and split == "test"):
            raise ValueError("unexpected split")
        m.update(day)
    if not observed or not totals:
        raise ValueError("no evaluation")
    return {
        "mrr": {name: value / observed for name, value in totals.items()},
        "events": observed,
        "days": n_days,
        "observed_routes": m.size - 1,
        "validation_by_age": {
            ["1", "2-6", "7", "8-28", "29+", "new"][k]: {
                key: float(val / row["events"]) if key != "events" else int(val)
                for key, val in row.items()
            }
            for k, row in by_age.items()
            if row["events"]
        },
    }
