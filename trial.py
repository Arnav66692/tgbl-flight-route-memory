"""Synthetic airport-pair ranking. Standard library only. No network or data loader."""
from collections import Counter
from itertools import groupby
from math import log1p
from random import Random
from statistics import mean, stdev
import json

DAY = 86400
METHODS = ("base", "weekday", "frequency", "combined", "count", "centered")
DEST = range(48)


class History:
    def __init__(self):
        self.routes = {}
        self.pop = Counter()

    def observe(self, day, src, dst, count):
        last, freq, weekly = self.routes.get((src, dst), (day, 0., [0] * 7))
        weekly[day % 7] += 1  # service days, not duplicate edges
        self.routes[src, dst] = day, count + freq * 2 ** ((last-day)/7), weekly
        self.pop[dst] += count

    def scores(self, day, src, dst):
        base = .12 * log1p(self.pop[dst])
        state = self.routes.get((src, dst))
        if state is None:
            return (base,) * len(METHODS)
        last, freq, weekly = state
        age = day - last
        if age <= 0:
            raise ValueError("history must end before query day")
        base += 2 ** (-age/3)
        week = .65 * log1p(weekly[day % 7])
        recent = .35 * log1p(freq * 2 ** (-age/7))
        count = .65 * log1p(sum(weekly) / 7)
        return (base, base + week, base + recent, base + week + recent,
                base + count, base + recent + week - count)


def reciprocal(pos, negatives):
    # Midrank among the positive and all tied negatives.
    twice = 0
    for score in negatives:
        twice += int(score > pos) + int(score >= pos)
    return 2 / (2 + twice)


def replay(events, start, destinations=DEST):
    """Input is ordered by UTC day. Filter other true destinations only for ranking."""
    history = History()
    previous = None
    totals = [0.] * len(METHODS)
    n = 0
    for day, rows in groupby(events, lambda row: row[0] // DAY):
        if previous is not None and day <= previous:
            raise ValueError("out-of-order day")
        previous = day
        pairs = Counter((s, d) for _, s, d in rows)
        if day >= start:
            for src in sorted({s for s, _ in pairs}):
                scores = {d: history.scores(day, src, d) for d in destinations}
                negatives = [v for d, v in scores.items() if (src, d) not in pairs]
                if not negatives:
                    raise ValueError("no negative candidates")
                columns = list(zip(*negatives))
                for dst, values in scores.items():
                    count = pairs[src, dst]
                    if count:
                        n += count
                        for i, pos in enumerate(values):
                            totals[i] += count * reciprocal(pos, columns[i])
            if any(d not in destinations for _, d in pairs):
                raise ValueError("missing positive")
        for (src, dst), count in pairs.items():
            history.observe(day, src, dst, count)
    if not n:
        raise ValueError("no scored edges")
    return n, [x/n for x in totals]


def fixture(seed, periodic):
    rng = Random(seed)
    schedules = [rng.sample(list(DEST), 22) for _ in range(16)]
    for day in range(70):
        for src, pool in enumerate(schedules):
            # Two frequent routes plus two rotating routes and occasional hub noise.
            phase = day + int(periodic == "shift" and day >= 42)
            k = 2 + 2 * (phase % 7 if periodic else rng.randrange(7))
            for dst in pool[:2] + pool[k:k+2]:
                if rng.random() < .82:
                    yield day * DAY, src, dst
            if rng.random() < .55:
                yield day * DAY, src, rng.randrange(12)


def report(periodic):
    runs = [replay(fixture(seed, periodic), 42) for seed in range(5)]
    summary = {}
    for i, method in enumerate(METHODS):
        values = [v[i] for _, v in runs]
        deltas = [v[i] - v[0] for _, v in runs]
        summary[method] = dict(mrr=mean(values), sd=stdev(values),
                               lift=mean(deltas), lift_sd=stdev(deltas), runs=values)
    return dict(edges=[n for n, _ in runs], methods=summary)


if __name__ == "__main__":
    print(json.dumps({"synthetic_periodic": report(True),
                      "synthetic_control": report(False),
                      "synthetic_shift": report("shift")}, indent=2))
