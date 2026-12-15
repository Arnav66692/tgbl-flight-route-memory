import io
import pickle
import unittest
from itertools import groupby
from zipfile import ZipFile

import numpy as np
from tgb.linkproppred.dataset import LinkPropPredDataset

from learning import evaluate, examples, fit, historical, predict, sample
from protocol import SECONDS, Day, metric, query, read_days, read_sampler, split_limits
from routes import Memory, baselines
from trial import fixture, reciprocal


def toy(seed=4):
    days = []
    for t, g in groupby(fixture(seed, True), lambda tup: tup[0]):
        keys = np.array([s * 48 + d for _, s, d in g], np.int32)
        k, c = np.unique(keys, return_counts=True)
        days.append(Day(t, k, c, "train" if t < 42 * SECONDS else "val"))
    return days


def artificial_csv():
    return io.BytesIO(
        b"time,src,dst,unused\n"
        + b"".join(
            f"{d * SECONDS},Z,A,x\n{d * SECONDS},B,Z,y\n{d * SECONDS},Z,A,z\n".encode()
            for d in range(10)
        )
    )


class Protocol(unittest.TestCase):
    def test_boundary_parity(self):
        rng = np.random.default_rng(203)
        for length in range(3, 305):
            ts = np.sort(rng.integers(0, length // 2 + 1, length)) * SECONDS
            tr, va, te = LinkPropPredDataset.generate_splits(
                None, {"timestamps": ts}, val_ratio=0.15, test_ratio=0.15
            )
            a, b = split_limits(length)
            self.assertTrue(np.array_equal(tr, ts <= ts[a]))
            self.assertTrue(np.array_equal(va, (ts > ts[a]) & (ts <= ts[b])))
            self.assertTrue(np.array_equal(te, ts > ts[b]))

    def test_mapping_multiplicity_and_stop(self):
        days = list(read_days(artificial_csv(), 3, 30))
        self.assertEqual([d.split for d in days], ["train"] * 7 + ["val"] * 2)
        self.assertEqual(days[0].keys.tolist(), [1, 6])
        self.assertEqual(days[0].counts.tolist(), [2, 1])
        self.assertEqual(len(list(read_days(artificial_csv(), 3, 30, "test"))), 10)
        bad = io.BytesIO(b"t,s,d\n86400,A,B\n0,B,A\n")
        with self.assertRaises(ValueError):
            list(read_days(bad, 2, 3))

    def test_sampler_from_numeric_archive(self):
        for protocol in (3, 4, 5):
            buf = io.BytesIO()
            with ZipFile(buf, "w") as z:
                lookup = {
                    (np.int64(0), np.int64(1), np.int64(0)): np.array([2.0, 3.0]),
                    (1, 2, 0): np.array([3]),
                }
                z.writestr("mock/tgbl-flight_val_ns_v2.pkl", pickle.dumps(lookup, protocol))
            with ZipFile(buf) as z:
                sampler = read_sampler(z, "val")
            day = Day(0, np.array([1, 6]), np.array([2, 1]), "val")
            got = list(query(day, 4, sampler))
            self.assertEqual([v.tolist() for _, v in got], [[[6, 7]], [[1, 2, 3]]])
            sampler.eval_set["val"][(0, 1, 0)] = np.array([1])
            with self.assertRaises(ValueError):
                list(query(day, 4, sampler))

    def test_mrr_ties(self):
        rng = np.random.default_rng(22)
        for width in (1, 8, 20, 100):
            x = rng.integers(-10, 11, (1000, width + 1))
            counts = rng.integers(1, 4, len(x))
            expected = np.average([reciprocal(r[0], r[1:]) for r in x], weights=counts)
            self.assertAlmostEqual(metric(x, counts), expected, places=6)
        with self.assertRaises(ValueError):
            metric(np.array([[np.nan, 0.0]]), np.ones(1, int))

    def test_frozen_day_and_lags(self):
        m = Memory(48)
        for t in (0, 6, 13, 14, 20, 21):
            m.update(Day(t * SECONDS, np.array([1, 2, 48]), np.array([2, 1, 2]), "train"))
        with self.assertRaises(ValueError):
            m.features(21, np.arange(3))
        f = m.features(28, np.arange(3))
        self.assertEqual(f["lag_7"].tolist(), [0, 1, 1])
        self.assertEqual(f["lag_8"].tolist(), [0, 1, 1])
        self.assertEqual(f["recent_weekdays"].tolist(), [0, 3, 3])
        self.assertEqual(f["weekday_days"].tolist(), [0, 3, 3])
        self.assertEqual(f["days_7"].tolist(), [0, 1, 1])
        self.assertEqual(f["reverse_age"][1], 7)
        self.assertEqual(m.features(100, np.array([1]))["days_64"][0], 0)
        self.assertGreater(baselines(f)["local"][1], baselines(f)["local"][2])
        self.assertAlmostEqual(
            f["events_14"][1],
            sum(2 * 2 ** ((i - 28) / 14) for i in (0, 6, 13, 14, 20, 21)),
            places=5,
        )
        m.update(Day(100 * SECONDS, np.array([2]), np.array([1]), "train"))
        values = baselines(m.features(101, np.arange(3)))["local"]
        self.assertGreater(values[2], values[1])

    def test_history_sampling_and_fit_barrier(self):
        days = toy()
        with self.assertRaises(ValueError):
            examples(days[:43], 48, warmup=42, period=7, per_day=1, width=8, seed=1)
        x, names = examples(days[:42], 48, warmup=14, period=14, per_day=15, width=8, seed=1)
        model = fit(x, names, 8, 1, rounds=5, threads=1)
        rng = np.random.default_rng(1)
        prior = historical(np.unique(np.concatenate([d.keys for d in days[:42]])), 48)

        def panels(d):
            ix = np.arange(len(d.keys))
            keys = sample(d.keys, 48, prior, rng, 8, ix)
            self.assertFalse(np.isin(keys[:, 1:], d.keys).any())
            self.assertTrue((np.diff(np.sort(keys, axis=1), axis=1) > 0).all())
            yield ix, keys

        stats = evaluate(days, 48, panels, {"binary": model})
        self.assertEqual(stats["events"], sum(sum(d.counts) for d in days[42:]))
        self.assertTrue(0 < stats["mrr"]["binary"] <= 1)
        m = Memory(48)
        for d in days[:42]:
            m.update(d)
        panel = next(panels(days[42]))[1]
        a = predict(m, 42, panel, m.size, {"binary": model})
        b = predict(m, 42, panel[::-1, ::-1], m.size, {"binary": model}, chunk=75)
        for key in a:
            np.testing.assert_array_equal(a[key], b[key][::-1, ::-1])


if __name__ == "__main__":
    unittest.main()
