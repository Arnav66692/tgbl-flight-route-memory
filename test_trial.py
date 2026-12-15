import unittest
from unittest.mock import patch
from trial import DAY, History, reciprocal, replay


class TrialTests(unittest.TestCase):
    def test_ties(self):
        self.assertEqual(reciprocal(1, [0, 1, 2]), .4)
        self.assertEqual(reciprocal(1, [0, 0]), 1)

    def test_day_is_frozen_across_origins(self):
        rows = [(0, 2, 0), (DAY-1, 3, 0), (DAY-1, 2, 0)]
        n, scores = replay(rows, 0, range(3))
        self.assertEqual(n, 3)
        self.assertEqual(set(scores), {.5})
        self.assertEqual(replay(reversed(rows), 0, range(3)), (n, scores))

    def test_midnight_and_multilabel(self):
        rows = [(DAY-1, 1, 0), (DAY, 1, 0), (DAY, 1, 1), (DAY, 1, 0)]
        n, scores = replay(rows, 1, range(3))
        self.assertEqual(n, 3)
        # Destination 0 beats unseen 2. Destination 1 ties 2, ignoring true 0.
        self.assertEqual(set(scores), {(2 + 2/3)/3})

    def test_streaming_updates_after_warmup(self):
        _, scores = replay([(DAY, 0, 1), (2*DAY, 0, 1)], 1, range(3))
        self.assertEqual(set(scores), {.75})

    def test_no_future_effect(self):
        seen = []
        original = History.scores

        def trace(h, day, src, dst):
            result = original(h, day, src, dst)
            if day == 2:
                seen.append(result)
            return result

        with patch.object(History, "scores", trace):
            for other in (1, 2):
                replay([(0, 0, 1), (2*DAY, 0, other), (3*DAY, 0, other)], 2, range(3))
        self.assertEqual(len(seen), 6)
        self.assertEqual(seen[:3], seen[3:])

    def test_bad_inputs(self):
        for rows in ([(DAY, 0, 1), (0, 0, 1)], [], [(0, 0, 3)],
                     [(0, 0, 0), (0, 0, 1)]):
            with self.assertRaises(ValueError):
                replay(rows, 0, range(2))

    def test_weekday_and_decay(self):
        h = History()
        h.observe(0, 1, 2, 4)
        with self.assertRaises(ValueError):
            h.scores(0, 1, 2)
        self.assertEqual(h.scores(6, 1, 2)[0], h.scores(6, 1, 2)[1])
        self.assertGreater(h.scores(7, 1, 2)[1], h.scores(7, 1, 2)[0])
        h.observe(7, 1, 2, 1)
        self.assertEqual(h.routes[1, 2], (7, 3., [2, 0, 0, 0, 0, 0, 0]))
