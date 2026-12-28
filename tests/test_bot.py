import unittest

import numpy as np
import pandas as pd

from smcbot.backtest import outcome, run
from smcbot.strategy import Signal, find_signal, h4_zones, in_session, structure


def frame(rows, freq="15min"):
    idx = pd.date_range("2026-01-05", periods=len(rows), freq=freq, tz="UTC")
    return pd.DataFrame(rows, columns=["Open", "High", "Low", "Close"], index=idx)


def path(closes, freq="15min"):
    rows, prev = [], closes[0]
    for c in closes:
        rows.append((prev, max(prev, c) + .1, min(prev, c) - .1, c))
        prev = c
    return frame(rows, freq)


H4 = path([1, 2, 3, 4, 3, 2.5, 3, 4, 5, 6], "4h")
# هبوط بقمم وقيعان، ثم سحب تحت القاع، ثم كسر آخر قمة
M15 = path([20, 19, 18, 17, 18, 19, 18, 17, 16, 17, 18, 17, 16.5])
M15 = pd.concat([M15, frame([(16.5, 16.6, 15.0, 16.4), (16.4, 17.5, 16.3, 17.4),
                             (17.4, 17.5, 17.0, 17.1), (17.1, 18.9, 17.0, 18.8)])
                 .set_axis(pd.date_range(M15.index[-1], periods=5, freq="15min")[1:])])


OFF = dict(session=False, zone=False)


class Tests(unittest.TestCase):
    def test_sessions(self):
        self.assertTrue(in_session(pd.Timestamp("2026-01-05 07:00")))
        self.assertFalse(in_session(pd.Timestamp("2026-01-05 11:00")))

    def test_h4_zone(self):
        h4 = frame([(10, 11, 9, 10.5), (10.5, 12, 10, 11.5), (11.5, 13, 11, 12),
                    (12, 12.2, 10.5, 11), (11, 11.5, 10.2, 10.4), (10.4, 12, 10.3, 11.9),
                    (11.9, 14, 11.8, 13.8)], "4h")
        self.assertEqual(h4_zones(h4, 1), [(10.2, 11.5)])

    def test_structure_has_choch(self):
        e = structure(M15)[-1]
        self.assertEqual((e.kind, e.side, e.i), ("CHoCH", 1, len(M15) - 1))

    def test_buy_signal(self):
        s = find_signal("X", H4, M15, **OFF)
        self.assertEqual(s.side, "buy")
        self.assertTrue(s.sl < s.entry < s.tp)

    def test_sell_is_mirror(self):
        def mirror(d):
            m = 40 - d
            return m.assign(High=40 - d["Low"], Low=40 - d["High"])
        s = find_signal("X", mirror(H4), mirror(M15), **OFF)
        self.assertEqual(s.side, "sell")
        self.assertTrue(s.tp < s.entry < s.sl)

    def test_outcome(self):
        s = Signal("X", "buy", 10, 9, 12, M15.index[0])
        self.assertEqual(outcome(s, frame([(11, 11, 10, 10.5), (10.5, 12.1, 10.4, 12)])), 2.0)
        self.assertEqual(outcome(s, frame([(11, 11, 8.9, 9)])), -1.0)

    def test_random_data_runs(self):
        rng = np.random.default_rng(1)
        m = path(list(100 + rng.normal(0, 1, 3000).cumsum()))
        h = m.resample("4h").agg({"Open": "first", "High": "max", "Low": "min", "Close": "last"})
        print("\nrandom trades:", len(run("X", h, m)), len(run("X", h, m, **OFF)))


if __name__ == "__main__":
    unittest.main()
