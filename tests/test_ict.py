import unittest

import numpy as np
import pandas as pd

from smcbot.backtest_m5 import outcome, run
from smcbot.ict import Setup, in_session

IDX = pd.date_range("2026-01-05 08:00", periods=3000, freq="5min", tz="UTC")


class Tests(unittest.TestCase):
    def test_session(self):
        self.assertTrue(in_session(pd.Timestamp("2026-01-05 07:30", tz="UTC")))
        self.assertFalse(in_session(pd.Timestamp("2026-01-05 11:00", tz="UTC")))

    def test_outcome(self):
        s = Setup("X", "sell", 10, 11, 7, IDX[0], IDX[0])
        bars = lambda *r: pd.DataFrame(r, columns=["High", "Low"])
        self.assertEqual(outcome(s, bars((10.2, 9.5), (9.6, 6.9))), 3.0)
        self.assertEqual(outcome(s, bars((11.1, 9.5))), -1.0)
        self.assertIsNone(outcome(s, bars((9.5, 6.9))))

    def test_random_run(self):
        rng = np.random.default_rng(3)
        c = 100 + rng.normal(0, .3, len(IDX)).cumsum()
        o = np.r_[c[0], c[:-1]]
        m = pd.DataFrame({"Open": o, "High": np.maximum(o, c) + rng.random(len(IDX)) * .2,
                          "Low": np.minimum(o, c) - rng.random(len(IDX)) * .2, "Close": c}, IDX)
        agg = {"Open": "first", "High": "max", "Low": "min", "Close": "last"}
        trades = run("X", m.resample("1h").agg(agg), m.resample("4h").agg(agg), m, IDX[600])
        print("\nrandom setups:", len(trades))
        for s, _ in trades:
            self.assertGreaterEqual(s.rr, 2)


if __name__ == "__main__":
    unittest.main()
