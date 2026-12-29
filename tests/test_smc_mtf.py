import unittest

import numpy as np
import pandas as pd

from smcbot.smc_mtf import AGG, run


class Tests(unittest.TestCase):
    def test_random_run(self):
        idx = pd.date_range("2026-01-05", periods=8000, freq="15min", tz="UTC")
        rng = np.random.default_rng(2)
        c = 100 + rng.normal(0, .3, len(idx)).cumsum()
        o = np.r_[c[0], c[:-1]]
        m = pd.DataFrame({"Open": o, "High": np.maximum(o, c) + rng.random(len(idx)) * .2,
                          "Low": np.minimum(o, c) - rng.random(len(idx)) * .2, "Close": c}, idx)
        trades = run("X", m.resample("1h").agg(AGG), m, idx[3000])
        print("\nrandom trades:", len(trades))
        for s, r in trades:
            self.assertGreaterEqual(s.rr, 2)


if __name__ == "__main__":
    unittest.main()
