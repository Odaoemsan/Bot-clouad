import unittest

import numpy as np
import pandas as pd

from smcbot.msnr import levels, run
from smcbot.smc_mtf import AGG


class Tests(unittest.TestCase):
    def test_level_and_reaction(self):
        rows = [(10, 11, 9.9, 11), (11, 11.1, 10, 10.2), (10.2, 11.05, 10.1, 10.8)]
        df = pd.DataFrame(rows, columns=list(AGG),
                          index=pd.date_range("2026-01-05", periods=3, freq="4h", tz="UTC"))
        reactions, fresh = levels(df)
        self.assertIn((11.0, -1), fresh[1])
        self.assertIn((2, -1), reactions)

    def test_random_run(self):
        idx = pd.date_range("2025-01-05", periods=20000, freq="30min", tz="UTC")
        rng = np.random.default_rng(4)
        c = 100 + rng.normal(0, .3, len(idx)).cumsum()
        o = np.r_[c[0], c[:-1]]
        m = pd.DataFrame({"Open": o, "High": np.maximum(o, c) + rng.random(len(idx)) * .2,
                          "Low": np.minimum(o, c) - rng.random(len(idx)) * .2, "Close": c}, idx)
        trades = run("X", m.resample("1h").agg(AGG), m, idx[5000])
        print("\nrandom trades:", len(trades), round(sum(r for _, r, _ in trades), 1))


if __name__ == "__main__":
    unittest.main()
