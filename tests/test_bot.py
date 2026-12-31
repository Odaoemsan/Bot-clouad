import os
import unittest
from unittest import mock

import pandas as pd

from smcbot import bot

NOW = pd.Timestamp("2026-01-05 07:30", tz="UTC")


class Tests(unittest.TestCase):
    def test_start_only_from_owner(self):
        updates = [{"update_id": 5, "message": {"chat": {"id": 9}, "text": "/start"}},
                   {"update_id": 6, "message": {"chat": {"id": 1}, "text": "hi"}}]
        with mock.patch.dict(os.environ, {"TELEGRAM_CHAT_ID": "1"}):
            state = {}
            with mock.patch.object(bot, "api", return_value=updates):
                self.assertFalse(bot.wants_status(state))
            self.assertEqual(state["offset"], 7)
            updates[1]["message"]["text"] = "/start"
            with mock.patch.object(bot, "api", return_value=updates):
                self.assertTrue(bot.wants_status(state))

    def test_status_and_outcome(self):
        x = dict(symbol="EURUSD", side="buy", entry=1.10, sl=1.09, tp=1.12, time=NOW.isoformat(), cfg="20p")
        m5 = pd.DataFrame({"High": [1.11, 1.121], "Low": [1.099, 1.105]},
                          index=pd.date_range(NOW, periods=3, freq="5min")[1:])
        bot.update_status(x, m5)
        self.assertEqual(x["status"], "ربحت")
        text = bot.status({"signals": [x], "last_scan": NOW.isoformat()}, NOW)
        self.assertIn("تقييم آخر 1 توصية", text)
        self.assertIn("ربحت", text)


if __name__ == "__main__":
    unittest.main()
