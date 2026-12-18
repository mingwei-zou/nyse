"""Small counterexamples for mistakes that can produce plausible charts."""
import unittest

import numpy as np
import pandas as pd

from analysis import features, interval, match, prepare, summarize
from validation import evaluate


def quotes():
    days = pd.bdate_range("2020-01-01", periods=25)
    rows = []
    for ticker, volume, price in (("A", 10, 100), ("B", 500, 200)):
        for i, day in enumerate(days):
            change = 0.01 if ticker == "A" else -0.02
            rows.append(dict(date=day, symbol=ticker, open=price, low=price * 0.95,
                             high=price * 1.05, close=price * (1 + change),
                             volume=volume * (3 if i == 20 else 1)))
    return pd.DataFrame(rows)


class DataTests(unittest.TestCase):
    def test_tickers_and_exclusive_history(self):
        p, _ = features(quotes().sample(frac=1, random_state=7))
        self.assertEqual(len(p), 8)
        self.assertEqual(p.iloc[0].symbol, "A")
        self.assertEqual(p.iloc[0].rel_volume, 3)
        self.assertAlmostEqual(p.iloc[0].prior_move, 1)
        self.assertAlmostEqual(p.iloc[0].next_return, 1)
        self.assertAlmostEqual(p.iloc[1].next_return, -2)

    def test_future_quote_cannot_change_features(self):
        raw = quotes()
        a, _ = features(raw)
        raw.loc[21, ["close", "volume"]] = [97, 12000]
        b, _ = features(raw)
        self.assertAlmostEqual(b.iloc[0].next_return, -3)
        pd.testing.assert_series_equal(a.iloc[0].drop("next_return"), b.iloc[0].drop("next_return"))

    def test_reject_duplicate_after_date_conversion(self):
        raw = quotes()
        raw["date"] = raw.date.dt.strftime("%Y-%m-%d")
        raw.loc[1, "date"] = raw.loc[0, "date"] + " 00:00:00"
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            prepare(raw)

    def test_window_cannot_cross_a_missing_session(self):
        p, _ = features(quotes().drop(index=21))
        self.assertEqual(set(p.symbol), {"B"})

    def test_invalid_price_or_volume_breaks_history(self):
        raw = quotes()
        raw.loc[4, "volume"] = 0
        raw.loc[5, "low"] = 150
        p, audit = features(raw)
        self.assertEqual(audit["invalid"], 2)
        self.assertEqual(set(p.symbol), {"B"})


class StudyTests(unittest.TestCase):
    def test_match_uses_date_quintile_and_inclusive_bounds(self):
        data = pd.DataFrame(dict(
            symbol=list("ABCDEFG"), date=[1, 1, 1, 1, 1, 2, 1],
            quintile=[1, 1, 1, 2, 3, 1, 1],
            rel_volume=[2, .8, 1.2, 2, 1, 1, 1.21],
            next_return=[-3, 0, 2, 5, 20, 40, 80]))
        e, c = match(data)
        self.assertEqual((len(e), len(c)), (1, 2))
        self.assertEqual(e.iloc[0].normal, 1)
        self.assertEqual(e.iloc[0].up_normal, 50)
        self.assertEqual(e.iloc[0].move, 3)
        with self.assertRaises(ValueError):
            match(data, threshold=1.1)

    def test_high_volume_date_does_not_dominate(self):
        rows = []
        for day in range(12):
            for i in range(8 if day == 0 else 1):
                rows.append(dict(next_date=day, symbol=str(i), move=13 if day == 0 else 1,
                                 normal=1, up=0, up_normal=0, capped=5 if day == 0 else 1, capped_normal=1))
        result, _ = summarize(pd.DataFrame(rows), rows)
        self.assertEqual(result["gap"], 1)
        self.assertEqual(result["events"], 19)

    def test_block_resampling(self):
        np.testing.assert_allclose(interval(np.full(30, 3.2)), [3.2, 3.2])
        np.testing.assert_equal(interval(np.arange(23)), interval(np.arange(23)))

    def test_annual_splits_do_not_use_later_labels(self):
        dates = pd.date_range("2012-01-01", "2016-12-31", freq="15D")
        x = np.arange(len(dates))
        p = pd.DataFrame(dict(date=dates - pd.Timedelta(days=1), next_date=dates,
                              symbol="A", next_return=(-1.) ** x, intraday=x % 3,
                              prior_move=x % 4, range_pct=x % 5, rel_volume=x % 6))
        base = evaluate(p)
        p.loc[p.next_date.dt.year == 2016, "next_return"] *= -1
        changed = evaluate(p.sample(frac=1, random_state=8))
        for year, fold in base["by_year"].items():
            self.assertLess(fold["train_end"], fold["test_start"])
            if year != "2016":
                self.assertEqual(fold, changed["by_year"][year])
        self.assertEqual(base["pooled"]["n"], int((dates.year >= 2014).sum()))


if __name__ == "__main__":
    unittest.main()
