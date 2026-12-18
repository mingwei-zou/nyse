"""Rebuild the volume study from the repository's historical OHLCV file."""
import argparse
import hashlib
import json
import sqlite3
from contextlib import closing
from pathlib import Path

import numpy as np
import pandas as pd

from validation import TEST_YEARS, evaluate

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "New York Stock Exchange" / "prices.csv"
SHA256 = "196167faf9d928ccab28744276860557ee37474dff27efe6dc2f033966e8911a"
NUMERIC = ["open", "high", "low", "close", "volume"]
SEED = 47


def prepare(frame):
    """Keep invalid quotes in the calendar so a gap invalidates a window."""
    df = frame[["symbol", "date", *NUMERIC]].copy()
    df["date"] = pd.to_datetime(df.date, format="mixed", errors="raise").dt.normalize()
    df["symbol"] = df.symbol.astype("string").str.strip()
    if df.date.isna().any() or df.symbol.fillna("").eq("").any():
        raise ValueError("Missing session or ticker")
    if df.duplicated(["symbol", "date"]).any():
        raise ValueError("Duplicate ticker and session after normalizing dates")
    df[NUMERIC] = df[NUMERIC].astype(float)
    good = (np.isfinite(df[NUMERIC]).all(axis=1) & df[NUMERIC].gt(0).all(axis=1)
            & df.low.le(df[["open", "close"]].min(axis=1))
            & df.high.ge(df[["open", "close"]].max(axis=1)))
    df["valid"] = good.astype(int)
    df["session_id"] = pd.factorize(df.date, sort=True)[0]
    counts = df.symbol.value_counts()
    sessions = df.date.nunique()
    audit = dict(rows=len(df), tickers=len(counts), dates=sessions,
                 first=str(df.date.min().date()), last=str(df.date.max().date()),
                 invalid=int((~good).sum()), zero_volume=int(df.volume.eq(0).sum()),
                 full_history=int((counts == sessions).sum()))
    df["date"] = df.date.dt.strftime("%Y-%m-%d")
    return df, audit


def features(raw):
    df, audit = prepare(raw)
    with closing(sqlite3.connect(":memory:")) as db:
        df.to_sql("quotes", db, index=False, chunksize=20000)
        panel = pd.read_sql_query((ROOT / "features.sql").read_text(encoding="utf-8"),
                                  db, parse_dates=["date", "next_date"])
    audit["eligible"] = len(panel)
    return panel, audit


def match(sample, threshold=2.0):
    """One row per matched event. A typical stock can serve several events."""
    if threshold <= 1.2:
        raise ValueError("High and typical volume groups must be disjoint")
    data = sample.assign(move=sample.next_return.abs(),
                         up=100.0 * sample.next_return.gt(0),
                         capped=sample.next_return.abs().clip(upper=5))
    keys = ["date", "quintile"]
    typical = data[data.rel_volume.between(0.8, 1.2)]
    controls = typical.groupby(keys).agg(
        normal=("move", "mean"), up_normal=("up", "mean"),
        capped_normal=("capped", "mean"), controls=("symbol", "size"))
    candidates = data[data.rel_volume >= threshold]
    matched = candidates.join(controls, on=keys, how="inner", validate="many_to_one")
    return matched.sort_values(["date", "symbol"]), candidates


def interval(values, block=10, draws=2000):
    """Paired circular moving-block bootstrap over ordered, matched outcome dates."""
    values = np.asarray(values)
    n = len(values)
    if n < block:
        raise ValueError("Too few matched days for requested block length")
    starts = np.random.default_rng(SEED).integers(
        0, n, size=(draws, (n + block - 1) // block))
    indices = (starts[:, :, None] + np.arange(block)).reshape(draws, -1)[:, :n]
    return np.quantile(values[indices % n].mean(axis=1), [0.025, 0.975])


def summarize(events, candidates):
    # Each high-volume ticker gets one vote within a date. Each date gets
    # one vote in the final estimate, even on market-wide volume spikes.
    daily = events.groupby("next_date", sort=True).agg(
        events=("symbol", "size"), high=("move", "mean"), normal=("normal", "mean"),
        up_high=("up", "mean"), up_normal=("up_normal", "mean"),
        capped=("capped", "mean"), capped_normal=("capped_normal", "mean"))
    daily["gap"] = daily.high - daily.normal
    daily["up_gap"] = daily.up_high - daily.up_normal
    lo, hi = interval(daily.gap)
    up_lo, up_hi = interval(daily.up_gap)
    means = daily[["high", "normal", "gap", "up_high", "up_normal", "up_gap"]].mean()
    result = dict(days=len(daily), events=len(events), candidates=len(candidates),
                  **means.to_dict(), lo=lo, hi=hi, up_lo=up_lo, up_hi=up_hi,
                  lift_pct=100 * means.gap / means.normal,
                  capped_gap=(daily.capped - daily.capped_normal).mean(),
                  positive_days=int((daily.gap > 0).sum()))
    return result, daily


def analyze(panel, audit, out):
    sample = panel[panel.next_date.dt.year.isin(TEST_YEARS)]
    study = {}
    for cutoff in (1.5, 2, 3):
        events, candidates = match(sample, cutoff)
        periods = {}
        for year in ("all", *TEST_YEARS):
            def period(df):
                return df if year == "all" else df[df.next_date.dt.year == year]
            result, daily = summarize(period(events), period(candidates))
            periods[str(year)] = result
            if year == "all" and cutoff == 2:
                daily.to_csv(out / "daily.csv", float_format="%.9f")
                events.to_csv(out / "events.csv", index=False, float_format="%.9f")
                result["min_5_events_gap"] = daily.loc[daily.events >= 5, "gap"].mean()
                result["event_weighted_gap"] = (events.move - events.normal).mean()
                result["block_5"] = interval(daily.gap, block=5).tolist()
                result["block_20"] = interval(daily.gap, block=20).tolist()
        study[str(cutoff)] = periods
    return {"audit": audit, "study": study, "model": evaluate(panel)}


def render(payload):
    """Refresh only the embedded data, keeping the report usable offline."""
    page = (ROOT / "report.html").read_text(encoding="utf-8")
    start = '<script type="application/json" id="study-data">'
    before, sep, rest = page.partition(start)
    _, end, after = rest.partition("</script>")
    if not sep or not end:
        raise ValueError("Missing data section in report.html")
    return before + start + payload.replace("<", r"\u003c") + end + after


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "results")
    args = parser.parse_args()
    if args.out.resolve() == ROOT:
        parser.error("Use a separate results folder")
    if hashlib.sha256(DATA.read_bytes().replace(b"\r\n", b"\n")).hexdigest() != SHA256:
        raise ValueError("Source file changed. Restore prices.csv before reproducing the study.")
    args.out.mkdir(parents=True, exist_ok=True)
    panel, audit = features(pd.read_csv(DATA))
    report = analyze(panel, audit, args.out)
    payload = json.dumps(report, allow_nan=False, indent=2)
    (args.out / "summary.json").write_text(payload + "\n", encoding="utf-8")
    (args.out / "report.html").write_text(render(payload), encoding="utf-8")
    print(json.dumps(report["study"]["2"]["all"], indent=2))
    print(f"Saved summary, matched events, daily estimates and report to {args.out}")


if __name__ == "__main__":
    main()
