#!/usr/bin/env python3
"""Study every Stage 1 breakout: which pulled back, which ran, and what differed.

A breakout is the first weekly close above the 20-week high and the 30-week MA,
out of a base that follows a real decline, with the MA no longer falling. Volume,
relative strength, market and stop distance are not required: they are the
characteristics being studied. Each one is split into thirds using breakouts
before 2019, and the same cut-offs are then applied to breakouts from 2019 on.

Usage:
    python scripts/breakout_study.py --until 2026-12-12
"""

from __future__ import annotations

import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import wide_test as wt  # noqa: E402

HORIZON = 52        # weeks each breakout is followed
PULLBACK_WEEKS = 13
NEAR = 1.02         # a low within 2% of the breakout level is a pullback
WIN, LOSS = 1.5, 0.85
FEATURES = {
    "vol4": "Volume vs prior 4 weeks (x)",
    "vol20": "Volume vs prior 20 weeks (x)",
    "rs": "Relative strength level (%)",
    "rs_chg": "Relative strength, 13-week change",
    "ma_slope": "30-week MA slope (%/week)",
    "base_weeks": "Base length (weeks)",
    "base_depth": "Base height (%)",
    "stop_dist": "Distance to stop (%)",
    "ext": "Close above breakout level (%)",
    "overhead": "Below 2-year high (%)",
    "rise": "Rise from base low (%)",
    "index_dist": "Index vs its 30-week MA (%)",
    "turnover": "Weekly turnover (millions)",
    "volatility": "Typical weekly move, prior year (%)",
}


def study(row: dict) -> list:
    """Return every liquid Stage 1 breakout of one company."""
    from strategy.indicators import Indicators
    from strategy.weinstein import WeinsteinStrategy

    bars = wt.load_weekly(row["symbol"], wt._STATE["cache"], wt._STATE["until"])
    if len(bars) < 120 or any(
            a["close"] <= 0 or b["close"] / a["close"] > wt.MAX_WEEKLY_JUMP
            for a, b in zip(bars, bars[1:])):
        return []
    strategy = WeinsteinStrategy()
    index = wt._STATE["index"]["AU" if row["exchange"] == "ASX" else "US"]
    bars, index = strategy._align_bars(bars, index)
    if len(bars) < 120:
        return []
    close, high, low, vol, opens = (
        [float(b[k]) for b in bars] for k in ("close", "high", "low", "volume", "open"))
    iclose, iopen = [float(b["close"]) for b in index], [float(b["open"]) for b in index]
    ma, ima = Indicators.sma(close, 30), Indicators.sma(iclose, 30)
    slopes = strategy._slopes(ma)
    stages, ends = strategy._label_stages(close, ma, slopes)
    rs = strategy._mansfield_rs(close, iclose)

    events, last = [], -99
    for i in range(104, len(bars) - 1):
        level = max(high[i - 20:i])
        if (close[i] <= level or close[i] <= ma[i] or ends[i - 1] is None
                or slopes[i] <= -strategy.ma_flat_threshold or rs[i - 13] is None):
            continue
        start = ends[i - 1] + 1
        if i - start < strategy.min_base_weeks:
            continue
        # Only the first breakout from a base counts.
        fresh, last = i - last > 20, i
        base4, base20 = np.mean(vol[i - 4:i]), np.mean(vol[i - 20:i])
        turnover = np.mean([c * v for c, v in zip(close[i - 20:i], vol[i - 20:i])])
        if not fresh or turnover < wt.MIN_WEEKLY_TURNOVER or base4 <= 0:
            continue

        entry = opens[i + 1]
        base_low = min(low[start:i])
        if entry <= 0 or base_low <= 0:
            continue
        end = min(i + HORIZON, len(bars) - 1)
        outcome = "neither"
        for j in range(i + 1, end + 1):  # loss first when one week touches both
            if low[j] <= entry * LOSS:
                outcome = "loss"
                break
            if high[j] >= entry * WIN:
                outcome = "win"
                break
        ret = close[end] / entry - 1
        events.append({
            "symbol": row["symbol"], "exchange": row["exchange"],
            "date": bars[i]["time"].isoformat()[:10], "full": i + HORIZON < len(bars),
            "pullback": min(low[i + 1:i + 1 + PULLBACK_WEEKS]) <= level * NEAR,
            "pullback_exact": min(low[i + 1:i + 1 + PULLBACK_WEEKS]) <= level,
            "outcome": outcome, "ret": ret * 100,
            "peak": (max(high[i + 1:end + 1]) / entry - 1) * 100,
            "excess": (ret - (iclose[end] / iopen[i + 1] - 1)) * 100,
            "vol4": vol[i] / base4, "vol20": vol[i] / base20, "rs": rs[i],
            "rs_chg": rs[i] - rs[i - 13], "ma_slope": slopes[i] * 100,
            "base_weeks": i - start, "base_depth": (max(high[start:i]) / base_low - 1) * 100,
            "stop_dist": (1 - strategy._initial_stop(i, low, min(low[i - 20:i])) / close[i]) * 100,
            "ext": (close[i] / level - 1) * 100,
            "overhead": (1 - close[i] / max(high[i - 104:i + 1])) * 100,
            "rise": (close[i] / base_low - 1) * 100,
            "index_dist": (iclose[i] / ima[i] - 1) * 100, "turnover": turnover / 1e6,
            "volatility": np.std(np.diff(np.log(close[i - 52:i]))) * 100,
        })
    return events


def line(group: list) -> str:
    """Summarise a group of breakouts."""
    if not group:
        return f"{0:7d}"
    excess = [e["excess"] for e in group]
    return (f"{len(group):7d} {np.mean([not e['pullback'] for e in group]):8.0%} "
            f"{np.mean([e['outcome'] == 'win' for e in group]):6.0%} "
            f"{np.mean([e['outcome'] == 'loss' for e in group]):6.0%} "
            f"{np.median([e['peak'] for e in group]):+8.0f} "
            f"{np.median([e['ret'] for e in group]):+8.1f} "
            f"{np.median(excess):+8.1f} {np.mean(excess):+8.1f}")


COLUMNS = (f"{'count':>7} {'no pull':>8} {'+50%':>6} {'-15%':>6} {'peak':>8} "
           f"{'med 1y':>8} {'med exc':>8} {'avg exc':>8}")


def spread(events: list, name: str, cuts: tuple, value) -> tuple:
    """Top-third minus bottom-third mean of ``value``, with a 95% range.

    Breakouts cluster in market rallies, so whole months are resampled.
    """
    months: dict = {}
    for e in events:
        side = 1 if e[name] > cuts[1] else 0 if e[name] <= cuts[0] else None
        if side is not None:
            cell = months.setdefault(e["date"][:7], np.zeros(4))
            cell[side * 2] += value(e)
            cell[side * 2 + 1] += 1
    cells = np.array(list(months.values()))

    def gap(total):
        return total[..., 2] / total[..., 3] - total[..., 0] / total[..., 1]
    picks = np.random.default_rng(0).integers(0, len(cells), (2000, len(cells)))
    low, high = np.percentile(gap(cells[picks].sum(axis=1)), [2.5, 97.5])
    return gap(cells.sum(axis=0)), low, high


def main() -> int:
    """Collect the breakouts and print the comparisons."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--cache", default=str(wt.APP_ROOT / "data_cache"))
    parser.add_argument("--until", required=True, help="Ignore daily bars from this date on")
    parser.add_argument("--out", default=None, help="Write every breakout to this JSON file")
    parser.add_argument("--jobs", type=int, default=None)
    args = parser.parse_args()
    with open(Path(args.cache) / "universe_companies.json", encoding="utf-8") as handle:
        rows = json.load(handle)
    with ProcessPoolExecutor(args.jobs, initializer=wt.setup, initargs=(
            str(wt.APP_ROOT / "src"), args.cache,
            datetime.fromisoformat(args.until), [])) as pool:
        found = [e for group in pool.map(study, rows, chunksize=20) for e in group]
    if args.out:
        with open(args.out, "w", encoding="utf-8") as handle:
            json.dump(found, handle)

    events = [e for e in found if e["full"]]
    early = [e for e in events if e["date"] < wt.SPLIT_DATE]
    late = [e for e in events if e["date"] >= wt.SPLIT_DATE]
    print(f"{len(found)} breakouts in {len({e['symbol'] for e in found})} companies, "
          f"{len(events)} with a full year afterwards")
    print("no pull = never back within 2% of the breakout level in 13 weeks. "
          "+50% / -15% = which came first within a year.\n"
          "peak = median best gain within a year. exc = one-year return minus the index.")
    print(f"\n{'':34}{COLUMNS}")
    for label, group in (
            ("All", events), ("Before 2019", early), ("From 2019", late),
            *((x, [e for e in events if e["exchange"] == x]) for x in ("NASDAQ", "NYSE", "ASX")),
            ("Pulled back", [e for e in events if e["pullback"]]),
            ("Never pulled back", [e for e in events if not e["pullback"]])):
        print(f"{label:34}{line(group)}")
    print(f"Touched the exact breakout level: {np.mean([e['pullback_exact'] for e in events]):.0%}")

    for name, label in FEATURES.items():
        cuts = tuple(np.percentile([e[name] for e in early], [100 / 3, 200 / 3]))
        print(f"\n{label}: low <= {cuts[0]:.2f} < middle <= {cuts[1]:.2f} < high")
        for period, group in (("before 2019", early), ("from 2019", late)):
            for third, test in (("low", lambda v: v <= cuts[0]),
                                ("middle", lambda v: cuts[0] < v <= cuts[1]),
                                ("high", lambda v: v > cuts[1])):
                print(f"  {period:12} {third:18} {line([e for e in group if test(e[name])])}")

    def checklist(e):
        return e["vol4"] >= 2 and e["rs"] > 0 and e["index_dist"] > 0
    print(f"\nBook checklist (volume 2x prior 4 weeks, RS above zero, index above its MA)\n"
          f"{'':34}{COLUMNS}")
    for period, group in (("before 2019", early), ("from 2019", late)):
        print(f"{period + ', passes':34}{line([e for e in group if checklist(e)])}")
        print(f"{period + ', fails':34}{line([e for e in group if not checklist(e)])}")

    # Rank each trait among stocks of similar volatility, so that "jumpy stocks
    # move more" is not mistaken for a useful trait.
    edges = np.percentile([e["volatility"] for e in early], range(10, 100, 10))
    for name in FEATURES:
        for group in (early, late):
            bins: dict = {}
            for e in group:
                bins.setdefault(int(np.searchsorted(edges, e["volatility"])), []).append(e)
            for members in bins.values():
                values = np.array([e[name] for e in members])
                for e in members:
                    e["adj_" + name] = float(np.mean(values <= e[name]))
    print("\nSame, comparing only stocks of similar volatility")
    for title, value in (
            ("never pulled back, points", lambda e: 100.0 * (not e["pullback"])),
            ("reached +50% first, points", lambda e: 100.0 * (e["outcome"] == "win")),
            ("fell 15% first, points", lambda e: 100.0 * (e["outcome"] == "loss")),
            ("excess, capped at +/-100", lambda e: min(100.0, max(-100.0, e["excess"])))):
        print(f"\n{title}")
        for name, label in FEATURES.items():
            if name == "volatility":
                continue
            cells = []
            for group in (early, late):
                mid, low, high = spread(group, "adj_" + name, (1 / 3, 2 / 3), value)
                cells.append(f"{mid:+6.1f} ({low:+6.1f} to {high:+6.1f}){'*' if low * high > 0 else ' '}")
            print(f"  {label:36} {cells[0]}   {cells[1]}")

    print("\nHigh third minus low third (95% range). * = range excludes zero")
    for title, value in (
            ("never pulled back, points", lambda e: 100.0 * (not e["pullback"])),
            ("reached +50% first, points", lambda e: 100.0 * (e["outcome"] == "win")),
            ("fell 15% first, points", lambda e: 100.0 * (e["outcome"] == "loss")),
            ("excess, capped at +/-100", lambda e: min(100.0, max(-100.0, e["excess"])))):
        print(f"\n{title}")
        for name, label in FEATURES.items():
            cuts = tuple(np.percentile([e[name] for e in early], [100 / 3, 200 / 3]))
            cells = []
            for group in (early, late):
                mid, low, high = spread(group, name, cuts, value)
                cells.append(f"{mid:+6.1f} ({low:+6.1f} to {high:+6.1f}){'*' if low * high > 0 else ' '}")
            print(f"  {label:36} {cells[0]}   {cells[1]}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
