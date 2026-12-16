#!/usr/bin/env python3
"""Backtest every downloaded company at several stop caps and compare them.

Each stock is tested alone with the same starting equity and 1% risk per trade.
Every trade is compared with holding the same dollar amount in its market index
over the same weeks. Thinly traded stocks are left out of the main results,
because they could not be bought at these prices.

Usage:
    python scripts/download_universe.py
    python scripts/wide_test.py --until 2026-12-12 --out wide_trades.json
"""

from __future__ import annotations

import argparse
import itertools
import json
import statistics
import sys
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime
from pathlib import Path

APP_ROOT = Path(__file__).resolve().parent.parent
EQUITY = 100000.0
CAPS = (0.10, 0.15, 0.20, 0.25, 1.0)
MIN_WEEKLY_TURNOVER = 1_000_000.0
SPLIT_DATE = "2019-01-01"
#: A weekly close this many times the last is treated as a data error.
MAX_WEEKLY_JUMP = 5.0

_STATE: dict = {}


def load_weekly(symbol: str, cache: str, until: datetime) -> list:
    """Load one symbol's weekly bars from the cache, or an empty list."""
    from data.equity_data import _cache_path, _load_cached_bars
    from strategy.timeframes import resample_daily_to_weekly

    path = Path(_cache_path(symbol, "2010-01-01", None, cache))
    if not path.exists():
        return []
    return resample_daily_to_weekly(
        [bar for bar in _load_cached_bars(str(path)) if bar["time"] < until])


def week(bar: dict) -> tuple:
    """Return a bar's ISO year and week."""
    return tuple(bar["time"].isocalendar())[:2]


def setup(src: str, cache: str, until: datetime, modes: list) -> None:
    """Prepare a worker: import the code under test and load the indices."""
    sys.path.insert(0, src)
    _STATE.update(cache=cache, until=until, modes=modes, index={
        "US": load_weekly("^GSPC", cache, until),
        "AU": load_weekly("^AXJO", cache, until),
    })


def backtest_symbol(row: dict) -> dict:
    """Backtest one company at every stop cap."""
    from strategy.backtester import Backtester
    from strategy.risk import RiskManager
    from strategy.weinstein import WeinsteinStrategy

    bars = load_weekly(row["symbol"], _STATE["cache"], _STATE["until"])
    if len(bars) < 61:
        return {"status": "short", "trades": []}
    for before, after in zip(bars, bars[1:]):
        if before["close"] <= 0 or after["close"] / before["close"] > MAX_WEEKLY_JUMP:
            return {"status": "bad_data", "trades": []}
    index = _STATE["index"]["AU" if row["exchange"] == "ASX" else "US"]
    index_by_week = {week(bar): bar for bar in index}

    out = []
    for mode, cap in itertools.product(_STATE["modes"], CAPS):
        # Older versions of the code have no entry_mode argument.
        extra = {} if mode == "close" else {"entry_mode": mode}
        strategy = WeinsteinStrategy(RiskManager(account_balance=EQUITY),
                                     max_stop_pct=cap, **extra)
        # Display-only score, slow over long histories and unused by any rule.
        strategy.trend_tracker.compute_trend_score = lambda prices, volumes: None
        signals = {s.timestamp: s for s in strategy.evaluate_series(row["symbol"], bars, index)}
        result = Backtester(strategy, initial_equity=EQUITY,
                            short_enabled=False).run_bars(row["symbol"], bars, index)
        for trade in result.trades:
            entry, exit_ = trade["entry_index"], trade["exit_index"]
            base = bars[max(0, entry - 21):entry - 1]
            first = index_by_week.get(week(bars[entry]))
            last = index_by_week.get(week(bars[exit_]))
            if not base or first is None or last is None:
                continue
            at_open = trade["exit_reason"] == "signal"
            index_return = last["open" if at_open else "close"] / first["open"] - 1
            notional = trade["position_size"] * trade["entry_price"]
            # Trade records include slippage but not the 0.1% commission per side.
            pnl = trade["pnl"] - 0.001 * trade["position_size"] * (
                trade["entry_price"] + trade["exit_price"])
            signal = signals[bars[entry - 1]["time"].isoformat()]
            out.append({
                "symbol": row["symbol"], "exchange": row["exchange"], "cap": cap,
                "mode": mode,
                "stage1": any("Stage 1 to" in reason for reason in signal.reasons),
                "entry": trade["entry_time"][:10], "exit": trade["exit_time"][:10],
                "weeks": exit_ - entry, "reason": trade["exit_reason"],
                "turnover": sum(b["close"] * b["volume"] for b in base) / len(base),
                "return_pct": pnl / notional * 100, "index_pct": index_return * 100,
                # Profit as a percentage of the account, where 1% is risked.
                "account_pct": pnl / EQUITY * 100,
                "excess_pct": (pnl - notional * index_return) / EQUITY * 100,
            })
    return {"status": "ok", "trades": out}


def summary(trades: list) -> str:
    """Format one table line for a group of trades."""
    if not trades:
        return f"{0:7d}"
    excess = sorted(trade["excess_pct"] for trade in trades)
    trimmed = excess[:len(excess) - max(1, len(excess) // 100)] or excess
    return (f"{len(trades):7d} {sum(t['stage1'] for t in trades):7d} "
            f"{sum(t['return_pct'] > 0 for t in trades) / len(trades):6.0%} "
            f"{statistics.median(t['weeks'] for t in trades):6.0f} "
            f"{statistics.mean(t['return_pct'] for t in trades):+8.1f} "
            f"{statistics.median(t['return_pct'] for t in trades):+8.1f} "
            f"{statistics.mean(t['account_pct'] for t in trades):+8.3f} "
            f"{statistics.mean(excess):+8.3f} {statistics.mean(trimmed):+8.3f} "
            f"{sum(excess):+9.0f}")


HEADER = (f"{'entry':>8} {'cap':>5} {'trades':>7} {'stage1':>7} {'win':>6} {'weeks':>6} {'avg %':>8} "
          f"{'med %':>8} {'acct %':>8} {'excess':>8} {'ex top1%':>8} {'total':>9}")


def table(title: str, trades: list) -> None:
    """Print one table with a line per stop cap."""
    print(f"\n{title}\n{HEADER}")
    for mode, cap in sorted({(t["mode"], t["cap"]) for t in trades}, reverse=True,
                            key=lambda key: (key[0], -key[1])):
        group = [t for t in trades if (t["mode"], t["cap"]) == (mode, cap)]
        print(f"{mode:>8} {'none' if cap == 1.0 else f'{cap:.0%}':>5} {summary(group)}")


def main() -> int:
    """Run the test over every company and print the comparison."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--src", default=str(APP_ROOT / "src"))
    parser.add_argument("--cache", default=str(APP_ROOT / "data_cache"))
    parser.add_argument("--until", required=True, help="Ignore daily bars from this date on")
    parser.add_argument("--out", default=None, help="Write every trade to this JSON file")
    parser.add_argument("--entry", nargs="+", choices=["close", "buy_stop"],
                        default=["close"], help="Entry modes to compare")
    parser.add_argument("--jobs", type=int, default=None)
    args = parser.parse_args()

    with open(Path(args.cache) / "universe_companies.json", encoding="utf-8") as handle:
        rows = json.load(handle)
    until = datetime.fromisoformat(args.until)
    with ProcessPoolExecutor(args.jobs, initializer=setup,
                             initargs=(args.src, args.cache, until, args.entry)) as pool:
        results = list(pool.map(backtest_symbol, rows, chunksize=20))

    counts = {status: sum(r["status"] == status for r in results)
              for status in ("ok", "short", "bad_data")}
    trades = [trade for result in results for trade in result["trades"]]
    print(f"{len(rows)} companies: {counts['ok']} tested, {counts['short']} without "
          f"enough history, {counts['bad_data']} dropped for price errors")
    liquid = [t for t in trades if t["turnover"] >= MIN_WEEKLY_TURNOVER]
    print("acct % = average profit per trade as % of the account (1% risked). "
          "excess = the same, minus the index. ex top1% = excess without the best 1%. "
          "total = sum of excess.")
    table("Liquid stocks, entries before 2019", [t for t in liquid if t["entry"] < SPLIT_DATE])
    table("Liquid stocks, entries from 2019", [t for t in liquid if t["entry"] >= SPLIT_DATE])
    for exchange in ("NASDAQ", "NYSE", "ASX"):
        table(f"Liquid stocks, {exchange}, all years",
              [t for t in liquid if t["exchange"] == exchange])
    table("All stocks including thinly traded, all years", trades)
    if args.out:
        with open(args.out, "w", encoding="utf-8") as handle:
            json.dump(trades, handle)
    return 0


if __name__ == "__main__":
    sys.exit(main())
