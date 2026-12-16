#!/usr/bin/env python3
"""Recompute the numbers in docs/REVIEW_TRACKER.md from the cached price data.

Works offline and never writes to the cache. Entry and exit checks are redone
here from the raw bars, so the audit does not simply repeat what the strategy
says about itself. Point --src at another checkout's src/ folder to measure a
different version of the code on the same data.

Usage:
    python scripts/audit_strategy.py --until 2026-12-12
    python scripts/audit_strategy.py --until 2026-12-12 --src /path/to/old/src
"""

from __future__ import annotations

import argparse
import statistics
import sys
from datetime import datetime, timedelta
from pathlib import Path

APP_ROOT = Path(__file__).resolve().parent.parent
SUFFIX = "_2010-01-01_latest.csv"
EQUITY = 100000.0


def parse_args() -> argparse.Namespace:
    """Parse command line arguments."""
    today = datetime.now()
    monday = today - timedelta(days=today.weekday())
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--src", default=str(APP_ROOT / "src"),
                        help="src/ folder of the version to audit (default: this one)")
    parser.add_argument("--cache", default=str(APP_ROOT / "data_cache"))
    parser.add_argument("--until", default=monday.strftime("%Y-%m-%d"),
                        help="Ignore daily bars from this date on (default: this Monday)")
    parser.add_argument("--max-stop-pct", type=float, default=None,
                        help="Override the strategy's entry stop cap, e.g. 0.99 for none")
    return parser.parse_args()


def sma_slopes(closes):
    """Return the 30-week SMA and its 4-week average slope, computed directly."""
    sma = [sum(closes[i - 29:i + 1]) / 30 if i >= 29 else None for i in range(len(closes))]
    slope = [(sma[i] / sma[i - 4] - 1) / 4 if i >= 33 else None for i in range(len(closes))]
    return sma, slope


def follows_decline(i, closes, sma, slope) -> bool:
    """Report whether the last 4-week trend before bar i's advance was a decline."""
    def trend(j):
        if slope[j] is None:
            return 0
        if closes[j] > sma[j] and slope[j] > 0.001:
            return 1
        return -1 if closes[j] < sma[j] and slope[j] < -0.001 else 0

    j = i
    while j >= 0 and trend(j) == 1:
        j -= 1
    while j >= 3:
        window = {trend(k) for k in range(j - 3, j + 1)}
        if window == {-1}:
            return True
        if window == {1}:
            return False
        j -= 1
    return False


def main() -> int:
    """Print the audit table."""
    args = parse_args()
    sys.path.insert(0, args.src)
    from data.equity_data import _load_cached_bars
    from strategy.backtester import Backtester
    from strategy.risk import RiskManager
    from strategy.timeframes import resample_daily_to_weekly
    from strategy.weinstein import WeinsteinStrategy

    until = datetime.fromisoformat(args.until)
    weekly = {}
    for path in sorted(Path(args.cache).glob("*" + SUFFIX)):
        daily = [bar for bar in _load_cached_bars(str(path)) if bar["time"] < until]
        if daily:
            weekly[path.name[:-len(SUFFIX)]] = resample_daily_to_weekly(daily)
    missing = {"_GSPC", "_AXJO"} - set(weekly)
    if missing:
        print(f"Missing index cache files: {sorted(missing)}", file=sys.stderr)
        return 1

    options = {} if args.max_stop_pct is None else {"max_stop_pct": args.max_stop_pct}
    stop_gaps, holds, trades = [], [], []
    stage1 = stage1_bad = no_index_buys = 0
    stocks = [symbol for symbol in weekly if not symbol.startswith("_")]
    for symbol in stocks:
        bars = weekly[symbol]
        index = weekly["_AXJO" if symbol.endswith("_AX") else "_GSPC"]

        def strategy():
            return WeinsteinStrategy(RiskManager(account_balance=EQUITY), **options)

        signals = strategy().evaluate_series(symbol, bars, index)
        position_of = {bar["time"].isoformat(): i for i, bar in enumerate(bars)}
        closes = [bar["close"] for bar in bars]
        sma, slope = sma_slopes(closes)
        for signal in signals:
            if signal.type.value != "BUY":
                continue
            stop_gaps.append(1 - signal.trade_plan["stop_loss"] / signal.price)
            if any("Stage 1 to Stage 2" in reason for reason in signal.reasons):
                stage1 += 1
                i = position_of[signal.timestamp]
                stage1_bad += not follows_decline(i, closes, sma, slope)
        no_index_buys += sum(signal.type.value == "BUY" for signal in
                             strategy().evaluate_series(symbol, bars, []))
        result = Backtester(strategy(), initial_equity=EQUITY,
                            short_enabled=False).run_bars(symbol, bars, index)
        trades += result.trades
        holds += [trade["exit_index"] - trade["entry_index"] for trade in result.trades
                  if trade["exit_reason"] != "end"]

    def median(values, form):
        return form.format(statistics.median(values)) if values else "n/a"

    returns = [trade["return_pct"] for trade in trades]
    rows = [
        ("Stocks audited", len(stocks)),
        ("Data up to", max(bars[-1]["time"] for bars in weekly.values()).date()),
        ("Buy signals", len(stop_gaps)),
        ("Stage 1 buys", stage1),
        ("Stage 1 buys with no prior decline", stage1_bad),
        ("Buys with stop more than 15% away", sum(gap > 0.15 + 1e-9 for gap in stop_gaps)),
        ("Median stop distance", median(stop_gaps, "{:.1%}")),
        ("Buys when index data is missing", no_index_buys),
        ("Backtest trades", len(trades)),
        ("Median weeks held (closed trades)", median(holds, "{:.0f}")),
        ("Win rate", f"{sum(r > 0 for r in returns) / len(returns):.0%}" if returns else "n/a"),
        ("Average return per trade",
         f"{statistics.mean(returns):+.1f}%" if returns else "n/a"),
        ("Median return per trade", median(returns, "{:+.1f}%")),
        ("Total profit, all stocks", f"{sum(trade['pnl'] for trade in trades):+,.0f}"),
    ]
    for name, value in rows:
        print(f"{name:38s} {value}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
