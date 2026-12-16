#!/usr/bin/env python3
"""Run a Weinstein stage-analysis backtest over weekly equity bars.

Fetches weekly bars for a symbol and a market index from the cached yfinance
data layer, builds a WeinsteinStrategy with a RiskManager sized to the given
equity, and prints the backtest summary plus a compact trade table.

Usage:
    PYTHONPATH=src python scripts/run_weinstein_backtest.py SYMBOL \\
        --index INDEX --start 2010-01-01 --equity 100000
"""

from __future__ import annotations

import argparse
import statistics
import sys
from collections import Counter
from pathlib import Path
from typing import List

APP_ROOT = Path(__file__).resolve().parent.parent

# Flat imports throughout src/ (e.g. `from strategy...`) require src/ on the
# import path, and the repo root keeps `data`/`strategy` importable either way.
sys.path.insert(0, str(APP_ROOT / "src"))
sys.path.insert(0, str(APP_ROOT))

from data.equity_data import (  # noqa: E402
    AU_INDEX_SYMBOL,
    US_INDEX_SYMBOL,
    fetch_weekly_ohlcv,
)
from strategy.backtester import Backtester, BacktestResult  # noqa: E402
from strategy.indicators import Indicators  # noqa: E402
from strategy.risk import RiskManager  # noqa: E402
from strategy.weinstein import Stage, WeinsteinStrategy  # noqa: E402


def parse_args(argv: List[str] = None) -> argparse.Namespace:
    """Parse command line arguments.

    Args:
        argv: Argument list (defaults to sys.argv[1:]).

    Returns:
        Parsed namespace.
    """
    parser = argparse.ArgumentParser(
        description="Backtest the Weinstein stage-analysis strategy on weekly bars."
    )
    parser.add_argument("symbol", help="Ticker to backtest, e.g. AAPL or BHP.AX")
    parser.add_argument("--index", default=None,
                        help="Market index ticker for the stage/RS filter "
                             "(default ^AXJO for .AX symbols, else ^GSPC)")
    parser.add_argument("--start", default="2010-01-01", help="Inclusive start date")
    parser.add_argument("--end", default=None, help="Exclusive end date (default latest)")
    parser.add_argument("--equity", type=float, default=100000.0,
                        help="Initial account equity (default 100000)")
    parser.add_argument("--risk-pct", type=float, default=1.0,
                        help="Percent of equity risked per trade (default 1.0)")
    parser.add_argument("--commission", type=float, default=0.1,
                        help="Commission per side as %% of notional (default 0.1)")
    parser.add_argument("--slippage-bps", type=float, default=10.0,
                        help="Adverse slippage in basis points per fill (default 10)")
    parser.add_argument("--debug-signals", action="store_true",
                        help="Print every BUY/SELL signal with its reasons")
    return parser.parse_args(argv)


def print_signals(symbol: str, bars: List[dict], index_bars: List[dict],
                  strategy: WeinsteinStrategy) -> List:
    """Print the BUY/SELL signals the strategy produced, with reasons.

    Args:
        symbol: Ticker being backtested.
        bars: Weekly stock bars.
        index_bars: Weekly index bars.
        strategy: Strategy instance used for the backtest.

    Returns:
        The full per-bar signal list, so callers can reuse it.
    """
    signals = strategy.evaluate_series(symbol, bars, index_bars)
    actionable = [s for s in signals if s.type.value in ("BUY", "SELL")]
    print(f"\nSignals ({len(actionable)} actionable of {len(signals)} bars):")
    if not actionable:
        print("  none")
        return signals
    for signal in actionable:
        print(f"  {signal.timestamp[:10]}  {signal.type.value:4s}  "
              f"close {signal.price:10.2f}")
        for reason in signal.reasons:
            print(f"      - {reason}")
    return signals


def print_stage_summary(symbol: str, bars: List[dict], index_bars: List[dict],
                        strategy: WeinsteinStrategy, signals: List) -> None:
    """Print the per-bar stage and relative-strength evidence behind the signals.

    Args:
        symbol: Ticker being backtested.
        bars: Weekly stock bars.
        index_bars: Weekly index bars.
        strategy: Strategy instance used for the backtest.
        signals: Signals returned by the strategy for the same bars.
    """
    stages = [signal.indicators.get("stage") for signal in signals]
    stock_counts = Counter(stage for stage in stages if stage)
    print(f"\n{symbol} stage distribution ({len(signals)} bars):")
    for stage in Stage:
        count = stock_counts.get(stage.value, 0)
        print(f"  {stage.value}: {count:4d} bars ({count / len(signals) * 100:5.1f}%)")
    print(f"  warm-up (no stage): {stages.count(None)} bars")

    rs_values = [signal.indicators.get("mansfield_rs") for signal in signals]
    rs_known = [value for value in rs_values if value is not None]
    if rs_known:
        passing = sum(1 for value in rs_known if value >= strategy.rs_min)
        print(f"\nMansfield RS: min {min(rs_known):+.2f}, "
              f"median {statistics.median(rs_known):+.2f}, max {max(rs_known):+.2f}; "
              f"{passing} of {len(rs_known)} bars >= {strategy.rs_min:+.2f}")

    aligned_bars, aligned_index = strategy._align_bars(bars, index_bars)
    if aligned_index:
        index_closes = [float(bar["close"]) for bar in aligned_index]
        index_ma = Indicators.sma(index_closes, strategy.ma_period)
        index_slopes = strategy._slopes(index_ma)
        labels, _ = strategy._label_stages(index_closes, index_ma, index_slopes)
        index_stages = [stage.value if stage else None for stage in labels]
        index_counts = Counter(stage for stage in index_stages if stage)
        print("\nIndex stage distribution:")
        for stage in Stage:
            count = index_counts.get(stage.value, 0)
            print(f"  {stage.value}: {count:4d} bars ({count / len(index_stages) * 100:5.1f}%)")

    highs = [float(bar["high"]) for bar in aligned_bars]
    volumes = [float(bar["volume"]) for bar in aligned_bars]
    candidates = 0
    volume_ok = 0
    for i in range(len(aligned_bars)):
        if stages[i] != Stage.STAGE_2.value:
            continue
        start = max(0, i - strategy.base_lookback)
        window_highs = highs[start:i]
        if not window_highs or float(aligned_bars[i]["close"]) <= max(window_highs):
            continue
        candidates += 1
        window_volumes = volumes[start:i]
        base_volume = sum(window_volumes) / len(window_volumes) if window_volumes else 0.0
        if base_volume <= 0 or volumes[i] / base_volume >= strategy.volume_mult:
            volume_ok += 1
    print(f"\nStage 2 bars closing above the {strategy.base_lookback}-week base high: "
          f"{candidates}")
    print(f"  of those, volume >= {strategy.volume_mult:.1f}x base average: {volume_ok}")


def print_result(result: BacktestResult) -> None:
    """Print the backtest summary and trade table.

    Args:
        result: Backtest result to report.
    """
    print(f"Date range:        {result.start_date[:10]} to {result.end_date[:10]}")
    print(f"Bars:              {result.num_bars}")
    print(f"Total trades:      {result.total_trades}")
    print(f"Win rate:          {result.win_rate:.2f}%")
    print(f"Total return:      {result.total_return_pct:.2f}%")
    print(f"Max drawdown:      {result.max_drawdown_pct:.2f}%")
    print(f"Final equity:      {result.final_equity:,.2f}")
    print(f"Benchmark return:  {result.benchmark_return_pct:.2f}%")
    print(f"Benchmark equity:  {result.benchmark_final_equity:,.2f}")

    print("\nTrades:")
    if not result.trades:
        print("  none")
        return
    header = (f"  {'entry':10s} {'entry px':>10s} {'exit':10s} {'exit px':>10s} "
              f"{'ret %':>8s}  reason")
    print(header)
    for trade in result.trades:
        print(f"  {trade['entry_time'][:10]:10s} {trade['entry_price']:10.2f} "
              f"{trade['exit_time'][:10]:10s} {trade['exit_price']:10.2f} "
              f"{trade['return_pct']:8.2f}  {trade['exit_reason']}")


def main(argv: List[str] = None) -> int:
    """Run the backtest and print the report.

    Args:
        argv: Argument list (defaults to sys.argv[1:]).

    Returns:
        Process exit code.
    """
    args = parse_args(argv)
    if args.index is None:
        args.index = AU_INDEX_SYMBOL if args.symbol.endswith(".AX") else US_INDEX_SYMBOL

    bars = fetch_weekly_ohlcv(args.symbol, args.start, args.end)
    index_bars = fetch_weekly_ohlcv(args.index, args.start, args.end)
    if not bars:
        print(f"No weekly bars returned for {args.symbol}.", file=sys.stderr)
        return 1
    if not index_bars:
        print(f"No weekly bars returned for index {args.index}; "
              "refusing to run without the market filter.", file=sys.stderr)
        return 1

    risk_manager = RiskManager(account_balance=args.equity,
                               risk_per_trade_pct=args.risk_pct)
    strategy = WeinsteinStrategy(risk_manager)
    backtester = Backtester(strategy, initial_equity=args.equity,
                            commission_pct=args.commission,
                            slippage_bps=args.slippage_bps,
                            short_enabled=False)

    print(f"Backtest: {args.symbol} vs {args.index} "
          f"(equity {args.equity:,.0f}, risk {args.risk_pct:.2f}%, "
          f"commission {args.commission:.2f}%/side, slippage {args.slippage_bps:.0f}bps)")
    print(f"Stock bars: {len(bars)}, index bars: {len(index_bars)}")

    result = backtester.run_bars(args.symbol, bars, index_bars)
    print_result(result)

    if args.debug_signals:
        signals = print_signals(args.symbol, bars, index_bars, strategy)
        print_stage_summary(args.symbol, bars, index_bars, strategy, signals)

    return 0


if __name__ == "__main__":
    sys.exit(main())
