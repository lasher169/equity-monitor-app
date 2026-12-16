#!/usr/bin/env python3
"""Scan the NASDAQ/NYSE/ASX universe and rank it by Weinstein stage and RS.

Loads the constituent universe, scans every symbol's weekly bars with the
Weinstein stage analysis, and prints the ranked table (Stage 2 advancing names
with the strongest Mansfield relative strength first).

Usage:
    PYTHONPATH=src python scripts/scan_universe.py \\
        --exchanges NASDAQ,NYSE,ASX --limit 20 --top 10 --json out.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import List, Optional

APP_ROOT = Path(__file__).resolve().parent.parent

# Flat imports throughout src/ (e.g. `from strategy...`) require src/ on the
# import path, and the repo root keeps `data`/`strategy` importable either way.
sys.path.insert(0, str(APP_ROOT / "src"))
sys.path.insert(0, str(APP_ROOT))

from data.universe import get_universe  # noqa: E402
from strategy.scanner import (  # noqa: E402
    DEFAULT_MAX_WORKERS,
    DEFAULT_START,
    ScanResult,
    rank_results,
    scan_universe,
    summarise,
)

PROGRESS_EVERY = 50


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    """Parse command line arguments.

    Args:
        argv: Argument list (defaults to sys.argv[1:]).

    Returns:
        Parsed namespace.
    """
    parser = argparse.ArgumentParser(
        description="Scan the equity universe and rank it by Weinstein stage."
    )
    parser.add_argument("--exchanges", default="NASDAQ,NYSE,ASX",
                        help="Comma-separated exchanges to scan (default NASDAQ,NYSE,ASX)")
    parser.add_argument("--limit", type=int, default=None,
                        help="Maximum number of symbols to scan (default all)")
    parser.add_argument("--workers", type=int, default=DEFAULT_MAX_WORKERS,
                        help=f"Worker threads (default {DEFAULT_MAX_WORKERS})")
    parser.add_argument("--top", type=int, default=25,
                        help="Rows to print in the ranked table (default 25)")
    parser.add_argument("--json", dest="json_path", default=None,
                        help="Write the full ranked list to this JSON file")
    parser.add_argument("--start", default=DEFAULT_START,
                        help=f"Inclusive start date (default {DEFAULT_START})")
    return parser.parse_args(argv)


def _progress(done: int, total: int, symbol: str) -> None:
    """Report scan progress to stderr every PROGRESS_EVERY symbols.

    Args:
        done: Symbols completed so far.
        total: Symbols queued for the scan.
        symbol: Symbol that just completed.
    """
    if done % PROGRESS_EVERY == 0 or done == total:
        print(f"scanned {done}/{total} ({symbol})", file=sys.stderr, flush=True)


def _fmt(value: Optional[float], digits: int = 2) -> str:
    """Format an optional float for the table.

    Args:
        value: Value to format.
        digits: Decimal places.

    Returns:
        Fixed-point string, or an em dash when the value is missing.
    """
    return "—" if value is None else f"{float(value):.{digits}f}"


def print_table(ranked: List[ScanResult], top: int) -> None:
    """Print the ranked scan table.

    Args:
        ranked: Ranked, error-free scan results.
        top: Maximum number of rows to print.
    """
    print(f"\n{'rank':>4}  {'symbol':10s} {'exch':6s} {'stage':8s} {'signal':6s} "
          f"{'price':>10s} {'chg %':>8s} {'MA slope':>9s} {'Mansfield':>10s}")
    if not ranked:
        print("  no results")
        return
    for rank, result in enumerate(ranked[:top], start=1):
        change = "—" if result.change_pct is None else f"{result.change_pct:+.2f}"
        slope = "—" if result.ma_slope is None else f"{result.ma_slope * 100:+.2f}%"
        print(f"{rank:>4}  {result.symbol:10s} {str(result.exchange or '—'):6s} "
              f"{str(result.stage or '—'):8s} "
              f"{str(result.signal or '—'):6s} {_fmt(result.price):>10s} "
              f"{change:>8s} {slope:>9s} {_fmt(result.mansfield_rs):>10s}")


def main(argv: Optional[List[str]] = None) -> int:
    """Run the universe scan and print the ranked table.

    Args:
        argv: Argument list (defaults to sys.argv[1:]).

    Returns:
        Process exit code.
    """
    args = parse_args(argv)
    exchanges = [name.strip() for name in args.exchanges.split(",") if name.strip()]

    universe = get_universe(exchanges)
    print(f"Universe: {len(universe)} symbols "
          f"({', '.join(exchanges) or 'all exchanges'})")
    if not universe:
        print("No constituents available; check the network or data_cache.",
              file=sys.stderr)
        return 1

    results = scan_universe(
        universe,
        exchanges=exchanges,
        max_workers=args.workers,
        limit=args.limit,
        start=args.start,
        progress=_progress,
    )
    ranked = rank_results(results)
    summary = summarise(results)

    print(f"\nScanned {summary['scanned']}, errored {summary['errored']}, "
          f"ranked {len(ranked)}, buy signals {summary['buys']}")
    print("Stage counts: " + ", ".join(
        f"{stage}={count}" for stage, count in summary["stage_counts"].items()
    ))
    print_table(ranked, args.top)

    if args.json_path:
        payload = {
            "summary": {key: value for key, value in summary.items() if key != "top"},
            "results": [result.to_dict() for result in ranked],
        }
        with open(args.json_path, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2)
        print(f"\nWrote {len(ranked)} ranked results to {args.json_path}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
