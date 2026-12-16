#!/usr/bin/env python3
"""Download daily history for every NASDAQ, NYSE and ASX company into data_cache.

Downloads in batches, retries with a growing pause when Yahoo refuses, and
skips symbols already cached since the last weekly close, so an interrupted run
can simply be started again.

Usage:
    python scripts/download_universe.py [--limit 100]
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from datetime import datetime, timedelta
from pathlib import Path

APP_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(APP_ROOT / "src"))

from data import equity_data as ed  # noqa: E402
from data.universe import (  # noqa: E402
    fetch_asx_listed,
    get_universe,
    is_common_stock,
)

START = "2010-01-01"
BATCH = 50
MAX_TRIES = 5


def companies(cache_dir: str) -> list:
    """Return every ordinary company share on the three exchanges."""
    rows = get_universe(["NASDAQ", "NYSE"], cache_dir) + fetch_asx_listed(cache_dir)
    return [row for row in rows if is_common_stock(row)]


def is_current(symbol: str, cache_dir: str) -> bool:
    """Report whether a cache file was written after the last weekly close."""
    path = ed._cache_path(symbol, START, None, cache_dir)
    if not os.path.exists(path):
        return False
    now = ed._exchange_time(symbol)
    settled = ed._week_settled(datetime(now.year, now.month, now.day))
    if settled > now:
        settled -= timedelta(days=7)
    return ed._exchange_time(symbol, os.path.getmtime(path)) >= settled


def download(symbols: list, cache_dir: str) -> list:
    """Download one batch, cache what arrived and return what did not."""
    import yfinance as yf

    frame = yf.download(symbols, start=START, interval="1d", auto_adjust=True,
                        actions=False, progress=False, group_by="ticker", threads=8)
    missing = []
    for symbol in symbols:
        try:
            bars = ed._frame_to_bars(frame[symbol].dropna(how="all"))
        except KeyError:
            bars = []
        if bars:
            ed._write_cached_bars(ed._cache_path(symbol, START, None, cache_dir), bars)
        else:
            missing.append(symbol)
    return missing


def main() -> int:
    """Download the universe and report what could not be fetched."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--cache", default=str(APP_ROOT / "data_cache"))
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()

    rows = companies(args.cache)[:args.limit]
    with open(os.path.join(args.cache, "universe_companies.json"), "w",
              encoding="utf-8") as handle:
        json.dump(rows, handle)
    wanted = [ed.US_INDEX_SYMBOL, ed.AU_INDEX_SYMBOL] + [row["symbol"] for row in rows]
    todo = [symbol for symbol in wanted if not is_current(symbol, args.cache)]
    print(f"{len(wanted)} symbols, {len(todo)} to download", flush=True)

    unavailable = []
    for at in range(0, len(todo), BATCH):
        batch = todo[at:at + BATCH]
        size, pause = len(batch), 30
        for attempt in range(MAX_TRIES):
            try:
                batch = download(batch, args.cache)
            except Exception as exc:
                print(f"  batch error: {exc}", flush=True)
            # A few gaps are delisted or brand new symbols; many mean throttling.
            if len(batch) <= size * 0.3:
                break
            print(f"  {len(batch)}/{size} missing, waiting {pause}s", flush=True)
            time.sleep(pause)
            pause *= 2
        unavailable += batch
        print(f"{min(at + BATCH, len(todo))}/{len(todo)} "
              f"({len(unavailable)} unavailable)", flush=True)
        time.sleep(1)

    with open(os.path.join(args.cache, "universe_unavailable.json"), "w",
              encoding="utf-8") as handle:
        json.dump(unavailable, handle)
    print(f"Done. {len(unavailable)} symbols had no data.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
