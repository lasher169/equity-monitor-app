#!/usr/bin/env python3
"""Download daily history for every NASDAQ, NYSE and ASX company into data_cache.

Skips symbols already cached since the last weekly close, so an interrupted run
can simply be started again. The dashboard does the same in the background when
WATCHLIST=ALL.

Usage:
    python scripts/download_universe.py [--limit 100]
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
from pathlib import Path

APP_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(APP_ROOT / "src"))

from data.bulk import get_companies, update_cache  # noqa: E402
from data.equity_data import AU_INDEX_SYMBOL, US_INDEX_SYMBOL  # noqa: E402
from data.universe import refresh_listings  # noqa: E402


def main() -> int:
    """Download the universe and report progress."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--cache", default=str(APP_ROOT / "data_cache"))
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="  %(message)s")

    refresh_listings(cache_dir=args.cache)
    rows = get_companies(cache_dir=args.cache)[:args.limit]
    with open(os.path.join(args.cache, "universe_companies.json"), "w",
              encoding="utf-8") as handle:
        json.dump(rows, handle)
    symbols = [US_INDEX_SYMBOL, AU_INDEX_SYMBOL] + [row["symbol"] for row in rows]
    count = update_cache(symbols, args.cache, progress=lambda done, total: print(
        f"{done}/{total}", flush=True))
    print(f"Done. {count} of {len(symbols)} symbols downloaded.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
