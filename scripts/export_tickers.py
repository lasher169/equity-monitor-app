#!/usr/bin/env python3
"""Save every ASX, NASDAQ and NYSE ordinary share to a CSV file.

Downloads the exchanges' current lists and applies the same filter as the
dashboard, so the file holds exactly the companies the app follows.

Usage:
    python scripts/export_tickers.py [--output data_cache/tickers.csv]
"""

from __future__ import annotations

import argparse
import csv
import logging
import sys
from collections import Counter
from pathlib import Path

APP_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(APP_ROOT / "src"))

from data.bulk import get_companies  # noqa: E402
from data.universe import refresh_listings  # noqa: E402


def main() -> int:
    """Write the CSV and print how many companies each exchange has."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--cache", default=str(APP_ROOT / "data_cache"))
    parser.add_argument("--output", default=str(APP_ROOT / "data_cache" / "tickers.csv"))
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="  %(message)s")

    refresh_listings(cache_dir=args.cache)
    rows = get_companies(cache_dir=args.cache)
    if not rows:
        print("No ticker lists could be downloaded.")
        return 1
    # The byte order mark makes Excel read accented names correctly.
    with open(args.output, "w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.writer(handle)
        writer.writerow(["Symbol", "Name", "Exchange"])
        writer.writerows([row["symbol"], row["name"], row["exchange"]] for row in rows)
    counts = Counter(row["exchange"] for row in rows)
    print(f"Saved {len(rows):,} shares to {args.output}")
    print(", ".join(f"{name} {count:,}" for name, count in counts.items()))
    return 0


if __name__ == "__main__":
    sys.exit(main())
