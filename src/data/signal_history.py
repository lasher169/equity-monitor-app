"""Keep one dated record of what the market scan said each week.

The scan overwrites its own results, so without this there is no way to look
back and check how earlier signals turned out.
"""

from __future__ import annotations

import csv
import os
from datetime import date, timedelta
from pathlib import Path
from typing import Dict, List, Optional

HISTORY_DIR = Path("data_cache") / "signal_history"
FIELDS = ("symbol", "name", "exchange", "sector", "industry", "stage", "signal", "price", "stop",
          "volume_multiple", "mansfield_rs", "ma_slope", "turnover",
          "week_ending", "market_stage", "reasons")

#: Share of companies that must have a verdict for the week to be recorded.
#: Below this the week's prices are still downloading.
MIN_COVERAGE = 0.9


def _friday(day: str) -> date:
    """Friday of the week a bar belongs to; holidays can end a week early."""
    parsed = date.fromisoformat(day)
    return parsed + timedelta(days=4 - parsed.weekday())


def _judged(rows: List[dict], friday: date) -> int:
    """Count rows with a verdict for the given week."""
    return sum(1 for row in rows if row.get("signal") and row.get("week_ending")
               and _friday(row["week_ending"]) == friday)


def save_week(rows: List[dict], market_stages: Dict[str, Optional[str]],
              directory: Path = HISTORY_DIR) -> Optional[Path]:
    """Record a scan as that week's file, unless it is partial or no better.

    The first complete scan of a week stands: it is replaced only by one that
    judged more companies.

    Args:
        rows: Scan results as dicts.
        market_stages: Index stage for "US" and "AU".
        directory: Where the weekly files are kept.

    Returns:
        Path of the file written, or None when nothing was written.
    """
    weeks = [_friday(row["week_ending"]) for row in rows if row.get("week_ending")]
    if not weeks:
        return None
    friday = max(weeks)
    judged = _judged(rows, friday)
    if judged < MIN_COVERAGE * len(rows):
        return None

    path = directory / f"{friday.isoformat()}.csv"
    if path.exists():
        with open(path, newline="", encoding="utf-8") as handle:
            if _judged(list(csv.DictReader(handle)), friday) >= judged:
                return None

    directory.mkdir(parents=True, exist_ok=True)
    partial = path.with_suffix(".tmp")
    with open(partial, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            market = "AU" if row["symbol"].endswith(".AX") else "US"
            writer.writerow({**row, "market_stage": market_stages.get(market),
                             "reasons": "; ".join(row.get("signal_reasons") or [])})
    os.replace(partial, path)
    return path
