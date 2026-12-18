"""Industry of each company, for display and filtering only.

ASX companies come with their GICS industry group in the ASX's own list. The
NASDAQ and NYSE lists have no industry, so US companies are looked up on Yahoo
one at a time, slowly, and remembered: a company's industry rarely changes, so
it is checked again only every few months.

The trading rules do not use industries.
"""

from __future__ import annotations

import json
import os
import threading
import time
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

try:
    from logger import get_logger
    from data import equity_data
except ImportError:  # pragma: no cover - used when imported from the repo root
    from src.logger import get_logger
    from src.data import equity_data

logger = get_logger("industries")

INDUSTRIES_FILE = "industries.json"
#: ASX entries that are not an industry.
ASX_NOT_INDUSTRIES = {"", "NOT APPLIC", "CLASS PEND"}
#: Seconds between Yahoo lookups.
LOOKUP_GAP = 1.0
#: Days before a known industry is checked again.
REFRESH_DAYS = 90
#: Days before a company Yahoo had no industry for is tried again.
RETRY_DAYS = 7
#: Failed lookups in a row that mean Yahoo is refusing; the rest wait a week.
MAX_FAILURES_IN_ROW = 5
#: Longest a run may take, so a slow Yahoo cannot hold up the next update.
MAX_RUN_SECONDS = 4 * 3600
#: Lookups between saves, so an interrupted run keeps its progress.
SAVE_EVERY = 50

_lock = threading.Lock()

Industry = Tuple[Optional[str], Optional[str]]


def asx_industry(group: Optional[str]) -> Optional[str]:
    """The ASX's GICS industry group, or None when it is not one."""
    group = " ".join((group or "").split())
    return None if group.upper() in ASX_NOT_INDUSTRIES else group


def _path(cache_dir: str) -> Path:
    return Path(cache_dir) / INDUSTRIES_FILE


def load(cache_dir: str) -> Dict[str, dict]:
    """Saved US lookups: {symbol: {"sector", "industry", "checked"}}."""
    try:
        saved = json.loads(_path(cache_dir).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return saved if isinstance(saved, dict) else {}


def _save(saved: Dict[str, dict], cache_dir: str) -> None:
    path = _path(cache_dir)
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_suffix(".tmp")
    partial.write_text(json.dumps(saved), encoding="utf-8")
    os.replace(partial, path)


def industry_map(companies: List[dict], cache_dir: str) -> Dict[str, Industry]:
    """(sector, industry) for every company whose industry is known.

    ASX companies use their GICS industry group for both. US companies use
    Yahoo's sector and industry.
    """
    saved = load(cache_dir)
    known: Dict[str, Industry] = {}
    for row in companies:
        symbol = row["symbol"]
        if row.get("exchange") == "ASX":
            group = asx_industry(row.get("industry"))
            if group:
                known[symbol] = (group, group)
        elif saved.get(symbol, {}).get("sector") or saved.get(symbol, {}).get("industry"):
            known[symbol] = (saved[symbol].get("sector"), saved[symbol].get("industry"))
    return known


def _yahoo(symbol: str) -> Industry:
    """Sector and industry from Yahoo's company profile."""
    import yfinance as yf

    with equity_data.DOWNLOAD_LOCK:
        info = yf.Ticker(symbol).info or {}
    return info.get("sector") or None, info.get("industry") or None


def _due(record: Optional[dict], now: float) -> bool:
    if not record:
        return True
    age = now - (record.get("checked") or 0)
    if record.get("sector") or record.get("industry"):
        return age >= REFRESH_DAYS * 86400
    return age >= RETRY_DAYS * 86400


def update_us(symbols: List[str], cache_dir: str,
              fetch: Callable[[str], Industry] = _yahoo,
              sleep: Callable[[float], None] = time.sleep,
              clock: Callable[[], float] = time.time) -> int:
    """Look up US companies whose industry is unknown or old.

    Companies never looked up go first. The run stops early when Yahoo refuses
    several lookups in a row or the time limit is reached; the rest are looked
    up at the next update.

    Returns:
        Number of companies looked up.
    """
    started = clock()
    with _lock:
        saved = load(cache_dir)
    due = [symbol for symbol in symbols if _due(saved.get(symbol), started)]
    due.sort(key=lambda symbol: symbol in saved)  # never looked up first
    if not due:
        return 0
    logger.info("Looking up the industry of %d US companies", len(due))
    found: Dict[str, dict] = {}
    failures = 0

    def flush() -> None:
        with _lock:
            current = load(cache_dir)
            current.update(found)
            _save(current, cache_dir)

    for count, symbol in enumerate(due):
        if count:
            sleep(LOOKUP_GAP)
        if clock() - started > MAX_RUN_SECONDS:
            logger.info("Industry lookups paused for time; %d left for the next update",
                        len(due) - count)
            break
        try:
            sector, industry = fetch(symbol)
        except Exception as exc:
            failures += 1
            if failures >= MAX_FAILURES_IN_ROW:
                logger.warning("Yahoo is refusing industry lookups (%s); "
                               "%d left for the next update", type(exc).__name__,
                               len(due) - count - 1)
                break
            continue
        failures = 0
        found[symbol] = {"sector": sector, "industry": industry, "checked": clock()}
        if len(found) % SAVE_EVERY == 0:
            flush()
    if found:
        flush()
    logger.info("Looked up the industry of %d US companies", len(found))
    return len(found)
