"""Keep the daily price cache up to date for every listed company.

Yahoo is asked for many tickers per request, because one request per ticker is
slow and is refused sooner. Symbols already cached since the last weekly close
are skipped, so an interrupted run simply carries on.
"""

from __future__ import annotations

import json
import os
import time
from typing import Callable, Dict, List, Optional

from data import equity_data as ed
from data.universe import fetch_asx_listed, get_universe, is_common_stock
from logger import get_logger

logger = get_logger("bulk")

START = "2010-01-01"
BATCH = 50
MAX_TRIES = 5
UNAVAILABLE_FILE = "universe_unavailable.json"
#: Symbols Yahoo has no data for are tried again after this many days.
UNAVAILABLE_DAYS = 7


def get_companies(exchanges: Optional[List[str]] = None,
                  cache_dir: str = ed.DEFAULT_CACHE_DIR) -> List[dict]:
    """Return every company's ordinary shares on the requested exchanges.

    Args:
        exchanges: Names among NASDAQ, NYSE and ASX; None or empty means all.
        cache_dir: Directory holding the cached listings.

    Returns:
        Rows of {"symbol", "name", "exchange"}, with ETFs, warrants and other
        non-company listings removed.
    """
    wanted = {name.strip().upper() for name in exchanges or [] if name.strip()}
    wanted = wanted or {"NASDAQ", "NYSE", "ASX"}
    us = sorted(wanted & {"NASDAQ", "NYSE"}, key=("NASDAQ", "NYSE").index)
    rows = get_universe(us, cache_dir) if us else []
    if "ASX" in wanted:
        rows = rows + fetch_asx_listed(cache_dir)
    return [row for row in rows if is_common_stock(row)]


def is_current(symbol: str, cache_dir: str = ed.DEFAULT_CACHE_DIR) -> bool:
    """Report whether a cache file was written after the last weekly close."""
    path = ed._cache_path(symbol, START, None, cache_dir)
    return os.path.exists(path) and not ed._missed_weekly_close(symbol, path)


def _download_batch(symbols: List[str], cache_dir: str) -> List[str]:
    """Download one batch, cache what arrived and return what did not."""
    import yfinance as yf

    with ed.DOWNLOAD_LOCK:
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


def _read_unavailable(path: str) -> Dict[str, float]:
    """Return symbols Yahoo had no data for, with the time of the last check."""
    try:
        with open(path, encoding="utf-8") as handle:
            stored = json.load(handle)
        if isinstance(stored, list):  # written by earlier versions
            stored = dict.fromkeys(stored, os.path.getmtime(path))
    except (OSError, ValueError):
        return {}
    return stored


def update_cache(symbols: List[str], cache_dir: str = ed.DEFAULT_CACHE_DIR,
                 progress: Optional[Callable[[int, int], None]] = None,
                 sleep: Callable[[float], None] = time.sleep) -> int:
    """Download every symbol whose cache predates the last weekly close.

    Args:
        symbols: Tickers to keep current.
        cache_dir: Directory for the CSV cache.
        progress: Optional callable(done, total) invoked per batch.
        sleep: Replaced in tests.

    Returns:
        Number of symbols downloaded.
    """
    path = os.path.join(cache_dir, UNAVAILABLE_FILE)
    unavailable = _read_unavailable(path)
    cutoff = time.time() - UNAVAILABLE_DAYS * 86400
    stale = [symbol for symbol in symbols
             if unavailable.get(symbol, 0) <= cutoff and not is_current(symbol, cache_dir)]
    # Symbols that had no data before go last and are not waited for.
    todo = [symbol for symbol in stale if symbol not in unavailable]
    fresh = len(todo)
    todo += [symbol for symbol in stale if symbol in unavailable]
    downloaded = 0
    for at in range(0, len(todo), BATCH):
        batch = todo[at:at + BATCH]
        size, pause = len(batch), 30
        known_dead = at + size > fresh
        for attempt in range(MAX_TRIES):
            try:
                batch = _download_batch(batch, cache_dir)
            except Exception as exc:
                logger.warning("Batch download failed: %s", exc)
            # A few gaps are delisted or brand new symbols; many mean throttling.
            if len(batch) <= size * 0.5 or known_dead or attempt == MAX_TRIES - 1:
                break
            logger.info("%d of %d missing, waiting %ds", len(batch), size, pause)
            sleep(pause)
            pause *= 2
        downloaded += size - len(batch)
        if len(batch) == size == BATCH and not known_dead:
            # Nothing at all arrived: an outage, not fifty dead companies.
            logger.warning("Yahoo is not responding; stopping until the next refresh")
            break
        for symbol in todo[at:at + BATCH]:
            unavailable.pop(symbol, None)
        unavailable.update(dict.fromkeys(batch, time.time()))
        with open(path, "w", encoding="utf-8") as handle:
            json.dump(unavailable, handle)
        if progress is not None:
            progress(min(at + BATCH, len(todo)), len(todo))
        sleep(1)
    return downloaded
