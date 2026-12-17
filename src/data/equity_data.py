"""Daily OHLCV data layer for US and Australian equities.

Fetches daily bars from Yahoo Finance through yfinance and caches them as CSV
so backtests can be re-run without hitting the network. yfinance (and pandas,
which it brings along) is imported lazily inside the fetch call, so the
resampling helpers and the cache-loading path stay importable and testable
offline.
"""

from __future__ import annotations

import csv
import math
import os
import threading
from datetime import date, datetime, timedelta
from typing import Any, List, Optional
from zoneinfo import ZoneInfo

try:
    from strategy.timeframes import resample_daily_to_weekly
except ImportError:  # pragma: no cover - used when imported from the repo root
    from src.strategy.timeframes import resample_daily_to_weekly

US_INDEX_SYMBOL = "^GSPC"
AU_INDEX_SYMBOL = "^AXJO"

DEFAULT_CACHE_DIR = "data_cache"

# Cached CSVs for "latest" ranges are revalidated against the last bar date so
# a long-running dashboard cannot freeze on stale prices. Historical ranges
# (explicit end date) are immutable and always reused as-is.
CACHE_STALENESS_NOTE = "latest-range caches are refetched when the last bar is stale"
CACHE_MAX_AGE_DAYS = int(os.getenv("CACHE_MAX_AGE_DAYS", "4"))

# yfinance shares global state between calls: overlapping downloads return the
# same frame for different tickers (seen with 1.2.0). Every download holds this.
DOWNLOAD_LOCK = threading.Lock()

BAR_FIELDS = ("time", "open", "high", "low", "close", "volume")


def _sanitize_symbol(symbol: str) -> str:
    """Convert a ticker into a filesystem-safe cache name fragment.

    Args:
        symbol: Raw ticker such as "AAPL", "BHP.AX" or "^GSPC".

    Returns:
        Symbol with every non-alphanumeric character replaced by "_".
    """
    return "".join(char if char.isalnum() else "_" for char in symbol)


def _cache_path(symbol: str, start: str, end: Optional[str], cache_dir: str) -> str:
    """Build the CSV cache path for a symbol and date range.

    Args:
        symbol: Raw ticker.
        start: Inclusive start date string.
        end: Exclusive end date string, or None for "latest".
        cache_dir: Directory holding the cache files.

    Returns:
        Absolute or relative path to the cache CSV.
    """
    filename = f"{_sanitize_symbol(symbol)}_{start}_{end or 'latest'}.csv"
    return os.path.join(cache_dir, filename)


def _to_float(value: Any) -> Optional[float]:
    """Coerce a value to float, returning None when it is missing or NaN.

    Args:
        value: Raw cell value from a DataFrame or CSV row.

    Returns:
        Float value, or None if the value is None, non-numeric or NaN.
    """
    if value is None:
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if math.isnan(number):
        return None
    return number


def _bar_time(value: Any) -> datetime:
    """Normalise a bar index value to a naive datetime at midnight.

    Args:
        value: Timestamp-like index value (pandas Timestamp, datetime or date).

    Returns:
        Naive datetime carrying only the calendar date.
    """
    if hasattr(value, "to_pydatetime"):
        value = value.to_pydatetime()
    if isinstance(value, datetime):
        return datetime(value.year, value.month, value.day)
    if isinstance(value, date):
        return datetime(value.year, value.month, value.day)
    return datetime.fromisoformat(str(value)[:10])


def _flatten_columns(frame: Any) -> Any:
    """Flatten yfinance multi-index columns down to price field names.

    yfinance returns a (price, ticker) or (ticker, price) MultiIndex depending
    on version and ``group_by``; both collapse to plain field names here.

    Args:
        frame: Raw DataFrame from yfinance.

    Returns:
        DataFrame whose columns are plain price field names when a price level
        could be identified, otherwise the frame unchanged.
    """
    columns = frame.columns
    if getattr(columns, "nlevels", 1) == 1:
        return frame
    wanted = {"open", "high", "low", "close", "volume"}
    for level in range(columns.nlevels):
        names = [str(name) for name in columns.get_level_values(level)]
        if wanted.issubset({name.lower() for name in names}):
            flattened = frame.copy()
            flattened.columns = names
            return flattened
    return frame


def _frame_to_bars(frame: Any) -> List[dict]:
    """Convert a yfinance OHLCV DataFrame into bar dicts.

    Args:
        frame: Daily OHLCV DataFrame indexed by date.

    Returns:
        Bar dicts oldest first; rows with a missing close are dropped.
    """
    if frame is None or len(frame) == 0:
        return []

    frame = _flatten_columns(frame)
    lookup = {str(column).lower(): column for column in frame.columns}
    if not {"open", "high", "low", "close", "volume"}.issubset(lookup):
        return []

    bars: List[dict] = []
    for index, row in frame.iterrows():
        close = _to_float(row[lookup["close"]])
        if close is None:
            continue
        bars.append({
            "time": _bar_time(index),
            "open": _to_float(row[lookup["open"]]) or 0.0,
            "high": _to_float(row[lookup["high"]]) or 0.0,
            "low": _to_float(row[lookup["low"]]) or 0.0,
            "close": close,
            "volume": _to_float(row[lookup["volume"]]) or 0.0,
        })
    return bars


def _load_cached_bars(path: str) -> List[dict]:
    """Load bar dicts from a cache CSV.

    Args:
        path: Path to a CSV previously written by ``_write_cached_bars``.

    Returns:
        Bar dicts oldest first, or an empty list if the file has no usable rows.
    """
    bars: List[dict] = []
    with open(path, newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            close = _to_float(row.get("close"))
            if close is None:
                continue
            bars.append({
                "time": datetime.fromisoformat(row["time"]),
                "open": _to_float(row.get("open")) or 0.0,
                "high": _to_float(row.get("high")) or 0.0,
                "low": _to_float(row.get("low")) or 0.0,
                "close": close,
                "volume": _to_float(row.get("volume")) or 0.0,
            })
    return bars


def _write_cached_bars(path: str, bars: List[dict]) -> None:
    """Write bar dicts to a cache CSV, creating the cache directory if needed.

    Args:
        path: Destination CSV path.
        bars: Bar dicts to persist.
    """
    directory = os.path.dirname(path)
    if directory:
        os.makedirs(directory, exist_ok=True)
    # Written aside then swapped in, so a concurrent reader never sees half a file.
    partial = f"{path}.{os.getpid()}.{threading.get_ident()}.tmp"
    with open(partial, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(BAR_FIELDS))
        writer.writeheader()
        for bar in bars:
            writer.writerow({
                "time": bar["time"].isoformat(),
                "open": bar["open"],
                "high": bar["high"],
                "low": bar["low"],
                "close": bar["close"],
                "volume": bar["volume"],
            })
    os.replace(partial, path)


def _cache_is_stale(bars: List[dict], max_age_days: int = None) -> bool:
    """Report whether a cached "latest" series has stopped advancing.

    Args:
        bars: Cached bar dicts, oldest first.
        max_age_days: Maximum tolerated age of the last bar in days; defaults
            to ``CACHE_MAX_AGE_DAYS``.

    Returns:
        True when the series is empty or its last bar is older than the limit.
    """
    if not bars:
        return True
    limit = CACHE_MAX_AGE_DAYS if max_age_days is None else max_age_days
    last_bar = bars[-1].get("time")
    if not isinstance(last_bar, datetime):
        return True
    return (datetime.utcnow() - last_bar).days > limit


def _exchange_time(symbol: str, epoch: Optional[float] = None) -> datetime:
    """Exchange-local naive time for an epoch (default: now)."""
    au = symbol.endswith(".AX") or symbol == AU_INDEX_SYMBOL
    zone = ZoneInfo("Australia/Sydney" if au else "America/New_York")
    moment = datetime.now(zone) if epoch is None else datetime.fromtimestamp(epoch, zone)
    return moment.replace(tzinfo=None)


def _week_settled(day: datetime) -> datetime:
    """Friday 17:00 of the bar's week, an hour after both markets close."""
    return day + timedelta(days=4 - day.weekday(), hours=17)


def _missed_weekly_close(symbol: str, path: str) -> bool:
    """Report whether a cache file was written before the last weekly close."""
    now = _exchange_time(symbol)
    settled = _week_settled(datetime(now.year, now.month, now.day))
    if settled > now:
        settled -= timedelta(days=7)
    return _exchange_time(symbol, os.path.getmtime(path)) < settled


def fetch_daily_ohlcv(symbol: str, start: str, end: Optional[str] = None,
                      cache_dir: str = DEFAULT_CACHE_DIR) -> List[dict]:
    """Fetch daily OHLCV bars for a symbol, using the CSV cache when present.

    Args:
        symbol: Ticker passed straight to yfinance, e.g. "AAPL", "BHP.AX",
            "^GSPC" or "^AXJO".
        start: Inclusive start date, e.g. "2010-01-01".
        end: Exclusive end date, or None to fetch up to the latest session.
        cache_dir: Directory for the CSV cache (created on first write).

    Returns:
        Bar dicts oldest first, each with naive midnight ``time`` and float
        ``open``, ``high``, ``low``, ``close`` and ``volume``.
    """
    path = _cache_path(symbol, start, end, cache_dir)
    cached: List[dict] = []
    if os.path.exists(path):
        cached = _load_cached_bars(path)
        if cached and (end is not None
                       or not (_missed_weekly_close(symbol, path)
                               or _cache_is_stale(cached))):
            return cached

    import yfinance as yf

    with DOWNLOAD_LOCK:
        frame = yf.download(
            symbol,
            start=start,
            end=end,
            interval="1d",
            auto_adjust=True,
            actions=False,
            progress=False,
        )
    bars = _frame_to_bars(frame)
    if bars:
        _write_cached_bars(path, bars)
        return bars
    return cached


def fetch_weekly_ohlcv(symbol: str, start: str, end: Optional[str] = None,
                       cache_dir: str = DEFAULT_CACHE_DIR) -> List[dict]:
    """Fetch daily bars for a symbol and resample them to weekly bars.

    Args:
        symbol: Ticker passed straight to yfinance.
        start: Inclusive start date, e.g. "2010-01-01".
        end: Exclusive end date, or None to fetch up to the latest session.
        cache_dir: Directory for the CSV cache.

    Returns:
        Completed weekly bar dicts oldest first, keyed the same way as daily
        bars. A week still in progress when the data was fetched is dropped.
    """
    daily = fetch_daily_ohlcv(symbol, start, end, cache_dir)
    return _completed_weeks(symbol, daily, start, end, cache_dir)


def load_daily_ohlcv(symbol: str, start: str,
                     cache_dir: str = DEFAULT_CACHE_DIR) -> List[dict]:
    """Read cached daily bars without ever downloading; empty when not cached."""
    path = _cache_path(symbol, start, None, cache_dir)
    return _load_cached_bars(path) if os.path.exists(path) else []


def load_weekly_ohlcv(symbol: str, start: str,
                      cache_dir: str = DEFAULT_CACHE_DIR) -> List[dict]:
    """Like ``fetch_weekly_ohlcv``, but only from the cache."""
    daily = load_daily_ohlcv(symbol, start, cache_dir)
    return _completed_weeks(symbol, daily, start, None, cache_dir)


def _completed_weeks(symbol: str, daily: List[dict], start: str,
                     end: Optional[str], cache_dir: str) -> List[dict]:
    """Resample daily bars to weeks, dropping any week still in progress."""
    weekly = resample_daily_to_weekly(daily)

    # Judge completeness by when the data was FETCHED, not by today's date: a
    # cache written mid-Friday is still partial when it is read on Saturday.
    path = _cache_path(symbol, start, end, cache_dir)
    fetched = os.path.getmtime(path) if os.path.exists(path) else None
    as_of = _exchange_time(symbol, fetched)
    if end is not None:
        as_of = min(as_of, datetime.fromisoformat(end))
    while weekly and _week_settled(weekly[-1]["time"]) > as_of:
        weekly.pop()
    return weekly
