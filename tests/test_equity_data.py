"""Unit tests for completed-week filtering and cache freshness."""

import os
import sys
from datetime import datetime, timedelta
from types import SimpleNamespace
from zoneinfo import ZoneInfo

import pytest

from data import equity_data

NEW_YORK = ZoneInfo("America/New_York")
SYDNEY = ZoneInfo("Australia/Sydney")
START = "2026-11-02"


@pytest.fixture
def downloads(monkeypatch):
    """Replace yfinance with a stub that records calls and returns no data."""
    calls = []
    stub = SimpleNamespace(download=lambda symbol, **kwargs: calls.append(symbol))
    monkeypatch.setitem(sys.modules, "yfinance", stub)
    return calls


def _freeze_now(monkeypatch, now):
    """Pin the exchange-local current time; file times still convert normally."""
    real = equity_data._exchange_time
    monkeypatch.setattr(
        equity_data, "_exchange_time",
        lambda symbol, epoch=None: now if epoch is None else real(symbol, epoch),
    )


def _cache(tmp_path, symbol, last, fetched, end=None):
    """Write a weekday cache ending at ``last`` as if fetched at ``fetched``."""
    bars = []
    day = datetime.fromisoformat(START)
    while day <= last:
        if day.weekday() < 5:
            bars.append({"time": day, "open": 1.0, "high": 1.0, "low": 1.0,
                         "close": 1.0, "volume": 1.0})
        day += timedelta(days=1)
    path = equity_data._cache_path(symbol, START, end, str(tmp_path))
    equity_data._write_cached_bars(path, bars)
    os.utime(path, (fetched.timestamp(), fetched.timestamp()))


@pytest.mark.parametrize("symbol, last, fetched, end, expected", [
    # Monday-only week is in progress.
    ("AAA", datetime(2026, 12, 14), datetime(2026, 12, 14, 20, tzinfo=NEW_YORK),
     None, datetime(2026, 12, 11)),
    # Fetched mid-Friday: still partial, even when read later.
    ("AAA", datetime(2026, 12, 11), datetime(2026, 12, 11, 12, tzinfo=NEW_YORK),
     None, datetime(2026, 12, 4)),
    # Fetched after Friday's close in each exchange's own timezone.
    ("AAA", datetime(2026, 12, 11), datetime(2026, 12, 11, 19, tzinfo=NEW_YORK),
     None, datetime(2026, 12, 11)),
    ("AAA.AX", datetime(2026, 12, 11), datetime(2026, 12, 11, 19, tzinfo=SYDNEY),
     None, datetime(2026, 12, 11)),
    # A holiday week ending Thursday is complete once Friday has passed.
    ("AAA", datetime(2026, 12, 10), datetime(2026, 12, 12, 9, tzinfo=NEW_YORK),
     None, datetime(2026, 12, 10)),
    # An explicit mid-week end date truncates its last week.
    ("AAA", datetime(2026, 12, 9), datetime(2026, 12, 16, 9, tzinfo=NEW_YORK),
     "2026-12-10", datetime(2026, 12, 4)),
])
def test_only_completed_weeks_are_returned(tmp_path, monkeypatch, downloads,
                                           symbol, last, fetched, end, expected):
    """The newest weekly bar is the last one complete when data was fetched."""
    _freeze_now(monkeypatch, datetime(2026, 12, 15, 12))
    _cache(tmp_path, symbol, last, fetched, end)

    weekly = equity_data.fetch_weekly_ohlcv(symbol, START, end, str(tmp_path))

    assert weekly[-1]["time"] == expected


def test_cache_from_before_weekly_close_is_refetched(tmp_path, monkeypatch, downloads):
    """A recent cache is refetched once a weekly close has passed since."""
    monkeypatch.setattr(equity_data, "_cache_is_stale", lambda bars: False)
    _freeze_now(monkeypatch, datetime(2026, 12, 12, 10))

    _cache(tmp_path, "OLD", datetime(2026, 12, 11),
           datetime(2026, 12, 11, 12, tzinfo=NEW_YORK))
    equity_data.fetch_daily_ohlcv("OLD", START, None, str(tmp_path))
    _cache(tmp_path, "NEW", datetime(2026, 12, 11),
           datetime(2026, 12, 11, 19, tzinfo=NEW_YORK))
    equity_data.fetch_daily_ohlcv("NEW", START, None, str(tmp_path))

    assert downloads == ["OLD"]
