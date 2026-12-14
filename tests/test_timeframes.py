"""Unit tests for daily-to-weekly OHLCV resampling."""

from datetime import datetime

from strategy.timeframes import resample_daily_to_weekly


def _bar(day: int, open_: float, high: float, low: float, close: float,
         volume: float) -> dict:
    """Build a synthetic daily bar dict for January 2026."""
    return {
        "time": datetime(2026, 1, day),
        "open": open_,
        "high": high,
        "low": low,
        "close": close,
        "volume": volume,
    }


def _ten_day_series() -> list:
    """Ten consecutive trading days spanning two ISO weeks (5-16 Jan 2026)."""
    return [
        _bar(5, 100.0, 105.0, 95.0, 102.0, 1000.0),
        _bar(6, 101.0, 106.0, 96.0, 103.0, 2000.0),
        _bar(7, 102.0, 107.0, 97.0, 104.0, 3000.0),
        _bar(8, 103.0, 108.0, 98.0, 105.0, 4000.0),
        _bar(9, 104.0, 109.0, 99.0, 106.0, 5000.0),
        _bar(12, 105.0, 110.0, 100.0, 107.0, 6000.0),
        _bar(13, 106.0, 111.0, 101.0, 108.0, 7000.0),
        _bar(14, 107.0, 112.0, 102.0, 109.0, 8000.0),
        _bar(15, 108.0, 113.0, 103.0, 110.0, 9000.0),
        _bar(16, 109.0, 114.0, 104.0, 111.0, 10000.0),
    ]


def test_two_iso_weeks_produce_two_weekly_bars():
    """Ten trading days over two ISO weeks collapse into two exact weekly bars."""
    weekly = resample_daily_to_weekly(_ten_day_series())

    assert len(weekly) == 2
    assert weekly[0] == {
        "time": datetime(2026, 1, 9),
        "open": 100.0,
        "high": 109.0,
        "low": 95.0,
        "close": 106.0,
        "volume": 15000.0,
    }
    assert weekly[1] == {
        "time": datetime(2026, 1, 16),
        "open": 105.0,
        "high": 114.0,
        "low": 100.0,
        "close": 111.0,
        "volume": 40000.0,
    }


def test_holiday_shortened_week_uses_last_trading_day():
    """A three-day week is stamped with its real last trading day, not a Friday."""
    weekly = resample_daily_to_weekly([
        _bar(5, 100.0, 105.0, 95.0, 102.0, 1000.0),
        _bar(6, 101.0, 106.0, 96.0, 103.0, 2000.0),
        _bar(7, 102.0, 107.0, 97.0, 104.0, 3000.0),
    ])

    assert len(weekly) == 1
    assert weekly[0] == {
        "time": datetime(2026, 1, 7),
        "open": 100.0,
        "high": 107.0,
        "low": 95.0,
        "close": 104.0,
        "volume": 6000.0,
    }


def test_empty_input_returns_empty_list():
    """No daily bars yields no weekly bars."""
    assert resample_daily_to_weekly([]) == []
