"""Timeframe resampling for the stage-analysis backtester.

Converts daily OHLCV bar dicts into weekly bars grouped by ISO week so the
Weinstein stage logic can run on weekly charts. Bars are plain dicts with
``time``, ``open``, ``high``, ``low``, ``close`` and ``volume`` keys, which
keeps the resampler independent of pandas and testable offline.
"""

from __future__ import annotations

from typing import Dict, List, Tuple

Bar = Dict[str, object]


def _iso_week_key(time) -> Tuple[int, int]:
    """Return the (ISO year, ISO week) pair for a bar timestamp.

    Args:
        time: Bar timestamp (datetime or date).

    Returns:
        Tuple of ISO year and ISO week number, Monday-start.
    """
    iso = time.isocalendar()
    return int(iso[0]), int(iso[1])


def resample_daily_to_weekly(bars: List[dict]) -> List[dict]:
    """Aggregate daily OHLCV bars into weekly bars.

    Bars are grouped by ISO week (Monday-start). Each weekly bar opens at the
    first trading day's open, closes at the last trading day's close, spans the
    week's high/low and sums volume. The weekly ``time`` is the actual last
    trading day of the week, not a synthetic week-ending date, so holiday
    shortened weeks stay truthful.

    Args:
        bars: Daily bar dicts, oldest first, each with ``time`` (datetime),
            ``open``, ``high``, ``low``, ``close`` and ``volume``.

    Returns:
        Weekly bar dicts, oldest first, with the same keys as the input.
    """
    if not bars:
        return []

    groups: Dict[Tuple[int, int], List[Bar]] = {}
    for bar in bars:
        groups.setdefault(_iso_week_key(bar["time"]), []).append(bar)

    weekly: List[Bar] = []
    for key in sorted(groups):
        week = sorted(groups[key], key=lambda bar: bar["time"])
        weekly.append({
            "time": week[-1]["time"],
            "open": float(week[0]["open"]),
            "high": max(float(bar["high"]) for bar in week),
            "low": min(float(bar["low"]) for bar in week),
            "close": float(week[-1]["close"]),
            "volume": sum(float(bar["volume"]) for bar in week),
        })
    return weekly
