"""Unit tests for the universe scanner (synthetic bars, no network)."""

from __future__ import annotations

from datetime import date, timedelta

import pytest

from strategy import scanner
from strategy.scanner import ScanResult, rank_results, scan_symbol, scan_universe, summarise
from strategy.strategy import Signal, SignalType


class _StubStrategy:
    """Strategy stub returning one canned signal with fixed indicators."""

    def __init__(self, indicators):
        self.indicators = indicators
        self.calls = []

    def evaluate_series(self, product_id, bars, index_bars=None, track_position=True):
        self.calls.append({
            "product_id": product_id,
            "bars": len(bars),
            "index_bars": index_bars,
            "track_position": track_position,
        })
        return [Signal(
            product_id=product_id,
            type=SignalType.HOLD,
            price=float(bars[-1]["close"]),
            timestamp="",
            reasons=[],
            indicators=dict(self.indicators),
        )]


def _weekly_bars(count=60, start=100.0, step=0.5):
    """Build synthetic weekly bars with a steady uptrend."""
    bars = []
    for i in range(count):
        close = start + step * i
        bars.append({
            "time": date(2024, 1, 5) + timedelta(weeks=i),
            "open": close,
            "high": close * 1.02,
            "low": close * 0.98,
            "close": close,
            "volume": 1000.0,
        })
    return bars


def test_scan_symbol_populates_indicators_and_price_readout(monkeypatch):
    """Stage, MA, RS, price, change and the 52-week range come from the bars."""
    bars = _weekly_bars()
    index_bars = _weekly_bars(count=60, start=4000.0, step=5.0)
    strategy = _StubStrategy({
        "stage": "STAGE_2",
        "ma": 125.0,
        "ma_slope": 0.004,
        "mansfield_rs": 12.5,
    })
    monkeypatch.setattr(scanner, "fetch_weekly_ohlcv",
                        lambda symbol, start, cache_dir="data_cache": bars)

    result = scan_symbol("AAPL", index_bars, strategy=strategy)

    assert result.symbol == "AAPL"
    assert result.stage == "STAGE_2"
    assert result.ma30w == pytest.approx(125.0)
    assert result.ma_slope == pytest.approx(0.004)
    assert result.mansfield_rs == pytest.approx(12.5)
    assert result.price == pytest.approx(129.5)
    assert result.change_pct == pytest.approx((129.5 - 129.0) / 129.0 * 100.0)
    assert result.week52_high == pytest.approx(129.5 * 1.02)
    assert result.week52_low == pytest.approx(104.0 * 0.98)
    assert result.error is None
    assert strategy.calls == [{"product_id": "AAPL", "bars": 60, "index_bars": index_bars,
                               "track_position": False}]


def test_scan_symbol_returns_error_instead_of_raising(monkeypatch):
    """A fetch failure is captured in the result, never raised."""
    def _fail(symbol, start, cache_dir="data_cache"):
        raise RuntimeError("network down")

    monkeypatch.setattr(scanner, "fetch_weekly_ohlcv", _fail)

    result = scan_symbol("AAPL", None)

    assert result.symbol == "AAPL"
    assert result.error == "RuntimeError: network down"
    assert result.stage is None
    assert result.price is None
    assert result.mansfield_rs is None


def test_scan_symbol_reports_empty_history(monkeypatch):
    """An empty weekly series is reported as an error rather than a blank row."""
    monkeypatch.setattr(scanner, "fetch_weekly_ohlcv",
                        lambda symbol, start, cache_dir="data_cache": [])

    result = scan_symbol("AAPL", None)

    assert result.error == "no weekly bars returned"
    assert result.stage is None


def test_rank_results_orders_by_stage_then_mansfield_rs():
    """Stage 2 leads, then 1, 3, 4; within a stage the strongest RS leads."""
    results = [
        ScanResult(symbol="S4", stage="STAGE_4", mansfield_rs=50.0),
        ScanResult(symbol="S3", stage="STAGE_3", mansfield_rs=40.0),
        ScanResult(symbol="S1B", stage="STAGE_1", mansfield_rs=5.0),
        ScanResult(symbol="S2B", stage="STAGE_2", mansfield_rs=10.0),
        ScanResult(symbol="S2A", stage="STAGE_2", mansfield_rs=25.0),
        ScanResult(symbol="S2N", stage="STAGE_2", mansfield_rs=None),
        ScanResult(symbol="S1A", stage="STAGE_1", mansfield_rs=15.0),
        ScanResult(symbol="BAD", stage="STAGE_2", mansfield_rs=99.0, error="boom"),
    ]

    ranked = rank_results(results)

    assert [result.symbol for result in ranked] == [
        "S2A", "S2B", "S2N", "S1A", "S1B", "S3", "S4",
    ]


def test_rank_results_breaks_ties_by_symbol():
    """Equal stage and RS fall back to the ticker so the order is stable."""
    results = [
        ScanResult(symbol="ZZZ", stage="STAGE_2", mansfield_rs=1.0),
        ScanResult(symbol="AAA", stage="STAGE_2", mansfield_rs=1.0),
    ]

    assert [result.symbol for result in rank_results(results)] == ["AAA", "ZZZ"]


def test_summarise_counts_stages_and_errors():
    """The summary counts every stage bucket plus the errored rows."""
    results = [
        ScanResult(symbol="A", stage="STAGE_2", mansfield_rs=3.0),
        ScanResult(symbol="B", stage="STAGE_2", mansfield_rs=1.0),
        ScanResult(symbol="C", stage="STAGE_1", mansfield_rs=0.5),
        ScanResult(symbol="D", stage="STAGE_4", mansfield_rs=-2.0),
        ScanResult(symbol="E", error="RuntimeError: boom"),
    ]

    summary = summarise(results)

    assert summary["scanned"] == 5
    assert summary["errored"] == 1
    assert summary["stage_counts"] == {
        "STAGE_1": 1, "STAGE_2": 2, "STAGE_3": 0, "STAGE_4": 1,
    }
    assert [row["symbol"] for row in summary["top"]] == ["A", "B", "C", "D"]


def test_scan_universe_filters_limits_and_reports_progress(monkeypatch):
    """Exchange filtering and the limit apply before the scan, progress fires."""
    monkeypatch.setattr(scanner, "fetch_weekly_ohlcv",
                        lambda symbol, start, cache_dir="data_cache": [])
    monkeypatch.setattr(
        scanner, "scan_symbol",
        lambda symbol, index_weekly, strategy=None, start="2010-01-01",
        cache_dir="data_cache", cached_only=False: ScanResult(symbol=symbol, stage="STAGE_2"),
    )

    universe = [
        {"symbol": "AAPL", "name": "Apple", "exchange": "NASDAQ"},
        {"symbol": "MSFT", "name": "Microsoft", "exchange": "NASDAQ"},
        {"symbol": "IBM", "name": "IBM", "exchange": "NYSE"},
        {"symbol": "BHP.AX", "name": "BHP", "exchange": "ASX"},
    ]
    seen = []

    results = scan_universe(
        universe, exchanges=["NASDAQ"], limit=1, max_workers=2,
        progress=lambda done, total, symbol: seen.append((done, total, symbol)),
    )

    assert [result.symbol for result in results] == ["AAPL"]
    assert results[0].name == "Apple"
    assert results[0].exchange == "NASDAQ"
    assert seen == [(1, 1, "AAPL")]


def _signal(signal_type, bar):
    """Build a signal stamped with a bar's date."""
    return Signal(product_id="X", type=signal_type, price=1.0,
                  timestamp=bar["time"].isoformat(), reasons=["why"],
                  indicators={"stop": 90.0, "volume_multiple": 2.5})


def test_latest_signal_fields_reports_a_current_buy():
    """A BUY on the latest week carries its stop, volume and reasons."""
    bars = _weekly_bars()

    fields = scanner.latest_signal_fields([_signal(SignalType.BUY, bars[-1])], bars, bars)

    assert fields == {"signal": "BUY", "signal_reasons": ["why"], "volume_multiple": 2.5,
                      "stop": 90.0, "week_ending": bars[-1]["time"].isoformat()}


def test_latest_signal_fields_ignores_out_of_date_buys():
    """An old signal, or a stock that stopped trading, is never a current BUY."""
    bars = _weekly_bars()

    old = scanner.latest_signal_fields([_signal(SignalType.BUY, bars[-2])], bars, bars)
    halted = scanner.latest_signal_fields(
        [_signal(SignalType.BUY, bars[-2])], bars[:-1], bars)

    assert old["signal"] is None
    assert halted["signal"] is None


def test_rank_results_puts_buys_first():
    """A current BUY outranks a stronger Stage 2 stock without one."""
    ranked = rank_results([
        ScanResult(symbol="EXT", stage="STAGE_2", mansfield_rs=90.0, signal="HOLD"),
        ScanResult(symbol="BUY", stage="STAGE_2", mansfield_rs=5.0, signal="BUY"),
    ])

    assert [result.symbol for result in ranked] == ["BUY", "EXT"]
