"""Unit tests for the bar-based backtester execution model.

Every fixture is synthetic: a stub strategy returns canned signals and the
bars are hand-built, so each assertion is an exact hand computation.
"""

from datetime import datetime

import pytest

from strategy.backtester import Backtester
from strategy.strategy import Signal, SignalType


class StubBarStrategy:
    """Strategy exposing the bar-based API and returning canned signals."""

    accepts_bars = True

    def __init__(self, signals):
        self.signals = signals
        self.calls = []

    def evaluate_series(self, product_id, bars, index_bars=None):
        """Record the call and return the canned signals."""
        self.calls.append((product_id, bars, index_bars))
        return self.signals


class StubLegacyStrategy:
    """Strategy exposing the legacy closes/volumes API and canned signals."""

    def __init__(self, signals):
        self.signals = signals
        self.calls = []

    def evaluate_series(self, product_id, prices, volumes, historical_avg_volume):
        """Record the call and return the canned signals."""
        self.calls.append((product_id, list(prices), list(volumes), historical_avg_volume))
        return self.signals


def _bar(day, open_, high, low, close, volume=1000.0):
    """Build a synthetic bar dict for January 2026."""
    return {
        "time": datetime(2026, 1, day),
        "open": open_,
        "high": high,
        "low": low,
        "close": close,
        "volume": volume,
    }


def _hold():
    """Build a HOLD signal."""
    return Signal(product_id="TEST", type=SignalType.HOLD, price=0.0, timestamp="")


def _signal(signal_type, price, size=10.0, stop=None, target=None):
    """Build a BUY/SELL signal carrying a fixed trade plan."""
    return Signal(
        product_id="TEST",
        type=signal_type,
        price=price,
        timestamp="",
        trade_plan={"position_size": size, "stop_loss": stop, "take_profit": target},
    )


def _signals(count, overrides):
    """Build a per-bar signal list with HOLD everywhere except the overrides."""
    signals = [_hold() for _ in range(count)]
    for index, signal in overrides.items():
        signals[index] = signal
    return signals


def test_buy_fills_at_next_bar_open():
    """A BUY on bar 0 fills at bar 1's open, not at bar 0's close."""
    bars = [
        _bar(5, 100.0, 101.0, 99.0, 100.5),
        _bar(6, 100.0, 101.0, 99.0, 100.0),
        _bar(7, 110.0, 112.0, 109.0, 111.0),
        _bar(8, 111.0, 112.0, 110.0, 111.0),
    ]
    signals = _signals(4, {
        0: _signal(SignalType.BUY, 100.5, stop=90.0),
        2: _signal(SignalType.SELL, 111.0),
    })
    backtester = Backtester(StubBarStrategy(signals), initial_equity=10000.0,
                            commission_pct=0.0, slippage_bps=0.0)

    result = backtester.run_bars("TEST", bars)

    assert len(result.trades) == 1
    trade = result.trades[0]
    assert trade["entry_index"] == 1
    assert trade["entry_price"] == pytest.approx(bars[1]["open"])
    assert trade["entry_price"] != pytest.approx(bars[0]["close"])
    assert trade["entry_time"] == bars[1]["time"].isoformat()
    assert trade["exit_index"] == 3
    assert trade["exit_price"] == pytest.approx(bars[3]["open"])
    assert trade["exit_reason"] == "signal"


def test_gap_through_stop_fills_at_open():
    """A bar opening below the stop fills at the open, not at the stop level."""
    bars = [
        _bar(5, 100.0, 101.0, 99.0, 100.0),
        _bar(6, 100.0, 101.0, 99.0, 100.0),
        _bar(7, 90.0, 91.0, 88.0, 89.0),
    ]
    signals = _signals(3, {0: _signal(SignalType.BUY, 100.0, stop=95.0)})
    backtester = Backtester(StubBarStrategy(signals), initial_equity=10000.0,
                            commission_pct=0.0, slippage_bps=0.0)

    result = backtester.run_bars("TEST", bars)

    assert len(result.trades) == 1
    trade = result.trades[0]
    assert trade["entry_price"] == pytest.approx(100.0)
    assert trade["exit_index"] == 2
    assert trade["exit_price"] == pytest.approx(90.0)
    assert trade["exit_reason"] == "stop"


def test_stop_wins_when_stop_and_target_both_hit():
    """A bar spanning both levels exits at the stop."""
    bars = [
        _bar(5, 100.0, 101.0, 99.0, 100.0),
        _bar(6, 100.0, 101.0, 99.0, 100.0),
        _bar(7, 100.0, 110.0, 90.0, 100.0),
    ]
    signals = _signals(3, {
        0: _signal(SignalType.BUY, 100.0, stop=95.0, target=105.0),
    })
    backtester = Backtester(StubBarStrategy(signals), initial_equity=10000.0,
                            commission_pct=0.0, slippage_bps=0.0)

    result = backtester.run_bars("TEST", bars)

    assert len(result.trades) == 1
    trade = result.trades[0]
    assert trade["exit_reason"] == "stop"
    assert trade["exit_price"] == pytest.approx(95.0)


def test_sell_while_flat_opens_no_short_when_disabled():
    """With short_enabled False a SELL signal on a flat book does nothing."""
    bars = [
        _bar(5, 100.0, 101.0, 99.0, 100.0),
        _bar(6, 100.0, 101.0, 99.0, 100.0),
        _bar(7, 95.0, 96.0, 94.0, 95.0),
    ]
    signals = _signals(3, {
        0: _signal(SignalType.SELL, 100.0, stop=110.0, target=90.0),
    })
    backtester = Backtester(StubBarStrategy(signals), initial_equity=10000.0,
                            commission_pct=0.0, slippage_bps=0.0,
                            short_enabled=False)

    result = backtester.run_bars("TEST", bars)

    assert result.total_trades == 0
    assert result.trades == []
    assert result.final_equity == pytest.approx(10000.0)


def test_commission_charged_on_both_sides():
    """A 1% per-side round trip costs entry and exit commission exactly."""
    bars = [
        _bar(5, 100.0, 101.0, 99.0, 100.0),
        _bar(6, 100.0, 101.0, 99.0, 100.0),
        _bar(7, 110.0, 111.0, 109.0, 110.0),
        _bar(8, 110.0, 111.0, 109.0, 110.0),
    ]
    signals = _signals(4, {
        0: _signal(SignalType.BUY, 100.0, size=10.0, stop=90.0),
        2: _signal(SignalType.SELL, 110.0),
    })
    backtester = Backtester(StubBarStrategy(signals), initial_equity=10000.0,
                            commission_pct=1.0, slippage_bps=0.0)

    result = backtester.run_bars("TEST", bars)

    # Entry: 10 units at 100 -> 1000 notional, 10.0 commission.
    # Exit: 10 units at 110 -> 1000.0 P&L, 11.0 commission.
    assert result.final_equity == pytest.approx(10000.0 - 10.0 + 100.0 - 11.0)
    assert result.total_return_pct == pytest.approx(0.79)


def test_benchmark_matches_buy_and_hold():
    """The benchmark is 100% long from the first open to the last close."""
    bars = [
        _bar(5, 100.0, 101.0, 99.0, 105.0),
        _bar(6, 108.0, 112.0, 107.0, 110.0),
        _bar(7, 118.0, 122.0, 117.0, 120.0),
    ]
    backtester = Backtester(StubBarStrategy(_signals(3, {})), initial_equity=10000.0)

    result = backtester.run_bars("TEST", bars)

    assert result.benchmark_return_pct == pytest.approx(20.0)
    assert result.benchmark_final_equity == pytest.approx(12000.0)
    assert result.num_bars == 3
    assert result.start_date == bars[0]["time"].isoformat()
    assert result.end_date == bars[-1]["time"].isoformat()


def test_legacy_run_dispatches_to_closes_signature():
    """A strategy without accepts_bars is called with closes and mean volume."""
    prices = [100.0, 100.0, 110.0, 110.0]
    volumes = [1000.0, 1000.0, 1000.0, 1000.0]
    signals = _signals(4, {
        0: _signal(SignalType.BUY, 100.0, size=10.0, stop=90.0),
        2: _signal(SignalType.SELL, 110.0),
    })
    strategy = StubLegacyStrategy(signals)
    backtester = Backtester(strategy, initial_equity=10000.0,
                            commission_pct=0.0, slippage_bps=0.0)

    result = backtester.run("TEST", prices, volumes, 999.0)

    assert len(strategy.calls) == 1
    _, called_prices, called_volumes, called_avg = strategy.calls[0]
    assert called_prices == prices
    assert called_volumes == volumes
    assert called_avg == pytest.approx(1000.0)
    assert result.num_bars == 4
    assert result.start_date == ""
    assert result.total_trades == 1
    assert result.trades[0]["entry_price"] == pytest.approx(100.0)
    assert result.trades[0]["exit_price"] == pytest.approx(110.0)
    assert result.final_equity == pytest.approx(10100.0)
