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

    def __init__(self, signals):
        self.signals = signals
        self.calls = []

    def evaluate_series(self, product_id, bars, index_bars=None):
        """Record the call and return the canned signals."""
        self.calls.append((product_id, bars, index_bars))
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


def test_signals_for_dropped_bars_are_matched_by_time():
    """When the strategy drops a bar, later signals stay on their own bars."""
    bars = [
        _bar(5, 100.0, 101.0, 99.0, 100.0),
        _bar(6, 100.0, 101.0, 99.0, 100.0),
        _bar(7, 105.0, 106.0, 104.0, 105.0),
        _bar(8, 110.0, 111.0, 109.0, 110.0),
    ]
    # Bar 0 is dropped; the BUY belongs to bar 2 and must fill at bar 3's open.
    signals = [_hold(), _signal(SignalType.BUY, 105.0, stop=90.0), _hold()]
    for signal, bar in zip(signals, bars[1:]):
        signal.timestamp = bar["time"].isoformat()
    backtester = Backtester(StubBarStrategy(signals), initial_equity=10000.0,
                            commission_pct=0.0, slippage_bps=0.0)

    result = backtester.run_bars("TEST", bars)

    assert len(result.trades) == 1
    assert result.trades[0]["entry_index"] == 3
    assert result.trades[0]["entry_price"] == pytest.approx(110.0)


def _run(bars, signals, **kwargs):
    """Run a frictionless backtest over canned signals."""
    return Backtester(StubBarStrategy(signals), initial_equity=10000.0,
                      commission_pct=0.0, slippage_bps=0.0, **kwargs).run_bars("TEST", bars)


def test_stop_is_checked_in_the_entry_bar():
    """A breakout that fails in its entry week is stopped out that week."""
    bars = [_bar(5, 100.0, 101.0, 99.0, 100.0), _bar(6, 100.0, 101.0, 80.0, 99.0),
            _bar(7, 99.0, 101.0, 98.0, 100.0)]

    trade = _run(bars, _signals(3, {0: _signal(SignalType.BUY, 100.0, stop=95.0)})).trades[0]

    assert (trade["exit_index"], trade["exit_reason"]) == (1, "stop")
    assert trade["exit_price"] == pytest.approx(95.0)


def test_trailing_stop_applies_from_the_next_bar():
    """A stop raised after bar 1's close fills on bar 2, never on bar 1."""
    bars = [_bar(5, 100.0, 101.0, 99.0, 100.0), _bar(6, 100.0, 121.0, 99.0, 120.0),
            _bar(7, 118.0, 119.0, 105.0, 117.0)]
    signals = _signals(3, {0: _signal(SignalType.BUY, 100.0, stop=90.0)})
    signals[1].indicators["stop"] = 110.0

    trade = _run(bars, signals).trades[0]

    assert (trade["exit_index"], trade["exit_reason"]) == (2, "stop")
    assert trade["exit_price"] == pytest.approx(110.0)


def test_pending_exit_fills_at_the_open_before_the_stop():
    """An exit due at the open is not replaced by a worse stop fill later."""
    bars = [_bar(5, 100.0, 101.0, 99.0, 100.0), _bar(6, 100.0, 101.0, 99.0, 100.0),
            _bar(7, 98.0, 99.0, 80.0, 85.0)]
    signals = _signals(3, {0: _signal(SignalType.BUY, 100.0, stop=90.0),
                           1: _signal(SignalType.SELL, 100.0)})

    trade = _run(bars, signals).trades[0]

    assert trade["exit_price"] == pytest.approx(98.0)


def test_profitable_short_has_no_drawdown():
    """Open shorts gain when the price falls."""
    bars = [_bar(5, 100.0, 100.0, 100.0, 100.0), _bar(6, 100.0, 100.0, 90.0, 90.0),
            _bar(7, 80.0, 80.0, 80.0, 80.0)]

    result = _run(bars, _signals(3, {0: _signal(SignalType.SELL, 100.0, size=50.0)}))

    assert result.total_return_pct == pytest.approx(10.0)
    assert result.max_drawdown_pct == pytest.approx(0.0)


@pytest.mark.parametrize("bar, fill", [
    ((98.0, 99.0, 97.0, 98.0), None),       # never reaches the trigger
    ((98.0, 103.0, 97.0, 102.0), 100.0),    # trades up through it
    ((100.5, 103.0, 100.2, 102.0), 100.5),  # opens between trigger and limit
    ((105.0, 106.0, 100.5, 102.0), 101.0),  # gaps over, then returns to the limit
    ((105.0, 106.0, 104.0, 105.0), None),   # gaps over and never returns
])
def test_buy_stop_order_fills(bar, fill):
    """A buy-stop-limit order fills only at a price the market offered."""
    signal = _signal(SignalType.BUY, 98.0, stop=90.0)
    signal.trade_plan.update(entry_stop=100.0, entry_limit=101.0)
    bars = [_bar(5, 98.0, 99.0, 97.0, 98.0), _bar(6, *bar)]

    trades = _run(bars, _signals(2, {0: signal})).trades

    assert [trade["entry_price"] for trade in trades] == (
        [] if fill is None else [pytest.approx(fill)])


def test_buy_stop_entry_bar_that_touches_both_levels_is_a_loss():
    """The stop fill is the stop price, not an open from before the entry."""
    signal = _signal(SignalType.BUY, 98.0, stop=90.0)
    signal.trade_plan.update(entry_stop=100.0, entry_limit=101.0)
    bars = [_bar(5, 98.0, 99.0, 97.0, 98.0), _bar(6, 85.0, 102.0, 84.0, 101.0)]

    trade = _run(bars, _signals(2, {0: signal})).trades[0]

    assert trade["exit_reason"] == "stop"
    assert trade["entry_price"] == pytest.approx(100.0)
    assert trade["exit_price"] == pytest.approx(90.0)
