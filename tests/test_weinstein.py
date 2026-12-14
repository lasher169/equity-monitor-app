"""Unit tests for the Weinstein stage-analysis strategy and its stop sizing."""

from datetime import date, timedelta

import pytest

from strategy.risk import RiskManager
from strategy.strategy import SignalType
from strategy.weinstein import Stage, WeinsteinStrategy


def _weekly_bars(closes, volumes=None, low_mult=0.99):
    """Build synthetic weekly bar dicts from a list of closes."""
    bars = []
    for i, close in enumerate(closes):
        volume = 1000.0 if volumes is None else volumes[i]
        bars.append({
            "time": date(2024, 1, 5) + timedelta(weeks=i),
            "open": close,
            "high": close * 1.01,
            "low": close * low_mult,
            "close": close,
            "volume": volume,
        })
    return bars


def _base_series(flat=60, rise_weeks=3, rate=0.03):
    """Sixty flat weeks at 100 followed by a steady rise into Stage 2.

    The breakout lands on bar 62: the 30-week MA slope clears the flat
    threshold, the close clears the 20-week base high and a Stage 1 bar is
    still inside the six-bar transition window.
    """
    closes = [100.0] * flat
    price = 100.0
    for _ in range(rise_weeks):
        price *= (1 + rate)
        closes.append(price)
    return closes


def _breakout_bars(low_mult=0.99):
    """Base series with a 5x volume breakout on bar 62."""
    closes = _base_series()
    volumes = [1000.0] * len(closes)
    volumes[62] = 5000.0
    return _weekly_bars(closes, volumes, low_mult=low_mult)


def test_classify_stage_four_stages():
    """Price versus MA and the MA slope select each of Weinstein's stages."""
    strategy = WeinsteinStrategy()

    assert strategy._classify_stage(105.0, 100.0, 0.01) is Stage.STAGE_2
    assert strategy._classify_stage(95.0, 100.0, -0.01) is Stage.STAGE_4
    assert strategy._classify_stage(105.0, 100.0, 0.0) is Stage.STAGE_3
    assert strategy._classify_stage(95.0, 100.0, 0.0) is Stage.STAGE_1


def test_size_from_stop_sizes_from_structural_stop():
    """Position size risks exactly the budget over the stop distance, capped."""
    risk = RiskManager(account_balance=10000.0, risk_per_trade_pct=1.0,
                       atr_stop_multiplier=2.0, atr_target_multiplier=3.0,
                       max_position_pct=20.0)

    plan = risk.size_from_stop(100.0, 90.0)
    assert plan["position_size"] == pytest.approx(10.0)
    assert plan["position_value"] == pytest.approx(1000.0)
    assert plan["stop_loss"] == 90.0
    assert plan["take_profit"] == pytest.approx(115.0)
    assert plan["risk_amount"] == pytest.approx(100.0)
    assert plan["risk_reward_ratio"] == pytest.approx(1.5)

    # A tight stop would size 1000 units; the 20% allocation cap cuts it to 20.
    capped = risk.size_from_stop(100.0, 99.9)
    assert capped["position_size"] == pytest.approx(20.0)
    assert capped["position_value"] == pytest.approx(2000.0)

    # A stop on the wrong side of the entry is rejected.
    invalid = risk.size_from_stop(100.0, 100.0)
    assert invalid["position_size"] == 0.0
    assert "error" in invalid


def test_transition_breakout_emits_buy_with_structural_stop():
    """A Stage 1 to Stage 2 breakout on 5x volume buys with the base low as stop."""
    strategy = WeinsteinStrategy()
    signals = strategy.evaluate_series("TEST", _breakout_bars())

    assert signals[62].type is SignalType.BUY
    plan = signals[62].trade_plan
    assert plan["stop_loss"] == pytest.approx(99.0)
    assert plan["position_size"] == pytest.approx(100.0 / (100.0 * 1.03 ** 3 - 99.0))
    assert plan["take_profit"] is None
    assert signals[62].indicators["stop"] == pytest.approx(99.0)


def test_breakout_without_volume_confirmation_is_hold():
    """The same breakout on average volume never fires a BUY."""
    closes = _base_series()
    signals = WeinsteinStrategy().evaluate_series(
        "TEST", _weekly_bars(closes, [1000.0] * len(closes))
    )

    assert signals[62].type is SignalType.HOLD
    assert all(signal.type is not SignalType.BUY for signal in signals)


def test_market_filter_blocks_buy_when_index_not_stage2():
    """A Stage 4 index vetoes the entry unless the market filter is disabled."""
    index_closes = [100.0] * 40
    price = 100.0
    for _ in range(30):
        price *= 0.99
        index_closes.append(price)
    index_bars = _weekly_bars(index_closes, [0.0] * len(index_closes))
    bars = _breakout_bars()

    blocked = WeinsteinStrategy(require_market_stage2=True).evaluate_series(
        "TEST", bars, index_bars
    )
    assert blocked[62].type is SignalType.HOLD

    allowed = WeinsteinStrategy(require_market_stage2=False).evaluate_series(
        "TEST", bars, index_bars
    )
    assert allowed[62].type is SignalType.BUY


def test_trailing_stop_exit_emits_sell():
    """A close under the ratcheted trailing stop closes the position."""
    closes = _base_series() + [101.0]
    volumes = [1000.0] * len(closes)
    volumes[62] = 5000.0
    signals = WeinsteinStrategy().evaluate_series(
        "TEST", _weekly_bars(closes, volumes)
    )

    assert signals[62].type is SignalType.BUY
    assert signals[63].type is SignalType.SELL
    assert signals[63].reasons[0].startswith("Trailing stop hit")


def test_stage4_exit_emits_sell():
    """A roll into Stage 4 closes the position even above the structural stop."""
    closes = _base_series()
    price = closes[-1]
    for _ in range(14):
        price *= 0.99
        closes.append(price)
    volumes = [1000.0] * len(closes)
    volumes[62] = 5000.0
    signals = WeinsteinStrategy(trail_lookback=0).evaluate_series(
        "TEST", _weekly_bars(closes, volumes, low_mult=0.90)
    )

    assert signals[62].type is SignalType.BUY
    assert signals[76].type is SignalType.SELL
    assert signals[76].indicators["stage"] == Stage.STAGE_4.value
    assert signals[76].reasons[0].startswith("Stage 4 decline")
