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
    """A twenty-week decline to 100, a flat base, then a rise into Stage 2.

    The decline and base together span ``flat`` weeks. The breakout lands on bar 62: the 30-week MA slope clears the flat
    threshold, the close clears the 20-week base high and a Stage 1 bar is
    still inside the six-bar transition window.
    """
    closes = [140.0 - 2.0 * i for i in range(20)] + [100.0] * (flat - 20)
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
    """A Stage 1 to Stage 2 breakout on 5x volume buys with a stop under the base."""
    strategy = WeinsteinStrategy()
    signals = strategy.evaluate_series("TEST", _breakout_bars())

    assert signals[62].type is SignalType.BUY
    plan = signals[62].trade_plan
    assert plan["stop_loss"] == pytest.approx(99.0 * 0.99)
    assert plan["position_size"] == pytest.approx(100.0 / (100.0 * 1.03 ** 3 - 99.0 * 0.99))
    assert plan["take_profit"] is None
    assert signals[62].indicators["stop"] == pytest.approx(99.0 * 0.99)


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
    """A close under the stop trailing the rising MA closes the position."""
    closes = _base_series() + [101.0, 96.0]
    volumes = [1000.0] * len(closes)
    volumes[62] = 5000.0
    # Deeper lows keep the initial stop near 94, so only the MA trail can fire.
    signals = WeinsteinStrategy().evaluate_series(
        "TEST", _weekly_bars(closes, volumes, low_mult=0.95)
    )

    assert signals[62].type is SignalType.BUY
    # A pullback that holds the trail is not an exit.
    assert signals[63].type is SignalType.HOLD
    assert signals[63].indicators["stop"] == pytest.approx(
        signals[63].indicators["ma"] * 0.97
    )
    assert signals[64].type is SignalType.SELL
    assert signals[64].reasons[0].startswith("Trailing stop hit")


def test_trail_tightens_to_recent_lows_when_ma_flattens():
    """The trail follows a rising MA, then switches to the recent lows."""
    strategy = WeinsteinStrategy()
    lows = [95.0, 96.0, 97.0, 98.0]
    ma = [90.0] * 4

    assert strategy._trail_candidate(3, lows, ma, [0.01] * 4) == pytest.approx(87.3)
    assert strategy._trail_candidate(3, lows, ma, [0.0] * 4) == 95.0


def test_align_bars_joins_on_week_not_exact_date():
    """A stock week ending Thursday still matches an index week ending Friday."""
    bars = _weekly_bars([100.0, 101.0])
    index_bars = _weekly_bars([10.0, 11.0])
    bars[1]["time"] -= timedelta(days=1)

    stock, index = WeinsteinStrategy._align_bars(bars, index_bars)

    assert stock == bars
    assert index == index_bars


def test_stage4_exit_emits_sell():
    """A roll into Stage 4 closes the position even above the structural stop."""
    closes = _base_series()
    price = closes[-1]
    for _ in range(14):
        price *= 0.99
        closes.append(price)
    volumes = [1000.0] * len(closes)
    volumes[62] = 5000.0
    bars = _weekly_bars(closes, volumes, low_mult=0.95)
    for bar in bars[63:]:
        bar["low"] = bar["close"] * 0.999  # stay above the initial stop
    signals = WeinsteinStrategy(trail_lookback=0).evaluate_series("TEST", bars)

    assert signals[62].type is SignalType.BUY
    assert signals[76].type is SignalType.SELL
    assert signals[76].indicators["stage"] == Stage.STAGE_4.value
    assert signals[76].reasons[0].startswith("Stage 4 decline")


def test_resting_stop_fires_on_intraweek_low():
    """A low through last week's stop exits even when the close recovers."""
    closes = _base_series() + [108.0]
    volumes = [1000.0] * len(closes)
    volumes[62] = 5000.0
    bars = _weekly_bars(closes, volumes)
    bars[63]["low"] = 97.0

    signals = WeinsteinStrategy().evaluate_series("TEST", bars)

    assert signals[62].type is SignalType.BUY
    assert signals[63].type is SignalType.SELL


def test_breakout_without_prior_decline_is_not_a_stage1_buy():
    """A flat stretch that follows no Stage 4 decline is not a base."""
    closes = [100.0] * 60 + [103.0, 106.09, 109.2727]
    volumes = [1000.0] * 62 + [5000.0]

    signals = WeinsteinStrategy().evaluate_series("TEST", _weekly_bars(closes, volumes))

    assert signals[62].type is SignalType.HOLD


@pytest.mark.parametrize("params", [{"min_base_weeks": 30}, {"max_base_depth": 0.02}])
def test_short_or_loose_base_is_rejected(params):
    """The base must be long enough and tight enough."""
    signals = WeinsteinStrategy(**params).evaluate_series("TEST", _breakout_bars())

    assert signals[62].type is SignalType.HOLD


def test_flat_ma_is_a_top_after_an_advance_and_a_base_after_a_decline():
    """The preceding trend decides between Stage 1 and Stage 3."""
    strategy = WeinsteinStrategy()
    ma = [100.0] * 6
    above, below = [101.0] * 6, [99.0] * 6

    stages, ends = strategy._label_stages(above, ma, [0.01] * 4 + [0.0] * 2)
    assert stages[4:] == [Stage.STAGE_3] * 2
    assert ends[4:] == [None, None]

    stages, ends = strategy._label_stages(below[:4] + above[4:], ma, [-0.01] * 4 + [0.0] * 2)
    assert stages[4:] == [Stage.STAGE_1] * 2
    assert ends[4:] == [3, 3]

    # A one-week dip through a rising MA is not a new base.
    stages, _ = strategy._label_stages(above[:4] + [99.0, 101.0], ma, [0.01] * 6)
    assert stages[4] is Stage.STAGE_3


def test_entry_with_distant_stop_is_rejected():
    """An initial stop beyond max_stop_pct blocks the trade and says why."""
    signals = WeinsteinStrategy().evaluate_series("TEST", _breakout_bars(low_mult=0.90))

    assert signals[62].type is SignalType.HOLD
    assert "below entry" in signals[62].reasons[0]


def test_initial_stop_uses_last_pullback_not_the_whole_base():
    """The stop sits under the most recent pullback low."""
    lows = [50.0, 60.0, 80.0, 85.0, 84.0, 82.0, 86.0, 88.0, 90.0]

    assert WeinsteinStrategy()._initial_stop(8, lows, 50.0) == pytest.approx(82.0 * 0.99)


def test_missing_index_blocks_buys_but_no_index_does_not():
    """An empty index means unavailable data; None means no filter was wanted."""
    bars = _breakout_bars()

    blocked = WeinsteinStrategy().evaluate_series("TEST", bars, [])
    assert blocked[62].type is SignalType.HOLD
    assert "index data unavailable" in blocked[62].reasons[0]
    assert WeinsteinStrategy().evaluate_series("TEST", bars, None)[62].type is SignalType.BUY


def test_screening_reports_breakouts_without_tracking_a_position():
    """track_position=False never emits exits for trades nobody holds."""
    closes = _base_series() + [96.0]
    volumes = [1000.0] * 62 + [5000.0, 1000.0]

    signals = WeinsteinStrategy().evaluate_series(
        "TEST", _weekly_bars(closes, volumes), track_position=False
    )

    assert signals[62].type is SignalType.BUY
    assert signals[63].type is SignalType.HOLD


def _order_run(volume=5000.0):
    """Buy-stop signals for the breakout series, with volume on the first rise."""
    closes = _base_series(flat=62)
    volumes = [1000.0] * len(closes)
    volumes[62] = volume
    bars = _weekly_bars(closes, volumes)
    for bar in bars[62:]:
        bar["open"] = bar["close"] / 1.03  # trade up through the week
    return bars, WeinsteinStrategy(entry_mode="buy_stop").evaluate_series("TEST", bars)


def test_buy_stop_order_is_placed_before_the_breakout():
    """The order sits just above the 20-week high while price is still in the base."""
    bars, signals = _order_run()

    plan = signals[61].trade_plan
    assert signals[61].type is SignalType.BUY
    assert plan["entry_stop"] == pytest.approx(101.0 * 1.001)
    assert plan["entry_limit"] == pytest.approx(101.0 * 1.001 * 1.01)
    assert plan["stop_loss"] == pytest.approx(99.0 * 0.99)
    assert bars[61]["close"] < plan["entry_stop"]
    # It fills in week 62 on strong volume and is then held.
    assert signals[62].type is SignalType.HOLD
    assert signals[62].reasons[0].startswith("Holding")


def test_buy_stop_fill_on_weak_volume_is_sold():
    """Volume is only known after the fill, so a weak breakout is sold."""
    _, signals = _order_run(volume=1000.0)

    assert signals[62].type is SignalType.SELL
    assert signals[62].reasons[0].startswith("Weak breakout volume")


def test_buy_stop_signals_never_use_later_bars():
    """Cutting the series short leaves every earlier signal unchanged."""
    bars, signals = _order_run()
    strategy = WeinsteinStrategy(entry_mode="buy_stop")

    for end in range(60, len(bars)):
        cut = strategy.evaluate_series("TEST", bars[:end])
        assert [s.to_dict() for s in cut] == [s.to_dict() for s in signals[:end]]


def test_buy_stop_orders_respect_stop_cap_and_missing_index():
    """The stop cap and the missing-index block apply to orders too."""
    bars, _ = _order_run()
    capped = WeinsteinStrategy(entry_mode="buy_stop", max_stop_pct=0.01)
    unfiltered = WeinsteinStrategy(entry_mode="buy_stop")

    for signals in (capped.evaluate_series("TEST", bars),
                    unfiltered.evaluate_series("TEST", bars, [])):
        assert all(signal.type is not SignalType.BUY for signal in signals)


def test_unknown_entry_mode_is_rejected():
    """A typo in the entry mode fails loudly."""
    with pytest.raises(ValueError):
        WeinsteinStrategy(entry_mode="limit")
