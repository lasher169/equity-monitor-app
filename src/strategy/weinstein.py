"""Weinstein Stage Analysis strategy on weekly equity bars.

Implements Stan Weinstein's four-stage framework for US/ASX equities using
weekly OHLCV bars and his 30-week moving average:

- Stage 1 (Base/Accumulation): a flat MA after a Stage 4 decline. No trade.
- Stage 2 (Advancing): price above a rising MA. The only place to buy.
- Stage 3 (Top/Distribution): a flat MA after a Stage 2 advance. No new buys.
- Stage 4 (Declining): price below a falling MA. Exit long positions.

Two long entries are supported, both requiring a breakout above the base:

- Transition entry: the classic Weinstein buy, a Stage 1 base that rotates
  into Stage 2 and breaks out on roughly double the base volume.
- Continuation entry: a pullback toward the MA inside an established Stage 2
  that resumes with a fresh breakout.

Relative strength is measured with Mansfield RS (stock/index ratio against its
own 52-week average) and the market filter requires the index itself to be in
Stage 2. Positions are exited on a ratcheting trailing stop or when the stock
rolls into Stage 4; there is no take-profit by default so winners can run.

The strategy exposes evaluate_series() over bar dicts and tracks its own
position state internally, emitting BUY, SELL and HOLD signals per bar.
"""

from __future__ import annotations

from enum import Enum
from typing import Any, Dict, List, Optional, Tuple

from .indicators import Indicators
from .risk import RiskManager
from .strategy import Signal, SignalType, buy_stop_fill
from .trend_tracker import TrendTracker


class Stage(Enum):
    """Weinstein market stages."""
    STAGE_1 = "STAGE_1"  # Base / accumulation
    STAGE_2 = "STAGE_2"  # Advancing / markup (buy zone)
    STAGE_3 = "STAGE_3"  # Top / distribution
    STAGE_4 = "STAGE_4"  # Declining / markdown (short zone)


class WeinsteinStrategy:
    """Weinstein Stage Analysis strategy evaluated on weekly bars."""

    #: EMA period handed to TrendTracker, unchanged from the previous version.
    TREND_EMA_PERIOD = 50

    #: Gap between a rising MA and the trailing stop beneath it (3%).
    TRAIL_MA_BUFFER = 0.03

    #: Gap between a pullback low and the initial stop beneath it (1%).
    STOP_BUFFER = 0.01

    #: Consecutive weeks a Stage 2 or Stage 4 reading must last before it counts
    #: as a real advance or decline rather than noise inside a base or top.
    MIN_PHASE_WEEKS = 4

    #: Buy-stop orders trigger this far above resistance (0.1%) ...
    ENTRY_TRIGGER_BUFFER = 0.001

    #: ... and pay at most this much above the trigger (1%).
    ENTRY_LIMIT_BUFFER = 0.01

    def __init__(self, risk_manager: Optional[RiskManager] = None,
                 ma_period: int = 30,
                 ma_slope_weeks: int = 4,
                 ma_flat_threshold: float = 0.001,
                 base_lookback: int = 20,
                 volume_mult: float = 2.0,
                 rs_period: int = 52,
                 rs_min: float = 0.0,
                 require_market_stage2: bool = True,
                 enable_transition_entry: bool = True,
                 enable_continuation_entry: bool = True,
                 trail_lookback: int = 3,
                 reward_risk: Optional[float] = None,
                 min_history: Optional[int] = None,
                 max_stop_pct: float = 0.15,
                 min_base_weeks: int = 5,
                 max_base_depth: float = 0.5,
                 entry_mode: str = "close",
                 score_trend: bool = True):
        """Initialize the Weinstein strategy.

        Args:
            risk_manager: RiskManager for position sizing (created if None).
            ma_period: Weeks in the trend SMA, Weinstein's 30-week MA (default 30).
            ma_slope_weeks: Lookback in weeks for the MA slope (default 4).
            ma_flat_threshold: Absolute per-week slope below which the MA counts
                as flat, 0.001 = 0.1% per week (default 0.001).
            base_lookback: Weeks defining the consolidation base, excluding the
                current bar (default 20).
            volume_mult: Breakout volume multiple versus average base volume
                (default 2.0, Weinstein's roughly double volume).
            rs_period: Weeks used to normalize Mansfield relative strength
                (default 52).
            rs_min: Minimum Mansfield RS value allowed at entry (default 0.0).
            require_market_stage2: Only buy when the index is in Stage 2
                (default True).
            enable_transition_entry: Allow the Stage 1 to Stage 2 base breakout
                entry (default True).
            enable_continuation_entry: Allow pullback-and-resume entries inside
                an established Stage 2 (default True).
            trail_lookback: Weeks of prior lows used for the trailing stop once
                the MA stops rising; while it rises the stop trails just under
                the MA. The stop only ratchets up; 0 disables trailing
                (default 3).
            reward_risk: Take-profit distance as a multiple of the stop
                distance. None disables the take-profit so the trend can run
                (default None).
            min_history: Minimum bars before signaling. None computes it from
                the MA/RS periods (default None).
            max_stop_pct: Reject entries whose initial stop is further than this
                fraction below the close (default 0.15).
            min_base_weeks: Minimum weeks between the end of the Stage 4 decline
                and a Stage 1 breakout (default 5).
            max_base_depth: Maximum base height, (high - low) / low, for a Stage
                1 breakout (default 0.5).
            entry_mode: "close" buys after a weekly close above resistance.
                "buy_stop" emits a BUY each week a setup is ready, carrying an
                order just above resistance (``entry_stop`` and ``entry_limit``
                in the trade plan) that is live for the following week. Volume
                is only known afterwards, so a fill on weak volume is sold
                (default "close").
            score_trend: Attach the display-only trend score to each bar. No
                rule uses it and it is slow, so full-market scans turn it off
                (default True).
        """
        self.score_trend = score_trend
        if entry_mode not in ("close", "buy_stop"):
            raise ValueError(f"Unknown entry_mode: {entry_mode}")
        self.entry_mode = entry_mode
        self.risk_manager = risk_manager or RiskManager()
        self.ma_period = ma_period
        self.ma_slope_weeks = ma_slope_weeks
        self.ma_flat_threshold = ma_flat_threshold
        self.base_lookback = base_lookback
        self.volume_mult = volume_mult
        self.rs_period = rs_period
        self.rs_min = rs_min
        self.require_market_stage2 = require_market_stage2
        self.enable_transition_entry = enable_transition_entry
        self.enable_continuation_entry = enable_continuation_entry
        self.trail_lookback = trail_lookback
        self.reward_risk = reward_risk
        self.min_history = min_history
        self.max_stop_pct = max_stop_pct
        self.min_base_weeks = min_base_weeks
        self.max_base_depth = max_base_depth

        # Trend tracker for lifecycle monitoring
        self.trend_tracker = TrendTracker(ema_period=self.TREND_EMA_PERIOD)

    def _classify_stage(self, price: float, ma: float, slope: float) -> Stage:
        """Classify the current Weinstein stage.

        Args:
            price: Current weekly close.
            ma: Current moving average value.
            slope: Per-week MA slope as a fraction of the MA.

        Returns:
            The current Stage.
        """
        if price > ma and slope > self.ma_flat_threshold:
            return Stage.STAGE_2
        if price < ma and slope < -self.ma_flat_threshold:
            return Stage.STAGE_4
        if price > ma:
            return Stage.STAGE_3
        return Stage.STAGE_1

    def _label_stages(self, closes: List[float], ma: List[Optional[float]],
                      slopes: List[Optional[float]]
                      ) -> Tuple[List[Optional[Stage]], List[Optional[int]]]:
        """Label every bar, using the preceding trend to tell bases from tops.

        Price and MA slope identify Stage 2 and Stage 4 directly. Anything in
        between is a base after a decline (Stage 1) or a top after an advance
        (Stage 3). A trend only counts once it lasts MIN_PHASE_WEEKS.

        Args:
            closes: Closes, oldest first.
            ma: Moving average series.
            slopes: MA slope per bar.

        Returns:
            Tuple of (stage per bar, index of the last declining bar per bar).
            The second value is None unless the last real trend was a decline.
        """
        stages: List[Optional[Stage]] = []
        decline_ends: List[Optional[int]] = []
        phase: Optional[Stage] = None
        decline_end: Optional[int] = None
        previous: Optional[Stage] = None
        run = 0
        for i, close in enumerate(closes):
            if ma[i] is None or slopes[i] is None:
                stages.append(None)
                decline_ends.append(None)
                continue
            raw = self._classify_stage(close, ma[i], slopes[i])
            run = run + 1 if raw is previous else 1
            previous = raw
            if raw in (Stage.STAGE_2, Stage.STAGE_4):
                if run >= self.MIN_PHASE_WEEKS:
                    phase = raw
                if phase is Stage.STAGE_4 and raw is Stage.STAGE_4:
                    decline_end = i
                stages.append(raw)
            elif phase is None:
                stages.append(raw)
            else:
                stages.append(Stage.STAGE_1 if phase is Stage.STAGE_4 else Stage.STAGE_3)
            decline_ends.append(decline_end if phase is Stage.STAGE_4 else None)
        return stages, decline_ends

    def _mansfield_rs(self, closes: List[float],
                      index_closes: List[float]) -> List[Optional[float]]:
        """Compute Mansfield relative strength against an index.

        The two series must already be date-aligned. The raw ratio is the stock
        close divided by the index close; Mansfield RS expresses that ratio
        relative to its own ``rs_period`` average in percentage points.

        Args:
            closes: Aligned stock closes (oldest first).
            index_closes: Aligned index closes (oldest first).

        Returns:
            Mansfield RS series aligned with the input; None until the ratio's
            moving average is valid.
        """
        if not closes or len(closes) != len(index_closes):
            return [None] * len(closes)

        rs_raw = [
            (close / index_close) if index_close else 0.0
            for close, index_close in zip(closes, index_closes)
        ]
        rs_average = Indicators.sma(rs_raw, self.rs_period)

        mansfield: List[Optional[float]] = []
        for raw, average in zip(rs_raw, rs_average):
            if average is None or average == 0:
                mansfield.append(None)
            else:
                mansfield.append((raw / average - 1.0) * 100.0)
        return mansfield

    def evaluate_series(self, product_id: str, bars: List[dict],
                        index_bars: Optional[List[dict]] = None,
                        track_position: bool = True) -> List[Signal]:
        """Evaluate a full weekly bar series, producing signals per bar.

        Args:
            product_id: The equity ticker.
            bars: Weekly OHLCV bar dicts, oldest first, each with ``time``,
                ``open``, ``high``, ``low``, ``close`` and ``volume``.
            index_bars: Optional weekly bars for the market index (e.g. ^GSPC or
                ^AXJO). When given, both series are inner-joined on ISO week
                before any stage, RS or signal calculation. None means no
                index filter is wanted; an empty list means the index was
                wanted but is unavailable, which blocks every entry.
            track_position: When True, simulate holding each buy until its exit.
                When False, judge every bar as if flat, so a screen reports a
                valid breakout even if an earlier simulated buy is still open.

        Returns:
            List of Signals, one per (aligned) bar.
        """
        if not bars:
            return []

        stock_bars, aligned_index = self._align_bars(bars, index_bars)
        if not stock_bars:
            return []

        closes = [float(bar["close"]) for bar in stock_bars]
        highs = [float(bar["high"]) for bar in stock_bars]
        lows = [float(bar["low"]) for bar in stock_bars]
        volumes = [float(bar["volume"]) for bar in stock_bars]

        ma = Indicators.sma(closes, self.ma_period)
        slopes = self._slopes(ma)
        stages, decline_ends = self._label_stages(closes, ma, slopes)
        index_unavailable = index_bars is not None and not index_bars

        index_stages: Optional[List[Optional[Stage]]] = None
        mansfield: Optional[List[Optional[float]]] = None
        if aligned_index is not None:
            index_closes = [float(bar["close"]) for bar in aligned_index]
            index_ma = Indicators.sma(index_closes, self.ma_period)
            index_slopes = self._slopes(index_ma)
            index_stages, _ = self._label_stages(index_closes, index_ma, index_slopes)
            mansfield = self._mansfield_rs(closes, index_closes)

        min_history = self._min_history(aligned_index is not None)
        n = len(closes)
        signals: List[Signal] = []

        # Internal position tracking: flat until an entry rule fires.
        in_position = False
        stop: Optional[float] = None
        # Trade plan of the buy-stop order live during the current bar.
        order: Optional[Dict[str, Any]] = None

        for i in range(n):
            indicators: Dict[str, Any] = {}
            if self.score_trend:
                indicators["trend_score"] = self.trend_tracker.compute_trend_score(
                    closes[:i + 1], volumes[:i + 1])
            timestamp = self._timestamp(stock_bars[i])

            rs_missing = mansfield is not None and mansfield[i] is None
            if i < min_history or ma[i] is None or slopes[i] is None or rs_missing:
                signals.append(Signal(
                    product_id=product_id,
                    type=SignalType.HOLD,
                    price=closes[i],
                    timestamp=timestamp,
                    reasons=[f"Insufficient history ({i}/{min_history} bars)"],
                    indicators=indicators,
                ))
                continue

            stage = stages[i]
            indicators["stage"] = stage.value
            indicators["ma"] = ma[i]
            indicators["ma_slope"] = slopes[i]
            if mansfield is not None:
                indicators["mansfield_rs"] = mansfield[i]

            just_filled = False
            if order is not None:
                if buy_stop_fill(stock_bars[i], order["entry_stop"], order["entry_limit"]) is not None:
                    in_position = just_filled = True
                    stop = order["stop_loss"]
                order = None

            # In position: check the resting stop, ratchet it, then look for
            # an exit at the close.
            if in_position:
                # The stop set after last week's close is a resting order, so
                # it fires on this week's low.
                if stop is not None and lows[i] <= stop:
                    indicators["stop"] = stop
                    signals.append(Signal(
                        product_id=product_id,
                        type=SignalType.SELL,
                        price=closes[i],
                        timestamp=timestamp,
                        reasons=[
                            f"Trailing stop hit: low {lows[i]:.2f} reached stop {stop:.2f}",
                            f"Stage {stage.value} (MA {ma[i]:.2f})",
                        ],
                        indicators=indicators,
                    ))
                    in_position = False
                    stop = None
                    continue

                if just_filled:
                    window = volumes[max(0, i - self.base_lookback):i]
                    average = sum(window) / len(window) if window else 0.0
                    if average > 0 and volumes[i] < self.volume_mult * average:
                        indicators["volume_multiple"] = volumes[i] / average
                        signals.append(Signal(
                            product_id=product_id,
                            type=SignalType.SELL,
                            price=closes[i],
                            timestamp=timestamp,
                            reasons=[f"Weak breakout volume: {volumes[i] / average:.2f}x "
                                     f"base average (min {self.volume_mult:.1f}x)"],
                            indicators=indicators,
                        ))
                        in_position = False
                        stop = None
                        continue

                candidate = self._trail_candidate(i, lows, ma, slopes)
                if candidate is not None:
                    stop = candidate if stop is None else max(stop, candidate)
                indicators["stop"] = stop

                if stop is not None and closes[i] < stop:
                    signals.append(Signal(
                        product_id=product_id,
                        type=SignalType.SELL,
                        price=closes[i],
                        timestamp=timestamp,
                        reasons=[
                            f"Trailing stop hit: close {closes[i]:.2f} below stop {stop:.2f}",
                            f"Stage {stage.value} (MA {ma[i]:.2f})",
                        ],
                        indicators=indicators,
                    ))
                    in_position = False
                    stop = None
                    continue

                if stage is Stage.STAGE_4:
                    signals.append(Signal(
                        product_id=product_id,
                        type=SignalType.SELL,
                        price=closes[i],
                        timestamp=timestamp,
                        reasons=[
                            f"Stage 4 decline: close {closes[i]:.2f} below falling "
                            f"{self.ma_period}-week MA {ma[i]:.2f}",
                            f"Stop was {stop:.2f}",
                        ],
                        indicators=indicators,
                    ))
                    in_position = False
                    stop = None
                    continue

                signals.append(Signal(
                    product_id=product_id,
                    type=SignalType.HOLD,
                    price=closes[i],
                    timestamp=timestamp,
                    reasons=[
                        f"Holding: Stage {stage.value} (MA {ma[i]:.2f}, "
                        f"slope {slopes[i] * 100:+.2f}%/week)",
                        f"Trailing stop {stop:.2f}",
                    ],
                    indicators=indicators,
                ))
                continue

            if self.entry_mode == "buy_stop":
                signal = self._order_signal(
                    product_id, i, timestamp, stages, decline_ends, closes, highs,
                    lows, ma, slopes, mansfield, index_stages, index_unavailable, indicators,
                )
                signals.append(signal)
                if track_position and signal.type is SignalType.BUY:
                    order = signal.trade_plan
                continue

            # Flat: evaluate the base window and the entry rules.
            start = max(0, i - self.base_lookback)
            window_highs = highs[start:i]
            window_lows = lows[start:i]
            window_volumes = volumes[start:i]
            base_high = max(window_highs) if window_highs else closes[i]
            base_low = min(window_lows) if window_lows else closes[i]
            base_volume = (sum(window_volumes) / len(window_volumes)) if window_volumes else 0.0

            setup = self._entry_setup(
                i, stages, decline_ends, closes, highs, lows, volumes, ma,
                slopes, mansfield, index_stages, base_high, base_low, base_volume,
            )
            if base_volume > 0:
                indicators["volume_multiple"] = volumes[i] / base_volume
            if setup is None:
                signals.append(Signal(
                    product_id=product_id,
                    type=SignalType.HOLD,
                    price=closes[i],
                    timestamp=timestamp,
                    reasons=[
                        f"Stage {stage.value} (MA {ma[i]:.2f}, "
                        f"slope {slopes[i] * 100:+.2f}%/week) - no breakout setup",
                        f"Base high {base_high:.2f}, close {closes[i]:.2f}",
                    ],
                    indicators=indicators,
                ))
                continue

            initial_stop = self._initial_stop(i, lows, base_low)
            stop_pct = 1.0 - initial_stop / closes[i]
            rejection = None
            if index_unavailable:
                rejection = "Entry blocked: market index data unavailable"
            elif stop_pct > self.max_stop_pct:
                rejection = (f"Breakout setup rejected: stop {initial_stop:.2f} is "
                             f"{stop_pct:.0%} below entry (max {self.max_stop_pct:.0%})")
            if rejection is not None:
                signals.append(Signal(
                    product_id=product_id,
                    type=SignalType.HOLD,
                    price=closes[i],
                    timestamp=timestamp,
                    reasons=[rejection, setup["setup"]],
                    indicators=indicators,
                ))
                continue

            plan = self.risk_manager.size_from_stop(closes[i], initial_stop)
            if plan.get("position_size", 0.0) <= 0 or initial_stop >= closes[i]:
                signals.append(Signal(
                    product_id=product_id,
                    type=SignalType.HOLD,
                    price=closes[i],
                    timestamp=timestamp,
                    reasons=[
                        f"Breakout setup rejected: invalid stop {initial_stop:.2f} "
                        f"for entry {closes[i]:.2f}",
                        setup["setup"],
                    ],
                    indicators=indicators,
                ))
                continue

            take_profit = None
            if self.reward_risk is not None:
                take_profit = closes[i] + self.reward_risk * (closes[i] - initial_stop)
                plan["risk_reward_ratio"] = self.reward_risk
            plan["take_profit"] = take_profit

            reasons = [
                f"Stage 2 uptrend: close {closes[i]:.2f} above {self.ma_period}-week "
                f"MA {ma[i]:.2f} (slope {slopes[i] * 100:+.2f}%/week)",
                f"{setup['setup']}: close {closes[i]:.2f} above base high {base_high:.2f}",
            ]
            if setup["volume_multiple"] is None:
                reasons.append("Volume check skipped (zero base volume)")
            else:
                reasons.append(
                    f"Volume {setup['volume_multiple']:.2f}x base average "
                    f"(min {self.volume_mult:.1f}x)"
                )
            reasons.append(f"Initial stop {initial_stop:.2f} ({stop_pct:.0%} below, under last pullback)")
            if mansfield is not None and mansfield[i] is not None:
                reasons.append(f"Mansfield RS {mansfield[i]:+.2f} vs index")
            if index_stages is not None and index_stages[i] is not None:
                reasons.append(f"Index {index_stages[i].value} confirms market uptrend")

            indicators["base_high"] = base_high
            indicators["base_low"] = base_low
            indicators["stop"] = initial_stop

            signals.append(Signal(
                product_id=product_id,
                type=SignalType.BUY,
                price=closes[i],
                timestamp=timestamp,
                reasons=reasons,
                trade_plan=plan,
                indicators=indicators,
            ))
            if track_position:
                in_position = True
                stop = initial_stop

        return signals

    def _order_signal(self, product_id: str, i: int, timestamp: str,
                      stages: List[Optional[Stage]], decline_ends: List[Optional[int]],
                      closes: List[float], highs: List[float], lows: List[float],
                      ma: List[Optional[float]], slopes: List[Optional[float]],
                      mansfield: Optional[List[Optional[float]]],
                      index_stages: Optional[List[Optional[Stage]]],
                      index_unavailable: bool, indicators: Dict[str, Any]) -> Signal:
        """Decide whether to have a buy-stop order live next week.

        Uses only bars up to and including ``i``; resistance and support are
        taken from the ``base_lookback`` bars ending there.

        Returns:
            A BUY carrying the order, or a HOLD saying why there is none.
        """
        def result(reasons, plan=None):
            return Signal(product_id=product_id,
                          type=SignalType.BUY if plan else SignalType.HOLD,
                          price=closes[i], timestamp=timestamp, reasons=reasons,
                          trade_plan=plan, indicators=indicators)

        start = max(0, i + 1 - self.base_lookback)
        resistance = max(highs[start:i + 1])
        trigger = resistance * (1.0 + self.ENTRY_TRIGGER_BUFFER)
        # The breakout would happen next week, so both checks look from i + 1.
        if (self.enable_transition_entry and slopes[i] > -self.ma_flat_threshold
                and self._has_transition(i + 1, stages, decline_ends, highs, lows)):
            setup = "Stage 1 to Stage 2 breakout"
        elif (self.enable_continuation_entry and self._stage2_streak(i, stages) >= 4
              and self._pullback_to_ma(i + 1, lows, ma)):
            setup = "Stage 2 continuation breakout"
        else:
            return result([f"Stage {stages[i].value} - no setup for a buy-stop order"])
        if trigger <= ma[i]:
            return result(["No order: resistance is below the moving average", setup])
        if index_unavailable:
            return result(["Entry blocked: market index data unavailable", setup])
        if not self._index_filters_pass(i, mansfield, index_stages):
            return result(["No order: relative strength or market filter failed", setup])

        stop = self._initial_stop(i, lows, min(lows[start:i + 1]))
        stop_pct = 1.0 - stop / trigger
        if stop_pct > self.max_stop_pct:
            return result([f"No order: stop {stop:.2f} is {stop_pct:.0%} below entry "
                           f"(max {self.max_stop_pct:.0%})", setup])
        plan = self.risk_manager.size_from_stop(trigger, stop)
        if plan.get("position_size", 0.0) <= 0:
            return result([f"No order: invalid stop {stop:.2f}", setup])

        take_profit = None
        if self.reward_risk is not None:
            take_profit = trigger + self.reward_risk * (trigger - stop)
            plan["risk_reward_ratio"] = self.reward_risk
        plan.update(stop_loss=stop, take_profit=take_profit, entry_stop=trigger,
                    entry_limit=trigger * (1.0 + self.ENTRY_LIMIT_BUFFER))
        indicators["stop"] = stop
        return result([
            f"{setup}: buy-stop order at {trigger:.2f}, limit {plan['entry_limit']:.2f}",
            f"Initial stop {stop:.2f} ({stop_pct:.0%} below, under last pullback)",
        ], plan)

    def _initial_stop(self, i: int, lows: List[float], base_low: float) -> float:
        """Place the initial stop just under the last pullback low.

        Args:
            i: Breakout bar index.
            lows: Stock lows.
            base_low: Lowest low of the base window, used when no pullback low
                exists inside it.

        Returns:
            Stop price, STOP_BUFFER below the support level.
        """
        support = base_low
        # A pullback low is no higher than the two lows on either side of it.
        for j in range(i - 2, max(1, i - self.base_lookback - 1), -1):
            if lows[j] <= min(lows[j - 2:j] + lows[j + 1:j + 3]):
                support = lows[j]
                break
        return support * (1.0 - self.STOP_BUFFER)

    def _entry_setup(self, i: int, stages: List[Optional[Stage]],
                     decline_ends: List[Optional[int]], closes: List[float],
                     highs: List[float], lows: List[float], volumes: List[float],
                     ma: List[Optional[float]],
                     slopes: List[Optional[float]],
                     mansfield: Optional[List[Optional[float]]],
                     index_stages: Optional[List[Optional[Stage]]],
                     base_high: float, base_low: float,
                     base_volume: float) -> Optional[Dict[str, Any]]:
        """Check the entry rules for a flat position at bar ``i``.

        Args:
            i: Current bar index.
            stages: Stock stage per bar.
            decline_ends: Last declining bar per bar, from ``_label_stages``.
            closes: Stock closes.
            highs: Stock highs.
            lows: Stock lows.
            volumes: Stock volumes.
            ma: Stock moving average series.
            slopes: MA slope per bar.
            mansfield: Mansfield RS series, or None without an index.
            index_stages: Index stage per bar, or None without an index.
            base_high: Highest high of the base window.
            base_low: Lowest low of the base window.
            base_volume: Mean volume of the base window.

        Returns:
            Dict with the setup name, base levels and volume multiple when an
            entry fires, otherwise None.
        """
        if stages[i] is not Stage.STAGE_2:
            return None
        if closes[i] <= base_high:
            return None

        # Volume breakout: skipped entirely when the base has no volume (index
        # style series report 0.0 for every bar).
        volume_multiple = None
        if base_volume > 0:
            volume_multiple = volumes[i] / base_volume
            if volume_multiple < self.volume_mult:
                return None

        setup = None
        if self.enable_transition_entry and self._has_transition(
                i, stages, decline_ends, highs, lows):
            if slopes[i] is None or slopes[i] <= -self.ma_flat_threshold:
                return None
            setup = "Stage 1 to Stage 2 breakout"
        elif (self.enable_continuation_entry
              and self._stage2_streak(i, stages) >= 4
              and self._pullback_to_ma(i, lows, ma)):
            setup = "Stage 2 continuation breakout"
        if setup is None:
            return None

        if not self._index_filters_pass(i, mansfield, index_stages):
            return None

        return {
            "setup": setup,
            "base_high": base_high,
            "base_low": base_low,
            "volume_multiple": volume_multiple,
        }

    def _has_transition(self, i: int, stages: List[Optional[Stage]],
                        decline_ends: List[Optional[int]],
                        highs: List[float], lows: List[float]) -> bool:
        """Check for a genuine Stage 1 base ending in the previous 6 bars.

        Args:
            i: Current bar index.
            stages: Stock stage per bar.
            decline_ends: Last declining bar per bar, from ``_label_stages``.
            highs: Stock highs.
            lows: Stock lows.

        Returns:
            True if a Stage 1 bar within the last six weeks follows a real Stage
            4 decline, and the base since then is long and tight enough.
        """
        for j in range(i - 1, max(0, i - 6) - 1, -1):
            if stages[j] is not Stage.STAGE_1 or decline_ends[j] is None:
                continue
            start = decline_ends[j] + 1
            if i - start < self.min_base_weeks:
                return False
            base_low = min(lows[start:i])
            if base_low <= 0:
                return False
            return max(highs[start:i]) / base_low - 1.0 <= self.max_base_depth
        return False

    @staticmethod
    def _stage2_streak(i: int, stages: List[Optional[Stage]]) -> int:
        """Count consecutive Stage 2 bars ending at bar ``i``.

        Args:
            i: Current bar index.
            stages: Stock stage per bar.

        Returns:
            Number of consecutive Stage 2 bars including the current one.
        """
        streak = 0
        for j in range(i, -1, -1):
            if stages[j] is not Stage.STAGE_2:
                break
            streak += 1
        return streak

    @staticmethod
    def _pullback_to_ma(i: int, lows: List[float], ma: List[Optional[float]]) -> bool:
        """Check whether a pullback toward the MA happened in the previous 10 bars.

        Args:
            i: Current bar index.
            lows: Stock lows.
            ma: Stock moving average series.

        Returns:
            True if any of the previous ten lows came within 3% of the MA.
        """
        for j in range(max(0, i - 10), i):
            if ma[j] is not None and lows[j] <= ma[j] * 1.03:
                return True
        return False

    def _index_filters_pass(self, i: int,
                            mansfield: Optional[List[Optional[float]]],
                            index_stages: Optional[List[Optional[Stage]]]) -> bool:
        """Apply the relative strength and market stage filters.

        Args:
            i: Current bar index.
            mansfield: Mansfield RS series, or None without an index.
            index_stages: Index stage per bar, or None without an index.

        Returns:
            True when no index was supplied or both filters pass.
        """
        if mansfield is None or index_stages is None:
            return True
        if mansfield[i] is None or mansfield[i] < self.rs_min:
            return False
        if self.require_market_stage2 and index_stages[i] is not Stage.STAGE_2:
            return False
        return True

    def _slopes(self, ma: List[Optional[float]]) -> List[Optional[float]]:
        """Compute the per-week MA slope as a fraction of the MA.

        Args:
            ma: Moving average series (may contain leading None values).

        Returns:
            Slope series aligned with ``ma``; None where the MA or its lookback
            value is unavailable.
        """
        slopes: List[Optional[float]] = []
        for i, value in enumerate(ma):
            j = i - self.ma_slope_weeks
            if value is None or j < 0 or ma[j] is None or ma[j] == 0:
                slopes.append(None)
            else:
                slopes.append((value - ma[j]) / ma[j] / self.ma_slope_weeks)
        return slopes

    def _trail_candidate(self, i: int, lows: List[float],
                         ma: List[Optional[float]],
                         slopes: List[Optional[float]]) -> Optional[float]:
        """Return the trailing stop candidate for the current bar.

        While the MA is rising the stop sits just under it, so normal pullbacks
        do not end the trade. Once the MA flattens or falls (Stage 3 risk) it
        tightens to the recent lows.

        Args:
            i: Current bar index.
            lows: Stock lows.
            ma: Stock moving average series.
            slopes: MA slope per bar.

        Returns:
            Stop candidate, or None when trailing is disabled or there is not
            enough history.
        """
        if self.trail_lookback <= 0 or i < self.trail_lookback:
            return None
        if slopes[i] > self.ma_flat_threshold:
            return ma[i] * (1.0 - self.TRAIL_MA_BUFFER)
        return min(lows[i - self.trail_lookback:i])

    def trailing_stop(self, bars: List[dict]) -> Optional[float]:
        """Return the trailing stop the latest weekly bar calls for.

        Args:
            bars: Weekly OHLCV bars, oldest first.

        Returns:
            Stop price before ratcheting, or None without enough history.
        """
        ma = Indicators.sma([float(bar["close"]) for bar in bars], self.ma_period)
        slopes = self._slopes(ma)
        if not slopes or slopes[-1] is None:
            return None
        return self._trail_candidate(len(bars) - 1, [float(bar["low"]) for bar in bars],
                                     ma, slopes)

    def _min_history(self, has_index: bool) -> int:
        """Resolve the minimum bars required before signaling.

        Args:
            has_index: True when index bars were supplied.

        Returns:
            The explicit ``min_history`` when set, otherwise a value derived
            from the MA or RS warm-up periods.
        """
        if self.min_history is not None:
            return self.min_history
        if has_index:
            return max(60, self.rs_period + self.ma_slope_weeks + 2)
        return max(60, self.ma_period + self.ma_slope_weeks + 2)

    @staticmethod
    def _align_bars(bars: List[dict],
                    index_bars: Optional[List[dict]]) -> Tuple[List[dict], Optional[List[dict]]]:
        """Inner-join stock and index bars on their ISO week.

        Weekly bars are stamped with their last trading day, which can differ
        between a stock and its index (holidays, halts), so the join uses the
        week rather than the exact date.

        Args:
            bars: Stock bars, oldest first.
            index_bars: Index bars, or None to skip alignment.

        Returns:
            Tuple of (aligned stock bars, aligned index bars). The index list is
            None when no index bars were supplied.
        """
        if not index_bars:
            return list(bars), None

        def week(bar):
            return tuple(bar["time"].isocalendar())[:2]

        index_by_week = {week(bar): bar for bar in index_bars}
        stock_aligned: List[dict] = []
        index_aligned: List[dict] = []
        for bar in bars:
            match = index_by_week.get(week(bar))
            if match is None:
                continue
            stock_aligned.append(bar)
            index_aligned.append(match)
        return stock_aligned, index_aligned

    @staticmethod
    def _timestamp(bar: dict) -> str:
        """Return the ISO timestamp for a bar.

        Args:
            bar: Bar dict with an optional ``time`` value.

        Returns:
            ISO formatted timestamp, or an empty string when unavailable.
        """
        time = bar.get("time")
        return time.isoformat() if hasattr(time, "isoformat") else ""
