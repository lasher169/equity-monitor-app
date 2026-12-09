"""Weinstein Stage Analysis trend-following strategy.

Implements Stan Weinstein's four-stage framework adapted for crypto:

- Stage 1 (Base/Accumulation): price below a flattening long EMA. No trade.
- Stage 2 (Advancing): price above a rising long EMA. The only place to buy.
- Stage 3 (Top/Distribution): price above a flattening long EMA. No new buys.
- Stage 4 (Declining): price below a falling long EMA. The only place to short.

Entry is a base breakout: price breaks above the highest high of the recent
consolidation (the base) on above-average volume, while in Stage 2. This
produces few, high-conviction trades rather than constant churning.

The strategy exposes evaluate_series() so it plugs into the existing
Backtester, which handles stop-loss/take-profit, cooldown, and fees.
"""

from typing import List, Dict, Any, Optional
from dataclasses import dataclass, field
from enum import Enum

from .indicators import Indicators
from .risk import RiskManager
from .strategy import Signal, SignalType
from .trend_tracker import TrendTracker, TrendPhase


class Stage(Enum):
    """Weinstein market stages."""
    STAGE_1 = "STAGE_1"  # Base / accumulation
    STAGE_2 = "STAGE_2"  # Advancing / markup (buy zone)
    STAGE_3 = "STAGE_3"  # Top / distribution
    STAGE_4 = "STAGE_4"  # Declining / markdown (short zone)


class WeinsteinStrategy:
    """Weinstein Stage Analysis trend-following strategy."""

    def __init__(self, risk_manager: Optional[RiskManager] = None,
                 trend_ema_period: int = 50,
                 base_lookback: int = 20,
                 volume_mult: float = 1.5,
                 min_history: int = 60,
                 reward_risk: float = 2.0,
                 stage_confirm_bars: int = 3):
        """Initialize the Weinstein strategy.

        Args:
            risk_manager: RiskManager for trade planning (created if None).
            trend_ema_period: Long EMA period for the trend filter (default 50).
            base_lookback: Bars used to define the consolidation base (default 20).
            volume_mult: Volume breakout threshold as multiple of average (default 1.5).
            min_history: Minimum bars required before signaling (default 60).
            reward_risk: Take-profit distance as multiple of stop distance (default 2.0).
            stage_confirm_bars: Consecutive bars the stage must hold before a
                breakout is valid (reduces whipsaw in choppy markets).
        """
        self.risk_manager = risk_manager or RiskManager()
        self.trend_ema_period = trend_ema_period
        self.base_lookback = base_lookback
        self.volume_mult = volume_mult
        self.min_history = min_history
        self.reward_risk = reward_risk
        self.stage_confirm_bars = stage_confirm_bars
        
        # Trend tracker for lifecycle monitoring
        self.trend_tracker = TrendTracker(ema_period=trend_ema_period)

    def _classify_stage(self, price: float, ema: float, ema_prev: float) -> Stage:
        """Classify the current Weinstein stage.

        Args:
            price: Current price.
            ema: Current long EMA value.
            ema_prev: Previous long EMA value.

        Returns:
            The current Stage.
        """
        if price > ema and ema > ema_prev:
            return Stage.STAGE_2
        if price < ema and ema < ema_prev:
            return Stage.STAGE_4
        if price > ema:
            return Stage.STAGE_3
        return Stage.STAGE_1

    def evaluate_series(self, product_id: str, prices: List[float], volumes: List[float],
                        historical_avg_volume: float) -> List[Signal]:
        """Evaluate a full price series, producing signals per bar.

        Args:
            product_id: The crypto product identifier.
            prices: Price series (oldest first).
            volumes: Volume series aligned with prices.
            historical_avg_volume: Historical average volume (unused; volume
                breakout uses the rolling average of the series).

        Returns:
            List of Signals, one per bar.
        """
        n = len(prices)
        if n == 0:
            return []

        ema = Indicators.ema(prices, self.trend_ema_period)
        signals: List[Signal] = []

        # Track consecutive bars each stage has held to reduce whipsaw.
        stage_streak: Dict[Stage, int] = {s: 0 for s in Stage}

        for i in range(n):
            if i < self.min_history:
                signals.append(Signal(
                    product_id=product_id,
                    type=SignalType.HOLD,
                    price=prices[i],
                    timestamp="",
                    reasons=[f"Insufficient history ({i}/{self.min_history} bars)"],
                ))
                continue

            price = prices[i]
            ema_now = ema[i]
            ema_prev = ema[i - 1]
            stage = self._classify_stage(price, ema_now, ema_prev)

            # Update the streak for the current stage.
            for s in Stage:
                stage_streak[s] = stage_streak[s] + 1 if s == stage else 0
            stage_confirmed = stage_streak[stage] >= self.stage_confirm_bars

            # Rolling base high/low over the lookback window (excluding current bar).
            window = prices[i - self.base_lookback:i]
            base_high = max(window)
            base_low = min(window)

            # Rolling average volume over the lookback window.
            vol_window = volumes[i - self.base_lookback:i]
            avg_volume = sum(vol_window) / len(vol_window) if vol_window else 0.0
            vol_breakout = avg_volume > 0 and volumes[i] >= self.volume_mult * avg_volume

            signal_type = SignalType.HOLD
            reasons: List[str] = []

            if stage == Stage.STAGE_2 and stage_confirmed and price > base_high and vol_breakout:
                signal_type = SignalType.BUY
                reasons.append(f"Stage 2 uptrend confirmed {stage_streak[stage]} bars (price {price:.2f} > EMA {ema_now:.2f})")
                reasons.append(f"Base breakout above {base_high:.2f} on {self.volume_mult:.1f}x volume")
            elif stage == Stage.STAGE_4 and stage_confirmed and price < base_low and vol_breakout:
                signal_type = SignalType.SELL
                reasons.append(f"Stage 4 downtrend confirmed {stage_streak[stage]} bars (price {price:.2f} < EMA {ema_now:.2f})")
                reasons.append(f"Base breakdown below {base_low:.2f} on {self.volume_mult:.1f}x volume")
            else:
                reasons.append(f"Stage {stage.value[-1]} (confirmed={stage_confirmed}) - no breakout setup")

            trade_plan = None
            if signal_type in (SignalType.BUY, SignalType.SELL):
                trade_plan = self._build_trade_plan(price, base_high, base_low, signal_type)

            # Track trend lifecycle for this bar
            trend_score = self.trend_tracker.compute_trend_score(prices[:i+1], volumes[:i+1])
            
            signals.append(Signal(
                product_id=product_id,
                type=signal_type,
                price=price,
                timestamp="",
                reasons=reasons,
                trade_plan=trade_plan,
                indicators={"trend_score": trend_score},
            ))

        return signals

    def _build_trade_plan(self, price: float, base_high: float, base_low: float,
                          signal_type: SignalType) -> Optional[Dict[str, Any]]:
        """Build a trade plan with structural stop and reward:risk target.

        Args:
            price: Entry price.
            base_high: Recent base high (for long stop reference).
            base_low: Recent base low (for short stop reference).
            signal_type: BUY or SELL.

        Returns:
            Trade plan dict, or None if invalid.
        """
        if signal_type == SignalType.BUY:
            stop_loss = base_low
            stop_distance = price - stop_loss
            if stop_distance <= 0:
                return None
            take_profit = price + stop_distance * self.reward_risk
        else:
            stop_loss = base_high
            stop_distance = stop_loss - price
            if stop_distance <= 0:
                return None
            take_profit = price - stop_distance * self.reward_risk

        # Size the position from the structural stop distance. plan_trade derives
        # its stop from atr * atr_stop_multiplier, so back out the ATR that yields
        # our structural stop; the stop/target are then overridden below.
        atr_for_sizing = stop_distance / self.risk_manager.atr_stop_multiplier
        plan = self.risk_manager.plan_trade(price, atr_for_sizing, "long" if signal_type == SignalType.BUY else "short")
        if not self.risk_manager.validate_plan(plan):
            return None

        plan["stop_loss"] = stop_loss
        plan["take_profit"] = take_profit
        plan["risk_reward_ratio"] = self.reward_risk
        return plan
