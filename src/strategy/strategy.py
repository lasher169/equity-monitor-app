"""Trading strategy that converts market data into concrete BUY/SELL/HOLD signals.

The strategy combines multiple confirmations before acting:

- RVOL (Relative Volume) spike: current 24h volume vs historical average.
- EMA momentum: EMA-9 vs EMA-13 alignment.
- RSI: overbought/oversold filter.
- MACD: histogram direction as momentum confirmation.
- VWAP: price position relative to the session VWAP.
- Bollinger Bands: mean-reversion context.

A BUY requires volume confirmation plus momentum alignment plus a non-overbought
RSI plus the price to be above a longer trend EMA (e.g. EMA-50). The trend
filter keeps the strategy from buying into choppy, range-bound markets. A SELL
(for holders) requires momentum breakdown or overbought conditions with volume.
Everything else is HOLD.
"""

from typing import List, Dict, Any, Optional
from dataclasses import dataclass, field
from enum import Enum

from .indicators import Indicators
from .risk import RiskManager
from .trend_tracker import TrendTracker, TrendScore


class SignalType(Enum):
    """Possible trading signal outcomes."""
    BUY = "BUY"
    SELL = "SELL"
    HOLD = "HOLD"


@dataclass
class Signal:
    """A single trading signal with supporting evidence."""
    product_id: str
    type: SignalType
    price: float
    timestamp: str
    reasons: List[str] = field(default_factory=list)
    trade_plan: Optional[Dict[str, Any]] = None
    indicators: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        """Serialize the signal for logging or API output."""
        return {
            "product_id": self.product_id,
            "type": self.type.value,
            "price": self.price,
            "timestamp": self.timestamp,
            "reasons": self.reasons,
            "trade_plan": self.trade_plan,
            "indicators": self.indicators,
        }


class TradingStrategy:
    """Evaluates market data and produces trading signals."""

    def __init__(self, risk_manager: Optional[RiskManager] = None,
                 rvol_threshold: float = 1.5,
                 rsi_overbought: float = 70.0,
                 rsi_oversold: float = 30.0,
                 min_history: int = 30,
                 require_volume: bool = True,
                 trend_ema_period: int = 50,
                 min_liquidity_volume_24h: float = 10000000.0,
                 max_position_pct_of_hourly_volume: float = 2.0):
        """Initialize the strategy.

        Args:
            risk_manager: RiskManager for trade planning (created if None).
            rvol_threshold: RVOL multiplier to consider a volume spike (default 1.5).
            rsi_overbought: RSI level considered overbought (default 70).
            rsi_oversold: RSI level considered oversold (default 30).
            min_history: Minimum price points required before signaling (default 30).
            require_volume: If True, require a volume spike for BUY/SELL signals.
                Set False to trade on price momentum alone (useful when volume
                data is not meaningful, e.g. cumulative 24h volume).
            trend_ema_period: Longer EMA period used as a trend filter. BUY
                signals are only allowed when the price is above this EMA.
                Set to 0 to disable the trend filter.
            min_liquidity_volume_24h: Minimum absolute 24h volume (quote
                currency) required for a BUY signal. Prevents signals on
                illiquid coins where a single order can move the price.
            max_position_pct_of_hourly_volume: Maximum position size (as a
                percent of the asset's hourly volume) allowed for a BUY signal.
                Keeps the trade size small relative to the market's liquidity.
        """
        self.risk_manager = risk_manager or RiskManager()
        self.rvol_threshold = rvol_threshold
        self.rsi_overbought = rsi_overbought
        self.rsi_oversold = rsi_oversold
        self.min_history = max(min_history, trend_ema_period if trend_ema_period else 0)
        self.require_volume = require_volume
        self.trend_ema_period = trend_ema_period
        self.min_liquidity_volume_24h = min_liquidity_volume_24h
        self.max_position_pct_of_hourly_volume = max_position_pct_of_hourly_volume
        
        # Trend tracker for continuous trend monitoring
        self.trend_tracker = TrendTracker(ema_period=trend_ema_period or 50)

    def _apply_liquidity_filter(self, signal_type: SignalType, reasons: List[str],
                                 price: float, current_volume: float,
                                 trade_plan: Optional[Dict[str, Any]]) -> tuple:
        """Downgrade a BUY signal to HOLD if the product is too illiquid.

        Two checks are applied:
        1. Absolute 24h volume must be at least `min_liquidity_volume_24h`.
        2. Planned dollar position must be <= `max_position_pct_of_hourly_volume`
           percent of the asset's hourly volume (current_volume / 24).

        Args:
            signal_type: Current signal type.
            reasons: Existing signal reasons.
            price: Current price (used to compute position value if needed).
            current_volume: Current 24h volume in quote currency.
            trade_plan: RiskManager trade plan.

        Returns:
            Tuple of (signal_type, reasons, trade_plan). If the BUY is rejected,
            signal_type becomes HOLD, a rejection reason is appended, and the
            trade plan is cleared.
        """
        if signal_type != SignalType.BUY or trade_plan is None:
            return signal_type, reasons, trade_plan

        if current_volume is None or current_volume <= 0:
            return (
                SignalType.HOLD,
                reasons + ["Missing/zero 24h volume; cannot assess liquidity"],
                None,
            )

        if current_volume < self.min_liquidity_volume_24h:
            return (
                SignalType.HOLD,
                reasons + [
                    f"24h volume ${current_volume:,.0f} below liquidity minimum "
                    f"${self.min_liquidity_volume_24h:,.0f}"
                ],
                None,
            )

        hourly_volume = current_volume / 24.0
        position_value = trade_plan.get("position_value")
        if position_value is None:
            position_value = trade_plan.get("position_size", 0.0) * price

        max_position_value = hourly_volume * (self.max_position_pct_of_hourly_volume / 100.0)
        if position_value > max_position_value:
            pct_of_hourly = (position_value / hourly_volume * 100.0) if hourly_volume > 0 else 0.0
            return (
                SignalType.HOLD,
                reasons + [
                    f"Position ${position_value:,.2f} would be {pct_of_hourly:.1f}% of hourly volume "
                    f"(max {self.max_position_pct_of_hourly_volume:.1f}%)"
                ],
                None,
            )

        return signal_type, reasons, trade_plan

    def evaluate(self, product_id: str, prices: List[float], volumes: List[float],
                 historical_avg_volume: float, current_volume: float,
                 timestamp: str, has_open_buy: bool = False) -> Signal:
        """Evaluate a price/volume series and produce a signal.

        Args:
            product_id: The crypto product identifier.
            prices: Price series (oldest first).
            volumes: Volume series aligned with prices.
            historical_avg_volume: Historical average 24h volume for RVOL.
            current_volume: Current 24h volume.
            timestamp: ISO timestamp for the signal.
            has_open_buy: True if there is an active BUY recommendation for this
                product that has not yet been closed by a SELL. When True, a SELL
                signal is allowed; when False, SELL is suppressed (only sell what
                was previously recommended to buy).

        Returns:
            A Signal with type, reasons, indicators, and optional trade plan.
        """
        if len(prices) < self.min_history:
            return Signal(
                product_id=product_id,
                type=SignalType.HOLD,
                price=prices[-1] if prices else 0.0,
                timestamp=timestamp,
                reasons=[f"Insufficient history ({len(prices)}/{self.min_history} points)"],
            )

        price = prices[-1]
        indicators = self._compute_indicators(prices, volumes)
        reasons: List[str] = []

        rvol = self._rvol(current_volume, historical_avg_volume)
        indicators["rvol"] = rvol

        ema9 = indicators["ema_9"][-1]
        ema13 = indicators["ema_13"][-1]
        ema_trend = indicators["ema_trend"][-1] if indicators["ema_trend"] else None
        rsi = indicators["rsi"][-1]
        macd_hist = indicators["macd_histogram"][-1]
        vwap = indicators["vwap"][-1]
        upper_bb = indicators["bollinger_upper"][-1]
        lower_bb = indicators["bollinger_lower"][-1]

        ema_bullish = ema9 > ema13
        ema_bearish = ema9 < ema13
        trend_active = self.trend_ema_period > 0 and ema_trend is not None
        trend_bullish = not trend_active or (price > ema_trend)
        volume_spike = rvol >= self.rvol_threshold
        rsi_overbought = rsi is not None and rsi >= self.rsi_overbought
        rsi_oversold = rsi is not None and rsi <= self.rsi_oversold
        macd_bullish = macd_hist is not None and macd_hist > 0
        macd_bearish = macd_hist is not None and macd_hist < 0
        above_vwap = vwap is not None and price > vwap
        below_vwap = vwap is not None and price < vwap
        near_lower_bb = lower_bb is not None and price <= lower_bb * 1.01
        near_upper_bb = upper_bb is not None and price >= upper_bb * 0.99

        signal_type = SignalType.HOLD

        # When volume is not required, treat the volume-spike gate as satisfied.
        vol_ok = volume_spike or not self.require_volume

        # BUY: volume spike + bullish momentum + not overbought + established uptrend.
        # Only open a new position if we are not already holding one; otherwise we
        # would stack multiple BUYs on the same product before the first SELL closes it.
        if not has_open_buy and vol_ok and ema_bullish and macd_bullish and not rsi_overbought and trend_bullish:
            signal_type = SignalType.BUY
            if volume_spike:
                reasons.append(f"RVOL {rvol:.2f}x volume spike")
            reasons.append("EMA-9 above EMA-13 (bullish momentum)")
            reasons.append("MACD histogram positive")
            if trend_active:
                reasons.append(f"Price above EMA-{self.trend_ema_period} (trend filter)")
            if rsi_oversold:
                reasons.append(f"RSI {rsi:.1f} oversold (mean-reversion tailwind)")
            if above_vwap:
                reasons.append("Price above session VWAP")
            if near_lower_bb:
                reasons.append("Price near lower Bollinger Band")

        # SELL (for holders): momentum breakdown or overbought with volume.
        # Only allowed if we previously recommended a BUY for this product.
        elif has_open_buy and ((ema_bearish and macd_bearish) or (rsi_overbought and vol_ok)):
            signal_type = SignalType.SELL
            if ema_bearish and macd_bearish:
                reasons.append("EMA-9 below EMA-13 (bearish momentum)")
                reasons.append("MACD histogram negative")
            if rsi_overbought and vol_ok:
                reasons.append(f"RSI {rsi:.1f} overbought with RVOL {rvol:.2f}x")
            if below_vwap:
                reasons.append("Price below session VWAP")
            if near_upper_bb:
                reasons.append("Price near upper Bollinger Band")
        elif not has_open_buy and ((ema_bearish and macd_bearish) or (rsi_overbought and vol_ok)):
            reasons.append("Bearish setup but no open BUY - SELL suppressed (only sell what was bought)")

        # HOLD with context when conditions are partial.
        else:
            if vol_ok and ema_bullish and macd_bullish and not rsi_overbought and not trend_bullish:
                reasons.append(f"Momentum bullish but price below EMA-{self.trend_ema_period} (trend filter)")
            elif vol_ok and ema_bullish:
                reasons.append("Bullish EMA but MACD not confirmed")
            elif vol_ok and ema_bearish:
                reasons.append("Bearish EMA - watch for breakdown")
            elif rsi_overbought:
                reasons.append(f"RSI {rsi:.1f} overbought but no volume confirmation")
            elif rsi_oversold:
                reasons.append(f"RSI {rsi:.1f} oversold but no volume confirmation")
            else:
                reasons.append("No strong confluence of signals")

        trade_plan = None
        if signal_type in (SignalType.BUY, SignalType.SELL):
            atr = indicators["atr"][-1] if indicators["atr"][-1] else 0.0
            direction = "long" if signal_type == SignalType.BUY else "short"
            trade_plan = self.risk_manager.plan_trade(price, atr, direction)
            if not self.risk_manager.validate_plan(trade_plan):
                trade_plan = None

        signal_type, reasons, trade_plan = self._apply_liquidity_filter(
            signal_type, reasons, price, current_volume, trade_plan
        )

        # Compute continuous trend score for monitoring
        trend_score = self.trend_tracker.compute_trend_score(prices, volumes)
        indicators["trend_score"] = trend_score
        indicators["trend_strength"] = trend_score.strength
        indicators["trend_direction"] = trend_score.direction
        indicators["trend_duration"] = trend_score.duration_bars

        return Signal(
            product_id=product_id,
            type=signal_type,
            price=price,
            timestamp=timestamp,
            reasons=reasons,
            trade_plan=trade_plan,
            indicators=indicators,
        )

    def _compute_indicators(self, prices: List[float], volumes: List[float]) -> Dict[str, Any]:
        """Compute all indicators used by the strategy.

        Args:
            prices: Price series (oldest first).
            volumes: Volume series aligned with prices.

        Returns:
            Dict of indicator series (each aligned with input).
        """
        ema9 = Indicators.ema(prices, 9)
        ema13 = Indicators.ema(prices, 13)
        ema_trend = Indicators.ema(prices, self.trend_ema_period) if self.trend_ema_period else []
        rsi = Indicators.rsi(prices, 14)
        macd_line, signal_line, histogram = Indicators.macd(prices)
        upper_bb, middle_bb, lower_bb = Indicators.bollinger_bands(prices)
        atr = Indicators.atr(prices, prices, prices, 14)
        vwap = Indicators.vwap(prices, volumes)

        return {
            "ema_9": ema9,
            "ema_13": ema13,
            "ema_trend": ema_trend,
            "rsi": rsi,
            "macd_line": macd_line,
            "macd_signal": signal_line,
            "macd_histogram": histogram,
            "bollinger_upper": upper_bb,
            "bollinger_middle": middle_bb,
            "bollinger_lower": lower_bb,
            "atr": atr,
            "vwap": vwap,
        }

    def evaluate_series(self, product_id: str, prices: List[float], volumes: List[float],
                        historical_avg_volume: float) -> List[Signal]:
        """Evaluate a full price series efficiently for backtesting.

        Precomputes all indicator arrays once, then evaluates each bar using
        the precomputed values. This is O(n) instead of the O(n^2) of calling
        evaluate() per bar, making backtests over large histories feasible.

        Args:
            product_id: The crypto product identifier.
            prices: Price series (oldest first).
            volumes: Volume series aligned with prices.
            historical_avg_volume: Historical average volume for RVOL.

        Returns:
            List of Signals, one per bar (HOLD for bars with insufficient history).
        """
        n = len(prices)
        if n == 0:
            return []

        indicators = self._compute_indicators(prices, volumes)
        signals: List[Signal] = []

        for i in range(n):
            if i < self.min_history:
                signals.append(Signal(
                    product_id=product_id,
                    type=SignalType.HOLD,
                    price=prices[i],
                    timestamp="",
                    reasons=[f"Insufficient history ({i}/{self.min_history} points)"],
                ))
                continue

            price = prices[i]
            current_volume = volumes[i]
            rvol = self._rvol(current_volume, historical_avg_volume)

            ema9 = indicators["ema_9"][i]
            ema13 = indicators["ema_13"][i]
            ema_trend = indicators["ema_trend"][i] if indicators["ema_trend"] else None
            rsi = indicators["rsi"][i]
            macd_hist = indicators["macd_histogram"][i]
            vwap = indicators["vwap"][i]
            upper_bb = indicators["bollinger_upper"][i]
            lower_bb = indicators["bollinger_lower"][i]

            ema_bullish = ema9 > ema13
            ema_bearish = ema9 < ema13
            trend_active = self.trend_ema_period > 0 and ema_trend is not None
            trend_bullish = not trend_active or (price > ema_trend)
            volume_spike = rvol >= self.rvol_threshold
            rsi_overbought = rsi is not None and rsi >= self.rsi_overbought
            rsi_oversold = rsi is not None and rsi <= self.rsi_oversold
            macd_bullish = macd_hist is not None and macd_hist > 0
            macd_bearish = macd_hist is not None and macd_hist < 0
            above_vwap = vwap is not None and price > vwap
            below_vwap = vwap is not None and price < vwap
            near_lower_bb = lower_bb is not None and price <= lower_bb * 1.01
            near_upper_bb = upper_bb is not None and price >= upper_bb * 0.99

            signal_type = SignalType.HOLD
            reasons: List[str] = []

            # When volume is not required, treat the volume-spike gate as satisfied.
            vol_ok = volume_spike or not self.require_volume

            if vol_ok and ema_bullish and macd_bullish and not rsi_overbought and trend_bullish:
                signal_type = SignalType.BUY
                if volume_spike:
                    reasons.append(f"RVOL {rvol:.2f}x volume spike")
                reasons.append("EMA-9 above EMA-13 (bullish momentum)")
                reasons.append("MACD histogram positive")
                if trend_active:
                    reasons.append(f"Price above EMA-{self.trend_ema_period} (trend filter)")
                if rsi_oversold:
                    reasons.append(f"RSI {rsi:.1f} oversold (mean-reversion tailwind)")
                if above_vwap:
                    reasons.append("Price above session VWAP")
                if near_lower_bb:
                    reasons.append("Price near lower Bollinger Band")
            elif (ema_bearish and macd_bearish) or (rsi_overbought and vol_ok):
                signal_type = SignalType.SELL
                if ema_bearish and macd_bearish:
                    reasons.append("EMA-9 below EMA-13 (bearish momentum)")
                    reasons.append("MACD histogram negative")
                if rsi_overbought and vol_ok:
                    reasons.append(f"RSI {rsi:.1f} overbought with RVOL {rvol:.2f}x")
                if below_vwap:
                    reasons.append("Price below session VWAP")
                if near_upper_bb:
                    reasons.append("Price near upper Bollinger Band")
            else:
                if vol_ok and ema_bullish and macd_bullish and not rsi_overbought and not trend_bullish:
                    reasons.append(f"Momentum bullish but price below EMA-{self.trend_ema_period} (trend filter)")
                elif vol_ok and ema_bullish:
                    reasons.append("Bullish EMA but MACD not confirmed")
                elif vol_ok and ema_bearish:
                    reasons.append("Bearish EMA - watch for breakdown")
                elif rsi_overbought:
                    reasons.append(f"RSI {rsi:.1f} overbought but no volume confirmation")
                elif rsi_oversold:
                    reasons.append(f"RSI {rsi:.1f} oversold but no volume confirmation")
                else:
                    reasons.append("No strong confluence of signals")

            trade_plan = None
            if signal_type in (SignalType.BUY, SignalType.SELL):
                atr = indicators["atr"][i] if indicators["atr"][i] else 0.0
                direction = "long" if signal_type == SignalType.BUY else "short"
                trade_plan = self.risk_manager.plan_trade(price, atr, direction)
                if not self.risk_manager.validate_plan(trade_plan):
                    trade_plan = None

            signals.append(Signal(
                product_id=product_id,
                type=signal_type,
                price=price,
                timestamp="",
                reasons=reasons,
                trade_plan=trade_plan,
            ))

        return signals

    @staticmethod
    def _rvol(current_volume: float, historical_avg_volume: float) -> float:
        """Compute Relative Volume ratio.

        Args:
            current_volume: Current 24h volume.
            historical_avg_volume: Historical average 24h volume.

        Returns:
            RVOL ratio (0.0 if no historical baseline).
        """
        if historical_avg_volume <= 0:
            return 0.0
        return current_volume / historical_avg_volume
