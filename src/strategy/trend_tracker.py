"""Continuous trend tracking module.

Provides trend strength scoring, lifecycle tracking, and multi-timeframe
comparison for monitoring trends over time rather than just detecting
entry/exit points.
"""

from typing import List, Dict, Any, Optional
from dataclasses import dataclass, field
from enum import Enum
from datetime import datetime

from .indicators import Indicators


class TrendPhase(Enum):
    """Trend lifecycle phases."""
    FORMING = "FORMING"      # Early trend formation
    ESTABLISHED = "ESTABLISHED"  # Strong, persistent trend
    WEAKENING = "WEAKENING"   # Momentum declining
    BREAKING = "BREAKING"    # Trend collapsing
    REVERSAL = "REVERSAL"    # Direction changing


@dataclass
class TrendScore:
    """Continuous trend strength metric."""
    score: float  # -100 to +100 (negative = bearish, positive = bullish)
    strength: str  # "weak", "moderate", "strong"
    direction: str  # "bullish", "bearish", "neutral"
    duration_bars: int  # How long the trend has persisted
    slope: float  # EMA slope (rate of change)
    confidence: float  # 0.0 to 1.0 (confidence in trend direction)


@dataclass
class TrendLifecycleEvent:
    """A trend phase transition event."""
    timestamp: str
    from_phase: TrendPhase
    to_phase: TrendPhase
    reason: str
    score_change: float  # Change in trend score at transition


class TrendTracker:
    """Tracks continuous trend strength and lifecycle."""

    def __init__(self, ema_period: int = 50, slope_window: int = 10,
                 confidence_threshold: float = 0.7):
        """Initialize the trend tracker.

        Args:
            ema_period: EMA period for trend calculation (default 50).
            slope_window: Number of bars to compute slope over (default 10).
            confidence_threshold: Minimum confidence for strong trend (default 0.7).
        """
        self.ema_period = ema_period
        self.slope_window = slope_window
        self.confidence_threshold = confidence_threshold
        self.lifecycle_history: List[TrendLifecycleEvent] = []

    def compute_trend_score(self, prices: List[float], volumes: List[float]) -> TrendScore:
        """Compute continuous trend score from price series.

        Args:
            prices: Price series (oldest first).
            volumes: Volume series aligned with prices.

        Returns:
            TrendScore with strength, direction, duration, slope, confidence.
        """
        if len(prices) < self.ema_period + self.slope_window:
            return TrendScore(0.0, "weak", "neutral", 0, 0.0, 0.0)

        ema = Indicators.ema(prices, self.ema_period)
        
        # Compute EMA slope over the last slope_window bars
        recent_ema = ema[-self.slope_window:]
        if len(recent_ema) < 2:
            slope = 0.0
        else:
            slope = (recent_ema[-1] - recent_ema[0]) / self.slope_window

        # Trend score combines EMA position, slope, and volume confirmation
        current_price = prices[-1]
        current_ema = ema[-1]
        
        # Base score on price vs EMA relationship
        if current_price > current_ema:
            base_score = 50.0
        else:
            base_score = -50.0

        # Add slope contribution (higher slope = stronger trend)
        slope_score = min(abs(slope) * 20, 30.0)  # Cap at 30 points

        # Volume confirmation adds confidence
        avg_volume = sum(volumes[-self.slope_window:]) / len(volumes[-self.slope_window:]) if volumes else 0.0
        current_volume = volumes[-1] if volumes else 0.0
        volume_ratio = current_volume / avg_volume if avg_volume > 0 else 0.0
        volume_score = min(volume_ratio * 10, 20.0)  # Cap at 20 points

        total_score = base_score + slope_score + volume_score

        # Determine direction and strength
        direction = "bullish" if total_score > 0 else "bearish" if total_score < 0 else "neutral"
        
        strength = "weak"
        if abs(total_score) > 60:
            strength = "strong"
        elif abs(total_score) > 30:
            strength = "moderate"

        # Confidence based on consistency over the window
        consistent_bars = sum(1 for i in range(len(prices) - self.slope_window, len(prices)) 
                              if prices[i] > ema[i]) if len(prices) >= self.ema_period else 0
        confidence = min(consistent_bars / self.slope_window, 1.0)

        # Duration: count consecutive bars in current direction
        duration = 0
        for i in range(len(prices) - 1, 0, -1):
            if (prices[i] > ema[i]) == (prices[-1] > ema[-1]):
                duration += 1
            else:
                break

        return TrendScore(total_score, strength, direction, duration, slope, confidence)

    def track_lifecycle(self, prices: List[float], timestamp: str) -> Optional[TrendLifecycleEvent]:
        """Track trend phase transitions.

        Args:
            prices: Price series (oldest first).
            timestamp: ISO timestamp for the current bar.

        Returns:
            TrendLifecycleEvent if a phase transition occurred, None otherwise.
        """
        score = self.compute_trend_score(prices, [])
        
        # Determine current phase based on score and confidence
        current_phase = self._classify_phase(score)
        
        # Check if we've transitioned from the last recorded phase
        if self.lifecycle_history:
            last_event = self.lifecycle_history[-1]
            last_phase = last_event.to_phase
            
            if last_phase != current_phase:
                score_change = score.score - last_event.score_change  # Approximate change
                reason = self._generate_transition_reason(last_phase, current_phase, score)
                
                event = TrendLifecycleEvent(timestamp, last_phase, current_phase, reason, score_change)
                self.lifecycle_history.append(event)
                return event
        
        return None

    def _classify_phase(self, score: TrendScore) -> TrendPhase:
        """Classify the current trend phase.

        Args:
            score: Current TrendScore.

        Returns:
            The current TrendPhase.
        """
        if score.confidence < self.confidence_threshold:
            return TrendPhase.FORMING
        
        if score.strength == "strong" and score.direction != "neutral":
            return TrendPhase.ESTABLISHED
        
        if score.strength == "moderate":
            return TrendPhase.WEAKENING
        
        if score.strength == "weak":
            return TrendPhase.BREAKING
        
        return TrendPhase.REVERSAL

    def _generate_transition_reason(self, old_phase: TrendPhase, new_phase: TrendPhase, 
                                    score: TrendScore) -> str:
        """Generate a human-readable transition reason.

        Args:
            old_phase: Previous phase.
            new_phase: Current phase.
            score: Current TrendScore.

        Returns:
            Reason string explaining the transition.
        """
        if old_phase == TrendPhase.FORMING and new_phase == TrendPhase.ESTABLISHED:
            return f"Trend strengthened to {score.strength} with confidence {score.confidence:.2f}"
        
        if old_phase == TrendPhase.ESTABLISHED and new_phase == TrendPhase.WEAKENING:
            return f"Trend momentum declining (score {score.score:.1f}, strength {score.strength})"
        
        if old_phase == TrendPhase.WEAKENING and new_phase == TrendPhase.BREAKING:
            return f"Trend collapsing (confidence {score.confidence:.2f} below threshold)"
        
        if old_phase == TrendPhase.BREAKING and new_phase == TrendPhase.REVERSAL:
            return f"Direction reversing to {score.direction}"
        
        return f"Phase transition from {old_phase.value} to {new_phase.value}"

    def compare_timeframes(self, prices_1h: List[float], prices_4h: List[float], 
                           prices_daily: List[float]) -> Dict[str, Any]:
        """Compare trend strength across multiple timeframes.

        Args:
            prices_1h: 1-hour price series.
            prices_4h: 4-hour price series.
            prices_daily: Daily price series.

        Returns:
            Dict with trend scores for each timeframe and alignment assessment.
        """
        score_1h = self.compute_trend_score(prices_1h, [])
        score_4h = self.compute_trend_score(prices_4h, [])
        score_daily = self.compute_trend_score(prices_daily, [])
        
        # Check alignment between timeframes
        alignment = "aligned"
        if (score_1h.direction != score_4h.direction) or (score_4h.direction != score_daily.direction):
            alignment = "misaligned"
        
        return {
            "scores": {
                "1h": score_1h,
                "4h": score_4h,
                "daily": score_daily,
            },
            "alignment": alignment,
            "consensus": self._compute_consensus(score_1h, score_4h, score_daily),
        }

    def _compute_consensus(self, score_1h: TrendScore, score_4h: TrendScore, 
                           score_daily: TrendScore) -> str:
        """Compute trend consensus across timeframes.

        Args:
            score_1h, score_4h, score_daily: TrendScores for each timeframe.

        Returns:
            Consensus string ("bullish", "bearish", "mixed", "neutral").
        """
        directions = [score_1h.direction, score_4h.direction, score_daily.direction]
        
        if all(d == "bullish" for d in directions):
            return "bullish"
        if all(d == "bearish" for d in directions):
            return "bearish"
        if len(set(directions)) > 1:
            return "mixed"
        return "neutral"

    def get_lifecycle_summary(self) -> Dict[str, Any]:
        """Get summary of trend lifecycle history.

        Returns:
            Dict with phase transitions, current phase, and trend duration.
        """
        if not self.lifecycle_history:
            return {
                "transitions": [],
                "current_phase": None,
                "total_duration": 0,
            }
        
        # Count transitions by type
        transition_counts = {}
        for event in self.lifecycle_history:
            key = f"{event.from_phase.value} -> {event.to_phase.value}"
            transition_counts[key] = transition_counts.get(key, 0) + 1
        
        return {
            "transitions": list(transition_counts.items()),
            "current_phase": self.lifecycle_history[-1].to_phase if self.lifecycle_history else None,
            "total_duration": len(self.lifecycle_history),
        }