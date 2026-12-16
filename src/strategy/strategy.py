"""Signal dataclasses and enums shared by the strategy modules.

A strategy evaluates a bar series and emits one `Signal` per bar. The signal
carries the outcome (`SignalType`), the price it was produced at, the reasons
behind it, an optional trade plan and the indicator values that supported it.
"""

from typing import List, Dict, Any, Optional
from dataclasses import dataclass, field
from enum import Enum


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


def buy_stop_fill(bar: dict, trigger: float, limit: float) -> Optional[float]:
    """Return the price at which a buy-stop-limit order fills inside a bar.

    Args:
        bar: OHLCV bar dict in which the order is live.
        trigger: Price that activates the order.
        limit: Highest price the order may pay.

    Returns:
        Fill price before slippage, or None when the order does not fill.
    """
    open_price, high, low = float(bar["open"]), float(bar["high"]), float(bar["low"])
    if high < trigger:
        return None
    if open_price <= limit:
        return max(open_price, trigger)
    # Gapped over the limit: fills only if the price comes back to it.
    return limit if low <= limit else None
