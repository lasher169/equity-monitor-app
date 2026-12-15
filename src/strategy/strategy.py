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
