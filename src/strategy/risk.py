"""Risk management for the trading signal engine.

Computes position sizing, stop-loss, and take-profit levels from a fixed
risk-per-trade budget and the current volatility (ATR). This keeps every
trade's downside bounded regardless of the entry price.
"""

from typing import Dict, Any, Optional


class RiskManager:
    """Calculates position size and protective levels for a trade."""

    def __init__(self, account_balance: float = 10000.0,
                 risk_per_trade_pct: float = 1.0,
                 atr_stop_multiplier: float = 2.0,
                 atr_target_multiplier: float = 3.0,
                 max_position_pct: float = 20.0):
        """Initialize the risk manager.

        Args:
            account_balance: Total account value in quote currency (default 10000).
            risk_per_trade_pct: Max % of account risked per trade (default 1.0).
            atr_stop_multiplier: Stop distance as multiple of ATR (default 2.0).
            atr_target_multiplier: Take-profit distance as multiple of ATR (default 3.0).
            max_position_pct: Max % of account allocated to a single position (default 20.0).
        """
        self.account_balance = account_balance
        self.risk_per_trade_pct = risk_per_trade_pct
        self.atr_stop_multiplier = atr_stop_multiplier
        self.atr_target_multiplier = atr_target_multiplier
        self.max_position_pct = max_position_pct

    def plan_trade(self, entry_price: float, atr: float, direction: str = "long") -> Dict[str, Any]:
        """Build a full trade plan for a given entry.

        Args:
            entry_price: Proposed entry price.
            atr: Current Average True Range (volatility).
            direction: 'long' (buy) or 'short' (sell).

        Returns:
            Dict with position_size, stop_loss, take_profit, risk_amount,
            risk_reward_ratio, and max_position_value.
        """
        if entry_price <= 0 or atr <= 0:
            return {
                "position_size": 0.0,
                "stop_loss": None,
                "take_profit": None,
                "risk_amount": 0.0,
                "risk_reward_ratio": 0.0,
                "max_position_value": 0.0,
                "error": "entry_price and atr must be positive",
            }

        stop_distance = atr * self.atr_stop_multiplier
        target_distance = atr * self.atr_target_multiplier

        if direction == "long":
            stop_loss = entry_price - stop_distance
            take_profit = entry_price + target_distance
        else:
            stop_loss = entry_price + stop_distance
            take_profit = entry_price - target_distance

        risk_per_unit = abs(entry_price - stop_loss)
        reward_per_unit = abs(take_profit - entry_price)

        risk_amount = self.account_balance * (self.risk_per_trade_pct / 100.0)
        max_position_value = self.account_balance * (self.max_position_pct / 100.0)

        if risk_per_unit <= 0:
            return {
                "position_size": 0.0,
                "stop_loss": stop_loss,
                "take_profit": take_profit,
                "risk_amount": risk_amount,
                "risk_reward_ratio": 0.0,
                "max_position_value": max_position_value,
                "error": "risk_per_unit is zero",
            }

        position_size = risk_amount / risk_per_unit
        position_value = position_size * entry_price

        # Cap position size by the max allocation rule.
        if position_value > max_position_value:
            position_size = max_position_value / entry_price
            position_value = position_size * entry_price

        risk_reward_ratio = reward_per_unit / risk_per_unit

        return {
            "position_size": position_size,
            "stop_loss": stop_loss,
            "take_profit": take_profit,
            "risk_amount": risk_amount,
            "risk_reward_ratio": risk_reward_ratio,
            "max_position_value": max_position_value,
            "position_value": position_value,
        }

    def size_from_stop(self, entry_price: float, stop_price: float,
                       direction: str = "long") -> Dict[str, Any]:
        """Size a position from a structural stop price.

        Unlike plan_trade, which derives the stop from an ATR multiple, this
        takes the stop level directly (for example the low of a Weinstein base)
        and sizes the position so that a stop-out costs exactly the risk budget.

        Args:
            entry_price: Proposed entry price.
            stop_price: Structural stop level (base low for a long).
            direction: 'long' (buy) or 'short' (sell).

        Returns:
            Dict with position_size, stop_loss, take_profit, risk_amount,
            risk_per_unit, risk_reward_ratio, max_position_value and
            position_value. Invalid inputs return position_size 0.0 and an
            ``error`` key.
        """
        risk_amount = self.account_balance * (self.risk_per_trade_pct / 100.0)
        max_position_value = self.account_balance * (self.max_position_pct / 100.0)

        if entry_price <= 0 or stop_price <= 0:
            return {
                "position_size": 0.0,
                "stop_loss": None,
                "take_profit": None,
                "risk_amount": 0.0,
                "risk_per_unit": 0.0,
                "risk_reward_ratio": 0.0,
                "max_position_value": 0.0,
                "position_value": 0.0,
                "error": "entry_price and stop_price must be positive",
            }

        # The stop must sit on the losing side of the entry.
        if direction == "long" and stop_price >= entry_price:
            return {
                "position_size": 0.0,
                "stop_loss": None,
                "take_profit": None,
                "risk_amount": 0.0,
                "risk_per_unit": 0.0,
                "risk_reward_ratio": 0.0,
                "max_position_value": 0.0,
                "position_value": 0.0,
                "error": "stop_price must be below entry_price for a long",
            }
        if direction != "long" and stop_price <= entry_price:
            return {
                "position_size": 0.0,
                "stop_loss": None,
                "take_profit": None,
                "risk_amount": 0.0,
                "risk_per_unit": 0.0,
                "risk_reward_ratio": 0.0,
                "max_position_value": 0.0,
                "position_value": 0.0,
                "error": "stop_price must be above entry_price for a short",
            }

        risk_per_unit = abs(entry_price - stop_price)
        position_size = risk_amount / risk_per_unit
        position_value = position_size * entry_price

        # Cap position size by the max allocation rule.
        if position_value > max_position_value:
            position_size = max_position_value / entry_price
            position_value = position_size * entry_price

        # Target distance keeps the configured reward:risk ratio.
        reward_per_unit = risk_per_unit * (self.atr_target_multiplier / self.atr_stop_multiplier)
        if direction == "long":
            take_profit = entry_price + reward_per_unit
        else:
            take_profit = entry_price - reward_per_unit

        return {
            "position_size": position_size,
            "stop_loss": stop_price,
            "take_profit": take_profit,
            "risk_amount": risk_amount,
            "risk_per_unit": risk_per_unit,
            "risk_reward_ratio": self.atr_target_multiplier / self.atr_stop_multiplier,
            "max_position_value": max_position_value,
            "position_value": position_value,
        }

    def validate_plan(self, plan: Dict[str, Any]) -> bool:
        """Check whether a trade plan is executable.

        Args:
            plan: Output of plan_trade.

        Returns:
            True if the plan has a positive position size and a sane risk/reward.
        """
        if plan.get("error"):
            return False
        if plan.get("position_size", 0.0) <= 0:
            return False
        if plan.get("risk_reward_ratio", 0.0) < 1.0:
            return False
        return True
