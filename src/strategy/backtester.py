"""Backtester for validating the trading strategy against historical data.

Walks through a price/volume series bar by bar, generating signals and
simulating fills at the next bar's price. Tracks realized and unrealized
P&L, win rate, and drawdown so the strategy can be validated before live use.
"""

from typing import List, Dict, Any, Optional
from dataclasses import dataclass, field


@dataclass
class BacktestResult:
    """Summary statistics from a backtest run."""
    product_id: str
    total_trades: int = 0
    winning_trades: int = 0
    losing_trades: int = 0
    win_rate: float = 0.0
    total_return_pct: float = 0.0
    max_drawdown_pct: float = 0.0
    final_equity: float = 0.0
    trades: List[Dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        """Serialize the result for reporting."""
        return {
            "product_id": self.product_id,
            "total_trades": self.total_trades,
            "winning_trades": self.winning_trades,
            "losing_trades": self.losing_trades,
            "win_rate": self.win_rate,
            "total_return_pct": self.total_return_pct,
            "max_drawdown_pct": self.max_drawdown_pct,
            "final_equity": self.final_equity,
            "trades": self.trades,
        }


class Backtester:
    """Simulates the strategy over historical data."""

    def __init__(self, strategy, initial_equity: float = 10000.0,
                 commission_pct: float = 0.0, use_stops: bool = True,
                 cooldown_bars: int = 0):
        """Initialize the backtester.

        Args:
            strategy: A TradingStrategy instance to evaluate.
            initial_equity: Starting account balance (default 10000).
            commission_pct: Per-trade commission as % of notional (default 0).
            use_stops: If True, exit positions at stop-loss/take-profit levels
                from the trade plan in addition to opposite signals (default True).
            cooldown_bars: Minimum number of bars to wait after closing a
                position before opening a new one (reduces overtrading).
        """
        self.strategy = strategy
        self.initial_equity = initial_equity
        self.commission_pct = commission_pct
        self.use_stops = use_stops
        self.cooldown_bars = cooldown_bars

    @staticmethod
    def resample_to_bars(records: List[Dict[str, Any]], bar_seconds: int = 60) -> List[Dict[str, Any]]:
        """Resample raw tick records into OHLC bars.

        Per-bar volume is computed as the sum of per-tick trade sizes
        (last_size) within each bar when available. This gives a meaningful
        per-bar volume, unlike the cumulative volume_24h field which resets.

        Args:
            records: Raw price records (each with 'time', 'price', 'last_size').
            bar_seconds: Bar size in seconds (default 60 = 1-minute bars).

        Returns:
            List of bar dicts with keys: time, open, high, low, close, volume.
        """
        if not records:
            return []

        bars: List[Dict[str, Any]] = []
        current: Optional[Dict[str, Any]] = None
        current_ts = None

        for rec in records:
            ts = rec["time"]
            price = float(rec["price"])
            # Use per-tick trade size if present, else fall back to volume_24h.
            last_size = rec.get("last_size")
            if last_size is not None:
                volume = float(last_size)
            else:
                volume = float(rec.get("volume_24h") or 0.0)

            # Bucket timestamp to the bar boundary.
            bucket = int(ts.timestamp() // bar_seconds) * bar_seconds

            if current is None or bucket != current_ts:
                if current is not None:
                    bars.append(current)
                current = {
                    "time": ts,
                    "open": price,
                    "high": price,
                    "low": price,
                    "close": price,
                    "volume": volume,
                }
                current_ts = bucket
            else:
                current["high"] = max(current["high"], price)
                current["low"] = min(current["low"], price)
                current["close"] = price
                current["volume"] += volume

        if current is not None:
            bars.append(current)

        return bars

    def run(self, product_id: str, prices: List[float], volumes: List[float],
            historical_avg_volume: float) -> BacktestResult:
        """Run a backtest over a single product's series.

        Args:
            product_id: The crypto product identifier.
            prices: Price series (oldest first).
            volumes: Volume series aligned with prices.
            historical_avg_volume: Historical average volume for RVOL.

        Returns:
            BacktestResult with trade log and summary stats.
        """
        equity = self.initial_equity
        peak_equity = self.initial_equity
        max_drawdown = 0.0
        position = 0.0  # units held
        entry_price = 0.0
        entry_index = 0
        trades: List[Dict[str, Any]] = []
        winning = 0
        losing = 0

        # Precompute all signals in O(n) using the efficient series evaluator.
        signals = self.strategy.evaluate_series(
            product_id, prices, volumes, historical_avg_volume
        )

        stop_loss = None
        take_profit = None
        last_exit_index = -self.cooldown_bars - 1

        for i in range(len(prices)):
            signal = signals[i]
            price = prices[i]

            # Exit logic: close position on opposite signal, stop-loss, or take-profit.
            if position != 0:
                exit_reason = None
                if self.use_stops and stop_loss is not None and take_profit is not None:
                    if position > 0:
                        if price <= stop_loss:
                            exit_reason = "stop"
                        elif price >= take_profit:
                            exit_reason = "target"
                    else:
                        if price >= stop_loss:
                            exit_reason = "stop"
                        elif price <= take_profit:
                            exit_reason = "target"

                if exit_reason is None and signal.type.value == "SELL" and position > 0:
                    exit_reason = "signal"
                elif exit_reason is None and signal.type.value == "BUY" and position < 0:
                    exit_reason = "signal"

                if exit_reason is not None:
                    direction = "long" if position > 0 else "short"
                    equity = self._close_position(equity, position, entry_price, price)
                    trades.append(self._record_trade(product_id, direction, entry_price, price,
                                                     entry_index, i, position, exit_reason))
                    if (price > entry_price) == (position > 0):
                        winning += 1
                    else:
                        losing += 1
                    position = 0.0
                    stop_loss = None
                    take_profit = None
                    last_exit_index = i

            # Entry logic: open position on BUY/SELL signal, respecting cooldown.
            # Position size comes from the signal's trade plan (computed by the
            # strategy's risk manager), so sizing is consistent with the strategy.
            in_cooldown = (i - last_exit_index) < self.cooldown_bars
            if position == 0 and not in_cooldown and signal.type.value == "BUY":
                size = self._size_from_plan(signal)
                if size > 0:
                    position = size
                    entry_price = price
                    entry_index = i
                    if self.use_stops and signal.trade_plan:
                        stop_loss = signal.trade_plan.get("stop_loss")
                        take_profit = signal.trade_plan.get("take_profit")
            elif position == 0 and not in_cooldown and signal.type.value == "SELL":
                size = self._size_from_plan(signal)
                if size > 0:
                    position = -size
                    entry_price = price
                    entry_index = i
                    if self.use_stops and signal.trade_plan:
                        stop_loss = signal.trade_plan.get("stop_loss")
                        take_profit = signal.trade_plan.get("take_profit")

            # Track equity for drawdown (mark-to-market on open position).
            if position != 0:
                if position > 0:
                    mark_equity = equity + position * (price - entry_price)
                else:
                    mark_equity = equity + position * (entry_price - price)
            else:
                mark_equity = equity

            if mark_equity > peak_equity:
                peak_equity = mark_equity
            drawdown = (peak_equity - mark_equity) / peak_equity if peak_equity > 0 else 0.0
            if drawdown > max_drawdown:
                max_drawdown = drawdown

        # Close any open position at the final price.
        if position != 0:
            final_price = prices[-1]
            direction = "long" if position > 0 else "short"
            equity = self._close_position(equity, position, entry_price, final_price)
            trades.append(self._record_trade(product_id, direction, entry_price, final_price,
                                             entry_index, len(prices) - 1, position, "end"))
            if (final_price > entry_price) == (position > 0):
                winning += 1
            else:
                losing += 1

        total_trades = winning + losing
        total_return_pct = ((equity - self.initial_equity) / self.initial_equity) * 100.0

        return BacktestResult(
            product_id=product_id,
            total_trades=total_trades,
            winning_trades=winning,
            losing_trades=losing,
            win_rate=(winning / total_trades * 100.0) if total_trades else 0.0,
            total_return_pct=total_return_pct,
            max_drawdown_pct=max_drawdown * 100.0,
            final_equity=equity,
            trades=trades,
        )

    def sweep(self, product_id: str, prices: List[float], volumes: List[float],
              historical_avg_volume: float, param_grid: List[Dict[str, Any]],
              cooldown_bars: int = 0) -> List[Dict[str, Any]]:
        """Run backtests over a grid of strategy parameter sets.

        Args:
            product_id: The crypto product identifier.
            prices: Price series (oldest first).
            volumes: Volume series aligned with prices.
            historical_avg_volume: Historical average volume for RVOL.
            param_grid: List of dicts, each with kwargs for TradingStrategy.
            cooldown_bars: Minimum bars between trades (reduces overtrading).

        Returns:
            List of result dicts (params + BacktestResult summary), sorted by
            total_return_pct descending.
        """
        from .strategy import TradingStrategy

        results: List[Dict[str, Any]] = []
        for params in param_grid:
            strategy = TradingStrategy(risk_manager=self.strategy.risk_manager, **params)
            backtester = Backtester(strategy, initial_equity=self.initial_equity,
                                    commission_pct=self.commission_pct,
                                    cooldown_bars=cooldown_bars)
            result = backtester.run(product_id, prices, volumes, historical_avg_volume)
            results.append({
                "params": params,
                "cooldown_bars": cooldown_bars,
                "total_trades": result.total_trades,
                "win_rate": result.win_rate,
                "total_return_pct": result.total_return_pct,
                "max_drawdown_pct": result.max_drawdown_pct,
                "final_equity": result.final_equity,
            })

        results.sort(key=lambda r: r["total_return_pct"], reverse=True)
        return results

    def _size_from_plan(self, signal) -> float:
        """Return the position size from a signal's trade plan.

        Args:
            signal: A Signal with an optional trade_plan.

        Returns:
            Position size in units, or 0.0 if no valid plan exists.
        """
        if not signal.trade_plan:
            return 0.0
        return signal.trade_plan.get("position_size", 0.0)

    def _close_position(self, equity: float, position: float, entry: float, exit_price: float) -> float:
        """Close a position (long or short) and return updated equity.

        Args:
            equity: Current account equity.
            position: Position size (positive long, negative short).
            entry: Entry price.
            exit_price: Exit price.

        Returns:
            Updated equity after P&L and commission.
        """
        # position is signed (positive long, negative short), so the same
        # formula yields correct P&L for both directions.
        pnl = position * (exit_price - entry)
        commission = abs(position * exit_price) * (self.commission_pct / 100.0)
        return equity + pnl - commission

    def _record_trade(self, product_id: str, direction: str, entry: float, exit_price: float,
                      entry_index: int, exit_index: int, position: float,
                      exit_reason: str = "signal") -> Dict[str, Any]:
        """Build a trade record dict.

        Args:
            product_id: The crypto product identifier.
            direction: 'long' or 'short'.
            entry: Entry price.
            exit_price: Exit price.
            entry_index: Bar index of entry.
            exit_index: Bar index of exit.
            position: Position size (signed).
            exit_reason: How the position was closed ('signal', 'stop', 'target', 'end').
        """
        # position is signed, so the same formula works for long and short.
        pnl = position * (exit_price - entry)
        return {
            "product_id": product_id,
            "direction": direction,
            "entry_price": entry,
            "exit_price": exit_price,
            "entry_index": entry_index,
            "exit_index": exit_index,
            "position_size": abs(position),
            "pnl": pnl,
            "return_pct": (pnl / (abs(position) * entry) * 100.0) if entry else 0.0,
            "exit_reason": exit_reason,
        }
