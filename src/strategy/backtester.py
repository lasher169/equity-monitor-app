"""Backtester for validating trading strategies against historical OHLCV bars.

Walks a bar series in chronological order and simulates execution the way it
would happen live:

- A signal produced on bar i is executed at bar i+1's open, never at the
  signal bar's own close. A signal on the final bar therefore never fills.
- Protective stops and targets are checked intrabar on the bars that follow
  the entry and are gap-aware: when a bar opens beyond the stop the fill is
  the open, not the stop level. When a stop and a target both sit inside one
  bar's range the stop wins.
- Slippage is applied adversely to every fill and commission is charged on
  both the entry and the exit notional.

Equity is marked to market at each bar's close so drawdown reflects open
positions, and a buy-and-hold benchmark is reported alongside the strategy.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Tuple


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
    benchmark_return_pct: float = 0.0
    benchmark_final_equity: float = 0.0
    start_date: str = ""
    end_date: str = ""
    num_bars: int = 0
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
            "benchmark_return_pct": self.benchmark_return_pct,
            "benchmark_final_equity": self.benchmark_final_equity,
            "start_date": self.start_date,
            "end_date": self.end_date,
            "num_bars": self.num_bars,
            "trades": self.trades,
        }


class Backtester:
    """Simulates the strategy over historical data."""

    def __init__(self, strategy, initial_equity: float = 10000.0,
                 commission_pct: float = 0.1, use_stops: bool = True,
                 cooldown_bars: int = 0, slippage_bps: float = 10.0,
                 short_enabled: bool = True):
        """Initialize the backtester.

        Args:
            strategy: A strategy instance to evaluate. Strategies exposing
                ``accepts_bars = True`` are called with bar dicts, all others
                with the legacy closes/volumes signature.
            initial_equity: Starting account balance (default 10000).
            commission_pct: Commission per side as % of notional, charged on
                both entry and exit (default 0.1).
            use_stops: If True, exit positions at stop-loss/take-profit levels
                from the trade plan in addition to opposite signals (default True).
            cooldown_bars: Minimum number of bars to wait after closing a
                position before opening a new one (reduces overtrading).
            slippage_bps: Adverse slippage in basis points applied to every
                fill (default 10 = 0.1%).
            short_enabled: If False, SELL signals may close a long but never
                open a short position (default True).
        """
        self.strategy = strategy
        self.initial_equity = initial_equity
        self.commission_pct = commission_pct
        self.use_stops = use_stops
        self.cooldown_bars = cooldown_bars
        self.slippage_bps = slippage_bps
        self.short_enabled = short_enabled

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

    @staticmethod
    def train_test_split(bars: List[dict],
                         train_frac: float = 0.7) -> Tuple[List[dict], List[dict]]:
        """Split a bar series chronologically into train and test segments.

        Args:
            bars: Bar dicts, oldest first.
            train_frac: Fraction of the bars placed in the training segment
                (default 0.7).

        Returns:
            Tuple of (train bars, test bars). No shuffling is performed, so the
            test segment is always the most recent history.
        """
        split = int(len(bars) * train_frac)
        return list(bars[:split]), list(bars[split:])

    def run_bars(self, product_id: str, bars: List[dict],
                 index_bars: Optional[List[dict]] = None) -> BacktestResult:
        """Run a backtest over a bar series, executing signals at the next open.

        Args:
            product_id: The equity ticker.
            bars: OHLCV bar dicts, oldest first, each with ``time``, ``open``,
                ``high``, ``low``, ``close`` and ``volume``.
            index_bars: Optional index bars for strategies that need a market
                filter (e.g. Weinstein).

        Returns:
            BacktestResult with trade log, summary stats and the buy-and-hold
            benchmark.
        """
        if not bars:
            return BacktestResult(product_id=product_id)

        signals = self._evaluate(product_id, bars, index_bars)

        equity = self.initial_equity
        peak_equity = self.initial_equity
        max_drawdown = 0.0
        position = 0.0  # units held, signed (positive long, negative short)
        entry_price = 0.0
        entry_index = 0
        entry_time = ""
        stop_loss: Optional[float] = None
        take_profit: Optional[float] = None
        last_exit_index = -self.cooldown_bars - 1
        pending: Optional[Dict[str, Any]] = None
        trades: List[Dict[str, Any]] = []
        winning = 0
        losing = 0

        for i, bar in enumerate(bars):
            open_price = float(bar["open"])
            high = float(bar["high"])
            low = float(bar["low"])
            close = float(bar["close"])
            bar_time = self._iso_time(bar.get("time"))

            # 1. Protective exits on the current bar, before any new fill.
            if position != 0 and self.use_stops:
                level, exit_reason = self._intrabar_exit(
                    position, open_price, high, low, stop_loss, take_profit
                )
                if exit_reason is not None:
                    fill = self._apply_slippage(level, "sell" if position > 0 else "buy")
                    equity = self._close_position(equity, position, entry_price, fill)
                    trades.append(self._record_trade(
                        product_id, "long" if position > 0 else "short", entry_price,
                        fill, entry_index, i, position, exit_reason, entry_time, bar_time,
                    ))
                    if (fill > entry_price) == (position > 0):
                        winning += 1
                    else:
                        losing += 1
                    position = 0.0
                    stop_loss = None
                    take_profit = None
                    last_exit_index = i

            # 2. Execute the pending signal from the previous bar at this open.
            #    Anything still pending here is one bar old and is discarded.
            if pending is not None:
                signal = pending["signal"]
                if pending["kind"] == "exit" and position != 0:
                    fill = self._apply_slippage(open_price, "sell" if position > 0 else "buy")
                    equity = self._close_position(equity, position, entry_price, fill)
                    trades.append(self._record_trade(
                        product_id, "long" if position > 0 else "short", entry_price,
                        fill, entry_index, i, position, "signal", entry_time, bar_time,
                    ))
                    if (fill > entry_price) == (position > 0):
                        winning += 1
                    else:
                        losing += 1
                    position = 0.0
                    stop_loss = None
                    take_profit = None
                    last_exit_index = i
                elif (pending["kind"] == "entry" and position == 0
                      and (i - last_exit_index) >= self.cooldown_bars):
                    size = self._size_from_plan(signal)
                    if size > 0:
                        direction = 1.0 if signal.type.value == "BUY" else -1.0
                        fill = self._apply_slippage(open_price, "buy" if direction > 0 else "sell")
                        position = direction * size
                        entry_price = fill
                        entry_index = i
                        entry_time = bar_time
                        equity -= abs(position * fill) * (self.commission_pct / 100.0)
                        if self.use_stops and signal.trade_plan:
                            stop_loss = signal.trade_plan.get("stop_loss")
                            take_profit = signal.trade_plan.get("take_profit")
                pending = None

            # 3. Queue this bar's signal for the next bar's open.
            signal = signals[i] if i < len(signals) else None
            if signal is not None:
                kind = self._pending_kind(signal, position)
                if kind is not None:
                    pending = {"kind": kind, "signal": signal}

            # Mark to market at the close so drawdown includes open positions.
            if position != 0:
                if position > 0:
                    mark_equity = equity + position * (close - entry_price)
                else:
                    mark_equity = equity + position * (entry_price - close)
            else:
                mark_equity = equity

            if mark_equity > peak_equity:
                peak_equity = mark_equity
            drawdown = (peak_equity - mark_equity) / peak_equity if peak_equity > 0 else 0.0
            if drawdown > max_drawdown:
                max_drawdown = drawdown

        # Liquidate any position still open at the final close so the reported
        # equity reflects it.
        if position != 0:
            final_price = float(bars[-1]["close"])
            fill = self._apply_slippage(final_price, "sell" if position > 0 else "buy")
            equity = self._close_position(equity, position, entry_price, fill)
            trades.append(self._record_trade(
                product_id, "long" if position > 0 else "short", entry_price, fill,
                entry_index, len(bars) - 1, position, "end", entry_time,
                self._iso_time(bars[-1].get("time")),
            ))
            if (fill > entry_price) == (position > 0):
                winning += 1
            else:
                losing += 1

        total_trades = winning + losing
        total_return_pct = ((equity - self.initial_equity) / self.initial_equity) * 100.0

        first_open = float(bars[0]["open"])
        last_close = float(bars[-1]["close"])
        if first_open > 0:
            benchmark_final_equity = self.initial_equity * (last_close / first_open)
        else:
            benchmark_final_equity = self.initial_equity
        benchmark_return_pct = (
            (benchmark_final_equity - self.initial_equity) / self.initial_equity
        ) * 100.0

        return BacktestResult(
            product_id=product_id,
            total_trades=total_trades,
            winning_trades=winning,
            losing_trades=losing,
            win_rate=(winning / total_trades * 100.0) if total_trades else 0.0,
            total_return_pct=total_return_pct,
            max_drawdown_pct=max_drawdown * 100.0,
            final_equity=equity,
            benchmark_return_pct=benchmark_return_pct,
            benchmark_final_equity=benchmark_final_equity,
            start_date=self._iso_time(bars[0].get("time")),
            end_date=self._iso_time(bars[-1].get("time")),
            num_bars=len(bars),
            trades=trades,
        )

    def run(self, product_id: str, prices: List[float], volumes: List[float],
            historical_avg_volume: float) -> BacktestResult:
        """Run a backtest over a closes-only series.

        Kept for the legacy momentum strategy. The closes are wrapped into
        synthetic bars (open = high = low = close) and delegated to
        ``run_bars``, so the execution model is identical.

        Args:
            product_id: The product identifier.
            prices: Price series (oldest first).
            volumes: Volume series aligned with prices.
            historical_avg_volume: Accepted for backward compatibility;
                ``run_bars`` derives the average from the volume series.

        Returns:
            BacktestResult with trade log and summary stats.
        """
        bars: List[dict] = []
        for i, price in enumerate(prices):
            volume = float(volumes[i]) if i < len(volumes) else 0.0
            bars.append({
                "time": None,
                "open": float(price),
                "high": float(price),
                "low": float(price),
                "close": float(price),
                "volume": volume,
            })
        return self.run_bars(product_id, bars)

    def sweep(self, product_id: str, prices: List[Any], volumes: List[float],
              historical_avg_volume: float, param_grid: List[Dict[str, Any]],
              cooldown_bars: int = 0,
              strategy_factory: Optional[Callable[[Dict[str, Any]], Any]] = None
              ) -> List[Dict[str, Any]]:
        """Run backtests over a grid of strategy parameter sets.

        Args:
            product_id: The product identifier.
            prices: Either bar dicts (oldest first) or a closes-only series.
            volumes: Volume series aligned with prices; ignored for bar input.
            historical_avg_volume: Historical average volume for RVOL; ignored
                for bar input.
            param_grid: List of dicts, each with kwargs for the strategy.
            cooldown_bars: Minimum bars between trades (reduces overtrading).
            strategy_factory: Callable building a strategy from one param dict.
                Defaults to TradingStrategy bound to this backtester's risk
                manager.

        Returns:
            List of result dicts (params + BacktestResult summary), sorted by
            total_return_pct descending.
        """
        from .strategy import TradingStrategy

        is_bars = bool(prices) and isinstance(prices[0], dict)

        results: List[Dict[str, Any]] = []
        for params in param_grid:
            if strategy_factory is not None:
                strategy = strategy_factory(params)
            else:
                strategy = TradingStrategy(risk_manager=self.strategy.risk_manager, **params)
            backtester = Backtester(strategy, initial_equity=self.initial_equity,
                                    commission_pct=self.commission_pct,
                                    cooldown_bars=cooldown_bars,
                                    slippage_bps=self.slippage_bps,
                                    short_enabled=self.short_enabled)
            if is_bars:
                result = backtester.run_bars(product_id, prices)
            else:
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

    def _evaluate(self, product_id: str, bars: List[dict],
                  index_bars: Optional[List[dict]]) -> List[Any]:
        """Dispatch to the strategy's bar-based or legacy series evaluator.

        Args:
            product_id: The product identifier.
            bars: OHLCV bar dicts, oldest first.
            index_bars: Optional index bars for bar-based strategies.

        Returns:
            One Signal per bar (or fewer, which the caller treats as HOLD).
        """
        if getattr(self.strategy, "accepts_bars", False):
            return self.strategy.evaluate_series(product_id, bars, index_bars)

        closes = [float(bar["close"]) for bar in bars]
        volumes = [float(bar["volume"]) for bar in bars]
        historical_avg_volume = (sum(volumes) / len(volumes)) if volumes else 0.0
        return self.strategy.evaluate_series(
            product_id, closes, volumes, historical_avg_volume
        )

    def _pending_kind(self, signal, position: float) -> Optional[str]:
        """Classify a signal as a pending exit, a pending entry, or nothing.

        Args:
            signal: The signal produced on the current bar.
            position: Signed position size after this bar's fills.

        Returns:
            'exit' when the signal closes the open position, 'entry' when it
            opens a new one, otherwise None. With ``short_enabled`` False a
            SELL never queues a short entry.
        """
        signal_type = signal.type.value
        if signal_type == "BUY":
            if position < 0:
                return "exit"
            if position == 0:
                return "entry"
            return None
        if signal_type == "SELL":
            if position > 0:
                return "exit"
            if position == 0 and self.short_enabled:
                return "entry"
            return None
        return None

    @staticmethod
    def _intrabar_exit(position: float, open_price: float, high: float, low: float,
                       stop_loss: Optional[float],
                       take_profit: Optional[float]) -> Tuple[float, Optional[str]]:
        """Check the stop and target inside one bar's range, gap-aware.

        Args:
            position: Signed position size (positive long, negative short).
            open_price: Bar open.
            high: Bar high.
            low: Bar low.
            stop_loss: Stop level from the trade plan, or None.
            take_profit: Target level from the trade plan, or None.

        Returns:
            Tuple of (fill level before slippage, exit reason). The reason is
            None when neither level was touched; the stop is checked first so
            it wins when both levels sit inside the same bar.
        """
        if position > 0:
            if stop_loss is not None and low <= stop_loss:
                return min(open_price, stop_loss), "stop"
            if take_profit is not None and high >= take_profit:
                return max(open_price, take_profit), "target"
        else:
            if stop_loss is not None and high >= stop_loss:
                return max(open_price, stop_loss), "stop"
            if take_profit is not None and low <= take_profit:
                return min(open_price, take_profit), "target"
        return 0.0, None

    def _apply_slippage(self, price: float, side: str) -> float:
        """Apply adverse slippage to a fill price.

        Args:
            price: Unadjusted fill price.
            side: 'buy' to pay up, 'sell' to receive less.

        Returns:
            Slippage-adjusted fill price.
        """
        adjustment = self.slippage_bps / 1e4
        if side == "buy":
            return price * (1.0 + adjustment)
        return price * (1.0 - adjustment)

    @staticmethod
    def _iso_time(value: Any) -> str:
        """Return the ISO string for a bar timestamp.

        Args:
            value: Bar ``time`` value (datetime, date, string or None).

        Returns:
            ISO formatted timestamp, or an empty string when unavailable.
        """
        if value is None:
            return ""
        return value.isoformat() if hasattr(value, "isoformat") else str(value)

    def _size_from_plan(self, signal) -> float:
        """Return the position size from a signal's trade plan.

        Args:
            signal: A Signal with an optional trade_plan.

        Returns:
            Position size in units, or 0.0 if no valid plan exists.
        """
        if not signal.trade_plan:
            return 0.0
        return float(signal.trade_plan.get("position_size") or 0.0)

    def _close_position(self, equity: float, position: float, entry: float, exit_price: float) -> float:
        """Close a position (long or short) and return updated equity.

        The entry commission is charged when the position is opened, so this
        only deducts the exit-side commission.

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
                      exit_reason: str = "signal", entry_time: str = "",
                      exit_time: str = "") -> Dict[str, Any]:
        """Build a trade record dict.

        Args:
            product_id: The product identifier.
            direction: 'long' or 'short'.
            entry: Entry price.
            exit_price: Exit price.
            entry_index: Bar index of entry.
            exit_index: Bar index of exit.
            position: Position size (signed).
            exit_reason: How the position was closed ('signal', 'stop', 'target', 'end').
            entry_time: ISO timestamp of the entry bar.
            exit_time: ISO timestamp of the exit bar.

        Returns:
            Trade record dict.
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
            "entry_time": entry_time,
            "exit_time": exit_time,
            "position_size": abs(position),
            "pnl": pnl,
            "return_pct": (pnl / (abs(position) * entry) * 100.0) if entry else 0.0,
            "exit_reason": exit_reason,
        }
