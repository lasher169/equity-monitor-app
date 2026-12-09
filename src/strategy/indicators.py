"""Technical indicators for the trading signal engine.

Provides pure functions for computing common technical indicators from
price/volume series. All functions are deterministic and operate on plain
lists so they can be unit-tested in isolation and reused by both the live
strategy and the backtester.
"""

from typing import List, Optional, Tuple


class Indicators:
    """Collection of static technical indicator functions."""

    @staticmethod
    def ema(values: List[float], period: int) -> List[float]:
        """Exponential moving average over a series.

        Args:
            values: Input price series (oldest first).
            period: EMA lookback period.

        Returns:
            EMA series aligned with input (first value seeded with the first input).
        """
        if not values:
            return []
        alpha = 2.0 / (period + 1)
        result = [values[0]]
        for price in values[1:]:
            result.append((price - result[-1]) * alpha + result[-1])
        return result

    @staticmethod
    def sma(values: List[float], period: int) -> List[float]:
        """Simple moving average over a series.

        Args:
            values: Input series (oldest first).
            period: SMA lookback period.

        Returns:
            SMA series; entries before the window is full are None.
        """
        if not values or period <= 0:
            return []
        result: List[Optional[float]] = []
        running = 0.0
        for i, value in enumerate(values):
            running += value
            if i >= period:
                running -= values[i - period]
            if i >= period - 1:
                result.append(running / period)
            else:
                result.append(None)
        return result

    @staticmethod
    def rsi(values: List[float], period: int = 14) -> List[Optional[float]]:
        """Relative Strength Index (Wilder's smoothing).

        Args:
            values: Price series (oldest first).
            period: RSI lookback period (default 14).

        Returns:
            RSI series (0-100); None until enough data is available.
        """
        if len(values) < period + 1:
            return [None] * len(values)

        gains: List[float] = []
        losses: List[float] = []
        for i in range(1, len(values)):
            change = values[i] - values[i - 1]
            gains.append(max(change, 0.0))
            losses.append(max(-change, 0.0))

        avg_gain = sum(gains[:period]) / period
        avg_loss = sum(losses[:period]) / period

        # First RSI value is available at index `period` (0-based) of the output.
        result: List[Optional[float]] = [None] * period
        if avg_loss == 0:
            result.append(100.0)
        else:
            rs = avg_gain / avg_loss
            result.append(100.0 - (100.0 / (1.0 + rs)))
        for i in range(period, len(gains)):
            avg_gain = (avg_gain * (period - 1) + gains[i]) / period
            avg_loss = (avg_loss * (period - 1) + losses[i]) / period
            if avg_loss == 0:
                result.append(100.0)
            else:
                rs = avg_gain / avg_loss
                result.append(100.0 - (100.0 / (1.0 + rs)))
        return result

    @staticmethod
    def macd(values: List[float], fast: int = 12, slow: int = 26,
             signal: int = 9) -> Tuple[List[Optional[float]], List[Optional[float]], List[Optional[float]]]:
        """Moving Average Convergence Divergence.

        Args:
            values: Price series (oldest first).
            fast: Fast EMA period (default 12).
            slow: Slow EMA period (default 26).
            signal: Signal line EMA period (default 9).

        Returns:
            Tuple of (macd_line, signal_line, histogram) aligned with input.
        """
        ema_fast = Indicators.ema(values, fast)
        ema_slow = Indicators.ema(values, slow)

        macd_line: List[Optional[float]] = []
        for f, s in zip(ema_fast, ema_slow):
            macd_line.append(f - s)

        # Signal line is EMA of the macd line, skipping leading None values.
        valid_macd = [m for m in macd_line if m is not None]
        ema_signal = Indicators.ema(valid_macd, signal)

        signal_line: List[Optional[float]] = [None] * (len(values) - len(ema_signal))
        signal_line.extend(ema_signal)

        histogram: List[Optional[float]] = []
        for m, s in zip(macd_line, signal_line):
            if m is not None and s is not None:
                histogram.append(m - s)
            else:
                histogram.append(None)

        return macd_line, signal_line, histogram

    @staticmethod
    def bollinger_bands(values: List[float], period: int = 20,
                        num_std: float = 2.0) -> Tuple[List[Optional[float]], List[Optional[float]], List[Optional[float]]]:
        """Bollinger Bands.

        Args:
            values: Price series (oldest first).
            period: Lookback period (default 20).
            num_std: Number of standard deviations (default 2).

        Returns:
            Tuple of (upper, middle, lower) bands aligned with input.
        """
        middle = Indicators.sma(values, period)
        upper: List[Optional[float]] = []
        lower: List[Optional[float]] = []

        for i in range(len(values)):
            if middle[i] is None:
                upper.append(None)
                lower.append(None)
                continue
            window = values[i - period + 1:i + 1]
            mean = middle[i]
            variance = sum((v - mean) ** 2 for v in window) / period
            std = variance ** 0.5
            upper.append(mean + num_std * std)
            lower.append(mean - num_std * std)

        return upper, middle, lower

    @staticmethod
    def atr(highs: List[float], lows: List[float], closes: List[float],
            period: int = 14) -> List[Optional[float]]:
        """Average True Range (Wilder's smoothing).

        Args:
            highs: High price series.
            lows: Low price series.
            closes: Close price series.
            period: ATR lookback period (default 14).

        Returns:
            ATR series; None until enough data is available.
        """
        if len(closes) < period + 1:
            return [None] * len(closes)

        trs: List[float] = []
        for i in range(1, len(closes)):
            tr = max(
                highs[i] - lows[i],
                abs(highs[i] - closes[i - 1]),
                abs(lows[i] - closes[i - 1]),
            )
            trs.append(tr)

        atr = sum(trs[:period]) / period
        # First ATR value is available at index `period` (0-based) of the output.
        result: List[Optional[float]] = [None] * period
        result.append(atr)
        for i in range(period, len(trs)):
            atr = (atr * (period - 1) + trs[i]) / period
            result.append(atr)
        return result

    @staticmethod
    def vwap(prices: List[float], volumes: List[float]) -> List[Optional[float]]:
        """Volume Weighted Average Price (session VWAP).

        Args:
            prices: Price series (oldest first).
            volumes: Volume series aligned with prices.

        Returns:
            Cumulative VWAP series aligned with input.
        """
        result: List[Optional[float]] = []
        cum_pv = 0.0
        cum_v = 0.0
        for price, volume in zip(prices, volumes):
            cum_pv += price * volume
            cum_v += volume
            if cum_v > 0:
                result.append(cum_pv / cum_v)
            else:
                result.append(None)
        return result
