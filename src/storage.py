"""Storage module for managing equity price data in PostgreSQL."""

import statistics
import threading
import psycopg2
from psycopg2.extras import RealDictCursor, execute_values
from typing import List, Dict, Any, Optional
from datetime import datetime, timedelta
from logger import get_logger

logger = get_logger("storage")


class Storage:
    """Handles database operations for equity price data using direct PostgreSQL connection.

    The app runs the WebSocket callback, the periodic batch writer, and the
    signal-outcome evaluator on separate threads. psycopg2 connections are not
    thread-safe, so each thread gets its own connection via a thread-local.
    """

    def __init__(self, url: str):
        """Initialize PostgreSQL connection.

        Args:
            url: PostgreSQL connection string (SUPABASE_URL).
        """
        self.url = url
        self._local = threading.local()
        self._conns: set = set()
        self._conns_lock = threading.Lock()
        self.table_name = "equity_prices"
        self.summary_table_name = "equity_prices_end_of_day"
        self.signals_table_name = "signals"

    @property
    def conn(self):
        """Return a connection for the current thread, creating one if needed."""
        conn = getattr(self._local, "conn", None)
        if conn is None or conn.closed:
            conn = psycopg2.connect(self.url)
            self._local.conn = conn
            with self._conns_lock:
                self._conns.add(conn)
        return conn

    def _get_cursor(self):
        """Create a new cursor with RealDictCursor for dict-like access."""
        return self.conn.cursor(cursor_factory=RealDictCursor)

    def store_prices_batch(self, messages: List[Dict[str, Any]]) -> int:
        """Bulk insert buffered ticker messages into the equity_prices table.

        Used by the periodic batch-write job to persist the in-memory ticker
        buffer to PostgreSQL without writing on every single tick.

        Args:
            messages: List of ticker message dicts (product_id, price,
                volume_24h, best_bid, best_ask, timestamp).

        Returns:
            The number of rows inserted.
        """
        if not messages:
            return 0

        rows = []
        for message in messages:
            product_id = message.get('product_id')
            price = message.get('price')
            if not product_id or price is None:
                continue
            timestamp = message.get('timestamp')
            time_value = datetime.fromisoformat(timestamp) if timestamp else datetime.utcnow()
            rows.append((
                product_id,
                price,
                message.get('volume_24h', 0.0),
                message.get('best_bid', 0.0),
                message.get('best_ask', 0.0),
                message.get('last_size', 0.0),
                time_value,
            ))

        if not rows:
            return 0

        cursor = self._get_cursor()
        try:
            execute_values(
                cursor,
                f"""INSERT INTO {self.table_name}
                    (product_id, price, volume_24h, best_bid, best_ask, last_size, time)
                    VALUES %s""",
                rows,
            )
            self.conn.commit()
            return len(rows)
        except Exception as e:
            self.conn.rollback()
            logger.error(f"Failed to store prices batch (batch of {len(rows)}): {e}")
            return 0
        finally:
            cursor.close()

    def get_recent_prices(self, product_id: str, hours: int = 2) -> List[Dict[str, Any]]:
        """Retrieve recent prices for a product within the last N hours.

        Args:
            product_id: The equity symbol identifier.
            hours: Number of hours to look back (default 2).

        Returns:
            List of price records sorted by time ascending.
        """
        cursor = self._get_cursor()
        try:
            cutoff_time = datetime.utcnow() - timedelta(hours=hours)
            cursor.execute(
                f"""SELECT * FROM {self.table_name} 
                    WHERE product_id = %s AND time >= %s 
                    ORDER BY time ASC""",
                (product_id, cutoff_time)
            )
            records = cursor.fetchall()
            return [dict(record) for record in records]
        finally:
            cursor.close()

    def get_all_products(self) -> List[str]:
        """Get all unique product IDs from the database.

        Returns:
            List of unique product IDs.
        """
        cursor = self._get_cursor()
        try:
            cursor.execute(
                f"""SELECT DISTINCT product_id FROM {self.table_name} 
                    ORDER BY product_id"""
            )
            records = cursor.fetchall()
            return [record["product_id"] for record in records]
        finally:
            cursor.close()

    def get_latest_price(self, product_id: str) -> Optional[Dict[str, Any]]:
        """Get the most recent price record for a product.

        Args:
            product_id: The equity symbol identifier.

        Returns:
            The latest price record or None if not found.
        """
        cursor = self._get_cursor()
        try:
            cursor.execute(
                f"""SELECT * FROM {self.table_name} 
                    WHERE product_id = %s 
                    ORDER BY time DESC LIMIT 1""",
                (product_id,)
            )
            record = cursor.fetchone()
            return dict(record) if record else None
        finally:
            cursor.close()

    def close_current_thread_conn(self):
        """Close the connection owned by the current thread, if any.

        The dashboard runs each HTTP request in its own thread (Flask's
        default threaded mode), and each such thread lazily creates its own
        psycopg2 connection via the thread-local. Without closing it after the
        request, every poll of /api/data leaks a connection until PostgreSQL
        exhausts max_connections. Call this at the end of each request.
        """
        conn = getattr(self._local, "conn", None)
        if conn is not None and not conn.closed:
            try:
                conn.close()
            except Exception:
                pass
            self._local.conn = None
            with self._conns_lock:
                self._conns.discard(conn)

    def close(self):
        """Close all database connections created by this Storage instance."""
        with self._conns_lock:
            conns = list(self._conns)
            self._conns.clear()
        for conn in conns:
            try:
                conn.close()
            except Exception:
                pass

    @staticmethod
    def _compute_ema(prices: List[float], period: int) -> float:
        """Compute a simple exponential moving average over a price sequence."""
        if not prices:
            return 0.0

        alpha = 2.0 / (period + 1)
        ema = prices[0]
        for price in prices[1:]:
            ema = (price - ema) * alpha + ema
        return ema

    def get_historical_average_volume(self, product_id: str) -> float:
        """Get the average daily volume from all previous trading days in equity_prices_end_of_day.
        
        Args:
            product_id: The equity symbol identifier.
            
        Returns:
            Average of all volume_24h values from previous trading days, or 0.0 if no history.
        """
        cursor = self._get_cursor()
        try:
            cursor.execute(
                f"""SELECT AVG(average_volume_24h) as avg_vol FROM {self.summary_table_name}
                    WHERE product_id = %s AND average_volume_24h > 0""",
                (product_id,)
            )
            record = cursor.fetchone()
            return float(record['avg_vol']) if record and record['avg_vol'] else 0.0
        except Exception as e:
            self.conn.rollback()
            logger.error(f"Failed to get historical average volume for {product_id}: {e}")
            return 0.0
        finally:
            cursor.close()

    def get_previous_day_price(self, product_id: str, before_trading_day_start: datetime) -> Optional[float]:
        """Get the average price from the previous trading day.
        
        Args:
            product_id: The equity symbol identifier.
            before_trading_day_start: The current trading day start (to find the day before).
            
        Returns:
            Average price from previous trading day, or None if no data.
        """
        cursor = self._get_cursor()
        try:
            cursor.execute(
                f"""SELECT daily_avg_price FROM {self.summary_table_name}
                    WHERE product_id = %s AND trading_day_start < %s
                    ORDER BY trading_day_start DESC LIMIT 1""",
                (product_id, before_trading_day_start)
            )
            record = cursor.fetchone()
            return float(record['daily_avg_price']) if record else None
        except Exception as e:
            self.conn.rollback()
            logger.error(f"Failed to get previous day price for {product_id}: {e}")
            return None
        finally:
            cursor.close()

    def is_uptrending(self, product_id: str, current_avg_price: float, ema_9: float, ema_13: float, 
                      trading_day_start: datetime) -> bool:
        """Check if an equity is in a true uptrend.
        
        Uptrend requires:
        1. EMA 9 > EMA 13 (momentum confirmed)
        2. Current price > previous day price (confirmed uptrend)
        
        Args:
            product_id: The equity symbol identifier.
            current_avg_price: Average price for the current trading day.
            ema_9: EMA 9 value.
            ema_13: EMA 13 value.
            trading_day_start: The current trading day start.
            
        Returns:
            True if equity is in uptrend, False otherwise.
        """
        if ema_9 <= ema_13:
            return False
        
        previous_price = self.get_previous_day_price(product_id, trading_day_start)
        if previous_price is None:
            return ema_9 > ema_13
        
        return current_avg_price > previous_price * 1.001

    def build_trading_day_summaries(self, trading_day_data: List[Dict[str, Any]], trading_day_start: datetime) -> List[Dict[str, Any]]:
        """Build end-of-day summary records for each product in the trading day buffer.
        
        Calculates average trade size from accumulated last_size values over the
        trading day, and captures the 24h volume at trading day boundary.
        """
        products: Dict[str, List[Dict[str, Any]]] = {}
        for message in trading_day_data:
            product_id = message.get('product_id')
            if not product_id:
                continue
            products.setdefault(product_id, []).append(message)

        summaries: List[Dict[str, Any]] = []
        for product_id, messages in products.items():
            prices = [float(msg.get('price', 0)) for msg in messages if msg.get('price') is not None]
            volumes = [float(msg.get('volume_24h', 0) or 0.0) for msg in messages]
            last_sizes = [float(msg.get('last_size', 0) or 0.0) for msg in messages]
            if not prices:
                continue

            average_price = statistics.mean(prices)
            highest_price = max(prices)
            lowest_price = min(prices)
            ema_9 = Storage._compute_ema(prices, 9)
            ema_13 = Storage._compute_ema(prices, 13)
            daily_volume_24h = volumes[-1] if volumes else 0.0
            average_trade_size = statistics.mean(last_sizes) if last_sizes else 0.0
            
            historical_avg_volume = self.get_historical_average_volume(product_id)
            is_uptrend = self.is_uptrending(product_id, average_price, ema_9, ema_13, trading_day_start)
            
            high_volume_signal = (
                historical_avg_volume > 0.0 and
                daily_volume_24h >= historical_avg_volume * 1.5 and
                is_uptrend
            )

            summaries.append({
                'product_id': product_id,
                'trading_day_start': trading_day_start,
                'daily_avg_price': average_price,
                'daily_high_price': highest_price,
                'daily_low_price': lowest_price,
                'daily_volume_24h': daily_volume_24h,
                'average_trade_size': average_trade_size,
                'ema_9': ema_9,
                'ema_13': ema_13,
                'high_volume_signal': high_volume_signal,
                'historical_avg_volume': historical_avg_volume,
                'is_uptrend': is_uptrend,
            })

        return summaries

    def store_trading_day_summaries(self, summaries: List[Dict[str, Any]]) -> int:
        """Store multiple end-of-day summary records in PostgreSQL."""
        if not summaries:
            return 0

        cursor = self._get_cursor()
        try:
            count = 0
            for summary in summaries:
                cursor.execute(
                    f"""INSERT INTO {self.summary_table_name} 
                        (product_id, trading_day_start, daily_avg_price, daily_high_price, daily_low_price,
                         average_volume_24h, average_trade_size, ema_9, ema_13, high_volume_signal, is_uptrend)
                        VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)""",
                    (
                        summary['product_id'],
                        summary['trading_day_start'],
                        summary['daily_avg_price'],
                        summary['daily_high_price'],
                        summary['daily_low_price'],
                        summary['daily_volume_24h'],
                        summary['average_trade_size'],
                        summary['ema_9'],
                        summary['ema_13'],
                        summary['high_volume_signal'],
                        summary['is_uptrend'],
                    )
                )
                count += 1
            self.conn.commit()
            return count
        except Exception as e:
            self.conn.rollback()
            logger.error(f"Failed to store trading day summaries (batch of {len(summaries)}): {e}")
            return 0
        finally:
            cursor.close()

    def store_trading_day_data(self, trading_day_data: List[Dict[str, Any]], trading_day_start: datetime) -> int:
        """Store end-of-day statistics for a completed trading day.
        
        Args:
            trading_day_data: List of ticker messages from the trading day cache.
            trading_day_start: The start timestamp of the trading day (10:00 AM UTC).

        Returns:
            Number of end-of-day summaries inserted.
        """
        if not trading_day_data:
            return 0

        summaries = self.build_trading_day_summaries(trading_day_data, trading_day_start)
        return self.store_trading_day_summaries(summaries)

    def get_hourly_volume_average(self, product_id: str, hour: int, days_back: int = 20) -> float:
        """Get the average volume for a specific hour across the last N days.
        
        This is used for Relative Volume (RVOL) calculation - comparing current volume
        against the 20-30 day average for that exact time of day.
        
        Args:
            product_id: The equity symbol identifier (e.g., 'BTC-USD').
            hour: The UTC hour (0-23) to get the average for.
            days_back: Number of days to look back (default 20 for professional RVOL).
            
        Returns:
            Average 24h volume for that hour across the period, or 0.0 if no data.
        """
        cursor = self._get_cursor()
        try:
            cutoff_time = datetime.utcnow() - timedelta(days=days_back)
            cursor.execute(
                f"""SELECT AVG(volume_24h) as avg_vol FROM {self.table_name}
                    WHERE product_id = %s 
                    AND EXTRACT(HOUR FROM time) = %s
                    AND time >= %s
                    AND volume_24h > 0""",
                (product_id, hour, cutoff_time)
            )
            record = cursor.fetchone()
            return float(record['avg_vol']) if record and record['avg_vol'] else 0.0
        finally:
            cursor.close()

    def calculate_current_rvol(self, product_id: str, current_volume: float, days_back: int = 20) -> Dict[str, Any]:
        """Calculate Relative Volume (RVOL) for the current hour.
        
        RVOL = Current Volume / Average Volume for this hour over last N days
        Professional day traders use RVOL to identify volume spikes at specific times.
        
        Args:
            product_id: The equity symbol identifier.
            current_volume: The current 24h volume.
            days_back: Number of days for rolling average (default 20).
            
        Returns:
            Dictionary with:
                - rvol: RVOL ratio (1.0 = average, 1.5 = 50% above average)
                - hourly_avg_volume: Average volume for this hour
                - current_volume: Current volume passed in
                - is_high_volume: True if RVOL >= 1.5
        """
        current_hour = datetime.utcnow().hour
        hourly_avg = self.get_hourly_volume_average(product_id, current_hour, days_back)
        
        rvol = current_volume / hourly_avg if hourly_avg > 0 else 0.0
        is_high = rvol >= 1.5
        
        return {
            'rvol': rvol,
            'hourly_avg_volume': hourly_avg,
            'current_volume': current_volume,
            'is_high_volume': is_high,
            'hour': current_hour,
            'days_lookback': days_back,
        }
    def store_signal(self, signal) -> int:
        """Persist a trading signal with its indicators and trade plan.

        Args:
            signal: A strategy.Signal instance.

        Returns:
            The id of the inserted signal row, or 0 on failure.
        """
        ind = signal.indicators or {}
        plan = signal.trade_plan or {}
        reasons = "\n".join(signal.reasons) if signal.reasons else None

        # Indicator values are series; extract the latest scalar for each.
        def _latest(key):
            val = ind.get(key)
            if isinstance(val, (list, tuple)) and val:
                return val[-1]
            return val

        cursor = self._get_cursor()
        try:
            cursor.execute(
                f"""INSERT INTO {self.signals_table_name}
                    (product_id, signal_type, price, signal_time,
                     rsi, macd_histogram, ema_9, ema_13, vwap, atr, rvol,
                     bollinger_upper, bollinger_lower,
                     stop_loss, take_profit, position_size, risk_reward_ratio,
                     outcome, reasons)
                    VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s,
                            %s, %s, %s, %s, %s, %s)
                    RETURNING id""",
                (
                    signal.product_id,
                    signal.type.value,
                    signal.price,
                    signal.timestamp or datetime.utcnow(),
                    _latest("rsi"),
                    _latest("macd_histogram"),
                    _latest("ema_9"),
                    _latest("ema_13"),
                    _latest("vwap"),
                    _latest("atr"),
                    _latest("rvol"),
                    _latest("bollinger_upper"),
                    _latest("bollinger_lower"),
                    plan.get("stop_loss"),
                    plan.get("take_profit"),
                    plan.get("position_size"),
                    plan.get("risk_reward_ratio"),
                    "pending",
                    reasons,
                ),
            )
            row = cursor.fetchone()
            self.conn.commit()
            return row["id"] if row else 0
        except Exception as e:
            self.conn.rollback()
            logger.error(f"Failed to store signal: {e}")
            return 0
        finally:
            cursor.close()

    def get_pending_signals(self, product_id: Optional[str] = None) -> List[Dict[str, Any]]:
        """Retrieve signals that have not yet been resolved (outcome = pending).

        Args:
            product_id: Optional filter by product.

        Returns:
            List of pending signal records.
        """
        cursor = self._get_cursor()
        try:
            if product_id:
                cursor.execute(
                    f"""SELECT * FROM {self.signals_table_name}
                        WHERE outcome = 'pending' AND product_id = %s
                        ORDER BY signal_time ASC""",
                    (product_id,),
                )
            else:
                cursor.execute(
                    f"""SELECT * FROM {self.signals_table_name}
                        WHERE outcome = 'pending'
                        ORDER BY signal_time ASC""",
                )
            return [dict(r) for r in cursor.fetchall()]
        finally:
            cursor.close()

    def resolve_signal(self, signal_id: int, exit_price: float, exit_reason: str,
                       pnl: float, outcome: str) -> bool:
        """Mark a signal as resolved with its outcome.

        Args:
            signal_id: The signal row id.
            exit_price: Price at which the position was closed.
            exit_reason: 'target', 'stop', 'signal', or 'end'.
            pnl: Realized P&L.
            outcome: 'win' or 'loss'.

        Returns:
            True if updated successfully.
        """
        cursor = self._get_cursor()
        try:
            cursor.execute(
                f"""UPDATE {self.signals_table_name}
                    SET exit_price = %s, exit_reason = %s, pnl = %s, outcome = %s
                    WHERE id = %s""",
                (exit_price, exit_reason, pnl, outcome, signal_id),
            )
            self.conn.commit()
            return True
        except Exception as e:
            self.conn.rollback()
            logger.error(f"Failed to resolve signal {signal_id}: {e}")
            return False
        finally:
            cursor.close()

    def get_signal_stats(self) -> Dict[str, Any]:
        """Compute summary statistics over resolved signals.

        Returns:
            Dict with total, wins, losses, win rate, and avg P&L.
        """
        cursor = self._get_cursor()
        try:
            cursor.execute(
                f"""SELECT
                    COUNT(*) AS total,
                    COUNT(*) FILTER (WHERE outcome = 'win') AS wins,
                    COUNT(*) FILTER (WHERE outcome = 'loss') AS losses,
                    COALESCE(AVG(pnl) FILTER (WHERE outcome = 'win'), 0) AS avg_win,
                    COALESCE(AVG(pnl) FILTER (WHERE outcome = 'loss'), 0) AS avg_loss
                    FROM {self.signals_table_name}
                    WHERE outcome IN ('win', 'loss')"""
            )
            row = cursor.fetchone()
            total = row["total"] or 0
            wins = row["wins"] or 0
            losses = row["losses"] or 0
            return {
                "total": total,
                "wins": wins,
                "losses": losses,
                "win_rate": (wins / total * 100.0) if total else 0.0,
                "avg_win": row["avg_win"] or 0.0,
                "avg_loss": row["avg_loss"] or 0.0,
            }
        finally:
            cursor.close()

    def get_open_buy_recommendations(self) -> List[Dict[str, Any]]:
        """Return products with an active BUY recommendation.

        A product is considered to have an open BUY recommendation when its
        most recent signal is a BUY that has not yet been closed by a SELL.

        Returns:
            List of the latest BUY signal record per product.
        """
        cursor = self._get_cursor()
        try:
            cursor.execute(
                f"""SELECT DISTINCT ON (product_id) *
                    FROM {self.signals_table_name}
                    WHERE signal_type IN ('BUY', 'SELL')
                    ORDER BY product_id, signal_time DESC, id DESC"""
            )
            rows = [dict(r) for r in cursor.fetchall()]
            return [r for r in rows if r["signal_type"] == "BUY"]
        except Exception as e:
            logger.error(f"Failed to get open buy recommendations: {e}")
            return []
        finally:
            cursor.close()
