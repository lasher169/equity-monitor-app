"""Live dashboard server for equity price monitoring with real-time updates."""

import os
import time
import logging
from decimal import Decimal
from pathlib import Path
from flask import Flask, render_template, jsonify, request
from flask_cors import CORS
from flask_socketio import SocketIO, emit
import datetime as _dt
from datetime import datetime, timedelta
from typing import Dict, List, Any, Optional
import threading
import json
from collections import defaultdict, deque
from dotenv import load_dotenv
from storage import Storage
from logger import get_logger, rotating_file_handler
from strategy.trend_tracker import TrendTracker, TrendScore

load_dotenv(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".env"))

app = Flask(__name__, template_folder='templates', static_folder='static')
CORS(app)
socketio = SocketIO(app, cors_allowed_origins="*", async_mode="threading")

logger = get_logger("dashboard")

# Dedicated socket activity log file so WebSocket push/connect events are easy
# to inspect without noise from the main application log.
_app_dir = Path(__file__).parent.parent
_socket_log_path = _app_dir / "socket_monitor.log"
_socket_log_path.parent.mkdir(parents=True, exist_ok=True)
_socket_handler = rotating_file_handler(str(_socket_log_path))
_socket_handler.setFormatter(
    logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
)
socket_logger = logging.getLogger("dashboard.socket")
socket_logger.addHandler(_socket_handler)
socket_logger.setLevel(logging.INFO)
# Prevent duplicate propagation into the root console logger.
socket_logger.propagate = False

market_data: Dict[str, Dict[str, Any]] = {}
# Price history holds points for the current UTC day (12:00 AM UTC boundary).
# A large maxlen bounds memory while still covering a full 24h of ticks.
price_history: Dict[str, deque] = defaultdict(lambda: deque(maxlen=100000))
lock = threading.Lock()

# Storage for querying buy recommendations from the signals table.
_storage: Optional[Storage] = None

VOLUME_THRESHOLD = float(os.getenv("VOLUME_THRESHOLD", "1000000.0"))
PRICE_CHANGE_THRESHOLD = float(os.getenv("FLUCTUATION_THRESHOLD", "0.05"))

# Trend tracker for continuous trend monitoring
_trend_tracker = TrendTracker()

# Maximum number of points returned to the chart (downsampled) to keep
# rendering fast even with a full 24h of high-frequency ticks.
MAX_CHART_POINTS = 1000

# Minimum time between WebSocket broadcasts to the browser. Ticks arrive far
# more frequently than the UI can meaningfully re-render, so we throttle the
# push to avoid flooding the socket with near-identical snapshots.
BROADCAST_INTERVAL_SECONDS = float(os.getenv("BROADCAST_INTERVAL_SECONDS", "1.0"))
_last_broadcast = 0.0


def _utc_day_start(timestamp: datetime) -> datetime:
    """Return the 12:00 AM UTC boundary for the given timestamp.

    Args:
        timestamp: The timestamp to compute the day start for.

    Returns:
        A datetime representing 12:00 AM UTC on the same UTC day.
    """
    return timestamp.replace(hour=0, minute=0, second=0, microsecond=0)


def _serialize_for_json(obj: Any) -> Any:
    """Recursively convert non-JSON-serializable values for Socket.IO emit.

    Handles Decimal (from psycopg2 NUMERIC columns) -> float, and
    datetime/date (from database timestamp columns) -> ISO 8601 string.
    Dicts, lists, and tuples are traversed; other values are returned as-is.

    Args:
        obj: The object to convert (dict, list, tuple, Decimal, datetime, or primitive).

    Returns:
        A JSON-serializable copy of the object.
    """
    if isinstance(obj, Decimal):
        return float(obj)
    if isinstance(obj, _dt.datetime):
        return obj.isoformat()
    if isinstance(obj, _dt.date) and not isinstance(obj, _dt.datetime):
        return obj.isoformat()
    if isinstance(obj, dict):
        return {k: _serialize_for_json(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_serialize_for_json(v) for v in obj]
    if isinstance(obj, tuple):
        return tuple(_serialize_for_json(v) for v in obj)
    return obj


def _downsample(points: List[Any], max_points: int) -> List[Any]:
    """Evenly sample a list down to at most max_points entries.

    Args:
        points: The full list of points.
        max_points: Maximum number of points to return.

    Returns:
        A downsampled list preserving the first and last points.
    """
    n = len(points)
    if n <= max_points:
        return points
    step = n / max_points
    sampled = [points[int(i * step)] for i in range(max_points - 1)]
    sampled.append(points[-1])
    return sampled


def update_market_data(product_id: str, price: float, volume_24h: float,
                       last_size: float, best_bid: float, best_ask: float) -> None:
    """Update equity data with new price information.
    
    Args:
        product_id: The equity symbol identifier.
        price: Current price.
        volume_24h: 24-hour trading volume.
        best_bid: Best bid price.
        best_ask: Best ask price.
    """
    with lock:
        timestamp = datetime.utcnow()
        day_start = _utc_day_start(timestamp)

        # Restart the graph at 12:00 AM UTC: if the stored history belongs to a
        # previous UTC day, clear it so the new day starts fresh.
        hist = price_history[product_id]
        if hist and _utc_day_start(hist[0][0]) < day_start:
            hist.clear()

        if product_id not in market_data:
            market_data[product_id] = {
                'product_id': product_id,
                'price': price,
                'volume_24h': volume_24h,
                'last_size': last_size,
                'best_bid': best_bid,
                'best_ask': best_ask,
                'timestamp': timestamp.isoformat(),
                'high': price,
                'low': price,
                'price_change_pct': 0.0,
                'price_change': 0.0,
                'is_trending': False,
                'is_high_volume': volume_24h >= VOLUME_THRESHOLD,
                'volume_signal': None,
            }
            price_history[product_id].append((timestamp, price))
        else:
            old_price = market_data[product_id]['price']
            price_change = (price - old_price) / old_price if old_price != 0 else 0
            price_diff = price - old_price
            
            volume_signal = None
            if volume_24h >= VOLUME_THRESHOLD:
                volume_signal = 'BUY' if price_change > 0 else 'SELL'
            
            market_data[product_id].update({
                'price': price,
                'volume_24h': volume_24h,
                'last_size': last_size,
                'best_bid': best_bid,
                'best_ask': best_ask,
                'timestamp': timestamp.isoformat(),
                'price_change_pct': price_change * 100,
                'price_change': price_diff,
                'is_high_volume': volume_24h >= VOLUME_THRESHOLD,
                'volume_signal': volume_signal,
            })
            
            if market_data[product_id]['high'] < price:
                market_data[product_id]['high'] = price
            if market_data[product_id]['low'] > price:
                market_data[product_id]['low'] = price
            
            price_history[product_id].append((timestamp, price))
            
            prices = [p for _, p in price_history[product_id]]
            if len(prices) >= 10:
                min_price = min(prices)
                max_price = max(prices)
                fluctuation = (max_price - min_price) / min_price if min_price > 0 else 0
                market_data[product_id]['is_trending'] = fluctuation >= PRICE_CHANGE_THRESHOLD
            
            # Compute continuous trend score for monitoring
            volumes = [v for _, v in price_history[product_id]] if len(price_history[product_id]) > 0 else []
            trend_score = _trend_tracker.compute_trend_score(prices, [])
            market_data[product_id]['trend_score'] = trend_score.score
            market_data[product_id]['trend_strength'] = trend_score.strength
            market_data[product_id]['trend_direction'] = trend_score.direction
            market_data[product_id]['trend_duration'] = trend_score.duration_bars


def set_storage(storage: Storage) -> None:
    """Set the Storage instance used to query buy recommendations.

    Args:
        storage: A Storage instance connected to the signals table.
    """
    global _storage
    _storage = storage


@app.teardown_appcontext
def _close_db_connection(exc):
    """Close the current request thread's DB connection after each request.

    Flask runs each request in its own thread by default, and Storage lazily
    creates a psycopg2 connection per thread. Closing it here prevents a
    connection leak that would otherwise exhaust PostgreSQL's max_connections.
    """
    if _storage is not None:
        _storage.close_current_thread_conn()


def get_dashboard_data() -> Dict[str, Any]:
    """Get formatted data for dashboard display.
    
    Returns:
        Dictionary with equity data sorted by relevance.
    """
    with lock:
        all_symbols = list(market_data.values())
    
    high_volume = [c for c in all_symbols if c['is_high_volume']]
    trending = [c for c in all_symbols if c['is_trending']]
    
    high_volume.sort(key=lambda x: x['last_size'], reverse=True)
    trending.sort(key=lambda x: abs(x['price_change_pct']), reverse=True)

    # Buy recommendations from the signals table (open BUY signals).
    # Enrich each with the current live price so the panel reflects the
    # present state rather than the price at the time the signal fired.
    buy_recommendations: List[Dict[str, Any]] = []
    if _storage is not None:
        try:
            buy_recommendations = _storage.get_open_buy_recommendations()
        except Exception as e:
            print(f"Failed to load buy recommendations: {e}")

    live_by_id = {c['product_id']: c for c in all_symbols}
    for rec in buy_recommendations:
        live = live_by_id.get(rec['product_id'])
        if live is not None:
            rec['current_price'] = live['price']
            entry = rec.get('price')
            if entry:
                entry = float(entry)
                rec['change_since_buy_pct'] = (live['price'] - entry) / entry * 100.0
            else:
                rec['change_since_buy_pct'] = 0.0
        else:
            rec['current_price'] = rec.get('price')
            rec['change_since_buy_pct'] = 0.0

    # Order recommendations by when the BUY was placed, most recent first.
    # The SQL query returns rows ordered by product_id (DISTINCT ON), so we
    # re-sort here by signal_time descending.
    buy_recommendations.sort(
        key=lambda r: r.get('signal_time') or datetime.min,
        reverse=True,
    )

    return _serialize_for_json({
        'total_symbols': len(all_symbols),
        'high_volume': high_volume[:20],
        'trending': trending[:20],
        'buy_recommendations': buy_recommendations,
        'all_symbols': sorted(all_symbols, key=lambda x: x['timestamp'], reverse=True),
        'timestamp': datetime.utcnow().isoformat()
    })


def get_trend_summary() -> Dict[str, Any]:
    """Get summary of trend tracking across all symbols.
    
    Returns:
        Dictionary with trend scores, strength distribution, and lifecycle events.
    """
    with lock:
        all_symbols = list(market_data.values())
    
    # Aggregate trend statistics
    bullish_count = sum(1 for s in all_symbols if s.get('trend_direction') == 'bullish')
    bearish_count = sum(1 for s in all_symbols if s.get('trend_direction') == 'bearish')
    neutral_count = sum(1 for s in all_symbols if s.get('trend_direction') == 'neutral')
    
    strong_trends = [s for s in all_symbols if s.get('trend_strength') == 'strong']
    moderate_trends = [s for s in all_symbols if s.get('trend_strength') == 'moderate']
    weak_trends = [s for s in all_symbols if s.get('trend_strength') == 'weak']
    
    # Sort by trend score for relevance
    strong_trends.sort(key=lambda x: abs(x.get('trend_score', 0)), reverse=True)
    
    return {
        'direction_distribution': {
            'bullish': bullish_count,
            'bearish': bearish_count,
            'neutral': neutral_count,
        },
        'strength_distribution': {
            'strong': len(strong_trends),
            'moderate': len(moderate_trends),
            'weak': len(weak_trends),
        },
        'strong_trends': [s['product_id'] for s in strong_trends[:10]],
        'total_duration': sum(s.get('trend_duration', 0) for s in all_symbols),
    }


@app.route('/api/trend_summary')
def trend_summary():
    """API endpoint for trend summary data."""
    return jsonify(get_trend_summary())


def broadcast_dashboard_data() -> None:
    """Push the latest dashboard snapshot to all connected browsers.

    Throttled so high-frequency ticks don't flood the socket. Called from the
    WebSocket callback after each data update; the browser renders the full
    snapshot on every received message.
    """
    global _last_broadcast
    now = time.time()
    if now - _last_broadcast < BROADCAST_INTERVAL_SECONDS:
        return
    _last_broadcast = now
    data = get_dashboard_data()
    try:
        socketio.emit('data', data)
        socket_logger.info(
            f"broadcast data total_symbols={data['total_symbols']} "
            f"high_volume={len(data['high_volume'])} "
            f"trending={len(data['trending'])} "
            f"buy_recs={len(data['buy_recommendations'])}"
        )
    except Exception as e:
        socket_logger.error(f"broadcast failed: {e}")


@socketio.on('connect')
def _handle_connect():
    """Send the current snapshot immediately when a browser connects."""
    sid = request.sid
    socket_logger.info(f"client connected sid={sid}")
    try:
        data = get_dashboard_data()
        emit('data', data)
        socket_logger.info(
            f"initial data sent to {sid} total_symbols={data['total_symbols']}"
        )
    except Exception as e:
        socket_logger.error(f"connect emit failed: {e}")


@app.route('/')
def dashboard():
    """Serve the main dashboard page."""
    return render_template('index.html')


@app.route('/api/data')
def get_data():
    """API endpoint for dashboard data."""
    return jsonify(get_dashboard_data())


@app.route('/api/symbol/<product_id>')
def get_symbol(product_id):
    """API endpoint for specific symbol details."""
    with lock:
        sym = market_data.get(product_id)
    
    if not sym:
        return jsonify({'error': 'Symbol not found'}), 404
    
    with lock:
        history = list(price_history[product_id])
    prices = [(t.isoformat(), p) for t, p in _downsample(history, MAX_CHART_POINTS)]
    
    return jsonify({
        'symbol': sym,
        'price_history': prices
    })


def run_dashboard(host: str = None, port: int = None, debug: bool = False,
                  storage: Storage = None):
    """Start the Flask dashboard server.
    
    Args:
        host: Host to bind to (defaults to DASHBOARD_HOST env var).
        port: Port to bind to (defaults to DASHBOARD_PORT env var).
        debug: Whether to run in debug mode.
        storage: Optional Storage instance for querying buy recommendations.
    """
    if storage is not None:
        set_storage(storage)
    host = host or os.getenv("DASHBOARD_HOST", "0.0.0.0")
    port = port or int(os.getenv("DASHBOARD_PORT", "3001"))
    socketio.run(app, host=host, port=port, debug=debug, use_reloader=False,
                 allow_unsafe_werkzeug=True)


if __name__ == '__main__':
    run_dashboard(debug=True)
