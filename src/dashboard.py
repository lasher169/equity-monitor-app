"""Live dashboard server for equity price monitoring with real-time updates."""

import os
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
import time
import json
from collections import defaultdict, deque
from dotenv import load_dotenv
from storage import Storage
from logger import get_logger, rotating_file_handler
from data.equity_data import (
    AU_INDEX_SYMBOL,
    US_INDEX_SYMBOL,
    fetch_daily_ohlcv,
    fetch_weekly_ohlcv,
)
from data.universe import get_universe
from strategy.scanner import latest_signal_fields, rank_results, scan_universe
from strategy.weinstein import WeinsteinStrategy

load_dotenv(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".env"))

app = Flask(__name__, template_folder='templates', static_folder='static')
# CORS origins are opt-in via DASHBOARD_CORS_ORIGINS (comma-separated). The
# dashboard is same-origin behind nginx, so wildcard CORS is unnecessary.
_CORS_ORIGINS = [o.strip() for o in os.getenv("DASHBOARD_CORS_ORIGINS", "").split(",") if o.strip()]
CORS(app, origins=_CORS_ORIGINS)
socketio = SocketIO(app, cors_allowed_origins=_CORS_ORIGINS, async_mode="threading")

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
# Ranked universe scan output, refreshed alongside the watchlist when
# SCAN_ENABLED is set. Guarded by the same lock as market_data.
scan_results: List[Dict[str, Any]] = []
# Price history holds the daily closes of each watchlist symbol, oldest first.
# A large maxlen bounds memory while still covering a full cached history.
price_history: Dict[str, deque] = defaultdict(lambda: deque(maxlen=100000))
# Latest Weinstein stage of each market index, keyed by index symbol.
index_stages: Dict[str, Optional[str]] = {}
lock = threading.Lock()

# Watchlist of equities shown on the dashboard, comma separated in WATCHLIST.
DEFAULT_WATCHLIST = "AAPL,MSFT,NVDA,AMZN,META,BHP.AX,CBA.AX,CSL.AX"

# Universe scan settings: off by default because a full scan downloads a lot
# of history on first run.
DEFAULT_SCAN_ENABLED = "0"
DEFAULT_SCAN_LIMIT = "300"
DEFAULT_SCAN_EXCHANGES = "NASDAQ,NYSE,ASX"

# How often the background thread re-runs the market data refresh.
DEFAULT_REFRESH_INTERVAL_SECONDS = 21600

# Guards against starting more than one refresh thread.
_refresh_thread: Optional[threading.Thread] = None
_refreshing: bool = False

# Human-readable labels for the Stage enum values carried in signal indicators.
STAGE_LABELS = {
    "STAGE_1": "Stage 1",
    "STAGE_2": "Stage 2",
    "STAGE_3": "Stage 3",
    "STAGE_4": "Stage 4",
}

# Storage for querying buy recommendations from the signals table.
_storage: Optional[Storage] = None

# Maximum number of points returned to the chart (downsampled) to keep
# rendering fast even with a full 24h of high-frequency ticks.
MAX_CHART_POINTS = 1000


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


def set_storage(storage: Storage) -> None:
    """Set the Storage instance used to query buy recommendations.

    Args:
        storage: A Storage instance connected to the signals table.
    """
    global _storage
    _storage = storage


def get_watchlist() -> List[str]:
    """Read the configured watchlist of equity symbols.

    Returns:
        Symbols from the comma-separated WATCHLIST env var, in configured
        order, or DEFAULT_WATCHLIST when the variable is unset or empty.
    """
    raw = os.getenv("WATCHLIST") or DEFAULT_WATCHLIST
    symbols = [symbol.strip() for symbol in raw.split(",") if symbol.strip()]
    return symbols or [s.strip() for s in DEFAULT_WATCHLIST.split(",")]


def _index_symbol_for(symbol: str) -> str:
    """Pick the market index a symbol belongs to.

    Args:
        symbol: Equity ticker, e.g. "AAPL" or "BHP.AX".

    Returns:
        AU_INDEX_SYMBOL for ASX tickers (".AX" suffix), else US_INDEX_SYMBOL.
    """
    return AU_INDEX_SYMBOL if symbol.endswith(".AX") else US_INDEX_SYMBOL


def _latest_indicators(product_id: str, bars: List[dict],
                       index_bars: Optional[List[dict]] = None) -> Dict[str, Any]:
    """Run the Weinstein strategy over a weekly series and take the last read.

    Args:
        product_id: Ticker being evaluated.
        bars: Weekly OHLCV bar dicts, oldest first.
        index_bars: Weekly bars for the symbol's market index; None for no
            filter, an empty list when the index is unavailable.

    Returns:
        The indicators of the last signal that carries a stage, falling back to
        the last signal's indicators, merged with the latest signal fields. An
        empty dict when there is no signal.
    """
    if not bars:
        return {}
    signals = WeinsteinStrategy().evaluate_series(product_id, bars, index_bars,
                                                  track_position=False)
    if not signals:
        return {}
    indicators = next((signal.indicators for signal in reversed(signals)
                       if "stage" in signal.indicators), signals[-1].indicators)
    return {**indicators, **latest_signal_fields(signals, bars, index_bars)}


def _build_symbol_entry(symbol: str, daily: List[dict], weekly: List[dict],
                        index_weekly: Optional[List[dict]]) -> Dict[str, Any]:
    """Build the dashboard record for one watchlist symbol.

    Args:
        symbol: Equity ticker.
        daily: Daily OHLCV bars, oldest first.
        weekly: Weekly OHLCV bars, oldest first.
        index_weekly: Weekly bars of the symbol's market index, or None.

    Returns:
        Dict with the last close, day change, stage readout and 52-week range.
    """
    entry: Dict[str, Any] = {
        "product_id": symbol,
        "price": None,
        "prev_close": None,
        "change_pct": None,
        "time": None,
        "stage": None,
        "ma30w": None,
        "ma_slope": None,
        "mansfield_rs": None,
        "week52_high": None,
        "week52_low": None,
        "signal": None,
        "signal_reasons": [],
        "stop": None,
        "week_ending": None,
    }

    if daily:
        last = daily[-1]
        entry["price"] = last["close"]
        entry["time"] = last["time"].isoformat()
        if len(daily) > 1:
            prev_close = daily[-2]["close"]
            entry["prev_close"] = prev_close
            if prev_close:
                entry["change_pct"] = (last["close"] - prev_close) / prev_close * 100.0

    if weekly:
        window = weekly[-52:]
        highs = [bar["high"] for bar in window if bar.get("high")]
        lows = [bar["low"] for bar in window if bar.get("low")]
        entry["week52_high"] = max(highs) if highs else None
        entry["week52_low"] = min(lows) if lows else None

    try:
        indicators = _latest_indicators(symbol, weekly, index_weekly)
    except Exception as exc:
        logger.warning("Stage evaluation failed for %s: %s", symbol, exc)
        indicators = {}

    entry["stage"] = indicators.get("stage")
    entry["ma30w"] = indicators.get("ma")
    entry["ma_slope"] = indicators.get("ma_slope")
    entry["mansfield_rs"] = indicators.get("mansfield_rs")
    entry["signal"] = indicators.get("signal")
    entry["signal_reasons"] = indicators.get("signal_reasons", [])
    entry["stop"] = indicators.get("stop")
    entry["week_ending"] = indicators.get("week_ending")
    return entry


def _scan_enabled() -> bool:
    """Report whether the universe scan is switched on.

    Returns:
        True when SCAN_ENABLED is set to a truthy value.
    """
    return os.getenv("SCAN_ENABLED", DEFAULT_SCAN_ENABLED).strip().lower() in (
        "1", "true", "yes", "on",
    )


def _refresh_universe_scan(start: str) -> None:
    """Scan the constituent universe and store the ranked results.

    A scan failure is logged and swallowed so the watchlist refresh still
    completes; the previous scan_results are left untouched in that case.

    Args:
        start: Inclusive start date for the fetched history.
    """
    if not _scan_enabled():
        return

    started = time.monotonic()
    try:
        exchanges = [name.strip() for name in
                     os.getenv("SCAN_EXCHANGES", DEFAULT_SCAN_EXCHANGES).split(",")
                     if name.strip()]
        limit = int(os.getenv("SCAN_LIMIT", DEFAULT_SCAN_LIMIT))
        universe = get_universe(exchanges)
        results = scan_universe(universe, exchanges=exchanges, limit=limit, start=start)
        ranked = [result.to_dict() for result in rank_results(results)]
        with lock:
            scan_results.clear()
            scan_results.extend(ranked)
        logger.info("Universe scan ranked %d symbols in %.1fs",
                    len(ranked), time.monotonic() - started)
    except Exception as exc:
        logger.warning("Universe scan failed after %.1fs: %s",
                       time.monotonic() - started, exc)


def refresh_market_data(start: str = "2010-01-01") -> None:
    """Populate market_data and price_history from the equity data layer.

    Fetches the two market indices once, then daily and weekly bars for every
    watchlist symbol, storing the last close, day change, Weinstein stage
    readout and 52-week range. A failure on one symbol is logged and skipped so
    the rest of the watchlist still refreshes.

    Args:
        start: Inclusive start date for the fetched history.
    """
    global _refreshing
    with lock:
        _refreshing = True
    try:
        _do_refresh(start)
    finally:
        with lock:
            _refreshing = False


def _do_refresh(start: str) -> None:
    """Fetch all watchlist symbols and store them in market_data."""
    symbols = get_watchlist()
    index_symbols = sorted({_index_symbol_for(symbol) for symbol in symbols})

    index_weekly: Dict[str, List[dict]] = {}
    for index_symbol in index_symbols:
        try:
            bars = fetch_weekly_ohlcv(index_symbol, start)
        except Exception as exc:
            logger.warning("Failed to fetch index %s: %s", index_symbol, exc)
            bars = []
        index_weekly[index_symbol] = bars
        try:
            stage = _latest_indicators(index_symbol, bars).get("stage")
        except Exception as exc:
            logger.warning("Stage evaluation failed for index %s: %s", index_symbol, exc)
            stage = None
        with lock:
            index_stages[index_symbol] = stage

    for symbol in symbols:
        try:
            daily = fetch_daily_ohlcv(symbol, start)
            weekly = fetch_weekly_ohlcv(symbol, start)
            entry = _build_symbol_entry(
                symbol, daily, weekly, index_weekly.get(_index_symbol_for(symbol), [])
            )
        except Exception as exc:
            logger.warning("Failed to refresh %s: %s", symbol, exc)
            continue

        with lock:
            market_data[symbol] = entry
            history = price_history[symbol]
            history.clear()
            history.extend((bar["time"], bar["close"]) for bar in daily)

    logger.info("Market data refreshed for %d symbols", len(market_data))
    _refresh_universe_scan(start)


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
        Dictionary with the watchlist symbols in configured order, the market
        stage of each index and the ranked universe scan payload.
    """
    with lock:
        symbols = [dict(market_data[symbol]) for symbol in get_watchlist()
                   if symbol in market_data]
        market_stage_us = index_stages.get(US_INDEX_SYMBOL)
        market_stage_au = index_stages.get(AU_INDEX_SYMBOL)
        refreshing = _refreshing
        scan_payload = {
            "enabled": _scan_enabled(),
            "count": len(scan_results),
            "results": [dict(result) for result in scan_results[:100]],
        }

    # Newest bar date across the watchlist, so the UI can show data age
    # instead of implying the prices are live.
    data_as_of = None
    for entry in symbols:
        bar_time = entry.get('time')
        if bar_time and (data_as_of is None or bar_time > data_as_of):
            data_as_of = bar_time

    return _serialize_for_json({
        'total_symbols': len(symbols),
        'symbols': symbols,
        'refreshing': refreshing,
        'data_as_of': data_as_of,
        'market_stage_us': market_stage_us,
        'market_stage_au': market_stage_au,
        'scan': scan_payload,
        'timestamp': datetime.utcnow().isoformat()
    })


def get_trend_summary() -> Dict[str, Any]:
    """Get the count of watchlist symbols in each Weinstein stage.

    Returns:
        Dictionary mapping stage labels to the symbols currently in that stage,
        plus an "Unknown" bucket for symbols without a stage readout.
    """
    with lock:
        symbols = [dict(market_data[symbol]) for symbol in get_watchlist()
                   if symbol in market_data]

    summary: Dict[str, List[str]] = {label: [] for label in STAGE_LABELS.values()}
    summary["Unknown"] = []
    for sym in symbols:
        label = STAGE_LABELS.get(sym.get('stage'), "Unknown")
        summary[label].append(sym['product_id'])

    return {
        'stage_counts': {label: len(members) for label, members in summary.items()},
        'stages': summary,
        'total_symbols': len(symbols),
    }


@app.route('/api/trend_summary')
def trend_summary():
    """API endpoint for trend summary data."""
    return jsonify(get_trend_summary())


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


def _refresh_loop(interval_seconds: int) -> None:
    """Re-run the market data refresh on a fixed interval and push to clients.

    Args:
        interval_seconds: Seconds to sleep between refreshes.
    """
    while True:
        time.sleep(interval_seconds)
        try:
            refresh_market_data()
            socketio.emit('data', get_dashboard_data())
            socket_logger.info("scheduled refresh pushed to clients")
        except Exception as exc:
            logger.warning("Scheduled market data refresh failed: %s", exc)


def _start_refresh_thread() -> None:
    """Start the background refresh thread once for the process lifetime."""
    global _refresh_thread
    if _refresh_thread is not None:
        return
    interval = int(os.getenv("REFRESH_INTERVAL_SECONDS",
                             str(DEFAULT_REFRESH_INTERVAL_SECONDS)))
    _refresh_thread = threading.Thread(
        target=_refresh_loop, args=(interval,), daemon=True,
        name="market-data-refresh",
    )
    _refresh_thread.start()
    logger.info("Market data refresh thread started (every %ds)", interval)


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
    host = host or os.getenv("DASHBOARD_HOST", "127.0.0.1")
    port = port or int(os.getenv("DASHBOARD_PORT", "3001"))

    # Populate the dashboard before serving so the first request already has
    # prices. A network failure must not stop the server from starting.
    logger.info("Loading prices; the page opens once this finishes")
    try:
        refresh_market_data()
    except Exception as exc:
        logger.warning("Initial market data refresh failed: %s", exc)
    _start_refresh_thread()

    # Werkzeug's development server is only allowed when explicitly opted in.
    # Otherwise prefer a real WSGI server (waitress) and fall back to a clear
    # error rather than crashing with Werkzeug's generic RuntimeError.
    allow_dev_server = os.getenv("DASHBOARD_ALLOW_DEV_SERVER", "").lower() in ("1", "true", "yes")
    if allow_dev_server:
        socketio.run(app, host=host, port=port, debug=debug, use_reloader=False,
                     allow_unsafe_werkzeug=True)
        return

    try:
        from waitress import serve
    except ImportError:
        raise RuntimeError(
            "No production WSGI server available. Install waitress "
            "(pip install waitress) or set DASHBOARD_ALLOW_DEV_SERVER=1 to use "
            "the Werkzeug development server."
        ) from None

    logger.info("Serving via waitress on %s:%s", host, port)
    serve(app, host=host, port=port, threads=8)


if __name__ == '__main__':
    run_dashboard(debug=True)
