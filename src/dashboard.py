"""Live dashboard server for equity price monitoring with real-time updates."""

import hmac
import os
import logging
from decimal import Decimal
from pathlib import Path
from flask import Flask, Response, render_template, jsonify, request
from flask_cors import CORS
from flask_socketio import SocketIO, emit
import datetime as _dt
from datetime import datetime, timedelta
from typing import Dict, List, Any, Optional, Tuple
from zoneinfo import ZoneInfo
import threading
import time
import json
from collections import defaultdict, deque
from dotenv import load_dotenv
from storage import Storage
from logger import get_logger, rotating_file_handler
from data.bulk import START as HISTORY_START, get_companies, pending, update_cache
from data import ibkr_flex
from data.signal_history import save_week
from data import fundamentals, industries, removals
from data.universe import listed_symbols, refresh_listings
from data.equity_data import (
    AU_INDEX_SYMBOL,
    US_INDEX_SYMBOL,
    fetch_daily_ohlcv,
    fetch_weekly_ohlcv,
    load_daily_ohlcv,
    load_weekly_ohlcv,
)
from strategy.holdings import review_holdings
from strategy.graham import screen as graham_screen
from strategy.indicators import Indicators
from strategy.market_share import industry_shares, margin_ranks
from strategy.scanner import latest_signal_fields, rank_results, scan_universe
from strategy.weinstein import WeinsteinStrategy

load_dotenv(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".env"))

app = Flask(__name__, template_folder='templates', static_folder='static')
# CORS origins are opt-in via DASHBOARD_CORS_ORIGINS (comma-separated). The
# dashboard is same-origin behind nginx, so wildcard CORS is unnecessary.
_CORS_ORIGINS = [o.strip() for o in os.getenv("DASHBOARD_CORS_ORIGINS", "").split(",") if o.strip()]
CORS(app, origins=_CORS_ORIGINS)
# Waitress cannot hand a connection over to a WebSocket, so live updates use
# ordinary requests (long polling) and never try to upgrade.
socketio = SocketIO(app, cors_allowed_origins=_CORS_ORIGINS, async_mode="threading",
                    transports=["polling"], allow_upgrades=False)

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
# WATCHLIST=ALL shows every company on SCAN_EXCHANGES instead.
DEFAULT_WATCHLIST = "AAPL,MSFT,NVDA,AMZN,META,BHP.AX,CBA.AX,CSL.AX"

# Market scan settings. The scan is always on with WATCHLIST=ALL; otherwise it
# is off by default because it downloads a lot of history on first run.
# SCAN_LIMIT is ignored with WATCHLIST=ALL.
DEFAULT_SCAN_ENABLED = "0"
DEFAULT_SCAN_LIMIT = "300"
SCAN_RESULTS_FILE = Path("data_cache") / "scan_results.json"
MAX_PAGE_SIZE = 200
DEFAULT_SCAN_EXCHANGES = "NASDAQ,NYSE,ASX"

# Everything is updated once a week. 10am Saturday in Sydney is after Friday's
# close in New York all year round.
DEFAULT_UPDATE_DAY = "Saturday"
DEFAULT_UPDATE_TIME = "10:00"
DEFAULT_UPDATE_TIMEZONE = "Australia/Sydney"
#: After the weekly update, prices are tried again hourly while more than this
#: share of companies still lack them, which means Yahoo stopped answering.
MISSING_RETRY_SHARE = 0.05
MISSING_RETRIES = 6
RETRY_WAIT_SECONDS = 3600
DAYS = ("MONDAY", "TUESDAY", "WEDNESDAY", "THURSDAY", "FRIDAY", "SATURDAY", "SUNDAY")

# Guards against starting more than one refresh thread.
_refresh_thread: Optional[threading.Thread] = None
_refreshing: bool = False

# Holdings read from IBKR. Kept in memory and served only by /api/holdings.
holdings_state: Dict[str, Any] = {"rows": [], "error": None, "as_of": None}
_holdings_lock = threading.Lock()

# Only one market scan runs at a time; scan_status is what the page shows.
_scan_lock = threading.Lock()
scan_status: str = ""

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


def _authorised() -> bool:
    """Check the request's password; always true when none is configured."""
    password = os.getenv("DASHBOARD_PASSWORD")
    if not password:
        return True
    given = request.authorization.password if request.authorization else None
    return given is not None and hmac.compare_digest(given.encode(), password.encode())


@app.before_request
def _require_password():
    """Ask for DASHBOARD_PASSWORD on every page and API call when it is set."""
    if not _authorised():
        return Response("Password required", 401,
                        {"WWW-Authenticate": 'Basic realm="Equity Monitor", charset="UTF-8"'})
    return None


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


def _watch_all() -> bool:
    """Report whether the watchlist is every listed company."""
    return (os.getenv("WATCHLIST") or "").strip().upper() == "ALL"


def get_watchlist() -> List[str]:
    """Read the configured watchlist of equity symbols.

    Returns:
        Symbols from the comma-separated WATCHLIST env var, in configured
        order, or DEFAULT_WATCHLIST when the variable is unset or empty. Empty
        with WATCHLIST=ALL, which is served from the market scan instead.
    """
    if _watch_all():
        return []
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
        True with WATCHLIST=ALL or when SCAN_ENABLED is set to a truthy value.
    """
    return _watch_all() or os.getenv("SCAN_ENABLED", DEFAULT_SCAN_ENABLED).strip().lower() in (
        "1", "true", "yes", "on",
    )


def _set_scan_status(text: str) -> None:
    """Record what the market scan is doing and tell open pages."""
    global scan_status
    with lock:
        scan_status = text
    socketio.emit('scan_status', text)


def _attach_industries(rows: Optional[List[Dict[str, Any]]] = None) -> None:
    """Add each company's sector and industry to the scan rows, in place."""
    try:
        exchanges = os.getenv("SCAN_EXCHANGES", DEFAULT_SCAN_EXCHANGES).split(",")
        known = industries.industry_map(get_companies(exchanges), str(SCAN_RESULTS_FILE.parent))
    except Exception as exc:
        logger.warning("Industries not loaded: %s", exc)
        return
    with lock:
        for row in scan_results if rows is None else rows:
            row["sector"], row["industry"] = known.get(row["symbol"], (None, None))


def _update_industries() -> None:
    """Look up US industries that are unknown or old, then show them."""
    try:
        exchanges = os.getenv("SCAN_EXCHANGES", DEFAULT_SCAN_EXCHANGES).split(",")
        us = [row["symbol"] for row in get_companies(exchanges) if row["exchange"] != "ASX"]
        if industries.update_us(us, str(SCAN_RESULTS_FILE.parent)):
            _attach_industries()
            _attach_accounts()  # industry shares follow the industries
    except Exception as exc:
        logger.warning("Industries not updated: %s", exc)


def _attach_accounts(rows: Optional[List[Dict[str, Any]]] = None) -> None:
    """Add the Graham score, industry revenue share and margin rank to the
    scan rows, in place.

    The industry measures need every row's industry, so industries are
    attached first.
    """
    saved = fundamentals.load(str(SCAN_RESULTS_FILE.parent))
    with lock:
        rows = scan_results if rows is None else rows
        shares = industry_shares(rows, {symbol: accounts.get("revenue")
                                        for symbol, accounts in saved.items()})
        margins = margin_ranks(rows, {symbol: accounts.get("operating_margins")
                                      for symbol, accounts in saved.items()})
        for row in rows:
            result = graham_screen(saved.get(row["symbol"]), row.get("price"))
            row["graham_score"] = result["score"] if result else None
            row["graham_tests"] = result["tests"] if result else None
            row["pe"] = result["pe"] if result else None
            row["pb"] = result["pb"] if result else None
            row["revenue"] = (saved.get(row["symbol"]) or {}).get("revenue")
            share = shares.get(row["symbol"])
            row["industry_share"], row["industry_rank"], row["industry_peers"] = \
                share if share else (None, None, None)
            margin = margins.get(row["symbol"])
            (row["margin"], row["margin_rank"], row["margin_peers"],
             row["margin_median"]) = margin if margin else (None, None, None, None)


def _update_company_data() -> None:
    """Look up industries, then company accounts, one after the other.

    Both come from Yahoo, so they take turns rather than doubling the rate of
    requests. Accounts are looked up in scan order, so buy signals and Stage 2
    companies are scored first.
    """
    _update_industries()
    try:
        exchanges = os.getenv("SCAN_EXCHANGES", DEFAULT_SCAN_EXCHANGES).split(",")
        with lock:
            ranked = [row["symbol"] for row in scan_results]
        listed = [row["symbol"] for row in get_companies(exchanges)]
        known = set(listed)
        order = [symbol for symbol in ranked if symbol in known]
        order += sorted(known - set(order))
        if fundamentals.update(order, str(SCAN_RESULTS_FILE.parent)):
            _attach_accounts()
            socketio.emit('data', get_dashboard_data())
    except Exception as exc:
        logger.warning("Company accounts not updated: %s", exc)


def _load_saved_scan() -> None:
    """Show the previous scan until a new one is ready."""
    try:
        saved = json.loads(SCAN_RESULTS_FILE.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return
    with lock:
        if not scan_results:
            scan_results.extend(saved)
    _attach_industries()
    _attach_accounts()
    logger.info("Loaded %d saved scan results", len(saved))


def _scan_cached(companies: List[dict]) -> None:
    """Judge every cached company and publish the ranked results."""
    started = time.monotonic()

    def progress(done: int, total: int, _symbol: str) -> None:
        if done % 500 == 0:
            _set_scan_status(f"Analysing {done:,} of {total:,} companies")

    results = scan_universe(companies, start=HISTORY_START, cached_only=True,
                            progress=progress)
    ranked = [result.to_dict() for result in rank_results(results)]
    if not ranked:
        return
    _attach_industries(ranked)
    _attach_accounts(ranked)
    with lock:
        scan_results[:] = ranked
    SCAN_RESULTS_FILE.parent.mkdir(parents=True, exist_ok=True)
    partial = SCAN_RESULTS_FILE.with_suffix(".tmp")
    partial.write_text(json.dumps(ranked), encoding="utf-8")
    os.replace(partial, SCAN_RESULTS_FILE)
    logger.info("Market scan ranked %d of %d companies in %.0fs",
                len(ranked), len(companies), time.monotonic() - started)
    with lock:
        markets = {"US": index_stages.get(US_INDEX_SYMBOL),
                   "AU": index_stages.get(AU_INDEX_SYMBOL)}
    try:
        saved = save_week(ranked, markets)
        if saved:
            logger.info("Saved this week's signals to %s", saved)
    except Exception as exc:
        logger.warning("Could not save this week's signals: %s", exc)
    socketio.emit('data', get_dashboard_data())


def _refresh_market_scan() -> None:
    """Scan what is cached, download what is missing or old, then scan again.

    A scan already running is waited for, not skipped. Failures are logged and
    leave the previous results in place.
    """
    _scan_lock.acquire()
    try:
        exchanges = os.getenv("SCAN_EXCHANGES", DEFAULT_SCAN_EXCHANGES).split(",")
        companies = get_companies(exchanges)
        if not _watch_all():
            companies = companies[:int(os.getenv("SCAN_LIMIT", DEFAULT_SCAN_LIMIT))]
        _set_scan_status("Analysing companies")
        _scan_cached(companies)
        downloaded = update_cache(
            [US_INDEX_SYMBOL, AU_INDEX_SYMBOL] + [row["symbol"] for row in companies],
            progress=lambda done, total: _set_scan_status(
                f"Downloading prices: {done:,} of {total:,} companies"))
        if downloaded:
            _scan_cached(companies)
    except Exception as exc:
        logger.warning("Market scan failed: %s", exc)
    finally:
        _set_scan_status("")
        _scan_lock.release()


def _update_removals() -> None:
    """Record companies gone since the saved weekly results, then find out why."""
    cache_dir = str(SCAN_RESULTS_FILE.parent)
    try:
        exchanges = os.getenv("SCAN_EXCHANGES", DEFAULT_SCAN_EXCHANGES).split(",")
        found = removals.backfill(listed_symbols(exchanges, cache_dir), cache_dir)
        if found:
            logger.info("Found %d companies that left the lists before they were tracked", found)
        removals.update_official(cache_dir)
        removals.update_news(cache_dir)
    except Exception as exc:
        logger.warning("Removed tickers not updated: %s", exc)


def _holdings_enabled() -> bool:
    """Holdings need IBKR settings and a password protecting the page."""
    return ibkr_flex.configured() and bool(os.getenv("DASHBOARD_PASSWORD"))


def _refresh_holdings() -> None:
    """Read holdings from IBKR and judge them; keep the old ones on failure."""
    if not _holdings_lock.acquire(blocking=False):
        return
    try:
        root = ibkr_flex.fetch_statement(os.environ["IBKR_FLEX_TOKEN"],
                                         os.environ["IBKR_FLEX_QUERY_ID"])
        holdings = ibkr_flex.parse_holdings(root)
        rows = review_holdings(holdings)
        statement = root.find(".//FlexStatement")
        as_of = statement.get("toDate") if statement is not None else None
        with lock:
            holdings_state.update(rows=rows, error=None, as_of=as_of)
        logger.info("Holdings refreshed from IBKR")
    except ibkr_flex.FlexError as exc:
        logger.warning("Holdings not refreshed: %s", exc)
        with lock:
            holdings_state["error"] = str(exc)
    except Exception as exc:
        # The details could include holdings, so only the type is logged.
        logger.warning("Holdings not refreshed: %s", type(exc).__name__)
        with lock:
            holdings_state["error"] = "Holdings could not be processed"
    finally:
        _holdings_lock.release()


def refresh_market_data(start: str = "2010-01-01", wait: bool = False) -> None:
    """Populate market_data and price_history from the equity data layer.

    Fetches the two market indices once, then daily and weekly bars for every
    watchlist symbol, storing the last close, day change, Weinstein stage
    readout and 52-week range. A failure on one symbol is logged and skipped so
    the rest of the watchlist still refreshes.

    Args:
        start: Inclusive start date for the fetched history.
        wait: Run the market scan and the holdings review one after the other
            and return when both are done. Otherwise they run in the background
            so that the page is not kept waiting.
    """
    global _refreshing
    with lock:
        _refreshing = True
    try:
        _do_refresh(start)
    finally:
        with lock:
            _refreshing = False
    steps = ([_refresh_market_scan, _update_removals] if _scan_enabled() else []) + \
        ([_refresh_holdings] if _holdings_enabled() else []) + \
        ([_update_company_data] if _scan_enabled() else [])
    if wait:
        for step in steps:
            step()
    else:
        for step in steps:
            threading.Thread(target=step, daemon=True, name=step.__name__).start()


def _do_refresh(start: str) -> None:
    """Fetch all watchlist symbols and store them in market_data."""
    if _scan_enabled():
        # Lists first, so that no price is downloaded for a delisted company.
        _set_scan_status("Checking ticker lists")
        try:
            refresh_listings(os.getenv("SCAN_EXCHANGES", DEFAULT_SCAN_EXCHANGES).split(","))
        except Exception as exc:
            logger.warning("Ticker lists not checked: %s", exc)
    symbols = get_watchlist()
    index_symbols = sorted({_index_symbol_for(symbol) for symbol in symbols}
                           or {US_INDEX_SYMBOL, AU_INDEX_SYMBOL})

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
        stage of each index and a summary of the market scan. The scanned
        companies themselves are served a page at a time by /api/market.
    """
    with lock:
        symbols = [dict(market_data[symbol]) for symbol in get_watchlist()
                   if symbol in market_data]
        market_stage_us = index_stages.get(US_INDEX_SYMBOL)
        market_stage_au = index_stages.get(AU_INDEX_SYMBOL)
        refreshing = _refreshing
        scan_payload = {
            "enabled": _scan_enabled(),
            "watch_all": _watch_all(),
            "count": len(scan_results),
            "stage2": sum(row["stage"] == "STAGE_2" for row in scan_results),
            "buys": sum(row["signal"] == "BUY" for row in scan_results),
            "week_ending": max((row["week_ending"] for row in scan_results
                                if row["week_ending"]), default=None),
            "status": scan_status,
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
        if _watch_all():
            symbols = [{"product_id": row["symbol"], "stage": row["stage"]}
                       for row in scan_results]
        else:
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
    # Socket connections do not pass through before_request.
    if not _authorised():
        return False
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


def _passes_graham(row: Dict[str, Any], wanted: List[int]) -> bool:
    """Whether the row passes every wanted Graham test (by number, from 0)."""
    tests = row.get("graham_tests") or []
    return all(test < len(tests) and tests[test][1] is True for test in wanted)


def _has_share(row: Dict[str, Any], wanted: str) -> bool:
    """Whether the row leads its industry ("leader") or holds at least the
    given percentage of its industry's revenue; any row when nothing is wanted."""
    if not wanted:
        return True
    if wanted == "leader":
        return row.get("industry_rank") == 1
    try:
        return (row.get("industry_share") or 0) * 100 >= float(wanted)
    except ValueError:
        return True


def _has_margin(row: Dict[str, Any], wanted: str) -> bool:
    """Whether the row's operating margin ranks as wanted in its industry:
    "top" (highest), "quarter" (top quarter) or "median" (above the median);
    any row when nothing is wanted."""
    if wanted not in ("top", "quarter", "median"):
        return True
    rank, peers = row.get("margin_rank"), row.get("margin_peers")
    if not rank or not peers:
        return False
    if wanted == "top":
        return rank == 1
    if wanted == "quarter":
        return rank <= max(1, peers // 4)
    return row["margin"] > row["margin_median"]


@app.route('/api/market')
def get_market():
    """One page of scanned companies, best first.

    Query: ``q`` (ticker or name), ``exchange``, ``stage``, ``signal``,
    ``sector``, ``graham_tests`` (comma-separated Graham test numbers from
    0, every one of which must be passed), ``share`` ("leader", or the
    smallest share of industry revenue in percent), ``margin`` ("top",
    "quarter" or "median": highest margin in the industry, top quarter of
    it, or above its median), ``page`` (from 1) and ``size``. The reply also lists the sectors found on the chosen
    exchange, for the filter.
    """
    query = request.args.get("q", "").strip().upper()
    wanted = {key: request.args.get(key, "") for key in ("exchange", "stage", "signal", "sector")}
    graham_tests = [int(test) for test in request.args.get("graham_tests", "").split(",")
                    if test.strip().isdigit()]
    size = min(MAX_PAGE_SIZE, max(1, request.args.get("size", 50, type=int)))
    with lock:
        rows = list(scan_results)
    sectors = sorted({row["sector"] for row in rows if row.get("sector")
                      and (not wanted["exchange"] or row.get("exchange") == wanted["exchange"])})
    rows = [row for row in rows
            if all(not value or row.get(key) == value for key, value in wanted.items())
            and (not query or query in row["symbol"].upper()
                 or query in (row.get("name") or "").upper())
            and _passes_graham(row, graham_tests)
            and _has_share(row, request.args.get("share", ""))
            and _has_margin(row, request.args.get("margin", ""))]
    pages = max(1, -(-len(rows) // size))
    page = min(pages, max(1, request.args.get("page", 1, type=int)))
    return jsonify({"total": len(rows), "page": page, "pages": pages, "size": size,
                    "sectors": sectors, "rows": rows[(page - 1) * size:page * size]})


@app.route('/api/removals')
def get_removals():
    """Tickers that left the exchange lists, newest first, with headlines."""
    rows = removals.recent(str(SCAN_RESULTS_FILE.parent))
    return jsonify({"rows": rows, "trending": sum(1 for row in rows if row.get("trending"))})


@app.route('/api/holdings')
def get_holdings():
    """Holdings with stage, stop and action. Never sent over the socket."""
    if not ibkr_flex.configured():
        return jsonify({"status": "off"})
    if not _holdings_enabled():
        return jsonify({"status": "needs_password"})
    with lock:
        return jsonify({"status": "on", **holdings_state})


@app.route('/api/symbol/<product_id>')
def get_symbol(product_id):
    """API endpoint for specific symbol details."""
    with lock:
        sym = market_data.get(product_id)
        history = list(price_history[product_id]) if sym else []
        if not sym:
            sym = next((row for row in scan_results if row["symbol"] == product_id), None)

    if not sym:
        return jsonify({'error': 'Symbol not found'}), 404

    if not history:
        history = [(bar["time"], bar["close"])
                   for bar in load_daily_ohlcv(product_id, HISTORY_START)]
    prices = [(t.isoformat(), p) for t, p in _downsample(history, MAX_CHART_POINTS)]

    return jsonify({
        'symbol': sym,
        'price_history': prices,
        'weekly': _weekly_chart(product_id),
        'ma_weeks': WeinsteinStrategy().ma_period,
        'short_ma_weeks': SHORT_MA_WEEKS,
    })


#: Weeks in the faster average drawn on the chart for context. Weinstein
#: mentions it for traders; the app's rules do not use it.
SHORT_MA_WEEKS = 10


def _weekly_chart(symbol: str) -> List[List[Any]]:
    """Completed weekly closes with the 30-week average, as the stages use them.

    Returns:
        [week, close, average, short average] rows, oldest first; each average
        is None until enough weeks have passed. Empty when no prices are saved.
    """
    try:
        bars = load_weekly_ohlcv(symbol, HISTORY_START)
    except Exception as exc:
        logger.warning("Weekly chart unavailable for %s: %s", symbol, exc)
        return []
    closes = [float(bar["close"]) for bar in bars]
    average = Indicators.sma(closes, WeinsteinStrategy().ma_period)
    short = Indicators.sma(closes, SHORT_MA_WEEKS)
    rounded = lambda value: None if value is None else round(value, 6)
    return [[bar["time"].date().isoformat(), close, rounded(ma), rounded(fast)]
            for bar, close, ma, fast in zip(bars, closes, average, short)]


def _update_schedule() -> Tuple[int, _dt.time, ZoneInfo]:
    """The weekly update's day (0 = Monday), time and timezone, from settings."""
    day = (os.getenv("UPDATE_DAY") or DEFAULT_UPDATE_DAY).strip().upper()
    if day not in DAYS:
        logger.warning("UPDATE_DAY=%s is not a day; using %s", day, DEFAULT_UPDATE_DAY)
        day = DEFAULT_UPDATE_DAY.upper()
    text = os.getenv("UPDATE_TIME") or DEFAULT_UPDATE_TIME
    try:
        hour, minute = (int(part) for part in text.strip().split(":"))
        at = _dt.time(hour, minute)
    except ValueError:
        logger.warning("UPDATE_TIME=%s is not a time like 10:00; using %s",
                       text, DEFAULT_UPDATE_TIME)
        at = _dt.time(10, 0)
    name = os.getenv("UPDATE_TIMEZONE") or DEFAULT_UPDATE_TIMEZONE
    try:
        zone = ZoneInfo(name)
    except Exception:
        logger.warning("UPDATE_TIMEZONE=%s is unknown; using %s", name, DEFAULT_UPDATE_TIMEZONE)
        zone = ZoneInfo(DEFAULT_UPDATE_TIMEZONE)
    return DAYS.index(day), at, zone


def _next_update(now: datetime, weekday: int, at: _dt.time) -> datetime:
    """The first update after ``now`` (timezone-aware), in now's timezone."""
    day = now.date() + timedelta(days=(weekday - now.weekday()) % 7)
    when = datetime.combine(day, at, now.tzinfo)
    if when <= now:
        when = datetime.combine(day + timedelta(days=7), at, now.tzinfo)
    return when


def _refresh_loop() -> None:
    """Run the weekly update at its scheduled time and push it to clients."""
    weekday, at, zone = _update_schedule()
    while True:
        when = _next_update(datetime.now(zone), weekday, at)
        logger.info("Next update: %s", when.strftime("%a %d %b %Y %H:%M %Z"))
        # Short sleeps, so a changed clock or a suspended machine cannot make
        # the update badly late.
        while time.time() < when.timestamp():
            time.sleep(min(600.0, when.timestamp() - time.time()))
        try:
            _weekly_update()
            socketio.emit('data', get_dashboard_data())
            socket_logger.info("scheduled refresh pushed to clients")
        except Exception as exc:
            logger.warning("Scheduled market data refresh failed: %s", exc)


def _missing_prices() -> Tuple[int, int]:
    """Companies still without this week's prices, and how many there are."""
    if not _scan_enabled():
        return 0, 0
    companies = get_companies(os.getenv("SCAN_EXCHANGES", DEFAULT_SCAN_EXCHANGES).split(","))
    if not _watch_all():
        companies = companies[:int(os.getenv("SCAN_LIMIT", DEFAULT_SCAN_LIMIT))]
    return len(pending([row["symbol"] for row in companies])), len(companies)


def _weekly_update(sleep=time.sleep) -> None:
    """One step after another: ticker lists, indexes, prices, analysis, holdings.

    If Yahoo stops answering part way, the prices and analysis are tried
    again hourly, so that the week's results are complete well before Sunday.
    """
    started = time.monotonic()
    refresh_market_data(wait=True)
    for attempt in range(MISSING_RETRIES):
        missing, total = _missing_prices()
        if missing <= total * MISSING_RETRY_SHARE:
            break
        logger.warning("%d of %d companies still lack this week's prices; "
                       "trying again in an hour", missing, total)
        sleep(RETRY_WAIT_SECONDS)
        _refresh_market_scan()
    missing, total = _missing_prices()
    logger.info("Weekly update finished in %.0f minutes: %d of %d companies have "
                "this week's prices", (time.monotonic() - started) / 60, total - missing, total)


def _start_refresh_thread() -> None:
    """Start the background refresh thread once for the process lifetime."""
    global _refresh_thread
    if _refresh_thread is not None:
        return
    _refresh_thread = threading.Thread(
        target=_refresh_loop, daemon=True, name="market-data-refresh",
    )
    _refresh_thread.start()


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

    if _scan_enabled():
        _load_saved_scan()

    # Populate the dashboard before serving so the first request already has
    # prices. A network failure must not stop the server from starting.
    if ibkr_flex.configured() and not _holdings_enabled():
        logger.warning("IBKR holdings are off until DASHBOARD_PASSWORD is set")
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
