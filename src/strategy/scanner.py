"""Universe scanner ranking equities by Weinstein stage and relative strength.

Runs the weekly stage analysis over a constituent universe and ranks the
results the way Weinstein ranks a watchlist: advancing Stage 2 names first,
strongest Mansfield relative strength at the top. Each symbol is scanned in a
worker thread, the two market indices are fetched once up front, and a failure
on one symbol is captured in that result's ``error`` field instead of aborting
the scan.
"""

from __future__ import annotations

import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict, dataclass, field
from typing import Any, Callable, Dict, List, Optional

try:
    from data.equity_data import (
        AU_INDEX_SYMBOL,
        US_INDEX_SYMBOL,
        fetch_weekly_ohlcv,
        load_weekly_ohlcv,
    )
    from logger import get_logger
    from strategy.weinstein import WeinsteinStrategy
except ImportError:  # pragma: no cover - used when imported from the repo root
    from src.data.equity_data import (
        AU_INDEX_SYMBOL,
        US_INDEX_SYMBOL,
        fetch_weekly_ohlcv,
        load_weekly_ohlcv,
    )
    from src.logger import get_logger
    from src.strategy.weinstein import WeinsteinStrategy

logger = get_logger("scanner")

DEFAULT_START = "2010-01-01"
DEFAULT_CACHE_DIR = "data_cache"
DEFAULT_MAX_WORKERS = 8

#: Weinstein ordering: buy the advancing names, then the bases, then the tops,
#: and treat the declining names last.
STAGE_PRIORITY = {
    "STAGE_2": 0,
    "STAGE_1": 1,
    "STAGE_3": 2,
    "STAGE_4": 3,
}
UNKNOWN_STAGE_PRIORITY = len(STAGE_PRIORITY)

STAGE_NAMES = ("STAGE_1", "STAGE_2", "STAGE_3", "STAGE_4")


@dataclass
class ScanResult:
    """One symbol's scan outcome.

    Attributes:
        symbol: Equity ticker.
        name: Company name from the universe list.
        exchange: "NASDAQ", "NYSE" or "ASX".
        stage: Stage enum value as a string, e.g. "STAGE_2", or None.
        ma30w: Latest 30-week moving average.
        ma_slope: Per-week MA slope as a fraction of the MA.
        mansfield_rs: Mansfield relative strength versus the market index.
        price: Last weekly close.
        change_pct: Change versus the previous weekly close, in percent.
        week52_high: Highest high of the last 52 weekly bars.
        week52_low: Lowest low of the last 52 weekly bars.
        error: Failure description, or None when the scan succeeded.
        signal: "BUY" when the latest completed week is a valid entry, "HOLD"
            otherwise, or None when that week could not be evaluated.
        signal_reasons: Why the strategy did or did not signal.
        volume_multiple: Latest weekly volume versus the base average.
        stop: Initial stop price for a BUY.
        week_ending: Date of the weekly bar everything above refers to.
        turnover: Average value traded per week over the last 20 weeks.
    """

    symbol: str
    name: Optional[str] = None
    exchange: Optional[str] = None
    stage: Optional[str] = None
    ma30w: Optional[float] = None
    ma_slope: Optional[float] = None
    mansfield_rs: Optional[float] = None
    price: Optional[float] = None
    change_pct: Optional[float] = None
    week52_high: Optional[float] = None
    week52_low: Optional[float] = None
    error: Optional[str] = None
    signal: Optional[str] = None
    signal_reasons: List[str] = field(default_factory=list)
    volume_multiple: Optional[float] = None
    stop: Optional[float] = None
    week_ending: Optional[str] = None
    turnover: Optional[float] = None

    def to_dict(self) -> Dict[str, Any]:
        """Serialize the result for logging or API output.

        Returns:
            Dict of every field, JSON-serializable.
        """
        return asdict(self)


def _index_symbol_for(symbol: str) -> str:
    """Pick the market index a symbol belongs to.

    Args:
        symbol: Equity ticker, e.g. "AAPL" or "BHP.AX".

    Returns:
        AU_INDEX_SYMBOL for ASX tickers (".AX" suffix), else US_INDEX_SYMBOL.
    """
    return AU_INDEX_SYMBOL if symbol.endswith(".AX") else US_INDEX_SYMBOL


def _latest_indicators(signals: List[Any]) -> Dict[str, Any]:
    """Take the indicators of the last signal that carries a stage.

    Args:
        signals: Signals returned by the strategy, oldest first.

    Returns:
        Indicator dict, or an empty dict when no signal carries a stage.
    """
    for signal in reversed(signals):
        if "stage" in signal.indicators:
            return signal.indicators
    return signals[-1].indicators if signals else {}


def latest_signal_fields(signals: List[Any], weekly: List[dict],
                         index_weekly: Optional[List[dict]] = None) -> Dict[str, Any]:
    """Describe the signal on the latest weekly bar, if it is current.

    Args:
        signals: Signals from ``evaluate_series(..., track_position=False)``.
        weekly: The stock's weekly bars, oldest first.
        index_weekly: The index's weekly bars, used to spot a stock whose data
            stops before the market's.

    Returns:
        Dict with ``signal``, ``signal_reasons``, ``volume_multiple``, ``stop``
        and ``week_ending``. ``signal`` is None when the latest week was not
        evaluated, so an old breakout is never reported as current.
    """
    last = weekly[-1]["time"]
    fields: Dict[str, Any] = {
        "signal": None, "signal_reasons": [], "volume_multiple": None,
        "stop": None, "week_ending": last.isoformat()[:10],
    }
    if index_weekly:
        stock_week = tuple(last.isocalendar())[:2]
        index_week = tuple(index_weekly[-1]["time"].isocalendar())[:2]
        if stock_week != index_week:
            fields["signal_reasons"] = ["Stock and index data end in different weeks"]
            return fields
    if not signals or signals[-1].timestamp != last.isoformat():
        return fields

    latest = signals[-1]
    fields["signal"] = latest.type.value
    fields["signal_reasons"] = list(latest.reasons)
    fields["volume_multiple"] = latest.indicators.get("volume_multiple")
    if latest.type.value == "BUY":
        fields["stop"] = latest.indicators.get("stop")
    return fields


def scan_symbol(symbol: str, index_weekly: Optional[List[dict]],
                strategy: Optional[WeinsteinStrategy] = None,
                start: str = DEFAULT_START,
                cache_dir: str = DEFAULT_CACHE_DIR,
                cached_only: bool = False) -> ScanResult:
    """Scan one symbol and return its stage, relative strength and price readout.

    Args:
        symbol: Equity ticker.
        index_weekly: Weekly bars of the symbol's market index, or None to skip
            the relative strength and market filters. An empty list means the
            index is unavailable and blocks every BUY.
        strategy: Strategy instance to reuse; a fresh one is built when None.
        start: Inclusive start date for the fetched history.
        cache_dir: Directory holding the OHLCV CSV cache.
        cached_only: Never download; judge whatever is in the cache.

    Returns:
        A ScanResult; failures are reported through ``error`` and never raised.
    """
    strategy = strategy or WeinsteinStrategy(score_trend=False)
    read = load_weekly_ohlcv if cached_only else fetch_weekly_ohlcv
    try:
        weekly = read(symbol, start, cache_dir=cache_dir)
        if not weekly:
            return ScanResult(symbol=symbol, error="no weekly bars returned")

        signals = strategy.evaluate_series(symbol, weekly, index_weekly,
                                           track_position=False)
        indicators = _latest_indicators(signals)

        price = float(weekly[-1]["close"])
        change_pct = None
        if len(weekly) > 1:
            previous = float(weekly[-2]["close"])
            if previous:
                change_pct = (price - previous) / previous * 100.0

        window = weekly[-52:]
        highs = [float(bar["high"]) for bar in window if bar.get("high")]
        lows = [float(bar["low"]) for bar in window if bar.get("low")]

        return ScanResult(
            symbol=symbol,
            stage=indicators.get("stage"),
            ma30w=indicators.get("ma"),
            ma_slope=indicators.get("ma_slope"),
            mansfield_rs=indicators.get("mansfield_rs"),
            price=price,
            change_pct=change_pct,
            week52_high=max(highs) if highs else None,
            week52_low=min(lows) if lows else None,
            turnover=sum(float(bar["close"]) * float(bar["volume"])
                         for bar in weekly[-20:]) / len(weekly[-20:]),
            **latest_signal_fields(signals, weekly, index_weekly),
        )
    except Exception as exc:
        logger.warning("Scan failed for %s: %s", symbol, exc)
        return ScanResult(symbol=symbol, error=f"{type(exc).__name__}: {exc}")


def _as_row(entry: Any) -> dict:
    """Normalise a universe entry to a dict with a ``symbol`` key.

    Args:
        entry: Universe row dict, or a bare ticker string.

    Returns:
        Row dict.
    """
    if isinstance(entry, dict):
        return entry
    return {"symbol": str(entry)}


def scan_universe(symbols: List[dict], exchanges: Optional[List[str]] = None,
                  max_workers: int = DEFAULT_MAX_WORKERS,
                  limit: Optional[int] = None,
                  start: str = DEFAULT_START,
                  cache_dir: str = DEFAULT_CACHE_DIR,
                  progress: Optional[Callable[[int, int, str], None]] = None,
                  cached_only: bool = False) -> List[ScanResult]:
    """Scan a universe of symbols in parallel.

    The US and Australian index series are fetched once, then each symbol is
    scanned in a worker thread. Per-symbol failures are captured in the
    result's ``error`` field.

    Args:
        symbols: Universe rows with ``symbol``, ``name`` and ``exchange`` keys.
        exchanges: Exchange names to keep, case-insensitive; None means all.
        max_workers: Worker threads in the pool.
        limit: Maximum number of symbols scanned, applied after filtering.
        start: Inclusive start date for the fetched history.
        cache_dir: Directory holding the OHLCV CSV cache.
        progress: Optional callable(done, total, symbol) invoked per completion.
        cached_only: Never download stocks; judge whatever is in the cache.

    Returns:
        ScanResult per scanned symbol, in completion order.
    """
    wanted = None
    if exchanges:
        wanted = {str(name).strip().upper() for name in exchanges if str(name).strip()}

    selected: List[dict] = []
    for entry in symbols:
        row = _as_row(entry)
        exchange = str(row.get("exchange") or "").upper()
        if wanted is not None and exchange not in wanted:
            continue
        selected.append(row)
    if limit is not None:
        selected = selected[:max(0, int(limit))]

    index_weekly: Dict[str, List[dict]] = {}
    for index_symbol in (US_INDEX_SYMBOL, AU_INDEX_SYMBOL):
        try:
            index_weekly[index_symbol] = fetch_weekly_ohlcv(
                index_symbol, start, cache_dir=cache_dir
            )
        except Exception as exc:
            logger.warning("Failed to fetch index %s: %s", index_symbol, exc)
            index_weekly[index_symbol] = []

    total = len(selected)
    results: List[ScanResult] = []
    done = 0
    started = time.monotonic()

    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futures = {
            pool.submit(
                scan_symbol,
                row["symbol"],
                index_weekly.get(_index_symbol_for(row["symbol"])),
                None,
                start,
                cache_dir,
                cached_only,
            ): row
            for row in selected
        }
        for future in as_completed(futures):
            row = futures[future]
            try:
                result = future.result()
            except Exception as exc:  # pragma: no cover - scan_symbol catches its own
                result = ScanResult(symbol=row["symbol"],
                                    error=f"{type(exc).__name__}: {exc}")
            result.name = row.get("name")
            result.exchange = row.get("exchange")
            results.append(result)
            done += 1
            if progress is not None:
                progress(done, total, result.symbol)

    stage_counts = {stage: 0 for stage in STAGE_NAMES}
    for result in results:
        if result.stage in stage_counts:
            stage_counts[result.stage] += 1
    errored = sum(1 for result in results if result.error)

    logger.info(
        "Universe scan: scanned %d, errored %d, stages %s in %.1fs",
        len(results), errored,
        ", ".join(f"{stage}={count}" for stage, count in stage_counts.items()),
        time.monotonic() - started,
    )
    return results


def rank_results(results: List[ScanResult]) -> List[ScanResult]:
    """Rank scan results in Weinstein order.

    Errored results are dropped, then current BUY signals lead, then results
    sort by stage (Stage 2 first, then 1, 3, 4), then by Mansfield RS descending with missing values last,
    then by symbol.

    Args:
        results: Scan results to rank.

    Returns:
        New list of ranked results.
    """
    def sort_key(result: ScanResult):
        priority = STAGE_PRIORITY.get(result.stage, UNKNOWN_STAGE_PRIORITY)
        if result.mansfield_rs is None:
            rs_key = (1, 0.0)
        else:
            rs_key = (0, -float(result.mansfield_rs))
        return (result.signal != "BUY", priority, rs_key, result.symbol)

    return sorted((result for result in results if not result.error), key=sort_key)


def summarise(results: List[ScanResult]) -> dict:
    """Summarise a scan run.

    Args:
        results: Scan results to summarise.

    Returns:
        Dict with the scanned count, errored count, per-stage counts and the
        first ten ranked results as dicts.
    """
    stage_counts = {stage: 0 for stage in STAGE_NAMES}
    for result in results:
        if result.stage in stage_counts:
            stage_counts[result.stage] += 1
    ranked = rank_results(results)
    return {
        "scanned": len(results),
        "errored": sum(1 for result in results if result.error),
        "stage_counts": stage_counts,
        "buys": sum(1 for result in results if result.signal == "BUY"),
        "top": [result.to_dict() for result in ranked[:10]],
    }
