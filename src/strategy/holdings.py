"""Apply the strategy's exit rules to shares that are already held."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Dict, List, Optional

from data.equity_data import AU_INDEX_SYMBOL, US_INDEX_SYMBOL, fetch_weekly_ohlcv
from data.ibkr_flex import Holding
from strategy.scanner import DEFAULT_START, scan_symbol
from strategy.weinstein import WeinsteinStrategy

STOPS_FILE = Path("data_cache") / "holding_stops.json"


def ratchet_stop(weekly: List[dict], record: Optional[dict]) -> Optional[dict]:
    """Raise a holding's stop for the latest completed week, never lower it.

    Args:
        weekly: Completed weekly bars, oldest first.
        record: Last saved {"stop", "week", "close"}, or None when new.

    Returns:
        The updated record, or None without enough history.
    """
    candidate = WeinsteinStrategy(score_trend=False).trailing_stop(weekly)
    if record:
        # Yahoo rewrites old prices after splits and dividends. Compare the
        # remembered close with today's version of it to rescale the stop.
        then = next((bar for bar in reversed(weekly)
                     if bar["time"].isoformat()[:10] == record["week"]), None)
        previous = record["stop"] * (then["close"] / record["close"] if then else 1.0)
        candidate = previous if candidate is None else max(previous, candidate)
    if candidate is None:
        return None
    last = weekly[-1]
    return {"stop": candidate, "week": last["time"].isoformat()[:10], "close": last["close"]}


def _advice(stage: Optional[str], stop: Optional[float], price: Optional[float]) -> tuple:
    """Return (action, reason) under the strategy's exit rules."""
    if stage == "STAGE_4":
        return "SELL", "In Stage 4: below a falling 30-week average"
    if stop is None or price is None:
        return None, "Not enough price history to judge"
    if price <= stop:
        return "SELL", "Price is at or below the stop"
    if stage == "STAGE_3":
        return "HOLD", "Stage 3: the advance may be ending"
    return "HOLD", "Above the stop"


def review_holdings(holdings: List[Holding], path: Path = STOPS_FILE) -> List[Dict[str, Any]]:
    """Add stage, stop and action to each holding, and save the stops.

    Args:
        holdings: Positions read from the broker.
        path: File remembering each stop, so that it only ever rises.

    Returns:
        One row per holding, ready for display.
    """
    try:
        saved = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        saved = {}
    stops: Dict[str, dict] = {}
    indices: Dict[str, List[dict]] = {}
    rows = []
    for holding in holdings:
        row: Dict[str, Any] = {
            "symbol": holding.symbol or holding.ibkr_symbol, "name": holding.name,
            "currency": holding.currency, "quantity": holding.quantity,
            "cost": holding.cost, "price": holding.price, "gain_pct": None,
            "stage": None, "stop": None, "action": None, "reason": "",
        }
        rows.append(row)
        if holding.cost and holding.price is not None:
            change = (holding.price / holding.cost - 1.0) * 100.0
            row["gain_pct"] = change if holding.quantity > 0 else -change
        if holding.symbol is None:
            row["reason"] = "Market not covered by this app"
            continue
        if holding.quantity < 0:
            row["reason"] = "Short positions are not covered"
            continue

        if holding.symbol in saved:  # kept even if this week's prices are missing
            stops[holding.symbol] = saved[holding.symbol]
        index = AU_INDEX_SYMBOL if holding.symbol.endswith(".AX") else US_INDEX_SYMBOL
        try:
            if index not in indices:
                indices[index] = fetch_weekly_ohlcv(index, DEFAULT_START)
            weekly = fetch_weekly_ohlcv(holding.symbol, DEFAULT_START)
        except Exception:
            weekly = []
        if not weekly:
            row["reason"] = "No price history available"
            continue
        row["stage"] = scan_symbol(holding.symbol, indices[index], cached_only=True).stage
        record = ratchet_stop(weekly, saved.get(holding.symbol))
        if record:
            stops[holding.symbol] = record
            row["stop"] = record["stop"]
        row["action"], row["reason"] = _advice(row["stage"], row["stop"], holding.price)

    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_suffix(".tmp")
    partial.write_text(json.dumps(stops), encoding="utf-8")
    os.chmod(partial, 0o600)
    os.replace(partial, path)
    return rows
