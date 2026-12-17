"""Remember tickers that left an exchange's list, and find news about why.

A ticker usually leaves because the company changed its name or code, was
taken over, moved exchange or was delisted. Each removal is saved with how the
company looked in the last analysis, any ticker added to the same exchange on
the same day (often the new code), and recent headlines from Google News.
Headlines are pointers for a person to read, not a verdict on what happened.
"""

from __future__ import annotations

import csv
import json
import os
import re
import threading
import time
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from datetime import date
from email.utils import parsedate_to_datetime
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence

try:
    from logger import get_logger
except ImportError:  # pragma: no cover - used when imported from the repo root
    from src.logger import get_logger

logger = get_logger("removals")

REMOVALS_FILE = "ticker_removals.json"
SCAN_RESULTS_FILE = "scan_results.json"
HISTORY_DIR = "signal_history"
NEWS_URL = "https://news.google.com/rss/search"
#: Headlines kept per removal.
MAX_HEADLINES = 8
#: News is looked up when a removal is found and once more this many days
#: later, when the reason has usually been reported.
RECHECK_DAYS = 7
#: Lookups per run, so a large first run does not hammer Google News.
MAX_LOOKUPS = 60
#: Seconds between lookups.
LOOKUP_GAP = 1.5
#: More same-day additions than this are only offered when the names match.
MAX_SAME_DAY = 3

_lock = threading.Lock()

#: Share descriptions ("Apple Inc. - Common Stock") and legal endings, removed
#: from the end of a name so that news searches match how papers write it.
_DESCRIPTION = re.compile(r"\s+-\s.*$")
_LEGAL_ENDING = re.compile(
    r"(?:[\s,]+(?:common stock|ordinary shares?|class [a-z]|american depositary shares?"
    r"|limited|ltd|inc|incorporated|corp|corporation|plc|n\.?v|s\.?a|co|fpo)\.?)+$",
    re.IGNORECASE)
_COMMON_WORDS = {"THE", "AND", "OF", "LIMITED", "LTD", "INC", "CORP", "CORPORATION", "GROUP",
                 "HOLDINGS", "HOLDING", "PLC", "CO", "COMPANY", "TRUST", "FUND", "COMMON",
                 "STOCK", "ORDINARY", "SHARES", "CLASS", "INTERNATIONAL", "AUSTRALIA",
                 "AUSTRALIAN", "AMERICAN", "GLOBAL", "RESOURCES", "TECHNOLOGIES"}


def _path(cache_dir: str) -> Path:
    return Path(cache_dir) / REMOVALS_FILE


def load(cache_dir: str) -> List[dict]:
    """Every saved removal, oldest first."""
    try:
        return json.loads(_path(cache_dir).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return []


def _save(records: List[dict], cache_dir: str) -> None:
    path = _path(cache_dir)
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_suffix(".tmp")
    partial.write_text(json.dumps(records, indent=1), encoding="utf-8")
    os.replace(partial, path)


def _last_results(cache_dir: str) -> Dict[str, dict]:
    """The latest analysis of each company, from the saved scan."""
    try:
        rows = json.loads((Path(cache_dir) / SCAN_RESULTS_FILE).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return {row["symbol"]: row for row in rows if isinstance(row, dict) and "symbol" in row}


def _snapshot(row: Optional[dict]) -> Optional[dict]:
    """The fields worth keeping from an analysis row."""
    if not row:
        return None
    keep = ("stage", "signal", "price", "mansfield_rs", "week_ending")
    snapshot = {key: row.get(key) for key in keep}
    for key in ("price", "mansfield_rs"):
        try:
            snapshot[key] = float(snapshot[key]) if snapshot[key] not in (None, "") else None
        except (TypeError, ValueError):
            snapshot[key] = None
    return snapshot


def is_trending(snapshot: Optional[dict]) -> bool:
    """Stage 2 or a buy signal in the last analysis."""
    return bool(snapshot) and (snapshot.get("stage") == "STAGE_2" or snapshot.get("signal") == "BUY")


def _words(name: str) -> set:
    return {word for word in re.findall(r"[A-Z0-9]+", (name or "").upper())
            if len(word) > 2 and word not in _COMMON_WORDS}


def _possible_new(row: dict, added: Sequence[dict]) -> List[dict]:
    """Tickers added the same day that may be the company's new code."""
    if len(added) <= MAX_SAME_DAY:
        matches = list(added)
    else:
        words = _words(row.get("name", ""))
        matches = [other for other in added if words & _words(other.get("name", ""))]
    return [{"symbol": other["symbol"], "name": other.get("name", "")} for other in matches]


def record(exchange: str, removed: Sequence[dict], added: Sequence[dict],
           cache_dir: str, today: Optional[date] = None) -> None:
    """Save tickers that left an exchange's list.

    Args:
        exchange: NASDAQ, NYSE or ASX.
        removed: Rows that are no longer listed.
        added: Rows listed for the first time in the same check.
        cache_dir: Directory holding the saved lists and analysis.
        today: Replaced in tests.
    """
    if not removed:
        return
    day = (today or date.today()).isoformat()
    results = _last_results(cache_dir)
    with _lock:
        records = load(cache_dir)
        known = {(item["symbol"], item["removed"]) for item in records}
        for row in removed:
            if (row["symbol"], day) in known:
                continue
            last = _snapshot(results.get(row["symbol"]))
            records.append({
                "symbol": row["symbol"], "name": row.get("name", ""), "exchange": exchange,
                "removed": day, "last_seen": None, "last": last, "trending": is_trending(last),
                "possible_new": _possible_new(row, added),
                "news": [], "news_checks": 0, "news_checked": None,
            })
        _save(records, cache_dir)


def backfill(listed: Dict[str, set], cache_dir: str, today: Optional[date] = None) -> int:
    """Record companies in the saved weekly results that are no longer listed.

    Covers removals from before the app kept this record. The exact day is
    unknown, so the record says when the company was last seen instead.

    Args:
        listed: Every symbol on each exchange's current list, before filtering.
        cache_dir: Directory holding the saved weekly results.
        today: Replaced in tests.

    Returns:
        Number of removals added.
    """
    everything = set().union(*listed.values()) if listed else set()
    if not everything:
        return 0
    last_seen: Dict[str, dict] = {}
    for path in sorted((Path(cache_dir) / HISTORY_DIR).glob("*.csv")):
        with open(path, newline="", encoding="utf-8") as handle:
            for row in csv.DictReader(handle):
                if row.get("exchange") in listed:
                    last_seen[row["symbol"]] = row
    gone = {symbol: row for symbol, row in last_seen.items() if symbol not in everything}
    if not gone:
        return 0
    day = (today or date.today()).isoformat()
    with _lock:
        records = load(cache_dir)
        known = {item["symbol"] for item in records}
        added = 0
        for symbol, row in sorted(gone.items()):
            if symbol in known:
                continue
            last = _snapshot(row)
            records.append({
                "symbol": symbol, "name": row.get("name", ""), "exchange": row["exchange"],
                "removed": day, "last_seen": row.get("week_ending"), "last": last,
                "trending": is_trending(last), "possible_new": [],
                "news": [], "news_checks": 0, "news_checked": None,
            })
            added += 1
        _save(records, cache_dir)
    return added


def _short_name(name: str) -> str:
    """Company name without legal suffixes or share descriptions."""
    short = _LEGAL_ENDING.sub("", _DESCRIPTION.sub("", name or "")).strip(" ,.-")
    return short or (name or "").strip()


def _queries(item: dict) -> List[str]:
    code = item["symbol"].replace(".AX", "")
    name = _short_name(item.get("name", ""))
    market = item.get("exchange", "")
    return [f'"{name}" {market}', f'"{market}:{code}"']


def _download(url: str) -> str:
    request = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(request, timeout=20) as response:
        return response.read().decode("utf-8", "replace")


def _parse_feed(text: str) -> List[dict]:
    """Headlines from a Google News RSS feed; only web links are kept."""
    try:
        root = ET.fromstring(text)
    except ET.ParseError:
        return []
    items = []
    for item in root.iter("item"):
        link = (item.findtext("link") or "").strip()
        title = (item.findtext("title") or "").strip()
        if not title or not link.startswith(("https://", "http://")):
            continue
        try:
            published = parsedate_to_datetime(item.findtext("pubDate") or "").date().isoformat()
        except (TypeError, ValueError):
            published = None
        items.append({"title": title[:300], "link": link[:2000], "published": published,
                      "source": (item.findtext("source") or "").strip()[:100]})
    return items


def fetch_news(item: dict, download: Callable[[str], str] = _download) -> List[dict]:
    """Recent headlines about a removed company, newest first."""
    region = ("en-AU", "AU", "AU:en") if item.get("exchange") == "ASX" else ("en-US", "US", "US:en")
    seen, headlines = set(), []
    for query in _queries(item):
        url = NEWS_URL + "?" + urllib.parse.urlencode(
            {"q": query, "hl": region[0], "gl": region[1], "ceid": region[2]})
        for headline in _parse_feed(download(url)):
            if headline["title"] not in seen:
                seen.add(headline["title"])
                headlines.append(headline)
    headlines.sort(key=lambda headline: headline["published"] or "", reverse=True)
    return headlines[:MAX_HEADLINES]


def _due(item: dict, now: float) -> bool:
    if item.get("news_checks", 0) == 0:
        return True
    checked = item.get("news_checked") or 0
    return item["news_checks"] == 1 and now - checked >= RECHECK_DAYS * 86400


def update_news(cache_dir: str, download: Callable[[str], str] = _download,
                sleep: Callable[[float], None] = time.sleep) -> int:
    """Look up news for removals found recently, trending ones first.

    Returns:
        Number of removals looked up.
    """
    now = time.time()
    with _lock:
        due = [item for item in load(cache_dir) if _due(item, now)]
    due.sort(key=lambda item: (not item.get("trending"), item["removed"]))  # trending first
    found: Dict[tuple, List[dict]] = {}
    failed = 0
    for item in due[:MAX_LOOKUPS]:
        if found or failed:
            sleep(LOOKUP_GAP)
        try:
            found[(item["symbol"], item["removed"])] = fetch_news(item, download)
        except Exception as exc:
            failed += 1
            logger.warning("News lookup failed for %s: %s", item["symbol"], type(exc).__name__)
            if failed >= 3:
                logger.warning("Google News is not answering; news will be tried again later")
                break
    if not found:
        return 0
    with _lock:
        records = load(cache_dir)
        for item in records:
            news = found.get((item["symbol"], item["removed"]))
            if news is None:
                continue
            item["news"] = news or item.get("news", [])
            item["news_checks"] = item.get("news_checks", 0) + 1
            item["news_checked"] = now
        _save(records, cache_dir)
    logger.info("Looked up news for %d removed tickers", len(found))
    return len(found)


def recent(cache_dir: str, limit: int = 500) -> List[dict]:
    """Removals newest first, for display."""
    records = load(cache_dir)
    records.sort(key=lambda item: (item["removed"], item.get("trending", False)), reverse=True)
    return records[:limit]
