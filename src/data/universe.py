"""Constituent universe loaders for the Weinstein universe scanner.

Builds the list of tradable symbols the scanner ranks: NASDAQ and NYSE from
the NASDAQ Trader symbol directory files, and the S&P/ASX 200 from the
Wikipedia constituent table. Every network call happens inside a function and
every download is cached on disk for a week, so importing this module (and
running the tests) never touches the network.

Rows are plain dicts with ``symbol``, ``name`` and ``exchange`` keys. Symbols
are sanitised to plain alphanumerics plus an optional trailing ``.AX`` so
warrants, units and preferreds with punctuation in the ticker never reach the
data layer.
"""

from __future__ import annotations

import csv
import io
import os
import re
import time
import urllib.request
from typing import Any, Callable, Dict, List, Optional, Sequence

try:
    from logger import get_logger
    from data import removals
except ImportError:  # pragma: no cover - used when imported from the repo root
    from src.logger import get_logger
    from src.data import removals

logger = get_logger("universe")

NASDAQ_LISTED_URL = "https://www.nasdaqtrader.com/dynamic/SymDir/nasdaqlisted.txt"
OTHER_LISTED_URL = "https://www.nasdaqtrader.com/dynamic/SymDir/otherlisted.txt"
ASX200_URL = "https://en.wikipedia.org/wiki/S%26P/ASX_200"

ASX_LISTED_URL = "https://www.asx.com.au/asx/research/ASXListedCompanies.csv"

NASDAQ_LISTED_CACHE = "universe_nasdaqlisted.txt"
OTHER_LISTED_CACHE = "universe_otherlisted.txt"
ASX200_CACHE = "universe_asx200.csv"
ASX_LISTED_CACHE = "universe_asxlisted.csv"

DEFAULT_CACHE_DIR = "data_cache"

#: Constituent lists change rarely, so a week-old cache is still good.
CACHE_MAX_AGE_DAYS = 7

#: A new list much shorter than the saved one is a broken download, not mass
#: delistings, so it is ignored.
MIN_LIST_RATIO = 0.9

#: Exchange order used by get_universe when no filter is supplied.
EXCHANGE_ORDER = ("NASDAQ", "NYSE", "ASX")

#: NYSE exchange code in otherlisted.txt (A=NYSE American, P=NYSE Arca,
#: Z=BATS, V=IEX are all excluded).
NYSE_EXCHANGE_CODE = "N"

#: Plain tickers, optionally suffixed with the ASX market code or, the way
#: Yahoo writes it, a share class (BRK-B).
_SYMBOL_PATTERN = re.compile(r"^[A-Za-z0-9]+(?:\.AX|-[A-Z])?$")

#: A share class in the NYSE list (BRK.B). U, W and R mark units, warrants and
#: rights instead.
_SHARE_CLASS_PATTERN = re.compile(r"^([A-Z]+)\.([A-QSTVX-Z])$")

#: Security names that are not a company's ordinary shares.
_NON_COMMON_PATTERN = re.compile(
    r"\b(?:warrants?|units?|rights?|preferred|preference|notes?|debentures?|"
    r"bonds?|etf|etn|fund|blank check)\b|\d%"
    # Shell companies raised to buy another business.
    r"|acquisitions?\d*\b|\bspac\b|\bmerger corp|\bcapital corp [ivx]+\b"
    # Repackaged debt that trades like a share.
    r"|\bstrats\b|\bzones\b|\bfixed-income securities\b"
    # Closed-end funds that are called trusts; property trusts are companies.
    r"|\b(?:blackrock|invesco|franklin|gabelli|gamco|royce|john hancock|"
    r"western asset|angel oak|xai)\b(?!.*\brealty\b).*\btrust\b"
    r"|\beaton vance\b|\babrdn\b|\bblackrock resources\b"
    r"|\bmunicipals?\b|\btax free\b", re.IGNORECASE)

#: Wording that would trip the filter above but describes ordinary equity:
#: partnership units, depositary receipts and two companies' own names.
_ORDINARY_PATTERN = re.compile(
    r"\b(?:common|limited partnership|depositary) units?\b|\bl\.p\.\s+units\b"
    r"|\brights? to receive\b|\bpreferred bank\b|\bour bond\b", re.IGNORECASE)

_BROWSER_USER_AGENT = (
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/120.0 Safari/537.36"
)


def _cache_path(cache_dir: str, filename: str) -> str:
    """Build the cache path for a universe file.

    Args:
        cache_dir: Directory holding the cache files.
        filename: Cache file name.

    Returns:
        Joined cache path.
    """
    return os.path.join(cache_dir, filename)


def _cache_is_fresh(path: str, max_age_days: int = CACHE_MAX_AGE_DAYS) -> bool:
    """Report whether a cached universe file is younger than the limit.

    Args:
        path: Cache file path.
        max_age_days: Maximum tolerated age in days (default 7).

    Returns:
        True when the file exists and its mtime is inside the window.
    """
    if not os.path.exists(path):
        return False
    return (time.time() - os.path.getmtime(path)) < max_age_days * 86400


def _download_text(url: str, timeout: int = 30) -> str:
    """Download a text resource with a browser-like user agent.

    Args:
        url: Resource to fetch.
        timeout: Socket timeout in seconds.

    Returns:
        Decoded response body.
    """
    request = urllib.request.Request(url, headers={"User-Agent": _BROWSER_USER_AGENT})
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return response.read().decode("utf-8", "replace")


def _write_text(path: str, text: str) -> None:
    """Write text to a cache file, creating its directory when needed.

    Args:
        path: Destination path.
        text: Content to persist.
    """
    directory = os.path.dirname(path)
    if directory:
        os.makedirs(directory, exist_ok=True)
    # Written aside then swapped in, so a crash cannot leave half a list behind.
    partial = f"{path}.tmp"
    with open(partial, "w", encoding="utf-8") as handle:
        handle.write(text)
    os.replace(partial, path)


def _read_text(path: str) -> str:
    """Read a cached text file.

    Args:
        path: Cache file path.

    Returns:
        File content.
    """
    with open(path, encoding="utf-8") as handle:
        return handle.read()


def _pipe_rows(text: str) -> List[Dict[str, str]]:
    """Parse a pipe-delimited NASDAQ Trader directory file into row dicts.

    The first line is the header and the trailing ``File Creation Time`` line
    is a footer, not a data row.

    Args:
        text: Raw file content.

    Returns:
        Row dicts with stripped keys and values; empty when there is no header.
    """
    lines = [line for line in text.splitlines() if line.strip()]
    if not lines:
        return []
    header = lines[0]
    body = [line for line in lines[1:] if not line.startswith("File Creation Time")]
    reader = csv.DictReader(io.StringIO("\n".join([header] + body)), delimiter="|")
    rows: List[Dict[str, str]] = []
    for row in reader:
        rows.append({
            str(key).strip(): (value or "").strip()
            for key, value in row.items()
            if key is not None
        })
    return rows


def _parse_nasdaq_listed(text: str) -> List[dict]:
    """Parse the nasdaqlisted.txt payload into universe rows.

    Args:
        text: Raw pipe-delimited file content.

    Returns:
        Rows for symbols whose ``Test Issue`` flag is "N".
    """
    rows: List[dict] = []
    for row in _pipe_rows(text):
        if row.get("Test Issue") != "N":
            continue
        symbol = row.get("Symbol", "")
        is_etf = row.get("ETF") == "Y"
        if not symbol:
            continue
        rows.append({
            "symbol": symbol,
            "name": row.get("Security Name", ""),
            "exchange": "NASDAQ",
            **({"etf": True} if is_etf else {}),
        })
    return rows


def _parse_other_listed(text: str) -> List[dict]:
    """Parse the otherlisted.txt payload into NYSE universe rows.

    Args:
        text: Raw pipe-delimited file content.

    Returns:
        Rows for NYSE-listed, non-ETF, non-test symbols using ``ACT Symbol``
        as the ticker.
    """
    rows: List[dict] = []
    for row in _pipe_rows(text):
        if row.get("Exchange") != NYSE_EXCHANGE_CODE:
            continue
        if row.get("Test Issue") != "N" or row.get("ETF") != "N":
            continue
        symbol = _SHARE_CLASS_PATTERN.sub(r"\1-\2", row.get("ACT Symbol", ""))
        if not symbol:
            continue
        rows.append({
            "symbol": symbol,
            "name": row.get("Security Name", ""),
            "exchange": "NYSE",
        })
    return rows


def _sanitise_symbols(rows: Sequence[dict], label: str = "universe") -> List[dict]:
    """Strip whitespace and drop tickers with punctuation.

    Args:
        rows: Universe rows with a ``symbol`` key.
        label: Source name used in the drop log line.

    Returns:
        Rows whose symbol is plain alphanumerics plus an optional ".AX".
    """
    kept: List[dict] = []
    dropped: List[str] = []
    for row in rows:
        symbol = str(row.get("symbol") or "").strip()
        if symbol and _SYMBOL_PATTERN.match(symbol):
            kept.append({**row, "symbol": symbol})
        else:
            dropped.append(symbol)
    if dropped:
        logger.info("Dropped %d non-standard symbols from %s: %s",
                    len(dropped), label, ", ".join(sorted(dropped))[:200])
    return kept


def _listing(label: str, url: str, filename: str, parse: Callable[[str], List[dict]],
             cache_dir: str, refresh: bool = False) -> List[dict]:
    """Return one exchange's list, downloading it when old or when asked to.

    A failed or suspiciously short download leaves the saved list in place.

    Args:
        label: Exchange name for the log.
        url: Where the list is published.
        filename: Cache file name.
        parse: Turns the file's text into universe rows.
        cache_dir: Directory holding the cache files.
        refresh: Download even when the saved list is recent.

    Returns:
        Universe rows; empty when the download fails and nothing is saved.
    """
    path = _cache_path(cache_dir, filename)
    saved = parse(_read_text(path)) if os.path.exists(path) else []
    if saved and not refresh and _cache_is_fresh(path):
        return _sanitise_symbols(saved, label)
    try:
        text = _download_text(url)
        rows = parse(text)
    except Exception as exc:
        logger.warning("%s list download failed (%s); using the saved list", label, exc)
        return _sanitise_symbols(saved, label)
    if not rows or len(rows) < len(saved) * MIN_LIST_RATIO:
        logger.warning("%s list has %d entries but the saved one has %d; using the saved list",
                       label, len(rows), len(saved))
        return _sanitise_symbols(saved, label)
    if saved:
        _record_changes(label, saved, rows, cache_dir)
    _write_text(path, text)
    return _sanitise_symbols(rows, label)


def _companies(rows: Sequence[dict]) -> Dict[str, dict]:
    """The ordinary shares in a parsed list, by symbol."""
    return {row["symbol"].strip(): row for row in rows
            if _SYMBOL_PATTERN.match(row["symbol"].strip()) and is_common_stock(row)}


def _record_changes(label: str, saved: List[dict], rows: List[dict], cache_dir: str) -> None:
    """Log which companies joined or left an exchange's list, and save removals.

    Only a company whose ticker has gone from the list altogether counts as
    removed; one that is still listed but no longer passes the share filter
    has not left the exchange.
    """
    before, after = _companies(saved), _companies(rows)
    listed_before = {row["symbol"].strip() for row in saved}
    listed_now = {row["symbol"].strip() for row in rows}
    added = [after[symbol] for symbol in sorted(after) if symbol not in listed_before]
    removed = [before[symbol] for symbol in sorted(before) if symbol not in listed_now]
    logger.info("%s list checked: %d companies, %d added, %d removed",
                label, len(after), len(added), len(removed))
    for change, group in (("added", added), ("removed", removed)):
        if group:
            logger.info("%s %s: %s", label, change, ", ".join(row["symbol"] for row in group))
    try:
        removals.record(label, removed, added, cache_dir)
    except Exception as exc:
        logger.warning("Could not save the %s removals: %s", label, exc)


def listed_symbols(exchanges: Sequence[str] = EXCHANGE_ORDER,
                   cache_dir: str = DEFAULT_CACHE_DIR) -> Dict[str, set]:
    """Every symbol on each exchange's saved list, before any filtering."""
    sources = {"NASDAQ": (NASDAQ_LISTED_CACHE, _parse_nasdaq_listed),
               "NYSE": (OTHER_LISTED_CACHE, _parse_other_listed),
               "ASX": (ASX_LISTED_CACHE, _parse_asx_listed)}
    listed = {}
    for name in exchanges:
        name = name.strip().upper()
        path = _cache_path(cache_dir, sources[name][0]) if name in sources else ""
        if path and os.path.exists(path):
            listed[name] = {row["symbol"].strip() for row in sources[name][1](_read_text(path))}
    return listed


def refresh_listings(exchanges: Sequence[str] = EXCHANGE_ORDER,
                     cache_dir: str = DEFAULT_CACHE_DIR) -> None:
    """Download the exchanges' current lists, replacing the saved ones.

    Args:
        exchanges: Names among NASDAQ, NYSE and ASX.
        cache_dir: Directory holding the cache files.
    """
    wanted = {name.strip().upper() for name in exchanges if name.strip()} or set(EXCHANGE_ORDER)
    for label, fetch in (("NASDAQ", fetch_nasdaq_listed), ("NYSE", fetch_other_listed),
                         ("ASX", fetch_asx_listed)):
        if label in wanted:
            fetch(cache_dir, refresh=True)


def fetch_nasdaq_listed(cache_dir: str = DEFAULT_CACHE_DIR,
                        refresh: bool = False) -> List[dict]:
    """Return the NASDAQ-listed universe, cached for a week.

    Args:
        cache_dir: Directory holding the cache files.
        refresh: Download even when the saved list is recent.

    Returns:
        Rows of {"symbol", "name", "exchange": "NASDAQ"}; empty when the
        download fails and no cache exists.
    """
    return _listing("NASDAQ", NASDAQ_LISTED_URL, NASDAQ_LISTED_CACHE,
                    _parse_nasdaq_listed, cache_dir, refresh)


def fetch_other_listed(cache_dir: str = DEFAULT_CACHE_DIR,
                       refresh: bool = False) -> List[dict]:
    """Return the NYSE-listed universe, cached for a week.

    Args:
        cache_dir: Directory holding the cache files.
        refresh: Download even when the saved list is recent.

    Returns:
        Rows of {"symbol", "name", "exchange": "NYSE"}; empty when the
        download fails and no cache exists.
    """
    return _listing("NYSE", OTHER_LISTED_URL, OTHER_LISTED_CACHE,
                    _parse_other_listed, cache_dir, refresh)


def _read_html_tables(url: str) -> List[Any]:
    """Read every HTML table on a page as a DataFrame.

    pandas.read_html needs lxml or html5lib, neither of which ships with this
    environment, so a BeautifulSoup ``html.parser`` fallback keeps the scrape
    working with the packages yfinance already installs.

    Args:
        url: Page to read.

    Returns:
        List of DataFrames, one per table, in document order.

    Raises:
        Exception: When both the pandas and the BeautifulSoup paths fail.
    """
    import pandas as pd

    try:
        return pd.read_html(url)
    except Exception as exc:
        logger.info("pandas.read_html failed (%s); using BeautifulSoup fallback", exc)

    import requests
    from bs4 import BeautifulSoup

    response = requests.get(url, headers={"User-Agent": _BROWSER_USER_AGENT}, timeout=30)
    response.raise_for_status()
    soup = BeautifulSoup(response.text, "html.parser")

    tables: List[Any] = []
    for table in soup.find_all("table"):
        rows: List[List[str]] = []
        for tr in table.find_all("tr"):
            cells = [cell.get_text(" ", strip=True) for cell in tr.find_all(["th", "td"])]
            if cells:
                rows.append(cells)
        if len(rows) < 2:
            continue
        width = max(len(row) for row in rows)
        padded = [row + [""] * (width - len(row)) for row in rows]
        tables.append(pd.DataFrame(padded[1:], columns=padded[0]))
    return tables


def _parse_asx200_tables(tables: Sequence[Any]) -> List[dict]:
    """Pick the ASX 200 constituent table out of a page's tables.

    Args:
        tables: DataFrames read from the Wikipedia page.

    Returns:
        Rows of {"symbol": "<code>.AX", "name", "exchange": "ASX"}; empty when
        no table carries both a code and a company column.
    """
    for table in tables:
        columns = {str(column).strip().lower(): column for column in table.columns}
        code_column = (columns.get("code") or columns.get("symbol")
                       or columns.get("ticker"))
        name_column = columns.get("company") or columns.get("company name")
        if code_column is None or name_column is None:
            continue

        rows: List[dict] = []
        for _, row in table.iterrows():
            code = str(row[code_column]).strip()
            name = str(row[name_column]).strip()
            if not code or code.lower() == "nan":
                continue
            rows.append({
                "symbol": f"{code}.AX",
                "name": name,
                "exchange": "ASX",
            })
        if rows:
            return rows
    return []


def _read_asx_cache(path: str) -> List[dict]:
    """Load the cached ASX 200 constituent CSV.

    Args:
        path: Cache file path.

    Returns:
        Rows of {"symbol", "name", "exchange"}.
    """
    rows: List[dict] = []
    with open(path, newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            symbol = (row.get("symbol") or "").strip()
            if not symbol:
                continue
            rows.append({
                "symbol": symbol,
                "name": (row.get("name") or "").strip(),
                "exchange": (row.get("exchange") or "ASX").strip(),
            })
    return rows


def _write_asx_cache(path: str, rows: Sequence[dict]) -> None:
    """Write the ASX 200 constituent rows to the cache CSV.

    Args:
        path: Destination path.
        rows: Universe rows to persist.
    """
    directory = os.path.dirname(path)
    if directory:
        os.makedirs(directory, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["symbol", "name", "exchange"])
        writer.writeheader()
        for row in rows:
            writer.writerow({
                "symbol": row["symbol"],
                "name": row.get("name", ""),
                "exchange": row.get("exchange", "ASX"),
            })


def fetch_asx200(cache_dir: str = DEFAULT_CACHE_DIR) -> List[dict]:
    """Return the S&P/ASX 200 universe, cached for a week.

    A scrape failure never raises: the stale cache is used when present and an
    empty list is returned otherwise.

    Args:
        cache_dir: Directory holding the cache files.

    Returns:
        Rows of {"symbol", "name", "exchange": "ASX"} with ".AX" suffixes.
    """
    path = _cache_path(cache_dir, ASX200_CACHE)
    if _cache_is_fresh(path):
        return _sanitise_symbols(_read_asx_cache(path), "ASX")

    try:
        rows = _sanitise_symbols(_parse_asx200_tables(_read_html_tables(ASX200_URL)), "ASX")
    except Exception as exc:
        logger.warning("ASX 200 scrape failed (%s); falling back to cache", exc)
        rows = []

    if not rows:
        if os.path.exists(path):
            return _sanitise_symbols(_read_asx_cache(path), "ASX")
        logger.warning("ASX 200 constituents unavailable: no scrape and no cache")
        return []

    _write_asx_cache(path, rows)
    return rows


def _parse_asx_listed(text: str) -> List[dict]:
    """Parse the ASX listed companies CSV into universe rows.

    Args:
        text: Raw file: a title line, a blank line, then a headed CSV.

    Returns:
        Rows with ".AX" suffixes; empty when the header is missing.
    """
    lines = text.splitlines()
    start = next((i for i, line in enumerate(lines)
                  if line.startswith("Company name,ASX code")), None)
    if start is None:
        return []
    return [{"symbol": f"{row['ASX code'].strip()}.AX",
             "name": row["Company name"].strip(), "exchange": "ASX",
             "industry": (row.get("GICS industry group") or "").strip()}
            for row in csv.DictReader(lines[start:]) if row.get("ASX code")]


def fetch_asx_listed(cache_dir: str = DEFAULT_CACHE_DIR,
                     refresh: bool = False) -> List[dict]:
    """Return every ASX-listed company, cached for a week.

    Args:
        cache_dir: Directory holding the cache files.
        refresh: Download even when the saved list is recent.

    Returns:
        Rows of {"symbol", "name", "exchange": "ASX"}; empty when the download
        fails and no cache exists.
    """
    return _listing("ASX", ASX_LISTED_URL, ASX_LISTED_CACHE,
                    _parse_asx_listed, cache_dir, refresh)


def is_common_stock(row: dict) -> bool:
    """Report whether a universe row looks like a company's ordinary shares.

    Args:
        row: Universe row with ``name`` and ``exchange``.

    Returns:
        False for ETFs, warrants, units, rights, preferreds, notes and SPACs,
        judged by name.
    """
    # Trust units can be ordinary equity on the ASX, and its list holds
    # companies only, so the name filter applies to the US lists.
    if row.get("exchange") == "ASX":
        return True
    if row.get("etf"):
        return False
    name = _ORDINARY_PATTERN.sub("", row.get("name") or "")
    return not _NON_COMMON_PATTERN.search(name)


def get_universe(exchanges: Optional[List[str]] = None,
                 cache_dir: str = DEFAULT_CACHE_DIR) -> List[dict]:
    """Return the deduplicated constituent universe for the requested exchanges.

    Args:
        exchanges: Exchange names to include, case-insensitive; None or empty
            means all of NASDAQ, NYSE and ASX.
        cache_dir: Directory holding the cache files.

    Returns:
        Rows of {"symbol", "name", "exchange"} ordered NASDAQ, NYSE, ASX with
        the first occurrence of each symbol kept.
    """
    wanted = None
    if exchanges:
        wanted = {str(name).strip().upper() for name in exchanges if str(name).strip()}

    rows: List[dict] = []
    sources = (
        ("NASDAQ", fetch_nasdaq_listed),
        ("NYSE", fetch_other_listed),
        ("ASX", fetch_asx200),
    )
    for label, fetch in sources:
        if wanted is not None and label not in wanted:
            continue
        try:
            rows.extend(fetch(cache_dir))
        except Exception as exc:
            logger.warning("Universe source %s failed: %s", label, exc)

    seen = set()
    universe: List[dict] = []
    for row in rows:
        symbol = row["symbol"]
        if symbol in seen:
            continue
        seen.add(symbol)
        universe.append(row)
    return universe
