"""Company accounts for the Graham screen, looked up on Yahoo and saved.

Each company's last few annual reports are fetched one company at a time,
slowly, and reduced to the few figures the screen needs. Accounts change once a
year, so a company is checked again only every month. Prices are not saved
here: the screen divides the latest price by these figures, so P/E and P/B stay
current between lookups.

Earnings and book value are saved per share in the currency the shares trade
in. Some companies report in another currency (BHP trades in Australian
dollars and reports in US dollars), so those figures are converted at the
exchange rate on the day of the lookup.
"""

from __future__ import annotations

import json
import math
import os
import threading
import time
from datetime import date
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence

try:
    from logger import get_logger
    from data import equity_data
except ImportError:  # pragma: no cover - used when imported from the repo root
    from src.logger import get_logger
    from src.data import equity_data

logger = get_logger("fundamentals")

FUNDAMENTALS_FILE = "fundamentals.json"
#: Seconds between companies.
LOOKUP_GAP = 1.0
#: Days before a company is checked again, accounts or not.
REFRESH_DAYS = 30
#: Raised when the saved figures change, so older records are looked up again.
ACCOUNTS_VERSION = 3
#: Failed lookups in a row that mean Yahoo is refusing; the rest wait.
MAX_FAILURES_IN_ROW = 5
#: Longest a run may take, so a slow Yahoo cannot hold up the next update.
MAX_RUN_SECONDS = 4 * 3600
#: Lookups between saves, so an interrupted run keeps its progress.
SAVE_EVERY = 25

_lock = threading.Lock()


def _path(cache_dir: str) -> Path:
    return Path(cache_dir) / FUNDAMENTALS_FILE


def load(cache_dir: str) -> Dict[str, dict]:
    """Saved accounts: {symbol: {..., "checked": unix time}}."""
    try:
        saved = json.loads(_path(cache_dir).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return saved if isinstance(saved, dict) else {}


def _save(saved: Dict[str, dict], cache_dir: str) -> None:
    path = _path(cache_dir)
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_suffix(".tmp")
    partial.write_text(json.dumps(saved), encoding="utf-8")
    os.replace(partial, path)


def _number(value: Any) -> Optional[float]:
    try:
        value = float(value)
    except (TypeError, ValueError):
        return None
    return None if math.isnan(value) or math.isinf(value) else value


def dividend_years(paid_on: Iterable[date], this_year: int) -> int:
    """Calendar years in a row, up to last year, with at least one dividend.

    The current year is left out because its dividends may not be paid yet.
    """
    years = {day.year for day in paid_on}
    count = 0
    while this_year - 1 - count in years:
        count += 1
    return count


def summarise(net_income: Sequence[Any], shares: Sequence[Any], equity: Optional[Any],
              current_assets: Optional[Any], current_liabilities: Optional[Any],
              long_term_debt: Optional[Any], dividends_paid: int,
              rate: float = 1.0, shares_now: Optional[Any] = None,
              revenue: Sequence[Any] = (),
              operating_income: Sequence[Any] = ()) -> Dict[str, Any]:
    """Reduce a company's annual accounts to what the Graham screen needs.

    Args:
        net_income: Net income per year, newest first, in the reporting currency.
        shares: Shares on issue at each of those year ends.
        equity: Latest shareholders' equity.
        current_assets: Latest current assets.
        current_liabilities: Latest current liabilities.
        long_term_debt: Latest long-term debt; None or blank when the balance
            sheet has no figure, which means none.
        dividends_paid: Years in a row with a dividend.
        rate: Trading currency per unit of reporting currency.
        shares_now: Shares on issue today. Book value is divided by these, as
            a company that has issued shares since its last report would
            otherwise look cheaper than it is. Defaults to the latest year end.
        revenue: Annual revenue, newest first, in the reporting currency.
        operating_income: Annual operating income, newest first.

    Returns:
        ``eps`` (newest first, trading currency; years missing either figure
        end the list), ``book_per_share``, ``current_ratio``,
        ``long_term_debt``, ``net_current_assets``, ``dividend_years``,
        ``revenue`` (latest, trading currency) and ``operating_margins``
        (operating income over revenue, newest first; years missing either
        figure, or with no revenue, end the list).
    """
    margins: List[float] = []
    for sales, profit in zip(revenue, operating_income):
        sales, profit = _number(sales), _number(profit)
        if sales is None or profit is None or sales <= 0:
            break
        margins.append(profit / sales)
    latest_revenue = _number(revenue[0]) if revenue else None

    eps: List[float] = []
    for income, count in zip(net_income, shares):
        income, count = _number(income), _number(count)
        if income is None or not count:
            break
        eps.append(income / count * rate)

    latest_shares = _number(shares_now) or (_number(shares[0]) if shares else None)
    equity = _number(equity)
    assets, liabilities = _number(current_assets), _number(current_liabilities)
    debt = _number(long_term_debt)
    if debt is None and assets is not None:
        debt = 0.0  # a balance sheet with no debt figure has no debt
    return {
        "eps": eps,
        "book_per_share": (equity / latest_shares * rate
                           if equity is not None and latest_shares else None),
        "current_ratio": assets / liabilities if assets is not None and liabilities else None,
        "long_term_debt": debt,
        "net_current_assets": (assets - liabilities
                               if assets is not None and liabilities is not None else None),
        "dividend_years": dividends_paid,
        "revenue": latest_revenue * rate if latest_revenue is not None else None,
        "operating_margins": margins,
    }


def _row(frame: Any, *names: str) -> List[Any]:
    """Values of the first row present, newest column first."""
    for name in names:
        if frame is not None and name in frame.index:
            return list(frame.loc[name])
    return []


_rates: Dict[str, float] = {}


def _rate(source: Optional[str], target: Optional[str]) -> float:
    """Units of ``target`` per unit of ``source``, from Yahoo."""
    if not source or not target or source == target:
        return 1.0
    pair = f"{source}{target}=X"
    if pair not in _rates:
        import yfinance as yf

        with equity_data.DOWNLOAD_LOCK:
            rate = _number(yf.Ticker(pair).fast_info["lastPrice"])
        if not rate:
            raise ValueError(f"no exchange rate for {pair}")
        _rates[pair] = rate
    return _rates[pair]


def _yahoo(symbol: str) -> Dict[str, Any]:
    """The company's accounts from Yahoo; empty when it publishes none."""
    import yfinance as yf

    ticker = yf.Ticker(symbol)
    with equity_data.DOWNLOAD_LOCK:
        income = ticker.income_stmt
        balance = ticker.balance_sheet
        paid = ticker.dividends
        info = ticker.info or {}
    net_income = _row(income, "Net Income Common Stockholders", "Net Income")
    shares = _row(balance, "Ordinary Shares Number", "Share Issued")
    if not net_income or not shares:
        return {}

    def latest(*names: str) -> Optional[Any]:
        values = _row(balance, *names)
        return values[0] if values else None

    debt = _row(balance, "Long Term Debt")
    sales = _row(income, "Total Revenue", "Operating Revenue")
    return summarise(
        net_income, shares,
        latest("Stockholders Equity", "Common Stock Equity"),
        latest("Current Assets"), latest("Current Liabilities"),
        debt[0] if debt else None,
        dividend_years((day.date() for day in paid.index), date.today().year),
        _rate(info.get("financialCurrency"), info.get("currency")),
        info.get("sharesOutstanding"),
        sales,
        _row(income, "Operating Income", "Total Operating Income As Reported"),
    )


def _due(record: Optional[dict], now: float) -> bool:
    if not record or record.get("version", 1) < ACCOUNTS_VERSION:
        return True
    return now - (record.get("checked") or 0) >= REFRESH_DAYS * 86400


def update(symbols: List[str], cache_dir: str,
           fetch: Callable[[str], Dict[str, Any]] = _yahoo,
           sleep: Callable[[float], None] = time.sleep,
           clock: Callable[[], float] = time.time) -> int:
    """Look up companies whose accounts are unknown or a month old.

    Companies never looked up go first, otherwise the order given is kept, so
    callers list the companies they most want first. The run stops early when
    Yahoo refuses several lookups in a row or the time limit is reached; the
    rest are looked up at the next update.

    Returns:
        Number of companies looked up.
    """
    started = clock()
    with _lock:
        saved = load(cache_dir)
    due = [symbol for symbol in symbols if _due(saved.get(symbol), started)]
    due.sort(key=lambda symbol: symbol in saved)  # never looked up first
    if not due:
        return 0
    logger.info("Looking up the accounts of %d companies", len(due))
    found: Dict[str, dict] = {}
    failures = 0

    def flush() -> None:
        with _lock:
            current = load(cache_dir)
            current.update(found)
            _save(current, cache_dir)

    for count, symbol in enumerate(due):
        if count:
            sleep(LOOKUP_GAP)
        if clock() - started > MAX_RUN_SECONDS:
            logger.info("Account lookups paused for time; %d left for the next update",
                        len(due) - count)
            break
        try:
            accounts = fetch(symbol)
        except Exception as exc:
            failures += 1
            if failures >= MAX_FAILURES_IN_ROW:
                logger.warning("Yahoo is refusing account lookups (%s); "
                               "%d left for the next update", type(exc).__name__,
                               len(due) - count - 1)
                break
            continue
        failures = 0
        found[symbol] = dict(accounts, checked=clock(), version=ACCOUNTS_VERSION)
        if len(found) % SAVE_EVERY == 0:
            flush()
    if found:
        flush()
    logger.info("Looked up the accounts of %d companies", len(found))
    return len(found)
