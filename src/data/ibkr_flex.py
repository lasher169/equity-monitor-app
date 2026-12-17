"""Read current holdings from Interactive Brokers' Flex Web Service.

Read-only: the service runs a report the account owner set up in Client Portal
and returns it as XML. It cannot place orders. The token travels in the web
address, so addresses are never logged or included in errors.
"""

from __future__ import annotations

import os
import time
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional

BASE_URL = "https://ndcdyn.interactivebrokers.com/AccountManagement/FlexWebService/"
MAX_TRIES = 8
WAIT_SECONDS = 10
#: IBKR error codes that mean "ask again shortly".
RETRY_CODES = {"1001", "1004", "1005", "1006", "1007", "1008", "1009", "1018", "1019", "1021"}

US_EXCHANGES = ("NASDAQ", "NYSE", "AMEX", "ARCA", "BATS", "PINK")


class FlexError(Exception):
    """A report could not be read. The message is safe to display."""


@dataclass
class Holding:
    """One share position.

    Attributes:
        symbol: Yahoo-style ticker, or None for markets the app does not cover.
        ibkr_symbol: Ticker as IBKR writes it.
        name: Company name.
        currency: Trading currency.
        quantity: Shares held; negative for a short position.
        cost: Average cost per share.
        price: IBKR's closing price on the report date.
    """

    symbol: Optional[str]
    ibkr_symbol: str
    name: str
    currency: str
    quantity: float
    cost: Optional[float]
    price: Optional[float]


def configured() -> bool:
    """Report whether a Flex token and query ID are set."""
    return bool(os.getenv("IBKR_FLEX_TOKEN") and os.getenv("IBKR_FLEX_QUERY_ID"))


def _get(method: str, params: Dict[str, str]) -> str:
    """Call one Flex endpoint and return the response body."""
    url = f"{BASE_URL}{method}?{urllib.parse.urlencode({**params, 'v': '3'})}"
    request = urllib.request.Request(url, headers={"User-Agent": "equity-monitor"})
    try:
        with urllib.request.urlopen(request, timeout=30) as response:
            return response.read().decode("utf-8")
    except urllib.error.HTTPError as exc:
        raise FlexError(f"IBKR returned HTTP {exc.code}") from None
    except (OSError, ValueError):
        raise FlexError("Could not reach IBKR") from None


def _parse(text: str) -> ET.Element:
    """Parse a response, hiding its content if it is not XML."""
    try:
        return ET.fromstring(text)
    except ET.ParseError:
        raise FlexError("IBKR sent a reply that is not XML. Set the query's format to XML.") from None


def fetch_statement(token: str, query_id: str,
                    get: Callable[[str, Dict[str, str]], str] = _get,
                    sleep: Callable[[float], None] = time.sleep) -> ET.Element:
    """Ask IBKR to run a Flex query and wait for the finished report.

    Args:
        token: Flex Web Service token.
        query_id: Activity Flex Query ID.
        get: Replaced in tests.
        sleep: Replaced in tests.

    Returns:
        Root element of the report.

    Raises:
        FlexError: When IBKR refuses the request or never finishes the report.
    """
    method, params = "SendRequest", {"t": token, "q": query_id}
    for attempt in range(MAX_TRIES):
        if attempt:
            sleep(WAIT_SECONDS)
        root = _parse(get(method, params))
        if root.tag == "FlexQueryResponse":
            return root
        reference = root.findtext("ReferenceCode")
        if method == "SendRequest" and root.findtext("Status") == "Success" and reference:
            method, params = "GetStatement", {"t": token, "q": reference}
            continue
        code = root.findtext("ErrorCode") or "unknown"
        if code not in RETRY_CODES:
            message = (root.findtext("ErrorMessage") or "request refused").replace(token, "***")
            raise FlexError(f"IBKR error {code}: {message}")
    raise FlexError("IBKR did not finish the report in time; it will be tried again")


def _number(value: Optional[str]) -> Optional[float]:
    """Read an IBKR number, which may contain thousands separators."""
    try:
        return float((value or "").replace(",", ""))
    except ValueError:
        return None


def _yahoo_symbol(symbol: str, exchange: str, currency: str) -> Optional[str]:
    """Translate an IBKR ticker, or return None for other markets."""
    if exchange == "ASX" or (not exchange and currency == "AUD"):
        return f"{symbol}.AX"
    if exchange.startswith(US_EXCHANGES) or (not exchange and currency == "USD"):
        return symbol.replace(" ", "-").replace(".", "-")
    return None


def parse_holdings(root: ET.Element) -> List[Holding]:
    """Extract share positions, combining accounts and tax lots.

    Args:
        root: Report returned by ``fetch_statement``.

    Returns:
        One Holding per share, sorted by ticker. Options, bonds, currencies
        and other asset classes are left out.

    Raises:
        FlexError: When the query lacks the Open Positions section or fields.
    """
    if root.find(".//OpenPositions") is None:
        raise FlexError("The Flex query has no Open Positions section")
    rows = [row.attrib for row in root.iter("OpenPosition")
            if row.get("assetCategory", "STK") == "STK"]
    # A query can list each position as a summary, as tax lots, or both.
    summaries = [row for row in rows if row.get("levelOfDetail", "SUMMARY") == "SUMMARY"]
    groups: Dict[tuple, List[dict]] = {}
    for row in summaries or rows:
        if not row.get("symbol") or _number(row.get("position")) is None:
            raise FlexError("The Flex query must include Symbol and Quantity")
        key = (row["symbol"], row.get("listingExchange", ""), row.get("currency", ""))
        groups.setdefault(key, []).append(row)

    holdings = []
    for (symbol, exchange, currency), members in groups.items():
        sizes = [_number(row["position"]) for row in members]
        costs = [_number(row.get("costBasisPrice")) for row in members]
        quantity = sum(sizes)
        if not quantity:
            continue
        cost = None if None in costs else \
            sum(size * cost for size, cost in zip(sizes, costs)) / quantity
        holdings.append(Holding(
            symbol=_yahoo_symbol(symbol, exchange, currency), ibkr_symbol=symbol,
            name=members[0].get("description", ""), currency=currency,
            quantity=quantity, cost=cost, price=_number(members[0].get("markPrice")),
        ))
    return sorted(holdings, key=lambda holding: holding.ibkr_symbol)
