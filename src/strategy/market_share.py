"""How each company stands in its industry: revenue share and margin rank.

Revenue share measures size. Margin rank measures pricing power: a company
that dominates its market can charge well above its costs, so its operating
margin is high against its industry. Coca-Cola sells less than PepsiCo, whose
revenue is half snacks, but earns more than twice its operating margin.

Yahoo publishes no market shares, so a company's share is its revenue over the
revenue of every company in the same industry that the scan has accounts for.
That counts listed competitors on the same market only: private and foreign
companies are missing, and a conglomerate's whole revenue counts in its one
industry. A large share says a company dominates its listed peers, not that it
holds a monopoly.

US and ASX companies are compared only with their own market: the two use
different industry lists and different currencies.

For display and filtering only: the trading rules do not use it.
"""

from __future__ import annotations

from collections import defaultdict
from typing import Dict, Iterable, List, Optional, Tuple

#: Fewest companies with revenue for an industry's shares to mean anything.
MIN_PEERS = 3

Share = Tuple[float, int, int]
#: Average margin, rank from 1, companies ranked, industry median margin.
MarginRank = Tuple[float, int, int, float]


def _market(exchange: Optional[str]) -> str:
    return "AU" if exchange == "ASX" else "US"


def industry_shares(rows: Iterable[dict], revenue: Dict[str, Optional[float]]) -> Dict[str, Share]:
    """Share of industry revenue, and rank, for every company that has one.

    Args:
        rows: Scan rows with ``symbol``, ``exchange`` and ``industry``.
        revenue: Latest annual revenue by symbol, in the trading currency.

    Returns:
        ``{symbol: (share from 0 to 1, rank from 1, companies ranked)}``, for
        companies with positive revenue in an industry of at least
        ``MIN_PEERS`` such companies.
    """
    shares: Dict[str, Share] = {}
    for members in _groups(rows, {symbol: sales for symbol, sales in revenue.items()
                                  if sales and sales > 0}):
        total = sum(sales for sales, _ in members)
        for rank, (sales, symbol) in enumerate(members, 1):
            shares[symbol] = (sales / total, rank, len(members))
    return shares


def margin_ranks(rows: Iterable[dict],
                 margins: Dict[str, Optional[List[float]]]) -> Dict[str, MarginRank]:
    """Average operating margin, and its rank in the industry.

    Margins are averaged over every year given, so one unusual year counts
    for less.

    Args:
        rows: Scan rows with ``symbol``, ``exchange`` and ``industry``.
        margins: Operating margins by symbol, one per year.

    Returns:
        ``{symbol: (average margin, rank from 1, companies ranked, industry
        median)}``, for companies in an industry of at least ``MIN_PEERS``
        companies with margins.
    """
    ranks: Dict[str, MarginRank] = {}
    for members in _groups(rows, {symbol: sum(years) / len(years)
                                  for symbol, years in margins.items() if years}):
        values = sorted(margin for margin, _ in members)
        middle = len(values) // 2
        median = values[middle] if len(values) % 2 else (values[middle - 1] + values[middle]) / 2
        for rank, (margin, symbol) in enumerate(members, 1):
            ranks[symbol] = (margin, rank, len(members), median)
    return ranks


def _groups(rows: Iterable[dict], values: Dict[str, float]) -> List[List[Tuple[float, str]]]:
    """Each industry's ``(value, symbol)`` pairs, largest value first.

    Only companies with a value count, and only industries with at least
    ``MIN_PEERS`` of them are returned.
    """
    groups: Dict[Tuple[str, str], List[Tuple[float, str]]] = defaultdict(list)
    for row in rows:
        value = values.get(row["symbol"])
        if row.get("industry") and value is not None:
            groups[(_market(row.get("exchange")), row["industry"])].append((value, row["symbol"]))
    return [sorted(members, key=lambda member: (-member[0], member[1]))
            for members in groups.values() if len(members) >= MIN_PEERS]
