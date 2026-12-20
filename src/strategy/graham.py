"""Benjamin Graham's tests for the defensive investor, as a screen.

From The Intelligent Investor (chapter 14) and Security Analysis. Each company
is scored on how many of seven tests it passes. The screen is for display and
filtering only: the trading rules do not use it.

Yahoo carries only about four years of accounts, so the two earnings history
tests cover those years instead of the ten Graham asked for. The dividend test
uses the full dividend history, so it keeps his twenty years.

A test that cannot be judged (accounts missing, or too short a history) counts
as not passed.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

#: Most a defensive investor should pay for average earnings.
PE_MAX = 15.0
#: Most a defensive investor should pay for book value...
PB_MAX = 1.5
#: ...unless a low P/E makes up for it: P/E times P/B at most 22.5.
PE_TIMES_PB_MAX = 22.5
#: Current assets at least twice current liabilities.
CURRENT_RATIO_MIN = 2.0
#: Years of unbroken dividends.
DIVIDEND_YEARS = 20
#: Graham asked for a third more earnings over ten years: about 3% a year.
GROWTH_PER_YEAR = 0.03
#: Years of earnings averaged for the P/E.
PE_YEARS = 3
#: Fewest years of earnings for the history tests to be judged.
MIN_EARNINGS_YEARS = 3

TEST_COUNT = 7


def _ratio(value: Optional[float], digits: int = 1) -> str:
    return "unknown" if value is None else f"{value:.{digits}f}"


def screen(accounts: Optional[Dict[str, Any]], price: Optional[float]) -> Optional[Dict[str, Any]]:
    """Score a company on Graham's seven tests.

    Args:
        accounts: Saved accounts from ``data.fundamentals``: ``eps`` (per share
            in the trading currency, newest year first), ``book_per_share``,
            ``current_ratio``, ``long_term_debt``, ``net_current_assets`` and
            ``dividend_years``.
        price: Latest share price, in the trading currency.

    Returns:
        ``score`` (tests passed), ``tests`` (``[name, passed, detail]`` each,
        passed being True, False or None when it could not be judged), ``pe``
        and ``pb``; or None when there are no accounts or no price.
    """
    if not accounts or not accounts.get("eps") or not price or price <= 0:
        return None
    eps: List[float] = accounts["eps"]
    tests: List[list] = []

    recent = eps[:PE_YEARS]
    average = sum(recent) / len(recent)
    pe = price / average if average > 0 else None
    book = accounts.get("book_per_share")
    pb = price / book if book and book > 0 else None

    if average <= 0:
        tests.append([f"P/E at most {PE_MAX:g}", False, "No average earnings"])
    else:
        tests.append([f"P/E at most {PE_MAX:g}", pe <= PE_MAX,
                      f"P/E {pe:.1f} on {len(recent)}-year average earnings"])

    name = f"P/B at most {PB_MAX:g}, or P/E × P/B at most {PE_TIMES_PB_MAX:g}"
    if book is not None and book <= 0:
        tests.append([name, False, "No book value"])
    elif pb is None:
        tests.append([name, None, "Book value unknown"])
    elif pe is None:
        tests.append([name, pb <= PB_MAX, f"P/B {pb:.2f}, no earnings"])
    else:
        tests.append([name, pb <= PB_MAX or pe * pb <= PE_TIMES_PB_MAX,
                      f"P/B {pb:.2f}, P/E × P/B {pe * pb:.1f}"])

    ratio = accounts.get("current_ratio")
    tests.append([f"Current ratio at least {CURRENT_RATIO_MIN:g}",
                  None if ratio is None else ratio >= CURRENT_RATIO_MIN,
                  f"Current ratio {_ratio(ratio, 2)}"])

    debt, net = accounts.get("long_term_debt"), accounts.get("net_current_assets")
    if debt is None or net is None:
        tests.append(["Long-term debt at most net current assets", None, "Balance sheet unknown"])
    else:
        tests.append(["Long-term debt at most net current assets", debt <= net,
                      "No long-term debt" if debt == 0 else
                      f"Debt is {debt / net:.1f}× net current assets" if net > 0 else
                      "Net current assets are negative"])

    years = len(eps)
    losses = sum(1 for value in eps if value <= 0)
    tests.append([f"Profit in each of the last {years} years",
                  False if losses else (None if years < MIN_EARNINGS_YEARS else True),
                  f"{losses} loss-making year{'s' if losses != 1 else ''} of {years}" if losses
                  else f"Profitable in all {years} years"])

    paid = accounts.get("dividend_years")
    tests.append([f"Dividends every year for {DIVIDEND_YEARS} years",
                  None if paid is None else paid >= DIVIDEND_YEARS,
                  "Dividend history unknown" if paid is None else
                  f"Unbroken for {paid} year{'s' if paid != 1 else ''}"])

    name = f"Earnings grew at least {GROWTH_PER_YEAR:.0%} a year"
    if years < MIN_EARNINGS_YEARS:
        tests.append([name, None, f"Only {years} year{'s' if years != 1 else ''} of earnings"])
    elif eps[-1] <= 0 or eps[0] <= 0:
        tests.append([name, False, "A loss at the start or end of the period"])
    else:
        growth = (eps[0] / eps[-1]) ** (1 / (years - 1)) - 1
        tests.append([name, growth >= GROWTH_PER_YEAR,
                      f"{growth:+.1%} a year over {years - 1} years"])

    return {"score": sum(1 for test in tests if test[1] is True), "tests": tests,
            "pe": pe, "pb": pb}
