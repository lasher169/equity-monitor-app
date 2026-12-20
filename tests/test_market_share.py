"""Tests for industry revenue shares (no network)."""

import pytest

from strategy.market_share import MIN_PEERS, industry_shares, margin_ranks


def row(symbol, industry, exchange="NYSE"):
    return {"symbol": symbol, "industry": industry, "exchange": exchange}


def test_shares_and_ranks_within_an_industry():
    rows = [row("A", "Rail"), row("B", "Rail"), row("C", "Rail"), row("D", "Rail")]
    shares = industry_shares(rows, {"A": 60.0, "B": 30.0, "C": 10.0, "D": None})
    assert shares["A"] == pytest.approx((0.6, 1, 3))
    assert shares["C"] == pytest.approx((0.1, 3, 3))
    assert "D" not in shares  # no revenue: not counted


def test_us_and_asx_are_separate_markets():
    rows = [row(s, "Gold") for s in "ABC"] + [row(s + ".AX", "Gold", "ASX") for s in "XYZ"]
    shares = industry_shares(rows, {s: 1.0 for s in ["A", "B", "C", "X.AX", "Y.AX", "Z.AX"]})
    assert shares["A"][2] == 3 and shares["X.AX"][2] == 3


def test_too_few_companies_or_no_industry_gives_no_share():
    rows = [row(s, "Niche") for s in "AB"][:MIN_PEERS - 1] + [row("C", None)]
    assert industry_shares(rows, {"A": 5.0, "B": 1.0, "C": 9.0}) == {}


def test_margins_are_averaged_and_ranked_against_the_industry_median():
    rows = [row(s, "Drinks") for s in "ABCD"] + [row("E", "Drinks")]
    ranks = margin_ranks(rows, {"A": [0.3, 0.2], "B": [0.1], "C": [-0.1, 0.0],
                                "D": [0.05], "E": []})
    assert ranks["A"] == pytest.approx((0.25, 1, 4, 0.075))
    assert ranks["C"] == pytest.approx((-0.05, 4, 4, 0.075))
    assert "E" not in ranks  # no margins: not ranked
