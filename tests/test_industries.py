"""Tests for company industries (no network)."""

import pytest

from data import industries, universe

ASX = """ASX listed companies as at Fri Dec 18 2026

Company name,ASX code,GICS industry group
"BHP GROUP LIMITED","BHP","Materials"
"SOME TRUST","STR","Not Applic"
"NEW CO LIMITED","NEW","Class Pend"
"""


def test_asx_list_carries_the_gics_industry_group():
    rows = universe._parse_asx_listed(ASX)
    assert [(row["symbol"], industries.asx_industry(row["industry"])) for row in rows] == [
        ("BHP.AX", "Materials"), ("STR.AX", None), ("NEW.AX", None)]


def test_industry_map_combines_asx_groups_and_saved_us_lookups(tmp_path):
    (tmp_path / industries.INDUSTRIES_FILE).write_text(
        '{"AAPL": {"sector": "Technology", "industry": "Consumer Electronics", "checked": 1},'
        ' "GONE": {"sector": null, "industry": null, "checked": 1}}')
    companies = universe._parse_asx_listed(ASX) + [
        {"symbol": "AAPL", "exchange": "NASDAQ"}, {"symbol": "GONE", "exchange": "NYSE"},
        {"symbol": "NEVER", "exchange": "NYSE"}]

    assert industries.industry_map(companies, str(tmp_path)) == {
        "BHP.AX": ("Materials", "Materials"),
        "AAPL": ("Technology", "Consumer Electronics")}


@pytest.fixture
def clock(monkeypatch):
    now = [1_000_000.0]
    return now


def _run(tmp_path, symbols, fetch, clock):
    return industries.update_us(symbols, str(tmp_path), fetch, sleep=lambda s: None,
                                clock=lambda: clock[0])


def test_lookups_are_saved_and_not_repeated_until_old(tmp_path, clock):
    looked_up = []

    def fetch(symbol):
        looked_up.append(symbol)
        return ("Technology", "Software") if symbol != "SHELL" else (None, None)

    assert _run(tmp_path, ["AAA", "SHELL"], fetch, clock) == 2
    assert _run(tmp_path, ["AAA", "SHELL"], fetch, clock) == 0
    clock[0] += industries.RETRY_DAYS * 86400  # no industry: tried again after a week
    assert _run(tmp_path, ["AAA", "SHELL"], fetch, clock) == 1
    clock[0] += industries.REFRESH_DAYS * 86400  # known: refreshed after three months
    assert _run(tmp_path, ["AAA", "SHELL"], fetch, clock) == 2
    assert looked_up == ["AAA", "SHELL", "SHELL", "AAA", "SHELL"]
    assert industries.load(str(tmp_path))["AAA"]["industry"] == "Software"


def test_new_companies_are_looked_up_before_refreshes(tmp_path, clock):
    _run(tmp_path, ["OLD"], lambda symbol: ("S", "I"), clock)
    clock[0] += industries.REFRESH_DAYS * 86400
    order = []
    _run(tmp_path, ["OLD", "NEW"], lambda symbol: order.append(symbol) or ("S", "I"), clock)
    assert order == ["NEW", "OLD"]


def test_lookups_stop_when_yahoo_refuses_and_keep_progress(tmp_path, clock):
    calls = []

    def fetch(symbol):
        calls.append(symbol)
        if symbol.startswith("X"):
            raise OSError("Too Many Requests")
        return "S", "I"

    symbols = ["A1", "A2"] + [f"X{i}" for i in range(10)] + ["B1"]
    assert _run(tmp_path, symbols, fetch, clock) == 2
    assert len(calls) == 2 + industries.MAX_FAILURES_IN_ROW
    assert set(industries.load(str(tmp_path))) == {"A1", "A2"}


def test_lookups_pause_at_the_time_limit(tmp_path, clock):
    def slow(symbol):
        clock[0] += 3600
        return "S", "I"

    count = _run(tmp_path, [f"S{i}" for i in range(10)], slow, clock)
    assert count == industries.MAX_RUN_SECONDS // 3600 + 1
