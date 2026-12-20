"""Tests for the all-companies watchlist served by the dashboard."""

import time as time_module

import pytest

import dashboard
from strategy.scanner import ScanResult


@pytest.fixture
def client(monkeypatch):
    """Dashboard client over 120 scanned companies."""
    rows = [ScanResult(symbol=f"S{i}.AX" if i % 2 else f"S{i}", name=f"Company {i}",
                       exchange="ASX" if i % 2 else "NYSE",
                       stage="STAGE_2" if i < 30 else "STAGE_4",
                       signal="BUY" if i < 3 else "HOLD",
                       week_ending="2026-12-11").to_dict() for i in range(120)]
    monkeypatch.setattr(dashboard, "scan_results", rows)
    monkeypatch.setenv("WATCHLIST", "ALL")
    return dashboard.app.test_client()


def test_pages_cover_every_company_once(client):
    seen = []
    for page in (1, 2, 3):
        data = client.get(f"/api/market?page={page}").get_json()
        seen += [row["symbol"] for row in data["rows"]]
    assert data["pages"] == 3 and data["total"] == 120
    assert len(set(seen)) == 120


@pytest.mark.parametrize("query, total", [
    ("exchange=ASX", 60), ("stage=STAGE_2", 30), ("signal=BUY", 3),
    ("q=company 119", 1), ("q=s7.ax", 1), ("exchange=ASX&stage=STAGE_2", 15), ("q=nothing", 0),
])
def test_filters_and_search(client, query, total):
    assert client.get("/api/market?" + query).get_json()["total"] == total


def test_graham_filter_keeps_companies_passing_every_ticked_test(client):
    def tests(*passed):
        return [[f"Test {i}", value, ""] for i, value in enumerate(passed)]
    rows = dashboard.scan_results
    rows[0]["graham_tests"] = tests(True, True, True, True, True, True, True)
    rows[1]["graham_tests"] = tests(True, False, None, True, True, True, True)
    rows[2]["graham_tests"] = tests(False, True, True, True, True, True, True)

    def symbols(ticked):
        data = client.get("/api/market?graham_tests=" + ticked).get_json()
        return sorted(row["symbol"] for row in data["rows"])

    assert symbols("0") == ["S0", "S1.AX"]
    assert symbols("0,1") == ["S0"]
    assert symbols("2") == ["S0", "S2"]  # unknown is not passed
    assert symbols("1,2,3") == ["S0", "S2"]
    assert client.get("/api/market?graham_tests=").get_json()["total"] == 120


def test_bad_paging_values_are_clamped(client):
    data = client.get("/api/market?page=999&size=100000").get_json()
    assert data["size"] == dashboard.MAX_PAGE_SIZE and data["page"] == 1
    assert client.get("/api/market?page=-5&size=abc").get_json()["page"] == 1


def test_snapshot_summarises_instead_of_sending_every_company(client):
    scan = client.get("/api/data").get_json()["scan"]
    assert scan["watch_all"] and scan["count"] == 120
    assert scan["stage2"] == 30 and scan["buys"] == 3
    assert "results" not in scan


def test_symbol_lookup_only_serves_scanned_companies(client, monkeypatch):
    monkeypatch.setattr(dashboard, "load_daily_ohlcv", lambda symbol, start: [])
    assert client.get("/api/symbol/S1.AX").get_json()["symbol"]["name"] == "Company 1"
    assert client.get("/api/symbol/UNKNOWN").status_code == 404


def test_a_listed_watchlist_still_works(client, monkeypatch):
    monkeypatch.setenv("WATCHLIST", "AAPL, BHP.AX")
    assert dashboard.get_watchlist() == ["AAPL", "BHP.AX"]
    assert not dashboard._scan_enabled()


from datetime import datetime, time as clock
from zoneinfo import ZoneInfo

from data.equity_data import _week_settled

SYDNEY = ZoneInfo("Australia/Sydney")
NEW_YORK = ZoneInfo("America/New_York")
SATURDAY = 5


@pytest.mark.parametrize("now, expected", [
    (datetime(2026, 12, 18, 9, 0), datetime(2026, 12, 19, 10, 0)),   # Friday
    (datetime(2026, 12, 19, 9, 59), datetime(2026, 12, 19, 10, 0)),  # Saturday, before
    (datetime(2026, 12, 19, 10, 0), datetime(2026, 12, 26, 10, 0)),  # Saturday, at the time
    (datetime(2026, 12, 20, 8, 0), datetime(2026, 12, 26, 10, 0)),   # Sunday
    # Sydney's clocks go back on 5 April and forward on 4 October 2026.
    (datetime(2026, 4, 1, 12, 0), datetime(2026, 4, 4, 10, 0)),
    (datetime(2026, 4, 4, 11, 0), datetime(2026, 4, 11, 10, 0)),
    (datetime(2026, 10, 3, 11, 0), datetime(2026, 10, 10, 10, 0)),
])
def test_next_update_is_saturday_10am_sydney(now, expected):
    when = dashboard._next_update(now.replace(tzinfo=SYDNEY), SATURDAY, clock(10, 0))
    assert when.replace(tzinfo=None) == expected
    assert when.utcoffset() == expected.replace(tzinfo=SYDNEY).utcoffset()


@pytest.mark.parametrize("day", [datetime(2026, 1, 3), datetime(2026, 3, 14), datetime(2026, 4, 11),
                                 datetime(2026, 7, 4), datetime(2026, 11, 7)])
def test_saturday_10am_sydney_is_after_the_us_weekly_close(day):
    """Friday's US prices count as final by the update, whatever the clocks do."""
    new_york = day.replace(hour=10, tzinfo=SYDNEY).astimezone(NEW_YORK).replace(tzinfo=None)
    assert new_york >= _week_settled(datetime(new_york.year, new_york.month, new_york.day))


def test_default_schedule(monkeypatch):
    for name in ("UPDATE_DAY", "UPDATE_TIME", "UPDATE_TIMEZONE"):
        monkeypatch.delenv(name, raising=False)
    assert dashboard._update_schedule() == (SATURDAY, clock(10, 0), SYDNEY)


@pytest.fixture
def steps(monkeypatch):
    """Record the weekly update's steps instead of running them."""
    done = []
    monkeypatch.setenv("WATCHLIST", "ALL")
    monkeypatch.setattr(dashboard, "_holdings_enabled", lambda: True)
    monkeypatch.setattr(dashboard, "refresh_listings", lambda exchanges: done.append("lists"))
    monkeypatch.setattr(dashboard, "fetch_weekly_ohlcv",
                        lambda symbol, start: done.append("index " + symbol) or [])

    def scan():
        done.append("start prices")
        time_module.sleep(0.05)  # a background step would let the next one start now
        done.append("prices done")
    monkeypatch.setattr(dashboard, "_refresh_market_scan", scan)
    monkeypatch.setattr(dashboard, "_update_removals", lambda: done.append("removals"))
    monkeypatch.setattr(dashboard, "_update_company_data",
                        lambda: done.append("industries and accounts"))
    monkeypatch.setattr(dashboard, "_refresh_holdings", lambda: done.append("holdings"))
    return done



def test_weekly_update_runs_each_step_after_the_last(steps, monkeypatch):
    monkeypatch.setattr(dashboard, "_missing_prices", lambda: (0, 100))
    dashboard._weekly_update(sleep=lambda seconds: steps.append("wait"))
    assert steps == ["lists", "index ^AXJO", "index ^GSPC",
                     "start prices", "prices done", "removals", "holdings",
                     "industries and accounts"]


def test_prices_are_retried_hourly_while_yahoo_is_not_answering(steps, monkeypatch):
    missing = iter([(900, 7000), (400, 7000), (100, 7000), (100, 7000)])
    monkeypatch.setattr(dashboard, "_missing_prices", lambda: next(missing))
    waits = []
    dashboard._weekly_update(sleep=waits.append)
    assert waits == [3600, 3600]
    assert steps.count("prices done") == 3


def test_retries_stop_after_six_hours(steps, monkeypatch):
    monkeypatch.setattr(dashboard, "_missing_prices", lambda: (7000, 7000))
    waits = []
    dashboard._weekly_update(sleep=waits.append)
    assert len(waits) == dashboard.MISSING_RETRIES


def test_weekly_chart_has_the_30_and_10_week_averages(monkeypatch):
    weeks = [{"time": datetime(2026, 1, 2) + dashboard.timedelta(weeks=i), "close": float(i + 1)}
             for i in range(40)]
    monkeypatch.setattr(dashboard, "load_weekly_ohlcv", lambda symbol, start: weeks)

    rows = dashboard._weekly_chart("AAA")

    assert len(rows) == 40 and rows[0] == ["2026-01-02", 1.0, None, None]
    assert rows[28][2] is None and rows[29][2] == pytest.approx(15.5)  # mean of 1..30
    assert rows[-1][2] == pytest.approx(25.5)  # mean of 11..40
    assert rows[8][3] is None and rows[9][3] == pytest.approx(5.5)  # mean of 1..10
    assert rows[-1][3] == pytest.approx(35.5)  # mean of 31..40


def test_industry_filter_and_list(client, monkeypatch):
    rows = dashboard.scan_results
    for i, row in enumerate(rows):
        row["sector"] = "Materials" if row["exchange"] == "ASX" else ("Technology" if i % 4 == 0 else None)
    data = client.get("/api/market?sector=Materials").get_json()
    assert data["total"] == 60
    assert client.get("/api/market").get_json()["sectors"] == ["Materials", "Technology"]
    assert client.get("/api/market?exchange=NYSE").get_json()["sectors"] == ["Technology"]


def test_share_filter_keeps_leaders_or_big_shares(client):
    rows = dashboard.scan_results
    rows[0].update(industry_share=0.6, industry_rank=1)
    rows[1].update(industry_share=0.3, industry_rank=2)
    rows[2].update(industry_share=0.05, industry_rank=1)

    def total(share):
        return client.get("/api/market?share=" + share).get_json()["total"]

    assert total("leader") == 2
    assert total("25") == 2
    assert total("50") == 1
    assert total("") == 120


def test_margin_filter_ranks_against_the_industry(client):
    rows = dashboard.scan_results
    for i, rank in enumerate([1, 2, 5, 8]):
        rows[i].update(margin_rank=rank, margin_peers=8, margin=0.3 - i * 0.1,
                       margin_median=0.05)

    def total(margin):
        return client.get("/api/market?margin=" + margin).get_json()["total"]

    assert total("top") == 1
    assert total("quarter") == 2  # top 2 of 8
    assert total("median") == 3  # margins 0.3, 0.2 and 0.1 beat 0.05
    assert total("") == 120
