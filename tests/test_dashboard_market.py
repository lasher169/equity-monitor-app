"""Tests for the all-companies watchlist served by the dashboard."""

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
