"""Unit tests for the bulk price downloader (no network)."""

import json
import os
import time

import pytest

from data import bulk


@pytest.fixture
def yahoo(monkeypatch):
    """Stub one batch download; ``dead`` symbols never return data."""
    class Yahoo:
        dead = set()
        batches = []
        waits = []

    Yahoo.batches, Yahoo.waits, Yahoo.dead = [], [], set()

    def download(symbols, cache_dir):
        Yahoo.batches.append(list(symbols))
        return [symbol for symbol in symbols if symbol in Yahoo.dead]

    monkeypatch.setattr(bulk, "_download_batch", download)
    monkeypatch.setattr(bulk, "is_current", lambda symbol, cache_dir: symbol == "CURRENT")
    return Yahoo


def _update(yahoo, symbols, tmp_path):
    return bulk.update_cache(symbols, str(tmp_path), sleep=yahoo.waits.append)


def test_only_stale_symbols_are_downloaded(yahoo, tmp_path):
    assert _update(yahoo, ["CURRENT", "OLD"], tmp_path) == 1
    assert yahoo.batches == [["OLD"]]


def test_symbols_without_data_are_skipped_then_retried_last(yahoo, tmp_path):
    yahoo.dead = {"DEAD"}
    symbols = ["DEAD", "A", "B"]
    assert _update(yahoo, symbols, tmp_path) == 2

    yahoo.batches.clear()
    _update(yahoo, symbols, tmp_path)
    assert yahoo.batches == [["A", "B"]]

    # A week later it gets one more try, after everything else.
    path = tmp_path / bulk.UNAVAILABLE_FILE
    path.write_text(json.dumps({"DEAD": time.time() - 8 * 86400}))
    yahoo.batches.clear()
    _update(yahoo, symbols, tmp_path)
    assert yahoo.batches == [["A", "B", "DEAD"]]


def test_outage_stops_without_marking_companies_dead(yahoo, tmp_path):
    symbols = [f"S{i}" for i in range(120)]
    yahoo.dead = set(symbols)

    assert _update(yahoo, symbols, tmp_path) == 0

    assert len(yahoo.batches) == bulk.MAX_TRIES
    assert yahoo.waits == [30, 60, 120, 240]
    assert not os.path.exists(tmp_path / bulk.UNAVAILABLE_FILE)


def test_get_companies_uses_the_full_asx_list(monkeypatch):
    monkeypatch.setattr(bulk, "get_universe", lambda exchanges, cache_dir: [
        {"symbol": "AAPL", "name": "Apple - Common Stock", "exchange": "NASDAQ"},
        {"symbol": "ACMEW", "name": "Acme - Warrant", "exchange": "NASDAQ"}])
    monkeypatch.setattr(bulk, "fetch_asx_listed", lambda cache_dir: [
        {"symbol": "ZAG.AX", "name": "ZULEIKA GOLD", "exchange": "ASX"}])

    assert [row["symbol"] for row in bulk.get_companies()] == ["AAPL", "ZAG.AX"]
    assert [row["symbol"] for row in bulk.get_companies(["ASX"])] == ["ZAG.AX"]
