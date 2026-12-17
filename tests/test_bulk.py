"""Unit tests for the bulk price downloader (no network)."""

import json
import os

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


def test_one_missed_answer_does_not_hide_a_company(yahoo, tmp_path):
    """Yahoo skipping a symbol once is not proof that it is delisted."""
    yahoo.dead = {"GSHD"}
    _update(yahoo, ["GSHD", "A", "B"], tmp_path)
    yahoo.dead = set()
    yahoo.batches.clear()

    _update(yahoo, ["GSHD", "C"], tmp_path)

    assert yahoo.batches == [["C", "GSHD"]]  # retried, after everything else
    assert json.loads((tmp_path / bulk.UNAVAILABLE_FILE).read_text()) == {}


def test_symbol_rests_only_after_repeated_separate_failures(yahoo, tmp_path, monkeypatch):
    yahoo.dead = {"DEAD"}
    clock = [1_000_000.0]
    monkeypatch.setattr(bulk.time, "time", lambda: clock[0])

    def tried():
        yahoo.batches.clear()
        _update(yahoo, ["DEAD"], tmp_path)
        return bool(yahoo.batches)

    # Restarting the app over and over counts as a single failure.
    assert all(tried() for _ in range(5))
    for _ in range(bulk.MAX_FAILURES - 1):
        clock[0] += bulk.FAILURE_GAP
        assert tried()
    assert not tried()
    clock[0] += bulk.UNAVAILABLE_DAYS * 86400
    assert tried()


@pytest.mark.parametrize("old", [["GSHD"], {"GSHD": 9e9}])
def test_symbols_given_up_on_by_earlier_versions_are_retried(yahoo, tmp_path, old):
    (tmp_path / bulk.UNAVAILABLE_FILE).write_text(json.dumps(old))
    assert _update(yahoo, ["GSHD"], tmp_path) == 1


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


def test_pending_skips_current_and_resting_symbols(tmp_path, monkeypatch):
    monkeypatch.setattr(bulk, "is_current", lambda symbol, cache_dir: symbol == "CURRENT")
    now = bulk.time.time()
    (tmp_path / bulk.UNAVAILABLE_FILE).write_text(json.dumps({
        "RESTING": {"fails": 3, "checked": now}, "ONCE": {"fails": 1, "checked": now}}))
    assert bulk.pending(["CURRENT", "RESTING", "ONCE", "OLD"], str(tmp_path)) == ["ONCE", "OLD"]
