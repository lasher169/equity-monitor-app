"""Tests for the record of tickers that left the exchange lists (no network)."""

import json
from datetime import date

import pytest

from data import removals, universe

TODAY = date(2026, 12, 18)

FEED = """<?xml version="1.0"?><rss><channel>
<item><title>Australian Mines renames to First Scandium</title>
<link>https://news.example.com/a</link><pubDate>Thu, 17 Dec 2026 01:00:00 GMT</pubDate>
<source url="https://news.example.com">Example News</source></item>
<item><title>Older story</title><link>https://news.example.com/b</link>
<pubDate>Tue, 01 Dec 2026 01:00:00 GMT</pubDate></item>
<item><title>Bad link</title><link>javascript:alert(1)</link></item>
</channel></rss>"""


@pytest.fixture
def cache(tmp_path):
    (tmp_path / "scan_results.json").write_text(json.dumps([
        {"symbol": "AUZ.AX", "stage": "STAGE_2", "signal": "HOLD", "price": 0.15,
         "mansfield_rs": 27.2, "week_ending": "2026-12-11"},
        {"symbol": "OLD.AX", "stage": "STAGE_4", "signal": "HOLD", "price": 1.0},
    ]))
    return tmp_path


def _rows(*pairs):
    return [{"symbol": symbol, "name": name, "exchange": "ASX"} for symbol, name in pairs]


def test_a_removal_keeps_its_last_analysis_and_same_day_additions(cache):
    removals.record("ASX", _rows(("AUZ.AX", "AUSTRALIAN MINES LIMITED")),
                    _rows(("FSD.AX", "FIRST SCANDIUM LIMITED")), str(cache), TODAY)

    [item] = removals.load(str(cache))
    assert item["removed"] == "2026-12-18" and item["trending"]
    assert item["last"]["stage"] == "STAGE_2" and item["last"]["price"] == 0.15
    assert item["possible_new"] == [{"symbol": "FSD.AX", "name": "FIRST SCANDIUM LIMITED"}]


def test_many_same_day_additions_are_matched_by_name(cache):
    added = _rows(("AAA.AX", "ALPHA GOLD LTD"), ("BBB.AX", "BETA LTD"),
                  ("CCC.AX", "GAMMA LTD"), ("DDD.AX", "DELTA COPPER LTD"))
    removals.record("ASX", _rows(("OLD.AX", "ALPHA MINING LIMITED")), added, str(cache), TODAY)

    [item] = removals.load(str(cache))
    assert [row["symbol"] for row in item["possible_new"]] == ["AAA.AX"]
    assert not item["trending"]


def test_recording_twice_on_one_day_keeps_one_entry(cache):
    for _ in range(2):
        removals.record("ASX", _rows(("AUZ.AX", "AUSTRALIAN MINES LIMITED")), [],
                        str(cache), TODAY)
    assert len(removals.load(str(cache))) == 1


def test_list_check_records_only_tickers_that_left_the_list(tmp_path, monkeypatch):
    """A ticker still listed but no longer an ordinary share has not left."""
    saved = ("ACT Symbol|Security Name|Exchange|CQS Symbol|ETF|Round Lot Size|Test Issue|NASDAQ Symbol\n"
             "AAA|Alpha Corp Common Stock|N|AAA|N|100|N|AAA\n"
             "BBB|Beta Corp Common Stock|N|BBB|N|100|N|BBB\n"
             + "".join(f"K{i}|Keep {i} Corp Common Stock|N|K{i}|N|100|N|K{i}\n" for i in range(20))
             + "File Creation Time: 1215202621:31|||||||\n")
    current = saved.replace("AAA|Alpha Corp Common Stock", "AAA|Alpha Acquisition Corp Unit") \
        .replace("BBB|Beta Corp Common Stock|N|BBB|N|100|N|BBB\n", "")
    (tmp_path / universe.OTHER_LISTED_CACHE).write_text(saved)
    monkeypatch.setattr(universe, "_download_text", lambda url: current)

    universe.refresh_listings(["NYSE"], str(tmp_path))

    assert [item["symbol"] for item in removals.load(str(tmp_path))] == ["BBB"]


def test_backfill_finds_companies_missing_from_the_current_lists(cache):
    history = cache / "signal_history"
    history.mkdir()
    (history / "2026-12-11.csv").write_text(
        "symbol,name,exchange,stage,signal,price,week_ending\n"
        "AUZ.AX,AUSTRALIAN MINES LIMITED,ASX,STAGE_2,HOLD,0.15,2026-12-11\n"
        "BHP.AX,BHP GROUP LIMITED,ASX,STAGE_3,HOLD,45,2026-12-11\n"
        "AAPL,Apple Inc.,NASDAQ,STAGE_2,HOLD,250,2026-12-11\n")

    assert removals.backfill({"ASX": {"BHP.AX"}}, str(cache), TODAY) == 1
    assert removals.backfill({"ASX": {"BHP.AX"}}, str(cache), TODAY) == 0
    [item] = removals.load(str(cache))
    assert (item["symbol"], item["last_seen"], item["trending"]) == ("AUZ.AX", "2026-12-11", True)


def test_news_is_newest_first_with_safe_links_only():
    item = {"symbol": "AUZ.AX", "name": "AUSTRALIAN MINES LIMITED", "exchange": "ASX"}
    urls = []
    news = removals.fetch_news(item, lambda url: urls.append(url) or FEED)

    assert [headline["title"] for headline in news] == [
        "Australian Mines renames to First Scandium", "Older story"]
    assert news[0]["source"] == "Example News" and news[0]["published"] == "2026-12-17"
    assert "%22AUSTRALIAN+MINES%22+ASX" in urls[0] and "%22ASX%3AAUZ%22" in urls[1]
    assert "gl=AU" in urls[0]


def test_news_is_looked_up_once_then_again_a_week_later(cache, monkeypatch):
    removals.record("ASX", _rows(("AUZ.AX", "AUSTRALIAN MINES LIMITED")), [], str(cache), TODAY)
    clock = [1_000_000.0]
    monkeypatch.setattr(removals.time, "time", lambda: clock[0])

    def run():
        return removals.update_news(str(cache), lambda url: FEED, sleep=lambda s: None)

    assert run() == 1
    assert run() == 0
    clock[0] += removals.RECHECK_DAYS * 86400
    assert run() == 1
    clock[0] += removals.RECHECK_DAYS * 86400
    assert run() == 0
    assert removals.load(str(cache))[0]["news_checks"] == 2


def test_news_lookups_stop_when_google_does_not_answer(cache):
    removals.record("ASX", _rows(*[(f"X{i}.AX", f"X{i} LTD") for i in range(10)]), [],
                    str(cache), TODAY)
    calls = []

    def down(url):
        calls.append(url)
        raise OSError("offline")

    assert removals.update_news(str(cache), down, sleep=lambda s: None) == 0
    assert len(calls) == 3
    assert all(item["news_checks"] == 0 for item in removals.load(str(cache)))
