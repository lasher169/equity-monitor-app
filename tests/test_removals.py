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


CODE_CHANGES = """<div class="cmp-tabs__tabpanel" data-cmp-data-layer="{&#34;x&#34;:{&#34;dc:title&#34;:&#34;2026&#34;}}">
<table><thead><tr><th>As of *</th><th>Old details</th><th></th><th>New details</th><th></th></tr></thead>
<tbody><tr><td>18-Dec</td><td>AUZ</td><td>Australian Mines Limited</td><td>FSD</td><td>First Scandium Limited</td></tr>
<tr><td>8-Dec</td><td>DAF</td><td>Discovery Alaska Limited</td><td>DAF</td><td>Discovery Resources Ltd</td></tr>
<tr><td>1-Dec </td><td>AER</td><td>Aeeris Ltd</td><td>BHI</td><td>Blue Horizon Intel Ltd</td></tr></tbody></table></div>
<div class="cmp-tabs__tabpanel" data-cmp-data-layer="{&#34;x&#34;:{&#34;dc:title&#34;:&#34;2025&#34;}}">
<table><tbody><tr><td>3-Mar</td><td>OLD</td><td>Old Co Ltd</td><td>NEW</td><td>New Co Ltd</td></tr></tbody></table></div>"""

DELISTED = json.dumps([
    {"code": "OML", "name_full": "OOH!MEDIA LIMITED", "delisting_date": "2026-12-10",
     "reason_delisted": "As from the close of trading on Friday, 11 December 2026 the abovementioned company will be removed"},
    {"code": "OLD", "name_full": "OLD CO LTD", "delisting_date": "2026-06-01",
     "reason_delisted": "Removed."},
])


def _official_sources(url):
    return CODE_CHANGES if url == removals.ASX_CODE_CHANGES_URL else DELISTED


def test_asx_code_changes_are_read_with_their_year():
    rows = removals.parse_asx_code_changes(CODE_CHANGES)
    assert rows[0] == {"date": "2026-12-18", "old": "AUZ", "old_name": "Australian Mines Limited",
                       "new": "FSD", "new_name": "First Scandium Limited"}
    assert [row["date"] for row in rows] == ["2026-12-18", "2026-12-08", "2026-12-01", "2025-03-03"]


def test_official_records_replace_the_guesses_and_headlines(cache):
    removals.record("ASX", _rows(("AUZ.AX", "AUSTRALIAN MINES LIMITED"), ("OML.AX", "OOH!MEDIA LIMITED"),
                                 ("OLD.AX", "OLD CO LTD"), ("NONE.AX", "NO RECORD LTD")),
                    _rows(("FSD.AX", "FIRST SCANDIUM LIMITED")), str(cache), TODAY)

    assert removals.update_official(str(cache), _official_sources, TODAY) == 2
    items = {item["symbol"]: item for item in removals.load(str(cache))}

    auz = items["AUZ.AX"]["official"]
    assert (auz["kind"], auz["new_symbol"], auz["date"]) == ("Code change", "FSD.AX", "2026-12-18")
    assert items["AUZ.AX"]["possible_new"] == [] and items["AUZ.AX"]["news"] == []
    oml = items["OML.AX"]["official"]
    assert oml["kind"] == "Removed from the Official List" and oml["notice"].endswith("removed…")
    # Codes are reused, so a record from months earlier is not this removal.
    assert "official" not in items["OLD.AX"] and "official" not in items["NONE.AX"]
    assert items["NONE.AX"]["possible_new"] == [{"symbol": "FSD.AX", "name": "FIRST SCANDIUM LIMITED"}]


def test_news_is_only_looked_up_without_an_official_record(cache):
    removals.record("ASX", _rows(("AUZ.AX", "AUSTRALIAN MINES LIMITED"), ("NONE.AX", "NO RECORD LTD")),
                    [], str(cache), TODAY)
    removals.update_official(str(cache), _official_sources, TODAY)
    looked_up = []
    removals.update_news(str(cache), lambda url: looked_up.append(url) or FEED, sleep=lambda s: None)
    assert looked_up and all("AUZ" not in url and "AUSTRALIAN" not in url for url in looked_up)


def test_official_search_stops_six_weeks_after_a_removal(cache):
    removals.record("ASX", _rows(("NONE.AX", "NO RECORD LTD")), [], str(cache), TODAY)
    calls = []
    later = date.fromordinal(TODAY.toordinal() + removals.OFFICIAL_SEARCH_DAYS + 1)
    removals.update_official(str(cache), lambda url: calls.append(url) or "", later)
    assert calls == []


def test_us_removals_are_not_sent_to_the_asx(cache):
    removals.record("NASDAQ", [{"symbol": "GONE", "name": "Gone Inc."}], [], str(cache), TODAY)
    calls = []
    assert removals.update_official(str(cache), lambda url: calls.append(url) or "", TODAY) == 0
    assert calls == []
