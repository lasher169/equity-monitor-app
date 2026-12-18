"""Unit tests for the constituent universe loaders (no network access)."""

from __future__ import annotations

import pytest

from data import universe


NASDAQ_FIXTURE = """Symbol|Security Name|Market Category|Test Issue|Financial Status|Round Lot Size|ETF|NextShares
AAPL|Apple Inc. - Common Stock|Q|N|N|100|N|N
MSFT|Microsoft Corporation - Common Stock|Q|N|N|100|N|N
NVDA|NVIDIA Corporation - Common Stock|Q|N|N|100|N|N
TESTY|Test Issue Corp - Common Stock|Q|Y|N|100|N|N
File Creation Time: 1215202621:31|||||||
"""

OTHER_LISTED_FIXTURE = """ACT Symbol|Security Name|Exchange|CQS Symbol|ETF|Round Lot Size|Test Issue|NASDAQ Symbol
AAA|Keep NYSE Corp Common Stock|N|AAA|N|100|N|AAA
BBB|NYSE American Corp Common Stock|A|BBB|N|100|N|BBB
CCC|NYSE Arca Corp Common Stock|P|CCC|N|100|N|CCC
DDD|Some ETF Trust|N|DDD|Y|100|N|DDD
EEE|Test Issue Corp Common Stock|N|EEE|N|100|Y|EEE
File Creation Time: 1215202621:31|||||||
"""


def test_parse_nasdaq_listed_keeps_non_test_rows():
    """The pipe parser skips the footer and rows flagged as test issues."""
    rows = universe._parse_nasdaq_listed(NASDAQ_FIXTURE)

    assert [row["symbol"] for row in rows] == ["AAPL", "MSFT", "NVDA"]
    assert {row["exchange"] for row in rows} == {"NASDAQ"}
    assert rows[0]["name"] == "Apple Inc. - Common Stock"


def test_parse_other_listed_filters_exchange_etf_and_test_issue():
    """Only NYSE (N), non-ETF, non-test rows survive the otherlisted parse."""
    rows = universe._parse_other_listed(OTHER_LISTED_FIXTURE)

    assert [row["symbol"] for row in rows] == ["AAA"]
    assert rows[0]["exchange"] == "NYSE"
    assert rows[0]["name"] == "Keep NYSE Corp Common Stock"


def test_share_classes_use_yahoo_symbols():
    """BRK.B becomes BRK-B; units, warrants and preferreds are still dropped."""
    text = "\n".join(
        ["ACT Symbol|Security Name|Exchange|CQS Symbol|ETF|Round Lot Size|Test Issue|NASDAQ Symbol"]
        + [f"{symbol}|Some Corp|N|X|N|100|N|X" for symbol in ("BRK.B", "AAC.U", "AAC.W", "ABR$D")]
        + ["File Creation Time: 1215202621:31|||||||"])

    rows = universe._sanitise_symbols(universe._parse_other_listed(text))

    assert [row["symbol"] for row in rows] == ["BRK-B"]


def test_sanitise_symbols_drops_punctuated_tickers():
    """Warrants, units and index tickers are dropped; ASX codes are kept."""
    rows = [
        {"symbol": "AAPL", "name": "Apple", "exchange": "NASDAQ"},
        {"symbol": " ABC$ ", "name": "Warrant", "exchange": "NYSE"},
        {"symbol": "^GSPC", "name": "Index", "exchange": "NYSE"},
        {"symbol": "A/B", "name": "Unit", "exchange": "NYSE"},
        {"symbol": "A B", "name": "Preferred", "exchange": "NYSE"},
        {"symbol": "BHP.AX", "name": "BHP Group", "exchange": "ASX"},
    ]

    kept = universe._sanitise_symbols(rows, "test")

    assert [row["symbol"] for row in kept] == ["AAPL", "BHP.AX"]


def test_get_universe_dedupes_and_filters_by_exchange(monkeypatch):
    """The union keeps the first occurrence and honours the exchange filter."""
    monkeypatch.setattr(universe, "fetch_nasdaq_listed", lambda cache_dir="data_cache": [
        {"symbol": "AAPL", "name": "Apple", "exchange": "NASDAQ"},
        {"symbol": "DUP", "name": "Dup on NASDAQ", "exchange": "NASDAQ"},
    ])
    monkeypatch.setattr(universe, "fetch_other_listed", lambda cache_dir="data_cache": [
        {"symbol": "DUP", "name": "Dup on NYSE", "exchange": "NYSE"},
        {"symbol": "IBM", "name": "IBM", "exchange": "NYSE"},
    ])
    monkeypatch.setattr(universe, "fetch_asx200", lambda cache_dir="data_cache": [
        {"symbol": "BHP.AX", "name": "BHP Group", "exchange": "ASX"},
    ])

    everything = universe.get_universe()
    assert [row["symbol"] for row in everything] == ["AAPL", "DUP", "IBM", "BHP.AX"]
    assert everything[1]["exchange"] == "NASDAQ"

    asx_only = universe.get_universe(["asx"])
    assert [row["symbol"] for row in asx_only] == ["BHP.AX"]

    us_only = universe.get_universe(["NASDAQ", "NYSE"])
    assert [row["symbol"] for row in us_only] == ["AAPL", "DUP", "IBM"]


def test_fetch_nasdaq_listed_reuses_fresh_cache(tmp_path, monkeypatch):
    """A fresh cache file is parsed without any network call."""
    cache_file = tmp_path / universe.NASDAQ_LISTED_CACHE
    cache_file.write_text(NASDAQ_FIXTURE, encoding="utf-8")

    def _fail(*args, **kwargs):
        raise AssertionError("network must not be used when the cache is fresh")

    monkeypatch.setattr(universe, "_download_text", _fail)

    rows = universe.fetch_nasdaq_listed(cache_dir=str(tmp_path))

    assert [row["symbol"] for row in rows] == ["AAPL", "MSFT", "NVDA"]


def test_fetch_asx200_returns_empty_without_scrape_or_cache(tmp_path, monkeypatch):
    """A failed scrape with no cache logs and returns an empty list."""
    def _fail(url):
        raise RuntimeError("blocked")

    monkeypatch.setattr(universe, "_read_html_tables", _fail)

    assert universe.fetch_asx200(cache_dir=str(tmp_path)) == []


def test_parse_asx200_tables_appends_market_suffix():
    """The constituent table is found by its Code/Company columns."""
    pd = pytest.importorskip("pandas")
    tables = [
        pd.DataFrame({"Foundation": ["1979"], "Operator": ["ASX"]}),
        pd.DataFrame({
            "Code": ["BHP", "CBA", "CSL"],
            "Company": ["BHP Group", "Commonwealth Bank", "CSL Limited"],
            "Sector": ["Materials", "Financials", "Health Care"],
        }),
    ]

    rows = universe._parse_asx200_tables(tables)

    assert [row["symbol"] for row in rows] == ["BHP.AX", "CBA.AX", "CSL.AX"]
    assert rows[0]["exchange"] == "ASX"
    assert rows[1]["name"] == "Commonwealth Bank"


def test_parse_asx_listed_skips_the_title_lines():
    """The ASX file has a title and a blank line before its header."""
    from data.universe import _parse_asx_listed

    text = ('ASX listed companies as at Thu Dec 17\n\n'
            'Company name,ASX code,GICS industry group\n"BHP GROUP LIMITED","BHP","Materials"\n')

    assert _parse_asx_listed(text) == [
        {"symbol": "BHP.AX", "name": "BHP GROUP LIMITED", "exchange": "ASX",
         "industry": "Materials"}]
    assert _parse_asx_listed("<html>error</html>") == []


def test_is_common_stock_filters_other_securities():
    """Funds, warrants, units, preferreds and SPACs are not company shares."""
    from data.universe import is_common_stock

    def check(name, **extra):
        return is_common_stock({"name": name, "exchange": "NYSE", **extra})

    assert check("Agilent Technologies, Inc. Common Stock")
    assert check("Enterprise Products Partners L.P. Common Units")
    assert not check("Kodiak AI, Inc. - Warrant")
    assert not check("BHAV Acquisition Corp - Units")
    assert not check("Valley National Bancorp - 5.5% Series B")
    assert not check("Some Tracker", etf=True)


@pytest.mark.parametrize("name", [
    "America Movil, S.A.B. de C.V. American Depositary Shares (each representing the right to receive twenty)",
    "Brookfield Renewable Partners L.P. Limited Partnership Units",
    "Preferred Bank - Common Stock",
    "BlackRock, Inc. Common Stock",
    "Invesco Ltd Common Stock",
    "Franklin BSP Realty Trust, Inc. Common Stock",
    "Starwood Property Trust Inc.",
    "Northern Trust Corporation - Common Stock",
])
def test_real_companies_survive_the_name_filter(name):
    """Names that resemble funds, rights or units but are ordinary shares."""
    assert universe.is_common_stock({"name": name, "exchange": "NYSE"})


@pytest.mark.parametrize("name", [
    "Ares Acquisition Corporation III Class A Ordinary Shares",
    "KRAKacquisition Corp - Class A Ordinary Shares",
    "Churchill Capital Corp XIII - Class A Ordinary Shares",
    "Highview Merger Corp. - Class A Ordinary Share",
    "Invesco Municipal Trust Common Stock",
    "BlackRock Income Trust Inc. (The)",
    "Comcast Holdings ZONES",
    "Synthetic Fixed-Income Securities, Inc. on behalf of STRATS(SM) Trust",
])
def test_shells_funds_and_repackaged_debt_are_dropped(name):
    """Listed as shares, but not operating companies."""
    assert not universe.is_common_stock({"name": name, "exchange": "NYSE"})


def _asx(*codes):
    return "ASX listed companies\n\nCompany name,ASX code,GICS industry group\n" + "".join(
        f'"{code} LTD","{code}","Materials"\n' for code in codes)


def _refresh_asx(tmp_path, monkeypatch, download):
    """Refresh over a recent saved list of C0 to C19 and return the symbols."""
    (tmp_path / universe.ASX_LISTED_CACHE).write_text(_asx(*(f"C{i}" for i in range(20))))
    monkeypatch.setattr(universe, "_download_text", download)
    universe.refresh_listings(["asx"], str(tmp_path))
    return [row["symbol"] for row in universe.fetch_asx_listed(str(tmp_path))]


def test_refresh_drops_delisted_and_adds_new_companies(tmp_path, monkeypatch):
    current = [f"C{i}" for i in range(1, 20)] + ["NEW"]
    logged = []
    monkeypatch.setattr(universe.logger, "info", lambda text, *args: logged.append(text % args))

    symbols = _refresh_asx(tmp_path, monkeypatch, lambda url: _asx(*current))

    assert symbols == [f"{code}.AX" for code in current]
    assert "ASX removed: C0.AX" in logged and "ASX added: NEW.AX" in logged


@pytest.mark.parametrize("text", [_asx("C1", "C2"), "<html>Busy</html>", None])
def test_refresh_keeps_the_saved_list_when_the_download_is_bad(tmp_path, monkeypatch, text):
    """A cut-off file must not look like thousands of delistings."""
    def download(url):
        if text is None:
            raise OSError("offline")
        return text

    assert len(_refresh_asx(tmp_path, monkeypatch, download)) == 20
