"""Tests for IBKR holdings: report download, parsing, exit rules and privacy."""

import json
from datetime import datetime, timedelta

import pytest

import dashboard
from data import ibkr_flex
from data.ibkr_flex import FlexError, Holding, fetch_statement, parse_holdings
from strategy import holdings as rules

TOKEN = "secret-token-123"
ACCEPTED = ("<FlexStatementResponse><Status>Success</Status><ReferenceCode>777</ReferenceCode>"
            "<Url>https://elsewhere.example/</Url></FlexStatementResponse>")


def _failure(code, message="try later"):
    return (f"<FlexStatementResponse><Status>Fail</Status><ErrorCode>{code}</ErrorCode>"
            f"<ErrorMessage>{message}</ErrorMessage></FlexStatementResponse>")


def _position(symbol="BHP", exchange="ASX", currency="AUD", position="100", cost="45.2",
              level="SUMMARY", category="STK"):
    return (f'<OpenPosition assetCategory="{category}" symbol="{symbol}" description="{symbol} LTD" '
            f'listingExchange="{exchange}" currency="{currency}" position="{position}" '
            f'costBasisPrice="{cost}" markPrice="56.1" levelOfDetail="{level}" />')


def _report(*positions):
    return ('<FlexQueryResponse><FlexStatements><FlexStatement toDate="2026-12-16"><OpenPositions>'
            + "".join(positions) +
            "</OpenPositions></FlexStatement></FlexStatements></FlexQueryResponse>")


def _parse(*positions):
    return parse_holdings(ibkr_flex._parse(_report(*positions)))


def _fetch(replies):
    calls, waits = [], []

    def get(method, params):
        calls.append((method, params["q"]))
        return replies[len(calls) - 1]
    root = fetch_statement(TOKEN, "55", get=get, sleep=waits.append)
    return root, calls, waits


def test_report_is_requested_then_collected():
    root, calls, waits = _fetch([_failure(1009), ACCEPTED, _failure(1019), _report()])

    assert root.tag == "FlexQueryResponse"
    assert calls == [("SendRequest", "55"), ("SendRequest", "55"),
                     ("GetStatement", "777"), ("GetStatement", "777")]
    assert len(waits) == 3


def test_permanent_errors_stop_at_once_without_leaking_the_token():
    with pytest.raises(FlexError) as error:
        _fetch([_failure(1015, f"Token {TOKEN} is invalid.")])
    assert "1015" in str(error.value) and TOKEN not in str(error.value)


def test_network_errors_do_not_reveal_the_address(monkeypatch):
    def fail(request, timeout):
        raise OSError(request.full_url)
    monkeypatch.setattr(ibkr_flex.urllib.request, "urlopen", fail)
    with pytest.raises(FlexError) as error:
        fetch_statement(TOKEN, "55")
    assert str(error.value) == "Could not reach IBKR"
    assert error.value.__suppress_context__


def test_gives_up_when_the_report_never_finishes():
    with pytest.raises(FlexError, match="in time"):
        _fetch([ACCEPTED] + [_failure(1019)] * ibkr_flex.MAX_TRIES)


@pytest.mark.parametrize("symbol, exchange, currency, expected", [
    ("BHP", "ASX", "AUD", "BHP.AX"),
    ("AAPL", "NASDAQ", "USD", "AAPL"),
    ("BRK B", "NYSE", "USD", "BRK-B"),
    ("BHP", "", "AUD", "BHP.AX"),
    ("VOD", "LSE", "GBP", None),
])
def test_tickers_are_translated(symbol, exchange, currency, expected):
    assert _parse(_position(symbol, exchange, currency))[0].symbol == expected


def test_lots_are_not_counted_twice_and_accounts_are_combined():
    lot = _position(position="60", level="LOT")
    assert _parse(_position(), lot)[0].quantity == 100
    both = _parse(_position(position="1,000", cost="10"), _position(position="3000", cost="20"))
    assert (both[0].quantity, both[0].cost) == (4000, 17.5)
    lots_only = _parse(lot, _position(position="40", level="LOT"))
    assert lots_only[0].quantity == 100


def test_other_assets_are_ignored_and_a_wrong_query_is_explained():
    assert _parse(_position(category="OPT")) == []
    with pytest.raises(FlexError, match="Open Positions"):
        parse_holdings(ibkr_flex._parse("<FlexQueryResponse/>"))


def _weekly(closes):
    start = datetime(2025, 1, 3)
    return [{"time": start + timedelta(weeks=i), "open": c, "high": c * 1.01,
             "low": c * 0.99, "close": c, "volume": 1000.0} for i, c in enumerate(closes)]


def test_stop_rises_but_never_falls():
    rising = [100 + i for i in range(60)]
    first = rules.ratchet_stop(_weekly(rising), None)
    later = rules.ratchet_stop(_weekly(rising + [160, 161]), first)
    assert later["stop"] > first["stop"]
    fallen = rules.ratchet_stop(_weekly(rising + [160, 161] + [100] * 12), later)
    assert fallen["stop"] == pytest.approx(later["stop"])


def test_stop_is_rescaled_after_a_share_split():
    closes = [100 + i for i in range(60)]
    record = rules.ratchet_stop(_weekly(closes), None)
    halved = rules.ratchet_stop(_weekly([close / 2 for close in closes]), record)
    assert halved["stop"] == pytest.approx(record["stop"] / 2)


@pytest.mark.parametrize("stage, stop, price, action", [
    ("STAGE_2", 90.0, 100.0, "HOLD"), ("STAGE_3", 90.0, 100.0, "HOLD"),
    ("STAGE_2", 90.0, 90.0, "SELL"), ("STAGE_4", 90.0, 100.0, "SELL"),
    (None, None, 100.0, None),
])
def test_actions_follow_the_exit_rules(stage, stop, price, action):
    assert rules._advice(stage, stop, price)[0] == action


def test_uncovered_positions_get_no_advice_and_stops_are_private(tmp_path, monkeypatch):
    monkeypatch.setattr(rules, "fetch_weekly_ohlcv", lambda symbol, start: _weekly(range(100, 180)))
    monkeypatch.setattr(rules, "scan_symbol",
                        lambda *args, **kwargs: _Scan())
    path = tmp_path / "stops.json"
    rows = rules.review_holdings([
        Holding("AAPL", "AAPL", "Apple", "USD", 10, 50.0, 179.0),
        Holding("TSLA", "TSLA", "Tesla", "USD", -10, 100.0, 80.0),
        Holding(None, "VOD", "Vodafone", "GBP", 10, 1.0, 2.0)], path)

    assert [row["action"] for row in rows] == ["HOLD", None, None]
    assert rows[1]["gain_pct"] == pytest.approx(20.0)
    assert list(json.loads(path.read_text())) == ["AAPL"]
    assert path.stat().st_mode & 0o077 == 0


class _Scan:
    stage = "STAGE_2"


@pytest.fixture
def secured(monkeypatch):
    monkeypatch.setenv("DASHBOARD_PASSWORD", "pässword")
    monkeypatch.setenv("IBKR_FLEX_TOKEN", TOKEN)
    monkeypatch.setenv("IBKR_FLEX_QUERY_ID", "55")
    monkeypatch.setattr(dashboard, "holdings_state",
                        {"rows": [{"symbol": "BHP.AX"}], "error": None, "as_of": "2026-12-16"})
    return dashboard.app.test_client()


@pytest.mark.parametrize("path", ["/", "/api/data", "/api/market", "/api/holdings",
                                  "/api/symbol/BHP.AX", "/api/trend_summary"])
def test_every_page_needs_the_password(secured, path):
    assert secured.get(path).status_code == 401
    assert secured.get(path, auth=("me", "wrong")).status_code == 401
    assert secured.get(path, auth=("me", "pässword")).status_code != 401


def test_live_connection_needs_the_password(secured):
    assert not dashboard.socketio.test_client(dashboard.app).is_connected()


def test_holdings_stay_hidden_without_a_password(secured, monkeypatch):
    monkeypatch.delenv("DASHBOARD_PASSWORD")
    reply = secured.get("/api/holdings").get_json()
    assert reply == {"status": "needs_password"}
    assert not dashboard._holdings_enabled()


def test_failed_refresh_keeps_the_last_holdings(secured, monkeypatch, caplog):
    def fail(token, query_id):
        raise FlexError("Could not reach IBKR")
    monkeypatch.setattr(ibkr_flex, "fetch_statement", fail)
    dashboard._refresh_holdings()
    reply = secured.get("/api/holdings", auth=("me", "pässword")).get_json()
    assert reply["error"] == "Could not reach IBKR"
    assert reply["rows"] == [{"symbol": "BHP.AX"}]
    assert TOKEN not in caplog.text
