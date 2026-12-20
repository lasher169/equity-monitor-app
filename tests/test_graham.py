"""Tests for the Graham screen and the saved company accounts (no network)."""

from datetime import date

import pytest

from data import fundamentals
from strategy import graham

# A company Graham would buy at $20: P/E 10, P/B 1.0, sound balance sheet.
SOUND = {"eps": [2.2, 2.0, 1.8, 1.6], "book_per_share": 20.0, "current_ratio": 2.5,
         "long_term_debt": 100.0, "net_current_assets": 300.0, "dividend_years": 25}


def passed(result):
    return [test[1] for test in result["tests"]]


def test_a_sound_cheap_company_passes_every_test():
    result = graham.screen(SOUND, 20.0)
    assert result["score"] == 7 and all(passed(result))
    assert result["pe"] == pytest.approx(10.0) and result["pb"] == pytest.approx(1.0)


def test_the_price_decides_the_valuation_tests():
    result = graham.screen(SOUND, 40.0)  # P/E 20, P/B 2.0, P/E x P/B 40
    assert passed(result)[:2] == [False, False]
    assert result["score"] == 5


def test_a_low_pe_can_justify_a_higher_price_to_book():
    accounts = dict(SOUND, book_per_share=10.0)  # at $20: P/B 2.0 but P/E 10, product 20
    assert passed(graham.screen(accounts, 20.0))[1] is True


def test_losses_fail_the_earnings_tests():
    accounts = dict(SOUND, eps=[2.0, -0.5, 1.8, 1.6])
    result = graham.screen(accounts, 20.0)
    assert passed(result)[4] is False
    assert result["tests"][4][2] == "1 loss-making year of 4"


def test_missing_figures_are_unknown_and_not_counted():
    accounts = dict(SOUND, current_ratio=None, net_current_assets=None, book_per_share=None)
    result = graham.screen(accounts, 20.0)
    assert passed(result)[1:4] == [None, None, None]
    assert result["score"] == 4


def test_a_short_history_cannot_be_judged_for_earnings():
    result = graham.screen(dict(SOUND, eps=[2.0, 1.9]), 20.0)
    assert passed(result)[4] is None and passed(result)[6] is None


def test_no_accounts_or_price_gives_no_score():
    assert graham.screen(None, 20.0) is None
    assert graham.screen({"eps": []}, 20.0) is None
    assert graham.screen(SOUND, None) is None


def test_accounts_become_per_share_figures_in_the_trading_currency():
    accounts = fundamentals.summarise(
        net_income=[200.0, 150.0, float("nan"), 90.0], shares=[100.0, 100.0, 100.0, 100.0],
        equity=1000.0, current_assets=500.0, current_liabilities=200.0,
        long_term_debt=None, dividends_paid=12, rate=1.5)
    assert accounts["eps"] == [3.0, 2.25]  # stops at the missing year
    assert accounts["book_per_share"] == 15.0
    assert accounts["current_ratio"] == 2.5
    assert accounts["long_term_debt"] == 0.0  # no debt line: no debt
    assert accounts["net_current_assets"] == 300.0
    assert accounts["revenue"] is None
    accounts = fundamentals.summarise([1.0], [1.0], None, None, None, None, 0, rate=2.0,
                                      revenue=[50.0, 40.0, 0.0, 30.0],
                                      operating_income=[10.0, 2.0, 1.0, 3.0])
    assert accounts["revenue"] == 100.0  # latest, in the trading currency
    assert accounts["operating_margins"] == [0.2, 0.05]  # stops at the year with no sales


def test_book_value_uses_todays_share_count():
    accounts = fundamentals.summarise([10.0], [100.0], 1000.0, None, None, None, 0,
                                      shares_now=500.0)
    assert accounts["book_per_share"] == 2.0  # shares issued since the report
    assert accounts["eps"] == [0.1]  # each year's earnings keep that year's count


def test_dividend_years_count_back_from_last_year():
    paid = [date(2026, 3, 1), date(2025, 3, 1), date(2024, 9, 1), date(2022, 3, 1)]
    assert fundamentals.dividend_years(paid, 2026) == 2  # 2025, 2024; 2023 missed
    assert fundamentals.dividend_years(paid, 2028) == 0


def test_lookups_are_saved_refreshed_monthly_and_new_companies_go_first(tmp_path):
    now = [1_000_000.0]
    looked_up = []

    def run(symbols):
        return fundamentals.update(symbols, str(tmp_path),
                                   lambda symbol: looked_up.append(symbol) or {"eps": [1.0]},
                                   sleep=lambda s: None, clock=lambda: now[0])

    assert run(["OLD"]) == 1
    assert run(["OLD"]) == 0
    now[0] += fundamentals.REFRESH_DAYS * 86400
    assert run(["OLD", "NEW"]) == 2
    assert looked_up == ["OLD", "NEW", "OLD"]
    assert fundamentals.load(str(tmp_path))["NEW"]["eps"] == [1.0]


def test_accounts_saved_before_a_new_figure_are_looked_up_again(tmp_path):
    (tmp_path / fundamentals.FUNDAMENTALS_FILE).write_text(
        '{"OLD": {"eps": [1.0], "checked": 999999}}')  # no version: before revenue
    looked_up = []
    fundamentals.update(["OLD"], str(tmp_path), lambda s: looked_up.append(s) or {},
                        sleep=lambda s: None, clock=lambda: 1_000_000.0)
    assert looked_up == ["OLD"]


def test_lookups_stop_when_yahoo_refuses_and_keep_progress(tmp_path):
    def fetch(symbol):
        if symbol.startswith("X"):
            raise OSError("Too Many Requests")
        return {"eps": [1.0]}

    symbols = ["A1"] + [f"X{i}" for i in range(10)] + ["B1"]
    assert fundamentals.update(symbols, str(tmp_path), fetch, sleep=lambda s: None) == 1
    assert set(fundamentals.load(str(tmp_path))) == {"A1"}
