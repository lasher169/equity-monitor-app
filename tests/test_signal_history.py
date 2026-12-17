"""Tests for the weekly record of scan results."""

import csv

from data.signal_history import save_week

MARKETS = {"US": "STAGE_3", "AU": "STAGE_2"}


def _rows(week="2026-12-11", judged=10, total=10):
    """Scan rows of which the first ``judged`` have a verdict."""
    return [{"symbol": "BHP.AX" if i == 0 else f"S{i}", "name": "A, B", "exchange": "X",
             "stage": "STAGE_2", "signal": "BUY" if i == 0 else "HOLD" if i < judged else None,
             "signal_reasons": ["one", "two"], "price": 1.5, "week_ending": week}
            for i in range(total)]


def _read(path):
    with open(path, newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def test_saves_one_dated_file_per_week(tmp_path):
    first = save_week(_rows(), MARKETS, tmp_path)
    second = save_week(_rows("2026-12-18"), MARKETS, tmp_path)

    assert [first.name, second.name] == ["2026-12-11.csv", "2026-12-18.csv"]
    rows = _read(first)
    assert len(rows) == 10
    assert rows[0]["signal"] == "BUY" and rows[0]["name"] == "A, B"
    assert rows[0]["market_stage"] == "STAGE_2" and rows[1]["market_stage"] == "STAGE_3"
    assert rows[0]["reasons"] == "one; two"


def test_partial_week_is_not_recorded(tmp_path):
    """Early on, only some companies have the new week's prices."""
    rows = _rows("2026-12-18", total=3) + _rows("2026-12-11", total=7)
    assert save_week(rows, MARKETS, tmp_path) is None
    # Prices are a week behind the index, so nothing could be judged.
    assert save_week(_rows(judged=0), MARKETS, tmp_path) is None
    assert save_week([], MARKETS, tmp_path) is None
    assert list(tmp_path.iterdir()) == []


def test_record_is_only_replaced_by_a_fuller_scan(tmp_path):
    path = save_week(_rows(judged=9), MARKETS, tmp_path)
    original = path.read_text()

    assert save_week(_rows(judged=9), {"US": None, "AU": None}, tmp_path) is None
    assert path.read_text() == original
    assert save_week(_rows(judged=10), MARKETS, tmp_path) == path
    assert path.read_text() != original


def test_week_shortened_by_a_holiday_uses_its_friday(tmp_path):
    path = save_week(_rows("2026-04-02"), MARKETS, tmp_path)
    assert path.name == "2026-04-03.csv"
