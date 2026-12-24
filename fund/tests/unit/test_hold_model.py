"""The text of the HOLD screen: a fund's holdings as a header, a summary and rows.

The model is pure, so every rule about units, missing values, hostile text and widths
is decided here without a terminal; ``test_tui_hold.py`` checks that the lines reach the
screen.
"""

from __future__ import annotations

import datetime as dt

from _etf_fakes import make_holdings
from portopt_db.etf_views import HoldingRow

from fund.tui._views.hold_model import HoldText, build_hold_text
from fund.tui._views.stored_text import CURSOR_WIDTH, LINE_WIDTH

# The fake snapshot is dated 2026-12-11, so it is a day and a half old.
_NOW = dt.datetime(2026, 12, 12, 12, 0, tzinfo=dt.timezone.utc)
_NAME = "Vanguard FTSE All-World"


def _text(*rows: HoldingRow, now: dt.datetime = _NOW, name: str = _NAME) -> HoldText:
    holdings = make_holdings(rows=rows) if rows else make_holdings()
    return build_hold_text("VWCE.DE", name, holdings, now, LINE_WIDTH)


def _row(symbol: str, weight: float | None, name: str | None = "Acme") -> HoldingRow:
    return HoldingRow(symbol, name, weight, known=True)


def test_the_header_dates_the_snapshot() -> None:
    header = _text().header

    assert header == f"HOLD VWCE.DE  {_NAME}  as of 2026-12-11  age 1.5 d"


def test_a_snapshot_older_than_ten_days_is_flagged_stale() -> None:
    header = _text(now=_NOW + dt.timedelta(days=10)).header

    assert "as of 2026-12-11  stale, age 11.5 d" in header


def test_the_summary_line_sums_the_weights() -> None:
    text = _text(_row("A", 0.2), _row("B", 0.142))

    assert text.summary == "top 2 holdings, together 34.2%"


def test_a_row_carries_its_rank_symbol_name_and_weight() -> None:
    heading, first, second = _text().rows

    assert heading.split() == ["#", "symbol", "name", "weight"]
    assert first.split() == ["1", "AAPL", "Apple", "Inc.", "7.0%"]
    assert second.split() == ["2", "NESN.SW", "Nestle", "SA", "5.0%"]


def test_a_null_weight_is_a_dash() -> None:
    text = _text(_row("A", None, name=None))

    assert text.rows[1].split() == ["1", "A", "-", "-"]
    assert text.summary == "top 1 holdings, together -"


def test_a_sum_that_leaves_rows_out_says_how_many() -> None:
    text = _text(_row("A", 0.2), _row("B", None))

    assert text.summary == "top 2 holdings, together 20.0%, 1 without a weight"


def test_a_weight_over_100_percent_is_marked_and_noted() -> None:
    text = _text(_row("A", 1.2), _row("B", 0.1))

    assert text.rows[1].endswith("120.0%*")
    assert text.rows[2].endswith("10.0%")
    assert text.footnote == "* over 100% as stored"
    assert _text().footnote == ""


def test_markup_in_a_name_is_literal() -> None:
    text = _text(_row("[b]A[/b]", 0.1, name="[red]x[/]\x1b[31m\nsecond"))

    assert "[red]x[/]" in text.rows[1]
    assert "[b]A[/b]" in text.rows[1]
    assert "\x1b" not in text.rows[1]
    assert len(text.rows) == 2


def test_rows_fit_80_columns() -> None:
    text = _text(_row("S" * 60, 1.5, name="N" * 200), name="F" * 200)

    for line in text.rows:
        assert len(line) <= LINE_WIDTH - CURSOR_WIDTH, line
    for line in text.header.splitlines():
        assert len(line) <= LINE_WIDTH, line
    assert "150.0%" in text.rows[1]
