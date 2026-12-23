"""The pure pieces the Macro boards share: the drawn lines and the figures of change.

A board is a table with one row cursor, group names above some rows and a note under
others. What is tested here is which line carries the cursor, which row each line
belongs to and how a change is spelled; the screens that draw them are tested under the
pilot.
"""

from __future__ import annotations

import datetime as dt

import pytest

from fund.tui._views.board_model import (
    BoardRow,
    BoardText,
    ChartLabels,
    board_lines,
    percent_change,
    seat_cursor,
    signed_change,
    signed_figure,
    significant_places,
    stale_note,
)
from fund.tui._views.instrument_fresh import Domain

_NOW = dt.datetime(2026, 12, 12, 12, 0, tzinfo=dt.timezone.utc)


def _row(key: str, title: str = "", note: str = "") -> BoardRow:
    chart = ChartLabels(heading=key, name=key, label=key)
    return BoardRow(key, f"{key} line", chart, title=title, note=note)


def _text(*rows: BoardRow) -> BoardText:
    return BoardText("header", "names", rows)


def test_a_chart_leaves_its_decimals_to_the_chart_engine_unless_it_asks() -> None:
    assert ChartLabels(heading="h", name="n", label="l").decimals is None


def test_a_row_without_a_chart_is_a_row_all_the_same() -> None:
    drawn = board_lines(_text(BoardRow("a", "a line")), 0)

    assert drawn.table.split("\n") == ["  names", "▸ a line"]


@pytest.mark.parametrize(
    ("figure", "places"),
    [
        (6912.45, 4),
        (1.1545, 4),
        (0.0000123, 8),
        (1e-30, 12),
        (0.0, 4),
        (float("nan"), 4),
    ],
)
def test_a_small_figure_keeps_four_significant_digits(
    figure: float, places: int
) -> None:
    assert significant_places(figure) == places


@pytest.mark.parametrize(
    ("figure", "grouping", "spelled"),
    [
        (85.3, "", "+85.30"),
        (-1234.5, "", "-1234.50"),
        (-1234.5, ",", "-1,234.50"),
        (-0.001, ",", "0.00"),
    ],
)
def test_a_signed_figure_has_no_sign_once_it_rounds_to_nothing(
    figure: float, grouping: str, spelled: str
) -> None:
    assert signed_figure(figure, 2, grouping) == spelled


def test_the_cursor_marks_the_line_of_its_row_only() -> None:
    drawn = board_lines(_text(_row("a"), _row("b")), 1)

    assert drawn.table.split("\n") == ["  names", "  a line", "▸ b line"]
    assert drawn.owners == (0, 1)


def test_group_names_and_notes_take_lines_of_their_own() -> None:
    rows = (_row("a", title="Rates"), _row("b", note="stale"))

    drawn = board_lines(_text(*rows), 0)

    assert drawn.table.split("\n") == [
        "  names",
        "  Rates",
        "▸ a line",
        "  b line",
        "    stale",
    ]
    # A click on a note opens its row; a click on a group name opens nothing.
    assert drawn.owners == (None, 0, 1, 1)


def test_the_lines_to_keep_in_view_include_the_group_name_and_the_note() -> None:
    rows = (_row("a"), _row("b", title="Credit", note="stale"))

    drawn = board_lines(_text(*rows), 1)

    assert (drawn.first, drawn.last) == (1, 3)


def test_a_board_without_rows_keeps_only_its_column_names() -> None:
    drawn = board_lines(_text(), 0)

    assert (drawn.table, drawn.owners, drawn.first, drawn.last) == ("  names", (), 0, 0)


@pytest.mark.parametrize(
    ("latest", "earlier", "places", "spelled"),
    [
        (4.25, 4.2, 2, "+0.05"),
        (4.2, 4.25, 2, "-0.05"),
        (4.2, 4.2001, 2, "0.00"),
        (1.0, 0.0, 0, "+1"),
        (0.0, 0.0, 0, "0"),
        (4.25, None, 2, "-"),
        (float("nan"), 4.0, 2, "-"),
    ],
)
def test_a_change_carries_its_sign_and_never_a_negative_zero(
    latest: float, earlier: float | None, places: int, spelled: str
) -> None:
    assert signed_change(latest, earlier, places) == spelled


@pytest.mark.parametrize(
    ("latest", "earlier", "spelled"),
    [
        (1.1545, 1.15, "+0.39%"),
        (1.14, 1.2, "-5.00%"),
        (1.0, 1.0, "0.00%"),
        (1.0, None, "-"),
        (1.0, 0.0, "-"),
    ],
)
def test_a_percent_change_is_relative_to_the_earlier_figure(
    latest: float, earlier: float | None, spelled: str
) -> None:
    assert percent_change(latest, earlier) == spelled


@pytest.mark.parametrize(
    ("key", "position", "seated"),
    [("b", 0, 1), ("gone", 1, 1), ("gone", 7, 2), (None, 0, 0)],
)
def test_rows_read_again_keep_the_cursor_on_its_row_or_as_near(
    key: str | None, position: int, seated: int
) -> None:
    rows = (_row("a"), _row("b"), _row("c"))

    assert seat_cursor(rows, key, position) == seated


def test_the_cursor_of_an_empty_board_is_at_the_top() -> None:
    assert seat_cursor((), "a", 3) == 0


def test_a_fresh_figure_has_no_note() -> None:
    assert stale_note(_NOW - dt.timedelta(days=4), Domain.DAILY, _NOW) == ""


def test_a_stale_figure_is_told_in_words_with_its_fetch_day_and_age() -> None:
    note = stale_note(_NOW - dt.timedelta(days=5), Domain.DAILY, _NOW)

    assert note == "fetched 2026-12-07  stale, age 5.0 d"
