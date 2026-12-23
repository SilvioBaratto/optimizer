"""The text pieces the stored-data list screens share: header, rule, stamp and table.

Every rule here is decided without a terminal: how a stamp is flagged, when a long name
takes its own header line, how a table shrinks its text columns to the line and never
cuts a figure.
"""

from __future__ import annotations

import datetime as dt
from decimal import Decimal

import pytest

from fund.tui._views.anr_model import LINE_WIDTH, MAX_LINE_WIDTH
from fund.tui._views.instrument_fresh import Domain
from fund.tui._views.stored_text import (
    COLUMN_GAP,
    CURSOR_WIDTH,
    Column,
    bounded_width,
    header_text,
    is_over_whole,
    link_text,
    over_footnote,
    rule,
    share_cells,
    stamp_text,
    table_lines,
    with_cursor,
    wrap_text,
)

_UTC = dt.timezone.utc
_STAMP = dt.datetime(2026, 12, 12, 7, 0)
_NOW = dt.datetime(2026, 12, 12, 11, 0, tzinfo=_UTC)
_FIVE_DAYS_LATER = dt.datetime(2026, 12, 17, 7, 0, tzinfo=_UTC)
_LINE = 76


@pytest.mark.parametrize(
    ("panel", "expected"),
    [(0, LINE_WIDTH), (LINE_WIDTH - 10, LINE_WIDTH), (90, 90), (999, MAX_LINE_WIDTH)],
)
def test_the_width_of_a_line_stays_between_the_bounds(
    panel: int, expected: int
) -> None:
    assert bounded_width(panel) == expected


def test_a_rule_names_its_block_and_fills_the_line() -> None:
    line = rule("Roster (10)", 40)

    assert line.startswith("─ Roster (10) ─")
    assert len(line) == 40
    assert set(line.rstrip("─")) <= set("─ Roster(10)")


def test_a_rule_title_longer_than_the_line_is_cut_to_it() -> None:
    line = rule("t" * 200, 40)

    assert len(line) == 40
    assert "…" in line


def test_a_fresh_stamp_shows_its_day_and_age_and_no_flag() -> None:
    assert stamp_text(_STAMP, Domain.DAILY, _NOW) == "updated 2026-12-12  age 4 h"


def test_a_stale_stamp_shows_the_flag_before_the_age() -> None:
    text = stamp_text(_STAMP, Domain.DAILY, _FIVE_DAYS_LATER)

    assert text == "updated 2026-12-12  stale, age 5.0 d"


def test_a_stamp_that_is_not_known_is_stale_with_no_day() -> None:
    assert stamp_text(None, Domain.WEEKLY, _NOW) == "updated -  stale, age unknown"


def test_a_label_replaces_the_word_updated() -> None:
    text = stamp_text(_STAMP, Domain.DAILY, _NOW, label="fetched")

    assert text.startswith("fetched ")


def test_a_header_puts_the_code_symbol_name_and_stamp_on_one_line() -> None:
    header = header_text("HDS", "AAPL", "Apple Inc.", _STAMP, Domain.DAILY, _NOW, _LINE)

    assert header == "HDS AAPL  Apple Inc.  updated 2026-12-12  age 4 h"


def test_a_name_that_does_not_fit_takes_a_line_of_its_own_whole() -> None:
    name = "Taiwan Semiconductor Manufacturing Company Limited"

    header = header_text("HDS", "TSM", name, _STAMP, Domain.DAILY, _NOW, 60)

    first, second = header.splitlines()
    assert first == "HDS TSM  updated 2026-12-12  age 4 h"
    assert second == name


def test_a_name_longer_than_the_line_is_cut_on_its_own_line() -> None:
    header = header_text("HDS", "X", "n" * 200, _STAMP, Domain.DAILY, _NOW, 60)

    assert len(header.splitlines()[1]) == 60


def test_a_missing_name_prints_a_dash_and_text_is_made_safe() -> None:
    nameless = header_text("HDS", "X", None, _STAMP, Domain.DAILY, _NOW, _LINE)
    hostile = header_text(
        "HDS", "X\x1b[2J", "A\x07B", _STAMP, Domain.DAILY, _NOW, _LINE
    )

    assert nameless.startswith("HDS X  -  updated")
    assert "\x1b" not in hostile
    assert "\x07" not in hostile


def test_the_stale_flag_of_a_header_is_never_cut_off() -> None:
    header = header_text(
        "HDS", "S" * 40, "N" * 80, _STAMP, Domain.DAILY, _FIVE_DAYS_LATER, _LINE
    )

    assert all(len(line) <= _LINE for line in header.splitlines())
    assert "stale, age 5.0 d" in header


def _table(width: int, names: tuple[str, ...]) -> tuple[str, ...]:
    return table_lines(
        (
            Column("name", names, flexible=True),
            Column("when", ("2026-12-11",) * len(names)),
            Column("shares", ("1.0K",) * len(names), right=True),
        ),
        width,
    )


def test_a_table_aligns_text_left_and_figures_right_under_their_headings() -> None:
    lines = _table(_LINE, ("Ann", "Bartholomew"))

    gap = " " * COLUMN_GAP
    assert lines[0] == f"{'name':<11}{gap}{'when':<10}{gap}{'shares':>6}"
    assert lines[1] == f"{'Ann':<11}{gap}2026-12-11{gap}{'1.0K':>6}"
    assert lines[2] == f"{'Bartholomew':<11}{gap}2026-12-11{gap}{'1.0K':>6}"


def test_a_table_never_outgrows_its_width_and_cuts_only_the_text_column() -> None:
    lines = _table(40, ("N" * 100,))

    assert all(len(line) <= 40 for line in lines)
    assert lines[1].startswith("N")
    assert "…" in lines[1]
    assert lines[1].rstrip().endswith("1.0K")


def test_a_short_text_keeps_its_width_and_leaves_the_slack_to_the_long_one() -> None:
    columns = (
        Column("a", ("x",), flexible=True),
        Column("b", ("y" * 100,), flexible=True),
    )

    lines = table_lines(columns, 30)

    assert lines[1].startswith("x  y")
    assert len(lines[1]) == 30


def test_a_figure_is_never_cut_however_narrow_the_line_is() -> None:
    columns = (
        Column("name", ("n" * 50,), flexible=True),
        Column("value", ("123.4B pence",), right=True),
    )

    lines = table_lines(columns, 20)

    assert lines[1].rstrip().endswith("123.4B pence")


def test_a_table_with_no_rows_is_its_heading_alone() -> None:
    lines = _table(_LINE, ())

    assert len(lines) == 1
    assert lines[0].split() == ["name", "when", "shares"]


def test_text_in_a_cell_loses_its_control_characters_and_markup_stays_literal() -> None:
    lines = _table(_LINE, ("Evil\x1b[2J[red]x[/]",))

    assert "\x1b" not in lines[1]
    assert "[red]x[/]" in lines[1]


def test_a_cell_that_is_never_cut_still_loses_its_control_characters() -> None:
    columns = (
        Column("value", ("US\x1b[2J\x07\t\nD", "9% "), right=True),
        Column("when", ("2026-12-11",) * 2),
    )

    lines = table_lines(columns, _LINE)

    # The trailing blank is alignment the caller put there, so it has to survive.
    assert [line.split("  2026")[0] for line in lines[1:]] == ["US[2J  D", "     9% "]


def test_a_header_can_name_its_stamp_and_carry_a_note_after_it() -> None:
    header = header_text(
        "N",
        "AAPL",
        "Apple Inc.",
        _STAMP,
        Domain.DAILY,
        _NOW,
        _LINE,
        label="fetched",
        note="newest article 2026-12-11",
    )

    assert header == (
        "N AAPL  Apple Inc.  fetched 2026-12-12  age 4 h  newest article 2026-12-11"
    )


def test_a_note_that_does_not_fit_moves_to_a_line_and_is_not_cut() -> None:
    header = header_text(
        "N",
        "AAPL",
        "Apple Inc.",
        _STAMP,
        Domain.DAILY,
        _FIVE_DAYS_LATER,
        50,
        label="fetched",
        note="newest article 2026-12-11",
    )

    assert all(len(line) <= 50 for line in header.splitlines())
    assert "stale, age 5.0 d" in header
    assert "newest article 2026-12-11" in header


def test_the_cursor_marks_one_row_under_an_unmarked_heading() -> None:
    marked = with_cursor(("date  form", "2026-12-11  10-K", "2026-12-10  8-K"), 1)

    assert marked == (
        " " * CURSOR_WIDTH + "date  form",
        " " * CURSOR_WIDTH + "2026-12-11  10-K",
        "▸ 2026-12-10  8-K",
    )
    assert len("▸ ") == CURSOR_WIDTH


@pytest.mark.parametrize("row", [-1, 2, 99])
def test_a_cursor_outside_the_rows_marks_nothing(row: int) -> None:
    marked = with_cursor(("heading", "one", "two"), row)

    assert all(line.startswith(" " * CURSOR_WIDTH) for line in marked)


def test_wrapped_text_never_outgrows_its_width_and_keeps_paragraphs() -> None:
    lines = wrap_text("one two three four five\n\nsix", 10)

    assert lines == ("one two", "three four", "five", "", "six")


def test_a_word_longer_than_the_line_is_broken_so_a_url_never_overflows() -> None:
    url = "https://example.com/" + "a" * 50

    lines = wrap_text(url, 20)

    assert all(len(line) <= 20 for line in lines)
    assert "".join(lines) == url


def test_empty_text_wraps_to_nothing() -> None:
    assert wrap_text("", 20) == ("",)


def test_a_link_is_plain_text_after_a_lead_and_wrapped_to_the_line() -> None:
    url = "https://example.com/" + "a" * 50

    link = link_text(url, 30, "no link")

    lines = link.splitlines()
    assert lines[0].startswith("link  https://example.com/")
    assert all(len(line) <= 30 for line in lines)
    assert "".join(lines).removeprefix("link  ") == url


@pytest.mark.parametrize(
    ("share", "over"),
    [
        (None, False),
        (1.0, False),
        (1.001, True),
        (float("nan"), False),
        (float("inf"), False),
        (Decimal("1.5"), True),
        (Decimal("NaN"), False),
    ],
)
def test_only_a_finite_share_above_a_whole_is_over_it(
    share: Decimal | float | None, over: bool
) -> None:
    assert is_over_whole(share) is over


def test_shares_above_a_whole_are_marked_and_the_others_stay_aligned() -> None:
    shares = [1.2, 0.5, None]

    assert share_cells(shares) == ("120.0%*", "50.0% ", "- ")
    assert over_footnote(shares) == "* over 100% as stored"


def test_shares_within_a_whole_have_no_mark_and_no_footnote() -> None:
    assert share_cells([0.5, 0.25]) == ("50.0%", "25.0%")
    assert over_footnote([0.5, 0.25]) == ""


@pytest.mark.parametrize("url", [None, "", "   "])
def test_a_missing_link_is_the_sentence_given(url: str | None) -> None:
    assert link_text(url, 30, "no link here") == "no link here"


def test_a_link_loses_control_characters_and_is_cut_at_a_bound() -> None:
    hostile = link_text("http://x/\x1b[2J\x07" + "u" * 10_000, 60, "none")

    assert "\x1b" not in hostile
    assert "\x07" not in hostile
    assert len(hostile.replace("\n", "")) < 3_000
    assert hostile.endswith("…")
