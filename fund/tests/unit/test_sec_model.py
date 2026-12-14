"""The text of the SEC hub, built from a security summary without a terminal.

``build_sec_rows`` turns what is stored for one listing into one row for each screen
that exists, and ``build_sec_header`` spells the line above them. Both are pure, so what
each row says, when it carries the stale flag, what an empty or fund listing prints and
that database text reaches the screen as literal characters are decided here; the view
test only checks that the rows reach the screen and that a row can be chosen.
"""

from __future__ import annotations

import datetime as dt

import pytest
from _instrument_fakes import (
    make_empty_summary,
    make_statement_summary,
    make_summary,
)
from portopt_db.instrument_views import PeriodKind, StatementKind, StatementSummary

from fund.tui._views.sec_model import (
    LINE_WIDTH,
    ROW_KEYS,
    SecRow,
    build_sec_header,
    build_sec_rows,
    row_label,
    wrap_row,
)

_UTC = dt.timezone.utc
# Four hours after the stamps of ``make_summary``.
_NOW = dt.datetime(2026, 12, 12, 11, 0, tzinfo=_UTC)
_STAMP = dt.datetime(2026, 12, 12, 7, 0)


def _days_before_now(days: int) -> dt.datetime:
    return _NOW - dt.timedelta(days=days)


def _every_group() -> tuple[StatementSummary, ...]:
    """The groups a stock stores: three statements, each annual and quarterly, and the
    valuation panel."""
    statements = []
    for kind in (StatementKind.INCOME, StatementKind.BALANCE, StatementKind.CASH_FLOW):
        statements.append(make_statement_summary(kind=kind))
        statements.append(
            make_statement_summary(
                kind=kind,
                period_kind=PeriodKind.QUARTERLY,
                newest=dt.date(2026, 9, 30),
            )
        )
    statements.append(
        make_statement_summary(
            kind=StatementKind.VALUATION,
            period_kind=PeriodKind.POINT_IN_TIME,
            newest=dt.date(2026, 12, 12),
        )
    )
    return tuple(statements)


def _rows(summary=None, instrument_type="STOCK", now=_NOW) -> dict[str, SecRow]:
    rows = build_sec_rows(instrument_type, summary, now)
    return {row.key: row for row in rows}


# --- the rows of a stock -----------------------------------------------------------


def test_there_is_one_row_for_each_screen_in_the_order_of_the_registry() -> None:
    rows = build_sec_rows("STOCK", make_summary(), _NOW)

    assert ROW_KEYS == ("gp", "des", "fa", "anr")
    assert tuple(row.key for row in rows) == ROW_KEYS
    assert tuple(row.code for row in rows) == ("GP", "DES", "FA", "ANR")


def test_a_stock_with_everything_stored_reads_row_by_row() -> None:
    rows = _rows(make_summary(statements=_every_group()))

    assert rows["gp"].summary == "price chart"
    assert rows["des"].summary == "profile updated 2026-12-12"
    assert rows["fa"].summary == (
        "4 statements  annual to 2026-09-27  quarterly to 2026-09-30"
        "  valuation 2026-12-12"
    )
    assert rows["anr"].summary == (
        "30 analysts  last action 2026-12-11  targets updated 2026-12-12"
    )


def test_the_chart_row_reads_nothing_so_it_has_no_age_and_is_never_stale() -> None:
    long_after = _NOW + dt.timedelta(days=400)

    row = _rows(make_summary(), now=long_after)["gp"]

    assert (row.stale, row.age_text, row.text) == (False, "", "price chart")


def test_the_other_rows_show_the_age_of_what_they_hold() -> None:
    rows = _rows(make_summary())

    for key in ("des", "fa", "anr"):
        assert (rows[key].stale, rows[key].age_text) == (False, "4 h"), key
        assert rows[key].text.endswith("  age 4 h"), key


def test_one_statement_group_is_one_statement_in_the_singular() -> None:
    rows = _rows(make_summary(statements=(make_statement_summary(),)))

    assert rows["fa"].summary == "1 statement  annual to 2026-09-27"


def test_two_periods_of_one_statement_count_as_one_statement() -> None:
    rows = _rows(
        make_summary(
            statements=(
                make_statement_summary(),
                make_statement_summary(
                    period_kind=PeriodKind.QUARTERLY, newest=dt.date(2026, 9, 30)
                ),
            )
        )
    )

    assert rows["fa"].summary == (
        "1 statement  annual to 2026-09-27  quarterly to 2026-09-30"
    )


def test_a_group_that_is_not_stored_is_left_out_of_the_row() -> None:
    quarterly_only = make_statement_summary(
        period_kind=PeriodKind.QUARTERLY, newest=dt.date(2026, 9, 30)
    )
    valuation_only = make_statement_summary(
        kind=StatementKind.VALUATION,
        period_kind=PeriodKind.POINT_IN_TIME,
        newest=dt.date(2026, 12, 12),
    )

    assert _rows(make_summary(statements=(quarterly_only,)))["fa"].summary == (
        "1 statement  quarterly to 2026-09-30"
    )
    assert _rows(make_summary(statements=(valuation_only,)))["fa"].summary == (
        "1 statement  valuation 2026-12-12"
    )


def test_the_newest_period_of_each_kind_across_the_statements_is_shown() -> None:
    older = make_statement_summary(
        kind=StatementKind.BALANCE, newest=dt.date(2025, 9, 28)
    )
    newer = make_statement_summary(newest=dt.date(2026, 9, 27))

    rows = _rows(make_summary(statements=(older, newer)))

    assert rows["fa"].summary == "2 statements  annual to 2026-09-27"


# --- an analyst row with parts missing ---------------------------------------------


@pytest.mark.parametrize(
    ("count", "noun"), [(1, "1 analyst"), (0, "0 analysts"), (38, "38 analysts")]
)
def test_the_analyst_count_agrees_with_its_noun(count: int, noun: str) -> None:
    rows = _rows(make_summary(analyst_count=count))

    assert rows["anr"].summary.startswith(f"{noun}  last action")


def test_a_part_that_is_not_stored_is_a_dash() -> None:
    rows = _rows(
        make_summary(analyst_count=None, last_action=None, target_updated_at=None)
    )

    assert rows["anr"].summary == "- analysts  last action -  targets updated -"


def test_a_stock_without_any_analyst_data_says_so_and_carries_no_age() -> None:
    rows = _rows(
        make_summary(
            analyst_count=None,
            recommendations_updated_at=None,
            actions_total=0,
            last_action=None,
            target_updated_at=None,
        )
    )

    row = rows["anr"]
    assert row.summary == "no analyst data stored"
    assert (row.stale, row.age_text, row.text) == (
        False,
        "",
        "no analyst data stored",
    )


# --- a fund and an instrument with nothing stored ----------------------------------


@pytest.mark.parametrize("instrument_type", ["ETF", "etf"])
def test_a_fund_shows_its_statement_row_as_no_statements_fund(
    instrument_type: str,
) -> None:
    row = _rows(make_summary(statements=()), instrument_type)["fa"]

    assert row.summary == "no statements (fund)"
    assert (row.stale, row.age_text) == (False, "")


def test_a_stock_without_statements_says_none_are_stored() -> None:
    without = make_summary(statements=())

    assert _rows(without)["fa"].summary == "no statements stored"
    assert _rows(without, None)["fa"].summary == "no statements stored"


def test_a_fund_keeps_its_other_rows() -> None:
    rows = _rows(make_summary(statements=()), "ETF")

    assert rows["des"].summary == "profile updated 2026-12-12"
    assert rows["anr"].summary.startswith("30 analysts")


@pytest.mark.parametrize("summary", [None, make_empty_summary()])
def test_an_instrument_with_nothing_stored_still_shows_four_rows(summary) -> None:
    rows = build_sec_rows(None, summary, _NOW)

    assert [row.summary for row in rows] == [
        "price chart",
        "not stored",
        "no statements stored",
        "no analyst data stored",
    ]
    for row in rows:
        assert (row.stale, row.age_text) == (False, ""), row.key
        assert "stale" not in row.text
        assert "age" not in row.text


# --- freshness ---------------------------------------------------------------------


def test_a_profile_older_than_four_days_is_stale_with_its_age() -> None:
    summary = make_summary(profile_updated_at=_days_before_now(5))

    row = _rows(summary)["des"]

    assert (row.stale, row.age_text) == (True, "5.0 d")
    assert row.text == "profile updated 2026-12-07  stale, age 5.0 d"


def test_the_profile_is_still_current_at_four_days() -> None:
    row = _rows(make_summary(profile_updated_at=_days_before_now(4)))["des"]

    assert (row.stale, row.age_text) == (False, "4.0 d")


def test_statements_follow_the_weekly_rhythm() -> None:
    nine_days = (make_statement_summary(fetched_at=_days_before_now(9)),)
    eleven_days = (make_statement_summary(fetched_at=_days_before_now(11)),)

    assert _rows(make_summary(statements=nine_days))["fa"].stale is False
    stale = _rows(make_summary(statements=eleven_days))["fa"]
    assert (stale.stale, stale.age_text) == (True, "11.0 d")
    assert stale.text.endswith("  stale, age 11.0 d")


def test_the_newest_fetch_of_any_statement_group_sets_the_statement_age() -> None:
    old = make_statement_summary(fetched_at=_days_before_now(30))
    fresh = make_statement_summary(
        kind=StatementKind.BALANCE, fetched_at=_days_before_now(2)
    )

    row = _rows(make_summary(statements=(old, fresh)))["fa"]

    assert (row.stale, row.age_text) == (False, "2.0 d")


def test_statements_with_no_fetch_stamp_are_stale_with_an_unknown_age() -> None:
    unstamped = make_statement_summary(fetched_at=None)

    row = _rows(make_summary(statements=(unstamped,)))["fa"]

    assert (row.stale, row.age_text) == (True, "unknown")
    assert row.text.endswith("  stale, age unknown")


def test_the_analyst_row_ages_by_the_newer_of_ratings_and_targets() -> None:
    summary = make_summary(
        recommendations_updated_at=_days_before_now(10),
        target_updated_at=_days_before_now(1),
    )

    row = _rows(summary)["anr"]

    assert (row.stale, row.age_text) == (False, "1.0 d")


def test_the_analyst_row_is_stale_when_both_stamps_are_old() -> None:
    summary = make_summary(
        recommendations_updated_at=_days_before_now(9),
        target_updated_at=_days_before_now(6),
    )

    row = _rows(summary)["anr"]

    assert (row.stale, row.age_text) == (True, "6.0 d")


def test_ratings_alone_age_the_analyst_row() -> None:
    summary = make_summary(
        recommendations_updated_at=_days_before_now(6), target_updated_at=None
    )

    row = _rows(summary)["anr"]

    assert (row.stale, row.age_text) == (True, "6.0 d")
    assert row.summary.endswith("targets updated -")


def test_a_naive_stamp_and_an_aware_one_can_be_compared() -> None:
    summary = make_summary(
        recommendations_updated_at=_STAMP,
        target_updated_at=_days_before_now(3),
    )

    assert _rows(summary)["anr"].age_text == "4 h"


# --- the parts of a row -------------------------------------------------------------


def test_a_row_is_laid_out_in_parts_the_freshness_the_last() -> None:
    row = _rows(make_summary(statements=_every_group()))["fa"]

    assert row.parts == (
        "4 statements",
        "annual to 2026-09-27",
        "quarterly to 2026-09-30",
        "valuation 2026-12-12",
        "age 4 h",
    )
    assert row.text == "  ".join(row.parts)
    assert row.freshness_text == "age 4 h"


def test_a_row_without_an_age_has_no_freshness_part() -> None:
    row = _rows(make_summary())["gp"]

    assert row.parts == ("price chart",)
    assert row.freshness_text == ""


def test_a_stale_row_names_the_flag_in_its_freshness_part() -> None:
    row = _rows(make_summary(profile_updated_at=_days_before_now(5)))["des"]

    assert row.parts == ("profile updated 2026-12-07", "stale, age 5.0 d")
    assert row.freshness_text == "stale, age 5.0 d"


# --- wrapping a row -----------------------------------------------------------------


def test_a_row_that_fits_is_one_line() -> None:
    row = _rows(make_summary())["des"]

    assert wrap_row(row, 71) == ("profile updated 2026-12-12  age 4 h",)
    assert wrap_row(row, len(row.text)) == (row.text,)


def test_a_row_that_is_too_long_breaks_between_its_parts() -> None:
    row = _rows(make_summary(statements=_every_group()))["fa"]

    assert wrap_row(row, 71) == (
        "4 statements  annual to 2026-09-27  quarterly to 2026-09-30",
        "valuation 2026-12-12  age 4 h",
    )


def test_the_age_is_never_split_from_its_flag() -> None:
    summary = make_summary(profile_updated_at=_days_before_now(5))
    row = _rows(summary)["des"]

    lines = wrap_row(row, 30)

    assert lines == ("profile updated 2026-12-07", "stale, age 5.0 d")


@pytest.mark.parametrize("room", range(1, 90))
def test_no_line_outgrows_the_room_and_no_character_is_lost(room: int) -> None:
    row = _rows(make_summary(statements=_every_group()))["fa"]

    lines = wrap_row(row, room)

    assert all(len(line) <= max(room, 1) for line in lines)
    assert "".join("".join(lines).split()) == "".join(row.text.split())


@pytest.mark.parametrize("room", range(23, 90))
def test_a_part_that_fits_is_never_cut(room: int) -> None:
    row = _rows(make_summary(statements=_every_group()))["fa"]
    assert max(len(part) for part in row.parts) <= room

    lines = wrap_row(row, room)

    for part in row.parts:
        assert sum(part in line for line in lines) == 1, part


def test_a_row_is_never_wrapped_into_nothing() -> None:
    assert wrap_row(_rows(None)["gp"], 0) != ()
    assert wrap_row(_rows(None)["gp"], -5) != ()


# --- the label of a row -------------------------------------------------------------


def test_the_label_carries_a_marker_only_for_the_selected_row() -> None:
    row = _rows(make_summary())["des"]

    assert row_label(row, selected=True) == "▸ DES  "
    assert row_label(row, selected=False) == "  DES  "


def test_every_label_is_as_wide_so_the_summaries_line_up() -> None:
    widths = {
        len(row_label(row, selected))
        for row in build_sec_rows("STOCK", make_summary(), _NOW)
        for selected in (True, False)
    }

    assert len(widths) == 1


# --- the header ---------------------------------------------------------------------


def test_the_header_names_the_symbol_and_the_listing() -> None:
    assert build_sec_header("AAPL", "Apple Inc.") == "SEC AAPL  Apple Inc."


def test_a_listing_without_a_name_shows_a_dash() -> None:
    assert build_sec_header("AAPL", None) == "SEC AAPL  -"


def test_markup_in_a_name_stays_literal_and_an_escape_is_removed() -> None:
    header = build_sec_header("AAPL", "[red]Apple[/]\x1b[31m Inc")

    assert header == "SEC AAPL  [red]Apple[/][31m Inc"
    assert "\x1b" not in header


def test_a_name_with_line_breaks_stays_on_one_line() -> None:
    assert build_sec_header("AAPL", "Apple\nInc.\t(US)") == "SEC AAPL  Apple Inc. (US)"


def test_a_long_name_is_cut_to_the_line() -> None:
    header = build_sec_header("AAPL", "N" * 500)

    assert len(header) == LINE_WIDTH
    assert header.endswith("…")


def test_a_long_symbol_cannot_push_the_header_past_the_line() -> None:
    assert len(build_sec_header("S" * 500, "N" * 500)) <= LINE_WIDTH
