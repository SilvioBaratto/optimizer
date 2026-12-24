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
    make_stored_summary,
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
from fund.tui.workspace.registry import FUNCTIONS

_UTC = dt.timezone.utc
_COLUMNS = 80
# Four hours after the stamps of ``make_summary``.
_NOW = dt.datetime(2026, 12, 12, 11, 0, tzinfo=_UTC)
_STAMP = dt.datetime(2026, 12, 12, 7, 0)
_FUND_STAMPS = ("holdings_updated_at", "mix_updated_at")
_FUND_STORES = {
    "instrument_type": "ETF",
    "holdings_count": 10,
    **dict.fromkeys(_FUND_STAMPS, _STAMP),
}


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


def _rows(summary=None, now=_NOW) -> dict[str, SecRow]:
    rows = build_sec_rows(summary, now)
    return {row.key: row for row in rows}


# --- the rows of a stock -----------------------------------------------------------


def test_there_is_one_row_for_each_screen_in_the_order_of_the_registry() -> None:
    rows = build_sec_rows(make_summary(**_FUND_STORES), _NOW)

    assert ROW_KEYS == (
        "gp",
        "des",
        "fa",
        "anr",
        "hds",
        "ins",
        "omon",
        "fil",
        "n",
        "evt",
        "hold",
        "mix",
    )
    assert tuple(row.key for row in rows) == ROW_KEYS
    assert tuple(row.code for row in rows) == (
        "GP",
        "DES",
        "FA",
        "ANR",
        "HDS",
        "INS",
        "OMON",
        "FIL",
        "N",
        "EVT",
        "HOLD",
        "MIX",
    )


# --- the rows of a fund ------------------------------------------------------------


def test_a_fund_has_hold_and_mix_rows() -> None:
    rows = _rows(make_summary(**_FUND_STORES))

    assert rows["hold"].text == "10 holdings  updated 2026-12-12  age 4 h"
    assert rows["mix"].text == "updated 2026-12-12  age 4 h"


@pytest.mark.parametrize("instrument_type", ["STOCK", None])
def test_a_share_has_neither(instrument_type: str | None) -> None:
    summary = make_stored_summary(instrument_type=instrument_type)

    rows = build_sec_rows(summary, _NOW)

    assert tuple(row.key for row in rows) == ROW_KEYS[:-2]


def test_a_fund_without_a_profile_is_a_fund_in_every_row() -> None:
    summary = make_summary(
        statements=(), profile_updated_at=None, instrument_type="ETF"
    )

    rows = _rows(summary)

    assert tuple(rows) == ROW_KEYS
    assert rows["fa"].summary == "no statements (fund)"


def test_a_fund_with_nothing_stored_for_a_screen_says_so() -> None:
    rows = _rows(make_summary(instrument_type="ETF"))

    for key in ("hold", "mix"):
        row = rows[key]
        assert (row.text, row.stale, row.age_text) == ("none stored", False, ""), key


def test_the_fund_rows_follow_the_weekly_rhythm() -> None:
    nine_days = dict.fromkeys(_FUND_STAMPS, _days_before_now(9))
    eleven_days = dict.fromkeys(_FUND_STAMPS, _days_before_now(11))

    fresh = _rows(make_summary(**{**_FUND_STORES, **nine_days}))
    old = _rows(make_summary(**{**_FUND_STORES, **eleven_days}))

    for key in ("hold", "mix"):
        assert fresh[key].stale is False, key
        assert old[key].text.endswith("  stale, age 11.0 d"), key


def test_one_holding_is_singular() -> None:
    summary = make_summary(**{**_FUND_STORES, "holdings_count": 1})

    assert _rows(summary)["hold"].summary == "1 holding  updated 2026-12-12"


def test_every_row_key_is_a_function_of_the_registry() -> None:
    assert set(ROW_KEYS) <= {function.key for function in FUNCTIONS}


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
    assert row.summary == "none stored"
    assert (row.stale, row.age_text, row.text) == (False, "", "none stored")


# --- a fund and an instrument with nothing stored ----------------------------------


@pytest.mark.parametrize("instrument_type", ["ETF", "etf"])
def test_a_fund_shows_its_statement_row_as_no_statements_fund(
    instrument_type: str,
) -> None:
    summary = make_summary(statements=(), instrument_type=instrument_type)

    row = _rows(summary)["fa"]

    assert row.summary == "no statements (fund)"
    assert (row.stale, row.age_text) == (False, "")


def test_a_stock_without_statements_says_none_are_stored() -> None:
    for instrument_type in ("STOCK", None):
        without = make_summary(statements=(), instrument_type=instrument_type)

        assert _rows(without)["fa"].summary == "none stored", instrument_type


def test_a_fund_keeps_its_other_rows() -> None:
    rows = _rows(make_summary(statements=(), instrument_type="ETF"))

    assert rows["des"].summary == "profile updated 2026-12-12"
    assert rows["anr"].summary.startswith("30 analysts")


@pytest.mark.parametrize("summary", [None, make_empty_summary()])
def test_an_instrument_with_nothing_stored_still_shows_every_row(summary) -> None:
    rows = build_sec_rows(summary, _NOW)

    assert [row.summary for row in rows] == ["price chart"] + ["none stored"] * 9
    for row in rows:
        assert (row.stale, row.age_text) == (False, ""), row.key
        assert "stale" not in row.text
        assert "age" not in row.text


# --- the rows of the stored-data screens -------------------------------------------

_STORED_CODES = {
    "hds": "HDS",
    "ins": "INS",
    "omon": "OMON",
    "fil": "FIL",
    "n": "N",
    "evt": "EVT",
}


def test_a_stock_with_every_stored_domain_reads_row_by_row() -> None:
    rows = _rows(make_stored_summary())

    assert rows["hds"].summary == "updated 2026-12-12"
    assert rows["ins"].summary == "187 transactions  updated 2026-12-12"
    assert rows["omon"].summary == "24 expiries  snapshot 2026-12-12"
    assert rows["fil"].summary == "310 filings  newest 2026-12-09"
    assert rows["n"].summary == "262 articles  fetched 2026-12-12  newest 2026-12-11"
    assert rows["evt"].summary == "93 dividends  next earnings 2027-01-28"


def test_the_stored_data_rows_open_the_function_of_their_own_code() -> None:
    rows = _rows(make_stored_summary())

    assert {key: rows[key].code for key in _STORED_CODES} == _STORED_CODES


def test_the_rows_that_age_by_a_stamp_show_that_stamps_age() -> None:
    rows = _rows(make_stored_summary())

    for key in ("hds", "ins", "n", "evt"):
        assert (rows[key].stale, rows[key].age_text) == (False, "4 h"), key
    # The options table stores a date, so the snapshot counts from the start of its day.
    assert (rows["omon"].stale, rows["omon"].age_text) == (False, "11 h")


def test_the_news_age_sits_beside_the_fetch_and_the_newest_article_follows() -> None:
    row = _rows(make_stored_summary())["n"]

    assert row.parts == (
        "262 articles",
        "fetched 2026-12-12",
        "age 4 h",
        "newest 2026-12-11",
    )
    assert row.text == "262 articles  fetched 2026-12-12  age 4 h  newest 2026-12-11"


@pytest.mark.parametrize(
    ("key", "stamp_field"),
    [
        ("hds", "holders_updated_at"),
        ("ins", "insiders_updated_at"),
        ("n", "news_fetched_at"),
        ("evt", "events_updated_at"),
    ],
)
def test_a_daily_row_is_stale_after_four_days_and_not_at_four(
    key: str, stamp_field: str
) -> None:
    at_four = _rows(make_stored_summary(**{stamp_field: _days_before_now(4)}))[key]
    at_five = _rows(make_stored_summary(**{stamp_field: _days_before_now(5)}))[key]

    assert (at_four.stale, at_four.age_text) == (False, "4.0 d")
    assert (at_five.stale, at_five.age_text) == (True, "5.0 d")
    assert "  stale, age 5.0 d" in at_five.text
    assert "stale" not in at_four.text


def test_the_options_snapshot_follows_the_weekly_rhythm() -> None:
    nine_days = dt.date(2026, 12, 3)
    thirteen_days = dt.date(2026, 11, 29)

    fresh = _rows(make_stored_summary(options_as_of=nine_days))["omon"]
    stale = _rows(make_stored_summary(options_as_of=thirteen_days))["omon"]

    assert fresh.stale is False
    assert stale.stale is True
    assert stale.text.endswith("  stale, age 13.5 d")


def test_the_news_flag_is_judged_on_the_fetch_not_on_the_newest_article() -> None:
    quiet_stock_fetched_today = make_stored_summary(news_newest=_days_before_now(40))
    stalled_fetch_on_a_busy_stock = make_stored_summary(
        news_fetched_at=_days_before_now(6), news_newest=_NOW
    )

    quiet = _rows(quiet_stock_fetched_today)["n"]
    stalled = _rows(stalled_fetch_on_a_busy_stock)["n"]

    assert (quiet.stale, quiet.age_text) == (False, "4 h")
    assert quiet.summary.endswith("newest 2026-11-02")
    assert (stalled.stale, stalled.age_text) == (True, "6.0 d")
    assert "stale, age 6.0 d  newest 2026-12-12" in stalled.text


def test_the_newest_article_is_dated_by_its_utc_day() -> None:
    late = dt.datetime(2026, 12, 11, 23, 30, tzinfo=dt.timezone(dt.timedelta(hours=-5)))

    row = _rows(make_stored_summary(news_newest=late))["n"]

    assert row.summary.endswith("newest 2026-12-12")


def test_the_filings_row_has_no_age_because_the_summary_has_no_fetch_stamp() -> None:
    long_after = _NOW + dt.timedelta(days=400)

    row = _rows(make_stored_summary(), now=long_after)["fil"]

    assert (row.stale, row.age_text, row.freshness_text) == (False, "", "")
    assert row.text == "310 filings  newest 2026-12-09"


@pytest.mark.parametrize(
    ("fields", "key", "text"),
    [
        ({"insider_transactions": 1}, "ins", "1 transaction  updated 2026-12-12"),
        ({"options_expiries": 1}, "omon", "1 expiry  snapshot 2026-12-12"),
        ({"filings_total": 1}, "fil", "1 filing  newest 2026-12-09"),
        ({"news_total": 1}, "n", "1 article  fetched 2026-12-12  newest 2026-12-11"),
        ({"dividends_total": 1}, "evt", "1 dividend  next earnings 2027-01-28"),
        ({"dividends_total": 0}, "evt", "0 dividends  next earnings 2027-01-28"),
    ],
)
def test_a_count_agrees_with_its_noun(
    fields: dict[str, int], key: str, text: str
) -> None:
    assert _rows(make_stored_summary(**fields))[key].summary == text


def test_a_count_is_printed_whole_with_its_thousands_separator() -> None:
    summary = make_stored_summary(filings_total=3104, news_total=12_345)

    rows = _rows(summary)

    assert rows["fil"].summary.startswith("3,104 filings")
    assert rows["n"].summary.startswith("12,345 articles")


def test_a_date_that_is_not_stored_is_a_dash() -> None:
    rows = _rows(
        make_stored_summary(next_earnings=None, news_newest=None, filings_newest=None)
    )

    assert rows["evt"].summary == "93 dividends  next earnings -"
    assert rows["n"].summary.endswith("  newest -")
    assert rows["fil"].summary == "310 filings  newest -"


def test_a_domain_with_a_stamp_but_no_count_still_has_a_row() -> None:
    rows = _rows(
        make_stored_summary(
            insider_transactions=0,
            options_expiries=0,
            news_total=0,
            news_newest=None,
            dividends_total=0,
            next_earnings=None,
        )
    )

    assert rows["ins"].summary == "0 transactions  updated 2026-12-12"
    assert rows["omon"].summary == "0 expiries  snapshot 2026-12-12"
    assert rows["n"].summary == "0 articles  fetched 2026-12-12  newest -"
    assert rows["evt"].summary == "0 dividends  next earnings -"


@pytest.mark.parametrize(
    ("fields", "key"),
    [
        ({"holders_updated_at": None}, "hds"),
        ({"insiders_updated_at": None, "insider_transactions": 0}, "ins"),
        ({"options_as_of": None, "options_expiries": 0}, "omon"),
        ({"filings_total": 0, "filings_newest": None}, "fil"),
        (
            {"news_total": 0, "news_fetched_at": None, "news_newest": None},
            "n",
        ),
        (
            {
                "events_updated_at": None,
                "dividends_total": 0,
                "next_earnings": None,
            },
            "evt",
        ),
    ],
)
def test_a_domain_with_nothing_stored_says_so_and_carries_no_age(
    fields: dict[str, object], key: str
) -> None:
    row = _rows(make_stored_summary(**fields))[key]

    assert row.summary == "none stored"
    assert (row.stale, row.age_text, row.text) == (False, "", "none stored")


def test_one_empty_domain_leaves_the_other_rows_as_they_were() -> None:
    rows = _rows(make_stored_summary(holders_updated_at=None))

    assert rows["hds"].summary == "none stored"
    assert rows["ins"].summary == "187 transactions  updated 2026-12-12"
    assert rows["des"].summary == "profile updated 2026-12-12"


def test_a_fund_shows_the_stored_data_rows_and_no_statements_fund() -> None:
    summary = make_stored_summary(statements=(), instrument_type="ETF")

    rows = _rows(summary)

    assert rows["fa"].summary == "no statements (fund)"
    assert rows["hds"].summary == "updated 2026-12-12"
    assert rows["omon"].summary == "24 expiries  snapshot 2026-12-12"


def _every_row_stale() -> tuple[SecRow, ...]:
    long_ago = _days_before_now(11)
    summary = make_stored_summary(
        statements=_every_group(),
        holders_updated_at=long_ago,
        insiders_updated_at=long_ago,
        insider_transactions=12_345,
        options_as_of=dt.date(2026, 11, 1),
        filings_total=3104,
        news_fetched_at=long_ago,
        news_total=12_345,
        news_newest=_NOW,
        events_updated_at=long_ago,
        instrument_type="ETF",
        holdings_count=12_345,
        holdings_updated_at=long_ago,
        mix_updated_at=long_ago,
    )
    return build_sec_rows(summary, _NOW)


@pytest.mark.parametrize("room", [30, 60])
def test_a_stale_row_breaks_between_its_parts_inside_the_room(room: int) -> None:
    for row in _every_row_stale():
        lines = wrap_row(row, room)

        assert all(len(line) <= room for line in lines), row.key
        assert "".join("".join(lines).split()) == "".join(row.text.split()), row.key


def test_the_label_and_text_of_every_row_fit_80_columns() -> None:
    for row in _every_row_stale():
        label = row_label(row, selected=True)
        for line in wrap_row(row, _COLUMNS - len(label)):
            assert len(label) + len(line) <= _COLUMNS, row.key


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

    assert row_label(row, selected=True) == "▸ DES   "
    assert row_label(row, selected=False) == "  DES   "


def test_every_label_is_as_wide_so_the_summaries_line_up() -> None:
    widths = {
        len(row_label(row, selected))
        for row in build_sec_rows(make_stored_summary(), _NOW)
        for selected in (True, False)
    }

    assert len(widths) == 1


def test_the_longest_code_keeps_the_gap_to_its_text_the_others_share() -> None:
    rows = _rows(make_stored_summary())

    assert row_label(rows["omon"], selected=False) == "  OMON  "
    assert row_label(rows["n"], selected=False) == "  N     "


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
