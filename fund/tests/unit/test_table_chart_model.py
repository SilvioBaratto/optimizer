"""The pure rules of charting one column of a table: who may chart, and what is read.

``chart_blockers`` decides from a table's description and the filters in force alone,
so these tests need no widget, no database and no fake reader beyond the description
they build.
"""

from __future__ import annotations

import dataclasses
import datetime as dt
import subprocess
import sys
from decimal import Decimal

import pytest
from _table_fakes import make_table
from portopt_db.table_browser import (
    CHART_ROW_LIMIT,
    ColumnFilter,
    ColumnKind,
    FilterOp,
    SortDirection,
    TableDetail,
    TablePage,
)

from fund.tui._views.table_chart_model import (
    chart_blockers,
    chart_columns,
    chart_points,
    chart_request,
)

_INSTRUMENT = "9d1f3a54-2c1b-4f52-8e0e-5a3b1c0d4e11"
_ONE_INSTRUMENT = (ColumnFilter("instrument_id", FilterOp.EQUALS, _INSTRUMENT),)
_DAY = dt.date(2026, 12, 1)
_BIG_ESTIMATE = 5_000_000


def _table(
    name: str,
    columns: list[tuple[str, ColumnKind]],
    *,
    primary_key: tuple[str, ...],
    unique_keys: tuple[tuple[str, ...], ...] | None = None,
    date_column: str | None = "date",
    indexed: tuple[str, ...] = ("date",),
    nullable: tuple[str, ...] = (),
    hidden: tuple[str, ...] = (),
    estimated_rows: int | None = 10,
) -> TableDetail:
    detail = make_table(
        "public",
        name,
        columns,
        [],
        primary_key=primary_key,
        indexed=indexed,
        nullable=nullable,
        hidden=hidden,
        date_column=date_column,
        instrument_column="instrument_id",
        estimated_rows=estimated_rows,
    ).detail
    if unique_keys is None:
        return detail
    return dataclasses.replace(detail, unique_keys=unique_keys)


def _price_history(
    *,
    date_column: str | None = "date",
    indexed: tuple[str, ...] = ("date",),
    nullable: tuple[str, ...] = (),
    estimated_rows: int | None = 10,
) -> TableDetail:
    return _table(
        "price_history",
        [
            ("instrument_id", ColumnKind.UUID),
            ("date", ColumnKind.DATE),
            ("close", ColumnKind.NUMBER),
            ("volume", ColumnKind.NUMBER),
        ],
        primary_key=("instrument_id", "date"),
        date_column=date_column,
        indexed=indexed,
        nullable=nullable,
        estimated_rows=estimated_rows,
    )


def _financial_statements() -> TableDetail:
    return _table(
        "financial_statements",
        [
            ("id", ColumnKind.UUID),
            ("instrument_id", ColumnKind.UUID),
            ("statement_type", ColumnKind.TEXT),
            ("period_type", ColumnKind.TEXT),
            ("period_date", ColumnKind.DATE),
            ("line_item", ColumnKind.TEXT),
            ("value", ColumnKind.NUMBER),
        ],
        primary_key=("id",),
        unique_keys=(
            ("id",),
            (
                "instrument_id",
                "statement_type",
                "period_type",
                "period_date",
                "line_item",
            ),
        ),
        date_column="period_date",
        indexed=("period_date",),
    )


def _series_table(name: str, value: str) -> TableDetail:
    return _table(
        name,
        [
            ("id", ColumnKind.UUID),
            ("instrument_id", ColumnKind.UUID),
            ("date", ColumnKind.DATE),
            (value, ColumnKind.NUMBER),
        ],
        primary_key=("id",),
        unique_keys=(("id",), ("instrument_id", "date")),
    )


def test_price_history_charts_with_one_instrument_filter() -> None:
    detail = _price_history()

    assert chart_blockers(detail, _ONE_INSTRUMENT) == ()


def test_dividends_and_shares_outstanding_chart_with_one_instrument_filter() -> None:
    dividends = _series_table("dividends", "amount")
    shares = _series_table("shares_outstanding", "shares")

    assert chart_blockers(dividends, _ONE_INSTRUMENT) == ()
    assert chart_blockers(shares, _ONE_INSTRUMENT) == ()
    assert chart_blockers(dividends, ()) == ("filter instrument_id first",)


def test_financial_statements_needs_type_period_and_line_item() -> None:
    detail = _financial_statements()

    blockers = chart_blockers(detail, _ONE_INSTRUMENT)

    assert blockers == ("filter statement_type, period_type and line_item first",)
    assert "period_date" not in blockers[0]
    # The surrogate key identifies one row, not a series, so it is never suggested.
    assert "id" not in blockers[0].replace(",", "").split()


def test_financial_statements_chart_once_the_whole_series_is_named() -> None:
    detail = _financial_statements()
    filters = (
        *_ONE_INSTRUMENT,
        ColumnFilter("statement_type", FilterOp.EQUALS, "income_statement"),
        ColumnFilter("period_type", FilterOp.EQUALS, "annual"),
        ColumnFilter("line_item", FilterOp.EQUALS, "Net Income"),
    )

    assert chart_blockers(detail, filters) == ()


def test_the_message_names_what_is_still_missing_after_a_partial_filter() -> None:
    detail = _financial_statements()
    filters = (
        *_ONE_INSTRUMENT,
        ColumnFilter("statement_type", FilterOp.EQUALS, "income_statement"),
    )

    assert chart_blockers(detail, filters) == (
        "filter period_type and line_item first",
    )


def test_options_chain_needs_the_contract() -> None:
    detail = _table(
        "options_chain",
        [
            ("id", ColumnKind.UUID),
            ("contract_symbol", ColumnKind.TEXT),
            ("as_of", ColumnKind.DATE),
            ("last_price", ColumnKind.NUMBER),
        ],
        primary_key=("id",),
        unique_keys=(("id",), ("contract_symbol", "as_of")),
        date_column="as_of",
        indexed=("as_of",),
    )
    contract = (
        ColumnFilter("contract_symbol", FilterOp.EQUALS, "AAPL261218C00200000"),
    )

    assert chart_blockers(detail, _ONE_INSTRUMENT) == ("filter contract_symbol first",)
    assert chart_blockers(detail, contract) == ()


def test_a_table_without_a_date_column_cannot_chart() -> None:
    detail = _price_history(date_column=None)

    assert chart_blockers(detail, _ONE_INSTRUMENT) == (
        "this table has no date column, so it cannot be charted",
    )


def test_a_range_filter_on_the_instrument_does_not_count() -> None:
    detail = _price_history()
    ranged = (ColumnFilter("instrument_id", FilterOp.GREATER, _INSTRUMENT),)
    empty = (ColumnFilter("instrument_id", FilterOp.IS_NULL, None),)

    assert chart_blockers(detail, ranged) == ("filter instrument_id first",)
    assert chart_blockers(detail, empty) == ("filter instrument_id first",)


def test_a_nullable_date_column_cannot_chart() -> None:
    detail = _price_history(nullable=("date",))

    assert chart_blockers(detail, _ONE_INSTRUMENT) == (
        "the date column date can be empty, so the table cannot be charted",
    )


def test_an_unindexed_date_column_blocks_a_large_table_only() -> None:
    large = _price_history(indexed=(), estimated_rows=_BIG_ESTIMATE)
    small = _price_history(indexed=())

    assert chart_blockers(large, _ONE_INSTRUMENT) == (
        "the date column date is not indexed, so the table cannot be charted",
    )
    assert chart_blockers(small, _ONE_INSTRUMENT) == ()


def _without_numbers(*, nullable: tuple[str, ...] = ()) -> TableDetail:
    return _table(
        "news",
        [
            ("instrument_id", ColumnKind.UUID),
            ("date", ColumnKind.DATE),
            ("title", ColumnKind.TEXT),
        ],
        primary_key=("instrument_id", "date"),
        nullable=nullable,
    )


def test_a_table_with_nothing_numeric_to_chart_says_so() -> None:
    assert chart_blockers(_without_numbers(), _ONE_INSTRUMENT) == (
        "this table has no numeric column to chart",
    )


def test_every_problem_is_its_own_sentence() -> None:
    detail = _without_numbers(nullable=("date",))

    assert chart_blockers(detail, ()) == (
        "the date column date can be empty, so the table cannot be charted",
        "this table has no numeric column to chart",
        "filter instrument_id first",
    )


def test_the_numeric_columns_leave_out_the_date_the_keys_and_hidden_ones() -> None:
    detail = _table(
        "mixed",
        [
            ("id", ColumnKind.NUMBER),
            ("instrument_id", ColumnKind.UUID),
            ("date", ColumnKind.DATE),
            ("close", ColumnKind.NUMBER),
            ("secret", ColumnKind.NUMBER),
            ("note", ColumnKind.TEXT),
            ("volume", ColumnKind.NUMBER),
        ],
        primary_key=("id",),
        hidden=("secret",),
    )

    assert chart_columns(detail) == ("close", "volume")


def test_the_chart_reads_the_newest_rows_of_the_date_and_the_value() -> None:
    detail = _price_history()

    request = chart_request(detail, _ONE_INSTRUMENT, "close")

    assert request.table == detail.info.ref
    assert request.columns == ("date", "close")
    assert request.filters == _ONE_INSTRUMENT
    assert (request.sort, request.direction) == ("date", SortDirection.DESC)
    assert (request.after, request.limit) == (None, CHART_ROW_LIMIT)


def _page(*rows: tuple[object, object], cursor: bool = False) -> TablePage:
    return TablePage(
        columns=("date", "close"),
        rows=rows,
        next_cursor=(_DAY,) if cursor else None,
    )


def test_points_come_back_oldest_first_as_floats() -> None:
    page = _page(
        (dt.date(2026, 12, 3), Decimal("3.5")),
        (dt.date(2026, 12, 2), 2),
        (dt.date(2026, 12, 1), 1.25),
    )

    points = chart_points(page)

    assert points.dates == (
        dt.date(2026, 12, 1),
        dt.date(2026, 12, 2),
        dt.date(2026, 12, 3),
    )
    assert points.values == (1.25, 2.0, 3.5)
    assert all(type(value) is float for value in points.values)
    assert points.cut is False


def test_a_row_with_no_date_or_no_value_is_dropped() -> None:
    page = _page(
        (dt.date(2026, 12, 4), None),
        (None, 9.0),
        (dt.date(2026, 12, 2), 2.0),
    )

    points = chart_points(page)

    assert (points.dates, points.values) == ((dt.date(2026, 12, 2),), (2.0,))


def test_a_timestamp_is_charted_on_its_calendar_date() -> None:
    page = _page((dt.datetime(2026, 12, 2, 23, 59), 2.0))

    assert chart_points(page).dates == (dt.date(2026, 12, 2),)


@pytest.mark.parametrize(
    "value", ["12", True, float("nan"), float("inf"), Decimal("NaN"), b"1", [1]]
)
def test_a_value_that_is_not_a_finite_number_is_dropped(value: object) -> None:
    page = _page((dt.date(2026, 12, 2), value), (dt.date(2026, 12, 1), 1.0))

    assert chart_points(page).values == (1.0,)


@pytest.mark.parametrize("day", ["2026-12-02", 20261202, True, 1.5])
def test_a_date_that_is_not_a_date_is_dropped(day: object) -> None:
    page = _page((day, 2.0), (dt.date(2026, 12, 1), 1.0))

    assert chart_points(page).dates == (dt.date(2026, 12, 1),)


def test_a_full_page_says_the_chart_was_cut() -> None:
    page = _page((dt.date(2026, 12, 1), 1.0), cursor=True)

    assert chart_points(page).cut is True


def test_an_empty_page_has_no_points() -> None:
    points = chart_points(_page())

    assert (points.dates, points.values, points.cut) == ((), (), False)


def test_the_chart_model_imports_no_widget_database_or_agent_stack() -> None:
    banned = (
        "textual",
        "rich",
        "sqlalchemy",
        "fund.observe",
        "fund.readers",
        "deepagents",
        "langgraph",
        "optimizer",
        "skfolio",
    )
    code = (
        "import sys, fund.tui._views.table_chart_model; "
        f"leaked = [name for name in {banned!r} if name in sys.modules]; "
        "assert not leaked, f'leaked at import: {leaked}'; "
        "print('ok')"
    )
    result = subprocess.run(  # noqa: S603 — fixed argv, our own interpreter
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr
    assert "ok" in result.stdout
