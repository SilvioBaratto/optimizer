"""Tests for ``FakeTableReader``, the in-memory reader the cockpit tests build on.

A fake that pages wrongly would make every view test that uses it pass for the wrong
reason, so its paging, filtering, refusals and call log are pinned here.
"""

from __future__ import annotations

import dataclasses
import datetime as dt

import pytest
from _table_fakes import FakeTable, FakeTableReader, make_table
from portopt_db.table_browser import (
    ColumnFilter,
    ColumnKind,
    FilterOp,
    PageRequest,
    Refusal,
    SortDirection,
    TableBrowserReader,
    TablePage,
    TableRef,
    UnknownColumnError,
    UnknownTableError,
)

_MAX_PAGES = 20


def _composite_table() -> FakeTable:
    rows = [
        ("b", 2, "x"),
        ("a", 2, "y"),
        ("a", 1, "z"),
        ("c", 1, "w"),
        ("b", 1, "v"),
        ("c", 2, "u"),
        ("a", 3, "t"),
    ]
    return make_table(
        "langgraph",
        "store",
        [
            ("prefix", ColumnKind.TEXT),
            ("key", ColumnKind.NUMBER),
            ("note", ColumnKind.TEXT),
        ],
        rows,
        primary_key=("prefix", "key"),
    )


def _scores_table() -> FakeTable:
    rows = [(1, 5), (2, 7), (3, 5), (4, 7), (5, 5), (6, 9), (7, 7)]
    return make_table(
        "public",
        "scores",
        [("id", ColumnKind.NUMBER), ("score", ColumnKind.NUMBER)],
        rows,
        primary_key=("id",),
        indexed=("score",),
    )


def _walk(reader: FakeTableReader, table: FakeTable, request: PageRequest) -> list:
    rows: list = []
    after = None
    for _ in range(_MAX_PAGES):
        page = reader.read_page(table.detail, dataclasses.replace(request, after=after))
        rows.extend(page.rows)
        if page.next_cursor is None:
            return rows
        after = page.next_cursor
    raise AssertionError("the cursor never ran out")


def test_the_fake_satisfies_the_reader_port() -> None:
    assert isinstance(FakeTableReader(), TableBrowserReader)


def test_a_composite_key_pages_without_a_skip_or_a_repeat() -> None:
    table = _composite_table()
    reader = FakeTableReader([table])
    request = PageRequest(
        table=table.detail.info.ref, columns=("prefix", "key", "note"), limit=3
    )

    walked = _walk(reader, table, request)

    assert walked == sorted(table.rows, key=lambda row: (row[0], row[1]))


def test_a_full_page_carries_the_cursor_of_its_last_row() -> None:
    table = _composite_table()
    request = PageRequest(table=table.detail.info.ref, columns=("note",), limit=3)

    page = FakeTableReader([table]).read_page(table.detail, request)

    assert page.rows == (("z",), ("y",), ("t",))
    assert page.next_cursor == ("a", 3)


def test_tied_sort_values_page_in_both_directions_without_a_skip_or_a_repeat() -> None:
    table = _scores_table()
    reader = FakeTableReader([table])
    for direction in SortDirection:
        request = PageRequest(
            table=table.detail.info.ref,
            columns=("id", "score"),
            sort="score",
            direction=direction,
            limit=2,
        )

        walked = _walk(reader, table, request)

        expected = sorted(
            table.rows,
            key=lambda row: (row[1], row[0]),
            reverse=direction is SortDirection.DESC,
        )
        assert walked == expected


def test_filters_combine_with_and_and_text_matching_ignores_case() -> None:
    table = _composite_table()
    request = PageRequest(
        table=table.detail.info.ref,
        columns=("prefix", "key"),
        filters=(
            ColumnFilter("prefix", FilterOp.PREFIX, "A"),
            ColumnFilter("key", FilterOp.GREATER, "1"),
        ),
    )

    page = FakeTableReader([table]).read_page(table.detail, request)

    assert page.rows == (("a", 2), ("a", 3))


def test_a_value_that_does_not_fit_its_column_is_refused_not_raised() -> None:
    table = _composite_table()
    request = PageRequest(
        table=table.detail.info.ref,
        columns=("key",),
        filters=(ColumnFilter("key", FilterOp.EQUALS, "abc"),),
    )

    page = FakeTableReader([table]).read_page(table.detail, request)

    assert page.refusal is Refusal.BAD_VALUE
    assert page.rows == ()


def test_a_nullable_sort_column_is_refused() -> None:
    table = make_table(
        "public",
        "notes",
        [("id", ColumnKind.NUMBER), ("rank", ColumnKind.NUMBER)],
        [(1, 3)],
        primary_key=("id",),
        nullable=("rank",),
    )
    request = PageRequest(table=table.detail.info.ref, columns=("id",), sort="rank")

    page = FakeTableReader([table]).read_page(table.detail, request)

    assert page.refusal is Refusal.NOT_SORTABLE


def test_a_table_that_is_not_browsable_is_refused() -> None:
    table = make_table(
        "public",
        "keyless",
        [("id", ColumnKind.NUMBER)],
        [(1,)],
        primary_key=(),
        browsable=False,
        reason="it has no primary key",
    )
    request = PageRequest(table=table.detail.info.ref, columns=("id",))

    page = FakeTableReader([table]).read_page(table.detail, request)

    assert page.refusal is Refusal.NOT_BROWSABLE


def test_a_configured_refusal_is_served_for_every_page() -> None:
    table = _composite_table()
    reader = FakeTableReader([table], refusal=(Refusal.WOULD_SCAN, "Too big."))
    request = PageRequest(table=table.detail.info.ref, columns=("key",))

    page = reader.read_page(table.detail, request)

    assert page == TablePage(
        columns=("key",),
        rows=(),
        next_cursor=None,
        refusal=Refusal.WOULD_SCAN,
        detail="Too big.",
    )


def test_a_configured_error_is_raised_after_the_call_is_logged() -> None:
    table = _composite_table()
    reader = FakeTableReader([table], error=ConnectionError("down"))

    with pytest.raises(ConnectionError):
        reader.list_tables()

    assert reader.calls == [("list_tables", ())]


def test_an_unknown_table_or_column_is_a_caller_error() -> None:
    table = _composite_table()
    reader = FakeTableReader([table])

    with pytest.raises(UnknownTableError):
        reader.describe_table(TableRef("public", "missing"))
    with pytest.raises(UnknownColumnError):
        reader.read_page(
            table.detail, PageRequest(table=table.detail.info.ref, columns=("nope",))
        )


def test_a_cursor_of_the_wrong_length_is_a_caller_error() -> None:
    table = _composite_table()
    request = PageRequest(table=table.detail.info.ref, columns=("key",), after=("a",))

    with pytest.raises(ValueError, match="cursor"):
        FakeTableReader([table]).read_page(table.detail, request)


def test_the_latest_value_skips_empty_cells_and_hidden_columns() -> None:
    table = make_table(
        "public",
        "events",
        [
            ("id", ColumnKind.NUMBER),
            ("day", ColumnKind.DATE),
            ("secret", ColumnKind.DATE),
        ],
        [
            (1, dt.date(2026, 12, 1), None),
            (2, None, None),
            (3, dt.date(2026, 12, 4), None),
        ],
        primary_key=("id",),
        nullable=("day", "secret"),
        hidden=("secret",),
    )
    reader = FakeTableReader([table])

    assert reader.latest_value(table.detail, "day") == dt.date(2026, 12, 4)
    assert reader.latest_value(table.detail, "secret") is None
    assert reader.latest_value(table.detail, "id") is None
