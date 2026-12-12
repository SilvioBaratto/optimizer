"""Tests for the pure helpers that turn a table's instrument ids into tickers.

They need no widget and no database: a page and the labels read for it are plain
values.
"""

from __future__ import annotations

import subprocess
import sys
import uuid

import pytest
from _table_fakes import make_table
from portopt_db.table_browser import (
    PAGE_SIZE,
    ColumnKind,
    InstrumentLabel,
    TableDetail,
    TablePage,
)

from fund.tui._views.table_instruments import (
    SHORT_ID_CHARS,
    InstrumentLabels,
    as_instrument_id,
    instrument_ids,
)

_FIRST = uuid.UUID("aaaaaaaa-0000-0000-0000-00000000000a")
_SECOND = uuid.UUID("bbbbbbbb-0000-0000-0000-00000000000b")
_THIRD = uuid.UUID("cccccccc-0000-0000-0000-00000000000c")


def _detail(*, instrument_column: str | None = "instrument_id") -> TableDetail:
    return make_table(
        "public",
        "bars",
        [
            ("id", ColumnKind.NUMBER),
            ("instrument_id", ColumnKind.UUID),
            ("close", ColumnKind.NUMBER),
        ],
        [],
        primary_key=("id",),
        instrument_column=instrument_column,
    ).detail


def _page(
    *ids: object, columns: tuple[str, ...] = ("id", "instrument_id")
) -> TablePage:
    rows = tuple((number, value) for number, value in enumerate(ids, start=1))
    return TablePage(columns=columns, rows=rows, next_cursor=None)


def test_the_ids_of_a_page_are_distinct_and_in_order_of_appearance() -> None:
    page = _page(_SECOND, _FIRST, _SECOND, None, _THIRD, _FIRST)

    assert instrument_ids(_detail(), page) == (_SECOND, _FIRST, _THIRD)


def test_an_id_spelled_as_text_counts_as_that_id() -> None:
    page = _page(str(_FIRST), _FIRST, "not an id", 7)

    assert instrument_ids(_detail(), page) == (_FIRST,)


def test_a_table_without_an_instrument_column_has_no_ids() -> None:
    page = _page(_FIRST, _SECOND)

    assert instrument_ids(_detail(instrument_column=None), page) == ()


def test_a_page_that_left_the_instrument_column_out_has_no_ids() -> None:
    page = _page(1, 2, columns=("id", "close"))

    assert instrument_ids(_detail(), page) == ()


def test_a_page_has_at_most_one_pages_worth_of_ids() -> None:
    many = [uuid.UUID(int=number) for number in range(1, PAGE_SIZE + 6)]

    ids = instrument_ids(_detail(), _page(*many))

    assert ids == tuple(many[:PAGE_SIZE])


@pytest.mark.parametrize("value", [None, 7, 1.5, True, "", "abc", b"bytes", object()])
def test_a_value_that_is_not_an_id_is_not_read_as_one(value: object) -> None:
    assert as_instrument_id(value) is None


def test_an_id_is_read_from_a_uuid_or_its_text() -> None:
    assert as_instrument_id(_FIRST) == _FIRST
    assert as_instrument_id(str(_FIRST)) == _FIRST
    assert as_instrument_id(str(_FIRST).upper()) == _FIRST


def test_a_cell_shows_the_ticker_or_the_start_of_the_id() -> None:
    labels = InstrumentLabels({_FIRST: InstrumentLabel("ABC", "ABC.L")})

    assert labels.cell_text(_FIRST) == "ABC"
    assert labels.cell_text(str(_FIRST)) == "ABC"
    assert labels.cell_text(_SECOND) == str(_SECOND)[:SHORT_ID_CHARS]
    assert len(labels.cell_text(_SECOND) or "") == SHORT_ID_CHARS


def test_a_cell_that_is_not_an_id_is_left_to_the_ordinary_cell() -> None:
    labels = InstrumentLabels({_FIRST: InstrumentLabel("ABC", None)})

    assert labels.cell_text(None) is None
    assert labels.cell_text("not an id") is None


def test_the_symbol_to_follow_is_the_yahoo_symbol_else_the_ticker() -> None:
    labels = InstrumentLabels(
        {
            _FIRST: InstrumentLabel("ABC", "ABC.L"),
            _SECOND: InstrumentLabel("XYZ", None),
        }
    )

    assert labels.symbol(_FIRST) == "ABC.L"
    assert labels.symbol(_SECOND) == "XYZ"
    assert labels.symbol(_THIRD) is None
    assert labels.symbol(None) is None


def test_an_empty_yahoo_symbol_falls_back_to_the_ticker() -> None:
    labels = InstrumentLabels({_FIRST: InstrumentLabel("ABC", "")})

    assert labels.symbol(_FIRST) == "ABC"


def test_the_helpers_import_no_widget_database_or_agent_stack() -> None:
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
        "import sys, fund.tui._views.table_instruments; "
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
