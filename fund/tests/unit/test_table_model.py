"""Tests for ``GridState``, the pure state of the TABLE function's grid screen.

The state is built from a ``TableDetail`` alone, so these tests need no widget, no
database and no fake reader beyond the table description they build.
"""

from __future__ import annotations

import subprocess
import sys
from collections.abc import Callable

import pytest
from _table_fakes import make_table
from portopt_db.table_browser import (
    ColumnFilter,
    ColumnKind,
    FilterOp,
    SortDirection,
    TableDetail,
    TablePage,
    TableRef,
)

from fund.tui._views.table_model import GridState

_BIG_ESTIMATE = 5_000_000
_FILTERS = (ColumnFilter("price", FilterOp.GREATER, "10"),)


def _detail(
    *,
    date_column: str | None = "day",
    indexed: tuple[str, ...] = ("day",),
    nullable: tuple[str, ...] = ("rank",),
    estimated_rows: int | None = 10,
) -> TableDetail:
    return make_table(
        "public",
        "quotes",
        [
            ("id", ColumnKind.NUMBER),
            ("day", ColumnKind.DATE),
            ("price", ColumnKind.NUMBER),
            ("rank", ColumnKind.NUMBER),
            ("note", ColumnKind.TEXT),
            ("payload", ColumnKind.JSON),
            ("blob", ColumnKind.BINARY),
            ("shape", ColumnKind.OTHER),
        ],
        [],
        primary_key=("id",),
        indexed=indexed,
        nullable=nullable,
        hidden=("note", "payload", "blob"),
        date_column=date_column,
        estimated_rows=estimated_rows,
    ).detail


def _page(next_cursor: tuple[object, ...] | None) -> TablePage:
    return TablePage(columns=("id",), rows=((1,),), next_cursor=next_cursor)


def test_default_columns_exclude_hidden_ones() -> None:
    state = GridState(_detail())

    assert state.chosen == ("id", "day", "price", "rank", "shape")
    assert state.visible_columns() == ("id", "day", "price", "rank", "shape")
    assert state.show_hidden is False


def test_show_hidden_adds_them_and_resets_on_a_new_state() -> None:
    detail = _detail()
    state = GridState(detail)

    state.show_hidden = True

    assert state.visible_columns() == tuple(c.name for c in detail.columns)
    assert GridState(detail).show_hidden is False


def test_a_hidden_column_is_never_selected_while_show_hidden_is_off() -> None:
    state = GridState(_detail())

    # A chooser that lets one slip into ``chosen`` must not make the value be read.
    state.chosen = ("id", "payload")

    assert state.visible_columns() == ("id",)
    state.show_hidden = True
    assert state.visible_columns() == ("id", "note", "payload", "blob")


def test_display_columns_keep_hidden_ones_in_the_header_in_table_order() -> None:
    state = GridState(_detail())
    state.chosen = ("id", "price")

    assert state.display_columns() == ("id", "price", "note", "payload", "blob")
    assert state.is_masked("payload") is True
    assert state.is_masked("price") is False

    state.show_hidden = True
    assert state.is_masked("payload") is False


def test_default_order_is_the_indexed_date_descending() -> None:
    state = GridState(_detail())

    assert state.sort == "day"
    assert state.direction is SortDirection.DESC
    assert state.is_default_order is True
    assert state.order_label() == "sorted by day ↓"


@pytest.mark.parametrize(
    "detail",
    [
        _detail(date_column=None),
        _detail(indexed=()),
        _detail(date_column="rank", indexed=("rank",)),
        _detail(date_column="gone"),
    ],
    ids=["no date column", "date not indexed", "date nullable", "unknown date column"],
)
def test_default_order_falls_back_to_the_primary_key(detail: TableDetail) -> None:
    state = GridState(detail)

    assert state.sort is None
    assert state.direction is SortDirection.ASC
    assert state.is_default_order is True
    assert state.order_label() == "key order"


def test_toggle_sort_cycles_and_resets_paging() -> None:
    state = GridState(_detail())
    state.advance(_page((1,)))
    assert state.page_number == 2

    state.toggle_sort("price")
    assert (state.sort, state.direction) == ("price", SortDirection.ASC)
    assert state.is_default_order is False
    assert state.cursors == [None]
    assert state.order_label() == "sorted by price ↑"

    state.advance(_page((2,)))
    state.toggle_sort("price")
    assert (state.sort, state.direction) == ("price", SortDirection.DESC)
    assert state.cursors == [None]

    state.toggle_sort("price")
    assert (state.sort, state.direction) == ("day", SortDirection.DESC)
    assert state.is_default_order is True


def test_the_sort_column_alone_carries_an_arrow_in_its_header() -> None:
    state = GridState(_detail())

    assert state.header_label("day") == "day ↓"
    assert state.header_label("price") == "price"

    state.toggle_sort("price")
    assert state.header_label("price") == "price ↑"
    assert state.header_label("day") == "day"


def test_toggle_sort_on_the_default_column_alternates_with_the_default() -> None:
    state = GridState(_detail())

    state.toggle_sort("day")
    assert (state.sort, state.direction) == ("day", SortDirection.ASC)
    assert state.is_default_order is False

    state.toggle_sort("day")
    assert (state.sort, state.direction) == ("day", SortDirection.DESC)
    assert state.is_default_order is True


def test_toggle_sort_returns_to_key_order_when_there_is_no_date() -> None:
    state = GridState(_detail(date_column=None))

    for expected in (SortDirection.ASC, SortDirection.DESC):
        state.toggle_sort("id")
        assert (state.sort, state.direction) == ("id", expected)
        assert state.is_default_order is False
    state.toggle_sort("id")

    assert (state.sort, state.direction) == (None, SortDirection.ASC)
    assert state.is_default_order is True


def test_falling_back_to_key_order_becomes_the_new_default() -> None:
    state = GridState(_detail())
    state.advance(_page((1,)))

    state.fall_back_to_key_order()

    assert state.sort is None
    assert state.is_default_order is True
    assert state.cursors == [None]
    for _step in range(3):
        state.toggle_sort("price")
    assert state.sort is None


def test_can_sort_refuses_an_unindexed_column_of_a_large_table_with_a_reason() -> None:
    large = GridState(_detail(estimated_rows=_BIG_ESTIMATE))

    allowed, reason = large.can_sort("price")

    assert allowed is False
    assert "price" in reason
    assert "index" in reason
    assert large.can_sort("day") == (True, "")
    assert large.can_sort("id") == (True, "")
    assert GridState(_detail()).can_sort("price") == (True, "")


def test_can_sort_refuses_a_nullable_column() -> None:
    state = GridState(_detail())

    allowed, reason = state.can_sort("rank")

    assert allowed is False
    assert "rank" in reason
    assert "empty" in reason


@pytest.mark.parametrize("column", ["payload", "blob", "shape"])
def test_can_sort_refuses_a_column_that_has_no_order(column: str) -> None:
    allowed, reason = GridState(_detail()).can_sort(column)

    assert allowed is False
    assert column in reason


def test_can_sort_refuses_a_column_the_table_does_not_have() -> None:
    allowed, reason = GridState(_detail()).can_sort("nope")

    assert allowed is False
    assert "nope" in reason


def test_advance_and_back_walk_the_cursor_stack() -> None:
    state = GridState(_detail())
    assert state.cursors == [None]
    assert state.page_number == 1

    state.advance(_page((10,)))
    state.advance(_page((20,)))

    assert state.cursors == [None, (10,), (20,)]
    assert state.page_number == 3
    assert state.request().after == (20,)

    assert state.back() is True
    assert state.cursors == [None, (10,)]
    assert state.page_number == 2
    assert state.request().after == (10,)


def test_a_page_with_no_next_cursor_does_not_advance() -> None:
    state = GridState(_detail())

    state.advance(_page(None))

    assert state.cursors == [None]


def test_the_first_page_is_told_apart_from_the_pages_after_it() -> None:
    state = GridState(_detail())
    assert state.on_first_page is True

    state.advance(_page((1,)))
    assert state.on_first_page is False

    state.back()
    assert state.on_first_page is True


def test_back_on_the_first_page_is_a_no_op() -> None:
    state = GridState(_detail())

    assert state.back() is False
    assert state.cursors == [None]
    assert state.page_number == 1


def test_request_carries_filters_sort_and_cursor() -> None:
    state = GridState(_detail())
    state.filters = _FILTERS
    state.toggle_sort("price")
    state.advance(_page((7, 3)))

    request = state.request()

    assert request.table == TableRef("public", "quotes")
    assert request.columns == ("id", "day", "price", "rank", "shape")
    assert request.filters == _FILTERS
    assert request.sort == "price"
    assert request.direction is SortDirection.ASC
    assert request.after == (7, 3)
    assert request.limit == 50


def test_the_first_request_of_a_new_state_is_the_default_order_from_the_top() -> None:
    request = GridState(_detail()).request()

    assert (request.sort, request.direction) == ("day", SortDirection.DESC)
    assert request.after is None
    assert request.filters == ()


def _show_hidden(state: GridState) -> None:
    state.show_hidden = True


def _filter(state: GridState) -> None:
    state.filters = _FILTERS


def _choose(state: GridState) -> None:
    state.chosen = ("id",)


def _sort(state: GridState) -> None:
    state.toggle_sort("price")


def _fall_back(state: GridState) -> None:
    state.fall_back_to_key_order()


@pytest.mark.parametrize(
    "change",
    [_show_hidden, _filter, _choose, _sort, _fall_back],
    ids=["show hidden", "filters", "columns", "sort", "fall back"],
)
def test_any_change_to_what_is_shown_resets_paging(
    change: Callable[[GridState], None],
) -> None:
    state = GridState(_detail())
    state.advance(_page((1,)))
    state.advance(_page((2,)))

    change(state)

    assert state.cursors == [None]
    assert state.page_number == 1


def test_a_copy_does_not_share_its_cursors_with_the_original() -> None:
    state = GridState(_detail())
    state.advance(_page((1,)))

    twin = state.copy()
    twin.advance(_page((2,)))
    twin.toggle_sort("price")

    assert state.cursors == [None, (1,)]
    assert state.sort == "day"
    assert twin.sort == "price"
    assert twin.detail is state.detail


def test_the_model_and_the_text_helpers_import_no_widget_database_or_agent_stack() -> (
    None
):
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
        "import sys, fund.tui._views.table_model, fund.tui._views.table_text; "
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
