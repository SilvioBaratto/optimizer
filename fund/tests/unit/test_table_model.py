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
    operators_for,
)

from fund.tui._views.table_model import FilterOffer, GridState
from fund.tui._views.table_text import filter_text, one_line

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


def test_the_columns_a_user_may_choose_leave_out_the_hidden_ones() -> None:
    state = GridState(_detail())
    state.chosen = ("id",)

    # Show hidden governs those, so the chooser neither lists nor returns them.
    assert state.choosable_columns() == ("id", "day", "price", "rank", "shape")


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


# --- filters ------------------------------------------------------------------------

_DAY_FILTER = ColumnFilter("day", FilterOp.GREATER_EQUAL, "2026-01-01")
_SYMBOL_FILTER = ColumnFilter("symbol", FilterOp.EQUALS, "ABC.L")


def _filterable(*, estimated_rows: int | None = 10) -> TableDetail:
    """A table with a leading-index text and date column, plain ones and hidden ones."""
    return make_table(
        "public",
        "listings",
        [
            ("id", ColumnKind.NUMBER),
            ("symbol", ColumnKind.TEXT),
            ("day", ColumnKind.DATE),
            ("name", ColumnKind.TEXT),
            ("price", ColumnKind.NUMBER),
            ("note", ColumnKind.TEXT),
            ("payload", ColumnKind.JSON),
            ("shape", ColumnKind.OTHER),
        ],
        [],
        primary_key=("id",),
        indexed=("symbol", "day", "note", "payload"),
        hidden=("note", "payload"),
        estimated_rows=estimated_rows,
    ).detail


def test_filter_offer_on_a_large_table_is_equality_and_range_on_leading_index_columns() -> (  # noqa: E501
    None
):
    state = GridState(_filterable(estimated_rows=_BIG_ESTIMATE))

    symbol = state.filter_offer("symbol")
    day = state.filter_offer("day")
    key = state.filter_offer("id")

    assert symbol == FilterOffer((FilterOp.EQUALS, FilterOp.IS_NULL), None)
    assert day.ops == operators_for(ColumnKind.DATE, large=True)
    assert key.ops == operators_for(ColumnKind.NUMBER, large=True)
    assert FilterOp.CONTAINS not in symbol.ops
    assert FilterOp.PREFIX not in symbol.ops
    assert {symbol.reason, day.reason, key.reason} == {None}


@pytest.mark.parametrize(
    ("column", "fragment"),
    [
        ("name", "index"),
        ("price", "index"),
        ("note", "hidden"),
        ("payload", "hidden"),
        ("shape", "cannot be filtered"),
        ("nope", "not a column"),
    ],
    ids=[
        "unindexed text",
        "unindexed number",
        "hidden",
        "hidden json",
        "other",
        "unknown",
    ],
)
def test_filter_offer_names_the_reason_for_an_off_column(
    column: str, fragment: str
) -> None:
    # ``note`` and ``payload`` lead an index, so only their being hidden keeps them off.
    state = GridState(_filterable(estimated_rows=_BIG_ESTIMATE))

    offer = state.filter_offer(column)

    assert offer.ops == ()
    assert offer.reason is not None
    assert column in offer.reason
    assert fragment in offer.reason


def test_a_small_table_offers_every_column() -> None:
    state = GridState(_filterable())

    for column in ("id", "symbol", "day", "name", "price"):
        kind = state.column(column).kind
        offer = state.filter_offer(column)
        assert offer == FilterOffer(operators_for(kind, large=False), None), column
    assert FilterOp.CONTAINS in state.filter_offer("name").ops
    # What no operator suits, or the table hides, is still not offered.
    for column in ("note", "payload", "shape"):
        assert state.filter_offer(column).ops == (), column
        assert state.filter_offer(column).reason is not None, column


def test_adding_a_filter_resets_paging() -> None:
    state = GridState(_filterable())
    state.advance(_page((1,)))
    state.advance(_page((2,)))

    state.add_filter(_DAY_FILTER)

    assert state.filters == (_DAY_FILTER,)
    assert state.cursors == [None]
    assert state.request().filters == (_DAY_FILTER,)


def test_removing_a_filter_restores_the_request() -> None:
    state = GridState(_filterable())
    unfiltered = state.request()
    state.add_filter(_DAY_FILTER)
    state.add_filter(_SYMBOL_FILTER)
    state.advance(_page((1,)))

    state.remove_filter(0)

    assert state.filters == (_SYMBOL_FILTER,)
    assert state.cursors == [None]
    state.remove_filter(0)
    assert state.request() == unfiltered


def test_removing_a_filter_that_is_not_there_is_an_error() -> None:
    state = GridState(_filterable())
    state.add_filter(_DAY_FILTER)

    with pytest.raises(IndexError):
        state.remove_filter(1)

    assert state.filters == (_DAY_FILTER,)


def test_replacing_a_filter_swaps_the_one_on_the_same_column_and_operator() -> None:
    state = GridState(_filterable())
    state.add_filter(_DAY_FILTER)
    state.add_filter(ColumnFilter("symbol", FilterOp.EQUALS, "OLD"))
    state.add_filter(ColumnFilter("symbol", FilterOp.IS_NULL, None))
    state.advance(_page((1,)))

    state.replace_filter(_SYMBOL_FILTER)

    assert state.filters == (
        _DAY_FILTER,
        ColumnFilter("symbol", FilterOp.IS_NULL, None),
        _SYMBOL_FILTER,
    )
    assert state.cursors == [None]


def test_filters_belong_to_the_state_and_a_new_state_has_none() -> None:
    detail = _filterable()
    state = GridState(detail)
    state.add_filter(_DAY_FILTER)

    assert GridState(detail).filters == ()
    twin = state.copy()
    twin.add_filter(_SYMBOL_FILTER)
    assert state.filters == (_DAY_FILTER,)


@pytest.mark.parametrize("column", ["note", "payload"])
def test_can_sort_refuses_a_column_hidden_by_default_whatever_its_index(
    column: str,
) -> None:
    state = GridState(_filterable(estimated_rows=_BIG_ESTIMATE))
    state.show_hidden = True

    allowed, reason = state.can_sort(column)

    assert allowed is False
    assert column in reason
    assert "hidden" in reason


@pytest.mark.parametrize(
    ("condition", "text"),
    [
        (ColumnFilter("price", FilterOp.GREATER, "10"), "price > 10"),
        (ColumnFilter("price", FilterOp.LESS_EQUAL, "1.5"), "price ≤ 1.5"),
        (ColumnFilter("symbol", FilterOp.EQUALS, "ABC.L"), "symbol = ABC.L"),
        (ColumnFilter("name", FilterOp.PREFIX, "Ap"), "name starts with Ap"),
        (ColumnFilter("name", FilterOp.CONTAINS, "pl"), "name contains pl"),
        (ColumnFilter("rank", FilterOp.IS_NULL, None), "rank is empty"),
        (ColumnFilter("name", FilterOp.EQUALS, ""), 'name = ""'),
        (ColumnFilter("name", FilterOp.EQUALS, "a\nb\x1b[2J"), "name = a b[2J"),
    ],
)
def test_a_filter_reads_as_one_short_line(condition: ColumnFilter, text: str) -> None:
    assert filter_text(condition) == text


def test_a_filter_can_spell_another_value_than_its_own() -> None:
    by_id = ColumnFilter("instrument_id", FilterOp.EQUALS, "aaaaaaaa-0000-0000-0000-0a")
    is_empty = ColumnFilter("rank", FilterOp.IS_NULL, None)

    assert filter_text(by_id, "ABC") == "instrument_id = ABC"
    assert filter_text(by_id, "A\nB") == "instrument_id = A B"
    # A filter with no value has nothing to replace.
    assert filter_text(is_empty, "ABC") == "rank is empty"


def test_text_from_the_catalog_is_made_to_fit_one_row() -> None:
    assert one_line("a\nb\tc\x1b[2J") == "a b c[2J"


def test_a_long_filter_value_is_cut_in_its_line() -> None:
    line = filter_text(ColumnFilter("name", FilterOp.EQUALS, "x" * 500))

    assert line.startswith("name = xxx")
    assert line.endswith("…")
    assert len(line) < 60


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
