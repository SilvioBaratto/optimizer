"""The two dialogs of the TABLE grid, on their own, in a bare Textual app.

``FilterScreen`` collects one filter and ``ColumnChooserScreen`` the columns to show;
both only dismiss with what the user picked. The grid's use of them is tested with the
view in ``test_tui_table.py``.
"""

from __future__ import annotations

import time
from typing import Any

import pytest
from portopt_db.table_browser import ColumnFilter, FilterOp
from textual.app import App
from textual.pilot import Pilot
from textual.screen import ModalScreen
from textual.widgets import Button, Checkbox, Input, OptionList, Select, Static

from fund.tui._views.table_dialogs import ColumnChooserScreen, FilterScreen
from fund.tui._views.table_model import FilterOffer
from fund.tui._views.table_text import OP_WORDS

_SIZE = (120, 40)
_NARROW = (80, 24)
_WAIT_SECONDS = 10.0
_UNSET = object()
_NO_INDEX = (
    "name does not lead an index, so filtering on it would scan the whole table."
)
_OFFERS = {
    "id": FilterOffer((FilterOp.EQUALS, FilterOp.IS_NULL)),
    "day": FilterOffer(
        (FilterOp.EQUALS, FilterOp.LESS, FilterOp.GREATER_EQUAL, FilterOp.IS_NULL)
    ),
    "name": FilterOffer((), _NO_INDEX),
    "[red]x[/]": FilterOffer((FilterOp.EQUALS,)),
}
_COLUMN = "#table-filter-column"
_OPERATOR = "#table-filter-op"
_VALUE = "#table-filter-value"
_REASON = "#table-filter-reason"
_APPLY = "#table-filter-apply"
_CANCEL = "#table-filter-cancel"
_CHOOSER_ERROR = "#table-columns-error"
_CHOOSER_APPLY = "#table-columns-apply"
_CHOOSER_CANCEL = "#table-columns-cancel"
_CHOOSER_LIST = "#table-columns-list"


class _Host(App[None]):
    """Pushes one dialog at start and keeps what it was dismissed with."""

    def __init__(self, dialog: ModalScreen[Any]) -> None:
        super().__init__()
        self._dialog = dialog
        self.result: object = _UNSET

    def on_mount(self) -> None:
        self.push_screen(self._dialog, self._keep)

    def _keep(self, result: object) -> None:
        self.result = result


def _offer(column: str) -> FilterOffer:
    return _OFFERS[column]


def _filter_dialog(*columns: str) -> FilterScreen:
    return FilterScreen(columns or ("id", "day", "name"), _offer)


def _options(select: Select[Any]) -> list[str]:
    overlay = select.query_one(OptionList)
    return [
        str(overlay.get_option_at_index(i).prompt) for i in range(overlay.option_count)
    ]


def _words(*ops: FilterOp) -> list[str]:
    return [OP_WORDS[op] for op in ops]


async def _open(app: _Host, pilot: Pilot) -> None:
    await pilot.pause()
    await pilot.pause()


async def _click_button(app: _Host, pilot: Pilot, selector: str) -> None:
    """Click a button and wait out its press effect, which swallows a second click."""
    button = app.screen.query_one(selector, Button)
    await pilot.click(selector)
    end = time.monotonic() + _WAIT_SECONDS
    while button.has_class("-active") and time.monotonic() < end:
        await pilot.pause(0.02)
    await pilot.pause()


def _disabled(app: _Host, selector: str) -> bool:
    return app.screen.query_one(selector).disabled


async def _pick(app: _Host, pilot: Pilot, column: str) -> None:
    app.screen.query_one(_COLUMN, Select).value = column
    await pilot.pause()
    await pilot.pause()


# --- the filter dialog ------------------------------------------------------------


@pytest.mark.asyncio
async def test_the_filter_dialog_opens_on_the_first_column_and_its_operators() -> None:
    app = _Host(_filter_dialog())
    async with app.run_test(size=_SIZE) as pilot:
        await _open(app, pilot)

        column = app.screen.query_one(_COLUMN, Select)
        operator = app.screen.query_one(_OPERATOR, Select)
        assert column.value == "id"
        assert _options(column) == ["id", "day", "name"]
        assert _options(operator) == _words(FilterOp.EQUALS, FilterOp.IS_NULL)
        assert operator.value is FilterOp.EQUALS
        assert str(app.screen.query_one(_REASON, Static).render()) == ""
        assert _disabled(app, _APPLY) is False
        assert app.screen.query_one(_VALUE, Input).display is True
        assert app.focused is column


@pytest.mark.asyncio
async def test_picking_another_column_lists_only_its_operators() -> None:
    app = _Host(_filter_dialog())
    async with app.run_test(size=_SIZE) as pilot:
        await _open(app, pilot)

        await _pick(app, pilot, "day")

        operator = app.screen.query_one(_OPERATOR, Select)
        assert _options(operator) == _words(*_OFFERS["day"].ops)
        assert operator.value is FilterOp.EQUALS
        assert _disabled(app, _OPERATOR) is False
        assert _disabled(app, _APPLY) is False


@pytest.mark.asyncio
async def test_a_column_that_is_not_offered_says_why_and_cannot_be_applied() -> None:
    app = _Host(_filter_dialog())
    async with app.run_test(size=_SIZE) as pilot:
        await _open(app, pilot)

        await _pick(app, pilot, "name")

        assert str(app.screen.query_one(_REASON, Static).render()) == _NO_INDEX
        assert _disabled(app, _APPLY) is True
        assert _disabled(app, _OPERATOR) is True
        app.screen.query_one(_VALUE, Input).value = "x"
        await pilot.click(_APPLY)
        await pilot.pause()
        assert app.result is _UNSET

        await _pick(app, pilot, "id")
        assert str(app.screen.query_one(_REASON, Static).render()) == ""
        assert _disabled(app, _APPLY) is False
        assert _disabled(app, _OPERATOR) is False


@pytest.mark.asyncio
async def test_applying_returns_the_filter_with_the_value_as_typed() -> None:
    app = _Host(_filter_dialog())
    async with app.run_test(size=_SIZE) as pilot:
        await _open(app, pilot)
        await _pick(app, pilot, "day")
        app.screen.query_one(_OPERATOR, Select).value = FilterOp.GREATER_EQUAL
        app.screen.query_one(_VALUE, Input).value = " 2026-01-01 "
        await pilot.pause()

        await pilot.click(_APPLY)
        await pilot.pause()

        assert app.result == ColumnFilter("day", FilterOp.GREATER_EQUAL, " 2026-01-01 ")


@pytest.mark.asyncio
async def test_a_value_that_looks_like_sql_is_passed_on_as_text() -> None:
    sql = "'; DROP TABLE x; --"
    app = _Host(_filter_dialog())
    async with app.run_test(size=_SIZE) as pilot:
        await _open(app, pilot)
        app.screen.query_one(_VALUE, Input).value = sql

        await pilot.click(_APPLY)
        await pilot.pause()

        assert app.result == ColumnFilter("id", FilterOp.EQUALS, sql)


@pytest.mark.asyncio
async def test_is_empty_hides_the_value_and_returns_no_value() -> None:
    app = _Host(_filter_dialog())
    async with app.run_test(size=_SIZE) as pilot:
        await _open(app, pilot)
        value = app.screen.query_one(_VALUE, Input)
        value.value = "left over"

        app.screen.query_one(_OPERATOR, Select).value = FilterOp.IS_NULL
        await pilot.pause()
        assert value.display is False

        await pilot.click(_APPLY)
        await pilot.pause()
        assert app.result == ColumnFilter("id", FilterOp.IS_NULL, None)


@pytest.mark.asyncio
async def test_enter_in_the_value_field_applies() -> None:
    app = _Host(_filter_dialog())
    async with app.run_test(size=_SIZE) as pilot:
        await _open(app, pilot)
        app.screen.query_one(_VALUE, Input).focus()
        await pilot.press("7", "enter")
        await pilot.pause()

        assert app.result == ColumnFilter("id", FilterOp.EQUALS, "7")


@pytest.mark.asyncio
async def test_enter_in_the_value_field_of_a_column_that_is_off_does_nothing() -> None:
    app = _Host(_filter_dialog())
    async with app.run_test(size=_SIZE) as pilot:
        await _open(app, pilot)
        value = app.screen.query_one(_VALUE, Input)
        value.value = "7"
        await _pick(app, pilot, "name")

        await value.action_submit()
        await pilot.pause()

        assert app.result is _UNSET


@pytest.mark.asyncio
@pytest.mark.parametrize("how", ["button", "escape"])
async def test_cancelling_the_filter_dialog_returns_nothing(how: str) -> None:
    app = _Host(_filter_dialog())
    async with app.run_test(size=_SIZE) as pilot:
        await _open(app, pilot)

        if how == "button":
            await pilot.click(_CANCEL)
        else:
            await pilot.press("escape")
        await pilot.pause()

        assert app.result is None


@pytest.mark.asyncio
async def test_a_column_name_with_markup_is_drawn_literally() -> None:
    app = _Host(_filter_dialog("[red]x[/]", "id"))
    async with app.run_test(size=_SIZE) as pilot:
        await _open(app, pilot)

        assert _options(app.screen.query_one(_COLUMN, Select)) == ["[red]x[/]", "id"]


@pytest.mark.asyncio
async def test_a_filter_needs_a_column() -> None:
    with pytest.raises(ValueError, match="column"):
        FilterScreen((), _offer)


@pytest.mark.asyncio
async def test_the_filter_dialog_fits_80x24() -> None:
    app = _Host(_filter_dialog())
    async with app.run_test(size=_NARROW) as pilot:
        await _open(app, pilot)
        screen = app.screen.region

        def assert_in_view(*selectors: str) -> None:
            for selector in selectors:
                region = app.screen.query_one(selector).region
                assert region.width > 0, selector
                assert region.height > 0, selector
                assert screen.contains_region(region), selector

        assert_in_view(_COLUMN, _OPERATOR, _VALUE, _APPLY, _CANCEL)

        await _pick(app, pilot, "name")

        # The reason is a whole sentence, so it wraps rather than clips.
        assert_in_view(_COLUMN, _OPERATOR, _REASON, _APPLY, _CANCEL)
        assert app.screen.query_one(_REASON).region.height >= 2


# --- where the dialogs sit and whether their title shows ---------------------------

_DIALOG = ".table-dialog"
_TITLE = ".table-dialog-title"
# A margin of an odd number of cells cannot split evenly.
_CENTRE_TOLERANCE = 1


def _painted(app: _Host) -> list[str]:
    """The text the compositor paints, one string per terminal row."""
    return [strip.text for strip in app.screen._compositor.render_strips()]


@pytest.mark.asyncio
@pytest.mark.parametrize("size", [_SIZE, _NARROW], ids=["120x40", "80x24"])
@pytest.mark.parametrize(
    ("make_dialog", "title"),
    [
        pytest.param(_filter_dialog, "Filter rows", id="filter"),
        pytest.param(lambda: _chooser(), "Columns to show", id="columns"),
    ],
)
async def test_a_dialog_is_centred_and_its_title_is_painted(
    make_dialog: Any, title: str, size: tuple[int, int]
) -> None:
    app = _Host(make_dialog())
    async with app.run_test(size=size) as pilot:
        await _open(app, pilot)

        screen = app.screen.region
        dialog = app.screen.query_one(_DIALOG).region
        assert screen.contains_region(dialog)
        left, right = dialog.x - screen.x, screen.right - dialog.right
        above, below = dialog.y - screen.y, screen.bottom - dialog.bottom
        assert abs(left - right) <= _CENTRE_TOLERANCE, dialog
        assert abs(above - below) <= _CENTRE_TOLERANCE, dialog
        assert min(left, above) > 0, dialog

        # A title with no content row is laid out but never drawn.
        heading = app.screen.query_one(_TITLE)
        assert heading.region.height >= 1
        assert heading.content_size.height >= 1
        assert title in _painted(app)[heading.region.y]


# --- the column chooser ------------------------------------------------------------


def _chooser(names: tuple[str, ...] = ("id", "day", "price"), chosen=None):
    return ColumnChooserScreen(names, names if chosen is None else chosen)


def _boxes(app: _Host) -> list[Checkbox]:
    return list(app.screen.query(Checkbox))


@pytest.mark.asyncio
async def test_the_column_chooser_checks_the_chosen_columns_in_table_order() -> None:
    app = _Host(_chooser(chosen=("price", "id")))
    async with app.run_test(size=_SIZE) as pilot:
        await _open(app, pilot)

        assert [box.label.plain for box in _boxes(app)] == ["id", "day", "price"]
        assert [box.value for box in _boxes(app)] == [True, False, True]


@pytest.mark.asyncio
async def test_applying_the_chooser_returns_the_checked_columns_in_table_order() -> (
    None
):
    app = _Host(_chooser(("id", "day", "price", "rank")))
    async with app.run_test(size=_SIZE) as pilot:
        await _open(app, pilot)
        await pilot.click("#table-column-1")
        _boxes(app)[3].value = False
        await pilot.pause()

        await pilot.click(_CHOOSER_APPLY)
        await pilot.pause()

        assert app.result == ("id", "price")


@pytest.mark.asyncio
async def test_the_chooser_keeps_at_least_one_column() -> None:
    app = _Host(_chooser(("id", "day")))
    async with app.run_test(size=_SIZE) as pilot:
        await _open(app, pilot)
        for box in _boxes(app):
            box.value = False
        await pilot.pause()

        await _click_button(app, pilot, _CHOOSER_APPLY)

        assert app.result is _UNSET
        message = str(app.screen.query_one(_CHOOSER_ERROR, Static).render())
        assert "at least one column" in message

        _boxes(app)[1].value = True
        await pilot.pause()
        assert str(app.screen.query_one(_CHOOSER_ERROR, Static).render()) == ""
        await _click_button(app, pilot, _CHOOSER_APPLY)
        assert app.result == ("day",)


@pytest.mark.asyncio
@pytest.mark.parametrize("how", ["button", "escape"])
async def test_cancelling_the_chooser_returns_nothing(how: str) -> None:
    app = _Host(_chooser())
    async with app.run_test(size=_SIZE) as pilot:
        await _open(app, pilot)
        await pilot.click("#table-column-0")

        if how == "button":
            await pilot.click(_CHOOSER_CANCEL)
        else:
            await pilot.press("escape")
        await pilot.pause()

        assert app.result is None


@pytest.mark.asyncio
async def test_a_chooser_label_with_markup_is_drawn_literally() -> None:
    app = _Host(_chooser(("[red]x[/]", "id")))
    async with app.run_test(size=_SIZE) as pilot:
        await _open(app, pilot)

        assert [box.label.plain for box in _boxes(app)] == ["[red]x[/]", "id"]


@pytest.mark.asyncio
async def test_the_chooser_needs_a_column() -> None:
    with pytest.raises(ValueError, match="column"):
        ColumnChooserScreen((), ())


@pytest.mark.asyncio
async def test_many_columns_scroll_and_the_buttons_stay_in_view_at_80x24() -> None:
    names = tuple(f"column_{number}" for number in range(40))
    app = _Host(ColumnChooserScreen(names, names))
    async with app.run_test(size=_NARROW) as pilot:
        await _open(app, pilot)

        screen = app.screen.region
        for selector in (
            _CHOOSER_LIST,
            _CHOOSER_ERROR,
            _CHOOSER_APPLY,
            _CHOOSER_CANCEL,
        ):
            region = app.screen.query_one(selector).region
            assert region.height > 0, selector
            assert screen.contains_region(region), selector
        scroller = app.screen.query_one(_CHOOSER_LIST)
        assert scroller.max_scroll_y > 0
        # A box below the fold is reachable by scrolling, and counts when applied.
        scroller.scroll_end(animate=False)
        await pilot.pause()
        await pilot.click(_CHOOSER_APPLY)
        await pilot.pause()
        assert app.result == names
