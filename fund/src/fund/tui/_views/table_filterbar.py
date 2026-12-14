"""The filter row of the TABLE grid: columns, filters and the link to an instrument.

:class:`FilterBar` sits under the grid's toolbar. It has the ``Columns`` and ``Filter``
buttons, which open the two dialogs, a ``This instrument`` button that follows the
workspace's linked ticker, and one chip per filter in force, each of which removes its
filter. It never reads or changes a table: what the user asks for goes up to the grid as
a message, and the grid tries it on a copy of its state before it keeps it.

At module scope this imports Textual, the pure table modules and the dialogs, so
``import fund.tui.app`` stays light.
"""

from __future__ import annotations

from collections.abc import Callable
from operator import methodcaller
from typing import Any

from portopt_db.table_browser import ColumnFilter
from textual.app import ComposeResult
from textual.containers import Horizontal, Vertical
from textual.content import Content
from textual.message import Message
from textual.widget import Widget
from textual.widgets import Button

from fund.tui._views.table_dialogs import ColumnChooserScreen, FilterScreen
from fund.tui._views.table_instruments import InstrumentLabels
from fund.tui._views.table_model import GridState
from fund.tui._views.table_text import filter_text
from fund.tui._views.table_widgets import toolbar_button

__all__ = ["FilterBar", "FilterChips", "StateEdit"]

# A change to the grid's state, applied to a copy of it that is kept only once the page
# it asks for has been read.
StateEdit = Callable[[GridState], object]

_ACTIONS_ID = "table-filter-actions"
_COLUMNS_ID = "table-columns"
_FILTER_ID = "table-filter"
_INSTRUMENT_ID = "table-this-instrument"
_CHIPS_ID = "table-filter-chips"
_CHIP_CLASS = "table-filter-chip"
# Filters sit three to a line, so that a handful of them still fit an 80-column screen.
_CHIPS_PER_ROW = 3
_REMOVE_TIP = "Remove this filter"


class _Chip(Button):
    """A filter in force, drawn as a button that removes it."""

    def __init__(
        self, index: int, condition: ColumnFilter, shown_value: str | None
    ) -> None:
        # ``Content`` keeps a value such as ``[red]x[/]`` from being read as markup.
        super().__init__(
            Content(f"✕ {filter_text(condition, shown_value)}"),
            id=f"table-filter-remove-{index}",
            classes=_CHIP_CLASS,
            compact=True,
            tooltip=_REMOVE_TIP,
        )
        self.can_focus = False
        self.index = index
        self.condition = condition


class FilterChips(Widget):
    """The filters in force, three to a line, one removable chip each."""

    DEFAULT_CSS = f"""
    FilterChips {{
        layout: grid; grid-size: {_CHIPS_PER_ROW}; grid-columns: 1fr; grid-rows: 1;
        grid-gutter: 0 1; height: auto;
    }}
    FilterChips Button {{ width: 1fr; min-width: 0; }}
    """

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self._filters: tuple[ColumnFilter, ...] = ()
        self._shown: tuple[str | None, ...] = ()

    def show(
        self, filters: tuple[ColumnFilter, ...], shown: tuple[str | None, ...]
    ) -> None:
        """Draw one chip per filter, unless they are the chips already drawn.

        Args:
            filters: The filters in force, in order.
            shown: For each filter the text to show in place of its value, such as a
                ticker for an instrument id, or ``None`` to show the value itself.
        """
        if (filters, shown) == (self._filters, self._shown):
            return
        self._filters, self._shown = filters, shown
        self.refresh(recompose=True)

    def compose(self) -> ComposeResult:
        """Yield a chip for each filter."""
        pairs = zip(self._filters, self._shown, strict=True)
        for index, (condition, shown) in enumerate(pairs):
            yield _Chip(index, condition, shown)


def _remove(index: int, condition: ColumnFilter) -> StateEdit:
    def edit(state: GridState) -> None:
        # A chip drawn before the filters changed must not remove another filter.
        if state.filters[index : index + 1] == (condition,):
            state.remove_filter(index)

    return edit


def _choose(names: tuple[str, ...]) -> StateEdit:
    def edit(state: GridState) -> None:
        state.chosen = names

    return edit


class FilterBar(Vertical):
    """The buttons that change what a table's page holds, and the filters in force.

    The grid hands it the state it shows after each page, and the workspace's linked
    ticker whenever that changes. ``This instrument`` is shown only for a table with an
    instrument column and works only while a ticker is linked.
    """

    DEFAULT_CSS = f"""
    FilterBar {{ height: auto; }}
    FilterBar #{_ACTIONS_ID} {{ height: 1; }}
    FilterBar #{_ACTIONS_ID} Button {{ width: auto; min-width: 0; margin-right: 1; }}
    """

    class Edited(Message):
        """The user asked to change the grid's state.

        Attributes:
            edit: The change, to be tried on a copy of the state.
        """

        def __init__(self, edit: StateEdit) -> None:
            super().__init__()
            self.edit = edit

    class InstrumentRequested(Message):
        """The user pressed ``This instrument``.

        Attributes:
            symbol: The linked ticker, whose instrument the grid is to filter by.
        """

        def __init__(self, symbol: str) -> None:
            super().__init__()
            self.symbol = symbol

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self._state: GridState | None = None
        self._symbol: str | None = None
        self._columns = toolbar_button("Columns", _COLUMNS_ID)
        self._filter = toolbar_button("Filter", _FILTER_ID)
        self._instrument = toolbar_button("This instrument", _INSTRUMENT_ID)
        self._chips = FilterChips(id=_CHIPS_ID)
        self._sync_buttons()

    def compose(self) -> ComposeResult:
        """Yield the three buttons, then the filters in force."""
        with Horizontal(id=_ACTIONS_ID):
            yield self._columns
            yield self._filter
            yield self._instrument
        yield self._chips

    def sync(
        self, state: GridState | None, labels: InstrumentLabels | None = None
    ) -> None:
        """Show what the grid shows now.

        Args:
            state: The state of the table on screen, or ``None`` while no table is
                described; the buttons are off and no filter is drawn then.
            labels: The tickers read for the page, which a filter by instrument shows
                in place of the id; ``None`` for none.
        """
        self._state = state
        if state is None:
            self._chips.show((), ())
        else:
            known = labels or InstrumentLabels()
            column = state.detail.instrument_column
            shown = tuple(known.filter_value(f, column) for f in state.filters)
            self._chips.show(state.filters, shown)
        self._sync_buttons()

    def set_symbol(self, symbol: str | None) -> None:
        """Record the ticker the workspace is linked to, which ``This instrument`` uses.

        Args:
            symbol: The instrument's Yahoo symbol, or ``None`` for none.
        """
        self._symbol = symbol
        self._sync_buttons()

    def open_filter(self) -> None:
        """Open the filter dialog; the filter picked goes up as an edit."""
        state = self._state
        columns = () if state is None else state.choosable_columns()
        if state is None or not columns:
            return
        self.app.push_screen(
            FilterScreen(columns, state.filter_offer), self._filter_chosen
        )

    def open_columns(self) -> None:
        """Open the column chooser; the columns picked go up as an edit."""
        state = self._state
        columns = () if state is None else state.choosable_columns()
        if state is None or not columns:
            return
        self.app.push_screen(
            ColumnChooserScreen(columns, state.chosen), self._columns_chosen
        )

    def on_button_pressed(self, event: Button.Pressed) -> None:
        """Remove the filter of a chip, or run the button that was pressed."""
        button = event.button
        if isinstance(button, _Chip):
            event.stop()
            self.post_message(self.Edited(_remove(button.index, button.condition)))
            return
        actions = {
            _COLUMNS_ID: self.open_columns,
            _FILTER_ID: self.open_filter,
            _INSTRUMENT_ID: self._request_instrument,
        }
        action = actions.get(button.id or "")
        if action is not None:
            event.stop()
            action()

    def _request_instrument(self) -> None:
        if self._symbol is not None:
            self.post_message(self.InstrumentRequested(self._symbol))

    def _filter_chosen(self, condition: ColumnFilter | None) -> None:
        if condition is not None:
            self.post_message(self.Edited(methodcaller("add_filter", condition)))

    def _columns_chosen(self, names: tuple[str, ...] | None) -> None:
        if names is not None:
            self.post_message(self.Edited(_choose(names)))

    def _sync_buttons(self) -> None:
        state = self._state
        self._columns.disabled = state is None
        self._filter.disabled = state is None or not state.choosable_columns()
        self._instrument.display = (
            state is not None and state.detail.instrument_column is not None
        )
        self._instrument.disabled = self._symbol is None
