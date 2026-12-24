"""The widgets the TABLE grid is drawn with: its toolbar buttons and its table of cells.

:class:`GridTable` draws one page of one table. It writes every cell through
``fund.tui.table_format``, so text nobody here wrote shows literally, and it tells which
cell of an instrument column was clicked, so the grid can follow that instrument.

At module scope this imports Textual, Rich, the pure table modules and ``fund.tui.
table_format``, so ``import fund.tui.app`` stays light.
"""

from __future__ import annotations

from typing import Any, NamedTuple

from portopt_db.table_browser import ColumnKind, TablePage
from rich.text import Text
from textual import events
from textual.content import ContentText
from textual.message import Message
from textual.widgets import Button, DataTable, Static

from fund.tui._views.table_instruments import InstrumentLabels
from fund.tui._views.table_model import GridState
from fund.tui._views.table_text import clip
from fund.tui.table_format import as_text, format_cell

__all__ = ["GridTable", "set_line", "toolbar_button"]

_CELL_CHARS = 40
_HIDDEN_CELL = "(hidden)"
# A ticker that can be followed is underlined, as a link is, so it reads as clickable.
_LINK_STYLE = "underline"


def toolbar_button(label: ContentText, button_id: str) -> Button:
    """Build a one-line toolbar button that does not take the keyboard when clicked.

    Args:
        label: The button's text. Pass a ``Content`` for text that must not be parsed
            as markup.
        button_id: Its widget id.
    """
    button = Button(label, id=button_id, compact=True)
    # A click must not pull the keyboard out of the table.
    button.can_focus = False
    return button


def set_line(line: Static, text: str) -> None:
    """Show ``text`` on a one-line widget and hide the widget while the text is empty.

    Args:
        line: The widget that carries the sentence.
        text: The sentence, or an empty string for none.
    """
    line.update(text)
    # An empty line would otherwise keep a row of the panel.
    line.display = bool(text)


class _Column(NamedTuple):
    name: str
    kind: ColumnKind
    masked: bool
    is_instrument: bool


def _value_cell(value: object, kind: ColumnKind) -> Text:
    """One cell of the grid, clipped to fit and drawn literally."""
    cell = as_text(clip(format_cell(value, kind), _CELL_CHARS))
    if value is None:
        cell.style = "dim"
    elif kind is ColumnKind.NUMBER:
        cell.justify = "right"
    return cell


def _instrument_cell(value: object, labels: InstrumentLabels) -> Text | None:
    """An instrument id drawn as its ticker, or ``None`` when the cell is no id."""
    ticker = labels.cell_text(value)
    if ticker is None:
        return None
    cell = as_text(clip(format_cell(ticker, ColumnKind.TEXT), _CELL_CHARS))
    if labels.symbol(value) is not None:
        cell.style = _LINK_STYLE
    return cell


def _cell(value: object, column: _Column, labels: InstrumentLabels) -> Text:
    if column.is_instrument:
        linked = _instrument_cell(value, labels)
        if linked is not None:
            return linked
    return _value_cell(value, column.kind)


def _grid_rows(
    state: GridState, page: TablePage, labels: InstrumentLabels
) -> list[tuple[Text, ...]]:
    """Build the grid's rows, one cell per header column.

    A column hidden by default has no value in the page, so its cells read
    ``(hidden)`` until the user shows it.
    """
    position = {name: index for index, name in enumerate(page.columns)}
    instrument = state.detail.instrument_column
    shown = [
        _Column(
            name, state.column(name).kind, state.is_masked(name), name == instrument
        )
        for name in state.display_columns()
    ]
    return [
        tuple(
            Text(_HIDDEN_CELL, style="dim")
            if column.masked
            else _cell(row[position[column.name]], column, labels)
            for column in shown
        )
        for row in page.rows
    ]


class GridTable(DataTable[Text]):
    """The grid's table: one page of rows, with the tickers of an instrument column.

    A click on a ticker posts :class:`InstrumentChosen`; any other click is the table's
    own, so the cursor moves and a header click still sorts.
    """

    class InstrumentChosen(Message):
        """The user clicked an instrument cell.

        Attributes:
            symbol: The Yahoo symbol of the instrument, else its ticker.
        """

        def __init__(self, symbol: str) -> None:
            super().__init__()
            self.symbol = symbol

    def __init__(self, **kwargs: Any) -> None:
        """Build an empty table of whole-row selection.

        Args:
            **kwargs: Passed to the widget, such as ``id``.
        """
        super().__init__(cursor_type="row", **kwargs)
        self._link_column: int | None = None
        self._symbols: list[str | None] = []

    def show(
        self, state: GridState | None, page: TablePage | None, labels: InstrumentLabels
    ) -> None:
        """Draw a page, or an empty table when there is nothing to show.

        Args:
            state: What the grid shows of the table; ``None`` draws nothing.
            page: The page to draw; ``None`` draws the header alone.
            labels: The tickers of the page's instrument ids.
        """
        self.clear(columns=True)
        self._link_column = None
        self._symbols = []
        if state is None:
            return
        names = state.display_columns()
        for name in names:
            self.add_column(as_text(state.header_label(name)), key=name)
        if page is None:
            return
        for cells in _grid_rows(state, page, labels):
            self.add_row(*cells)
        self._remember_links(state.detail.instrument_column, names, page, labels)

    def on_click(self, event: events.Click) -> None:
        """Post the symbol of a clicked instrument cell; the table keeps the click."""
        row = event.style.meta.get("row", -1)
        column = event.style.meta.get("column", -1)
        if column != self._link_column or not 0 <= row < len(self._symbols):
            return
        symbol = self._symbols[row]
        if symbol is not None:
            self.post_message(self.InstrumentChosen(symbol))

    def _remember_links(
        self,
        instrument: str | None,
        names: tuple[str, ...],
        page: TablePage,
        labels: InstrumentLabels,
    ) -> None:
        if (
            instrument is None
            or instrument not in names
            or instrument not in page.columns
        ):
            return
        self._link_column = names.index(instrument)
        position = page.columns.index(instrument)
        self._symbols = [labels.symbol(row[position]) for row in page.rows]
