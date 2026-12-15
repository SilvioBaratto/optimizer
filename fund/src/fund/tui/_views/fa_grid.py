"""The grid of the FA screen: a stored statement table drawn into a ``DataTable``.

:class:`StatementGrid` asks :func:`~fund.tui._views.fa_layout.build_layout` how the
table fits the width it is given, then draws the label column, the newest periods and,
on a wide terminal, the note of an unknown unit. The columns are sized to fit, so the
grid never scrolls sideways; it is as tall as the statement, and its cursor moves
through the rows.

Every string is drawn as a Rich ``Text`` and so never parsed for markup; the layout has
already removed terminal escapes from the labels.

At module scope this imports Textual, Rich and the pure instrument modules, so
``import fund.tui.app`` stays light.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from rich.text import Text
from textual.widgets import DataTable

from fund.tui._views.fa_layout import (
    GAP,
    LABEL_HEADING,
    NOTE_HEADING,
    GridLayout,
    GridLine,
    build_layout,
)

if TYPE_CHECKING:
    from portopt_db.instrument_views import StatementTable

    from fund.tui._views.statement_catalogue import ArrangedRow

__all__ = ["StatementGrid"]

_NO_VALUE = "-"
_DIM = "dim"
_RIGHT = "right"


def _value_cell(cell: str) -> Text:
    return Text(cell, justify=_RIGHT, style=_DIM if cell == _NO_VALUE else "")


def _row_cells(line: GridLine, layout: GridLayout) -> list[Text]:
    label = Text(line.label, style=_DIM if line.heading else "")
    cells = [label, *(_value_cell(cell) for cell in line.cells)]
    if layout.note_width:
        cells.append(Text(f" {line.note}", style=_DIM))
    return cells


class StatementGrid(DataTable[Text]):
    """One statement or valuation table, laid out for the width it is given.

    The table is kept, so a new width lays it out again and a reload keeps the row the
    reader was on. The grid takes no focus: the screen that owns it keeps the keyboard
    and forwards the cursor keys, so hiding the grid never leaves the keyboard nowhere.
    """

    can_focus = False

    def __init__(self, **kwargs: Any) -> None:
        """Build an empty grid of whole-row selection.

        Args:
            **kwargs: Passed to the widget, such as ``id``.
        """
        # Padding is the layout's: it keeps one blank column before every period, and a
        # padded cell on each side would cost two.
        super().__init__(cursor_type="row", cell_padding=0, **kwargs)
        self._table: StatementTable | None = None
        self._laid_out_for = -1
        self._lines: tuple[GridLine, ...] = ()
        self._shown_periods: int | None = None

    @property
    def shown_periods(self) -> int | None:
        """How many period columns the last layout drew, or ``None`` when none drew."""
        return self._shown_periods

    def show(
        self, table: StatementTable | None, width: int, *, keep_place: bool = False
    ) -> None:
        """Draw a table, or an empty grid when there is none.

        Args:
            table: The stored table, or ``None`` to empty the grid.
            width: Characters the grid may use, its scroll bar already taken off.
            keep_place: Whether to leave the cursor on the row it was on, as for a
                reload of what is on screen; a new table starts at the top.
        """
        self._table = table
        self._draw(width, keep_place=keep_place)

    def fit(self, width: int) -> None:
        """Lay the table out again when the width it may use changed.

        Args:
            width: Characters the grid may use, its scroll bar already taken off.
        """
        if self._table is not None and width != self._laid_out_for:
            self._draw(width, keep_place=True)

    def selected_row(self) -> ArrangedRow | None:
        """Return the stored row under the cursor.

        Returns:
            The line item with its unit, or ``None`` on a heading row or while the grid
            holds no table.
        """
        if not 0 <= self.cursor_row < len(self._lines):
            return None
        return self._lines[self.cursor_row].source

    def _draw(self, width: int, *, keep_place: bool) -> None:
        row = self.cursor_row
        self.clear(columns=True)
        self._laid_out_for = width
        self._lines = ()
        self._shown_periods = None
        # A panel that has not been laid out has no width; its resize event draws.
        if self._table is None or width <= 0:
            return
        layout = build_layout(self._table, width)
        self._lines = layout.lines
        self._shown_periods = len(layout.headings)
        self._add_columns(layout)
        for line in layout.lines:
            self.add_row(*_row_cells(line, layout))
        if keep_place and self.row_count:
            self.move_cursor(row=min(row, self.row_count - 1), animate=False)

    def _add_columns(self, layout: GridLayout) -> None:
        self.add_column(LABEL_HEADING, width=layout.label_width)
        for heading, width in zip(layout.headings, layout.widths, strict=True):
            self.add_column(Text(heading, justify=_RIGHT), width=width + GAP)
        if layout.note_width:
            self.add_column(Text(f" {NOTE_HEADING}"), width=layout.note_width + GAP)
