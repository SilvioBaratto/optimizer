"""A heatmap of text cells beside a grouping tree, with a cursor.

:class:`TreeHeatmap` draws one line per row: the row's part of the tree, a mark on the
cursor's row, the label and a two-column cell for each row. A line above carries the
mark of the cursor's column. The colours are those of the chart engine's heat palette
and are never the only carrier: the characters show size and sign, and the cursor is
both marked and reversed. The widget keeps the cursor and posts what was chosen; the
screen that owns it binds the keys.

At module scope this imports Textual, Rich, the chart colours and the pure CORR model.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING, Any

from rich.style import Style
from rich.text import Text
from textual.geometry import Region
from textual.message import Message
from textual.widget import Widget

from fund.tui._views.corr_model import CELL_WIDTH, HeatRow
from fund.tui.charts.theme import HEAT_BUCKET_LIMIT, style_for

if TYPE_CHECKING:
    from textual import events

__all__ = ["LINES_ABOVE", "TreeHeatmap"]

# The lines above the first row: the mark of the cursor's column.
LINES_ABOVE = 1
_ROW_MARK = "▸"
_COLUMN_MARK = "▼"
_CURSOR = Style(reverse=True)


class TreeHeatmap(Widget):
    """Rows of a heatmap in the order of their tree, with one cell chosen.

    A click on a cell chooses it; a click on the tree or the label of a row opens the
    row when it is a group and else chooses it.
    """

    DEFAULT_CSS = "TreeHeatmap { height: auto; }"

    class CellChosen(Message):
        """The cursor moved to another cell.

        Attributes:
            row: The cell's row.
            column: The cell's column.
        """

        def __init__(self, row: int, column: int) -> None:
            super().__init__()
            self.row = row
            self.column = column

    class GroupOpened(Message):
        """The user asked for the names of a group.

        Attributes:
            row: The group's row.
        """

        def __init__(self, row: int) -> None:
            super().__init__()
            self.row = row

    def __init__(self, **kwargs: Any) -> None:
        """Build an empty heatmap.

        Args:
            **kwargs: Passed to the widget, such as ``id``.
        """
        super().__init__(**kwargs)
        self._heat_rows: tuple[HeatRow, ...] = ()
        self._cursor_cell = (0, 0)

    @property
    def cursor_cell(self) -> tuple[int, int]:
        """The row and column of the chosen cell."""
        return self._cursor_cell

    @property
    def on_group(self) -> bool:
        """Whether the cursor's row stands for more than one name."""
        return self._is_group(self._cursor_cell[0])

    def show_rows(self, rows: Sequence[HeatRow], cursor: tuple[int, int]) -> None:
        """Draw another set of rows, with the cursor as near ``cursor`` as they allow.

        Args:
            rows: One row per label, each with a cell per row.
            cursor: The row and column to choose.
        """
        self._heat_rows = tuple(rows)
        self._cursor_cell = self._within(*cursor)
        self.refresh(layout=True)

    def move_cursor(self, down: int, right: int) -> None:
        """Move the cursor by rows and columns; it stops at the edges.

        Args:
            down: Rows to move down, negative to move up.
            right: Columns to move right, negative to move left.
        """
        row, column = self._cursor_cell
        self._choose(row + down, column + right)

    def open_row(self, row: int | None = None) -> None:
        """Ask for the names of a row that is a group; any other row does nothing.

        Args:
            row: The row, or ``None`` for the cursor's.
        """
        chosen = self._cursor_cell[0] if row is None else row
        if self._is_group(chosen):
            self.post_message(self.GroupOpened(chosen))

    def render(self) -> Text:
        """Draw the column mark and the rows."""
        grid = Text(no_wrap=True, overflow="crop")
        if not self._heat_rows:
            return grid
        width = max(len(row.label) for row in self._heat_rows)
        chosen = self._cursor_cell[1]
        start = self._cells_start()
        grid.append(" " * (start + CELL_WIDTH * chosen) + _COLUMN_MARK)
        for at, row in enumerate(self._heat_rows):
            grid.append("\n")
            grid.append_text(self._line(at, row, width))
        return grid

    def on_click(self, event: events.Click) -> None:
        """Choose the cell under the pointer, or open the row whose label it is on."""
        event.stop()
        row = event.y - LINES_ABOVE
        if not 0 <= row < len(self._heat_rows):
            return
        column = (event.x - self._cells_start()) // CELL_WIDTH
        if 0 <= column < len(self._heat_rows):
            self._choose(row, column)
        elif column < 0 and self._is_group(row):
            self.open_row(row)
        elif column < 0:
            self._choose(row, self._cursor_cell[1])

    def _line(self, at: int, row: HeatRow, label_width: int) -> Text:
        mark = _ROW_MARK if at == self._cursor_cell[0] else " "
        line = Text(f"{row.tree}{mark}{row.label.ljust(label_width)} ")
        for column, cell in enumerate(row.cells):
            style = _colour_of(cell.share)
            if (at, column) == self._cursor_cell:
                style += _CURSOR
            line.append(cell.text, style)
        return line

    def _cells_start(self) -> int:
        """The column of the first cell."""
        if not self._heat_rows:
            return 0
        width = max(len(row.label) for row in self._heat_rows)
        return len(self._heat_rows[0].tree) + len(_ROW_MARK) + width + 1

    def _is_group(self, row: int) -> bool:
        return 0 <= row < len(self._heat_rows) and self._heat_rows[row].group

    def _within(self, row: int, column: int) -> tuple[int, int]:
        last = max(len(self._heat_rows) - 1, 0)
        return max(0, min(row, last)), max(0, min(column, last))

    def _choose(self, row: int, column: int) -> None:
        cell = self._within(row, column)
        if not self._heat_rows or cell == self._cursor_cell:
            return
        self._cursor_cell = cell
        self.refresh()
        # A screen too short for the rows scrolls them; the cursor stays in sight.
        if isinstance(self.parent, Widget):
            line = Region(0, cell[0] + LINES_ABOVE, 1, 1)
            self.parent.scroll_to_region(line, animate=False)
        self.post_message(self.CellChosen(*cell))


def _colour_of(share: float | None) -> Style:
    if share is None:
        return Style()
    return style_for(f"heat:{round(share * HEAT_BUCKET_LIMIT)}")
