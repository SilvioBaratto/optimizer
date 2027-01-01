"""The contract between a pane and the series kinds drawn in it.

Every kind keeps its tidied points in a small frozen object. The object says which
values the pane's y scale must hold and paints itself into the frame cells, so the
layout never branches on a kind: a new kind adds a builder to
:data:`fund.tui.charts.plan.BUILDERS` and nothing else. A kind with no y scale also
implements :class:`Scaleless`, which the layout finds by that role, not by the kind.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol, runtime_checkable

from fund.tui.charts.canvas import BLANK, BrailleCanvas, merge_braille
from fund.tui.charts.frame import Cell, Geometry, PaneBox
from fund.tui.charts.model import Window


@dataclass(frozen=True)
class Extent:
    """The values one drawable asks the y scale of its pane to hold.

    Attributes:
        low: Lowest value drawn.
        high: Highest value drawn.
        count: Number of points inside the window that make up the extent.
        anchor: A value the bottom of the pane must sit on exactly, such as the zero
            baseline of bars, so the scale pads only above it; ``None`` when the
            drawable accepts padding on both ends.
    """

    low: float
    high: float
    count: int
    anchor: float | None = None


class Drawable(Protocol):
    """One series, tidied and ready to be measured and painted."""

    def extent(self, window: Window) -> Extent | None:
        """Return the values drawn inside the window, or ``None`` if there are none."""
        ...

    def note(self, window: Window) -> str | None:
        """Return a remark about points left out of the window, or ``None``."""
        ...

    def paint(self, grid: list[list[Cell]], box: PaneBox, geometry: Geometry) -> None:
        """Draw into the cells of the pane's plot area.

        Args:
            grid: The frame cells, indexed ``[row][column]``; painted over in place.
            box: Where the pane sits and the scale that maps values to its rows.
            geometry: The plot columns and the window they span.
        """
        ...


@runtime_checkable
class Scaleless(Protocol):
    """A drawable that needs no y scale: it fills its pane and labels its own rows.

    A heatmap is the one such kind. The layout still gives its pane a box, but the pane
    has no y axis; the side labels are the row labels of the drawable, and a chart made
    only of such panes uses the row under the plot for their column labels instead of
    an x axis.
    """

    def cell_count(self) -> int:
        """Return how many cells hold a value; none means there is nothing to draw."""
        ...

    def row_labels(self, height: int) -> tuple[tuple[int, str], ...]:
        """Return the ``(row, text)`` gutter labels of a pane ``height`` rows high.

        Rows are counted from the top of the pane. The result is empty when a row of
        the pane is not one row of the data, because a label would name only one of
        the rows it stands for.
        """
        ...

    def column_labels(self, width: int) -> tuple[tuple[int, str], ...]:
        """Return the ``(column, text)`` labels for the row under a plot ``width`` wide.

        Columns are counted from the first plot column. The result is empty unless
        every label fits the columns of its cell.
        """
        ...


@dataclass(frozen=True)
class Mark:
    """A short text that marks one point of a series.

    Attributes:
        row: Frame row of the point.
        column: Frame column where the text starts.
        text: Characters one column wide each.
        style: Theme key of the series.
    """

    row: int
    column: int
    text: str
    style: str


@runtime_checkable
class Marked(Protocol):
    """A drawable that marks its points with text, over what the pane has drawn."""

    def marks(self, box: PaneBox, geometry: Geometry) -> list[Mark]:
        """Return the marks of the points inside the window, none without a glyph."""
        ...


def _has_room(taken: dict[tuple[int, int], str], mark: Mark) -> bool:
    end = mark.column + len(mark.text)
    if any((mark.row, column) in taken for column in range(mark.column, end)):
        return False
    # Two words or numbers side by side would read as one: "1" and "2" as "12".
    before = taken.get((mark.row, mark.column - 1), " ")
    after = taken.get((mark.row, end), " ")
    return not (
        (before.isalnum() and mark.text[0].isalnum())
        or (after.isalnum() and mark.text[-1].isalnum())
    )


def stamp_marks(grid: list[list[Cell]], marks: list[Mark]) -> None:
    """Write marks onto frame cells, each one whole or not at all.

    Args:
        grid: The frame cells, indexed ``[row][column]``.
        marks: The marks in paint order. A later one wins: an earlier one that would
            cover it, or run into it as one word, is left out.
    """
    taken: dict[tuple[int, int], str] = {}
    for mark in reversed(marks):
        if not _has_room(taken, mark):
            continue
        for column, char in enumerate(mark.text, start=mark.column):
            taken[mark.row, column] = char
            grid[mark.row][column] = Cell(char, mark.style)


def first_scaleless(items: tuple[Drawable, ...]) -> Scaleless | None:
    """Return the first drawable of a pane that needs no y scale, if there is one."""
    return next((item for item in items if isinstance(item, Scaleless)), None)


def count_bars(count: int) -> str:
    """Return ``count`` followed by ``bar`` or ``bars``."""
    return f"{count} bar" if count == 1 else f"{count} bars"


def not_positive_note(count: int) -> str | None:
    """Say how many values a logarithmic pane left out because they are not positive.

    Args:
        count: Number of values at or below zero inside the window.

    Returns:
        ``<count> value(s) at or below zero not drawn``, or ``None`` when ``count`` is
        zero.
    """
    if not count:
        return None
    noun = "value" if count == 1 else "values"
    return f"{count} {noun} at or below zero not drawn"


def stamp_canvas(
    grid: list[list[Cell]], canvas: BrailleCanvas, top: int, left: int, style: str
) -> None:
    """Overlay the dots of a canvas onto frame cells, merging with braille there.

    Args:
        grid: The frame cells, indexed ``[row][column]``.
        canvas: The canvas to copy; its top left cell lands on ``(top, left)``.
        top: Frame row of the canvas's first row.
        left: Frame column of the canvas's first column.
        style: Theme key given to every cell that carries a dot.
    """
    for offset, text in enumerate(canvas.cell_chars()):
        target = grid[top + offset]
        for column, char in enumerate(text, start=left):
            if char != BLANK:
                target[column] = Cell(merge_braille(target[column].char, char), style)
