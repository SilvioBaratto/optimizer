"""The contract between a pane and the series kinds drawn in it.

Every kind keeps its tidied points in a small frozen object. The object says which
values the pane's y scale must hold and paints itself into the frame cells, so the
layout never branches on a kind: a new kind adds a builder to
:data:`fund.tui.charts.plan.BUILDERS` and nothing else.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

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
