"""What the rasteriser returns: styled character cells and the geometry behind them.

A :class:`Frame` is plain data: rows of :class:`Cell` whose ``style`` is a theme key
(see :func:`fund.tui.charts.theme.style_for`), never a Rich object, so a frame can be
compared in a test, cached and mapped to colours by whichever widget shows it.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from fund.text_safety import strip_control
from fund.tui.charts.model import Pane, Window
from fund.tui.charts.scales import LinearScale, LogScale


@dataclass(frozen=True, slots=True)
class Cell:
    """One terminal cell: a character and the theme key that colours it.

    Attributes:
        char: The character drawn, one terminal column wide.
        style: Theme key; ``""`` means no colour.
    """

    char: str
    style: str = ""


BLANK_CELL = Cell(" ")


@dataclass(frozen=True)
class PaneBox:
    """Where one pane sits in a frame and how its values map to its rows.

    Attributes:
        top: Frame row of the pane's first row.
        height: Number of rows of the pane.
        scale: Maps a value to a position between the pane's bottom (0) and top (1).
        pane: The pane that was drawn.
    """

    top: int
    height: int
    scale: LinearScale | LogScale
    pane: Pane


@dataclass(frozen=True)
class Geometry:
    """Maps frame columns to positions on the x axis and back, for a crosshair.

    Attributes:
        plot_left: Frame column of the first plot cell, right of the label gutter.
        plot_width: Number of plot columns; each one covers an equal part of the window.
        panes: Where each drawn pane sits, top to bottom.
        window: The slice of the x axis that the plot columns span.
    """

    plot_left: int
    plot_width: int
    panes: tuple[PaneBox, ...]
    window: Window

    def x_at(self, column: int) -> float | None:
        """Return the position at the middle of a plot column.

        Args:
            column: Frame column, counted from the left edge of the frame.

        Returns:
            The x position, or ``None`` when the column is outside the plot. A window
            without width gives its left end for every plot column.
        """
        index = column - self.plot_left
        if not 0 <= index < self.plot_width:
            return None
        span = self._span()
        if span is None:
            return self.window.x0
        return self.window.x0 + (index + 0.5) / self.plot_width * span

    def column_at(self, x: float) -> int | None:
        """Return the frame column that holds a position.

        Args:
            x: A position on the x axis.

        Returns:
            The column, or ``None`` when ``x`` is NaN or lies outside the window. The
            right end of the window belongs to the last column.
        """
        if not self.window.x0 <= x <= self.window.x1:
            return None
        span = self._span()
        if span is None:
            return self.plot_left if x == self.window.x0 else None
        index = int((x - self.window.x0) / span * self.plot_width)
        return self.plot_left + min(index, self.plot_width - 1)

    def _span(self) -> float | None:
        span = self.window.x1 - self.window.x0
        return span if span > 0 and math.isfinite(span) else None


@dataclass(frozen=True)
class Frame:
    """One drawn chart.

    Attributes:
        rows: Rows of cells, top to bottom. A chart frame is as wide and as tall as
            requested; a summary frame is a single row holding the whole text line,
            which can be wider than the request, so the caller wraps or clips it.
        geometry: Maps columns to positions; ``None`` for a summary frame.
        notes: The notes of the chart spec followed by what the renderer itself left
            out, each cleaned of control characters.
    """

    rows: tuple[tuple[Cell, ...], ...]
    geometry: Geometry | None
    notes: tuple[str, ...] = ()


def render_text(frame: Frame) -> str:
    """Return the characters of a frame, without styles.

    Args:
        frame: The frame to read.

    Returns:
        The rows joined by a line feed, each with its trailing spaces removed, so the
        text is stable enough for a golden file.
    """
    return "\n".join(
        "".join(cell.char for cell in row).rstrip(" ") for row in frame.rows
    )


def clean_text(value: str, limit: int) -> str:
    """Make text from outside safe to draw on one line.

    Args:
        value: Text that may carry control characters, escape sequences or line feeds.
        limit: The most characters to keep.

    Returns:
        The text without control characters, every run of whitespace turned into one
        space, cut to ``limit`` characters. Empty when nothing printable is left.
    """
    return " ".join(strip_control(value).split())[:limit]
