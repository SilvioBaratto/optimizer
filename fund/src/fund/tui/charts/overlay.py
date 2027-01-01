"""What a chart view draws over its static rows: the crosshair and the readout line.

The overlay is the part of a view that changes on every pointer move, so it is a small
value that can be compared: the view repaints only the columns and rows where the new
overlay differs from the one on screen.
"""

from __future__ import annotations

from dataclasses import dataclass

from textual.geometry import Region
from textual.strip import Strip

from fund.tui.charts.controller import ChartController
from fund.tui.charts.frame import Geometry
from fund.tui.charts.static_rows import StaticRows
from fund.tui.charts.strips import DIM, crosshair_glyph, overlay_column, text_strip
from fund.tui.charts.theme import style_for

__all__ = [
    "KEY_HINTS",
    "NO_OVERLAY",
    "POINTER_HINTS",
    "Overlay",
    "build_overlay",
    "readout_strip",
    "stale_regions",
    "with_crosshair",
]

KEY_HINTS = "←/→ move  +/- zoom  0 reset  click pin"
POINTER_HINTS = "click selects  wheel zooms  drag pans"
_OUTSIDE_NOTICE = "pinned, outside the window: "


@dataclass(frozen=True)
class Cursor:
    """The crosshair column and whether it is the pinned one."""

    column: int
    pinned: bool


@dataclass(frozen=True)
class Overlay:
    """The crosshair and the readout line as they are, or should be, on screen.

    Attributes:
        cursor: The crosshair, or ``None`` when none is inside the plot.
        readout: The text of the readout line.
        is_hint: Whether the readout is the key hints, drawn dim, and not a reading.
    """

    cursor: Cursor | None
    readout: str
    is_hint: bool


NO_OVERLAY = Overlay(None, "", False)


def _cursor(controller: ChartController, geometry: Geometry | None) -> Cursor | None:
    if geometry is None:
        return None
    pinned = controller.pinned_x is not None
    x = controller.pinned_x if pinned else controller.hover_x
    column = None if x is None else geometry.column_at(x)
    return None if column is None else Cursor(column, pinned)


def _outside_notice(controller: ChartController, geometry: Geometry | None) -> str:
    pinned = controller.pinned_x
    if geometry is None or pinned is None or geometry.column_at(pinned) is not None:
        return ""
    return _OUTSIDE_NOTICE


def build_overlay(
    controller: ChartController, geometry: Geometry | None, hints: str = KEY_HINTS
) -> Overlay:
    """Work out the overlay for the controller's present state.

    Args:
        controller: The interaction state.
        geometry: Where the plot columns sit in the chart on screen, or ``None`` when no
            chart is drawn.
        hints: How to work the chart, for the readout line while nothing is selected.

    Returns:
        The pinned crosshair, else the hover one, only where its column is inside the
        plot; and the readout of the selected point, saying so when a pinned point lies
        outside the window, or ``hints`` when nothing is selected.
    """
    cursor = _cursor(controller, geometry)
    text = controller.readout().text
    if not text:
        return Overlay(cursor, hints, True)
    return Overlay(cursor, _outside_notice(controller, geometry) + text, False)


def readout_strip(overlay: Overlay, width: int) -> Strip:
    """Draw the readout line, dim when it holds the key hints."""
    style = DIM if overlay.is_hint else style_for("label")
    return text_strip(overlay.readout, width, style)


def with_crosshair(strip: Strip, row: int, overlay: Overlay, rows: StaticRows) -> Strip:
    """Put the crosshair over one plot row.

    Args:
        strip: The static strip of the row.
        row: The plot row.
        overlay: What is on screen.
        rows: The static rows the strip comes from.

    Returns:
        The strip with a glyph in the crosshair's column, or ``strip`` itself when the
        row is not one the crosshair runs through.
    """
    cursor, frame = overlay.cursor, rows.frame
    if cursor is None or frame is None or row not in rows.cross_rows:
        return strip
    char = frame.rows[row][cursor.column].char
    return overlay_column(strip, cursor.column, crosshair_glyph(char, cursor.pinned))


def stale_regions(
    before: Overlay,
    now: Overlay,
    *,
    plot_top: int,
    rows: StaticRows,
    size: tuple[int, int],
) -> list[Region]:
    """List the screen areas where two overlays differ.

    Args:
        before: What is on screen.
        now: What should be.
        plot_top: The widget row of the first plot row.
        rows: The static rows, for the height of the crosshair.
        size: The widget's columns and rows.

    Returns:
        The columns of the old and the new crosshair, each as tall as the panes, and the
        readout line when its text or its dimming changed.
    """
    regions: list[Region] = []
    if now.cursor != before.cursor:
        columns = {c.column for c in (before.cursor, now.cursor) if c is not None}
        height = len(rows.cross_rows)
        regions.extend(
            Region(column, plot_top, 1, height) for column in sorted(columns)
        )
    if (now.readout, now.is_hint) != (before.readout, before.is_hint):
        width, rows_total = size
        regions.append(Region(0, max(0, rows_total - 1), width, 1))
    return regions
