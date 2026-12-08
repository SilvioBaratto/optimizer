"""The rows of a chart view that stay the same while the pointer moves.

They depend only on the data, the window, the size, the hidden series and the message,
so the view builds them once per :class:`RowsKey` and paints the crosshair over them.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import NamedTuple

from textual.strip import Strip

from fund.tui.charts.frame import Frame
from fund.tui.charts.model import ChartSpec, Window
from fund.tui.charts.raster import render
from fund.tui.charts.strips import DIM, frame_strips, message_strips, summary_strips

__all__ = ["NO_ROWS", "RowsKey", "StaticRows", "build_static_rows"]


class RowsKey(NamedTuple):
    """What the static rows depend on; a change in any field builds them again.

    ``spec_id`` is ``id()`` of the chart data, so the owner must keep that object alive
    for as long as the key is in use.
    """

    spec_id: int
    window: Window
    size: tuple[int, int]
    hidden: frozenset[str]
    message: str | None


@dataclass(frozen=True)
class StaticRows:
    """The plot rows of a view.

    Attributes:
        frame: What the rasteriser returned, or ``None`` while a message is shown.
        strips: One strip per plot row.
        cross_rows: The plot rows the crosshair runs through: the pane rows, and not the
            axis row or the notes row under them.
    """

    frame: Frame | None
    strips: list[Strip]
    cross_rows: range


NO_ROWS = StaticRows(None, [], range(0))


def build_static_rows(
    spec: ChartSpec, window: Window, message: str | None, size: tuple[int, int]
) -> StaticRows:
    """Draw the plot rows of a view.

    Args:
        spec: The chart without its hidden series.
        window: The slice of the x axis to show.
        message: Text to show instead of the chart, or ``None`` to draw the chart.
        size: Columns and rows of the plot area.

    Returns:
        The message centred in the rows, or the chart. A chart too small to draw, or
        with nothing to draw, becomes its summary wrapped over the rows.
    """
    width, rows = size
    if message is not None:
        return StaticRows(None, message_strips(message, width, rows), range(0))
    frame = render(spec, window, width, rows)
    if frame.geometry is None:
        return StaticRows(frame, summary_strips(frame, width, rows), range(0))
    pane_rows = sum(box.height for box in frame.geometry.panes)
    return StaticRows(frame, _with_dim_notes(frame, pane_rows), range(pane_rows))


def _with_dim_notes(frame: Frame, pane_rows: int) -> list[Strip]:
    strips = frame_strips(frame)
    # The rasteriser draws the notes in the row under the x axis labels.
    notes_row = pane_rows + 1
    if frame.notes and notes_row < len(strips):
        strips[notes_row] = strips[notes_row].apply_style(DIM)
    return strips
