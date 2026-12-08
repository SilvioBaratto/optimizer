"""Textual strips for the chart view: frame rows, text blocks and the crosshair overlay.

Textual paints a widget one :class:`~textual.strip.Strip` per row. A frame row becomes a
strip of run-length segments, so a row costs one segment per change of theme key and the
terminal sees one colour change per run, never one per cell.
"""

from __future__ import annotations

import textwrap
from itertools import groupby
from operator import attrgetter

from rich.cells import set_cell_size
from rich.segment import Segment
from rich.style import Style
from textual.strip import Strip

from fund.tui.charts.frame import Frame
from fund.tui.charts.theme import style_for

__all__ = [
    "DIM",
    "crosshair_glyph",
    "frame_strips",
    "message_strips",
    "overlay_column",
    "summary_strips",
    "text_strip",
]

DIM = Style(dim=True)

# A heavier glyph for the pinned crosshair and a dotted one over cells with no data keep
# the four cases apart without colour; reverse video makes the column stand out on any
# palette.
_HOVER_GLYPH = "│"
_HOVER_GAP_GLYPH = "┆"
_PINNED_GLYPH = "┃"
_PINNED_GAP_GLYPH = "┇"
_CROSSHAIR_STYLE = style_for("cross") + Style(reverse=True)
_BLANK = " "
_ELLIPSIS = "…"
_NOTES_SEPARATOR = "; "


def frame_strips(frame: Frame) -> list[Strip]:
    """Turn the rows of a frame into strips.

    Args:
        frame: A frame from the rasteriser.

    Returns:
        One strip per row. Neighbouring cells with the same theme key share a segment,
        and the style of a key is the one object :func:`style_for` returns for it.
    """
    return [
        Strip(
            Segment("".join(cell.char for cell in run), style_for(key))
            for key, run in groupby(row, key=attrgetter("style"))
        )
        for row in frame.rows
    ]


def crosshair_glyph(char: str, pinned: bool) -> str:
    """Choose the character that marks the crosshair column in one row.

    Args:
        char: The character the chart draws in that cell.
        pinned: Whether the crosshair is the pinned one rather than the hover.

    Returns:
        A vertical bar: solid over a drawn cell and dotted over a blank one, heavy when
        pinned.
    """
    drawn = char != _BLANK
    if pinned:
        return _PINNED_GLYPH if drawn else _PINNED_GAP_GLYPH
    return _HOVER_GLYPH if drawn else _HOVER_GAP_GLYPH


def overlay_column(strip: Strip, column: int, glyph: str) -> Strip:
    """Put the crosshair glyph over one cell of a strip, leaving the rest alone.

    Args:
        strip: The static row.
        column: The cell to replace.
        glyph: One cell wide, from :func:`crosshair_glyph`.

    Returns:
        A new strip, or ``strip`` itself when the column is outside it.
    """
    if not 0 <= column < strip.cell_length:
        return strip
    mark = Strip([Segment(glyph, _CROSSHAIR_STYLE)], 1)
    return Strip.join([strip.crop(0, column), mark, strip.crop(column + 1)])


def text_strip(text: str, width: int, style: Style) -> Strip:
    """Make one strip of plain text, cut or padded to exactly ``width`` cells.

    Args:
        text: Printable text; never read as markup.
        width: The strip's width in cells.
        style: The style of the whole line.

    Returns:
        The strip; an empty one when ``width`` is not positive.
    """
    if width < 1:
        return Strip([])
    return Strip([Segment(set_cell_size(text, width), style)], width)


def _wrap(text: str, width: int, rows: int) -> list[str]:
    if width < 1 or rows < 1:
        return []
    lines = textwrap.wrap(text, width)
    if len(lines) > rows:
        lines = lines[:rows]
        lines[-1] = lines[-1][: width - 1] + _ELLIPSIS
    return lines


def summary_strips(frame: Frame, width: int, rows: int) -> list[Strip]:
    """Lay out a summary frame: its one line wrapped to the width, then its notes.

    A summary frame is one row of text that can be wider than the view, so it wraps over
    as many rows as the view has instead of losing its tail.

    Args:
        frame: A frame without geometry.
        width: Columns available.
        rows: Rows available.

    Returns:
        The summary lines and, in the rows left, the notes in a dim style. Text that
        does not fit ends in an ellipsis.
    """
    cells = frame.rows[0] if frame.rows else ()
    style = style_for(cells[0].style if cells else "")
    lines = _wrap("".join(cell.char for cell in cells), width, rows)
    notes = _wrap(_NOTES_SEPARATOR.join(frame.notes), width, rows - len(lines))
    return [
        *(text_strip(line, width, style) for line in lines),
        *(text_strip(note, width, DIM) for note in notes),
    ]


def message_strips(message: str, width: int, rows: int) -> list[Strip]:
    """Centre a message, wrapped to the width, in the middle of the rows.

    Args:
        message: Printable text; never read as markup.
        width: Columns available.
        rows: Rows available.

    Returns:
        One strip per row down to the last line of text.
    """
    lines = _wrap(message, width, rows)
    above = (rows - len(lines)) // 2
    return [
        *(text_strip("", width, Style()) for _ in range(above if lines else 0)),
        *(text_strip(line.center(width), width, Style()) for line in lines),
    ]
