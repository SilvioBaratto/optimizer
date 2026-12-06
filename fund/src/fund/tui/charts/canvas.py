"""A braille dot grid: eight dots per terminal cell, drawn with Bresenham lines.

A braille character holds a 2 by 4 block of dots, so a canvas of ``w`` by ``h`` cells is
``2w`` by ``4h`` dots, four times the resolution of block characters. The grid keeps one
small integer of dot bits per cell in a flat list, because it is filled and read on
every redraw and a per-dot object would dominate the cost of a full-screen chart.
"""

from __future__ import annotations

DOTS_PER_CELL_X = 2
DOTS_PER_CELL_Y = 4
BLANK = " "

_BRAILLE_BASE = 0x2800
_BRAILLE_CELL_LIMIT = _BRAILLE_BASE + 0x100
# The Unicode braille patterns number the dots down the left column (1, 2, 3) and then
# the right one (4, 5, 6), with the two bottom dots (7, 8) added last.
_DOT_BITS = ((0x01, 0x02, 0x04, 0x40), (0x08, 0x10, 0x20, 0x80))


def grid_index(scaled: float, size: int) -> int:
    """Turn a position measured in cells or dots into a valid index of a grid.

    Args:
        scaled: Position in grid units, 0 at the start of the first slot.
        size: Number of slots; at least 1.

    Returns:
        The slot that holds ``scaled``, clamped into ``0 .. size - 1``. A negative or
        NaN position gives 0 and a position of ``size`` or more, infinity included,
        gives the last slot, so a value outside its scale lands on the edge and never
        raises.
    """
    if not scaled > 0:
        return 0
    return size - 1 if scaled >= size else int(scaled)


def merge_braille(existing: str, added: str) -> str:
    """Overlay one braille character on another.

    Args:
        existing: The character already in a cell; anything that is not a braille
            pattern counts as empty.
        added: A braille pattern to draw over it.

    Returns:
        The braille character holding the dots of both.
    """
    kept = ord(existing) - _BRAILLE_BASE if _is_braille(existing) else 0
    return chr(_BRAILLE_BASE | kept | (ord(added) - _BRAILLE_BASE))


def _is_braille(char: str) -> bool:
    return _BRAILLE_BASE <= ord(char) < _BRAILLE_CELL_LIMIT


class BrailleCanvas:
    """A grid of braille cells that dots and lines are drawn onto.

    Dot coordinates start at the top left corner: ``x`` runs right across ``2 * width``
    dots and ``y`` runs down across ``4 * height`` dots.

    Attributes:
        width_cells: Number of cell columns, never below 0.
        height_cells: Number of cell rows, never below 0.
    """

    def __init__(self, width_cells: int, height_cells: int) -> None:
        """Create an empty canvas; a size below 0 counts as 0 and draws nothing."""
        self.width_cells = max(0, width_cells)
        self.height_cells = max(0, height_cells)
        self._cells = [0] * (self.width_cells * self.height_cells)

    @property
    def width_dots(self) -> int:
        """Number of dot columns."""
        return self.width_cells * DOTS_PER_CELL_X

    @property
    def height_dots(self) -> int:
        """Number of dot rows."""
        return self.height_cells * DOTS_PER_CELL_Y

    def set_dot(self, dot_x: int, dot_y: int) -> None:
        """Switch one dot on; a dot outside the canvas is ignored."""
        if not (0 <= dot_x < self.width_dots and 0 <= dot_y < self.height_dots):
            return
        cell = (dot_y // DOTS_PER_CELL_Y) * self.width_cells + dot_x // DOTS_PER_CELL_X
        self._cells[cell] |= _DOT_BITS[dot_x % DOTS_PER_CELL_X][dot_y % DOTS_PER_CELL_Y]

    def line(self, x0: int, y0: int, x1: int, y1: int) -> None:
        """Draw a line of dots between two dots, both ends included.

        The line is the same whichever end it starts from. Dots outside the canvas are
        skipped, but the loop still walks the whole line, so callers clamp the ends into
        the canvas first.
        """
        if (x1, y1) < (x0, y0):
            x0, y0, x1, y1 = x1, y1, x0, y0
        across, down = abs(x1 - x0), -abs(y1 - y0)
        step_y = 1 if y0 < y1 else -1
        error = across + down
        while True:
            self.set_dot(x0, y0)
            if x0 == x1 and y0 == y1:
                return
            doubled = 2 * error
            if doubled >= down:
                error += down
                x0 += 1
            if doubled <= across:
                error += across
                y0 += step_y

    def cell_chars(self) -> list[str]:
        """Return the canvas as one string per cell row.

        Returns:
            Braille characters, with a space for a cell that has no dot so a text frame
            strips cleanly.
        """
        width = self.width_cells
        return [
            "".join(
                chr(_BRAILLE_BASE + bits) if bits else BLANK
                for bits in self._cells[row * width : (row + 1) * width]
            )
            for row in range(self.height_cells)
        ]
