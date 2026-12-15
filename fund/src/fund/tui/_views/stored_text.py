"""The text pieces the stored-data list screens share: header, rule, stamp and table.

``HDS``, ``INS`` and the screens after them each pin a header over blocks, name every
block with a rule and align a table of stored rows. This module holds those pieces so
every rule about stamps, long names and column widths is decided once and tested
without a terminal; a screen only chooses its columns.

A table shrinks its text columns to fit the line and never touches a figure: a number
cut to fit would print a different number. Text that came from the database is folded
to one line and passes through ``instrument_text.safe``; Rich markup is left in as
literal characters and the widget layer draws the lines with markup interpretation
off.

This module imports only the standard library and the pure instrument modules, never
Textual.
"""

from __future__ import annotations

import datetime as dt
from dataclasses import dataclass
from typing import TYPE_CHECKING

from fund.tui._views.anr_actions import one_line
from fund.tui._views.anr_model import LINE_WIDTH, MAX_LINE_WIDTH, layout_width
from fund.tui._views.instrument_fresh import Domain, age_text, freshness
from fund.tui._views.instrument_text import safe

if TYPE_CHECKING:
    from collections.abc import Sequence

__all__ = [
    "COLUMN_GAP",
    "LINE_WIDTH",
    "MAX_LINE_WIDTH",
    "NO_VALUE",
    "Column",
    "bounded_width",
    "header_text",
    "layout_width",
    "rule",
    "stamp_text",
    "table_lines",
]

NO_VALUE = "-"
COLUMN_GAP = 2

_RULE = "─"
# The rule's leading glyph and space, and the space after the title.
_RULE_FRAME = 3
_SEPARATOR = "  "
_SYMBOL_CHARS = 16
# A text column is never squeezed under a few words, so a narrow line makes a long row
# rather than an unreadable one.
_MIN_TEXT_CHARS = 8


@dataclass(frozen=True)
class Column:
    """One column of a table.

    Attributes:
        heading: The column's name; it is never cut.
        cells: One cell for each row. A text cell may be ``None`` and prints ``-``.
        right: Whether the cells align to the right, as figures do.
        flexible: Whether the column gives up width when the line is too narrow: text
            does, a figure or a date never does.
    """

    heading: str
    cells: tuple[str | None, ...]
    right: bool = False
    flexible: bool = False


def bounded_width(width: int) -> int:
    """Bring a line width inside the bounds of the instrument screens.

    Args:
        width: The wanted width, from :func:`layout_width`.

    Returns:
        The width, never under :data:`LINE_WIDTH` (the width of an 80-column terminal)
        and never over :data:`MAX_LINE_WIDTH`.
    """
    return min(max(width, LINE_WIDTH), MAX_LINE_WIDTH)


def rule(title: str, width: int) -> str:
    """Draw the line that opens a block.

    Args:
        title: The block's name; a title too long for the line is cut with an ellipsis.
        width: The width of the line.

    Returns:
        ``─ title ───``, exactly ``width`` characters.
    """
    return f"{_RULE} {one_line(title, width - _RULE_FRAME)} ".ljust(width, _RULE)


def stamp_text(
    stamp: dt.datetime | None,
    domain: Domain,
    now: dt.datetime,
    label: str = "updated",
) -> str:
    """Spell when a figure was stored, how old that is and whether it is stale.

    Args:
        stamp: When the figures were stored, or ``None`` when no stamp is known.
        domain: The refresh rhythm of the figures, which sets when they are stale.
        now: The current time the age is measured against.
        label: The word before the day, ``updated`` unless the stamp is of another kind.

    Returns:
        ``updated 2026-12-12  age 4 h``, with ``stale,`` before the age once the figures
        are older than their domain allows; ``updated -  stale, age unknown`` for no
        stamp.
    """
    seen = freshness(stamp, domain, now)
    day = NO_VALUE if stamp is None else stamp.date().isoformat()
    age = f"age {age_text(seen.age)}"
    state = f"stale, {age}" if seen.stale else age
    return f"{label} {day}{_SEPARATOR}{state}"


def header_text(
    code: str,
    symbol: str,
    name: str | None,
    stamp: dt.datetime | None,
    domain: Domain,
    now: dt.datetime,
    width: int,
) -> str:
    """Build the pinned header of a screen: its code, symbol, name and stamp.

    Args:
        code: The screen's code, such as ``HDS``.
        symbol: The Yahoo symbol the screen was asked for, as given.
        name: The listing's name, or ``None`` when it has none.
        stamp: When the screen's figures were stored.
        domain: The refresh rhythm of the figures.
        now: The current time the age is measured against.
        width: The width of a line.

    Returns:
        One line, or two when the name does not fit beside the rest: the name is the
        only part of unbounded length, so it takes a line of its own whole rather than
        being cut on the first line, and the stale flag is never cut off.
    """
    lead = f"{code} {safe(symbol, _SYMBOL_CHARS)}"
    shown_name = one_line(name, width)
    stamped = stamp_text(stamp, domain, now)
    inline = _pack((lead, shown_name, stamped), width)
    if len(inline) == 1:
        return inline[0]
    return "\n".join((*_pack((lead, stamped), width), shown_name))


def table_lines(columns: Sequence[Column], width: int) -> tuple[str, ...]:
    """Align a table: the heading line and one line for each row.

    Args:
        columns: The columns, left to right, each with one cell for every row.
        width: The width of a line. Flexible columns share what the others leave: a
            short text keeps its width and the long ones divide the rest evenly.

    Returns:
        The lines, each without trailing blanks. A text cell that does not fit is cut
        with an ellipsis; a figure is never cut, so a line is wider than ``width`` only
        when the figures alone are.
    """
    cleaned = [_cleaned(column) for column in columns]
    widths = _widths(columns, cleaned, width)
    rows = [[column.heading for column in columns], *zip(*cleaned, strict=True)]
    return tuple(_joined(row, widths, columns) for row in rows)


def _pack(parts: Sequence[str], width: int) -> list[str]:
    """Join parts with the header separator, starting a line where one would overflow.

    A line breaks between parts, never inside one, so the stale flag of the stamp is
    never cut off.
    """
    lines: list[str] = []
    for part in parts:
        if lines and len(lines[-1]) + len(_SEPARATOR) + len(part) <= width:
            lines[-1] = f"{lines[-1]}{_SEPARATOR}{part}"
        else:
            lines.append(part)
    return lines


def _cleaned(column: Column) -> tuple[str, ...]:
    if column.flexible:
        return tuple(one_line(cell, MAX_LINE_WIDTH) for cell in column.cells)
    return tuple(NO_VALUE if cell is None else cell for cell in column.cells)


def _widths(
    columns: Sequence[Column], cleaned: Sequence[Sequence[str]], width: int
) -> list[int]:
    widths = [
        max([len(column.heading), *(len(cell) for cell in cells)])
        for column, cells in zip(columns, cleaned, strict=True)
    ]
    flexible = [at for at, column in enumerate(columns) if column.flexible]
    fixed = sum(widths) - sum(widths[at] for at in flexible)
    gaps = COLUMN_GAP * (len(columns) - 1)
    room = max(width - gaps - fixed, _MIN_TEXT_CHARS * len(flexible))
    shares = _shares([widths[at] for at in flexible], room)
    for at, share in zip(flexible, shares, strict=True):
        widths[at] = max(share, len(columns[at].heading))
    return widths


def _shares(naturals: Sequence[int], room: int) -> list[int]:
    """Split ``room`` between text columns: a short one keeps its width."""
    shares = [0] * len(naturals)
    for turn, at in enumerate(sorted(range(len(naturals)), key=naturals.__getitem__)):
        shares[at] = min(naturals[at], room // (len(naturals) - turn))
        room -= shares[at]
    return shares


def _joined(
    cells: Sequence[str], widths: Sequence[int], columns: Sequence[Column]
) -> str:
    fitted = [
        _fitted(cell, width, column)
        for cell, width, column in zip(cells, widths, columns, strict=True)
    ]
    return (" " * COLUMN_GAP).join(fitted).rstrip()


def _fitted(cell: str, width: int, column: Column) -> str:
    text = safe(cell, width) if column.flexible else cell
    return text.rjust(width) if column.right else text.ljust(width)
