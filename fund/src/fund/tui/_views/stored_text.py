"""The text pieces the stored-data list screens share: header, rule, stamp and table.

``HDS``, ``INS`` and the screens after them each pin a header over blocks, name every
block with a rule and align a table of stored rows. This module holds those pieces so
every rule about stamps, long names, shares above 100 percent and column widths is
decided once and tested without a terminal; a screen only chooses its columns.

A table shrinks its text columns to fit the line and never cuts a figure: a number
cut to fit would print a different number. Text that came from the database is folded
to one line and passes through ``instrument_text.safe``; a figure cell keeps its width
but loses its control characters too, because its unit can be stored text. Rich markup
is left in as literal characters and the widget layer draws the lines with markup
interpretation off.

This module imports only the standard library and the pure instrument and table text
modules, never Textual.
"""

from __future__ import annotations

import datetime as dt
import math
import textwrap
from dataclasses import dataclass
from decimal import Decimal
from typing import TYPE_CHECKING

from fund.tui._views.anr_actions import one_line
from fund.tui._views.anr_model import LINE_WIDTH, MAX_LINE_WIDTH, layout_width
from fund.tui._views.instrument_format import UnitKind, format_value
from fund.tui._views.instrument_fresh import Domain, age_text, freshness
from fund.tui._views.instrument_text import safe
from fund.tui._views.table_text import one_line as uncut_line

if TYPE_CHECKING:
    from collections.abc import Sequence

__all__ = [
    "COLUMN_GAP",
    "CURSOR_WIDTH",
    "LINE_WIDTH",
    "MAX_LINE_WIDTH",
    "NO_VALUE",
    "OVER_WHOLE_NOTE",
    "Column",
    "bounded_width",
    "header_text",
    "is_over_whole",
    "layout_width",
    "link_text",
    "over_footnote",
    "rule",
    "share_cells",
    "stamp_text",
    "table_lines",
    "with_cursor",
    "wrap_text",
]

NO_VALUE = "-"
# A share above 100 percent is a source artefact: shown as stored, never corrected.
OVER_WHOLE_NOTE = "over 100% as stored"
COLUMN_GAP = 2
# The room a screen with a row cursor keeps in front of its table for the mark, so the
# table is laid out one cursor narrower than the line.
CURSOR_WIDTH = 2

_CURSOR_MARK = "▸ "
_NO_MARK = " " * CURSOR_WIDTH
_OVER_MARK = "*"
_WHOLE = 1
_LINK_LEAD = "link  "
# Far above any real address; the bound keeps a hostile stored link from filling a pane,
# not from being read.
_URL_CHARS = 2_000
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
    label: str = "updated",
    note: str | None = None,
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
        label: The word before the stamp's day, ``updated`` unless the stamp is of
            another kind, such as ``fetched``.
        note: A short text of the screen's own, shown after the stamp, such as the date
            of the newest article; ``None`` for none. It is made by the screen from
            figures, so it is not cut.

    Returns:
        One line, or two when the name does not fit beside the rest: the name is the
        only part of unbounded length, so it takes a line of its own whole rather than
        being cut on the first line, and the stale flag is never cut off.
    """
    lead = f"{code} {safe(symbol, _SYMBOL_CHARS)}"
    shown_name = one_line(name, width)
    tail = [stamp_text(stamp, domain, now, label)]
    if note is not None:
        tail.append(note)
    inline = _pack((lead, shown_name, *tail), width)
    if len(inline) == 1:
        return inline[0]
    return "\n".join((*_pack((lead, *tail), width), shown_name))


def is_over_whole(fraction: Decimal | float | None) -> bool:
    """Say whether a stored share is above 100 percent.

    Args:
        fraction: The share as stored (``1.2`` is 120 %), or ``None``.

    Returns:
        ``True`` only for a finite value above one.
    """
    if fraction is None:
        return False
    if isinstance(fraction, Decimal):
        return fraction.is_finite() and fraction > _WHOLE
    return math.isfinite(fraction) and fraction > _WHOLE


def share_cells(fractions: Sequence[Decimal | float | None]) -> tuple[str, ...]:
    """Spell a column of stored shares as percent, marking those above 100 percent.

    Args:
        fractions: The shares, one for each row of the column.

    Returns:
        One cell for each share, ``-`` for one that is not stored. A share above 100
        percent carries ``*``, which :func:`over_footnote` explains.
    """
    marked = any(is_over_whole(fraction) for fraction in fractions)
    cells = []
    for fraction in fractions:
        cell = format_value(fraction, UnitKind.PERCENT)
        if is_over_whole(fraction):
            cell += _OVER_MARK
        elif marked:
            # A blank where the marker would be keeps the percent signs in one column.
            cell += " "
        cells.append(cell)
    return tuple(cells)


def over_footnote(fractions: Sequence[Decimal | float | None]) -> str:
    """Explain the mark :func:`share_cells` puts on a share above 100 percent.

    Args:
        fractions: The shares of the column.

    Returns:
        The footnote, or an empty string when no share carries the mark.
    """
    if not any(is_over_whole(fraction) for fraction in fractions):
        return ""
    return f"{_OVER_MARK} {OVER_WHOLE_NOTE}"


def with_cursor(lines: Sequence[str], row: int) -> tuple[str, ...]:
    """Put the row cursor's mark in front of a table.

    Args:
        lines: The table as :func:`table_lines` made it: the heading line, then one line
            for each row. It must have been laid out :data:`CURSOR_WIDTH` narrower than
            the line, which is the room the mark takes.
        row: The zero-based row the cursor is on; a row that does not exist marks none.

    Returns:
        The same lines, each in front of a mark column: ``▸`` on the cursor's row and
        blanks on every other line, the heading included.
    """
    at = row + 1
    return tuple(
        (_CURSOR_MARK if number == at and row >= 0 else _NO_MARK) + line
        for number, line in enumerate(lines)
    )


def link_text(url: str | None, width: int, missing: str) -> str:
    """Spell a stored link as plain text, which is never opened.

    Args:
        url: The stored address, or ``None`` for none.
        width: The width of a line.
        missing: The sentence for a screen whose row has no link.

    Returns:
        ``link  <url>`` folded to one line, stripped of control characters, cut at a
        bound and wrapped to the width, a word longer than the line broken at it; the
        sentence ``missing`` for no address or a blank one.
    """
    if url is None or not url.strip():
        return missing
    return "\n".join(wrap_text(_LINK_LEAD + one_line(url, _URL_CHARS), width))


def wrap_text(text: str, width: int) -> tuple[str, ...]:
    """Fold text to lines of at most ``width`` characters, keeping its paragraphs.

    Args:
        text: Plain text; a line feed ends a paragraph and a blank line stays blank.
        width: The most characters in a line.

    Returns:
        The lines. A word longer than the line, such as a URL, is broken at the width
        instead of overflowing it, and empty text is one empty line.
    """
    lines: list[str] = []
    for paragraph in text.split("\n"):
        wrapped = textwrap.wrap(
            paragraph, max(width, 1), break_long_words=True, break_on_hyphens=False
        )
        lines.extend(wrapped or [""])
    return tuple(lines)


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
    # Not ``one_line``: it trims, and a caller pads a figure with blanks to line it up.
    return tuple(
        NO_VALUE if cell is None else uncut_line(cell) for cell in column.cells
    )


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
