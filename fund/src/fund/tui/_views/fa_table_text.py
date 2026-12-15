"""The shared pieces of the FA forward text: aligned tables, figures, titles, headers.

The Estimates and Surprises blocks are plain-text tables. :func:`table_lines` aligns
one, :func:`figure` and :func:`count_text` spell its cells, :func:`titled` names the
currency of the table a block came from and :func:`header_text` builds the pinned line.
No line is wider than :data:`LINE_WIDTH`: a figure too long for its share of the line is
cut, so one absurd stored value can never push a row past the panel.

Text that came from the database (a symbol, a currency) passes through
``instrument_text.safe``; the widget layer draws the lines with Rich markup
interpretation off.

This module imports only the standard library and the pure instrument modules, never
Textual.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from fund.tui._views.fa_text import fetched_text
from fund.tui._views.instrument_format import UnitKind, currency_label, format_value
from fund.tui._views.instrument_text import currency_not_stored, safe

if TYPE_CHECKING:
    import datetime as dt
    from collections.abc import Sequence
    from decimal import Decimal

__all__ = [
    "LINE_WIDTH",
    "NONE_STORED",
    "NO_VALUE",
    "block",
    "count_text",
    "currency_text",
    "figure",
    "header_text",
    "table_lines",
    "titled",
]

# The view of an 80-column terminal is 78 wide and its scroll bar takes two.
LINE_WIDTH = 76
NONE_STORED = "none stored"
NO_VALUE = "-"

_TITLE = "FA"
_SEPARATOR = "  "
_GAP = "  "
_SYMBOL_CHARS = 16
_CURRENCY_CHARS = 8


def figure(value: Decimal | None, unit: UnitKind) -> str:
    """Spell one stored figure bare, without a currency or a missing value's ``None``.

    Args:
        value: The figure, or ``None`` when it is not stored.
        unit: What the figure measures.

    Returns:
        The figure for its unit with no currency, ``-`` when it is missing or not a
        finite number.
    """
    return format_value(value, unit)


def count_text(value: int | None) -> str:
    """Spell a whole count (analysts), never scaled to K or M.

    Args:
        value: The count, or ``None`` when it is not stored.

    Returns:
        The digits, or ``-`` when the count is missing.
    """
    return NO_VALUE if value is None else str(value)


def currency_text(code: str | None) -> str:
    """Name a currency for a title or a header.

    Args:
        code: The currency as the table stores it, or ``None`` or empty for none.

    Returns:
        The currency in words for a minor unit (``pence``), cleaned and cut, or the
        sentence ``currency not stored``.
    """
    if not code:
        return currency_not_stored()
    return safe(currency_label(code), _CURRENCY_CHARS)


def titled(title: str, code: str | None, unit_note: str = "") -> str:
    """Put the currency of a block's table in its title.

    Args:
        title: The block's name.
        code: The currency the table stores, or ``None`` when it stores none.
        unit_note: Words after a stored currency, such as `` per share``.

    Returns:
        ``Revenue (USD)``, ``EPS trend (USD per share)`` or, with no currency,
        ``Revenue (currency not stored)``.
    """
    if not code:
        return f"{title} ({currency_not_stored()})"
    return f"{title} ({currency_text(code)}{unit_note})"


def header_text(
    symbol: str,
    mode: str,
    currency_line: str | None,
    stamp: dt.datetime | None,
    now: dt.datetime,
) -> str:
    """Build the pinned line over the blocks of a forward mode.

    Args:
        symbol: The listing's Yahoo symbol, as given.
        mode: The mode's name.
        currency_line: The currency to show, or ``None`` for a mode whose tables store
            none.
        stamp: When the rows were fetched, or ``None`` when no stamp is known.
        now: The current time, which the age of the rows is measured against.

    Returns:
        ``FA <symbol>  <mode>  <currency>  fetched <age>``, the age flagged ``stale``
        after ten days or when no stamp is known.
    """
    parts = [f"{_TITLE} {safe(symbol, _SYMBOL_CHARS)}", mode]
    if currency_line is not None:
        parts.append(currency_line)
    parts.append(fetched_text(stamp, now))
    return _SEPARATOR.join(parts)


def block(
    title: str,
    headings: Sequence[str],
    rows: Sequence[Sequence[str]],
    *,
    has_data: bool,
) -> tuple[str, ...]:
    """Lay one block out: its title and its table, or its title and ``none stored``.

    Args:
        title: The block's title line.
        headings: The column headings; the first is the label column.
        rows: The cells of each row, one per heading.
        has_data: Whether the stored table has any row; without one the rows are all
            dashes and say less than ``none stored`` does.

    Returns:
        The lines of the block.
    """
    if not has_data:
        return (title, NONE_STORED)
    return (title, *table_lines(headings, rows))


def table_lines(
    headings: Sequence[str], rows: Sequence[Sequence[str]]
) -> tuple[str, ...]:
    """Align the cells of a table: the first column left, the others right.

    Args:
        headings: The column headings; the first is the label column.
        rows: The cells of each row, one per heading.

    Returns:
        The heading line and one line for each row, none wider than
        :data:`LINE_WIDTH`.
    """
    label_width = max(len(line[0]) for line in (headings, *rows))
    columns = len(headings) - 1
    share = (LINE_WIDTH - label_width - len(_GAP) * columns) // columns
    shown = [
        [
            line[0],
            *(
                safe(cell, max(share, len(heading)))
                for cell, heading in zip(line[1:], headings[1:], strict=True)
            ),
        ]
        for line in rows
    ]
    widths = [
        max(len(line[at]) for line in (headings, *shown)) for at in range(columns + 1)
    ]
    return tuple(_joined(line, widths) for line in (headings, *shown))


def _joined(cells: Sequence[str], widths: Sequence[int]) -> str:
    label = cells[0].ljust(widths[0])
    figures = (
        cell.rjust(width) for cell, width in zip(cells[1:], widths[1:], strict=True)
    )
    return _GAP.join((label, *figures)).rstrip()
