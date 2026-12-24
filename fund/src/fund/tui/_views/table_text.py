"""How the TABLE function spells sizes, row counts, filters and clipped text.

The list and the grid both show a table's row count, and both cut long text to fit, so
the spelling lives here once; so does the wording of a filter, which the filter dialog
and the grid's filter line share. This imports only the standard library,
``fund.text_safety`` (itself standard library only) and ``portopt_db.table_browser``
(also standard library only).
"""

from __future__ import annotations

from portopt_db.table_browser import ColumnFilter, FilterOp, TableInfo

from fund.text_safety import strip_control

__all__ = [
    "OP_WORDS",
    "UNKNOWN",
    "clip",
    "estimate_text",
    "filter_text",
    "one_line",
    "rows_text",
    "size_text",
]

UNKNOWN = "unknown"

# What the filter dialog lists, in the words a person would say it.
OP_WORDS: dict[FilterOp, str] = {
    FilterOp.EQUALS: "equals",
    FilterOp.LESS: "is less than",
    FilterOp.LESS_EQUAL: "is at most",
    FilterOp.GREATER: "is greater than",
    FilterOp.GREATER_EQUAL: "is at least",
    FilterOp.PREFIX: "starts with",
    FilterOp.CONTAINS: "contains",
    FilterOp.IS_NULL: "is empty",
}
# What the filter line shows, short enough for several filters to share a row.
_OP_SYMBOLS: dict[FilterOp, str] = {
    **OP_WORDS,
    FilterOp.EQUALS: "=",
    FilterOp.LESS: "<",
    FilterOp.LESS_EQUAL: "≤",
    FilterOp.GREATER: ">",
    FilterOp.GREATER_EQUAL: "≥",
}
_FILTER_VALUE_CHARS = 24
# Two quote characters, as a cell spells an empty string, so a filter on "" is not
# mistaken for one with no value.
_EMPTY_VALUE = '""'
# A filter shows in a one-line button, so a line break in its value would break it.
_ONE_LINE = str.maketrans({"\n": " ", "\t": " "})
_ELLIPSIS = "…"
_THOUSAND = 1_000
_MILLION = 1_000_000
_KIBI = 1_024
_SIZE_UNITS = ("B", "kB", "MB", "GB", "TB")
_BYTE_UNIT = 0
# From ten up a size reads as a whole number (``10 GB``); below it one decimal keeps
# ``1.5 kB`` apart from ``2 kB``.
_WHOLE_NUMBER_FROM = 10


def estimate_text(rows: int) -> str:
    """Spell a planner estimate as ``~33.0M``, ``~756k`` or ``~412``.

    Args:
        rows: The estimated row count, never negative.

    Returns:
        The estimate, always starting with ``~`` because it is one.
    """
    thousands = round(rows / _THOUSAND)
    if thousands >= _THOUSAND:
        return f"~{rows / _MILLION:.1f}M"
    if rows >= _THOUSAND:
        return f"~{thousands}k"
    return f"~{rows}"


def rows_text(info: TableInfo, exact: int | None) -> str:
    """Spell a table's row count: the estimate, else the exact count, else ``unknown``.

    Args:
        info: The table's list entry, whose estimate is ``None`` or negative when the
            planner has none.
        exact: The count read exactly for a table without an estimate, or ``None``.

    Returns:
        The text for a Rows cell.
    """
    if info.estimated_rows is not None and info.estimated_rows >= 0:
        return estimate_text(info.estimated_rows)
    return UNKNOWN if exact is None else f"{exact:,}"


def size_text(size_bytes: int) -> str:
    """Spell a size on disk with binary units, as ``64 kB``, ``812 MB`` or ``10 GB``.

    Args:
        size_bytes: The size in bytes; a negative size reads as zero.

    Returns:
        The size with its unit.
    """
    value = float(max(size_bytes, 0))
    unit = _BYTE_UNIT
    # Rounding first keeps 1023.9 kB from showing as ``1024 kB``.
    while round(value) >= _KIBI and unit < len(_SIZE_UNITS) - 1:
        value /= _KIBI
        unit += 1
    if value >= _WHOLE_NUMBER_FROM or unit == _BYTE_UNIT:
        number = f"{value:.0f}"
    else:
        number = f"{value:.1f}".removesuffix(".0")
    return f"{number} {_SIZE_UNITS[unit]}"


def clip(text: str, limit: int) -> str:
    """Cut ``text`` to at most ``limit`` characters, ending in an ellipsis if cut.

    Args:
        text: The text to fit.
        limit: The most characters to keep, ellipsis included.

    Returns:
        ``text`` itself when it fits.
    """
    if len(text) <= limit:
        return text
    return text[: limit - len(_ELLIPSIS)] + _ELLIPSIS


def one_line(text: str) -> str:
    """Make text from the catalog fit one row: escapes removed, line breaks as spaces.

    Args:
        text: A table, column or value nobody here wrote.

    Returns:
        The text, still to be drawn literally, never parsed as markup.
    """
    return strip_control(text).translate(_ONE_LINE)


def filter_text(condition: ColumnFilter, shown_value: str | None = None) -> str:
    """Spell one filter on one line, as ``price > 10`` or ``rank is empty``.

    The column and the value are text nobody here wrote, so terminal escapes are
    removed and line breaks become spaces; a value past 24 characters is cut.

    Args:
        condition: The filter to spell.
        shown_value: What to spell in place of the filter's value, such as the ticker
            of an instrument id; ``None`` spells the value itself.

    Returns:
        The line, which still has to be drawn literally, never parsed as markup.
    """
    column = one_line(condition.column)
    symbol = _OP_SYMBOLS[condition.op]
    if condition.value is None:
        return f"{column} {symbol}"
    value = one_line(condition.value if shown_value is None else shown_value)
    return f"{column} {symbol} {clip(value, _FILTER_VALUE_CHARS) or _EMPTY_VALUE}"
