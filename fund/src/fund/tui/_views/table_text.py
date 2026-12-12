"""How the TABLE function spells sizes, row counts and clipped text.

The list and the grid both show a table's row count, and both cut long text to fit, so
the spelling lives here once. This imports only the standard library and
``portopt_db.table_browser`` (itself standard library only).
"""

from __future__ import annotations

from portopt_db.table_browser import TableInfo

__all__ = ["UNKNOWN", "clip", "estimate_text", "rows_text", "size_text"]

UNKNOWN = "unknown"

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
