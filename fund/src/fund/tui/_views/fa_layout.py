"""The cells of the FA grid: a stored statement table laid out for a given width.

:func:`build_layout` puts the rows of a statement or valuation table in reading order,
spells each figure for its unit, and decides how many period columns fit the width
without a horizontal scroll bar. It is pure, so every rule about units, missing values,
labels and widths is decided without a terminal; the grid widget only draws the strings.

A label is cut to the label column through ``instrument_text.safe``, so terminal escapes
are removed and Rich markup stays as the literal characters it is; the widget layer
draws the strings with markup interpretation off.

This module imports only the standard library and the pure instrument modules, never
Textual.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from fund.tui._views.instrument_format import format_value
from fund.tui._views.instrument_text import safe, unit_not_known
from fund.tui._views.statement_catalogue import OTHER_SECTION, arrange

if TYPE_CHECKING:
    from collections.abc import Sequence

    from portopt_db.instrument_views import StatementTable

    from fund.tui._views.statement_catalogue import ArrangedRow

__all__ = [
    "GAP",
    "LABEL_HEADING",
    "MIN_PERIODS",
    "NOTE_HEADING",
    "SCROLLBAR_COLUMNS",
    "GridLayout",
    "GridLine",
    "build_layout",
]

# The vertical scroll bar of the grid takes these columns once the rows outgrow it.
SCROLLBAR_COLUMNS = 2
# Cells carry no padding of their own; this is the one blank column kept before every
# period and note column, which a right-aligned cell wider than its text provides.
GAP = 1
# At 80 columns a terminal still shows this many periods when they fit beside a label.
MIN_PERIODS = 4
LABEL_HEADING = "Line item"
NOTE_HEADING = "Note"

# The label column keeps room for the longest catalogued valuation label, so the two
# "Enterprise Value/..." lines stay apart.
_MIN_LABEL = 24
_PREFERRED_LABEL = 34
_MAX_LABEL = 40
_FLOOR_LABEL = 4
# A longer figure is cut, so one absurd stored value cannot push every other period out
# of the grid.
_MAX_CELL = 16
_CURRENT = "Current"


@dataclass(frozen=True)
class GridLine:
    """One row of the grid.

    Attributes:
        label: The line item, cut to the label column.
        cells: One spelled figure for each shown period; empty strings on a heading.
        note: The trailing note of a row whose unit is not known, else empty.
        heading: Whether this is a dim heading row and not a line item.
        source: The stored row behind a line item with its unit, so a row the user
            selects can be charted over every loaded period, not only the shown ones;
            ``None`` on a heading row.
    """

    label: str
    cells: tuple[str, ...]
    note: str
    heading: bool
    source: ArrangedRow | None = None


@dataclass(frozen=True)
class GridLayout:
    """A statement table laid out for one width.

    Attributes:
        label_width: Characters of the label column.
        headings: The heading of each shown period, newest first.
        widths: The width of each shown period column, never below its heading.
        note_width: Characters of the trailing note column, ``0`` when there is none.
        lines: The rows, catalogued line items first, then a heading and the rows whose
            unit is not known.
    """

    label_width: int
    headings: tuple[str, ...]
    widths: tuple[int, ...]
    note_width: int
    lines: tuple[GridLine, ...]


def build_layout(table: StatementTable, available: int) -> GridLayout:
    """Lay a stored statement or valuation table out for a width.

    Args:
        table: The stored table; its rows are given in any order.
        available: Characters the grid may use, its scroll bar already taken off.

    Returns:
        The layout. At least :data:`MIN_PERIODS` periods are shown when they fit beside
        a label of 24 characters, more while the label keeps up to 34, and the label
        column takes what is left, up to the longest label. No row is wider than
        ``available`` unless even one period does not fit.
    """
    arranged = arrange(table.kind, table.rows)
    headings = _period_headings(table)
    spelled = [_spell_row(row, table) for row in arranged]
    has_unknown = any(not row.known for row in arranged)
    labels = [safe(row.row.line_item, _MAX_LABEL) for row in arranged]
    longest = max((len(label) for label in labels), default=0)
    if has_unknown:
        longest = max(longest, len(_other_heading()))
    natural = _natural_widths(headings, spelled)
    count = _periods_shown(available, longest, natural)
    widths = tuple(natural[:count])
    used = sum(width + GAP for width in widths)
    label_width = max(_FLOOR_LABEL, min(longest, available - used))
    spare = available - label_width - used
    note_width = len(unit_not_known())
    if not has_unknown or spare < note_width + GAP:
        note_width = 0
    lines = _lines(arranged, labels, spelled, count, label_width, note_width)
    return GridLayout(label_width, headings[:count], widths, note_width, lines)


def _other_heading() -> str:
    return f"{OTHER_SECTION} ({unit_not_known()})"


def _period_headings(table: StatementTable) -> tuple[str, ...]:
    return tuple(
        f"{_CURRENT} {period.isoformat()}"
        if period == table.current_date
        else period.isoformat()
        for period in table.periods
    )


def _spell_row(row: ArrangedRow, table: StatementTable) -> tuple[str, ...]:
    values = row.row.values
    return tuple(
        safe(
            format_value(
                values[index] if index < len(values) else None,
                row.unit,
                table.currency,
            ),
            _MAX_CELL,
        )
        for index in range(len(table.periods))
    )


def _natural_widths(
    headings: Sequence[str], spelled: Sequence[tuple[str, ...]]
) -> list[int]:
    return [
        max([len(heading), *(len(cells[index]) for cells in spelled)])
        for index, heading in enumerate(headings)
    ]


def _count_that_fit(room: int, widths: Sequence[int]) -> int:
    count = 0
    for width in widths:
        if room < width + GAP:
            break
        room -= width + GAP
        count += 1
    return count


def _periods_shown(available: int, longest: int, widths: Sequence[int]) -> int:
    """Choose how many periods to show beside a label of the longest line item.

    The label is kept to its preferred width while that costs no period past the
    minimum, so a wide terminal reads the whole label and a narrow one the periods.
    """
    preferred = _count_that_fit(available - min(longest, _PREFERRED_LABEL), widths)
    floor = _count_that_fit(available - min(longest, _MIN_LABEL), widths)
    return min(len(widths), max(preferred, min(floor, MIN_PERIODS), 1))


def _lines(
    arranged: Sequence[ArrangedRow],
    labels: Sequence[str],
    spelled: Sequence[tuple[str, ...]],
    count: int,
    label_width: int,
    note_width: int,
) -> tuple[GridLine, ...]:
    lines: list[GridLine] = []
    heading_shown = False
    for row, label, cells in zip(arranged, labels, spelled, strict=True):
        if not row.known and not heading_shown:
            heading = safe(_other_heading(), label_width)
            lines.append(GridLine(heading, ("",) * count, "", heading=True))
            heading_shown = True
        note = unit_not_known() if note_width and not row.known else ""
        lines.append(
            GridLine(
                safe(label, label_width), cells[:count], note, heading=False, source=row
            )
        )
    return tuple(lines)
