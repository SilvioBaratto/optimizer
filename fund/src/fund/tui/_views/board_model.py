"""What the screens of the Macro menu share: a table with a row cursor, as text.

A screen's own model spells its rows (:class:`BoardRow`) and what stands around them
(:class:`BoardText`); :func:`board_lines` puts them in the order they are drawn, with
the cursor's mark, and records which row each drawn line belongs to, so a click can be
answered. A group name is a line of the table itself, never a second pinned heading, so
the one heading stays true however far the rows are scrolled.

This module imports only the standard library and the pure instrument modules, never
Textual.
"""

from __future__ import annotations

import datetime as dt
import math
from collections.abc import Iterator, Sequence
from dataclasses import dataclass

from fund.tui._views.instrument_fresh import Domain, freshness
from fund.tui._views.stored_text import CURSOR_WIDTH, NO_VALUE, stamp_text

__all__ = [
    "BoardLines",
    "BoardRow",
    "BoardText",
    "ChartLabels",
    "board_lines",
    "percent_change",
    "seat_cursor",
    "signed_change",
    "signed_figure",
    "significant_places",
    "stale_note",
]

_CURSOR_MARK = "▸ "
_NO_MARK = " " * CURSOR_WIDTH
_HUNDRED = 100.0
_PERCENT_PLACES = 2
_SMALL_PLACES = 4
_SIGNIFICANT = 4
# Past this a figure is noise, and its column would push the others off the line.
_MOST_PLACES = 12


@dataclass(frozen=True)
class ChartLabels:
    """The words of the chart of one row.

    Attributes:
        heading: What stands over the chart: what it draws, then on a second line when
            that was fetched.
        name: What a sentence about the chart calls it.
        label: The name of the line in the chart's readout.
        unit: The suffix of the chart's figures; empty for none.
        decimals: The decimals the readout spells a figure and its change with, or
            ``None`` for the chart engine's own default.
    """

    heading: str
    name: str
    label: str
    unit: str = ""
    decimals: int | None = None


@dataclass(frozen=True)
class BoardRow:
    """One row a board's cursor can be on.

    Attributes:
        key: What the screen knows the row by; unique on the board.
        line: The row's cells, laid out one row cursor narrower than the line.
        chart: The words of the row's chart, ``None`` for a row that has none.
        title: The name of the group the row opens, drawn above it; empty for none.
        note: A sentence drawn under the row, such as that it is stale; empty for none.
    """

    key: str
    line: str
    chart: ChartLabels | None = None
    title: str = ""
    note: str = ""


@dataclass(frozen=True)
class BoardText:
    """What a board shows.

    Attributes:
        header: The screen's code, what it lists and when that was fetched.
        heading: The column names, which stay above the rows.
        rows: The rows in the order drawn.
        footnote: What the column names stand for; empty for none.
    """

    header: str
    heading: str
    rows: tuple[BoardRow, ...]
    footnote: str = ""


@dataclass(frozen=True)
class BoardLines:
    """A board's table as it is drawn, with the cursor on one row.

    Attributes:
        table: The heading line, then every line of the rows.
        owners: For each line under the heading, the position in ``rows`` of the row a
            click on it opens, or ``None`` for a group name.
        first: The first line under the heading that belongs with the cursor's row.
        last: The last one.
    """

    table: str
    owners: tuple[int | None, ...]
    first: int
    last: int


def _row_lines(
    row: BoardRow, position: int, mark: str
) -> Iterator[tuple[str, int | None]]:
    if row.title:
        yield _NO_MARK + row.title, None
    yield mark + row.line, position
    if row.note:
        yield _NO_MARK * 2 + row.note, position


def board_lines(text: BoardText, cursor: int) -> BoardLines:
    """Lay a board's rows out as the lines of its table.

    Args:
        text: The board.
        cursor: The position in ``text.rows`` of the row to mark; a position no row has
            marks none.

    Returns:
        The lines, the owner of each and the span the cursor's row covers, its group
        name and note included, so both can be kept in view with it.
    """
    lines: list[str] = [_NO_MARK + text.heading]
    owners: list[int | None] = []
    first = last = 0
    for position, row in enumerate(text.rows):
        start = len(owners)
        mark = _CURSOR_MARK if position == cursor else _NO_MARK
        for line, owner in _row_lines(row, position, mark):
            lines.append(line)
            owners.append(owner)
        if position == cursor:
            first, last = start, len(owners) - 1
    return BoardLines("\n".join(lines), tuple(owners), first, last)


def seat_cursor(rows: Sequence[BoardRow], key: str | None, position: int) -> int:
    """Find where the cursor goes on rows that were read again.

    Args:
        rows: The rows now.
        key: The key of the row the cursor was on, or ``None`` before it was on one.
        position: The position it had.

    Returns:
        The position of that row when it is still there, else the same position as far
        as the rows reach; zero when there are none.
    """
    for found, row in enumerate(rows):
        if row.key == key:
            return found
    return max(min(position, len(rows) - 1), 0)


def _difference(latest: float, earlier: float | None) -> float | None:
    if earlier is None or not math.isfinite(latest) or not math.isfinite(earlier):
        return None
    return latest - earlier


def signed_figure(value: float, places: int, grouping: str = "") -> str:
    """Spell a move with its sign.

    Args:
        value: A finite move.
        places: The decimals.
        grouping: The thousands separator, ``,`` or ``_``; empty for none.

    Returns:
        The signed move; one that rounds to nothing has no sign, because ``-0.00``
        would read as a fall.
    """
    if round(value, places) == 0:
        return f"{0.0:.{places}f}"
    return f"{value:+{grouping}.{places}f}"


def significant_places(value: float) -> int:
    """Count the decimals that keep four significant digits of a small figure.

    Args:
        value: The figure.

    Returns:
        At least four and at most twelve; four for zero or a figure that is not finite.
    """
    if not math.isfinite(value) or value == 0:
        return _SMALL_PLACES
    wanted = _SIGNIFICANT - 1 - math.floor(math.log10(abs(value)))
    return min(max(wanted, _SMALL_PLACES), _MOST_PLACES)


def signed_change(latest: float, earlier: float | None, places: int) -> str:
    """Spell how far a figure moved, in its own unit.

    Args:
        latest: The newest figure.
        earlier: The figure it is compared with, or ``None`` when the history does not
            reach that far.
        places: The decimals of the move.

    Returns:
        The signed move, or ``-`` when either figure is missing or not finite.
    """
    move = _difference(latest, earlier)
    return NO_VALUE if move is None else signed_figure(move, places)


def percent_change(latest: float, earlier: float | None) -> str:
    """Spell how far a figure moved, in percent of the earlier one.

    Args:
        latest: The newest figure.
        earlier: The figure it is compared with, or ``None``.

    Returns:
        The signed percent with two decimals, or ``-`` when there is nothing to compare
        with: a missing or non-finite figure, or an earlier one of zero.
    """
    move = _difference(latest, earlier)
    if move is None or not earlier:
        return NO_VALUE
    return f"{signed_figure(move / abs(earlier) * _HUNDRED, _PERCENT_PLACES)}%"


def stale_note(stamp: dt.datetime | None, domain: Domain, now: dt.datetime) -> str:
    """Say when a figure was fetched, if that is longer ago than its domain allows.

    Args:
        stamp: When the figure was fetched, or ``None`` when that is not known.
        domain: How often figures of this kind are fetched.
        now: The current time the age is measured against.

    Returns:
        The fetch day and age with the word ``stale``, or an empty string for a figure
        that is current.
    """
    if not freshness(stamp, domain, now).stale:
        return ""
    return stamp_text(stamp, domain, now, label="fetched")
