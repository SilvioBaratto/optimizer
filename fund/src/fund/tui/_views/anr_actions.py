"""The rating-change table of the ANR screen: one page of changes laid out in columns.

:func:`actions_table` sizes the columns from what the page holds, so on a wide panel the
table stays compact and left-aligned instead of spreading its columns across the
terminal. The date is fixed, the action and the grades are as wide as their longest
text, and the firm takes what is left up to a cap.

Text that came from the database passes through ``instrument_text.safe`` after its line
breaks are folded to spaces, so a firm name cannot add a row to the table; Rich markup
is left in as literal characters.

This module imports only the standard library and the pure instrument modules, never
Textual.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from fund.tui._views.instrument_text import safe

if TYPE_CHECKING:
    from collections.abc import Iterable, Sequence

    from portopt_db.instrument_views import AnalystAction

__all__ = ["MAX_TABLE_WIDTH", "actions_table", "one_line"]

# Past this the eye loses the row between the firm and its action.
MAX_TABLE_WIDTH = 90

_NO_VALUE = "-"
_DATE_WIDTH = 10
_ACTION_WIDTH = 10
_COLUMN_GAP = 2
_FIRM_CAP = 36
# Grades are longer than firm names ("Market Perform -> Outperform"), so on a narrow
# panel they may take most of what the date and the action leave.
_GRADES_SHARE_PERCENT = 60
_GRADES_SEPARATOR = " -> "
_DATE_HEADING = "date"
_FIRM_HEADING = "firm"
_GRADES_HEADING = "from -> to"
_ACTION_HEADING = "action"
_HEADINGS = (_DATE_HEADING, _FIRM_HEADING, _GRADES_HEADING, _ACTION_HEADING)
# One gap between each pair of neighbouring columns.
_GAPS_WIDTH = (len(_HEADINGS) - 1) * _COLUMN_GAP
_ACTION_WORDS = {
    "up": "upgrade",
    "down": "downgrade",
    "init": "initiated",
    "main": "maintained",
    "reit": "reiterated",
}


@dataclass(frozen=True)
class _Columns:
    """The widths of the two columns that share what the date and the action leave."""

    firm: int
    grades: int


def one_line(text: str | None, limit: int) -> str:
    """Make one line of stored text: line breaks become spaces, controls are removed.

    Args:
        text: The stored text, or ``None``.
        limit: The most characters to show, the ellipsis included.

    Returns:
        The text as ``instrument_text.safe`` returns it, after its whitespace is folded.
    """
    return safe(None if text is None else " ".join(text.split()), limit)


def actions_table(shown: Sequence[AnalystAction], width: int) -> str:
    """Lay the rating changes of one page out as a table.

    Args:
        shown: The changes of the page, newest first.
        width: The width of a text line; the table is never wider than
            :data:`MAX_TABLE_WIDTH` however wide this is.

    Returns:
        The column names and one row for each change, or ``-`` for no change. Text that
        does not fit its column is cut with an ellipsis, the action is never cut.
    """
    if not shown:
        return _NO_VALUE
    columns = _columns(shown, width)
    header = _line(*_HEADINGS, columns)
    return "\n".join([header, *(_row(change, columns) for change in shown)])


def _columns(shown: Sequence[AnalystAction], width: int) -> _Columns:
    action = _widest(_ACTION_HEADING, (_action_word(change.action) for change in shown))
    room = min(width, MAX_TABLE_WIDTH) - _DATE_WIDTH - action - _GAPS_WIDTH
    wanted = _widest(_GRADES_HEADING, (_whole_grades(change) for change in shown))
    grades = min(wanted, room * _GRADES_SHARE_PERCENT // 100)
    return _Columns(firm=min(_FIRM_CAP, room - grades), grades=grades)


def _widest(heading: str, texts: Iterable[str]) -> int:
    return max([len(heading), *(len(text) for text in texts)])


def _whole_grades(change: AnalystAction) -> str:
    before = one_line(change.from_grade, MAX_TABLE_WIDTH)
    after = one_line(change.to_grade, MAX_TABLE_WIDTH)
    return f"{before}{_GRADES_SEPARATOR}{after}"


def _row(change: AnalystAction, columns: _Columns) -> str:
    before, after = _fit_pair(
        change.from_grade, change.to_grade, columns.grades - len(_GRADES_SEPARATOR)
    )
    return _line(
        change.action_date.isoformat(),
        one_line(change.firm, columns.firm),
        f"{before}{_GRADES_SEPARATOR}{after}",
        _action_word(change.action),
        columns,
    )


def _line(day: str, firm: str, grades: str, action: str, columns: _Columns) -> str:
    gap = " " * _COLUMN_GAP
    return (
        f"{day:<{_DATE_WIDTH}}{gap}{firm:<{columns.firm}}{gap}"
        f"{grades:<{columns.grades}}{gap}{action}"
    ).rstrip()


def _action_word(code: str | None) -> str:
    word = None if code is None else _ACTION_WORDS.get(code)
    return word or one_line(code, _ACTION_WIDTH)


def _fit_pair(first: str | None, second: str | None, room: int) -> tuple[str, str]:
    """Cut two grades to share ``room``; a short one leaves its slack to the other."""
    left, right = one_line(first, room), one_line(second, room)
    if len(left) + len(right) <= room:
        return left, right
    half = room // 2
    if len(left) <= half:
        return left, one_line(second, room - len(left))
    if len(right) <= room - half:
        return one_line(first, room - len(right)), right
    return one_line(first, half), one_line(second, room - half)
