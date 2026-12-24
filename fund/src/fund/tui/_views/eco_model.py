"""The text of the ECO screen: the economic series as one grouped table.

:func:`build_eco_text` lays the series of ``eco_catalogue`` out with the levels read
for them: the latest value with its unit and observation date, and how far it moved
since the observation before and since a year earlier, in the series' own unit. A
series with nothing stored keeps its row, with ``-`` for every figure. A series whose
fetch is older than its domain allows (four days for a daily one, forty for a monthly
one) says so on a line under its row.

A narrow panel spells the units shorter rather than cutting a name or a figure.

This module imports only the standard library and the pure instrument modules, never
Textual.
"""

from __future__ import annotations

import datetime as dt
from collections.abc import Sequence
from typing import TYPE_CHECKING

from fund.tui._views.board_model import (
    BoardRow,
    BoardText,
    ChartLabels,
    signed_change,
    stale_note,
)
from fund.tui._views.eco_catalogue import (
    ANNUAL_CHANGE,
    DOLLAR_INDEX,
    FLAG,
    INDEX,
    PERCENT,
    POINTS,
    SERIES,
    TREND_INDEX,
    SeriesInfo,
)
from fund.tui._views.instrument_format import UnitKind, format_value
from fund.tui._views.instrument_fresh import Domain
from fund.tui._views.stored_text import (
    CURSOR_WIDTH,
    LINE_WIDTH,
    NO_VALUE,
    Column,
    bounded_width,
    stamp_text,
    table_lines,
)

if TYPE_CHECKING:
    from portopt_db.macro_views import SeriesLevel

__all__ = ["build_eco_text"]

_TITLE = "ECO  economic series"
_FOOTNOTE = "chg: since the previous observation  1y chg: since a year earlier"
# From this width the longest name and the longest unit fit beside the figures.
_FULL_UNIT_WIDTH = 90
_SHORT_UNITS = {
    PERCENT: PERCENT,
    INDEX: INDEX,
    DOLLAR_INDEX: INDEX,
    TREND_INDEX: "100=trend",
    POINTS: "pct points",
    FLAG: FLAG,
    ANNUAL_CHANGE: "% annual",
}
_PLACES = 2
_PERCENT_SIGN = "%"


def build_eco_text(
    levels: Sequence[SeriesLevel], now: dt.datetime, width: int = LINE_WIDTH
) -> BoardText:
    """Lay the economic series out as the board's header, column names and rows.

    Args:
        levels: The stored level of each series that has one, in any order.
        now: The current time the age of each fetch is measured against.
        width: The width of a line, from ``stored_text.layout_width``; a value outside
            the bounds of the instrument screens is brought inside them.

    Returns:
        One row for every series of the catalogue, keyed by series id, the first of each
        group titled with the group's name; no rows at all when no series has a level.
    """
    stored = {level.series_id: level for level in levels}
    if not stored:
        return BoardText(_TITLE, "", ())
    line_width = bounded_width(width)
    lines = table_lines(_columns(stored, line_width), line_width - CURSOR_WIDTH)
    rows = tuple(
        _row(position, lines[position + 1], stored, now)
        for position in range(len(SERIES))
    )
    return BoardText(_header(levels, now), lines[0], rows, _FOOTNOTE)


def _spell(value: float, info: SeriesInfo) -> str:
    kind = UnitKind.UNKNOWN if info.unit == FLAG else UnitKind.RATIO
    return format_value(value, kind)


def _move(level: SeriesLevel, earlier: float | None, info: SeriesInfo) -> str:
    places = 0 if info.unit == FLAG else _PLACES
    return signed_change(level.latest, earlier, places)


def _cells(info: SeriesInfo, level: SeriesLevel | None) -> tuple[str, str, str, str]:
    """The latest value, its date and its two moves."""
    if level is None:
        return NO_VALUE, NO_VALUE, NO_VALUE, NO_VALUE
    return (
        _spell(level.latest, info),
        level.date.isoformat(),
        _move(level, level.previous, info),
        _move(level, level.year_ago, info),
    )


def _columns(stored: dict[str, SeriesLevel], line_width: int) -> tuple[Column, ...]:
    values, dates, moves, years = zip(
        *(_cells(info, stored.get(info.series_id)) for info in SERIES), strict=True
    )
    units = tuple(
        info.unit if line_width >= _FULL_UNIT_WIDTH else _SHORT_UNITS[info.unit]
        for info in SERIES
    )
    return (
        Column("series", tuple(info.name for info in SERIES), flexible=True),
        Column("latest", values, right=True),
        Column("unit", units),
        Column("date", dates),
        Column("chg", moves, right=True),
        Column("1y chg", years, right=True),
    )


def _domain(info: SeriesInfo) -> Domain:
    return Domain.DAILY if info.daily else Domain.MONTHLY


def _header(levels: Sequence[SeriesLevel], now: dt.datetime) -> str:
    """Say when the series were last fetched, judged as the newest of them is."""
    fetches = [
        (level.updated_at, level.series_id)
        for level in levels
        if level.updated_at is not None
    ]
    newest, domain = None, Domain.DAILY
    if fetches:
        newest, series_id = max(fetches)
        domain = next(_domain(info) for info in SERIES if info.series_id == series_id)
    return f"{_TITLE}  {stamp_text(newest, domain, now, label='fetched')}"


def _chart(
    info: SeriesInfo, level: SeriesLevel | None, now: dt.datetime
) -> ChartLabels:
    stamp = None if level is None else level.updated_at
    fetched = stamp_text(stamp, _domain(info), now, label="fetched")
    return ChartLabels(
        heading=f"{info.name} ({info.series_id}), {info.unit}\n{fetched}",
        name=info.name,
        label=info.series_id,
        unit=_PERCENT_SIGN if info.unit == PERCENT else "",
    )


def _row(
    position: int, line: str, stored: dict[str, SeriesLevel], now: dt.datetime
) -> BoardRow:
    info = SERIES[position]
    level = stored.get(info.series_id)
    opens_group = position == 0 or SERIES[position - 1].group != info.group
    note = ""
    # A series with nothing stored has no fetch to be late.
    if level is not None:
        note = stale_note(level.updated_at, _domain(info), now)
    return BoardRow(
        info.series_id,
        line,
        _chart(info, level, now),
        title=info.group if opens_group else "",
        note=note,
    )
