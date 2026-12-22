"""The text of the CAL screen: one market-wide calendar window as a header and table.

:func:`build_cal_page` lays one page of a stored calendar window out as plain text with
a row cursor and names the tickers a click may follow. Every rule about the windows, the
columns of the four calendars, the paging, the cap sentence, the empty window, missing
values and widths is decided here without a terminal; the view only draws the strings
and keeps what the user chose (:class:`CalState`).

A calendar names companies by Yahoo's own ticker, which is not always a listing of the
instrument universe, so this module only reports the ticker of each row; whether it is a
stored listing is asked when the user clicks it. An economic release names no company
and has no ticker. EPS figures are per share with no currency (none is stored) and the
surprise is already in percent points; ``actual`` and ``prior`` of an economic release
are Yahoo's text, with its own unit, and are shown as stored.

Text that came from the database passes through ``anr_actions.one_line``, which folds
its line breaks to spaces and removes its control characters. Rich markup is left in as
literal characters and the widget layer draws the lines with markup interpretation off.

This module imports only the standard library and the pure instrument modules, never
Textual.
"""

from __future__ import annotations

import dataclasses
import datetime as dt
from dataclasses import dataclass
from enum import Enum
from typing import TYPE_CHECKING, cast

from portopt_db.stored_views import CALENDAR_MAX_DAYS, CalendarKind, EconomicCalendarRow

from fund.tui._views.anr_actions import one_line
from fund.tui._views.instrument_format import UnitKind, format_value
from fund.tui._views.instrument_fresh import Domain
from fund.tui._views.instrument_text import currency_not_stored
from fund.tui._views.list_paging import (
    PAGE_SIZE,
    clamp_page,
    page_count,
    page_slice,
    page_status,
)
from fund.tui._views.stored_text import (
    CURSOR_WIDTH,
    NO_VALUE,
    Column,
    bounded_width,
    rule,
    stamp_text,
    table_lines,
    with_cursor,
)

if TYPE_CHECKING:
    from collections.abc import Sequence

    from portopt_db.stored_views import (
        CalendarRow,
        CalendarView,
        EarningsCalendarRow,
        IpoCalendarRow,
        SplitCalendarRow,
    )

__all__ = [
    "CALENDARS",
    "CALENDAR_LABELS",
    "PAGER_CONTROLS_WIDTH",
    "WINDOWS",
    "CalPage",
    "CalState",
    "Window",
    "build_cal_page",
    "kind_chip_text",
    "lookup_failed",
    "not_in_universe",
    "read_message",
    "window_chip_text",
    "window_dates",
]

_CODE = "CAL"
# The calendars are refreshed by the weekly sweep, so ten days is the point where the
# stored rows are called stale.
_STAMP_DOMAIN = Domain.WEEKLY
_SEPARATOR = "  "
_NO_ROWS = "no rows"
_EPS_NOTE = f"EPS {currency_not_stored()}"
_READING = "reading the calendar…"
_UNREADABLE = "could not read the calendar; press Reload (r)"
# Yahoo tickers are a few characters long; this bounds what a stored one can stretch a
# sentence to.
_TICKER_CHARS = 32
_CHOSEN_MARK = "● "
_NO_MARK = "  "
_WEEK_DAYS = 7
# What the pager's ``Previous (p)`` and ``Next (n)`` buttons and the status's own
# padding take of a line; the status gets the rest, and one that is longer wraps and
# leaves its last words alone on a second row.
PAGER_CONTROLS_WIDTH = 27
_CAP_ADVICE = "; narrow window"

CALENDAR_LABELS: dict[CalendarKind, str] = {
    CalendarKind.EARNINGS: "Earnings",
    CalendarKind.IPO: "IPO",
    CalendarKind.SPLITS: "Splits",
    CalendarKind.ECONOMIC: "Economic",
}
# The chips, left to right: the keys 1 to 4.
CALENDARS: tuple[CalendarKind, ...] = tuple(CALENDAR_LABELS)

# What an empty window has none of, in the words of the sentence that says so.
_NOUNS: dict[CalendarKind, str] = {
    CalendarKind.EARNINGS: "earnings",
    CalendarKind.IPO: "IPOs",
    CalendarKind.SPLITS: "splits",
    CalendarKind.ECONOMIC: "economic events",
}


class Window(str, Enum):
    """The three date windows the screen offers; the value is what the user reads."""

    NEXT_7 = "next 7 days"
    NEXT_30 = "next 30 days"
    PAST_7 = "past 7 days"


# The order the ``w`` key cycles through.
WINDOWS: tuple[Window, ...] = tuple(Window)

# A window reaches this many days from today, so the widest one is exactly what the
# reader accepts and a longer one would be refused before it ran.
_WINDOW_REACH_DAYS: dict[Window, int] = {
    Window.NEXT_7: _WEEK_DAYS,
    Window.NEXT_30: CALENDAR_MAX_DAYS,
    Window.PAST_7: _WEEK_DAYS,
}


@dataclass(frozen=True)
class CalState:
    """What the user chose on the screen.

    Attributes:
        kind: Which calendar is shown.
        window: Which date window of it is shown.
        page: The zero-based page of the rows.
        row: The zero-based row of the page the cursor is on.
    """

    kind: CalendarKind = CalendarKind.EARNINGS
    window: Window = Window.NEXT_7
    page: int = 0
    row: int = 0

    def with_kind(self, kind: CalendarKind) -> CalState:
        """Switch calendar and go back to its first row.

        Args:
            kind: The calendar to show.

        Returns:
            The state for that calendar, on its first page and first row.
        """
        return CalState(kind, self.window)

    def with_window(self, window: Window) -> CalState:
        """Switch window and go back to the first row.

        Args:
            window: The window to show.

        Returns:
            The state for that window, on its first page and first row.
        """
        return CalState(self.kind, window)

    def next_window(self) -> CalState:
        """Move on to the next window, the last one wrapping to the first.

        Returns:
            The state for the next window, on its first page and first row.
        """
        following = WINDOWS[(WINDOWS.index(self.window) + 1) % len(WINDOWS)]
        return self.with_window(following)

    def with_page(self, page: int) -> CalState:
        """Turn to a page, with the cursor on its first row.

        Args:
            page: The zero-based page wanted.

        Returns:
            The state on that page.
        """
        return CalState(self.kind, self.window, page)

    def with_row(self, row: int) -> CalState:
        """Move the cursor to a row of the page.

        Args:
            row: The zero-based row wanted.

        Returns:
            The state with the cursor there.
        """
        return dataclasses.replace(self, row=row)


@dataclass(frozen=True)
class CalPage:
    """One page of a calendar window with its header, status and clickable tickers.

    Attributes:
        header: ``CAL  Earnings  next 7 days  updated 2026-12-12  age 4 h``, or
            ``... no rows`` for a window with no row.
        status: ``showing 26-50 of 450``; ``first 2,000 of 2,100; narrow window  rows
            26-50`` when the window holds more rows than were loaded (the advice is left
            out when it would not fit the pager's line); empty when no row is shown.
        table: The column names and one row for each entry of the page behind the
            cursor's mark column, or the sentence that the window has none.
        page: The zero-based page this is, after it was pulled inside the rows.
        pages: How many pages the loaded rows make, at least one.
        tickers: One entry for each row of the page: the ticker as stored, or ``None``
            for a row that names none (an economic release or a blank ticker).
        title: The rule that opens the table, with the dates of the window; empty when
            the window has no row.
        row: The row the cursor is on, after it was pulled inside the page.
        rows: How many rows the page shows.
    """

    header: str
    status: str
    table: str
    page: int
    pages: int
    tickers: tuple[str | None, ...]
    title: str
    row: int
    rows: int


def window_dates(window: Window, today: dt.date) -> tuple[dt.date, dt.date]:
    """Name the first and last day of a window.

    Args:
        window: The window the user chose.
        today: The current day.

    Returns:
        The inclusive dates: today and the days after it for a coming window, the days
        before it and today for the past one. The two are never more than
        ``CALENDAR_MAX_DAYS`` days apart, which is what the reader accepts.
    """
    reach = dt.timedelta(days=_WINDOW_REACH_DAYS[window])
    if window is Window.PAST_7:
        return today - reach, today
    return today, today + reach


def read_message(*, held: bool, failed: bool) -> str:
    """Say what is wrong with the rows on screen, or that they are on their way.

    Args:
        held: Whether rows for the calendar and window on screen are on hand.
        failed: Whether the newest read of that calendar and window failed.

    Returns:
        The failure sentence, which names no cause (a driver's message can carry the
        database's host and port, so the log keeps it); else that the read is under way
        when there are no rows yet; else an empty string.
    """
    if failed:
        return _UNREADABLE
    return "" if held else _READING


def not_in_universe(ticker: str) -> str:
    """Say that a clicked ticker is not a listing of the instrument universe.

    Args:
        ticker: The ticker of the calendar row, as stored.
    """
    return f"{one_line(ticker, _TICKER_CHARS)} is not in the universe"


def lookup_failed(ticker: str) -> str:
    """Say that the check of a clicked ticker could not be made.

    Args:
        ticker: The ticker of the calendar row, as stored.

    Returns:
        A sentence that names no cause; the log keeps it.
    """
    return f"could not look up {one_line(ticker, _TICKER_CHARS)}; click it again"


def kind_chip_text(key: int, kind: CalendarKind, *, chosen: bool) -> str:
    """Spell the chip of one calendar.

    Args:
        key: The key that picks the chip, 1 to the number of calendars.
        kind: The calendar the chip shows.
        chosen: Whether the calendar is the one on screen; it is marked in its text too,
            so the choice never rests on colour.

    Returns:
        ``● 1 Earnings``, with two blanks in place of the mark for a chip not chosen.
    """
    mark = _CHOSEN_MARK if chosen else _NO_MARK
    return f"{mark}{key} {CALENDAR_LABELS[kind]}"


def window_chip_text(window: Window, *, chosen: bool) -> str:
    """Spell the chip of one window.

    Args:
        window: The window the chip shows.
        chosen: Whether the window is the one on screen.

    Returns:
        ``● next 7 days``, with two blanks in place of the mark for a chip not chosen.
    """
    mark = _CHOSEN_MARK if chosen else _NO_MARK
    return f"{mark}{window.value}"


def build_cal_page(
    view: CalendarView, state: CalState, width: int, now: dt.datetime
) -> CalPage:
    """Lay one page of the loaded calendar rows out as a table.

    Args:
        view: The stored window; its loaded rows are paged in the order they came.
        state: The window, page and row the user chose. A page or a row outside the
            rows is pulled to the nearest one that exists.
        width: The width of a line, from ``stored_text.layout_width``.
        now: The current time the age of the rows is measured against.

    Returns:
        The page: header, status, table, tickers and the cursor's place.
    """
    line_width = bounded_width(width)
    loaded = view.rows
    page = clamp_page(state.page, len(loaded))
    shown = page_slice(loaded, page)
    row = min(max(state.row, 0), len(shown) - 1) if shown else 0
    return CalPage(
        header=_header(view, state.window, now),
        status=_status(view, page, line_width),
        table=_table(view, shown, row, line_width),
        page=page,
        pages=page_count(len(loaded)),
        tickers=tuple(_ticker(entry) for entry in shown),
        title=_title(view, line_width),
        row=row,
        rows=len(shown),
    )


def _is_empty(view: CalendarView) -> bool:
    return not view.rows and not view.total


def _header(view: CalendarView, window: Window, now: dt.datetime) -> str:
    label = CALENDAR_LABELS[view.kind]
    if _is_empty(view):
        stamp = _NO_ROWS
    else:
        stamp = stamp_text(view.updated_at, _STAMP_DOMAIN, now)
    return _SEPARATOR.join((_CODE, label, window.value, stamp))


def _status(view: CalendarView, page: int, width: int) -> str:
    loaded = len(view.rows)
    if not loaded:
        return ""
    if view.total <= loaded:
        return page_status(page, loaded, view.total)
    first = page * PAGE_SIZE + 1
    last = min(first + PAGE_SIZE - 1, loaded)
    counts = f"first {loaded:,} of {view.total:,}"
    rows = f"{_SEPARATOR}rows {first}-{last}"
    # The rows and both counts are the honest part; the advice goes first when the line
    # would wrap.
    advised = f"{counts}{_CAP_ADVICE}{rows}"
    return advised if len(advised) <= width - PAGER_CONTROLS_WIDTH else counts + rows


def _title(view: CalendarView, width: int) -> str:
    if _is_empty(view):
        return ""
    days = f"{view.start.isoformat()} to {view.end.isoformat()}"
    words = f"{CALENDAR_LABELS[view.kind]} {days}"
    if view.kind is CalendarKind.EARNINGS:
        words = f"{words} ({_EPS_NOTE})"
    return rule(words, width)


def _table(
    view: CalendarView, shown: Sequence[CalendarRow], row: int, width: int
) -> str:
    if not shown:
        noun = _NOUNS[view.kind]
        return f"no {noun} between {view.start.isoformat()} and {view.end.isoformat()}"
    lines = table_lines(_COLUMNS[view.kind](shown), width - CURSOR_WIDTH)
    return "\n".join(with_cursor(lines, row))


def _ticker(entry: CalendarRow) -> str | None:
    if isinstance(entry, EconomicCalendarRow):
        return None
    return entry.ticker if entry.ticker.strip() else None


def _day(day: dt.date | None) -> str:
    return NO_VALUE if day is None else day.isoformat()


# The reader fills a window only with rows of its own calendar (``CalendarView``), so
# each builder casts the loaded rows to the one type it is given.


def _earnings_columns(shown: Sequence[CalendarRow]) -> tuple[Column, ...]:
    rows = cast("Sequence[EarningsCalendarRow]", shown)
    return (
        Column("date", tuple(_day(entry.event_date) for entry in rows)),
        Column("ticker", tuple(entry.ticker for entry in rows), flexible=True),
        Column("company", tuple(entry.company for entry in rows), flexible=True),
        Column(
            "estimate",
            tuple(format_value(row.eps_estimate, UnitKind.PER_SHARE) for row in rows),
            right=True,
        ),
        Column(
            "actual",
            tuple(format_value(row.eps_actual, UnitKind.PER_SHARE) for row in rows),
            right=True,
        ),
        Column(
            "surprise",
            tuple(
                format_value(entry.surprise_percent, UnitKind.PERCENT_POINTS)
                for entry in rows
            ),
            right=True,
        ),
    )


def _ipo_columns(shown: Sequence[CalendarRow]) -> tuple[Column, ...]:
    rows = cast("Sequence[IpoCalendarRow]", shown)
    return (
        Column("date", tuple(_day(entry.ipo_date) for entry in rows)),
        Column("ticker", tuple(entry.ticker for entry in rows), flexible=True),
        Column("company", tuple(entry.company for entry in rows), flexible=True),
        Column("exchange", tuple(entry.exchange for entry in rows), flexible=True),
        Column("currency", tuple(entry.currency for entry in rows), flexible=True),
    )


def _split_columns(shown: Sequence[CalendarRow]) -> tuple[Column, ...]:
    rows = cast("Sequence[SplitCalendarRow]", shown)
    return (
        Column("date", tuple(_day(entry.split_date) for entry in rows)),
        Column("ticker", tuple(entry.ticker for entry in rows), flexible=True),
        Column("company", tuple(entry.company for entry in rows), flexible=True),
        Column("ratio", tuple(entry.ratio for entry in rows), flexible=True),
    )


def _economic_columns(shown: Sequence[CalendarRow]) -> tuple[Column, ...]:
    rows = cast("Sequence[EconomicCalendarRow]", shown)
    return (
        Column("date", tuple(_day(entry.event_date) for entry in rows)),
        Column("country", tuple(entry.country for entry in rows), flexible=True),
        Column("event", tuple(entry.event for entry in rows), flexible=True),
        Column(
            "actual", tuple(entry.actual for entry in rows), right=True, flexible=True
        ),
        Column(
            "prior", tuple(entry.prior for entry in rows), right=True, flexible=True
        ),
    )


_COLUMNS = {
    CalendarKind.EARNINGS: _earnings_columns,
    CalendarKind.IPO: _ipo_columns,
    CalendarKind.SPLITS: _split_columns,
    CalendarKind.ECONOMIC: _economic_columns,
}
