"""The text of the EVT screen: stored corporate events as a header and three blocks.

:func:`build_evt_text` spells every figure of an ``EventsView`` for its unit and lays
the header, the earnings dates, the dividends and the splits out as plain text lines
that never outgrow the width asked for. Every rule about units, missing values, the
trailing twelve months and which earnings date is the next one is decided here without
a terminal; the view only draws the strings.

Earnings per share are stored with no currency, so the block title says so and no
figure carries a unit; the surprise is stored in percent points. A dividend is per
share in the unit the listing is quoted in (pence for a ``GBp`` listing) and nothing is
converted. A split factor is printed as stored: only a factor above one is spelled as
``N:1``, because that is exactly what the number says, while a factor below one is
called a reverse split and its stored factor stays visible.

Text that came from the database passes through ``instrument_text.safe``, so a symbol
cannot add a row to a table. Rich markup is left in as literal characters and the widget
layer draws the lines with markup interpretation off.

This module imports only the standard library and the pure instrument modules, never
Textual.
"""

from __future__ import annotations

import calendar
import datetime as dt
from dataclasses import dataclass
from decimal import Decimal
from typing import TYPE_CHECKING

from portopt_db.stored_views import (
    EVENT_EARNINGS_PAST,
    EVENT_EARNINGS_UPCOMING,
    SPLIT_LIMIT,
)

from fund.tui._views.instrument_format import UnitKind, currency_label, format_value
from fund.tui._views.instrument_fresh import Domain
from fund.tui._views.instrument_text import currency_not_stored, safe
from fund.tui._views.stored_text import (
    LINE_WIDTH,
    NO_VALUE,
    Column,
    bounded_width,
    header_text,
    rule,
    table_lines,
)

if TYPE_CHECKING:
    from collections.abc import Sequence

    from portopt_db.stored_views import Dividend, EarningsEvent, EventsView, Split

__all__ = ["EvtText", "build_evt_text"]

_CODE = "EVT"
# Yahoo refreshes dividends and splits every day, so four days (a long weekend) is the
# point where the stored events are called stale. The earnings dates refresh weekly but
# share the one stamp of the screen, which the daily threshold judges.
_STAMP_DOMAIN = Domain.DAILY
_SYMBOL_CHARS = 16
_LABEL_WIDTH = 16
_MIN_AMOUNT_PLACES = 2
_WHOLE = Decimal(1)
_AT_LEAST = "at least"
_NEXT = "next"
_UPCOMING = "upcoming"
_REPORTED = "reported"
_NO_CHANGE = "no change"
_FORWARD_SPLIT = "forward split"
_REVERSE_SPLIT = "reverse split"
_TRAILING_LABEL = "last 12 months"


@dataclass(frozen=True)
class EvtText:
    """The lines of the EVT screen, one string for each part.

    Attributes:
        header: The pinned header: symbol, name, update stamp with the stale flag and
            the age; the name goes on a second line when it does not fit the first.
        earnings: The earnings-date table under its rule, newest date first, or one
            sentence when none is stored.
        dividends: The twelve-month sum, the count and the dividend table under their
            rule, or one sentence when none is stored.
        splits: The split table under its rule, or one sentence when none is stored.
    """

    header: str
    earnings: str
    dividends: str
    splits: str


def build_evt_text(
    symbol: str,
    events: EventsView,
    currency: str | None,
    today: dt.date,
    now: dt.datetime,
    name: str | None = None,
    width: int = LINE_WIDTH,
) -> EvtText:
    """Lay the header and the three event blocks out as text lines.

    Args:
        symbol: The Yahoo symbol the screen was asked for, as given.
        events: The stored events; a figure that is not stored prints ``-``.
        currency: The listing's quote currency, the unit of every dividend; ``None``
            when none is stored, which the dividend title says.
        today: The calendar day the earnings dates are split around. An earnings date
            on this day counts as past, the rule of the reader that chose the rows.
        now: The current time the age of the events is measured against.
        name: The listing's name, or ``None`` when it has none.
        width: The width of a line, from ``stored_text.layout_width``; a value outside
            the bounds of the instrument screens is brought inside them.

    Returns:
        The header and the three blocks. No line is longer than the width unless a
        figure alone is; text that does not fit is cut with an ellipsis.
    """
    line_width = bounded_width(width)
    shown = safe(symbol, _SYMBOL_CHARS)
    return EvtText(
        header=header_text(
            _CODE, symbol, name, events.updated_at, _STAMP_DOMAIN, now, line_width
        ),
        earnings=_earnings_block(events.earnings, today, shown, line_width),
        dividends=_dividends_block(events, currency, today, shown, line_width),
        splits=_splits_block(events.splits, shown, line_width),
    )


def _earnings_block(
    rows: Sequence[EarningsEvent], today: dt.date, symbol: str, width: int
) -> str:
    if not rows:
        return f"{rule('Earnings', width)}\nno earnings dates stored for {symbol}"
    title = f"Earnings ({_earnings_scope(rows, today)}; EPS {currency_not_stored()})"
    ordered = sorted(rows, key=lambda row: _day_key(row.earnings_date), reverse=True)
    columns = _earnings_columns(ordered, today)
    return "\n".join([rule(title, width), *table_lines(columns, width)])


def _earnings_scope(rows: Sequence[EarningsEvent], today: dt.date) -> str:
    days = [row.earnings_date for row in rows if row.earnings_date is not None]
    past = sum(1 for day in days if day <= today)
    ahead = len(days) - past
    reported = _counted(past, EVENT_EARNINGS_PAST, "latest", _REPORTED)
    upcoming = _counted(ahead, EVENT_EARNINGS_UPCOMING, "next", _UPCOMING)
    return f"{reported}, {upcoming}"


def _counted(count: int, cap: int, lead: str, noun: str) -> str:
    # The reader stops at its cap, so a list that long may be cut short.
    return f"{lead} {count} {noun}" if count >= cap else f"{count} {noun}"


def _earnings_columns(
    rows: Sequence[EarningsEvent], today: dt.date
) -> tuple[Column, ...]:
    next_date = _next_date(rows, today)
    return (
        Column("date", tuple(_day(row.earnings_date) for row in rows)),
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
                format_value(row.surprise_percent, UnitKind.PERCENT_POINTS)
                for row in rows
            ),
            right=True,
        ),
        Column("status", tuple(_status(row, today, next_date) for row in rows)),
    )


def _next_date(rows: Sequence[EarningsEvent], today: dt.date) -> dt.date | None:
    ahead = [
        row.earnings_date
        for row in rows
        if row.earnings_date is not None and row.earnings_date > today
    ]
    return min(ahead, default=None)


def _status(row: EarningsEvent, today: dt.date, next_date: dt.date | None) -> str:
    day = row.earnings_date
    if day is None:
        return NO_VALUE
    if day > today:
        return _NEXT if day == next_date else _UPCOMING
    return _REPORTED if row.eps_actual is not None else NO_VALUE


def _dividends_block(
    events: EventsView,
    currency: str | None,
    today: dt.date,
    symbol: str,
    width: int,
) -> str:
    if not events.dividends:
        return f"{rule('Dividends', width)}\nno dividends stored for {symbol}"
    title = rule(f"Dividends ({_per_share_unit(currency)})", width)
    ordered = sorted(events.dividends, key=lambda row: _day_key(row.date), reverse=True)
    trailing = _trailing_total(events, currency, today)
    summary = (
        f"{_TRAILING_LABEL:<{_LABEL_WIDTH}}{trailing}",
        _count_line(len(ordered), events.dividends_total),
    )
    return "\n".join([title, *summary, *table_lines(_dividend_columns(ordered), width)])


def _per_share_unit(currency: str | None) -> str:
    label = currency_label(currency)
    return f"per share in {label}" if label else f"per share, {currency_not_stored()}"


def _dividend_columns(rows: Sequence[Dividend]) -> tuple[Column, ...]:
    return (
        Column("date", tuple(_day(row.date) for row in rows)),
        Column("amount", tuple(_amount_text(row.amount) for row in rows), right=True),
    )


def _count_line(loaded: int, total: int) -> str:
    # A total below the loaded rows would contradict the table, so the larger is shown.
    known = max(total, loaded)
    text = f"showing {loaded:,} of {known:,}"
    return f"{text} (newest {loaded:,})" if known > loaded else text


def _trailing_total(events: EventsView, currency: str | None, today: dt.date) -> str:
    start = _a_year_before(today)
    recent = [
        row
        for row in events.dividends
        if row.date is not None and start < row.date <= today
    ]
    figures = [
        row.amount
        for row in recent
        if row.amount is not None and row.amount.is_finite()
    ]
    if recent and not figures:
        return NO_VALUE
    total = _with_unit(_amount_text(sum(figures, Decimal(0))), currency)
    if len(figures) == len(recent) and _reaches_back(events, start):
        return total
    return f"{_AT_LEAST} {total}"


def _reaches_back(events: EventsView, start: dt.date) -> bool:
    """Say whether the loaded dividends include every one dated after ``start``.

    The reader keeps the newest dividends, so a list cut at its cap holds all of a
    window only when its oldest dividend is already outside it.
    """
    if events.dividends_total <= len(events.dividends):
        return True
    dated = [row.date for row in events.dividends if row.date is not None]
    return bool(dated) and min(dated) <= start


def _a_year_before(day: dt.date) -> dt.date:
    # 29 February has no counterpart a year earlier, so the last day of that month is
    # used, which keeps a dividend of exactly a year ago outside the window.
    year = day.year - 1
    last_day = calendar.monthrange(year, day.month)[1]
    return dt.date(year, day.month, min(day.day, last_day))


def _amount_text(amount: Decimal | None) -> str:
    """Spell a per-share amount with every stored decimal and at least two.

    Two decimals alone would turn a stored 0.0987 into 0.10, a figure nobody paid.
    """
    plain = format_value(amount, UnitKind.UNKNOWN)
    if plain == NO_VALUE:
        return NO_VALUE
    whole, _, fraction = plain.partition(".")
    return f"{whole}.{fraction.ljust(_MIN_AMOUNT_PLACES, '0')}"


def _with_unit(text: str, currency: str | None) -> str:
    label = currency_label(currency)
    return f"{text} {label}" if label else text


def _splits_block(rows: Sequence[Split], symbol: str, width: int) -> str:
    if not rows:
        return f"{rule('Splits', width)}\nno splits stored for {symbol}"
    # The reader stops at its cap, so a list that long may be cut short.
    scope = f" (newest {len(rows)} shown)" if len(rows) >= SPLIT_LIMIT else ""
    ordered = sorted(rows, key=lambda row: _day_key(row.date), reverse=True)
    columns = (
        Column("date", tuple(_day(row.date) for row in ordered)),
        Column(
            "factor",
            tuple(format_value(row.ratio, UnitKind.UNKNOWN) for row in ordered),
            right=True,
        ),
        Column("kind", tuple(_split_kind(row.ratio) for row in ordered)),
    )
    return "\n".join([rule(f"Splits{scope}", width), *table_lines(columns, width)])


def _split_kind(ratio: Decimal | None) -> str:
    if ratio is None or not ratio.is_finite() or ratio <= 0:
        return NO_VALUE
    if ratio == _WHOLE:
        return _NO_CHANGE
    if ratio < _WHOLE:
        return _REVERSE_SPLIT
    return f"{_FORWARD_SPLIT} {format_value(ratio, UnitKind.UNKNOWN)}:1"


def _day_key(day: dt.date | None) -> tuple[bool, dt.date]:
    """Order days newest first with a missing day last when sorted in reverse."""
    return (day is not None, day or dt.date.min)


def _day(day: dt.date | None) -> str:
    return NO_VALUE if day is None else day.isoformat()
