"""The words of the FA forward modes: estimates and earnings surprises as lines.

:func:`build_estimates_text` lays a listing's stored forward estimates out as a header
and five blocks (the earnings and revenue consensus, the long-range growth rows, the EPS
trend and the revisions); :func:`build_surprises_text` lays the earnings-surprise
history and the earnings dates out as two. Both are pure, so which label a period gets,
how a fraction and a percent-point value are spelled, when a block is flagged stale and
that no line outgrows the panel are decided here without a terminal; the widget only
draws the strings. The tables are aligned by :mod:`fund.tui._views.fa_table_text`.

A figure is never converted between currencies. Each block names the currency of the
table it came from in its title, and the figures themselves stay bare so a row fits an
80-column terminal whatever the currency is called.

This module imports only the standard library and the pure instrument modules, never
Textual.
"""

from __future__ import annotations

import datetime as dt
from dataclasses import dataclass
from typing import TYPE_CHECKING

from portopt_db.instrument_views import EARNINGS_HISTORY_QUARTERS

from fund.tui._views.fa_table_text import (
    NO_VALUE,
    block,
    count_text,
    currency_text,
    figure,
    header_text,
    titled,
)
from fund.tui._views.instrument_format import UnitKind
from fund.tui._views.instrument_text import safe

if TYPE_CHECKING:
    from collections.abc import Sequence
    from decimal import Decimal

    from portopt_db.instrument_views import (
        EarningsDateRow,
        EpsRevisionRow,
        EpsTrendRow,
        EstimatesView,
        ForwardRow,
        GrowthRow,
        SurpriseRow,
        SurprisesView,
    )

__all__ = [
    "EstimatesText",
    "SurprisesText",
    "build_estimates_text",
    "build_surprises_text",
]

_NAME_CHARS = 60
_UPCOMING = "upcoming"
_REPORTED = "reported"
_PERIOD = "period"

# The relative labels the estimate tables use for the next four periods, as the words a
# reader says them in.
_FORWARD_PERIODS = (
    ("0q", "current quarter"),
    ("+1q", "next quarter"),
    ("0y", "current year"),
    ("+1y", "next year"),
)
_LONG_RANGE_PERIODS = (
    ("+5y", "next 5 years (+5y)"),
    ("-5y", "past 5 years (-5y)"),
    ("LTG", "long term (LTG)"),
)
_FORWARD_HEADINGS = (
    _PERIOD,
    "average",
    "low",
    "high",
    "analysts",
    "year ago",
    "growth",
)
_GROWTH_HEADINGS = (_PERIOD, "stock trend", "index trend")
_TREND_HEADINGS = (_PERIOD, "now", "7d ago", "30d ago", "60d ago", "90d ago")
_REVISION_HEADINGS = (_PERIOD, "up 7d", "down 7d", "up 30d", "down 30d")
# The first heading names the row (the period), so it has no figure of its own.
_TREND_FIGURES = len(_TREND_HEADINGS) - 1
_REVISION_FIGURES = len(_REVISION_HEADINGS) - 1
_HISTORY_HEADINGS = ("quarter", "estimate", "actual", "difference", "surprise")
_DATES_HEADINGS = ("date", "estimate", "actual", "surprise", "status")
# The two revision windows end at the same fetch, so a reader must not add them.
_REVISIONS_TITLE = "Revisions (analysts, the 7 and 30 day windows overlap)"


@dataclass(frozen=True)
class EstimatesText:
    """The Estimates mode as lines, ready to draw.

    Attributes:
        header: The pinned line: symbol, mode, currency and when the estimates were
            fetched, flagged ``stale`` after ten days.
        name: The listing's name, cleaned for drawing; the header does not carry it.
        earnings: The earnings-per-share block: its title, column headings and the four
            period rows.
        revenue: The revenue block, laid out as ``earnings``.
        growth: The growth block: the next-five-years, past-five-years and long-term
            rows with the stock and the index trend.
        eps_trend: The EPS-trend block: each period's consensus now and 7, 30, 60 and 90
            days ago.
        revisions: The revisions block: analysts who raised or lowered each period in
            the last 7 and the last 30 days, as separate columns.
    """

    header: str
    name: str
    earnings: tuple[str, ...]
    revenue: tuple[str, ...]
    growth: tuple[str, ...]
    eps_trend: tuple[str, ...]
    revisions: tuple[str, ...]

    @property
    def blocks(self) -> tuple[tuple[str, ...], ...]:
        """The five blocks in the order they are drawn."""
        return (
            self.earnings,
            self.revenue,
            self.growth,
            self.eps_trend,
            self.revisions,
        )


@dataclass(frozen=True)
class SurprisesText:
    """The Surprises mode as lines, ready to draw.

    Attributes:
        header: The pinned line: symbol, mode and when the rows were fetched, flagged
            ``stale`` after ten days.
        name: The listing's name, cleaned for drawing; the header does not carry it.
        history: The reported quarters, newest first, with the estimate, the actual, the
            difference and the surprise in percent points.
        dates: The earnings dates, newest first, with the upcoming ones marked.
    """

    header: str
    name: str
    history: tuple[str, ...]
    dates: tuple[str, ...]

    @property
    def blocks(self) -> tuple[tuple[str, ...], ...]:
        """The two blocks in the order they are drawn."""
        return (self.history, self.dates)


def build_estimates_text(
    symbol: str,
    name: str | None,
    view: EstimatesView,
    now: dt.datetime,
    quote_currency: str | None = None,
) -> EstimatesText:
    """Lay the stored forward estimates of a listing out as text lines.

    Args:
        symbol: The Yahoo symbol the screen was asked for, as given.
        name: The listing's name, or ``None`` when none is stored.
        view: The stored estimates; a table with no rows becomes ``none stored``.
        now: The current time, which the age of the estimates is measured against.
        quote_currency: The listing's quote currency, used for a table whose rows store
            none; ``None`` when the listing has none either.

    Returns:
        The header and the five blocks. A period a table has no row for is a row of
        dashes. No line is longer than ``fa_table_text.LINE_WIDTH``.
    """
    earnings_code = _stored_currency(view.earnings, quote_currency)
    revenue_code = _stored_currency(view.revenue, quote_currency)
    trend_code = _stored_currency(view.eps_trend, quote_currency)
    header_code = next(
        (code for code in (earnings_code, revenue_code, trend_code) if code), None
    )
    return EstimatesText(
        header=header_text(
            symbol, "Estimates", currency_text(header_code), view.updated_at, now
        ),
        name=safe(name, _NAME_CHARS),
        earnings=_forward_block(
            "Earnings per share", view.earnings, UnitKind.PER_SHARE, earnings_code
        ),
        revenue=_forward_block("Revenue", view.revenue, UnitKind.MONEY, revenue_code),
        growth=_growth_block(view.growth),
        eps_trend=_trend_block(view.eps_trend, trend_code),
        revisions=_revisions_block(view.revisions),
    )


def build_surprises_text(
    symbol: str, name: str | None, view: SurprisesView, now: dt.datetime
) -> SurprisesText:
    """Lay the earnings-surprise history and the earnings dates out as text lines.

    Args:
        symbol: The Yahoo symbol the screen was asked for, as given.
        name: The listing's name, or ``None`` when none is stored.
        view: The stored history and dates; a table with no rows is ``none stored``.
        now: The current time: the age of the rows is measured against it, and an
            earnings date on or after its UTC day is upcoming.

    Returns:
        The header and the two blocks. Neither table stores a currency, so the block
        titles say so and no figure carries one. The history holds at most the newest 12
        quarters. No line is longer than ``fa_table_text.LINE_WIDTH``.
    """
    return SurprisesText(
        header=header_text(symbol, "Surprises", None, view.updated_at, now),
        name=safe(name, _NAME_CHARS),
        history=_history_block(view.history),
        dates=_dates_block(view.dates, _utc_day(now)),
    )


def _stored_currency(
    rows: Sequence[ForwardRow] | Sequence[EpsTrendRow], fallback: str | None
) -> str | None:
    """Pick the currency a table's rows store, else the one the answer names."""
    stored = (row.currency for row in rows)
    return next((code for code in stored if code), fallback or None)


def _utc_day(now: dt.datetime) -> dt.date:
    aware = now if now.tzinfo is not None else now.replace(tzinfo=dt.timezone.utc)
    return aware.astimezone(dt.timezone.utc).date()


def _forward_block(
    title: str, rows: Sequence[ForwardRow], unit: UnitKind, code: str | None
) -> tuple[str, ...]:
    by_period = {row.period: row for row in rows}
    body = [
        _forward_cells(label, by_period.get(period), unit)
        for period, label in _FORWARD_PERIODS
    ]
    return block(titled(title, code), _FORWARD_HEADINGS, body, has_data=bool(rows))


def _forward_cells(label: str, row: ForwardRow | None, unit: UnitKind) -> list[str]:
    if row is None:
        return [label, *[NO_VALUE] * (len(_FORWARD_HEADINGS) - 1)]
    return [
        label,
        figure(row.average, unit),
        figure(row.low, unit),
        figure(row.high, unit),
        count_text(row.num_analysts),
        figure(row.year_ago, unit),
        figure(row.growth, UnitKind.PERCENT),
    ]


def _growth_block(rows: Sequence[GrowthRow]) -> tuple[str, ...]:
    by_period = {row.period: row for row in rows}
    body = []
    for period, label in _LONG_RANGE_PERIODS:
        row = by_period.get(period)
        stock = figure(None if row is None else row.stock_trend, UnitKind.PERCENT)
        index = figure(None if row is None else row.index_trend, UnitKind.PERCENT)
        body.append([label, stock, index])
    return block("Growth", _GROWTH_HEADINGS, body, has_data=bool(rows))


def _trend_block(rows: Sequence[EpsTrendRow], code: str | None) -> tuple[str, ...]:
    by_period = {row.period: row for row in rows}
    body = []
    for period, label in _FORWARD_PERIODS:
        values = _trend_values(by_period.get(period))
        body.append([label, *(figure(value, UnitKind.PER_SHARE) for value in values)])
    title = titled("EPS trend", code, " per share")
    return block(title, _TREND_HEADINGS, body, has_data=bool(rows))


def _trend_values(row: EpsTrendRow | None) -> tuple[Decimal | None, ...]:
    if row is None:
        return (None,) * _TREND_FIGURES
    return (
        row.current,
        row.days_ago_7,
        row.days_ago_30,
        row.days_ago_60,
        row.days_ago_90,
    )


def _revisions_block(rows: Sequence[EpsRevisionRow]) -> tuple[str, ...]:
    by_period = {row.period: row for row in rows}
    body = []
    for period, label in _FORWARD_PERIODS:
        row = by_period.get(period)
        counts = (
            (None,) * _REVISION_FIGURES
            if row is None
            else (row.up_7, row.down_7, row.up_30, row.down_30)
        )
        body.append([label, *(count_text(count) for count in counts)])
    return block(_REVISIONS_TITLE, _REVISION_HEADINGS, body, has_data=bool(rows))


def _history_block(rows: Sequence[SurpriseRow]) -> tuple[str, ...]:
    newest = sorted(rows, key=lambda row: row.period_date, reverse=True)
    body = [
        [
            row.period_date.isoformat(),
            figure(row.eps_estimate, UnitKind.PER_SHARE),
            figure(row.eps_actual, UnitKind.PER_SHARE),
            figure(row.eps_difference, UnitKind.PER_SHARE),
            figure(row.surprise_percent, UnitKind.PERCENT_POINTS),
        ]
        for row in newest[:EARNINGS_HISTORY_QUARTERS]
    ]
    title = titled("Earnings surprises", None)
    return block(title, _HISTORY_HEADINGS, body, has_data=bool(rows))


def _dates_block(rows: Sequence[EarningsDateRow], today: dt.date) -> tuple[str, ...]:
    newest = sorted(rows, key=lambda row: row.earnings_date, reverse=True)
    body = [
        [
            row.earnings_date.isoformat(),
            figure(row.eps_estimate, UnitKind.PER_SHARE),
            figure(row.eps_actual, UnitKind.PER_SHARE),
            figure(row.surprise_percent, UnitKind.PERCENT_POINTS),
            _status(row, today),
        ]
        for row in newest
    ]
    title = titled("Earnings dates", None)
    return block(title, _DATES_HEADINGS, body, has_data=bool(rows))


def _status(row: EarningsDateRow, today: dt.date) -> str:
    # An event dated today may not have reported yet, so it counts as upcoming.
    if row.earnings_date >= today:
        return _UPCOMING
    return _REPORTED if row.eps_actual is not None else NO_VALUE
