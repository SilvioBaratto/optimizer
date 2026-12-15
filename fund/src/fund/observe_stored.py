"""``fund.observe`` reads for the stored-data screens: HDS, INS, OMON, FIL, N, EVT, CAL.

Every instrument read resolves one Yahoo symbol to a listing through the price port of
``fund.readers`` and then reads one view of what is stored for it through the matching
reader port, so a screen gets the view together with a status that says why there is
none to draw (:class:`fund.observe_instrument.InstrumentRead`). The calendar read names
no instrument and returns the window's view as the reader built it. The reads never
write and never commit; the repositories behind the view readers make the session's
transaction read-only and bound each read in time.

The symbol lookup is a single indexed read that runs before that guard, so it is neither
read-only nor time-limited, and a database error in it propagates with the session's
transaction still open: the caller owns the session, and ending its scope discards the
transaction. A failure in a view reader leaves the session already rolled back by the
reader. Every function below lets such an error propagate unchanged.

The module is re-exported by :mod:`fund.observe`. It imports only the standard library
and :mod:`fund.observe_instrument` at module load; ``fund.readers``, and through it
every repository, is imported inside the function bodies, so ``import fund.observe``
stays free of the database layer.
"""

from __future__ import annotations

import datetime as dt
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from fund.observe_instrument import InstrumentRead, read_instrument

if TYPE_CHECKING:
    from portopt_db.stored_views import (
        CalendarKind,
        CalendarView,
        EventsView,
        FilingsView,
        HoldersView,
        InsidersView,
        NewsArticle,
        NewsFeed,
        OptionsExpiryView,
        OptionsView,
    )


@dataclass(frozen=True)
class CalendarRead:
    """One market-wide calendar window as the CAL screen holds it.

    Attributes:
        view: The rows of the window, the exact count and the newest stamp; see
            :class:`portopt_db.stored_views.CalendarView`.
    """

    view: CalendarView


def _holders_are_empty(view: HoldersView) -> bool:
    return view.major is None and not view.institutions and not view.funds


def _insiders_are_empty(view: InsidersView) -> bool:
    return (
        view.summary is None
        and not view.roster
        and not view.transactions
        and not view.transactions_total
    )


def _options_are_empty(view: OptionsView) -> bool:
    return view.as_of is None


def _expiry_is_empty(view: OptionsExpiryView) -> bool:
    return not view.contracts


def _filings_are_empty(view: FilingsView) -> bool:
    return not view.filings and not view.total


def _news_is_empty(view: NewsFeed) -> bool:
    return not view.articles and not view.total


def _events_are_empty(view: EventsView) -> bool:
    return not (view.earnings or view.dividends or view.dividends_total or view.splits)


def instrument_holders(session: Any, symbol: str) -> InstrumentRead[HoldersView]:
    """Read the stored holders of one listing, for the HDS screen.

    The view is ``None``, and the status ``NO_DATA``, when the listing has no ownership
    breakdown, no institutional holder and no fund holder.

    Args:
        session: An injected sync ``portopt_db`` session; not owned here.
        symbol: The Yahoo symbol to read, spelled exactly as stored.

    Returns:
        The read; see :class:`InstrumentRead` for what each status means. A holder
        ``value`` is in the unit of its ``quote_currency``.

    Raises:
        sqlalchemy.exc.DBAPIError: The database failed a read, the statement limit
            included.
    """
    from fund.readers import holders_reader

    return read_instrument(
        session,
        symbol,
        lambda instrument_id: holders_reader(session).holders(instrument_id),
        _holders_are_empty,
    )


def instrument_insiders(session: Any, symbol: str) -> InstrumentRead[InsidersView]:
    """Read the insider summary, roster and transactions of one listing, for INS.

    The view is ``None``, and the status ``NO_DATA``, when the listing has no summary,
    no roster row and no transaction.

    Args:
        session: An injected sync ``portopt_db`` session; not owned here.
        symbol: The Yahoo symbol to read, spelled exactly as stored.

    Returns:
        The read; see :class:`InstrumentRead` for what each status means. A transaction
        ``value`` is in US dollars whatever the ``quote_currency``.

    Raises:
        sqlalchemy.exc.DBAPIError: The database failed a read, the statement limit
            included.
    """
    from fund.readers import insiders_reader

    return read_instrument(
        session,
        symbol,
        lambda instrument_id: insiders_reader(session).insiders(instrument_id),
        _insiders_are_empty,
    )


def instrument_options(session: Any, symbol: str) -> InstrumentRead[OptionsView]:
    """Read the newest options snapshot of one listing, for the OMON screen.

    The view carries the expiry list and the contracts of the nearest expiry only; the
    other expiries are read one at a time with :func:`options_expiry`. It is ``None``,
    and the status ``NO_DATA``, when no snapshot is stored.

    Args:
        session: An injected sync ``portopt_db`` session; not owned here.
        symbol: The Yahoo symbol to read, spelled exactly as stored.

    Returns:
        The read; see :class:`InstrumentRead` for what each status means. Strikes and
        prices are per share in the unit of its ``quote_currency``.

    Raises:
        sqlalchemy.exc.DBAPIError: The database failed a read, the statement limit
            included.
    """
    from fund.readers import options_reader

    return read_instrument(
        session,
        symbol,
        lambda instrument_id: options_reader(session).options(instrument_id),
        _options_are_empty,
    )


def options_expiry(
    session: Any, symbol: str, as_of: dt.date, expiry: dt.date
) -> InstrumentRead[OptionsExpiryView]:
    """Read the contracts of one expiry of one options snapshot of one listing.

    The view is ``None``, and the status ``NO_DATA``, when no contract matches the
    snapshot date and expiry, as for a pair the listing never had.

    Args:
        session: An injected sync ``portopt_db`` session; not owned here.
        symbol: The Yahoo symbol to read, spelled exactly as stored.
        as_of: The snapshot date, ``OptionsView.as_of``.
        expiry: The expiry date, one of ``OptionsView.expiries``.

    Returns:
        The read; see :class:`InstrumentRead` for what each status means.

    Raises:
        sqlalchemy.exc.DBAPIError: The database failed a read, the statement limit
            included.
    """
    from fund.readers import options_reader

    return read_instrument(
        session,
        symbol,
        lambda instrument_id: options_reader(session).expiry(
            instrument_id, as_of, expiry
        ),
        _expiry_is_empty,
    )


def instrument_filings(session: Any, symbol: str) -> InstrumentRead[FilingsView]:
    """Read the stored SEC filings of one listing, for the FIL screen.

    The view is ``None``, and the status ``NO_DATA``, when no filing is stored, as for
    a listing outside the United States and for a fund.

    Args:
        session: An injected sync ``portopt_db`` session; not owned here.
        symbol: The Yahoo symbol to read, spelled exactly as stored.

    Returns:
        The read; see :class:`InstrumentRead` for what each status means.

    Raises:
        sqlalchemy.exc.DBAPIError: The database failed a read, the statement limit
            included.
    """
    from fund.readers import filings_reader

    return read_instrument(
        session,
        symbol,
        lambda instrument_id: filings_reader(session).filings(instrument_id),
        _filings_are_empty,
    )


def instrument_news(session: Any, symbol: str) -> InstrumentRead[NewsFeed]:
    """Read the newest stored articles of one listing, without bodies, for N.

    The view is ``None``, and the status ``NO_DATA``, when no article is stored.

    Args:
        session: An injected sync ``portopt_db`` session; not owned here.
        symbol: The Yahoo symbol to read, spelled exactly as stored.

    Returns:
        The read; see :class:`InstrumentRead` for what each status means.

    Raises:
        sqlalchemy.exc.DBAPIError: The database failed a read, the statement limit
            included.
    """
    from fund.readers import news_reader

    return read_instrument(
        session,
        symbol,
        lambda instrument_id: news_reader(session).news(instrument_id),
        _news_is_empty,
    )


def news_article(
    session: Any, symbol: str, news_uuid: str
) -> InstrumentRead[NewsArticle]:
    """Read the body of one stored article of one listing and where else it appeared.

    The view is ``None``, and the status ``NO_DATA``, only when the listing has no
    article under ``news_uuid``; an article without a stored body is a view whose
    ``body`` is ``None``.

    Args:
        session: An injected sync ``portopt_db`` session; not owned here.
        symbol: The Yahoo symbol to read, spelled exactly as stored.
        news_uuid: Yahoo's article id, ``NewsItem.news_uuid``.

    Returns:
        The read; see :class:`InstrumentRead` for what each status means.

    Raises:
        sqlalchemy.exc.DBAPIError: The database failed a read, the statement limit
            included.
    """
    from fund.readers import news_reader

    return read_instrument(
        session,
        symbol,
        lambda instrument_id: news_reader(session).article(instrument_id, news_uuid),
    )


def instrument_events(session: Any, symbol: str) -> InstrumentRead[EventsView]:
    """Read the earnings dates, dividends and splits of one listing, for EVT.

    The view is ``None``, and the status ``NO_DATA``, when the listing has no earnings
    date, no dividend and no split.

    Args:
        session: An injected sync ``portopt_db`` session; not owned here.
        symbol: The Yahoo symbol to read, spelled exactly as stored.

    Returns:
        The read; see :class:`InstrumentRead` for what each status means. A dividend
        amount is per share in the unit of its ``quote_currency``.

    Raises:
        sqlalchemy.exc.DBAPIError: The database failed a read, the statement limit
            included.
    """
    from fund.readers import events_reader

    return read_instrument(
        session,
        symbol,
        lambda instrument_id: events_reader(session).events(instrument_id),
        _events_are_empty,
    )


def calendar_rows(
    session: Any, kind: CalendarKind, start: dt.date, end: dt.date
) -> CalendarView:
    """Read the rows of one market-wide calendar inside a date window, for CAL.

    Args:
        session: An injected sync ``portopt_db`` session; not owned here.
        kind: Which of the four calendars to read.
        start: The first day of the window.
        end: The last day of the window, inclusive.

    Returns:
        The view, with no rows, a zero total and no stamp for an empty window.

    Raises:
        ValueError: ``end`` is before ``start`` or the window is wider than
            ``CALENDAR_MAX_DAYS`` days; nothing was read.
        sqlalchemy.exc.DBAPIError: The database failed a read, the statement limit
            included; the reader has rolled the session back.
    """
    from fund.readers import calendar_reader

    return calendar_reader(session).calendar(kind, start, end)


def calendar_ticker_known(session: Any, symbol: str) -> bool:
    """Say whether a calendar row's ticker is a listing of the instrument universe.

    A calendar names companies by Yahoo's own ticker, which is not always a symbol the
    universe holds, so the screen asks before it links the ticker to the workspace.

    Args:
        session: An injected sync ``portopt_db`` session; not owned here.
        symbol: The ticker of the calendar row, matched exactly and case-sensitively.

    Returns:
        ``True`` when a listing, delisted or not, carries exactly that Yahoo symbol.

    Raises:
        sqlalchemy.exc.DBAPIError: The database failed the lookup; the caller's
            session scope ends the transaction.
    """
    from fund.readers import price_reader

    return price_reader(session).instrument_for(symbol) is not None


__all__ = [
    "CalendarRead",
    "calendar_rows",
    "calendar_ticker_known",
    "instrument_events",
    "instrument_filings",
    "instrument_holders",
    "instrument_insiders",
    "instrument_news",
    "instrument_options",
    "news_article",
    "options_expiry",
]
