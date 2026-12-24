"""``fund.observe`` reads for the instrument screens: SEC, DES, FA and ANR.

Every function resolves one Yahoo symbol to a listing through the price port of
``fund.readers`` and then reads one view of what is stored for it through the matching
reader port, so a screen gets the view together with a status that says why there is
none to draw. The reads never write and never commit; the repositories behind the
view readers make the session's transaction read-only and bound each read in time.

The symbol lookup is a single indexed read that runs before that guard, so it is
neither read-only nor time-limited, and a database error in it propagates with the
session's transaction still open: the caller owns the session, and ending its scope
discards the transaction. A failure in a view reader leaves the session already
rolled back by the reader.

The module is re-exported by :mod:`fund.observe`. It imports only the standard library
at module load; ``fund.readers``, and through it every repository, is imported inside
the function bodies, so ``import fund.observe`` stays free of the database layer.
"""

from __future__ import annotations

import dataclasses
import datetime as dt
import uuid
from collections.abc import Callable, Sized
from dataclasses import dataclass
from enum import Enum
from typing import TYPE_CHECKING, Any, Generic, TypeVar

if TYPE_CHECKING:
    from portopt_db.instrument_views import (
        AnalystView,
        EstimatesView,
        PeriodKind,
        ProfileView,
        SecuritySummary,
        StatementKind,
        StatementSummary,
        StatementTable,
        SurprisesView,
    )

T = TypeVar("T")


class InstrumentStatus(str, Enum):
    """Why an :class:`InstrumentRead` has the view it has."""

    OK = "ok"
    NO_INSTRUMENT = "no_instrument"
    DELISTED = "delisted"
    NO_DATA = "no_data"


@dataclass(frozen=True)
class InstrumentRead(Generic[T]):
    """One view of one listing's stored data, with the status the screens show.

    Attributes:
        symbol: The Yahoo symbol that was asked for, as given.
        status: ``NO_INSTRUMENT`` when no listing carries the symbol exactly (a
            lower-case spelling finds nothing); ``DELISTED`` for a listing marked
            delisted, whatever it holds; ``NO_DATA`` for an active listing the view has
            nothing stored for; ``OK`` otherwise.
        name: The listing's stored name, or the profile's full name when the profile
            was read and has one; ``None`` for an unknown symbol or a listing without
            a name.
        quote_currency: The profile's quote currency as Yahoo spells it (``GBp`` is
            pence), the unit of the price targets; ``None`` for an unknown symbol or a
            profile with no currency.
        delisted_at: The delisting date of a delisted listing, else ``None``.
        view: The view, or ``None`` when the symbol is unknown or nothing is stored for
            the view, in every status. A delisted listing keeps the view it has.
    """

    symbol: str
    status: InstrumentStatus
    name: str | None
    quote_currency: str | None
    delisted_at: dt.date | None
    view: T | None


def _never_empty(_: object) -> bool:
    return False


def _has_no_items(view: Sized) -> bool:
    return not view


def _summary_stamps(summary: SecuritySummary) -> tuple[dt.date | None, ...]:
    return (
        summary.profile_updated_at,
        summary.estimates_updated_at,
        summary.recommendations_updated_at,
        summary.target_updated_at,
        summary.holders_updated_at,
        summary.insiders_updated_at,
        summary.options_as_of,
        summary.filings_newest,
        summary.news_fetched_at,
        summary.news_newest,
        summary.events_updated_at,
        summary.next_earnings,
        summary.holdings_updated_at,
        summary.mix_updated_at,
    )


def _summary_counts(summary: SecuritySummary) -> tuple[int, ...]:
    return (
        len(summary.statements),
        summary.actions_total,
        summary.insider_transactions,
        summary.options_expiries,
        summary.filings_total,
        summary.news_total,
        summary.dividends_total,
        summary.holdings_count,
    )


def _summary_is_empty(summary: SecuritySummary) -> bool:
    # Every domain counts, so a listing that stores only filings or news still opens the
    # hub instead of reading as unknown; an analyst count of zero is a stored snapshot.
    # The listing's type is left out: nearly every listing has one.
    return (
        summary.analyst_count is None
        and all(stamp is None for stamp in _summary_stamps(summary))
        and not any(_summary_counts(summary))
    )


def _estimates_are_empty(view: EstimatesView) -> bool:
    return not (
        view.earnings or view.revenue or view.growth or view.eps_trend or view.revisions
    )


def _surprises_are_empty(view: SurprisesView) -> bool:
    return not (view.history or view.dates)


def _analysts_are_empty(view: AnalystView) -> bool:
    return not (view.recommendations or view.actions or view.target is not None)


def _status(delisted_at: dt.date | None, view: object | None) -> InstrumentStatus:
    if delisted_at is not None:
        return InstrumentStatus.DELISTED
    return InstrumentStatus.NO_DATA if view is None else InstrumentStatus.OK


def read_instrument(
    session: Any,
    symbol: str,
    read: Callable[[uuid.UUID], T | None],
    is_empty: Callable[[T], bool] = _never_empty,
) -> InstrumentRead[T]:
    """Resolve ``symbol`` to a listing and read one view of it, with a status.

    The shared core of every instrument read: :mod:`fund.observe_instrument` and
    :mod:`fund.observe_stored` each wrap it around one reader method.

    Args:
        session: An injected sync ``portopt_db`` session; not owned here.
        symbol: The Yahoo symbol, spelled exactly as stored; a different case finds no
            listing.
        read: Reads the view for the listing's id; ``None`` means no row exists.
        is_empty: Whether a view the reader returned holds nothing worth showing, which
            makes it ``None`` in the answer.

    Returns:
        The read; see :class:`InstrumentRead` for what each status means.

    Raises:
        sqlalchemy.exc.DBAPIError: The database failed the symbol lookup or ``read``;
            it propagates unchanged.
    """
    # Imported here so ``import fund.observe`` does not load the database layer.
    from fund.readers import price_reader, profile_reader

    instrument = price_reader(session).instrument_for(symbol)
    if instrument is None:
        return InstrumentRead(
            symbol=symbol,
            status=InstrumentStatus.NO_INSTRUMENT,
            name=None,
            quote_currency=None,
            delisted_at=None,
            view=None,
        )
    found = read(instrument.id)
    view = None if found is None or is_empty(found) else found
    return InstrumentRead(
        symbol=symbol,
        status=_status(instrument.delisted_at, view),
        name=instrument.name,
        quote_currency=profile_reader(session).quote_currency(instrument.id),
        delisted_at=instrument.delisted_at,
        view=view,
    )


def security_summary(session: Any, symbol: str) -> InstrumentRead[SecuritySummary]:
    """Read what is stored for one listing, for the SEC hub screen.

    The view is the fetch stamps and counts of every domain, never a figure. It is
    ``None``, and the status ``NO_DATA``, when no domain has a row: no profile stamp,
    no statement group, no estimate stamp, no analyst rating or count, no price-target
    stamp, no rating change, and no holders, insiders, options, filings, news, event,
    holdings or mix stamp or count. The listing's type alone is not stored data.

    Args:
        session: An injected sync ``portopt_db`` session; not owned here.
        symbol: The Yahoo symbol to read, spelled exactly as stored.

    Returns:
        The read; see :class:`InstrumentRead` for what each status means.

    Raises:
        sqlalchemy.exc.DBAPIError: The database failed a read, the statement limit
            included. A failure in the view reader has rolled the session back; one in
            the symbol lookup, which runs before that guard, has not, and the
            caller's session scope ends the transaction.
    """
    from fund.readers import security_summary_reader

    return read_instrument(
        session,
        symbol,
        lambda instrument_id: security_summary_reader(session).summary(instrument_id),
        _summary_is_empty,
    )


def instrument_profile(session: Any, symbol: str) -> InstrumentRead[ProfileView]:
    """Read the stored profile of one listing, for the DES screen.

    The view is ``None``, and the status ``NO_DATA``, for a listing without a
    ``ticker_profiles`` row. The read's ``name`` is the profile's full name when it has
    one, else the listing's.

    Args:
        session: An injected sync ``portopt_db`` session; not owned here.
        symbol: The Yahoo symbol to read, spelled exactly as stored.

    Returns:
        The read; see :class:`InstrumentRead` for what each status means.

    Raises:
        sqlalchemy.exc.DBAPIError: The database failed a read, the statement limit
            included. A failure in the view reader has rolled the session back; one in
            the symbol lookup, which runs before that guard, has not, and the
            caller's session scope ends the transaction.
    """
    from fund.readers import profile_reader

    profile_answer = read_instrument(
        session,
        symbol,
        lambda instrument_id: profile_reader(session).profile(instrument_id),
    )
    if profile_answer.view is None or not profile_answer.view.name:
        return profile_answer
    return dataclasses.replace(profile_answer, name=profile_answer.view.name)


def statement_overview(
    session: Any, symbol: str
) -> InstrumentRead[tuple[StatementSummary, ...]]:
    """List which statement groups are stored for one listing, for the FA screen.

    The view is ``None``, and the status ``NO_DATA``, when no statement group is
    stored, as for a fund.

    Args:
        session: An injected sync ``portopt_db`` session; not owned here.
        symbol: The Yahoo symbol to read, spelled exactly as stored.

    Returns:
        The read; see :class:`InstrumentRead` for what each status means.

    Raises:
        sqlalchemy.exc.DBAPIError: The database failed a read, the statement limit
            included. A failure in the view reader has rolled the session back; one in
            the symbol lookup, which runs before that guard, has not, and the
            caller's session scope ends the transaction.
    """
    from fund.readers import fundamentals_reader

    return read_instrument(
        session,
        symbol,
        lambda instrument_id: tuple(
            fundamentals_reader(session).statement_summaries(instrument_id)
        ),
        _has_no_items,
    )


def instrument_statement(
    session: Any, symbol: str, kind: StatementKind, period_kind: PeriodKind
) -> InstrumentRead[StatementTable]:
    """Read the newest periods of one statement group of one listing, for FA.

    The view is ``None``, and the status ``NO_DATA``, when the group has no row, which
    includes a ``kind`` and ``period_kind`` pair the ingestion never writes.

    Args:
        session: An injected sync ``portopt_db`` session; not owned here.
        symbol: The Yahoo symbol to read, spelled exactly as stored.
        kind: The statement or the valuation panel.
        period_kind: ``ANNUAL`` or ``QUARTERLY`` for a statement, ``POINT_IN_TIME`` for
            the valuation panel.

    Returns:
        The read; see :class:`InstrumentRead` for what each status means.

    Raises:
        sqlalchemy.exc.DBAPIError: The database failed a read, the statement limit
            included. A failure in the view reader has rolled the session back; one in
            the symbol lookup, which runs before that guard, has not, and the
            caller's session scope ends the transaction.
    """
    from fund.readers import fundamentals_reader

    return read_instrument(
        session,
        symbol,
        lambda instrument_id: fundamentals_reader(session).statement_table(
            instrument_id, kind, period_kind
        ),
    )


def instrument_estimates(session: Any, symbol: str) -> InstrumentRead[EstimatesView]:
    """Read the forward estimates of one listing, for the ANR screen.

    The view is ``None``, and the status ``NO_DATA``, when all five estimate tables
    (earnings, revenue, growth, EPS trend and revisions) hold no row for it.

    Args:
        session: An injected sync ``portopt_db`` session; not owned here.
        symbol: The Yahoo symbol to read, spelled exactly as stored.

    Returns:
        The read; see :class:`InstrumentRead` for what each status means.

    Raises:
        sqlalchemy.exc.DBAPIError: The database failed a read, the statement limit
            included. A failure in the view reader has rolled the session back; one in
            the symbol lookup, which runs before that guard, has not, and the
            caller's session scope ends the transaction.
    """
    from fund.readers import fundamentals_reader

    return read_instrument(
        session,
        symbol,
        lambda instrument_id: fundamentals_reader(session).estimates(instrument_id),
        _estimates_are_empty,
    )


def instrument_surprises(session: Any, symbol: str) -> InstrumentRead[SurprisesView]:
    """Read the earnings surprises and earnings dates of one listing, for ANR.

    The view is ``None``, and the status ``NO_DATA``, when the listing has neither a
    reported quarter nor an earnings date.

    Args:
        session: An injected sync ``portopt_db`` session; not owned here.
        symbol: The Yahoo symbol to read, spelled exactly as stored.

    Returns:
        The read; see :class:`InstrumentRead` for what each status means.

    Raises:
        sqlalchemy.exc.DBAPIError: The database failed a read, the statement limit
            included. A failure in the view reader has rolled the session back; one in
            the symbol lookup, which runs before that guard, has not, and the
            caller's session scope ends the transaction.
    """
    from fund.readers import fundamentals_reader

    return read_instrument(
        session,
        symbol,
        lambda instrument_id: fundamentals_reader(session).surprises(instrument_id),
        _surprises_are_empty,
    )


def instrument_analysts(session: Any, symbol: str) -> InstrumentRead[AnalystView]:
    """Read the analyst ratings, price targets and rating changes of one listing.

    The view is ``None``, and the status ``NO_DATA``, when the listing has no rating
    snapshot, no rating change and no price target, as for most funds and for a stock
    no analyst covers.

    Args:
        session: An injected sync ``portopt_db`` session; not owned here.
        symbol: The Yahoo symbol to read, spelled exactly as stored.

    Returns:
        The read; see :class:`InstrumentRead` for what each status means. Price targets
        are in the unit of its ``quote_currency``.

    Raises:
        sqlalchemy.exc.DBAPIError: The database failed a read, the statement limit
            included. A failure in the view reader has rolled the session back; one in
            the symbol lookup, which runs before that guard, has not, and the
            caller's session scope ends the transaction.
    """
    from fund.readers import analyst_reader

    return read_instrument(
        session,
        symbol,
        lambda instrument_id: analyst_reader(session).analysts(instrument_id),
        _analysts_are_empty,
    )


__all__ = [
    "InstrumentRead",
    "InstrumentStatus",
    "instrument_analysts",
    "instrument_estimates",
    "instrument_profile",
    "instrument_statement",
    "instrument_surprises",
    "read_instrument",
    "security_summary",
    "statement_overview",
]
