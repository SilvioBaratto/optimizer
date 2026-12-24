"""The reader behind the OMON screen: an instrument's newest options snapshot.

:class:`OptionsReadRepository` implements :class:`~portopt_db.ports.OptionsReader` on one
SQLAlchemy session. A snapshot of ``options_chain`` can hold about 3,000 contracts over
two dozen expiries, so the listing read returns the expiry list with the contracts of the
nearest expiry only and a second read returns one expiry at a time, cut at
``OPTIONS_EXPIRY_LIMIT``. Every query is keyed by the instrument (and the snapshot date
once it is known), so the table's unique index serves it and no read scans the whole
chain. It writes nothing: every public method opens a read-only transaction under a
statement limit through :func:`~portopt_db.repositories.read_only.reading`.
"""

from __future__ import annotations

import datetime as dt
import uuid
from collections.abc import Sequence

import sqlalchemy as sa
from sqlalchemy.orm import Session

from portopt_db.instrument_views import READ_TIMEOUT_MS
from portopt_db.models.market_data.yfinance_data import OptionContract as StoredContract
from portopt_db.repositories.instrument_views._values import to_decimal
from portopt_db.repositories.read_only import reading
from portopt_db.stored_views import (
    OPTIONS_EXPIRY_LIMIT,
    ExpiryCount,
    OptionContract,
    OptionsExpiryView,
    OptionsView,
)


def _newest_snapshot(session: Session, instrument_id: uuid.UUID) -> dt.date | None:
    return session.execute(
        sa.select(sa.func.max(StoredContract.as_of)).where(
            StoredContract.instrument_id == instrument_id
        )
    ).scalar_one()


def _expiry_counts(
    session: Session, instrument_id: uuid.UUID, as_of: dt.date
) -> tuple[ExpiryCount, ...]:
    rows = session.execute(
        sa.select(StoredContract.expiry, sa.func.count())
        .where(
            StoredContract.instrument_id == instrument_id,
            StoredContract.as_of == as_of,
        )
        .group_by(StoredContract.expiry)
        .order_by(StoredContract.expiry)
    ).all()
    return tuple(ExpiryCount(expiry, int(contracts)) for expiry, contracts in rows)


def _nearest_expiry(expiries: Sequence[ExpiryCount], as_of: dt.date) -> dt.date:
    # An expiry before the snapshot date has already lapsed, so the screen opens on the
    # nearest live one and falls back to the oldest only when the whole snapshot has
    # lapsed, which keeps the panel from opening empty. ``expiries`` is ascending and
    # never empty here.
    return next(
        (entry.expiry for entry in expiries if entry.expiry >= as_of),
        expiries[0].expiry,
    )


def _contracts_of_expiry(
    session: Session, instrument_id: uuid.UUID, as_of: dt.date, expiry: dt.date
) -> list[StoredContract]:
    # ``contract_symbol`` completes the table's unique key, so two contracts sharing a
    # strike and a type (an adjusted option beside the standard one) keep the same order
    # and the same rows survive the limit on every read.
    return list(
        session.execute(
            sa.select(StoredContract)
            .where(
                StoredContract.instrument_id == instrument_id,
                StoredContract.as_of == as_of,
                StoredContract.expiry == expiry,
            )
            .order_by(
                StoredContract.strike,
                StoredContract.option_type,
                StoredContract.contract_symbol,
            )
            .limit(OPTIONS_EXPIRY_LIMIT)
        ).scalars()
    )


def _contract(row: StoredContract) -> OptionContract:
    return OptionContract(
        strike=to_decimal(row.strike),
        option_type=row.option_type,
        bid=to_decimal(row.bid),
        ask=to_decimal(row.ask),
        last_price=to_decimal(row.last_price),
        volume=row.volume,
        open_interest=row.open_interest,
        implied_volatility=to_decimal(row.implied_volatility),
        in_the_money=row.in_the_money,
        contract_symbol=row.contract_symbol,
    )


def _expiry_view(
    session: Session, instrument_id: uuid.UUID, as_of: dt.date, expiry: dt.date
) -> OptionsExpiryView:
    rows = _contracts_of_expiry(session, instrument_id, as_of, expiry)
    return OptionsExpiryView(
        as_of=as_of, expiry=expiry, contracts=tuple(_contract(row) for row in rows)
    )


class OptionsReadRepository:
    """Reads one instrument's options snapshot for the cockpit without ever writing.

    The repository holds no state beyond its session, so one instance serves a session
    for as long as the caller keeps it.
    """

    def __init__(self, session: Session) -> None:
        """Bind the reader to a session.

        Args:
            session: The session to read through. Each read makes its current
                transaction read-only; the caller owns its end.
        """
        self._session = session

    def options(self, instrument_id: uuid.UUID) -> OptionsView:
        """Read the newest options snapshot of an instrument, without the whole chain.

        Args:
            instrument_id: The instrument's primary key.

        Returns:
            The newest snapshot date, every expiry of that snapshot with its uncapped
            contract count in ascending order, and the contracts of the nearest expiry
            on or after the snapshot date (the smallest expiry when none is later),
            ordered by strike, type and contract symbol and cut at
            ``OPTIONS_EXPIRY_LIMIT``. A stored NULL is ``None`` and an implied
            volatility is returned as stored. An instrument with no options gets
            ``OptionsView(None, (), None)``.

        Raises:
            sqlalchemy.exc.DBAPIError: If the database fails the read, including the
                statement limit; the session has been rolled back.
        """
        with reading(self._session, READ_TIMEOUT_MS):
            session = self._session
            as_of = _newest_snapshot(session, instrument_id)
            if as_of is None:
                return OptionsView(None, (), None)
            expiries = _expiry_counts(session, instrument_id, as_of)
            nearest = _nearest_expiry(expiries, as_of)
            return OptionsView(
                as_of=as_of,
                expiries=expiries,
                first=_expiry_view(session, instrument_id, as_of, nearest),
            )

    def expiry(
        self, instrument_id: uuid.UUID, as_of: dt.date, expiry: dt.date
    ) -> OptionsExpiryView:
        """Read the contracts of one expiry of one snapshot.

        Args:
            instrument_id: The instrument's primary key.
            as_of: The snapshot date, as the listing read returned it.
            expiry: The expiry date to read.

        Returns:
            The contracts of that snapshot and expiry ordered by strike, type and
            contract symbol and cut at ``OPTIONS_EXPIRY_LIMIT``, with the two dates
            echoed back. A snapshot or expiry with no rows gives an empty tuple.

        Raises:
            sqlalchemy.exc.DBAPIError: If the database fails the read, including the
                statement limit; the session has been rolled back.
        """
        with reading(self._session, READ_TIMEOUT_MS):
            return _expiry_view(self._session, instrument_id, as_of, expiry)
