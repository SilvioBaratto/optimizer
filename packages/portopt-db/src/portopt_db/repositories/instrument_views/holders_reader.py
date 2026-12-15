"""The reader behind the HDS screen's holders panels: ownership, institutions and funds.

:class:`HoldersReadRepository` implements :class:`~portopt_db.ports.HoldersReader` on one
SQLAlchemy session. ``major_holders`` holds one row per instrument; the institutional and
fund holder tables hold the largest positions Yahoo reports, so each is read from its
largest position down and cut at ``HOLDER_LIMIT``. It writes nothing: every public method
opens a read-only transaction under a statement limit through
:func:`~portopt_db.repositories.read_only.reading`.
"""

from __future__ import annotations

import datetime as dt
import uuid
from collections.abc import Sequence
from typing import TypeAlias, TypeVar

import sqlalchemy as sa
from sqlalchemy.orm import Session

from portopt_db.instrument_views import READ_TIMEOUT_MS
from portopt_db.models.market_data.yfinance_data import (
    InstitutionalHolder,
    MutualFundHolder,
)
from portopt_db.models.market_data.yfinance_data import MajorHolders as StoredBreakdown
from portopt_db.repositories.instrument_views._values import to_decimal
from portopt_db.repositories.read_only import reading
from portopt_db.stored_views import HOLDER_LIMIT, HolderRow, HoldersView, MajorHolders

StoredHolder: TypeAlias = InstitutionalHolder | MutualFundHolder
# The two holder tables share every column the reader uses but no base class, so a
# constrained variable keeps each query's row type exact instead of widening it.
_HolderT = TypeVar("_HolderT", InstitutionalHolder, MutualFundHolder)


def _breakdown(session: Session, instrument_id: uuid.UUID) -> StoredBreakdown | None:
    return session.execute(
        sa.select(StoredBreakdown).where(StoredBreakdown.instrument_id == instrument_id)
    ).scalar_one_or_none()


def _major(row: StoredBreakdown) -> MajorHolders:
    return MajorHolders(
        insiders_percent=to_decimal(row.insiders_percent_held),
        institutions_percent=to_decimal(row.institutions_percent_held),
        institutions_float_percent=to_decimal(row.institutions_float_percent_held),
        institutions_count=row.institutions_count,
    )


def _largest_holders(
    session: Session, table: type[_HolderT], instrument_id: uuid.UUID
) -> list[_HolderT]:
    # ``holder_name`` completes the table's unique key, so which rows survive the limit
    # is the same on every read. A position Yahoo gave no size for sorts after every
    # known one, since the database would otherwise put NULL first on a descending sort.
    return list(
        session.execute(
            sa.select(table)
            .where(table.instrument_id == instrument_id)
            .order_by(table.shares.desc().nulls_last(), table.holder_name)
            .limit(HOLDER_LIMIT)
        ).scalars()
    )


def _holder(row: StoredHolder) -> HolderRow:
    return HolderRow(
        name=row.holder_name,
        date_reported=row.date_reported,
        shares=row.shares,
        value=row.value,
        pct_held=to_decimal(row.pct_held),
    )


def _newest_stamp(
    breakdown: StoredBreakdown | None, *holders: Sequence[StoredHolder]
) -> dt.datetime | None:
    stamps = [row.updated_at for group in holders for row in group]
    if breakdown is not None:
        stamps.append(breakdown.updated_at)
    return max(stamps, default=None)


class HoldersReadRepository:
    """Reads one instrument's holders for the cockpit without ever writing.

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

    def holders(self, instrument_id: uuid.UUID) -> HoldersView:
        """Read the stored holders of an instrument.

        Args:
            instrument_id: The instrument's primary key.

        Returns:
            The ownership breakdown or ``None``, and the institutional and the fund
            holders, each ordered by ``shares`` descending (a holder with no size
            last) then name and cut at ``HOLDER_LIMIT``. A stored NULL is ``None`` and
            text is returned as stored. ``updated_at`` is the newest ``updated_at``
            among the rows returned. An instrument with no row has no breakdown, empty
            tuples and no stamp.

        Raises:
            sqlalchemy.exc.DBAPIError: If the database fails the read, including the
                statement limit; the session has been rolled back.
        """
        with reading(self._session, READ_TIMEOUT_MS):
            session = self._session
            breakdown = _breakdown(session, instrument_id)
            institutions = _largest_holders(session, InstitutionalHolder, instrument_id)
            funds = _largest_holders(session, MutualFundHolder, instrument_id)
            return HoldersView(
                major=None if breakdown is None else _major(breakdown),
                institutions=tuple(_holder(row) for row in institutions),
                funds=tuple(_holder(row) for row in funds),
                updated_at=_newest_stamp(breakdown, institutions, funds),
            )
