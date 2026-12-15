"""The reader behind the INS screen's insider panels: summary, roster and transactions.

:class:`InsidersReadRepository` implements :class:`~portopt_db.ports.InsidersReader` on
one SQLAlchemy session. ``insider_purchases`` holds one row per instrument; the roster is
cut to its most recent ``ROSTER_LIMIT`` insiders, and ``insider_transactions`` grows
with every filing, so it is cut to its newest ``INSIDER_TRANSACTION_LIMIT`` rows with a
separate uncapped count. It writes nothing: every public method opens a read-only
transaction under a statement limit through
:func:`~portopt_db.repositories.read_only.reading`.
"""

from __future__ import annotations

import datetime as dt
import uuid

import sqlalchemy as sa
from sqlalchemy.orm import Session

from portopt_db.instrument_views import READ_TIMEOUT_MS
from portopt_db.models.market_data.yfinance_data import (
    InsiderPurchaseSummary,
    InsiderRosterHolder,
)
from portopt_db.models.market_data.yfinance_data import (
    InsiderTransaction as StoredTransaction,
)
from portopt_db.repositories.read_only import reading
from portopt_db.stored_views import (
    INSIDER_TRANSACTION_LIMIT,
    ROSTER_LIMIT,
    InsiderSummary,
    InsidersView,
    InsiderTransaction,
    RosterRow,
)


def _summary_row(
    session: Session, instrument_id: uuid.UUID
) -> InsiderPurchaseSummary | None:
    return session.execute(
        sa.select(InsiderPurchaseSummary).where(
            InsiderPurchaseSummary.instrument_id == instrument_id
        )
    ).scalar_one_or_none()


def _summary(row: InsiderPurchaseSummary) -> InsiderSummary:
    return InsiderSummary(
        purchase_shares=row.purchase_shares,
        sale_shares=row.sale_shares,
        net_shares=row.net_shares,
        total_insider_shares=row.total_insider_shares,
    )


def _recent_roster(
    session: Session, instrument_id: uuid.UUID
) -> list[InsiderRosterHolder]:
    # An insider with no transaction date sorts after every dated one, since the database
    # would otherwise put NULL first on a descending sort. ``insider_name`` completes
    # the table's unique key, so the order, and with it which rows survive the limit, is
    # the same on every read.
    return list(
        session.execute(
            sa.select(InsiderRosterHolder)
            .where(InsiderRosterHolder.instrument_id == instrument_id)
            .order_by(
                InsiderRosterHolder.latest_transaction_date.desc().nulls_last(),
                InsiderRosterHolder.insider_name,
            )
            .limit(ROSTER_LIMIT)
        ).scalars()
    )


def _roster_row(row: InsiderRosterHolder) -> RosterRow:
    return RosterRow(
        name=row.insider_name,
        position=row.position,
        most_recent_transaction=row.most_recent_transaction,
        latest_transaction_date=row.latest_transaction_date,
        shares_owned_directly=row.shares_owned_directly,
    )


def _newest_transactions(
    session: Session, instrument_id: uuid.UUID
) -> list[StoredTransaction]:
    # Yahoo repeats one insider's lots on a day, so ``lot_index`` and then the
    # transaction type, the rest of the table's unique key, keep the cut stable.
    return list(
        session.execute(
            sa.select(StoredTransaction)
            .where(StoredTransaction.instrument_id == instrument_id)
            .order_by(
                StoredTransaction.start_date.desc(),
                StoredTransaction.insider_name,
                StoredTransaction.lot_index,
                StoredTransaction.transaction_type,
            )
            .limit(INSIDER_TRANSACTION_LIMIT)
        ).scalars()
    )


def _transaction(row: StoredTransaction) -> InsiderTransaction:
    return InsiderTransaction(
        start_date=row.start_date,
        insider=row.insider_name,
        position=row.position,
        transaction_type=row.transaction_type,
        shares=row.shares,
        value=row.value,
        ownership=row.ownership,
    )


def _transaction_totals(
    session: Session, instrument_id: uuid.UUID
) -> tuple[int, dt.datetime | None]:
    total, newest = session.execute(
        sa.select(sa.func.count(), sa.func.max(StoredTransaction.updated_at)).where(
            StoredTransaction.instrument_id == instrument_id
        )
    ).one()
    return int(total), newest


def _newest_stamp(
    summary: InsiderPurchaseSummary | None,
    roster: list[InsiderRosterHolder],
    transactions_newest: dt.datetime | None,
) -> dt.datetime | None:
    stamps = [row.updated_at for row in roster]
    if summary is not None:
        stamps.append(summary.updated_at)
    if transactions_newest is not None:
        stamps.append(transactions_newest)
    return max(stamps, default=None)


class InsidersReadRepository:
    """Reads one instrument's insiders for the cockpit without ever writing.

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

    def insiders(self, instrument_id: uuid.UUID) -> InsidersView:
        """Read the insider summary, roster and transactions of an instrument.

        Args:
            instrument_id: The instrument's primary key.

        Returns:
            The six-month summary or ``None``; the roster ordered by latest transaction
            date descending (an insider with no date last) then name, cut at
            ``ROSTER_LIMIT``; the newest ``INSIDER_TRANSACTION_LIMIT`` transactions by
            date, insider name, lot and type; and the uncapped count of stored
            transactions. A stored NULL is ``None`` and text is returned as stored, an
            empty string included. ``updated_at`` is the newest ``updated_at`` among
            the summary, the roster rows returned and every stored transaction. An
            instrument with no row has no summary, empty tuples, a zero count and no
            stamp.

        Raises:
            sqlalchemy.exc.DBAPIError: If the database fails the read, including the
                statement limit; the session has been rolled back.
        """
        with reading(self._session, READ_TIMEOUT_MS):
            session = self._session
            summary = _summary_row(session, instrument_id)
            roster = _recent_roster(session, instrument_id)
            transactions = _newest_transactions(session, instrument_id)
            total, transactions_newest = _transaction_totals(session, instrument_id)
            return InsidersView(
                summary=None if summary is None else _summary(summary),
                roster=tuple(_roster_row(row) for row in roster),
                transactions=tuple(_transaction(row) for row in transactions),
                transactions_total=total,
                updated_at=_newest_stamp(summary, roster, transactions_newest),
            )
