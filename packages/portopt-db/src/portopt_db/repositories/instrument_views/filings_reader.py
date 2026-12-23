"""The reader behind the FIL screen: an instrument's stored SEC filings.

:class:`FilingsReadRepository` implements :class:`~portopt_db.ports.FilingsReader` on one
SQLAlchemy session. ``sec_filings`` grows with every filing Yahoo reports, so the list is
cut to the newest ``FILINGS_LIMIT`` while the total and the count per form type cover
every stored filing. It writes nothing: every public method opens a read-only
transaction under a statement limit through
:func:`~portopt_db.repositories.read_only.reading`.
"""

from __future__ import annotations

import datetime as dt
import uuid

import sqlalchemy as sa
from sqlalchemy.orm import Session

from portopt_db.instrument_views import READ_TIMEOUT_MS
from portopt_db.models.market_data.yfinance_data import SecFiling
from portopt_db.repositories.read_only import reading
from portopt_db.stored_views import FILINGS_LIMIT, Filing, FilingsView, FormCount


def _newest_filings(session: Session, instrument_id: uuid.UUID) -> list[SecFiling]:
    # ``form_type`` and ``title`` complete the table's unique key, so a day with more
    # filings than fit under the limit is cut at the same row on every read.
    return list(
        session.execute(
            sa.select(SecFiling)
            .where(SecFiling.instrument_id == instrument_id)
            .order_by(
                SecFiling.filing_date.desc(), SecFiling.form_type, SecFiling.title
            )
            .limit(FILINGS_LIMIT)
        ).scalars()
    )


def _filing(row: SecFiling) -> Filing:
    return Filing(
        filing_date=row.filing_date,
        form_type=row.form_type,
        title=row.title,
        url=row.url,
    )


def _total_and_stamp(
    session: Session, instrument_id: uuid.UUID
) -> tuple[int, dt.datetime | None]:
    total, newest = session.execute(
        sa.select(sa.func.count(), sa.func.max(SecFiling.updated_at)).where(
            SecFiling.instrument_id == instrument_id
        )
    ).one()
    return int(total), newest


def _form_counts(session: Session, instrument_id: uuid.UUID) -> tuple[FormCount, ...]:
    filings = sa.func.count().label("filings")
    rows = session.execute(
        sa.select(SecFiling.form_type, filings)
        .where(SecFiling.instrument_id == instrument_id)
        .group_by(SecFiling.form_type)
        .order_by(filings.desc(), SecFiling.form_type)
    ).all()
    return tuple(FormCount(form_type, int(count)) for form_type, count in rows)


class FilingsReadRepository:
    """Reads one instrument's SEC filings for the cockpit without ever writing.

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

    def filings(self, instrument_id: uuid.UUID) -> FilingsView:
        """Read the stored SEC filings of an instrument.

        Args:
            instrument_id: The instrument's primary key.

        Returns:
            The newest ``FILINGS_LIMIT`` filings ordered by filing date descending,
            then form type and title; the uncapped count of stored filings; the count
            per form type, the most frequent first and then by name; and the newest
            ``updated_at`` among every stored filing, including those beyond the limit.
            A missing link is ``None`` and text is returned as stored. An instrument
            with no filings gets empty tuples, a zero total and no stamp.

        Raises:
            sqlalchemy.exc.DBAPIError: If the database fails the read, including the
                statement limit; the session has been rolled back.
        """
        with reading(self._session, READ_TIMEOUT_MS):
            session = self._session
            newest = _newest_filings(session, instrument_id)
            total, updated_at = _total_and_stamp(session, instrument_id)
            return FilingsView(
                filings=tuple(_filing(row) for row in newest),
                total=total,
                forms=_form_counts(session, instrument_id),
                updated_at=updated_at,
            )
