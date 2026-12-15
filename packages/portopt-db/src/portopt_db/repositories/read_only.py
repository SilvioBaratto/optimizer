"""The read-only transaction setup shared by the readers that must never write.

The table browser and the instrument-screen readers point at the live database from a
terminal, so each of their public methods opens by making the session's transaction
read-only and giving it a statement time limit. The server then refuses a write and
cancels a slow read whatever privileges the connection's role has.
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager

import sqlalchemy as sa
from sqlalchemy.exc import DBAPIError
from sqlalchemy.orm import Session


def begin_read(session: Session, timeout_ms: int) -> None:
    """Make the session's current transaction read-only with a statement limit.

    Nothing is sent unless the session is bound to PostgreSQL, so the unit tests, which
    run on SQLite, are unaffected. Both settings end with the transaction, so the limit
    cannot leak to whatever else the caller does with the connection afterwards.

    Args:
        session: The session to read through. The caller owns the end of its
            transaction.
        timeout_ms: How long the server may spend on one statement before it cancels
            it. It must be at least 1, since PostgreSQL reads 0 as no limit.
    """
    if session.get_bind().dialect.name != "postgresql":
        return
    session.execute(sa.text("SET TRANSACTION READ ONLY"))
    # ``set_config(..., true)`` is local to the transaction, unlike ``SET``.
    session.execute(
        sa.text("SELECT set_config('statement_timeout', :ms, true)"),
        {"ms": str(timeout_ms)},
    )


@contextmanager
def reading(session: Session, timeout_ms: int) -> Iterator[None]:
    """Begin a read-only read and unwind the session if the database fails it.

    Args:
        session: The session to read through.
        timeout_ms: The statement limit, as for :func:`begin_read`.

    Yields:
        Nothing; the body runs its statements once the transaction is read-only.

    Raises:
        sqlalchemy.exc.DBAPIError: Whatever database error the setup or the body
            raised, after the session has been rolled back.
    """
    # A failed statement leaves the transaction aborted until it is rolled back, so every
    # database error is unwound here before it reaches the caller.
    try:
        begin_read(session, timeout_ms)
        yield
    except DBAPIError:
        session.rollback()
        raise
