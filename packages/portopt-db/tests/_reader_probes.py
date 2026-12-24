"""What the tests of the read-only repositories look at besides their answers.

A repository behind a cockpit screen must send only bounded statements and unwind the
session when the database fails; these helpers let a test observe both without a server.
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from types import SimpleNamespace
from typing import Any, NoReturn

from sqlalchemy import event
from sqlalchemy.exc import OperationalError
from sqlalchemy.orm import Session


@contextmanager
def captured_sql(session: Session) -> Iterator[list[str]]:
    """Collect the SQL text of every statement the session's connection sends.

    Args:
        session: The session whose connection is watched while the block runs.

    Yields:
        The statements, in the order they were sent.
    """
    seen: list[str] = []

    def record(_conn: Any, _cursor: Any, statement: str, *_rest: Any) -> None:
        seen.append(statement)

    connection = session.connection()
    event.listen(connection, "before_cursor_execute", record)
    try:
        yield seen
    finally:
        event.remove(connection, "before_cursor_execute", record)


class FailingSession:
    """A session whose every statement fails like a lost connection.

    Attributes:
        rollbacks: How many times the session was rolled back.
    """

    def __init__(self) -> None:
        """Start with no rollback counted."""
        self.rollbacks = 0

    def get_bind(self) -> SimpleNamespace:
        """Name a dialect on which the read-only setup sends nothing."""
        return SimpleNamespace(dialect=SimpleNamespace(name="sqlite"))

    def execute(self, *_args: object, **_kwargs: object) -> NoReturn:
        """Fail every statement.

        Raises:
            OperationalError: Always.
        """
        raise OperationalError("SELECT 1", {}, Exception("connection lost"))

    def rollback(self) -> None:
        """Count the rollback."""
        self.rollbacks += 1
