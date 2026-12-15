"""Tests for ``portopt_db.repositories.read_only``, the read-only transaction helper.

The helper is shared by the table browser and the instrument-screen readers, so these
tests pin the one thing they rely on: on PostgreSQL the transaction is made read-only
and given a local statement limit before anything else runs, on SQLite (the unit-test
database) nothing is sent, and a database error unwinds the session before it
propagates. A recording session stands in for the PostgreSQL dialect because the real
behaviour needs a server (``tests/integration`` covers it).
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any, cast

import pytest
from sqlalchemy.exc import OperationalError
from sqlalchemy.orm import Session

from portopt_db.repositories.catalog.table_browser_repository import (
    TableBrowserRepository,
)
from portopt_db.repositories.read_only import begin_read, reading


class _RecordingSession:
    """A session that records what is executed and what is rolled back."""

    def __init__(self, dialect: str, *, fail_with: Exception | None = None) -> None:
        self._dialect = dialect
        self._fail_with = fail_with
        self.statements: list[tuple[str, dict[str, Any] | None]] = []
        self.rollbacks = 0

    def get_bind(self) -> SimpleNamespace:
        return SimpleNamespace(dialect=SimpleNamespace(name=self._dialect))

    def execute(self, statement: object, params: dict[str, Any] | None = None) -> None:
        if self._fail_with is not None:
            raise self._fail_with
        self.statements.append((str(statement), params))

    def rollback(self) -> None:
        self.rollbacks += 1


def _as_session(session: _RecordingSession) -> Session:
    return cast(Session, session)


def _database_error() -> OperationalError:
    return OperationalError("SELECT 1", {}, Exception("connection lost"))


def test_begin_read_sends_nothing_on_sqlite() -> None:
    """SQLite has neither a read-only mode nor ``statement_timeout``."""
    session = _RecordingSession("sqlite")

    begin_read(_as_session(session), 5_000)

    assert session.statements == []


def test_begin_read_makes_the_transaction_read_only_then_sets_the_limit() -> None:
    """Both statements are sent, the limit as a transaction-local setting."""
    session = _RecordingSession("postgresql")

    begin_read(_as_session(session), 5_000)

    assert [text for text, _ in session.statements] == [
        "SET TRANSACTION READ ONLY",
        "SELECT set_config('statement_timeout', :ms, true)",
    ]
    assert session.statements[0][1] is None
    assert session.statements[1][1] == {"ms": "5000"}


def test_begin_read_uses_the_timeout_it_is_given() -> None:
    """There is no default: the caller's limit reaches the server verbatim."""
    session = _RecordingSession("postgresql")

    begin_read(_as_session(session), 750)

    assert session.statements[1][1] == {"ms": "750"}


def test_reading_begins_the_read_before_the_body_runs() -> None:
    session = _RecordingSession("postgresql")

    with reading(_as_session(session), 5_000):
        started = len(session.statements)

    assert started == 2
    assert session.rollbacks == 0


def test_reading_rolls_back_and_reraises_a_database_error() -> None:
    """A failed statement leaves the transaction aborted until it is rolled back."""
    session = _RecordingSession("sqlite")
    error = _database_error()

    with pytest.raises(OperationalError) as raised, reading(_as_session(session), 1):
        raise error

    assert raised.value is error
    assert session.rollbacks == 1


def test_reading_rolls_back_when_the_transaction_setup_itself_fails() -> None:
    """The first statement can be the one that fails, for example a dropped link."""
    session = _RecordingSession("postgresql", fail_with=_database_error())

    with pytest.raises(OperationalError), reading(_as_session(session), 5_000):
        pytest.fail("the body must not run when the read could not be started")

    assert session.rollbacks == 1


def test_reading_leaves_other_errors_alone() -> None:
    """A caller bug is not a database failure, so the session is not unwound."""
    session = _RecordingSession("sqlite")

    with (
        pytest.raises(ValueError, match="bad request"),
        reading(_as_session(session), 1),
    ):
        raise ValueError("bad request")

    assert session.rollbacks == 0


def test_table_browser_reader_passes_its_own_limit_to_the_helper() -> None:
    """The browser keeps the limit it was built with instead of the screens' one."""
    session = _RecordingSession("postgresql")
    repository = TableBrowserRepository(_as_session(session), timeout_ms=1_234)

    assert repository.instrument_labels([]) == {}

    assert [text for text, _ in session.statements] == [
        "SET TRANSACTION READ ONLY",
        "SELECT set_config('statement_timeout', :ms, true)",
    ]
    assert session.statements[1][1] == {"ms": "1234"}
