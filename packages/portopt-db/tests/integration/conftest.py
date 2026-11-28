"""Fixtures for the PostgreSQL integration suite.

The suite needs a real server because the code under test is PostgreSQL-specific:
``ON CONFLICT ON CONSTRAINT`` (SQLite drops the target) and the append-only
triggers on ``human_audit_log``. It is keyed on its own ``PORTOPT_TEST_DATABASE_URL``
and refuses a database whose name does not end in ``_test``, the compose stack's
published port 54320 and the very database ``DATABASE_URL`` names, judged on the
connection parameters the psycopg2 dialect would pass and ``PGHOST``/``PGHOSTADDR``/
``PGPORT``/``PGDATABASE`` (``_live_database_guard``), so it can never run against the
live ``optimizer_db``. Input the guard cannot read is refused too.
"""

from __future__ import annotations

import os
from collections.abc import Iterator
from pathlib import Path

import pytest
from _live_database_guard import live_database_refusal
from alembic.config import Config
from sqlalchemy import create_engine
from sqlalchemy.engine import Connection, Engine
from sqlalchemy.orm import Session

from alembic import command
from portopt_db.config import pin_postgres_driver

_URL_VARIABLE = "PORTOPT_TEST_DATABASE_URL"
_PACKAGE_ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture(scope="session")
def pg_url() -> str:
    """Return the scratch database URL, or skip when none is configured."""
    url = os.environ.get(_URL_VARIABLE, "")
    if not url:
        pytest.skip(f"{_URL_VARIABLE} is not set")
    refusal = live_database_refusal(
        url, live_url=os.environ.get("DATABASE_URL"), environ=os.environ
    )
    if refusal is not None:
        pytest.fail(f"{_URL_VARIABLE} {refusal}")
    return url


@pytest.fixture(scope="session")
def pg_engine(pg_url: str) -> Iterator[Engine]:
    """Migrate the scratch database to head and yield an engine on it."""
    config = Config(str(_PACKAGE_ROOT / "alembic.ini"))
    config.set_main_option("script_location", str(_PACKAGE_ROOT / "alembic"))
    with pytest.MonkeyPatch.context() as patch:
        patch.setenv("DATABASE_URL", pg_url)
        command.upgrade(config, "head")
    engine = create_engine(pin_postgres_driver(pg_url))
    yield engine
    engine.dispose()


@pytest.fixture
def pg_connection(pg_engine: Engine) -> Iterator[Connection]:
    """A connection inside an outer transaction that is rolled back after the test."""
    with pg_engine.connect() as connection:
        transaction = connection.begin()
        try:
            yield connection
        finally:
            transaction.rollback()


@pytest.fixture
def pg_session(pg_connection: Connection) -> Iterator[Session]:
    """A session bound to the rolled-back connection; ``_upsert`` savepoints nest in it."""
    with Session(
        bind=pg_connection, join_transaction_mode="create_savepoint"
    ) as session:
        yield session
