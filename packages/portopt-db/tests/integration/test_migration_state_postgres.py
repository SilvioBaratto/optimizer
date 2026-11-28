"""``portopt_db.migration_state`` against a real PostgreSQL server and the shipped tree.

Each test gets its own scratch database on the server ``PORTOPT_TEST_DATABASE_URL``
names, created empty and dropped afterwards, so the session database the other
integration tests migrate to head is never touched. The revisions are applied with
Alembic's own ``upgrade`` command, so the stamp the check reads is the one a real
container leaves behind.
"""

from __future__ import annotations

import os
import subprocess
import sys
import uuid
from collections.abc import Iterator
from pathlib import Path

import pytest
from alembic.config import Config
from sqlalchemy import create_engine, make_url, text

from alembic import command
from portopt_db.config import pin_postgres_driver
from portopt_db.migration_state import (
    EXIT_PROCEED,
    EXIT_REFUSED,
    MigrationState,
    inspect_migration_state,
)

pytestmark = pytest.mark.integration

_PACKAGE_ROOT = Path(__file__).resolve().parents[2]
_ALEMBIC_DIR = _PACKAGE_ROOT / "alembic"
# The last revision before the two that delete data; the tree is append-only, so
# both stay the first two pending revisions above it whatever is added later.
_BEFORE_THE_DESTRUCTIVE_PAIR = "b8d0f2a4c6e1"
_DESTRUCTIVE_PAIR = ["2266e24c509f", "8ed6504aee6a"]
_SUBPROCESS_TIMEOUT_SECONDS = 120


@pytest.fixture
def scratch_url(pg_url: str) -> Iterator[str]:
    """Create an empty database next to the test database and drop it afterwards."""
    name = f"migration_state_{uuid.uuid4().hex[:12]}_test"
    admin = create_engine(pin_postgres_driver(pg_url), isolation_level="AUTOCOMMIT")
    with admin.connect() as connection:
        connection.execute(text(f'CREATE DATABASE "{name}"'))
    try:
        yield make_url(pg_url).set(database=name).render_as_string(hide_password=False)
    finally:
        with admin.connect() as connection:
            connection.execute(text(f'DROP DATABASE IF EXISTS "{name}" WITH (FORCE)'))
        admin.dispose()


def _upgrade(url: str, revision: str) -> None:
    config = Config(str(_PACKAGE_ROOT / "alembic.ini"))
    config.set_main_option("script_location", str(_ALEMBIC_DIR))
    with pytest.MonkeyPatch.context() as patch:
        patch.setenv("DATABASE_URL", url)
        command.upgrade(config, revision)


def _run_cli(
    url: str, *, auto_migrate: bool = False
) -> subprocess.CompletedProcess[str]:
    env = {**os.environ, "DATABASE_URL": url}
    env.pop("PORTOPT_AUTO_MIGRATE", None)
    if auto_migrate:
        env["PORTOPT_AUTO_MIGRATE"] = "true"
    return subprocess.run(  # noqa: S603 - this interpreter running the module under test
        [
            sys.executable,
            "-m",
            "portopt_db.migration_state",
            "--alembic-dir",
            str(_ALEMBIC_DIR),
        ],
        capture_output=True,
        text=True,
        env=env,
        timeout=_SUBPROCESS_TIMEOUT_SECONDS,
        check=False,
    )


@pytest.mark.criterion("REQ-DB-012")
def test_a_new_database_is_empty_and_lets_the_container_migrate(
    scratch_url: str,
) -> None:
    """Validates portopt_db.migration_state.inspect_migration_state and main on a
    database no container has touched yet."""
    assert inspect_migration_state(scratch_url, _ALEMBIC_DIR).state is (
        MigrationState.EMPTY
    )
    assert _run_cli(scratch_url).returncode == EXIT_PROCEED


@pytest.mark.criterion("REQ-DB-012")
def test_a_database_behind_the_destructive_pair_is_pending_and_refused(
    scratch_url: str,
) -> None:
    """Validates portopt_db.migration_state.inspect_migration_state and main on the
    upgrade the legal clean-up ships: both deleting revisions are listed first and
    the module exits 3 without changing the stamp."""
    _upgrade(scratch_url, _BEFORE_THE_DESTRUCTIVE_PAIR)

    status = inspect_migration_state(scratch_url, _ALEMBIC_DIR)
    result = _run_cli(scratch_url)

    assert status.state is MigrationState.PENDING
    assert status.current == (_BEFORE_THE_DESTRUCTIVE_PAIR,)
    assert [step.revision for step in status.pending][:2] == _DESTRUCTIVE_PAIR
    assert status.pending[-1].revision == status.head
    assert "public.instruments" in status.tables
    assert result.returncode == EXIT_REFUSED, result.stderr
    assert "portopt migrate" in result.stderr
    after = inspect_migration_state(scratch_url, _ALEMBIC_DIR)
    assert after.current == (_BEFORE_THE_DESTRUCTIVE_PAIR,)


@pytest.mark.criterion("REQ-DB-012")
def test_the_opt_out_lets_a_stamped_database_behind_proceed(scratch_url: str) -> None:
    """Validates portopt_db.migration_state.main with PORTOPT_AUTO_MIGRATE=true on a
    stamped database: the entrypoint goes on to migrate, as before the check."""
    _upgrade(scratch_url, _BEFORE_THE_DESTRUCTIVE_PAIR)

    result = _run_cli(scratch_url, auto_migrate=True)

    assert result.returncode == EXIT_PROCEED, result.stderr
    assert "without a backup" in result.stdout


@pytest.mark.criterion("REQ-DB-012")
@pytest.mark.parametrize("auto_migrate", [False, True])
def test_tables_whose_stamp_was_removed_are_unstamped_and_refused(
    scratch_url: str, auto_migrate: bool
) -> None:
    """Validates portopt_db.migration_state.inspect_migration_state and main on a real
    schema without its Alembic row: refused with exit 3 even with the opt-out, so no
    upgrade replays the tree from base over it."""
    _upgrade(scratch_url, _BEFORE_THE_DESTRUCTIVE_PAIR)
    engine = create_engine(pin_postgres_driver(scratch_url))
    with engine.begin() as connection:
        connection.execute(text("DELETE FROM alembic_version"))
    engine.dispose()

    status = inspect_migration_state(scratch_url, _ALEMBIC_DIR)
    result = _run_cli(scratch_url, auto_migrate=auto_migrate)

    assert status.state is MigrationState.UNSTAMPED
    assert status.current == ()
    assert result.returncode == EXIT_REFUSED, result.stderr
    assert "no Alembic stamp" in result.stderr


@pytest.mark.criterion("REQ-DB-012")
def test_a_database_at_head_proceeds(scratch_url: str) -> None:
    """Validates portopt_db.migration_state.inspect_migration_state and main once
    every revision is applied."""
    _upgrade(scratch_url, "head")

    status = inspect_migration_state(scratch_url, _ALEMBIC_DIR)

    assert status.state is MigrationState.AT_HEAD
    assert status.current == (status.head,)
    assert _run_cli(scratch_url).returncode == EXIT_PROCEED


def _execute(url: str, *statements: str) -> None:
    engine = create_engine(pin_postgres_driver(url))
    with engine.begin() as connection:
        for statement in statements:
            connection.execute(text(statement))
    engine.dispose()


@pytest.mark.criterion("REQ-DB-012")
def test_only_the_fund_s_langgraph_tables_leave_the_database_empty(
    scratch_url: str,
) -> None:
    """Validates portopt_db.migration_state.inspect_migration_state and main on a
    database whose ``public`` schema is empty but which holds the fund's
    ``langgraph`` tables: the tree owns ``public`` only, so the start migrates."""
    _execute(
        scratch_url,
        "CREATE SCHEMA langgraph",
        "CREATE TABLE langgraph.checkpoints (thread_id text PRIMARY KEY)",
    )

    status = inspect_migration_state(scratch_url, _ALEMBIC_DIR)

    assert status.state is MigrationState.EMPTY
    assert status.tables == ("langgraph.checkpoints",)
    assert _run_cli(scratch_url).returncode == EXIT_PROCEED


@pytest.mark.criterion("REQ-DB-012")
def test_a_public_table_without_a_stamp_is_unstamped_next_to_langgraph(
    scratch_url: str,
) -> None:
    """Validates portopt_db.migration_state.inspect_migration_state: a table in the
    owned schema without an Alembic stamp is UNSTAMPED, whatever else exists."""
    _execute(
        scratch_url,
        "CREATE SCHEMA langgraph",
        "CREATE TABLE langgraph.checkpoints (thread_id text PRIMARY KEY)",
        "CREATE TABLE public.instruments (id integer PRIMARY KEY)",
    )

    status = inspect_migration_state(scratch_url, _ALEMBIC_DIR)

    assert status.state is MigrationState.UNSTAMPED
    assert _run_cli(scratch_url).returncode == EXIT_REFUSED
