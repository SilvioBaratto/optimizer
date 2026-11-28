"""``portopt_db.migration_state``: an empty database or one with pending revisions.

The pure classification runs against a fake revision tree and a fake
``MigrationContext``, so the state and the pending count are pinned without a
database. The I/O shell runs against SQLite files that carry a hand-written
``alembic_version`` row and the real migration tree; the live PostgreSQL path is
covered by ``tests/integration/test_migration_state_postgres.py``.
"""

from __future__ import annotations

import runpy
import sqlite3
import sys
from collections.abc import Iterator
from dataclasses import dataclass
from importlib.util import find_spec
from pathlib import Path
from types import ModuleType

import pytest
from alembic.script import ScriptDirectory
from alembic.script.revision import ResolutionError
from sqlalchemy.dialects import registry
from sqlalchemy.engine.default import DefaultDialect

from portopt_db import migration_state
from portopt_db.migration_state import (
    EXIT_ERROR,
    EXIT_PROCEED,
    EXIT_REFUSED,
    MigrationState,
    MigrationStateError,
    MigrationStatus,
    PendingRevision,
    auto_migrate_enabled,
    classify,
    describe,
    inspect_migration_state,
    main,
    pending_refusal_message,
    start_refusal,
    unstamped_refusal_message,
)

_ALEMBIC_DIR = Path(__file__).resolve().parents[1] / "alembic"
_CHAIN = ("aaa1", "bbb2", "ccc3", "ddd4")


@dataclass(frozen=True)
class _FakeRevision:
    revision: str
    doc: str


class _FakeTree:
    """A linear revision chain, oldest first, answering like ``ScriptDirectory``."""

    def __init__(self, *chain: str, heads: tuple[str, ...] | None = None) -> None:
        self._chain = [
            _FakeRevision(rev, f"step   {rev}\n  continued") for rev in chain
        ]
        self._heads = list(heads if heads is not None else chain[-1:])

    def get_heads(self) -> list[str]:
        """Return the configured heads (the chain's tip unless overridden)."""
        return list(self._heads)

    def iterate_revisions(
        self, upper: str, lower: tuple[str, ...]
    ) -> Iterator[_FakeRevision]:
        """Yield the revisions above ``lower`` up to ``upper``, newest first.

        Raises:
            ResolutionError: A ``lower`` revision is not in the chain, as Alembic
                raises for a revision its tree does not hold.
        """
        ids = [step.revision for step in self._chain]
        for rev in lower:
            if rev not in ids:
                raise ResolutionError(f"No such revision {rev!r}", rev)
        start = max((ids.index(rev) + 1 for rev in lower), default=0)
        stop = ids.index(upper) + 1
        yield from reversed(self._chain[start:stop])


@dataclass(frozen=True)
class _FakeContext:
    heads: tuple[str, ...]

    def get_current_heads(self) -> tuple[str, ...]:
        """Return the revisions the fake ``alembic_version`` holds."""
        return self.heads


def _classify(
    *current: str, tables: tuple[str, ...] = ("public.instruments",)
) -> MigrationStatus:
    return classify(
        user_tables=tables, context=_FakeContext(current), script=_FakeTree(*_CHAIN)
    )


@pytest.mark.criterion("REQ-DB-012")
def test_a_database_without_user_tables_is_empty() -> None:
    """Validates portopt_db.migration_state.classify on a brand-new database."""
    status = _classify(tables=())

    assert status.state is MigrationState.EMPTY
    assert status.pending == ()
    assert status.head == "ddd4"


@pytest.mark.criterion("REQ-DB-012")
def test_a_database_with_a_stamp_but_no_user_tables_is_empty() -> None:
    """Validates portopt_db.migration_state.classify: nothing to lose means EMPTY."""
    assert _classify("bbb2", tables=()).state is MigrationState.EMPTY


@pytest.mark.criterion("REQ-DB-012")
def test_a_database_at_the_tree_head_is_at_head() -> None:
    """Validates portopt_db.migration_state.classify when nothing is left to apply."""
    status = _classify("ddd4")

    assert status.state is MigrationState.AT_HEAD
    assert status.count == 0
    assert status.current == ("ddd4",)


@pytest.mark.criterion("REQ-DB-012")
def test_a_database_behind_the_head_lists_the_pending_revisions_oldest_first() -> None:
    """Validates portopt_db.migration_state.classify: the count and the run order."""
    status = _classify("bbb2")

    assert status.state is MigrationState.PENDING
    assert status.count == 2
    assert [step.revision for step in status.pending] == ["ccc3", "ddd4"]
    assert status.pending[0] == PendingRevision("ccc3", "step ccc3 continued")


@pytest.mark.criterion("REQ-DB-012")
def test_user_tables_without_a_stamp_are_unstamped() -> None:
    """Validates portopt_db.migration_state.classify on tables Alembic never stamped:
    an upgrade would replay the whole tree over existing data, so this is a state
    of its own rather than one more pending database."""
    status = _classify()

    assert status.state is MigrationState.UNSTAMPED
    assert status.count == len(_CHAIN)
    assert status.current_label == "base"


_LANGGRAPH = ("langgraph.checkpoint_blobs", "langgraph.checkpoints")


@pytest.mark.criterion("REQ-DB-012")
@pytest.mark.parametrize("current", [(), ("bbb2",)])
def test_tables_outside_the_schema_the_tree_owns_do_not_count(
    current: tuple[str, ...],
) -> None:
    """Validates portopt_db.migration_state.classify: the fund's ``langgraph`` tables
    live outside ``public``, which the migration tree owns, so with an empty
    ``public`` the database is EMPTY rather than an unstamped dead end."""
    status = _classify(*current, tables=_LANGGRAPH)

    assert status.state is MigrationState.EMPTY
    assert status.tables == _LANGGRAPH


@pytest.mark.criterion("REQ-DB-012")
def test_a_table_in_the_owned_schema_still_makes_an_unstamped_database() -> None:
    """Validates portopt_db.migration_state.classify: one ``public`` table without a
    stamp is still UNSTAMPED, and every schema stays listed for the backup check."""
    status = _classify(tables=(*_LANGGRAPH, "public.instruments"))

    assert status.state is MigrationState.UNSTAMPED
    assert status.tables == (*_LANGGRAPH, "public.instruments")


@pytest.mark.criterion("REQ-DB-012")
def test_the_owned_schema_is_the_one_given() -> None:
    """Validates portopt_db.migration_state.classify with another default schema
    (SQLite's ``main``)."""
    status = classify(
        user_tables=("main.instruments",),
        context=_FakeContext(()),
        script=_FakeTree(*_CHAIN),
        owned_schema="main",
    )

    assert status.state is MigrationState.UNSTAMPED


_STAMPED_BEHIND = ("bbb2",)


@pytest.mark.criterion("REQ-DB-012")
@pytest.mark.parametrize("auto_migrate", [False, True])
def test_an_unstamped_database_is_refused_even_with_the_opt_out(
    auto_migrate: bool,
) -> None:
    """Validates portopt_db.migration_state.start_refusal: PORTOPT_AUTO_MIGRATE acts
    only on a stamped database that is behind, never on one it cannot place."""
    refusal = start_refusal(_classify(), auto_migrate=auto_migrate)

    assert refusal == unstamped_refusal_message(_classify())


@pytest.mark.criterion("REQ-DB-012")
def test_a_stamped_database_behind_is_refused_unless_the_opt_out_is_on() -> None:
    """Validates portopt_db.migration_state.start_refusal on a PENDING database."""
    status = _classify(*_STAMPED_BEHIND)

    assert start_refusal(status, auto_migrate=False) == pending_refusal_message(status)
    assert start_refusal(status, auto_migrate=True) is None


@pytest.mark.criterion("REQ-DB-012")
@pytest.mark.parametrize("auto_migrate", [False, True])
@pytest.mark.parametrize("stamp", [(), ("ddd4",)])
def test_an_empty_or_current_database_is_never_refused(
    auto_migrate: bool, stamp: tuple[str, ...]
) -> None:
    """Validates portopt_db.migration_state.start_refusal for EMPTY and AT_HEAD."""
    tables = () if not stamp else ("public.instruments",)
    status = _classify(*stamp, tables=tables)

    assert start_refusal(status, auto_migrate=auto_migrate) is None


@pytest.mark.criterion("REQ-DB-012")
def test_the_unstamped_refusal_says_how_to_proceed_without_any_opt_out() -> None:
    """Validates portopt_db.migration_state.unstamped_refusal_message: it names the
    manual way through (dump, stamp, then migrate) and does not offer the opt-outs
    as a way through, since neither may act on this database."""
    message = unstamped_refusal_message(_classify())

    assert "no Alembic stamp" in message
    assert "pg_dump" in message
    assert "alembic stamp" in message
    assert "portopt migrate" in message
    assert "new database" in message
    assert "without a backup, as before" not in message
    assert "not even with PORTOPT_AUTO_MIGRATE=true" in message


@pytest.mark.criterion("REQ-DB-012")
def test_a_revision_the_tree_does_not_know_is_an_error() -> None:
    """Validates portopt_db.migration_state.classify on a database a newer version
    migrated: the older code cannot tell how far behind it is."""
    with pytest.raises(MigrationStateError, match="eee5"):
        _classify("eee5")


@pytest.mark.criterion("REQ-DB-012")
@pytest.mark.parametrize("heads", [(), ("ccc3", "ddd4")])
def test_a_tree_without_exactly_one_head_is_an_error(heads: tuple[str, ...]) -> None:
    """Validates portopt_db.migration_state.classify against an ambiguous target."""
    tree = _FakeTree(*_CHAIN, heads=heads)

    with pytest.raises(MigrationStateError, match="head"):
        classify(user_tables=(), context=_FakeContext(()), script=tree)


@pytest.mark.criterion("REQ-DB-012")
def test_the_refusal_names_both_revisions_the_count_and_the_two_ways_out() -> None:
    """Validates portopt_db.migration_state.pending_refusal_message."""
    message = pending_refusal_message(_classify("ccc3"))

    assert "ccc3" in message
    assert "ddd4" in message
    assert "1 revision behind" in message
    assert "portopt migrate" in message
    assert "PORTOPT_AUTO_MIGRATE=true" in message


@pytest.mark.criterion("REQ-DB-012")
def test_the_refusal_counts_several_revisions_in_the_plural() -> None:
    """Validates portopt_db.migration_state.pending_refusal_message for two or more."""
    assert "2 revisions behind" in pending_refusal_message(_classify("bbb2"))


@pytest.mark.criterion("REQ-DB-012")
@pytest.mark.parametrize(
    ("value", "enabled"),
    [
        ("true", True),
        ("TRUE", True),
        (" 1 ", True),
        ("yes", True),
        ("on", True),
        ("false", False),
        ("0", False),
        ("", False),
        ("maybe", False),
    ],
)
def test_auto_migrate_is_on_only_for_an_explicit_yes(value: str, enabled: bool) -> None:
    """Validates portopt_db.migration_state.auto_migrate_enabled."""
    assert auto_migrate_enabled({"PORTOPT_AUTO_MIGRATE": value}) is enabled


@pytest.mark.criterion("REQ-DB-012")
def test_auto_migrate_is_off_when_unset() -> None:
    """Validates portopt_db.migration_state.auto_migrate_enabled when it is unset."""
    assert auto_migrate_enabled({}) is False


def _real_head() -> str:
    head = ScriptDirectory(str(_ALEMBIC_DIR)).get_current_head()
    assert head is not None
    return head


def _one_behind_head() -> str:
    revision = ScriptDirectory(str(_ALEMBIC_DIR)).get_revision(_real_head())
    assert revision is not None
    assert isinstance(revision.down_revision, str)
    return revision.down_revision


def _sqlite_database(
    path: Path, *, version: str | None, user_table: bool = True
) -> str:
    with sqlite3.connect(path) as connection:
        if version is not None:
            connection.execute(
                "CREATE TABLE alembic_version (version_num VARCHAR(32) PRIMARY KEY)"
            )
            connection.execute("INSERT INTO alembic_version VALUES (?)", (version,))
        if user_table:
            connection.execute("CREATE TABLE instruments (id INTEGER PRIMARY KEY)")
    return f"sqlite:///{path}"


@pytest.mark.criterion("REQ-DB-012")
def test_inspect_reports_an_empty_sqlite_file_as_empty(tmp_path: Path) -> None:
    """Validates portopt_db.migration_state.inspect_migration_state on a new file."""
    url = _sqlite_database(tmp_path / "db.sqlite", version=None, user_table=False)

    status = inspect_migration_state(url, _ALEMBIC_DIR)

    assert status.state is MigrationState.EMPTY
    assert status.tables == ()


@pytest.mark.criterion("REQ-DB-012")
def test_inspect_reports_the_real_head_as_at_head(tmp_path: Path) -> None:
    """Validates portopt_db.migration_state.inspect_migration_state against the
    shipped tree; the version table is not counted as a user table."""
    url = _sqlite_database(tmp_path / "db.sqlite", version=_real_head())

    status = inspect_migration_state(url, _ALEMBIC_DIR)

    assert status.state is MigrationState.AT_HEAD
    assert status.tables == ("main.instruments",)


@pytest.mark.criterion("REQ-DB-012")
def test_inspect_counts_the_revisions_after_the_stamped_one(tmp_path: Path) -> None:
    """Validates portopt_db.migration_state.inspect_migration_state with the shipped
    tree: a database one revision behind has exactly the head left to apply."""
    url = _sqlite_database(tmp_path / "db.sqlite", version=_one_behind_head())

    status = inspect_migration_state(url, _ALEMBIC_DIR)

    assert status.state is MigrationState.PENDING
    assert [step.revision for step in status.pending] == [_real_head()]


@pytest.mark.criterion("REQ-DB-012")
def test_inspect_wraps_an_unreachable_database(tmp_path: Path) -> None:
    """Validates portopt_db.migration_state.inspect_migration_state on a failed
    connect: the caller gets one error type, never a driver traceback."""
    url = f"sqlite:///{tmp_path / 'missing-dir' / 'db.sqlite'}"

    with pytest.raises(MigrationStateError, match="could not read"):
        inspect_migration_state(url, _ALEMBIC_DIR)


@pytest.mark.criterion("REQ-DB-012")
def test_inspect_wraps_a_missing_migration_tree(tmp_path: Path) -> None:
    """Validates portopt_db.migration_state.inspect_migration_state without a tree."""
    url = _sqlite_database(tmp_path / "db.sqlite", version=None)

    with pytest.raises(MigrationStateError, match="migration tree"):
        inspect_migration_state(url, tmp_path / "no-alembic")


def _run_main(
    *argv: str, env: dict[str, str], capsys: pytest.CaptureFixture[str]
) -> tuple[int, str, str]:
    code = main(["--alembic-dir", str(_ALEMBIC_DIR), *argv], environ=env)
    captured = capsys.readouterr()
    return code, captured.out, captured.err


@pytest.mark.criterion("REQ-DB-012")
def test_main_refuses_a_pending_database_with_exit_three(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Validates portopt_db.migration_state.main: the entrypoints branch on code 3."""
    url = _sqlite_database(tmp_path / "db.sqlite", version=_one_behind_head())

    code, _, err = _run_main(env={"DATABASE_URL": url}, capsys=capsys)

    assert code == EXIT_REFUSED == 3
    assert "portopt migrate" in err


@pytest.mark.criterion("REQ-DB-012")
@pytest.mark.parametrize("at_head", [False, True])
def test_main_lets_an_empty_or_current_database_proceed(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], at_head: bool
) -> None:
    """Validates portopt_db.migration_state.main for the two states that migrate on
    start exactly as before."""
    stamp = _real_head() if at_head else None
    url = _sqlite_database(tmp_path / "db.sqlite", version=stamp, user_table=at_head)

    code, out, _ = _run_main(env={"DATABASE_URL": url}, capsys=capsys)

    assert code == EXIT_PROCEED == 0
    assert out.strip()


@pytest.mark.criterion("REQ-DB-012")
def test_main_with_auto_migrate_lets_a_stamped_database_behind_proceed(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Validates portopt_db.migration_state.main with PORTOPT_AUTO_MIGRATE=true on a
    stamped database that is behind: the old migrate-on-start, said in the log."""
    url = _sqlite_database(tmp_path / "db.sqlite", version=_one_behind_head())

    code, out, _ = _run_main(
        env={"DATABASE_URL": url, "PORTOPT_AUTO_MIGRATE": "true"}, capsys=capsys
    )

    assert code == EXIT_PROCEED
    assert "PORTOPT_AUTO_MIGRATE" in out
    assert "without a backup" in out


@pytest.mark.criterion("REQ-DB-012")
def test_main_with_auto_migrate_still_refuses_an_unstamped_database(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Validates portopt_db.migration_state.main: the opt-out never replays the tree
    from base over tables Alembic did not stamp."""
    url = _sqlite_database(tmp_path / "db.sqlite", version=None)

    code, _, err = _run_main(
        env={"DATABASE_URL": url, "PORTOPT_AUTO_MIGRATE": "true"}, capsys=capsys
    )

    assert code == EXIT_REFUSED
    assert "no Alembic stamp" in err


@pytest.mark.criterion("REQ-DB-012")
def test_main_with_auto_migrate_still_needs_the_database_url(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Validates portopt_db.migration_state.main: with the opt-out on, the state is
    still read (to find an unstamped database), so a missing URL is an error."""
    code, _, err = _run_main(env={"PORTOPT_AUTO_MIGRATE": "true"}, capsys=capsys)

    assert code == EXIT_ERROR
    assert "DATABASE_URL" in err


@pytest.mark.criterion("REQ-DB-012")
def test_main_without_a_database_url_is_an_error(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Validates portopt_db.migration_state.main when DATABASE_URL is unset."""
    code, _, err = _run_main(env={}, capsys=capsys)

    assert code == EXIT_ERROR == 1
    assert "DATABASE_URL" in err


@pytest.mark.criterion("REQ-DB-012")
def test_main_reports_an_unreadable_database_as_an_error(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Validates portopt_db.migration_state.main: a failed check never lets the
    container start."""
    url = f"sqlite:///{tmp_path / 'missing-dir' / 'db.sqlite'}"

    code, _, err = _run_main(env={"DATABASE_URL": url}, capsys=capsys)

    assert code == EXIT_ERROR
    assert "could not read" in err


@pytest.mark.criterion("REQ-DB-012")
def test_main_never_prints_the_database_password(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Validates portopt_db.migration_state.main on a refused Postgres connect."""
    url = "postgresql://postgres:s3cret-pw@127.0.0.1:1/optimizer_db"

    code, out, err = _run_main(env={"DATABASE_URL": url}, capsys=capsys)

    assert code == EXIT_ERROR
    assert "s3cret-pw" not in out + err


_MALFORMED_URLS = [
    pytest.param(
        "postgresql://postgres:s3cret-pw@db:notaport/optimizer_db",
        "port that is not a number",
        id="port-not-a-number",
    ),
    pytest.param("not a database url s3cret-pw", "cannot be parsed", id="unparsable"),
]


@pytest.mark.criterion("REQ-DB-012")
@pytest.mark.parametrize(("url", "reason"), _MALFORMED_URLS)
def test_inspect_turns_a_malformed_url_into_the_documented_error(
    url: str, reason: str
) -> None:
    """Validates portopt_db.migration_state.inspect_migration_state on a URL SQLAlchemy
    cannot parse: its one error type, and a message that does not echo the URL."""
    with pytest.raises(MigrationStateError, match=reason) as excinfo:
        inspect_migration_state(url, _ALEMBIC_DIR)

    assert "s3cret-pw" not in str(excinfo.value)


@pytest.mark.criterion("REQ-DB-012")
@pytest.mark.parametrize(("url", "reason"), _MALFORMED_URLS)
def test_main_reports_a_malformed_database_url_on_one_line(
    capsys: pytest.CaptureFixture[str], url: str, reason: str
) -> None:
    """Validates portopt_db.migration_state.main on a malformed DATABASE_URL: exit 1
    with one line on stderr, no traceback, and the URL (password included) not
    echoed."""
    code, out, err = _run_main(env={"DATABASE_URL": url}, capsys=capsys)

    assert code == EXIT_ERROR
    assert len(err.strip().splitlines()) == 1
    assert reason in err
    assert "Traceback" not in err
    assert "s3cret-pw" not in out + err


_MISSING_MODULE = "missing_driver_module"
_NO_DRIVER_DIALECT = "nodriver"


class _DialectWithoutItsDriver(DefaultDialect):
    """A dialect whose DBAPI is not installed, like psycopg 3 in an image that ships
    only psycopg2."""

    name = _NO_DRIVER_DIALECT

    @classmethod
    def import_dbapi(cls) -> ModuleType:
        """Fail the way ``import`` fails for a module that is not installed."""
        raise ModuleNotFoundError(
            f"No module named '{_MISSING_MODULE}'", name=_MISSING_MODULE
        )


@pytest.fixture
def _driverless_dialect(monkeypatch: pytest.MonkeyPatch) -> None:
    """Register ``nodriver://`` for the test, so a missing DBAPI is reproducible."""
    monkeypatch.setitem(
        registry.impls, _NO_DRIVER_DIALECT, lambda: _DialectWithoutItsDriver
    )


# Every URL names a host that is never reached: the driver fails to load first.
_UNLOADABLE_DRIVERS = [
    pytest.param(
        "postgresql+nonexistentdriver://postgres:s3cret-pw@db/optimizer_db",
        "postgresql.nonexistentdriver",
        id="unknown-driver",
    ),
    pytest.param(
        f"{_NO_DRIVER_DIALECT}://postgres:s3cret-pw@db/optimizer_db",
        _MISSING_MODULE,
        id="driver-not-installed",
    ),
    pytest.param(
        "postgresql+pg8000://postgres:s3cret-pw@db/optimizer_db",
        "pg8000",
        id="pg8000-not-installed",
        marks=pytest.mark.skipif(
            find_spec("pg8000") is not None,
            reason="pg8000 is installed, so the URL would try to connect",
        ),
    ),
]


@pytest.mark.criterion("REQ-DB-012")
@pytest.mark.usefixtures("_driverless_dialect")
@pytest.mark.parametrize(("url", "module"), _UNLOADABLE_DRIVERS)
def test_inspect_turns_a_driver_it_cannot_load_into_the_documented_error(
    url: str, module: str
) -> None:
    """Validates portopt_db.migration_state.inspect_migration_state when the URL
    names a driver SQLAlchemy cannot load: an unknown one (``NoSuchModuleError``) or
    one whose module is not installed (``ImportError``), each as the one error type,
    naming the driver and not echoing the URL."""
    with pytest.raises(MigrationStateError, match="cannot be loaded") as excinfo:
        inspect_migration_state(url, _ALEMBIC_DIR)

    assert module in str(excinfo.value)
    assert "s3cret-pw" not in str(excinfo.value)
    assert "@db" not in str(excinfo.value)


@pytest.mark.criterion("REQ-DB-012")
@pytest.mark.usefixtures("_driverless_dialect")
@pytest.mark.parametrize(("url", "module"), _UNLOADABLE_DRIVERS)
def test_main_reports_a_driver_it_cannot_load_on_one_line(
    capsys: pytest.CaptureFixture[str], url: str, module: str
) -> None:
    """Validates portopt_db.migration_state.main when DATABASE_URL names a driver
    that cannot be loaded: exit 1 with one line on stderr naming it, no traceback,
    and the URL not echoed."""
    code, out, err = _run_main(env={"DATABASE_URL": url}, capsys=capsys)

    assert code == EXIT_ERROR
    assert len(err.strip().splitlines()) == 1
    assert module in err
    assert "Traceback" not in err
    assert "s3cret-pw" not in out + err
    assert "@db" not in err


@pytest.mark.criterion("REQ-DB-012")
def test_the_module_runs_as_a_script(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Validates the ``python -m portopt_db.migration_state`` entry the shells call."""
    url = _sqlite_database(tmp_path / "db.sqlite", version=None, user_table=False)
    monkeypatch.setattr(
        sys, "argv", ["migration_state", "--alembic-dir", str(_ALEMBIC_DIR)]
    )
    monkeypatch.setenv("DATABASE_URL", url)
    monkeypatch.delenv("PORTOPT_AUTO_MIGRATE", raising=False)
    monkeypatch.delitem(sys.modules, migration_state.__name__)

    with pytest.raises(SystemExit) as excinfo:
        runpy.run_module(migration_state.__name__, run_name="__main__")

    assert excinfo.value.code == EXIT_PROCEED


@pytest.mark.criterion("REQ-DB-012")
def test_an_empty_state_is_described_by_what_the_tree_owns() -> None:
    """Validates portopt_db.migration_state.describe for EMPTY: a database holding
    only the fund's ``langgraph`` tables is not empty, it just holds none of the
    migration tree's tables, and the message must not claim otherwise."""
    message = describe(_classify(tables=_LANGGRAPH))

    assert "empty" not in message
    assert "no tables of the migration tree" in message
    assert "ddd4" in message
