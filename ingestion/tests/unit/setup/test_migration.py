"""``app.setup.migration.run_migrate``: back up, verify, then migrate, or do nothing.

Most tests replace the collaborators at the module seams (Docker, the state read, the
backup, the upgrade) and record the order they run in. The last ones fake only
``subprocess.run``, so every command the real code builds (compose, ``pg_dump``,
``pg_restore``, Alembic) is visible, and pin that a failed dump or verification never
reaches Alembic and that no command line carries the database password.
"""

from __future__ import annotations

import errno
import logging
import os
import signal
import stat
import subprocess
import threading
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

import pytest
from portopt_db.migration_state import (
    MigrationState,
    MigrationStateError,
    MigrationStatus,
    PendingRevision,
)

from app.setup import db_backup, docker_bootstrap, host_database, migration

_CURRENT = "b8d0f2a4c6e1"
_HEAD = "8ed6504aee6a"
_PENDING_STEPS = (
    PendingRevision("2266e24c509f", "Drop the broker columns."),
    PendingRevision(_HEAD, "Drop the six scraper tables."),
)
_TABLES = ("public.instruments", "public.price_history")
_NOW = datetime(2026, 11, 28, 13, 5, 1)
# Far longer than a faked run takes; a hung worker fails the test instead of the
# session.
_WORKER_JOIN_TIMEOUT_SECONDS = 30


def _status(state: MigrationState) -> MigrationStatus:
    if state is MigrationState.PENDING:
        return MigrationStatus(state, _HEAD, (_CURRENT,), _PENDING_STEPS, _TABLES)
    if state is MigrationState.EMPTY:
        return MigrationStatus(state, _HEAD, (), (), ())
    return MigrationStatus(state, _HEAD, (_HEAD,), (), _TABLES)


@dataclass
class _Stack:
    """What the fakes saw, in order, and what they answer."""

    events: list[str] = field(default_factory=list)
    states: list[MigrationStatus | BaseException] = field(default_factory=list)
    running: set[str] = field(default_factory=lambda: {"scheduler", "fund"})
    drivers: list[str] = field(default_factory=list)
    drivers_after_prompt: list[str] = field(default_factory=list)
    driver_checks: int = 0
    stop_fails_on: str | None = None
    stop_error: BaseException | None = None
    backup_error: BaseException | None = None
    upgrade_error: BaseException | None = None
    upgrade_exit: int = 0
    prompts: list[str] = field(default_factory=list)
    answer: bool = True
    backup_kwargs: dict[str, Any] = field(default_factory=dict)

    def confirm(self, message: str) -> bool:
        """Record the prompt and give the configured answer."""
        self.prompts.append(message)
        return self.answer


@pytest.fixture
def stack(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> _Stack:
    """Replace every collaborator of ``run_migrate`` with a recording fake."""
    seen = _Stack(
        states=[_status(MigrationState.PENDING), _status(MigrationState.AT_HEAD)]
    )
    bootstrap = migration.docker_bootstrap

    def _read_state(db_dir: Path) -> MigrationStatus:
        seen.events.append("read")
        answer = seen.states.pop(0)
        if isinstance(answer, BaseException):
            raise answer
        return answer

    def _backup(**kwargs: Any) -> db_backup.Backup:
        seen.events.append("backup")
        seen.backup_kwargs = kwargs
        if seen.backup_error is not None:
            raise seen.backup_error
        return db_backup.Backup(kwargs["directory"] / "optimizer_db.dump", 3 * 1024**2)

    def _upgrade(db_dir: Path) -> subprocess.CompletedProcess[str]:
        seen.events.append("upgrade")
        if seen.upgrade_error is not None:
            raise seen.upgrade_error
        return subprocess.CompletedProcess([], seen.upgrade_exit, "", "boom")

    def _fund_drivers(**kw: Any) -> list[str]:
        seen.driver_checks += 1
        return list(
            seen.drivers if seen.driver_checks == 1 else seen.drivers_after_prompt
        )

    def _stop(names: list[str], **kw: Any) -> None:
        if seen.stop_fails_on in names:
            raise seen.stop_error or docker_bootstrap.DockerError(
                f"`docker compose stop` failed: {names}"
            )
        seen.events.append(f"stop:{','.join(names)}")

    monkeypatch.setattr(
        bootstrap, "ensure_docker", lambda: seen.events.append("docker")
    )
    monkeypatch.setattr(bootstrap, "bring_up_db", lambda **kw: seen.events.append("db"))
    monkeypatch.setattr(bootstrap, "running_services", lambda **kw: set(seen.running))
    monkeypatch.setattr(bootstrap, "fund_drivers", _fund_drivers)
    monkeypatch.setattr(bootstrap, "stop_services", _stop)
    monkeypatch.setattr(
        bootstrap,
        "restart_services",
        lambda names, **kw: seen.events.append(f"restart:{','.join(names)}"),
    )
    monkeypatch.setattr(bootstrap, "run_alembic_upgrade", _upgrade)
    monkeypatch.setattr(migration.host_database, "read_state", _read_state)
    monkeypatch.setattr(migration.db_backup, "take_verified_backup", _backup)
    monkeypatch.setattr(migration.config_file, "load_config", lambda **kw: {})
    monkeypatch.setattr(
        migration.config_file, "DEFAULT_CONFIG_PATH", tmp_path / "home" / "config.toml"
    )
    return seen


def _run(stack: _Stack, **options: Any) -> migration.MigrateResult:
    return migration.run_migrate(
        migration.MigrateOptions(**options), confirm=stack.confirm, now=lambda: _NOW
    )


@pytest.mark.criterion("REQ-ING-033")
def test_no_backup_without_yes_is_refused_before_docker_is_touched(
    stack: _Stack,
) -> None:
    """Validates app.setup.migration.run_migrate: skipping the backup is explicit."""
    with pytest.raises(migration.MigrateError, match="--yes"):
        _run(stack, no_backup=True)

    assert stack.events == []


@pytest.mark.criterion("REQ-ING-033")
@pytest.mark.parametrize("state", [MigrationState.AT_HEAD, MigrationState.EMPTY])
def test_a_database_with_nothing_to_migrate_is_left_alone(
    stack: _Stack, state: MigrationState, capsys: pytest.CaptureFixture[str]
) -> None:
    """Validates app.setup.migration.run_migrate on an empty or current database: no
    dump of an empty database, no stop, no upgrade, no prompt."""
    stack.states = [_status(state)]

    result = _run(stack)

    assert result == migration.MigrateResult(migrated=False, head=_HEAD, backup=None)
    assert stack.events == ["docker", "db", "read"]
    assert stack.prompts == []
    assert _HEAD in capsys.readouterr().out


@pytest.mark.criterion("REQ-ING-033")
def test_a_pending_database_is_backed_up_then_migrated_with_the_daemons_stopped(
    stack: _Stack, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Validates app.setup.migration.run_migrate: confirm, stop the daemons so nothing
    writes during the dump or holds locks the DDL needs, back up, upgrade, re-check."""
    result = _run(stack, backup_dir=tmp_path / "dumps")

    assert stack.events == [
        "docker",
        "db",
        "read",
        "stop:fund",
        "stop:scheduler",
        "backup",
        "upgrade",
        "read",
    ]
    assert result.migrated is True
    assert result.backup is not None
    assert result.backup.path.parent == tmp_path / "dumps"
    assert stack.prompts == ["Proceed?"]
    assert stack.backup_kwargs["expected_tables"] == _TABLES
    assert stack.backup_kwargs["database"] == "optimizer_db"
    assert stack.backup_kwargs["user"] == "postgres"
    out = capsys.readouterr().out
    assert "2266e24c509f" in out and "Drop the six scraper tables." in out
    assert str(result.backup.path) in out
    assert "3.0 MiB" in out
    assert "portopt start" in out


@pytest.mark.criterion("REQ-ING-033")
def test_the_default_backup_dir_is_created_private_outside_the_checkout(
    stack: _Stack, tmp_path: Path
) -> None:
    """Validates app.setup.migration.run_migrate without --backup-dir: the dump goes
    to portopt's own directory, created 0700."""
    result = _run(stack, assume_yes=True)

    assert result.backup is not None
    directory = result.backup.path.parent
    assert directory == tmp_path / "home" / "backups"
    assert stat.S_IMODE(directory.stat().st_mode) == 0o700
    repo = docker_bootstrap.compose_dir()
    assert repo not in directory.parents


@pytest.mark.criterion("REQ-ING-033")
def test_the_config_key_chooses_the_backup_dir_when_no_flag_does(
    stack: _Stack, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Validates app.setup.migration.run_migrate with ``backup_dir`` in config.toml."""
    monkeypatch.setattr(
        migration.config_file,
        "load_config",
        lambda **kw: {"backup_dir": str(tmp_path / "from-config")},
    )

    result = _run(stack, assume_yes=True)

    assert result.backup is not None
    assert result.backup.path.parent == tmp_path / "from-config"


@pytest.mark.criterion("REQ-ING-033")
def test_a_declined_prompt_changes_nothing(stack: _Stack) -> None:
    """Validates app.setup.migration.run_migrate when the operator answers no."""
    stack.answer = False

    with pytest.raises(migration.MigrateError, match="nothing was changed"):
        _run(stack)

    assert stack.events == ["docker", "db", "read"]


@pytest.mark.criterion("REQ-ING-033")
def test_yes_skips_the_prompt(stack: _Stack) -> None:
    """Validates app.setup.migration.run_migrate with --yes."""
    _run(stack, assume_yes=True)

    assert stack.prompts == []
    assert "upgrade" in stack.events


@pytest.mark.criterion("REQ-ING-033")
def test_a_failed_backup_never_migrates_and_restarts_what_it_stopped(
    stack: _Stack,
) -> None:
    """Validates app.setup.migration.run_migrate when the dump or its verification
    fails: the database stays untouched and the old daemons come back."""
    stack.backup_error = db_backup.BackupError("pg_dump failed (exit 1)")
    stack.states = [_status(MigrationState.PENDING), _status(MigrationState.PENDING)]

    with pytest.raises(migration.MigrateError, match="not migrated"):
        _run(stack, assume_yes=True)

    assert "upgrade" not in stack.events
    assert stack.events[-2:] == ["read", "restart:fund,scheduler"]


@pytest.mark.criterion("REQ-ING-033")
def test_no_backup_with_yes_warns_and_migrates(
    stack: _Stack, capsys: pytest.CaptureFixture[str]
) -> None:
    """Validates app.setup.migration.run_migrate with --no-backup --yes."""
    result = _run(stack, no_backup=True, assume_yes=True)

    assert "backup" not in stack.events
    assert "upgrade" in stack.events
    assert result.backup is None
    assert "without a backup" in capsys.readouterr().out


@pytest.mark.criterion("REQ-ING-033")
def test_a_running_fund_round_stops_the_migrate_before_the_prompt(
    stack: _Stack,
) -> None:
    """Validates app.setup.migration.run_migrate: stopping the fund would kill the
    round mid-flight, as `portopt stop` refuses to."""
    stack.drivers = ["/venv/bin/python /venv/bin/fund run f47ac10b"]

    with pytest.raises(migration.MigrateError, match="fund run f47ac10b"):
        _run(stack)

    assert stack.prompts == []
    assert stack.events == ["docker", "db", "read"]


@pytest.mark.criterion("REQ-ING-033")
def test_a_failed_upgrade_names_the_backup_and_restarts_the_daemons(
    stack: _Stack,
) -> None:
    """Validates app.setup.migration.run_migrate when Alembic fails: it runs in one
    transaction, so the database is at the old revision and the old daemons fit it."""
    stack.upgrade_exit = 1
    stack.states = [_status(MigrationState.PENDING), _status(MigrationState.PENDING)]

    with pytest.raises(migration.MigrateError, match="optimizer_db.dump"):
        _run(stack, assume_yes=True)

    assert stack.events[-2:] == ["read", "restart:fund,scheduler"]


_STILL_BEHIND = [_status(MigrationState.PENDING), _status(MigrationState.PENDING)]


@pytest.mark.criterion("REQ-ING-033")
def test_ctrl_c_during_the_dump_restarts_the_daemons_and_propagates(
    stack: _Stack,
) -> None:
    """Validates app.setup.migration.run_migrate on KeyboardInterrupt mid-dump: the
    database is untouched, so the daemons it stopped come back, and the interruption
    reaches the caller as itself."""
    stack.backup_error = KeyboardInterrupt()
    stack.states = list(_STILL_BEHIND)

    with pytest.raises(KeyboardInterrupt):
        _run(stack, assume_yes=True)

    assert "upgrade" not in stack.events
    assert stack.events[-2:] == ["read", "restart:fund,scheduler"]


@pytest.mark.criterion("REQ-ING-033")
def test_ctrl_c_during_the_upgrade_restarts_the_daemons_if_still_at_the_old_revision(
    stack: _Stack,
) -> None:
    """Validates app.setup.migration.run_migrate on KeyboardInterrupt mid-upgrade:
    Alembic rolled back, the state reads as before, so the old daemons fit it."""
    stack.upgrade_error = KeyboardInterrupt()
    stack.states = list(_STILL_BEHIND)

    with pytest.raises(KeyboardInterrupt):
        _run(stack, assume_yes=True)

    assert stack.events[-3:] == ["upgrade", "read", "restart:fund,scheduler"]


@pytest.mark.criterion("REQ-ING-033")
def test_an_interruption_after_the_database_moved_leaves_the_daemons_stopped(
    stack: _Stack, capsys: pytest.CaptureFixture[str]
) -> None:
    """Validates app.setup.migration.run_migrate when the state changed before the
    interruption: the old daemons would meet a schema they do not know, so they stay
    stopped and the operator is sent to `portopt start`."""
    stack.upgrade_error = KeyboardInterrupt()
    stack.states = [_status(MigrationState.PENDING), _status(MigrationState.AT_HEAD)]

    with pytest.raises(KeyboardInterrupt):
        _run(stack, assume_yes=True)

    assert not [event for event in stack.events if event.startswith("restart")]
    assert "portopt start" in capsys.readouterr().out


@pytest.mark.criterion("REQ-ING-033")
def test_an_unreadable_state_after_a_failure_still_restarts_and_says_so(
    stack: _Stack, capsys: pytest.CaptureFixture[str]
) -> None:
    """Validates app.setup.migration.run_migrate when the state cannot be read back
    after a failure: the daemons it stopped are restarted anyway (one that does not
    fit the database exits at start), and the warning says the state is unknown."""
    stack.upgrade_error = KeyboardInterrupt()
    stack.states = [
        _status(MigrationState.PENDING),
        MigrationStateError("connection refused"),
    ]

    with pytest.raises(KeyboardInterrupt):
        _run(stack, assume_yes=True)

    assert stack.events[-1] == "restart:fund,scheduler"
    assert "could not read the migration state" in capsys.readouterr().out


@pytest.mark.criterion("REQ-ING-033")
def test_a_stop_that_fails_halfway_restarts_every_daemon_it_tried_to_stop(
    stack: _Stack, capsys: pytest.CaptureFixture[str]
) -> None:
    """Validates app.setup.migration.run_migrate when stopping the second daemon
    fails: Docker may already have stopped it, so both come back (restarting one that
    still runs is harmless), nothing is dumped or migrated, and the Docker error
    reaches the caller."""
    stack.stop_fails_on = "scheduler"
    stack.states = list(_STILL_BEHIND)

    with pytest.raises(docker_bootstrap.DockerError):
        _run(stack, assume_yes=True)

    assert "backup" not in stack.events
    assert stack.events[-3:] == ["stop:fund", "read", "restart:fund,scheduler"]
    assert "Restarting fund, scheduler" in capsys.readouterr().out


@pytest.mark.criterion("REQ-ING-033")
def test_an_interrupt_during_the_first_stop_restarts_that_daemon(
    stack: _Stack,
) -> None:
    """Validates app.setup.migration.run_migrate on Ctrl-C while the first daemon
    drains: Docker has the stop request already, so the daemon must come back."""
    stack.stop_fails_on = "fund"
    stack.stop_error = KeyboardInterrupt()
    stack.states = list(_STILL_BEHIND)

    with pytest.raises(KeyboardInterrupt):
        _run(stack, assume_yes=True)

    assert stack.events[-2:] == ["read", "restart:fund"]


@pytest.mark.criterion("REQ-ING-033")
def test_an_ignored_sighup_stays_ignored_during_and_after_the_run(
    stack: _Stack, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Validates app.setup.migration.run_migrate under ``nohup``: an ignored SIGHUP is
    left ignored, while SIGTERM is still handled."""
    previous = signal.signal(signal.SIGHUP, signal.SIG_IGN)
    during: list[tuple[object, object]] = []
    real_backup = migration.db_backup.take_verified_backup

    def _backup(**kwargs: Any) -> db_backup.Backup:
        during.append(_handlers())
        return real_backup(**kwargs)

    monkeypatch.setattr(migration.db_backup, "take_verified_backup", _backup)
    try:
        _run(stack, assume_yes=True)
        after = signal.getsignal(signal.SIGHUP)
    finally:
        signal.signal(signal.SIGHUP, previous)

    term_during, hup_during = during[0]
    assert hup_during is signal.SIG_IGN
    assert callable(term_during) and term_during not in (signal.SIG_DFL, signal.SIG_IGN)
    assert after is signal.SIG_IGN


@pytest.mark.criterion("REQ-ING-033")
def test_an_interruption_after_a_finished_upgrade_says_the_database_moved(
    stack: _Stack, capsys: pytest.CaptureFixture[str]
) -> None:
    """Validates app.setup.migration.run_migrate on Ctrl-C during the check that runs
    after Alembic returned success: the message says the upgrade had completed, so
    the operator goes to `portopt start`, not to a rerun."""
    stack.states = [_status(MigrationState.PENDING), KeyboardInterrupt()]

    with pytest.raises(KeyboardInterrupt):
        _run(stack, assume_yes=True)

    out = capsys.readouterr().out
    assert f"upgrade to {_HEAD} had completed" in out
    assert "portopt start" in out
    assert not [event for event in stack.events if event.startswith("restart")]


@pytest.mark.criterion("REQ-ING-033")
def test_a_fund_round_started_during_the_prompt_stops_the_migrate(
    stack: _Stack,
) -> None:
    """Validates app.setup.migration.run_migrate: the prompt can wait for minutes, so
    the fund command check runs again after the answer, before anything stops."""
    stack.drivers_after_prompt = ["/venv/bin/python /venv/bin/fund approve 7f1c"]

    with pytest.raises(migration.MigrateError, match="fund approve 7f1c"):
        _run(stack)

    assert stack.prompts == ["Proceed?"]
    assert stack.events == ["docker", "db", "read"]


@pytest.mark.criterion("REQ-ING-033")
def test_an_existing_backup_dir_others_can_read_is_warned_about(
    stack: _Stack, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Validates app.setup.migration.run_migrate with a shared --backup-dir: it keeps
    the folder's mode but says others can read it, and still backs up."""
    shared = tmp_path / "shared"
    shared.mkdir()
    shared.chmod(0o755)

    _run(stack, backup_dir=shared, assume_yes=True)

    assert "backup" in stack.events
    out = capsys.readouterr().out
    assert "can be read or changed by other users" in out
    assert out.index("can be read or changed") < out.index("Stopping")


def _handlers() -> tuple[object, object]:
    return signal.getsignal(signal.SIGTERM), signal.getsignal(signal.SIGHUP)


@pytest.mark.criterion("REQ-ING-033")
@pytest.mark.parametrize("fails", [False, True], ids=["success", "failure"])
def test_the_signal_handlers_are_put_back_after_the_run(
    stack: _Stack, monkeypatch: pytest.MonkeyPatch, fails: bool
) -> None:
    """Validates app.setup.migration.run_migrate: SIGTERM and SIGHUP raise only for the
    duration of the run, and whatever handled them before does again afterwards."""
    before = _handlers()
    during: list[tuple[object, object]] = []
    real_backup = migration.db_backup.take_verified_backup

    def _backup(**kwargs: Any) -> db_backup.Backup:
        during.append(_handlers())
        return real_backup(**kwargs)

    monkeypatch.setattr(migration.db_backup, "take_verified_backup", _backup)
    if fails:
        stack.backup_error = db_backup.BackupError("pg_dump failed")
        stack.states = [
            _status(MigrationState.PENDING),
            _status(MigrationState.PENDING),
        ]
        with pytest.raises(migration.MigrateError):
            _run(stack, assume_yes=True)
    else:
        _run(stack, assume_yes=True)

    assert _handlers() == before
    assert during and during[0] != before
    assert all(callable(handler) for handler in during[0])


@pytest.mark.criterion("REQ-ING-033")
def test_off_the_main_thread_no_handler_is_installed(stack: _Stack) -> None:
    """Validates app.setup.migration.run_migrate in a worker thread, where
    ``signal.signal`` would raise: it runs, and leaves the handlers alone."""
    before = _handlers()
    outcome: list[object] = []

    def _work() -> None:
        try:
            outcome.append(_run(stack, assume_yes=True))
        except BaseException as exc:
            outcome.append(exc)

    worker = threading.Thread(target=_work)
    worker.start()
    worker.join(timeout=_WORKER_JOIN_TIMEOUT_SECONDS)

    assert len(outcome) == 1
    assert isinstance(outcome[0], migration.MigrateResult), outcome
    assert _handlers() == before


def _migration_records(
    caplog: pytest.LogCaptureFixture,
) -> tuple[list[logging.LogRecord], list[logging.LogRecord]]:
    """Split the migration logger's records into WARNING-and-above and DEBUG ones."""
    own = [record for record in caplog.records if record.name == migration.__name__]
    return (
        [record for record in own if record.levelno >= logging.WARNING],
        [record for record in own if record.levelno == logging.DEBUG],
    )


def _assert_logged_once_without_a_console_traceback(
    caplog: pytest.LogCaptureFixture, described: str
) -> None:
    """One WARNING line naming the error, its traceback only in one DEBUG record.

    ``portopt migrate`` prints every WARNING record on the operator's terminal, so no
    record may carry ``exc_info``: the console would print the stack trace, and the
    redaction filter never sees traceback text.
    """
    warnings, debug = _migration_records(caplog)
    assert len(warnings) == 1
    assert described in warnings[0].getMessage()
    assert "Traceback" not in warnings[0].getMessage()
    assert len(debug) == 1
    assert "Traceback (most recent call last)" in debug[0].getMessage()
    assert described in debug[0].getMessage()
    assert all(record.exc_info is None for record in warnings + debug)


@pytest.mark.criterion("REQ-ING-033")
@pytest.mark.parametrize(
    ("restart_error", "reported", "described"),
    [
        (
            KeyboardInterrupt(),
            "was cut short (KeyboardInterrupt); fund, scheduler may still be stopped",
            "KeyboardInterrupt",
        ),
        (
            OSError("docker: Bad file descriptor"),
            "could not restart fund, scheduler: docker: Bad file descriptor",
            "OSError: docker: Bad file descriptor",
        ),
    ],
    ids=["second-ctrl-c", "oserror"],
)
def test_a_restart_cut_short_never_replaces_the_original_error(
    stack: _Stack,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    caplog: pytest.LogCaptureFixture,
    restart_error: BaseException,
    reported: str,
    described: str,
) -> None:
    """Validates app.setup.migration.run_migrate's recovery: a second Ctrl-C or an OS
    error while the daemons are restarted is told to the operator in plain words,
    logged as one WARNING line with its traceback only at DEBUG, and the error that
    started the recovery is the one that propagates."""
    stack.backup_error = db_backup.BackupError("pg_dump failed")
    stack.states = [_status(MigrationState.PENDING), _status(MigrationState.PENDING)]

    def _restart(names: list[str], **kw: Any) -> None:
        raise restart_error

    monkeypatch.setattr(migration.docker_bootstrap, "restart_services", _restart)

    with (
        caplog.at_level(logging.DEBUG, logger=migration.__name__),
        pytest.raises(migration.MigrateError, match="pg_dump failed"),
    ):
        _run(stack, assume_yes=True)

    out = capsys.readouterr().out
    assert reported in out
    assert repr(restart_error) not in out
    _assert_logged_once_without_a_console_traceback(caplog, described)


@pytest.mark.criterion("REQ-ING-033")
def test_the_state_read_that_recovery_swallows_is_logged(
    stack: _Stack, caplog: pytest.LogCaptureFixture
) -> None:
    """Validates app.setup.migration.run_migrate's recovery when the state cannot be
    read after a failure: the daemons are restarted anyway, and the read error is
    logged as one WARNING line, with its traceback only at DEBUG, instead of
    disappearing."""
    unreadable = MigrationStateError("connection refused")
    stack.backup_error = db_backup.BackupError("pg_dump failed")
    stack.states = [_status(MigrationState.PENDING), unreadable]

    with (
        caplog.at_level(logging.DEBUG, logger=migration.__name__),
        pytest.raises(migration.MigrateError, match="pg_dump failed"),
    ):
        _run(stack, assume_yes=True)

    assert stack.events[-1] == "restart:fund,scheduler"
    _assert_logged_once_without_a_console_traceback(
        caplog, "MigrationStateError: connection refused"
    )


_CREDENTIAL_MARKER = "s3cret-pw"
_URL_WITH_CREDENTIALS = (
    f"postgresql://postgres:{_CREDENTIAL_MARKER}@db.internal:5432/optimizer_db"
)


@pytest.mark.criterion("REQ-ING-033")
@pytest.mark.parametrize("where", ["state-read", "restart", "recovery"])
def test_a_swallowed_error_never_shows_a_database_password(
    stack: _Stack,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    caplog: pytest.LogCaptureFixture,
    where: str,
) -> None:
    """Validates app.setup.migration.run_migrate's recovery: an error the recovery
    swallows whose text carries a database URL with its password (a driver or
    compose message) is logged, at every level and in the DEBUG traceback, and
    shown to the operator with the password masked."""
    stack.backup_error = db_backup.BackupError("pg_dump failed")
    stack.states = [_status(MigrationState.PENDING), _status(MigrationState.PENDING)]
    leak = f"could not reach {_URL_WITH_CREDENTIALS}"
    if where == "state-read":
        stack.states[1] = MigrationStateError(leak)
    else:
        # DockerError is handled by the restart itself; anything else reaches the
        # recovery's own last-resort handler.
        error = docker_bootstrap.DockerError if where == "restart" else RuntimeError

        def _restart(names: list[str], **kw: Any) -> None:
            raise error(leak)

        monkeypatch.setattr(migration.docker_bootstrap, "restart_services", _restart)

    with (
        caplog.at_level(logging.DEBUG, logger=migration.__name__),
        pytest.raises(migration.MigrateError, match="pg_dump failed"),
    ):
        _run(stack, assume_yes=True)

    out = capsys.readouterr().out
    assert _CREDENTIAL_MARKER not in caplog.text
    assert _CREDENTIAL_MARKER not in out
    assert "postgresql://postgres:***@db.internal" in caplog.text


_LATE_NOTE = "warning: SIGTERM received while cleaning up; finishing that first.\n"


@pytest.mark.criterion("REQ-ING-033")
def test_a_late_signal_is_noted_straight_on_stderr_without_print(
    monkeypatch: pytest.MonkeyPatch, capfd: pytest.CaptureFixture[str]
) -> None:
    """Validates app.setup.migration._note_late_signal: it runs inside a signal
    handler, where ``print`` can land in the middle of another write to the same
    stream and raise ``RuntimeError: reentrant call``, so the note goes to file
    descriptor 2 directly."""

    def _reentrant_print(*args: object, **kwargs: object) -> None:
        raise RuntimeError("reentrant call inside <_io.BufferedWriter name='<stdout>'>")

    monkeypatch.setattr(migration, "print", _reentrant_print, raising=False)

    migration._note_late_signal(signal.SIGTERM, None)

    captured = capfd.readouterr()
    assert captured.err == _LATE_NOTE
    assert captured.out == ""


@pytest.mark.criterion("REQ-ING-033")
def test_a_late_signal_note_on_a_closed_terminal_is_dropped(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Validates app.setup.migration._note_late_signal after SIGHUP: writing to a
    terminal that is gone raises EIO, which must not interrupt the cleanup."""
    written: list[int] = []

    def _gone(fd: int, data: bytes) -> int:
        written.append(fd)
        raise OSError(errno.EIO, os.strerror(errno.EIO))

    monkeypatch.setattr(migration.os, "write", _gone)

    migration._note_late_signal(signal.SIGHUP, None)

    assert written == [migration._STDERR_FD]


@pytest.mark.criterion("REQ-ING-033")
def test_an_upgrade_that_does_not_reach_head_is_reported(stack: _Stack) -> None:
    """Validates app.setup.migration.run_migrate's re-read after the upgrade."""
    stack.states = [_status(MigrationState.PENDING), _status(MigrationState.PENDING)]

    with pytest.raises(migration.MigrateError, match="not at head"):
        _run(stack, assume_yes=True)


@pytest.mark.criterion("REQ-ING-033")
def test_an_unreadable_state_is_a_failure(stack: _Stack) -> None:
    """Validates app.setup.migration.run_migrate: it never migrates what it cannot
    read."""
    stack.states = [MigrationStateError("connection refused")]

    with pytest.raises(migration.MigrateError, match="connection refused"):
        _run(stack)

    assert stack.events == ["docker", "db", "read"]


_UNSTAMPED = MigrationStatus(
    MigrationState.UNSTAMPED, _HEAD, (), _PENDING_STEPS, _TABLES
)


@pytest.mark.criterion("REQ-ING-033")
@pytest.mark.parametrize(
    "options",
    [{}, {"assume_yes": True}, {"no_backup": True, "assume_yes": True}],
    ids=["defaults", "yes", "no-backup-yes"],
)
def test_tables_without_a_stamp_are_refused_before_anything_stops(
    stack: _Stack, options: dict[str, bool]
) -> None:
    """Validates app.setup.migration.run_migrate on an UNSTAMPED database: the dump
    could never verify (no stamp in it) and an upgrade would replay the tree from
    base over the data, so nothing is stopped, dumped or migrated, whatever the
    flags, and the error says how to go on by hand."""
    stack.states = [_UNSTAMPED]

    with pytest.raises(migration.MigrateError, match="no Alembic stamp") as refused:
        _run(stack, **options)

    assert "alembic stamp" in str(refused.value)
    assert stack.events == ["docker", "db", "read"]
    assert stack.prompts == []


@pytest.mark.criterion("REQ-ING-033")
def test_only_the_running_daemons_are_stopped(stack: _Stack) -> None:
    """Validates app.setup.migration.run_migrate with only the scheduler up."""
    stack.running = {"scheduler", "db", "adminer"}

    _run(stack, assume_yes=True)

    assert "stop:scheduler" in stack.events


_URL_CREDENTIAL = "s3cret-pw"
_DUMP = b"PGDMP fake archive"


def _listing(*tables: str) -> bytes:
    rows = [
        f"{4000 + i}; 0 1 TABLE DATA {t.split('.')[0]} {t.split('.')[1]} postgres"
        for i, t in enumerate(tables)
    ]
    return "\n".join(rows).encode()


@dataclass
class _FakeSubprocess:
    """Answers each command ``run_migrate`` builds; ``fail`` names one to fail."""

    fail: str = ""
    argvs: list[list[str]] = field(default_factory=list)
    envs: list[dict[str, str] | None] = field(default_factory=list)

    def __call__(self, argv: Sequence[str], **kwargs: Any) -> Any:
        self.argvs.append(list(argv))
        self.envs.append(kwargs.get("env"))
        if "pg_dump" in argv:
            kwargs["stdout"].write(_DUMP)
            if self.fail == "interrupt-dump":
                raise KeyboardInterrupt
            return self._done(argv, "dump", b"")
        if "pg_restore" in argv:
            kwargs["stdin"].read()
            listing = _listing(*_TABLES, "public.alembic_version")
            if "--list" in argv:
                return self._done(argv, "list", listing)
            return self._done(argv, "read", b"")
        if "ps" in argv:
            return subprocess.CompletedProcess(argv, 0, "scheduler\n", "")
        if "fund" in argv and "exec" in argv:
            return subprocess.CompletedProcess(argv, 1, "", "no such service")
        return subprocess.CompletedProcess(argv, 0, "", "")

    def _done(
        self, argv: Sequence[str], step: str, out: bytes
    ) -> subprocess.CompletedProcess[bytes]:
        code = 1 if self.fail == step else 0
        return subprocess.CompletedProcess(list(argv), code, out, b"failed")


@pytest.fixture
def subprocess_only(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> Callable[[str], _FakeSubprocess]:
    """Leave the real command builders in place behind a fake ``subprocess.run``."""

    def _install(fail: str) -> _FakeSubprocess:
        fake = _FakeSubprocess(fail=fail)

        def _state(*args: object) -> MigrationStatus:
            migrated = any("alembic" in argv for argv in fake.argvs)
            return _status(
                MigrationState.AT_HEAD if migrated else MigrationState.PENDING
            )

        monkeypatch.setattr(subprocess, "run", fake)
        monkeypatch.setattr(docker_bootstrap, "ensure_docker", lambda: None)
        monkeypatch.setattr(
            host_database,
            "HOST_DB_URL",
            f"postgresql://postgres:{_URL_CREDENTIAL}@localhost:54320/optimizer_db",
        )
        monkeypatch.setattr(host_database, "inspect_migration_state", _state)
        monkeypatch.setattr(
            migration.config_file, "DEFAULT_CONFIG_PATH", tmp_path / "config.toml"
        )
        monkeypatch.setattr(migration.config_file, "load_config", lambda **kw: {})
        return fake

    return _install


def _migrate_quietly() -> None:
    migration.run_migrate(
        migration.MigrateOptions(assume_yes=True),
        confirm=lambda message: True,
        now=lambda: _NOW,
    )


@pytest.mark.criterion("REQ-ING-033")
def test_no_command_line_carries_the_database_password(
    subprocess_only: Callable[[str], _FakeSubprocess],
) -> None:
    """Validates app.setup.migration.run_migrate end to end at the subprocess
    boundary: the dump runs over the db container's socket, and Alembic gets the
    URL through its environment, never its argv."""
    fake = subprocess_only("")

    _migrate_quietly()

    assert fake.argvs, "nothing ran"
    assert not [
        argv for argv in fake.argvs if any(_URL_CREDENTIAL in arg for arg in argv)
    ]
    alembic = [i for i, argv in enumerate(fake.argvs) if "alembic" in argv]
    assert len(alembic) == 1
    env = fake.envs[alembic[0]]
    assert env is not None
    assert _URL_CREDENTIAL in env["DATABASE_URL"]


@pytest.mark.criterion("REQ-ING-033")
@pytest.mark.parametrize("fail", ["dump", "list", "read"])
def test_a_failed_dump_or_verification_never_reaches_alembic(
    subprocess_only: Callable[[str], _FakeSubprocess], fail: str
) -> None:
    """Validates app.setup.migration.run_migrate end to end at the subprocess
    boundary for each failing backup step."""
    fake = subprocess_only(fail)

    with pytest.raises(migration.MigrateError):
        _migrate_quietly()

    assert not [argv for argv in fake.argvs if "alembic" in argv]


@pytest.mark.criterion("REQ-ING-033")
def test_ctrl_c_mid_dump_leaves_no_partial_and_restarts_the_stopped_daemon(
    subprocess_only: Callable[[str], _FakeSubprocess], tmp_path: Path
) -> None:
    """Validates app.setup.migration.run_migrate and db_backup.take_verified_backup
    together at the subprocess boundary: an interrupted dump removes its partial
    file, the scheduler it stopped is restarted, and Alembic is never called."""
    fake = subprocess_only("interrupt-dump")

    with pytest.raises(KeyboardInterrupt):
        _migrate_quietly()

    backups = tmp_path / "backups"
    assert backups.is_dir()
    assert list(backups.iterdir()) == []
    assert not [argv for argv in fake.argvs if "alembic" in argv]
    restarts = [argv for argv in fake.argvs if "restart" in argv]
    assert restarts and restarts[-1][-1] == "scheduler"
