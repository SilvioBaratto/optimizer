"""``portopt migrate``: back up the compose database, verify the backup, then migrate.

The containers and ``portopt start`` refuse to apply pending migrations to a
database that holds data, because some migrations delete data. This is the command
they send the operator to. It shows the revisions that will run and asks, stops the
scheduler and fund daemons so nothing writes during the dump or holds a lock the
DDL needs, takes and verifies a ``pg_dump`` (:mod:`app.setup.db_backup`), runs the
Alembic upgrade to head on the host, and reads the state back. A failed backup
means no migration. When anything between stopping the daemons and the end of the
upgrade fails or is interrupted (Ctrl-C, or SIGTERM and SIGHUP, which raise
:class:`TerminationSignal` while the command runs unless they were ignored when it
started, as ``nohup`` ignores SIGHUP), it reads the state again and restarts every
daemon it had begun to stop if the database is still at its earlier revision, which
their previous code fits, or if the state cannot be read; a database that moved is
left to ``portopt start``. On Windows only SIGTERM is handled. SIGKILL and a power
loss cannot be handled: they may leave the ``.partial`` dump and the stopped daemons
behind, and a SIGKILL during the upgrade does not stop the Alembic child, which can
still commit; rerun ``portopt migrate``, then ``portopt start``.
"""

from __future__ import annotations

import logging
import os
import signal
import threading
import traceback
from collections.abc import Callable, Iterator
from contextlib import contextmanager, suppress
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from types import FrameType
from typing import Any

from portopt_db.migration_state import (
    MigrationState,
    MigrationStateError,
    MigrationStatus,
    describe,
    unstamped_refusal_message,
)
from sqlalchemy import make_url

from app.setup import config_file, db_backup, docker_bootstrap, host_database
from app.utils.log_redaction import redact_secrets

logger = logging.getLogger(__name__)

PROCEED_PROMPT = "Proceed?"
APP_SERVICES = frozenset({"scheduler", "fund"})
NO_BACKUP_NEEDS_YES = (
    "--no-backup migrates without a safety net; add --yes to confirm you want that."
)
_UPGRADE_TAIL_LINES = 10
_STDERR_FD = 2


class MigrateError(RuntimeError):
    """Raised when ``portopt migrate`` refuses or fails.

    The message says what state the database and the daemons were left in.
    """


@dataclass(frozen=True)
class MigrateOptions:
    """How ``portopt migrate`` was asked to run.

    Attributes:
        backup_dir: Where the dump goes; the ``backup_dir`` config key or
            portopt's own ``backups`` folder when ``None``.
        no_backup: Skip the dump (only together with ``assume_yes``).
        assume_yes: Do not ask for confirmation.
    """

    backup_dir: Path | None = None
    no_backup: bool = False
    assume_yes: bool = False


@dataclass(frozen=True)
class MigrateResult:
    """What ``portopt migrate`` did.

    Attributes:
        migrated: Whether an upgrade ran (``False`` for an empty or current database).
        head: The head revision of the checkout's migration tree.
        backup: The verified dump taken first, ``None`` when none was taken.
    """

    migrated: bool
    head: str
    backup: db_backup.Backup | None


def run_migrate(
    options: MigrateOptions,
    *,
    confirm: Callable[[str], bool],
    now: Callable[[], datetime] = datetime.now,
) -> MigrateResult:
    """Back up and migrate the compose database when revisions are pending.

    For the duration of the call, in the main thread, SIGTERM and SIGHUP raise
    :class:`TerminationSignal` (a signal ignored when the call starts, such as SIGHUP
    under ``nohup``, stays ignored), so a closed terminal or a dropped SSH session goes
    through the same cleanup and recovery as Ctrl-C; once one arrives, further ones
    are only noted, and the previous handlers are put back afterwards. On Windows
    only SIGTERM exists to handle. SIGKILL and a power loss cannot be caught: they may
    leave the ``.partial`` dump and the stopped daemons behind, and a SIGKILL during
    the upgrade leaves the Alembic child running, which can still commit.

    Args:
        options: The command-line choices.
        confirm: Asks the operator a yes/no question; not called with ``assume_yes``.
        now: The clock that names the dump.

    Returns:
        What was done; an empty or current database is left alone, without a dump.

    Raises:
        MigrateError: ``no_backup`` without ``assume_yes``, the state cannot be read,
            the database has tables but no Alembic stamp (whatever the flags), a fund
            command is running, the operator declined, or the backup, the upgrade or
            the final check failed.
        DockerError: Docker or the db service is unavailable.
        TerminationSignal: SIGTERM or SIGHUP arrived; raised after the cleanup.
        KeyboardInterrupt: Ctrl-C; raised after the cleanup.
    """
    with _terminating_signals(_raise_termination):
        return _run_migrate(options, confirm=confirm, now=now)


def _run_migrate(
    options: MigrateOptions,
    *,
    confirm: Callable[[str], bool],
    now: Callable[[], datetime],
) -> MigrateResult:
    if options.no_backup and not options.assume_yes:
        raise MigrateError(NO_BACKUP_NEEDS_YES)
    docker_bootstrap.ensure_docker()
    repo = docker_bootstrap.compose_dir()
    status = _read_migratable_state(repo)
    if status.state is not MigrationState.PENDING:
        print(describe(status))
        return MigrateResult(migrated=False, head=status.head, backup=None)
    directory = _backup_dir(options)
    _warn_if_shared(directory)
    _refuse_while_a_fund_round_runs(repo)
    print(_plan(status, directory))
    if not options.assume_yes and not confirm(PROCEED_PROMPT):
        raise MigrateError("Not confirmed; nothing was changed.")
    # The prompt can wait for minutes, long enough for someone to start a round.
    _refuse_while_a_fund_round_runs(repo)
    backup = _stop_back_up_and_upgrade(repo, status, directory, now())
    _confirm_after_upgrade(repo, status.head, backup)
    _report(status.head, backup)
    return MigrateResult(migrated=True, head=status.head, backup=backup)


def _confirm_after_upgrade(
    repo: Path, head: str, backup: db_backup.Backup | None
) -> None:
    """Read the state back, and say the upgrade completed if that read is interrupted.

    Alembic has returned success by now, so an interruption here leaves a migrated
    database whose daemons are still stopped: the way on is ``portopt start``.
    """
    try:
        _confirm_at_head(repo)
    except (KeyboardInterrupt, TerminationSignal):
        kept = f" The backup taken before it is {backup.path}." if backup else ""
        _say(
            f"The upgrade to {head} had completed before the interruption; only the "
            f"check after it did not run.{kept} Run `portopt start` to bring the "
            "stack back on the new code."
        )
        raise


def _stop_back_up_and_upgrade(
    repo: Path, before: MigrationStatus, directory: Path | None, started: datetime
) -> db_backup.Backup | None:
    """Stop the daemons, back up, then upgrade; on any way out, put back what fits.

    Every exception, ``KeyboardInterrupt`` and a stop that failed halfway included,
    goes through :func:`_recover` before it propagates unchanged.
    """
    stopped: list[str] = []
    try:
        _stop_app_services(repo, stopped)
        backup = _back_up(repo, before, directory, started)
        _upgrade(repo, backup)
    except BaseException:
        _recover(repo, stopped, before)
        raise
    return backup


class TerminationSignal(BaseException):
    """Raised in the main thread on SIGTERM or SIGHUP during ``portopt migrate``.

    A ``BaseException``, like ``KeyboardInterrupt``, so only the cleanup meant to see
    every way out catches it.

    Attributes:
        signum: The signal that arrived.
    """

    def __init__(self, signum: int) -> None:
        super().__init__(f"interrupted by {signal.Signals(signum).name}")
        self.signum = signum


_TERMINATING_SIGNALS = tuple(
    getattr(signal, name) for name in ("SIGTERM", "SIGHUP") if hasattr(signal, name)
)
_SignalHandler = Callable[[int, FrameType | None], Any]


def _raise_termination(signum: int, frame: FrameType | None) -> None:
    # A closed terminal often sends SIGHUP twice. Before the cleanup starts, every
    # signal this handler owns is switched to a note, so a second one cannot skip
    # the partial-dump removal or the restart; the context's finally restores all.
    for handled in _TERMINATING_SIGNALS:
        if signal.getsignal(handled) is _raise_termination:
            signal.signal(handled, _note_late_signal)
    raise TerminationSignal(signum)


def _note_late_signal(signum: int, frame: FrameType | None) -> None:
    # Straight to the descriptor: this runs inside a signal handler, and print()
    # landing in the middle of another write to the same buffered stream raises
    # "RuntimeError: reentrant call", which would cut the cleanup short.
    note = (
        f"warning: {signal.Signals(signum).name} received while cleaning up; "
        "finishing that first.\n"
    )
    with suppress(OSError):
        os.write(_STDERR_FD, note.encode())


@contextmanager
def _terminating_signals(handler: _SignalHandler) -> Iterator[None]:
    """Route SIGTERM and SIGHUP to ``handler`` for the block, then restore the old ones.

    A signal that is ignored when the block starts stays ignored: under ``nohup``,
    SIGHUP is ignored precisely so that a dropped session does not stop the command.
    Off the main thread nothing is installed: ``signal.signal`` works only there.
    """
    if threading.current_thread() is not threading.main_thread():
        yield
        return
    previous = {
        signum: signal.signal(signum, handler)
        for signum in _TERMINATING_SIGNALS
        if signal.getsignal(signum) is not signal.SIG_IGN
    }
    try:
        yield
    finally:
        for signum, old in previous.items():
            # None: a handler set outside Python, which only the default can stand for.
            signal.signal(signum, old if old is not None else signal.SIG_DFL)


def _say(message: str) -> None:
    """Print, unless the terminal is gone (SIGHUP), which must not stop the recovery."""
    with suppress(OSError):
        print(message, flush=True)


def _read_migratable_state(repo: Path) -> MigrationStatus:
    """Read the state, refusing one no migration may act on.

    Tables without an Alembic stamp are refused whatever the flags: the dump could
    never verify (it holds no stamp) and the upgrade would replay the whole tree
    from base over the data.
    """
    docker_bootstrap.bring_up_db(repo=repo)
    try:
        status = host_database.read_state(host_database.db_package_dir(repo))
    except MigrationStateError as exc:
        raise MigrateError(f"Could not read the migration state: {exc}") from exc
    if status.state is MigrationState.UNSTAMPED:
        raise MigrateError(unstamped_refusal_message(status))
    return status


def _backup_dir(options: MigrateOptions) -> Path | None:
    if options.no_backup:
        return None
    if options.backup_dir is not None:
        return db_backup.resolve_backup_dir(options.backup_dir, {})
    return db_backup.resolve_backup_dir(None, config_file.load_config())


def _refuse_while_a_fund_round_runs(repo: Path) -> None:
    drivers = docker_bootstrap.fund_drivers(repo=repo)
    if drivers:
        running = "\n  ".join(drivers)
        raise MigrateError(
            "the fund container is running these, and migrating stops it, which "
            f"would kill them mid-flight:\n  {running}\n"
            "Let them finish, then rerun `portopt migrate`."
        )


def _plan(status: MigrationStatus, directory: Path | None) -> str:
    steps = "\n".join(f"  {step.revision}  {step.message}" for step in status.pending)
    backup = (
        f"A verified pg_dump is written to {directory} before anything changes."
        if directory is not None
        else "WARNING: --no-backup: nothing is backed up, and revisions that delete "
        "data cannot be undone."
    )
    return (
        f"The database is at revision {status.current_label}; this version's head "
        f"is {status.head}. The upgrade runs {status.count} revision(s):\n"
        f"{steps}\n"
        "The scheduler and fund containers are stopped first, so nothing writes to "
        "the database while it is backed up and migrated.\n"
        f"{backup}"
    )


def _stop_app_services(repo: Path, stopped: list[str]) -> None:
    """Stop the running daemons one at a time, recording each one before its stop.

    A name is recorded before Docker is asked, because an interrupted or failed stop
    may still have stopped the container (the scheduler drains for up to a minute);
    restarting one that kept running is harmless, leaving one stopped silently is not.
    """
    running = sorted(docker_bootstrap.running_services(repo=repo) & APP_SERVICES)
    for name in running:
        stopped.append(name)
        print(f"Stopping {name}...")
        docker_bootstrap.stop_services([name], repo=repo)


def _back_up(
    repo: Path, status: MigrationStatus, directory: Path | None, started: datetime
) -> db_backup.Backup | None:
    if directory is None:
        print("warning: migrating without a backup (--no-backup).")
        return None
    target = make_url(host_database.HOST_DB_URL)
    if not target.database or not target.username:
        raise MigrateError("the host database URL names no database or user")
    print(f"Backing up {target.database} to {directory} (this can take a while)...")
    try:
        return db_backup.take_verified_backup(
            repo=repo,
            directory=db_backup.prepare_backup_dir(directory),
            database=target.database,
            user=target.username,
            expected_tables=status.tables,
            now=started,
        )
    except (db_backup.BackupError, OSError) as exc:
        raise MigrateError(
            f"The backup failed, so the database was not migrated: {exc}"
        ) from exc


def _upgrade(repo: Path, backup: db_backup.Backup | None) -> None:
    print("Applying the migrations...")
    try:
        result = docker_bootstrap.run_alembic_upgrade(
            host_database.db_package_dir(repo)
        )
    except (OSError, docker_bootstrap.DockerError) as exc:
        raise MigrateError(_upgrade_failed(str(exc), backup)) from exc
    if result.returncode != 0:
        output = (result.stderr or result.stdout or "").strip().splitlines()
        raise MigrateError(
            _upgrade_failed("\n".join(output[-_UPGRADE_TAIL_LINES:]), backup)
        )


def _upgrade_failed(detail: str, backup: db_backup.Backup | None) -> str:
    kept = f"\nThe backup taken before it is {backup.path}." if backup else ""
    return (
        "The upgrade failed. Alembic applies it in one transaction, so the database "
        f"is still at its earlier revision.\n{detail}{kept}"
    )


def _recover(repo: Path, stopped: list[str], before: MigrationStatus) -> None:
    """Restart the stopped daemons if the database is still where they left it.

    Runs while another exception propagates and never raises one of its own, so that
    exception is the one the caller sees. While it runs, SIGTERM and SIGHUP only
    print a note, so a second signal cannot cut the restart short; a second Ctrl-C or
    an error inside it is reported and the recovery stops there, leaving the daemons
    it had not restarted yet stopped (as they were before it started).
    """
    if not stopped:
        return
    with _terminating_signals(_note_late_signal):
        try:
            _restore(repo, stopped, before)
        # Broad on purpose: whatever happens here must not replace the propagating
        # error, which the operator needs to see.
        except (Exception, KeyboardInterrupt, TerminationSignal) as exc:
            _log_swallowed("Restoring the daemons was cut short", exc)
            _say(
                f"warning: putting the daemons back was cut short ({_reason(exc)}); "
                f"{', '.join(stopped)} may still be stopped. Run `portopt migrate` "
                "again, or `portopt start` once the database is at head."
            )


def _reason(exc: BaseException) -> str:
    """Return the exception's message, or its type when it has none (Ctrl-C).

    A driver or compose error can quote a database URL, so its password is masked.
    """
    return redact_secrets(str(exc) or type(exc).__name__)


def _log_swallowed(message: str, exc: BaseException) -> None:
    """Log an error the recovery swallows: one WARNING line, the traceback at DEBUG.

    ``portopt migrate`` prints every WARNING on the operator's terminal, so the
    WARNING record carries no ``exc_info``, which would print the stack trace there.
    The traceback goes into the DEBUG message already redacted, because the
    redaction filter rewrites a record's message and never its ``exc_info``.
    """
    text = str(exc)
    described = f"{type(exc).__name__}: {text}" if text else type(exc).__name__
    logger.warning("%s: %s", message, redact_secrets(described))
    if logger.isEnabledFor(logging.DEBUG):
        trace = "".join(traceback.format_exception(exc)).rstrip()
        logger.debug("%s:\n%s", message, redact_secrets(trace))


def _restore(repo: Path, stopped: list[str], before: MigrationStatus) -> None:
    """Restart the daemons the database still fits; say why not when it moved.

    A database still at its earlier revision fits the daemons' previous code. One
    that moved does not, so they stay stopped for ``portopt start`` to rebuild. When
    the state cannot be read they are restarted anyway: a daemon whose code does not
    fit the database exits at start instead of running against it.
    """
    names = ", ".join(stopped)
    try:
        after = host_database.read_state(host_database.db_package_dir(repo))
    # Broad on purpose: any failure to read means "unknown", handled the same way.
    except Exception as exc:
        _log_swallowed("Could not read the migration state to recover", exc)
        _say(
            "warning: could not read the migration state after the failure "
            f"({_reason(exc)}); "
            f"restarting {names} anyway."
        )
        _restart(repo, stopped)
        return
    if after.current == before.current:
        _restart(repo, stopped)
        return
    _say(
        f"The database is now at {after.current_label}, no longer at "
        f"{before.current_label}, so {names} stay stopped. Run `portopt start` to "
        "rebuild and start them on the new code."
    )


def _restart(repo: Path, stopped: list[str]) -> None:
    _say(f"Restarting {', '.join(stopped)} on their previous code.")
    try:
        docker_bootstrap.restart_services(stopped, repo=repo)
    except (docker_bootstrap.DockerError, OSError) as exc:
        _log_swallowed(f"Could not restart {', '.join(stopped)}", exc)
        _say(f"warning: could not restart {', '.join(stopped)}: {_reason(exc)}")


def _warn_if_shared(directory: Path | None) -> None:
    """Warn, before anything stops, when others can read an existing backup folder."""
    if directory is None or not directory.is_dir():
        return
    warning = db_backup.shared_access_warning(directory)
    if warning is not None:
        print(warning)


def _confirm_at_head(repo: Path) -> None:
    try:
        status = host_database.read_state(host_database.db_package_dir(repo))
    except MigrationStateError as exc:
        raise MigrateError(
            f"The upgrade finished, but the state could not be read back: {exc}"
        ) from exc
    if status.state is not MigrationState.AT_HEAD:
        raise MigrateError(
            "The upgrade finished, but the database is not at head (at "
            f"{status.current_label}, head {status.head})."
        )


def _report(head: str, backup: db_backup.Backup | None) -> None:
    print(f"Migrated to {head}.")
    if backup is not None:
        print(
            f"Backup: {backup.path} ({db_backup.format_size(backup.size_bytes)}). "
            "pg_restore it into a scratch database to read the data the migrations "
            "removed."
        )
    print("Run `portopt start` to rebuild and start the stack on the new code.")
