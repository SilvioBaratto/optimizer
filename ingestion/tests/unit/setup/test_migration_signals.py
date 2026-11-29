"""``portopt migrate`` under SIGTERM and SIGHUP: a closed terminal, a dropped session.

Each test runs ``migration.run_migrate`` in a child Python process whose Docker,
database and Alembic collaborators are fakes (nothing is contacted), blocks it in the
dump or in the upgrade, sends it the signal, and checks what a real operator would
find afterwards: the partial dump gone, the stopped daemon restarted, the process
ended by the signal's conventional exit status.

The parent sends at most one signal, once the child reports it is blocked. Any further
signal comes from the child itself, from the exact step where the test needs it to
land: two signals sent from the parent would race the child's own handling of the
first, and the outcome would depend on scheduling.
"""

from __future__ import annotations

import signal
import subprocess
import sys
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import IO

import pytest

from app.cli import _SIGNAL_EXIT_BASE

_SIGNAL_TIMEOUT_SECONDS = 30
_READY_TIMEOUT_SECONDS = 30
# A blocked step outlasts the parent's wait, so only the signal can end it in time.
_BLOCK_SECONDS = 2 * _SIGNAL_TIMEOUT_SECONDS

# The child: every collaborator faked, one step blocks until a signal arrives. It
# reads the parent's constants from the prelude _child_script puts in front of it.
_CHILD = r'''
import os, select, signal, subprocess, sys
from pathlib import Path

from portopt_db.migration_state import MigrationState, MigrationStatus, PendingRevision

from app.setup import docker_bootstrap, host_database, migration

phase, workdir = sys.argv[1], Path(sys.argv[2])
if phase == "nohup":
    # What `nohup` does before it execs the command.
    signal.signal(signal.SIGHUP, signal.SIG_IGN)
behind = MigrationStatus(
    MigrationState.PENDING, "8ed6504aee6a", ("2266e24c509f",),
    (PendingRevision("8ed6504aee6a", "drop the scraper tables"),),
    ("public.instruments",),
)
at_head = MigrationStatus(
    MigrationState.AT_HEAD, "8ed6504aee6a", ("8ed6504aee6a",), (),
    ("public.instruments",),
)
upgraded = []
LISTING = (
    b"4000; 0 1 TABLE DATA public instruments postgres\n"
    b"4001; 0 1 TABLE DATA public alembic_version postgres\n"
)


def say(*parts):
    """Print one line for the parent test, unbuffered."""
    print(*parts, flush=True)


def restart(names, **kw):
    """Stand in for compose restart; in one phase, deliver a second SIGTERM first."""
    if phase == "signal-during-restart":
        os.kill(os.getpid(), signal.SIGTERM)
    say("RESTARTED", *names)


def block():
    """Tell the parent this step is running, then wait for its signal."""
    # A sleep would run to its end if the signal landed just before it began, because
    # Python runs its handler only once the call returns; the wakeup pipe holds the
    # signal's byte until the select reads it, whenever the signal came.
    wake_read, wake_write = os.pipe()
    os.set_blocking(wake_write, False)
    signal.set_wakeup_fd(wake_write, warn_on_full_buffer=False)
    try:
        say("BLOCKED")
        select.select([wake_read], [], [], BLOCK_SECONDS)
    finally:
        if phase == "two-signals":
            # The first signal has switched the handlers to noting and the partial dump
            # is still on disk, so this one must not skip its removal.
            os.kill(os.getpid(), signal.SIGTERM)


def exec_in_service(service, argv, *, repo, stdin=None, stdout=None, timeout):
    """Play pg_dump and pg_restore; the dump blocks in the phases that signal it."""
    if argv[0] == "pg_dump":
        stdout.write(b"PGDMP partial archive")
        stdout.flush()
        if phase in ("dump", "signal-during-restart", "two-signals"):
            block()
        elif phase == "nohup":
            # What a closed terminal sends, while the dump is certainly running.
            os.kill(os.getpid(), signal.SIGHUP)
        return subprocess.CompletedProcess(argv, 0, b"", b"")
    stdin.read()
    listing = LISTING if "--list" in argv else b""
    return subprocess.CompletedProcess(argv, 0, listing, b"")


def run_alembic_upgrade(db_dir):
    """Block like a long upgrade until the parent's signal arrives, or succeed."""
    if phase == "nohup":
        upgraded.append(True)
        return subprocess.CompletedProcess(["alembic"], 0, "", "")
    block()
    raise AssertionError("the upgrade was never interrupted")


host_database.read_state = lambda db_dir: at_head if upgraded else behind
docker_bootstrap.ensure_docker = lambda: None
docker_bootstrap.compose_dir = lambda: workdir
docker_bootstrap.bring_up_db = lambda **kw: None
docker_bootstrap.running_services = lambda **kw: {"scheduler"}
docker_bootstrap.fund_drivers = lambda **kw: []
docker_bootstrap.stop_services = lambda names, **kw: say("STOPPED", *names)
docker_bootstrap.restart_services = restart
docker_bootstrap.exec_in_service = exec_in_service
docker_bootstrap.run_alembic_upgrade = run_alembic_upgrade
migration.config_file.load_config = lambda **kw: {}

before = signal.getsignal(signal.SIGTERM), signal.getsignal(signal.SIGHUP)
options = migration.MigrateOptions(backup_dir=workdir / "backups", assume_yes=True)
try:
    migration.run_migrate(options, confirm=lambda message: True)
    say("MIGRATED")
except migration.TerminationSignal as exc:
    after = signal.getsignal(signal.SIGTERM), signal.getsignal(signal.SIGHUP)
    say("HANDLERS-RESTORED" if after == before else "HANDLERS-LEAKED")
    sys.exit(SIGNAL_EXIT_BASE + exc.signum)
'''


def _child_script() -> str:
    prelude = (
        f"SIGNAL_EXIT_BASE = {_SIGNAL_EXIT_BASE}\nBLOCK_SECONDS = {_BLOCK_SECONDS}\n"
    )
    return prelude + _CHILD


@contextmanager
def _watchdog(proc: subprocess.Popen[str], seconds: float) -> Iterator[None]:
    """Kill ``proc`` after ``seconds``, so a stuck child fails the test, not hangs it."""
    timer = threading.Timer(seconds, proc.kill)
    timer.start()
    try:
        yield
    finally:
        timer.cancel()


def _read_until_blocked(proc: subprocess.Popen[str], stdout: IO[str]) -> list[str]:
    """Return the child's output up to its ``BLOCKED`` line; fail if it never comes."""
    lines: list[str] = []
    with _watchdog(proc, _READY_TIMEOUT_SECONDS):
        # readline returns "" only at end of output: the child exited or was killed.
        for line in iter(stdout.readline, ""):
            lines.append(line)
            if line.startswith("BLOCKED"):
                return lines
    pytest.fail(f"child ended or timed out before blocking: {''.join(lines)}")


def _run_child(tmp_path: Path, phase: str, *signums: int) -> tuple[int, str]:
    """Run the child to its end and return its exit status and everything it printed.

    ``signums`` are sent once the child has reported it is blocked; with none, the
    child runs on its own and sends itself whatever the phase needs.
    """
    script = tmp_path / "child.py"
    script.write_text(_child_script(), encoding="utf-8")
    proc = subprocess.Popen(  # noqa: S603 - this interpreter, the test's own child
        [sys.executable, str(script), phase, str(tmp_path)],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    stdout = proc.stdout
    assert stdout is not None
    try:
        lines = _read_until_blocked(proc, stdout) if signums else []
        for signum in signums:
            proc.send_signal(signum)
        with _watchdog(proc, _SIGNAL_TIMEOUT_SECONDS):
            # Not communicate(): with a timeout it reads the raw descriptor and would
            # miss whatever readline already buffered.
            rest = stdout.read()
            proc.wait()
    finally:
        proc.kill()
        proc.wait()
        stdout.close()
    return proc.returncode, "".join(lines) + rest


def _backups(tmp_path: Path) -> list[str]:
    return sorted(path.name for path in (tmp_path / "backups").iterdir())


_SIGNALS = [
    pytest.param(signal.SIGTERM, id="SIGTERM"),
    pytest.param(signal.SIGHUP, id="SIGHUP"),
]


@pytest.mark.criterion("REQ-ING-033")
@pytest.mark.parametrize("signum", _SIGNALS)
def test_a_signal_during_the_dump_removes_the_partial_and_restarts_the_daemon(
    tmp_path: Path, signum: int
) -> None:
    """Validates app.setup.migration.run_migrate under SIGTERM/SIGHUP mid-dump: the
    BaseException cleanup runs, so no partial is left, the stopped scheduler comes
    back, the handlers are put back and the exit status is the shell's code for the
    signal."""
    code, out = _run_child(tmp_path, "dump", signum)

    assert code == _SIGNAL_EXIT_BASE + signum, out
    assert "RESTARTED scheduler" in out
    assert "HANDLERS-RESTORED" in out
    assert _backups(tmp_path) == []


@pytest.mark.criterion("REQ-ING-033")
@pytest.mark.parametrize("signum", _SIGNALS)
def test_a_signal_during_the_upgrade_keeps_the_backup_and_restarts_the_daemon(
    tmp_path: Path, signum: int
) -> None:
    """Validates app.setup.migration.run_migrate under SIGTERM/SIGHUP mid-upgrade: the
    verified dump stays, the state still reads as before, so the scheduler is back."""
    code, out = _run_child(tmp_path, "upgrade", signum)

    assert code == _SIGNAL_EXIT_BASE + signum, out
    assert "RESTARTED scheduler" in out
    assert "HANDLERS-RESTORED" in out
    names = _backups(tmp_path)
    assert len(names) == 1 and names[0].endswith("-pre-migrate.dump")


@pytest.mark.criterion("REQ-ING-033")
def test_a_second_signal_during_the_restart_does_not_cut_it_short(
    tmp_path: Path,
) -> None:
    """Validates app.setup.migration.run_migrate when another SIGTERM lands while the
    daemons are being restarted: it is noted, the restart finishes, and the first
    signal still ends the process."""
    code, out = _run_child(tmp_path, "signal-during-restart", signal.SIGTERM)

    assert code == _SIGNAL_EXIT_BASE + signal.SIGTERM, out
    assert "RESTARTED scheduler" in out
    assert "finishing that first" in out
    assert _backups(tmp_path) == []


@pytest.mark.criterion("REQ-ING-033")
def test_under_nohup_a_hangup_is_ignored_and_the_migrate_finishes(
    tmp_path: Path,
) -> None:
    """Validates app.setup.migration.run_migrate under ``nohup``: SIGHUP was ignored
    before the run, so it stays ignored and a dropped session no longer stops a
    migrate that was started to survive one."""
    code, out = _run_child(tmp_path, "nohup")

    assert code == 0, out
    assert "MIGRATED" in out
    assert "RESTARTED" not in out
    names = _backups(tmp_path)
    assert len(names) == 1 and names[0].endswith("-pre-migrate.dump")


@pytest.mark.criterion("REQ-ING-033")
def test_two_signals_in_a_row_still_clean_up_and_restart(tmp_path: Path) -> None:
    """Validates app.setup.migration.run_migrate when a closed terminal sends SIGHUP
    and another signal follows as the cleanup starts: the first one starts the
    cleanup, the second is only noted, so the partial is removed and the scheduler
    comes back."""
    code, out = _run_child(tmp_path, "two-signals", signal.SIGHUP)

    assert code == _SIGNAL_EXIT_BASE + signal.SIGHUP, out
    assert "finishing that first" in out
    assert "RESTARTED scheduler" in out
    assert _backups(tmp_path) == []
