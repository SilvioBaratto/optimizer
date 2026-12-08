"""Docker + database bootstrap for the portopt install wizard (SPEC D4/D11/D12).

Cross-platform Docker verification (works under Docker Desktop and Linux
Engine), then bring up Postgres and run the Alembic upgrade when the database is new
or already up to date (migrate-only, no data seeding; pending revisions over data are
left to ``portopt migrate``). All commands are static argv lists run without a shell.
"""

from __future__ import annotations

import json
import logging
import os
import queue
import re
import shlex
import shutil
import subprocess
import sys
import threading
import time
from collections import deque
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from functools import partial
from itertools import pairwise
from pathlib import Path
from typing import BinaryIO, Protocol

from portopt_db.migration_state import MigrationStateError

from app.setup import (
    ca_bundle,
    host_database,
    image_source,
    path_install,
    start_progress,
)

logger = logging.getLogger(__name__)

# Env var docker-compose.yml's `ca_bundle` secret reads its file path from.
_CA_BUNDLE_ENV = "CA_BUNDLE_FILE"
_FUND_UID_ENV = "PORTOPT_FUND_UID"
_FUND_GID_ENV = "PORTOPT_FUND_GID"
# The uid the fund image runs as unless told otherwise (docker-compose.yml `user:`).
_IMAGE_UID = 1000


class DockerError(RuntimeError):
    """Raised when Docker is unavailable or a bootstrap command fails."""


# Seconds a docker call may take before it is declared hung. A frozen Docker VM (a
# Colima VM whose backing volume dropped) accepts the connection and never answers,
# which would otherwise hang `start`, `stop` and `status` for good.
_QUICK_TIMEOUT = 60.0
# Stopping waits out each service's grace period (the scheduler drains for 60s).
_STOP_TIMEOUT = 180.0
# `up -d --wait` may first pull postgres and adminer; the wait itself is added on top.
_UP_TIMEOUT = 600.0
_BUILD_TIMEOUT = 3600.0
_RUNTIME_START_TIMEOUT = 600.0
_MIGRATE_TIMEOUT = 1800.0
# Output lines a failed streamed call quotes: BuildKit's error summary (the failing
# step's last output and the `failed to solve` line) fits well inside it.
_TAIL_LINES = 40
# Seconds between two view ticks while a streamed call runs (the status poll).
_TICK_SECONDS = 2.0
# Seconds one status poll may take, so a slow daemon freezes the status line briefly
# rather than for a whole quick-call timeout.
_STATUS_POLL_TIMEOUT = 10.0
# The status a shell reports for a process ended by SIGINT (128 + 2).
_SIGINT_STATUS = 130


def _hung_message(cmd: Sequence[str], timeout: float | None) -> str:
    return (
        f"`{shlex.join(cmd)}` did not finish within {timeout:.0f}s; the Docker "
        "daemon is not responding. Restart the Docker runtime and retry."
    )


def _run(
    cmd: list[str],
    *,
    cwd: str | None = None,
    env: dict[str, str] | None = None,
    timeout: float | None = _QUICK_TIMEOUT,
) -> subprocess.CompletedProcess[str]:
    """Run a static argv without a shell.

    Raises:
        DockerError: The command did not finish within ``timeout`` seconds (it is
            killed).
    """
    try:
        return subprocess.run(  # noqa: S603 - static, trusted argv; never shell=True
            cmd,
            capture_output=True,
            text=True,
            check=False,
            cwd=cwd,
            env=env,
            timeout=timeout,
        )
    except subprocess.TimeoutExpired as exc:
        raise DockerError(_hung_message(cmd, timeout)) from exc


def _install_hint() -> str:
    if sys.platform in ("win32", "darwin"):
        return "Install Docker Desktop: https://www.docker.com/products/docker-desktop/"
    return (
        "Install Docker Engine + the compose plugin: "
        "https://docs.docker.com/engine/install/"
    )


def _start_hint() -> str:
    if sys.platform in ("win32", "darwin"):
        return "Start Docker Desktop and retry."
    return "Start the Docker daemon (e.g. `sudo systemctl start docker`) and retry."


def compose_dir() -> Path:
    """Return the checkout whose ``docker-compose.yml`` drives the stack.

    Compose resolves the compose file and every ``./secrets/<name>`` mount source
    relative to its project directory, so each compose call and each rendered
    plaintext file must be anchored here rather than to the current directory.

    Raises:
        DockerError: If no checkout can be located (e.g. ``portopt`` was installed
            with ``uv tool install`` and never cloned), before anything is written.
    """
    repo = path_install.locate_repo()
    if repo is None:
        raise DockerError(
            "Cannot locate the optimizer checkout (no docker-compose.yml). Run "
            "portopt from inside a clone of the repository, or set OPTIMIZER_REPO "
            "to its path."
        )
    return repo


def fund_user_env() -> dict[str, str]:
    """Return the host ids the fund container should run as, or ``{}`` for the default.

    A bind mount keeps the host's numeric owner on a Linux host, so the image's user
    (uid 1000) cannot write ``./exports`` when another uid owns it, and what it writes
    is unreadable to the host user. Running the container as the invoking user fixes
    both. Docker Desktop and Colima present host files as the container user, a
    uid-1000 host already matches the image, and root is never made the container's
    user because the CLI happened to run as root. An operator-exported value wins.
    """
    if sys.platform != "linux" or _FUND_UID_ENV in os.environ:
        return {}
    uid = os.getuid()
    if uid in (0, _IMAGE_UID):
        return {}
    return {_FUND_UID_ENV: str(uid), _FUND_GID_ENV: str(os.getgid())}


def _compose_env(repo: Path) -> dict[str, str] | None:
    """Return the compose environment, or ``None`` to inherit the caller's.

    docker-compose.yml defaults the ``ca_bundle`` build secret to a committed empty
    file so a plain ``docker compose`` works on a fresh clone. Once ``--corp-ca`` has
    generated a real bundle, ``CA_BUNDLE_FILE`` swaps it in; an operator-exported
    value is left alone. On a Linux host the fund container also runs as the
    invoking user (:func:`fund_user_env`).
    """
    extra = fund_user_env()
    if _CA_BUNDLE_ENV not in os.environ:
        bundle = repo / ca_bundle.DEFAULT_BUNDLE_PATH
        if bundle.is_file() and bundle.stat().st_size > 0:
            extra[_CA_BUNDLE_ENV] = str(bundle)
    return {**os.environ, **extra} if extra else None


def _compose(
    *args: str,
    repo: Path | None = None,
    extra_env: Mapping[str, str] | None = None,
    timeout: float | None = _QUICK_TIMEOUT,
) -> subprocess.CompletedProcess[str]:
    """Run ``docker compose <args>`` with the checkout as the project directory.

    Args:
        *args: Arguments for ``docker compose``.
        repo: A checkout the caller already resolved (``portopt start`` rendered the
            secrets under it). It is also passed as ``--project-directory`` so
            compose cannot fall back to another directory; without it the checkout
            is located here.
        extra_env: Variables added to the compose environment, for the interpolation
            in ``docker-compose.yml`` (the image source hashes).
        timeout: Seconds before the call is declared hung.

    Raises:
        DockerError: No checkout can be located, or the call timed out.
    """
    call = _compose_invocation(args, repo=repo, extra_env=extra_env)
    return _run(call.argv, cwd=call.cwd, env=call.env, timeout=timeout)


@dataclass(frozen=True)
class _Invocation:
    argv: list[str]
    cwd: str
    env: dict[str, str] | None


def _compose_invocation(
    args: Sequence[str],
    *,
    repo: Path | None,
    extra_env: Mapping[str, str] | None,
) -> _Invocation:
    """Return the argv, directory and environment of ``docker compose <args>``.

    Shared by the captured and the streamed runner, so both hand Docker the same
    command, project directory and environment (``None`` inherits this process's).

    Raises:
        DockerError: ``repo`` is omitted and no checkout can be located.
    """
    project = repo if repo is not None else compose_dir()
    pin = [] if repo is None else ["--project-directory", str(repo)]
    env = _compose_env(project)
    if extra_env:
        env = {**(os.environ if env is None else env), **extra_env}
    return _Invocation(["docker", "compose", *pin, *args], str(project), env)


class StreamView(Protocol):  # pragma: no cover - stub-only interface
    """What a streamed compose call reports to while it runs.

    Every hook is presentation only. The runner calls :meth:`start` once the
    process is up, :meth:`line` per output line, :meth:`tick` every few seconds and
    :meth:`stop` when it ends, and swallows (logging at DEBUG) any exception a hook
    raises, so a broken display never aborts the command it shows.
    """

    def start(self) -> None:
        """Open the display."""

    def line(self, text: str) -> None:
        """Take one output line, newline included."""

    def tick(self) -> None:
        """Refresh what does not come from the output (a status poll)."""

    def stop(self, returncode: int | None) -> None:
        """Close the display; ``returncode`` is ``None`` when the call was killed."""


@dataclass(frozen=True)
class StreamResult:
    """How a streamed compose call ended.

    Attributes:
        returncode: The process's exit code.
        tail: Its last output lines (stdout and stderr merged), newlines stripped.
    """

    returncode: int
    tail: tuple[str, ...]

    @property
    def output(self) -> str:
        """The tail as one text, for an error message."""
        return "\n".join(self.tail)


def _stream_compose(
    *args: str,
    repo: Path | None,
    extra_env: Mapping[str, str] | None,
    timeout: float,
    view: StreamView,
) -> StreamResult:
    """Run ``docker compose <args>`` like :func:`_compose`, streaming into ``view``.

    Raises:
        DockerError: No checkout can be located, or the call timed out.
    """
    call = _compose_invocation(args, repo=repo, extra_env=extra_env)
    return _stream(
        call.argv,
        cwd=call.cwd,
        env=call.env,
        timeout=timeout,
        view=view,
        tick_seconds=_TICK_SECONDS,
    )


def _stream(
    cmd: list[str],
    *,
    cwd: str,
    env: dict[str, str] | None,
    timeout: float,
    view: StreamView,
    tick_seconds: float,
) -> StreamResult:
    """Run a static argv without a shell, handing each output line to ``view``.

    stderr is merged into stdout, so the tail holds compose's and BuildKit's errors.
    A reader thread queues the lines and this thread consumes them, so the view and
    its ticks always run here and a Ctrl-C lands where the child can be reaped.

    Args:
        cmd: The command and its arguments.
        cwd: The directory it runs in.
        env: Its environment; ``None`` inherits this process's.
        timeout: Seconds before the call is declared hung and its process killed.
        view: The display to feed.
        tick_seconds: Seconds between two :meth:`StreamView.tick` calls.

    Returns:
        The exit code and the last :data:`_TAIL_LINES` output lines.

    Raises:
        OSError: The command could not be launched.
        DockerError: It did not finish within ``timeout`` seconds (it is killed).
        KeyboardInterrupt: The operator pressed Ctrl-C (the child is killed first).
    """
    child, lines = _spawn(cmd, cwd=cwd, env=env)
    tail: deque[str] = deque(maxlen=_TAIL_LINES)
    deadline = time.monotonic() + timeout
    returncode: int | None = None
    try:
        # Inside the try: a Ctrl-C while the view starts must still reap the child
        # and give the view its stop, which shows the cursor rich's live bar hid.
        _notify(view.start)
        if not _drain(lines, tail, view, deadline=deadline, tick_seconds=tick_seconds):
            raise subprocess.TimeoutExpired(cmd, timeout)
        returncode = child.wait(timeout=max(0.0, deadline - time.monotonic()))
        # Closed only after the reader saw the end: closing a pipe another thread is
        # still blocked reading can wait on that read's lock.
        if child.stdout is not None:
            child.stdout.close()
        return StreamResult(returncode, tuple(tail))
    except subprocess.TimeoutExpired as exc:
        _reap(child)
        raise DockerError(_hung_message(cmd, timeout)) from exc
    except BaseException:
        _reap(child)
        raise
    finally:
        _notify(view.stop, returncode)


def _spawn(
    cmd: list[str], *, cwd: str, env: dict[str, str] | None
) -> tuple[subprocess.Popen[str], queue.Queue[str | None]]:
    """Start ``cmd`` with merged text output and a reader thread queueing its lines.

    The reader is a daemon thread: after a kill, a grandchild that inherited the
    pipe could keep it open, and that must not keep ``portopt`` from exiting.
    """
    child = subprocess.Popen(  # noqa: S603 - static, trusted argv; never shell=True
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
        bufsize=1,
        cwd=cwd,
        env=env,
    )
    lines: queue.Queue[str | None] = queue.Queue()
    threading.Thread(target=_pump, args=(child.stdout, lines), daemon=True).start()
    return child, lines


def _pump(stream: Iterable[str] | None, lines: queue.Queue[str | None]) -> None:
    """Queue every line of a child's output, then ``None`` once it ends."""
    try:
        for line in stream or ():
            lines.put(line)
    except (OSError, ValueError):
        logger.debug("reading a docker command's output stopped early", exc_info=True)
    finally:
        lines.put(None)


def _drain(
    lines: queue.Queue[str | None],
    tail: deque[str],
    view: StreamView,
    *,
    deadline: float,
    tick_seconds: float,
) -> bool:
    """Hand queued lines to ``view`` until the output ends, ticking it meanwhile.

    Returns:
        ``True`` once the output ended, ``False`` when ``deadline`` passed first.
    """
    next_tick = time.monotonic() + tick_seconds
    while True:
        now = time.monotonic()
        if now >= deadline:
            return False
        if now >= next_tick:
            _notify(view.tick)
            next_tick = time.monotonic() + tick_seconds
            continue
        try:
            line = lines.get(timeout=min(deadline, next_tick) - now)
        except queue.Empty:
            continue
        if line is None:
            return True
        tail.append(line.rstrip("\r\n"))
        _notify(view.line, line)


class _NoView:
    """Shows nothing: stands in for a display that could not be built."""

    def start(self) -> None:
        """Do nothing."""

    def line(self, text: str) -> None:
        """Do nothing."""

    def tick(self) -> None:
        """Do nothing."""

    def stop(self, returncode: int | None) -> None:
        """Do nothing."""


def _view_or_none(factory: Callable[[], StreamView]) -> StreamView:
    """Build a progress view; a display that cannot be built leaves the call bare."""
    try:
        return factory()
    except Exception:
        logger.debug("no progress display; the command runs without it", exc_info=True)
        return _NoView()


def _notify(hook: Callable[..., None], *args: object) -> None:
    """Call a view hook; a display failure is logged, never raised.

    ``SystemExit`` counts as a display failure: rich answers a write to a closed
    stdout (``portopt start | head``) with it, and the build or start it shows must
    still finish. ``KeyboardInterrupt`` is the operator's, so it reaches the runner,
    which reaps the child before re-raising it.
    """
    try:
        hook(*args)
    except (Exception, SystemExit):
        logger.debug("progress display failed; the command carries on", exc_info=True)


def _reap(child: subprocess.Popen[str]) -> None:
    """Kill a streamed child and collect it, so no docker process outlives the call."""
    child.kill()
    child.wait()


def exec_in_service(
    service: str,
    argv: Sequence[str],
    *,
    repo: Path,
    stdin: BinaryIO | None = None,
    stdout: BinaryIO | None = None,
    timeout: float,
) -> subprocess.CompletedProcess[bytes]:
    """Run a command inside a running compose service, with binary stdin and stdout.

    ``-T`` keeps compose from allocating a pseudo-terminal, which would rewrite the
    line endings of a binary stream (a ``pg_dump`` archive) on its way through.

    Args:
        service: The compose service whose container runs the command.
        argv: The command and its arguments inside the container.
        repo: The checkout whose compose project holds the service.
        stdin: A file fed to the command's stdin; empty input when omitted.
        stdout: A file the command's stdout streams into; captured when omitted.
        timeout: Seconds before the command is declared hung and killed.

    Returns:
        The finished process, with stderr (and stdout when not streamed) as bytes.

    Raises:
        DockerError: The command did not finish within ``timeout``.
    """
    cmd = ["docker", "compose", "--project-directory", str(repo)]
    cmd += ["exec", "-T", service, *argv]
    try:
        return subprocess.run(  # noqa: S603 - static, trusted argv; never shell=True
            cmd,
            stdin=subprocess.DEVNULL if stdin is None else stdin,
            stdout=subprocess.PIPE if stdout is None else stdout,
            stderr=subprocess.PIPE,
            cwd=str(repo),
            env=_compose_env(repo),
            timeout=timeout,
            check=False,
        )
    except subprocess.TimeoutExpired as exc:
        raise DockerError(
            f"`{shlex.join(cmd)}` did not finish within {timeout:.0f}s."
        ) from exc


def run_interactive(*args: str, repo: Path | None = None, winpty: bool = True) -> int:
    """Run ``docker compose <args>`` with this terminal handed to the child.

    The child reads this process's stdin and writes its stdout and stderr, so a
    cockpit or a prompt inside a container behaves as it would in a shell. Under
    Git Bash on Windows the command is fronted by ``winpty`` when it is installed.

    Args:
        *args: Arguments for ``docker compose`` (for example ``exec fund fund-tui``).
        repo: A checkout the caller already resolved. It is also passed as
            ``--project-directory``; without it the checkout is located here.
        winpty: ``False`` never fronts the command with ``winpty``, for a caller
            whose streams are piped: winpty needs a real console on both ends.

    Returns:
        The child's exit status, or 130 when the person interrupts with Ctrl-C.

    Raises:
        DockerError: ``repo`` is omitted and no checkout can be located.
    """
    call = _compose_invocation(args, repo=repo, extra_env=None)
    argv = call.argv
    # Git Bash's console is not a real Windows console, so docker cannot allocate a
    # tty through it; winpty bridges the two.
    if winpty and os.environ.get("MSYSTEM") and shutil.which("winpty"):
        argv = ["winpty", *argv]
    # No timeout and no capture: a session lasts as long as the person stays in it,
    # and capturing would take the terminal away from the child.
    try:
        return subprocess.run(  # noqa: S603 - static, trusted argv; never shell=True
            argv, cwd=call.cwd, env=call.env, check=False
        ).returncode
    except KeyboardInterrupt:
        return _SIGINT_STATUS


def check_docker() -> None:
    """Verify the Docker CLI, a reachable daemon, and the compose v2 plugin."""
    if shutil.which("docker") is None:
        raise DockerError(f"Docker CLI not found on PATH. {_install_hint()}")
    if _run(["docker", "info"]).returncode != 0:
        raise DockerError(f"Docker daemon not reachable. {_start_hint()}")
    if _run(["docker", "compose", "version"]).returncode != 0:
        raise DockerError(f"`docker compose` (v2) not available. {_install_hint()}")


# A VM-backed runtime (Colima, Docker Desktop) cold-boots in well under this.
_DAEMON_BOOT_TIMEOUT = 180.0
_DAEMON_POLL_SECONDS = 2.0


def _daemon_reachable() -> bool:
    try:
        return _run(["docker", "info"]).returncode == 0
    except DockerError:
        return False


def _runtime_start_command() -> list[str] | None:
    """Return the argv that boots the runtime the CLI targets, or None.

    The active docker context decides, not whichever runtime happens to be
    installed: booting a different one leaves the CLI pointed at a dead socket.
    """
    context = _run(["docker", "context", "show"]).stdout.strip()
    if context.startswith("colima") and shutil.which("colima"):
        # A non-default Colima profile's context is named `colima-<profile>`.
        profile = context.removeprefix("colima").removeprefix("-") or "default"
        return ["colima", "start", "--profile", profile]
    if context == "orbstack" and shutil.which("orb"):
        return ["orb", "start"]
    if sys.platform == "darwin":
        return ["open", "-a", "Docker"]
    return None


def ensure_docker(*, timeout: float = _DAEMON_BOOT_TIMEOUT) -> None:
    """Verify Docker like `check_docker`, first booting a stopped local runtime.

    When the CLI is installed but its daemon is down, starts the runtime the active
    docker context points at (`colima start`, `orb start`, or Docker Desktop on
    macOS) and waits for the daemon to answer. Docker Engine on Linux needs root to
    start, so there it fails with the same hint as `check_docker`.

    Args:
        timeout: Seconds to wait for a launched daemon to answer `docker info`.

    Raises:
        DockerError: The CLI or compose plugin is missing, no runtime could be
            started, the launch command failed, or the daemon was still unreachable
            after `timeout` seconds.
    """
    if shutil.which("docker") is not None and not _daemon_reachable():
        cmd = _runtime_start_command()
        if cmd is None:
            raise DockerError(f"Docker daemon not reachable. {_start_hint()}")
        launch = " ".join(cmd)
        print(f"Docker daemon not running; starting it with `{launch}`...")
        result = _run(cmd, timeout=_RUNTIME_START_TIMEOUT)
        if result.returncode != 0:
            raise DockerError(f"`{launch}` failed:\n{result.stderr}")
        # `colima start` blocks until the VM is up, but `open -a Docker` returns as
        # soon as the app launches, long before its daemon listens.
        deadline = time.monotonic() + timeout
        while not _daemon_reachable():
            if time.monotonic() >= deadline:
                raise DockerError(
                    f"Docker daemon still unreachable {timeout:.0f}s after "
                    f"`{launch}`. {_start_hint()}"
                )
            time.sleep(_DAEMON_POLL_SECONDS)
    check_docker()


def bring_up_db(*, repo: Path | None = None) -> None:
    """Start the Postgres service and wait for it to become healthy.

    Args:
        repo: The checkout whose compose project to start it in; located when
            omitted.

    Raises:
        DockerError: The service did not come up healthy.
    """
    result = _compose("up", "-d", "--wait", "db", repo=repo, timeout=_UP_TIMEOUT)
    if result.returncode != 0:
        raise DockerError(f"Failed to start the db service:\n{result.stderr}")


def _find_db_package() -> Path | None:
    """Locate ``packages/portopt-db`` — it owns alembic.ini + the migration tree.

    Only the ``setup.*`` front doors export ``OPTIMIZER_REPO``; a direct
    ``portopt setup`` does not, so fall back to walking up from the current dir.
    """
    bases: list[Path] = []
    repo = os.environ.get("OPTIMIZER_REPO")
    if repo:
        bases.append(Path(repo))
    cwd = Path.cwd()
    bases.extend([cwd, *cwd.parents])
    for base in bases:
        candidate = host_database.db_package_dir(base)
        if (candidate / "alembic.ini").is_file():
            return candidate
    return None


def run_alembic_upgrade(db_dir: Path) -> subprocess.CompletedProcess[str]:
    """Run the Alembic upgrade to head on the host against the compose database.

    alembic's ``script_location`` is relative (it must run from the package dir),
    env.py imports ``portopt_db`` and refuses to run without ``DATABASE_URL``, and a
    bare ``alembic`` on PATH may belong to an unrelated environment (or be absent).
    So it runs as ``sys.executable -m alembic`` (the interpreter running
    ``portopt``, which has ``portopt_db`` + alembic) from the package dir. The URL
    travels in the child's environment, never on its command line.

    Args:
        db_dir: The ``packages/portopt-db`` directory holding ``alembic.ini``.

    Returns:
        The finished process; the caller judges its exit code.

    Raises:
        OSError: The interpreter could not be launched.
        DockerError: The upgrade did not finish within the migration timeout.
    """
    # Assigned, not setdefault: an ambient DATABASE_URL (shell, direnv, .env) belongs
    # to some other database and must never receive this DDL.
    env = {**os.environ, "DATABASE_URL": host_database.HOST_DB_URL}
    return _run(
        [sys.executable, "-m", "alembic", "upgrade", "head"],
        cwd=str(db_dir),
        env=env,
        timeout=_MIGRATE_TIMEOUT,
    )


_CONTAINERS_MIGRATE_ON_START = (
    "the containers migrate the database on start only when it is new or already up "
    "to date, unless PORTOPT_AUTO_MIGRATE is true (never one whose tables carry no "
    "Alembic stamp)"
)


def migrate() -> None:
    """Run the Alembic upgrade from packages/portopt-db for setup (migrate-only).

    Best-effort: on any failure (missing dir, alembic not importable, or a non-zero
    exit) warn and continue rather than aborting setup, because the containers run
    the same check and migration on start. A database that holds data and has
    pending revisions is left as it is (:func:`_left_for_portopt_migrate`): some
    revisions delete data, and ``portopt migrate`` backs it up first.
    """
    db_dir = _find_db_package()
    if db_dir is None:
        print(
            "warning: packages/portopt-db/alembic.ini not found; skipping host-side "
            f"migration — {_CONTAINERS_MIGRATE_ON_START}."
        )
        return
    if _left_for_portopt_migrate(db_dir):
        return
    try:
        result = run_alembic_upgrade(db_dir)
    except (OSError, DockerError) as exc:
        print(
            f"warning: could not run host-side migration ({exc}) — "
            f"{_CONTAINERS_MIGRATE_ON_START}."
        )
        return
    if result.returncode != 0:
        detail = (result.stderr or result.stdout or "").strip()
        print(
            "warning: host-side `alembic upgrade head` did not complete — "
            f"{_CONTAINERS_MIGRATE_ON_START}. Detail: {detail}"
        )


def _left_for_portopt_migrate(db_dir: Path) -> bool:
    """Return whether setup must leave the database to ``portopt migrate``, saying why.

    A state that cannot be read is left alone too: the containers check it again
    on start, and setup never migrates what it could not judge.
    """
    try:
        refusal = host_database.pending_refusal(db_dir, environ=os.environ)
    except MigrationStateError as exc:
        print(
            f"warning: could not check the database for pending migrations ({exc}); "
            "skipping host-side migration — the containers check it on start."
        )
        return True
    if refusal is None:
        return False
    print(f"warning: setup left the database as it is.\n{refusal}")
    return True


def running_services(*, repo: Path | None = None) -> set[str]:
    """Return the set of compose services currently running (empty on error).

    Args:
        repo: The checkout whose compose project to query; located when omitted.
    """
    try:
        result = _compose("ps", "--services", "--filter", "status=running", repo=repo)
    except DockerError:
        return set()
    if result.returncode != 0:
        return set()
    return {line.strip() for line in result.stdout.splitlines() if line.strip()}


@dataclass(frozen=True)
class ServiceState:
    """One compose service as ``docker compose ps`` reports it.

    Attributes:
        state: The container state (``running``, ``restarting``, ``exited``,
            ``created``, ...).
        health: The healthcheck verdict (``healthy``, ``unhealthy``, ``starting``),
            empty for a container without a healthcheck.
    """

    state: str
    health: str


def _ps_rows(output: str) -> list[object]:
    """Decode ``compose ps --format json``: one object per line, or one array."""
    text = output.strip()
    if not text:
        return []
    try:
        decoded = json.loads(text)
    except json.JSONDecodeError:
        rows: list[object] = []
        for line in text.splitlines():
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                return []
        return rows
    return decoded if isinstance(decoded, list) else [decoded]


def service_states(*, repo: Path | None = None) -> dict[str, ServiceState]:
    """Return the state and health of every compose container, running or not.

    Args:
        repo: The checkout whose compose project to query; located when omitted.

    Returns:
        Service name to :class:`ServiceState`; services without a container are
        absent, and the mapping is empty when Compose cannot be queried.
    """
    try:
        result = _compose("ps", "--all", "--format", "json", repo=repo)
    except DockerError:
        return {}
    return _parse_service_states(result)


def _parse_service_states(
    result: subprocess.CompletedProcess[str],
) -> dict[str, ServiceState]:
    """Read ``compose ps --format json`` output; ``{}`` for a failed call."""
    if result.returncode != 0:
        return {}
    states: dict[str, ServiceState] = {}
    for row in _ps_rows(result.stdout):
        if not isinstance(row, dict) or not isinstance(row.get("Service"), str):
            continue
        states[row["Service"]] = ServiceState(
            state=str(row.get("State") or ""), health=str(row.get("Health") or "")
        )
    return states


# Prints every non-init process's command line in the fund container. It reads /proc
# through the image's own Python because the slim base image ships no `ps`.
_LIST_CONTAINER_PROCESSES = (
    "import os\n"
    "for pid in os.listdir('/proc'):\n"
    "    if not pid.isdigit() or pid == '1':\n"
    "        continue\n"
    "    try:\n"
    "        with open(f'/proc/{pid}/cmdline', 'rb') as fh:\n"
    "            raw = fh.read()\n"
    "    except OSError:\n"
    "        continue\n"
    "    print(raw.replace(b'\\0', b' ').decode(errors='replace').strip())\n"
)
_FUND_DRIVER_SCRIPTS = frozenset({"fund", "fund-tui"})
_FUND_DRIVER_MODULES = frozenset({"fund", "fund.cli", "fund.tui.app"})


def _is_fund_driver(cmdline: str) -> bool:
    argv = cmdline.split()
    if any(Path(arg).name in _FUND_DRIVER_SCRIPTS for arg in argv[:2]):
        return True
    return any(
        flag == "-m" and module in _FUND_DRIVER_MODULES
        for flag, module in pairwise(argv)
    )


def fund_drivers(*, repo: Path | None = None) -> list[str]:
    """Return the command lines of fund CLI/TUI processes in the fund container.

    ``docker compose exec`` runs them inside the container, so stopping it SIGKILLs
    them once the worker (PID 1) exits: a round driven by ``fund run``,
    ``fund approve`` or ``fund-tui`` dies mid-flight. The worker itself is not
    listed.

    Args:
        repo: The checkout whose compose project to query; located when omitted.

    Returns:
        One command line per running driver; empty when the fund container is not
        running or cannot be inspected.
    """
    try:
        result = _compose(
            "exec", "-T", "fund", "python", "-c", _LIST_CONTAINER_PROCESSES, repo=repo
        )
    except DockerError:
        return []
    if result.returncode != 0:
        return []
    return [line for line in result.stdout.splitlines() if _is_fund_driver(line)]


def docker_available() -> bool:
    """True if Docker + the compose plugin are usable (never raises)."""
    try:
        check_docker()
    except DockerError:
        return False
    return True


# The stack's Dockerfiles use `--mount=type=secret` (BuildKit-only); below the
# Engine floor BuildKit may be off. The Compose floor is a HARD parse floor, not a
# soft `up --wait` degradation: docker-compose.yml uses the long-form `env_file`
# `required:` mapping, which only parses on Compose >= 2.24 (Jan 2024) — older
# Compose fails `docker compose config`/`up` outright.
_ENGINE_MIN = (23, 0)
_COMPOSE_MIN = (2, 24, 0)

# Image each profile builds (db/adminer are pulled, never built), so `build_and_up`
# knows which images a start depends on before deciding to run the slow build.
_PROFILE_IMAGE = {"fund": "fund", "ingestion": "scheduler"}


def _parse_version(text: str) -> tuple[int, ...] | None:
    """Extract the first ``major.minor[.patch]`` triple from version output."""
    match = re.search(r"(\d+)\.(\d+)(?:\.(\d+))?", text)
    if match is None:
        return None
    return tuple(int(part) for part in match.groups() if part is not None)


def _fmt_version(version: tuple[int, ...]) -> str:
    return ".".join(str(part) for part in version)


def _server_version() -> tuple[int, ...] | None:
    """Docker Engine (server) version, or None if the daemon can't report it."""
    try:
        result = _run(["docker", "version", "--format", "{{.Server.Version}}"])
    except DockerError:
        return None
    if result.returncode != 0:
        return None
    return _parse_version(result.stdout)


def _compose_version() -> tuple[int, ...] | None:
    """Docker Compose plugin version, or None if undetectable."""
    try:
        result = _run(["docker", "compose", "version", "--short"])
    except DockerError:
        return None
    if result.returncode != 0:
        return None
    return _parse_version(result.stdout)


def warn_stale_versions() -> list[str]:
    """Return advisory warnings for Docker/Compose below the versions this stack
    needs.

    Never raises, but the two warnings differ in severity. The Engine one is
    advisory: an old builder can't read the secret mount, and ``DOCKER_BUILDKIT=1``
    is the escape hatch that suppresses it (it forces BuildKit on an older Engine
    so the secret-mount builds still work). The Compose one is a HARD blocker:
    docker-compose.yml uses the long-form ``env_file`` ``required:`` mapping, which
    only parses on Compose >= 2.24 — below that ``docker compose config``/``up``
    fails outright and nothing starts, so the warning is a heads-up before that
    hard failure, not a soft ``up --wait`` degradation. An undetectable version
    yields no warning (no false alarms).
    """
    warnings: list[str] = []
    engine = _server_version()
    if (
        engine is not None
        and engine < _ENGINE_MIN
        and os.environ.get("DOCKER_BUILDKIT") != "1"
    ):
        warnings.append(
            f"Docker Engine {_fmt_version(engine)} < {_fmt_version(_ENGINE_MIN)}: "
            "BuildKit may be off, but the Dockerfiles use `--mount=type=secret` "
            "(BuildKit-only). Set DOCKER_BUILDKIT=1 or upgrade Docker."
        )
    compose = _compose_version()
    if compose is not None and compose < _COMPOSE_MIN:
        warnings.append(
            f"Docker Compose {_fmt_version(compose)} < {_fmt_version(_COMPOSE_MIN)}: "
            "docker-compose.yml uses the long-form `env_file` `required:` syntax "
            "(Compose >= 2.24); older Compose can't parse it — upgrade Docker "
            "Compose."
        )
    return warnings


def _image_source_hash(ref: str) -> str | None:
    """Return the source hash a local image was built with.

    Args:
        ref: The image tag.

    Returns:
        ``None`` when the image is absent, ``""`` when it exists without a
        :data:`image_source.SOURCE_HASH_LABEL` stamp (built outside ``portopt``), else
        the stamped hash.
    """
    result = _run(
        ["docker", "image", "inspect", "--format", "{{json .Config.Labels}}", ref]
    )
    if result.returncode != 0:
        return None
    try:
        labels = json.loads(result.stdout)
    except json.JSONDecodeError:
        return ""
    stamp = (
        labels.get(image_source.SOURCE_HASH_LABEL) if isinstance(labels, dict) else None
    )
    return stamp if isinstance(stamp, str) else ""


def stop_services(services: Sequence[str], *, repo: Path | None = None) -> None:
    """Stop the named compose services, leaving the rest of the stack running.

    Unlike ``docker compose down`` (which removes every project container), this
    targets services by name so ``portopt stop`` can halt the fund decision engine
    without taking down the persistent ingestion daemon or the shared db.

    Args:
        services: Compose service names to stop.
        repo: The checkout whose compose project to act on; located when omitted.
    """
    result = _compose("stop", *services, repo=repo, timeout=_STOP_TIMEOUT)
    if result.returncode != 0:
        raise DockerError(f"`docker compose stop` failed:\n{result.stderr}")


def restart_services(services: Sequence[str], *, repo: Path | None = None) -> None:
    """Restart the named compose services so they re-read their mounted secrets.

    Args:
        services: Compose service names to restart.
        repo: The checkout whose compose project to act on; located when omitted.
    """
    result = _compose("restart", *services, repo=repo, timeout=_STOP_TIMEOUT)
    if result.returncode != 0:
        raise DockerError(f"`docker compose restart` failed:\n{result.stderr}")


def build_and_up(
    *,
    profiles: Sequence[str] = ("fund",),
    wait_timeout: int = 300,
    force_build: bool = False,
    repo: Path | None = None,
    extra_env: Mapping[str, str] | None = None,
) -> list[str]:
    """Build each profile's images when absent or stale, then bring the stack up.

    Surfaces (prints and returns) any stale-version warnings, builds with
    ``--pull`` when one of the profiles' images is missing (the slow first run) or
    was built from different sources than the checkout holds now, then
    ``up -d --wait`` so the caller blocks until every service reports healthy. An
    image is compared by the source hash stamped on it at build time, so an upgraded
    checkout never keeps running the code of the previous one against a database the
    new migrations already moved on. Both steps show their progress on stdout while
    they run (:mod:`app.setup.start_progress`).

    Args:
        profiles: The compose profiles to build and start (default ``("fund",)``;
            ``portopt start`` passes ``("fund", "ingestion")`` so the persistent
            data daemon comes up alongside the decision engine).
        wait_timeout: Seconds ``up --wait`` waits for health before failing.
        force_build: Rebuild the images even when they are current, for a change the
            fingerprint cannot see (a base image refresh).
        repo: The checkout whose compose project to build and start; located when
            omitted. ``portopt start`` pins it so compose mounts the ``./secrets`` it
            just rendered, whatever directory the operator ran from.
        extra_env: Variables added to the environment of ``up``, for the
            interpolation in ``docker-compose.yml``; ``portopt start`` passes the
            scheduler's acknowledgement of Yahoo's terms this way.

    Returns:
        The advisory version warnings surfaced (empty when tooling is current).

    Raises:
        DockerError: If the build or the ``up --wait`` command fails (the message
            quotes the last lines of its output) or hangs.
    """
    warnings = warn_stale_versions()
    for warning in warnings:
        print(f"warning: {warning}")

    project = repo if repo is not None else compose_dir()
    profile_args = [arg for profile in profiles for arg in ("--profile", profile)]
    images = [_PROFILE_IMAGE[p] for p in profiles if p in _PROFILE_IMAGE]
    stamps = {image: image_source.source_hash(project, image) for image in images}
    stamp_env = {image_source.IMAGES[image].env: stamps[image] for image in images}
    current = {
        image: _image_source_hash(image_source.IMAGES[image].ref) for image in images
    }
    missing = any(found is None for found in current.values())
    stale = any(current[image] != stamps[image] for image in images)
    if force_build or stale:
        print(_build_reason(missing=missing, stale=stale))
        _build_images(profile_args, repo=repo, stamp_env=stamp_env)
    _start_and_wait(
        profile_args,
        repo=repo,
        env={**(extra_env or {}), **stamp_env},
        wait_timeout=wait_timeout,
    )
    return warnings


def _build_reason(*, missing: bool, stale: bool) -> str:
    if missing:
        return "Building images — slow the first time; later starts reuse them."
    if stale:
        return "Rebuilding images: the checkout changed since they were built."
    return "Rebuilding images as requested."


def _build_images(
    profile_args: Sequence[str], *, repo: Path | None, stamp_env: Mapping[str, str]
) -> None:
    """Build the profiles' images with ``--pull``, showing BuildKit's progress.

    Raises:
        DockerError: The build failed (the message quotes its output's tail) or hung.
    """
    build = _stream_compose(
        *profile_args,
        "--progress",
        "plain",
        "build",
        "--pull",
        repo=repo,
        extra_env=stamp_env,
        timeout=_BUILD_TIMEOUT,
        view=_view_or_none(start_progress.build_view),
    )
    if build.returncode != 0:
        raise DockerError(f"`docker compose build` failed:\n{build.output}")


def _start_and_wait(
    profile_args: Sequence[str],
    *,
    repo: Path | None,
    env: Mapping[str, str],
    wait_timeout: int,
) -> None:
    """``up -d --wait`` the profiles, showing the services' states until healthy.

    Raises:
        DockerError: A service did not turn healthy in time (the message quotes the
            output's tail), or the call hung.
    """
    poll = partial(_poll_service_states, profile_args, repo=repo, extra_env=env)
    up = _stream_compose(
        *profile_args,
        "up",
        "-d",
        "--wait",
        "--wait-timeout",
        str(wait_timeout),
        repo=repo,
        extra_env=env,
        timeout=wait_timeout + _UP_TIMEOUT,
        view=_view_or_none(partial(start_progress.wait_view, poll)),
    )
    if up.returncode != 0:
        raise DockerError(f"`docker compose up --wait` failed:\n{up.output}")


def _poll_service_states(
    profile_args: Sequence[str],
    *,
    repo: Path | None,
    extra_env: Mapping[str, str],
) -> dict[str, ServiceState]:
    """Read the profiles' service states for the progress display.

    It sees the same compose model as the ``up`` it reports on (same profiles, same
    environment) and is read-only. A hung or missing ``docker``, a failed call and
    output it cannot parse all read as ``{}``: a status line is not worth failing a
    start for.
    """
    try:
        result = _compose(
            *profile_args,
            "ps",
            "--all",
            "--format",
            "json",
            repo=repo,
            extra_env=extra_env,
            timeout=_STATUS_POLL_TIMEOUT,
        )
    except (DockerError, OSError):
        return {}
    return _parse_service_states(result)
