"""The streaming runner ``portopt start`` builds and starts the stack through.

``docker_bootstrap._stream`` runs one ``docker compose`` command, hands each line of
its merged output to a view as it arrives, keeps the last lines for the error
message and enforces the same timeout as a captured call. No real Docker runs here:
``subprocess.Popen`` is a scripted fake, and any unfaked call fails the test; two
tests stream a short Python child through a real pipe instead.
"""

from __future__ import annotations

import io
import json
import logging
import os
import re
import subprocess
import sys
import threading
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pytest
from rich.console import Console

from app.setup import ca_bundle, start_progress
from app.setup import docker_bootstrap as db
from tests.unit.setup import _buildkit_sample as sample

# Seconds a scripted child waits for a gate before it gives up; only reached when
# the code under test never opens the gate, so the test fails instead of hanging.
_GATE_SAFETY_SECONDS = 5.0
_KILLED_RETURNCODE = -9
_FAST_TICK_SECONDS = 0.01
_REAL_CHILD_TIMEOUT_SECONDS = 30.0
_HUNG_CHILD_TIMEOUT_SECONDS = 0.5
_HIDE_CURSOR = "\x1b[?25l"
_SHOW_CURSOR = "\x1b[?25h"


@dataclass
class _Script:
    """What one fake ``docker compose`` child prints and how it ends.

    Attributes:
        lines: The merged output, newline included.
        returncode: The exit code once the output ends.
        hang: Keep running, output open, until killed.
        gate: Hold the output open after ``lines`` until this event is set.
    """

    lines: Sequence[str] = ()
    returncode: int = 0
    hang: bool = False
    gate: threading.Event | None = None


class _Output:
    def __init__(self, child: _Child) -> None:
        self._child = child
        self.closed = False

    def __iter__(self):
        yield from self._child.script.lines
        if self._child.script.gate is not None:
            self._child.script.gate.wait(_GATE_SAFETY_SECONDS)
        if self._child.script.hang:
            self._child.exited.wait()

    def close(self) -> None:
        """Record that the runner closed the pipe."""
        self.closed = True


class _Child:
    """A fake ``subprocess.Popen`` instance driven by a :class:`_Script`."""

    def __init__(self, cmd: list[str], kwargs: dict[str, Any], script: _Script) -> None:
        self.cmd = cmd
        self.kwargs = kwargs
        self.script = script
        self.killed = False
        self.waited = False
        self.exited = threading.Event()
        self.stdout = _Output(self)

    def kill(self) -> None:
        """End the child at once, as SIGKILL would."""
        self.killed = True
        self.exited.set()

    def wait(self, timeout: float | None = None) -> int:
        """Return the exit code, or raise like Popen when a hung child outlasts it."""
        self.waited = True
        if self.script.hang and not self.exited.wait(timeout):
            raise subprocess.TimeoutExpired(self.cmd, timeout or 0.0)
        return _KILLED_RETURNCODE if self.killed else self.script.returncode


@dataclass
class _FakeDocker:
    """Stands in for ``subprocess.Popen``; each call starts the next scripted child."""

    scripts: list[_Script]
    children: list[_Child] = field(default_factory=list)

    def __call__(self, cmd: list[str], **kwargs: Any) -> _Child:
        child = _Child(cmd, kwargs, self.scripts.pop(0))
        self.children.append(child)
        return child


class _RecordingView:
    """A view that records every hook call, optionally failing in one of them."""

    def __init__(
        self,
        *,
        raise_in: str | None = None,
        error: BaseException | None = None,
        open_after_ticks: tuple[int, threading.Event] | None = None,
    ) -> None:
        self.events: list[tuple[object, ...]] = []
        self.ticks = 0
        self._raise_in = raise_in
        self._error = error or RuntimeError("the terminal went away")
        self._open_after_ticks = open_after_ticks

    def _maybe_fail(self, hook: str) -> None:
        if hook == self._raise_in:
            raise self._error

    def start(self) -> None:
        """Record the start."""
        self.events.append(("start",))
        self._maybe_fail("start")

    def line(self, text: str) -> None:
        """Record one output line."""
        self.events.append(("line", text))
        self._maybe_fail("line")

    def tick(self) -> None:
        """Count the tick and open the gate once enough have passed."""
        self.ticks += 1
        if self._open_after_ticks is not None:
            needed, gate = self._open_after_ticks
            if self.ticks >= needed:
                gate.set()
        self._maybe_fail("tick")

    def stop(self, returncode: int | None) -> None:
        """Record the stop and the exit code it reported."""
        self.events.append(("stop", returncode))
        self._maybe_fail("stop")

    @property
    def lines(self) -> list[str]:
        return [str(event[1]) for event in self.events if event[0] == "line"]


# The variables rich reads to decide whether a stream is a terminal; a developer's
# shell or a CI runner may set any of them.
_TERMINAL_VARIABLES = ("FORCE_COLOR", "NO_COLOR", "TTY_COMPATIBLE", "TTY_INTERACTIVE")


@pytest.fixture(autouse=True)
def _hermetic_terminal(monkeypatch: pytest.MonkeyPatch) -> None:
    """Give every test the same terminal settings, whatever the shell or CI sets."""
    for name in _TERMINAL_VARIABLES:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("TERM", "xterm-256color")
    monkeypatch.setenv("COLUMNS", "200")


_REAL_SPAWN = db._spawn
_REAL_POPEN = subprocess.Popen


class _Screen(io.StringIO):
    """A terminal the test can read back: ``isatty`` says yes."""

    def isatty(self) -> bool:
        """Claim to be a terminal."""
        return True


class _ClosedPipe(io.StringIO):
    """A stdout whose reader went away (``portopt start | head``)."""

    def __init__(self, *, tty: bool = False) -> None:
        super().__init__()
        self._tty = tty

    def isatty(self) -> bool:
        """Answer as the terminal or the pipe this stands in for."""
        return self._tty

    def write(self, text: str) -> int:
        """Fail like a pipe whose reader exited."""
        raise BrokenPipeError(32, "Broken pipe")


@pytest.fixture(autouse=True)
def _no_real_docker(monkeypatch: pytest.MonkeyPatch) -> None:
    """Run the real runner, but fail any test here that would start a real process.

    The unit conftest refuses ``_spawn`` for every test; these tests exercise it
    over a fake ``subprocess.Popen`` instead.
    """

    def _refuse(*args: object, **kwargs: object) -> None:
        raise AssertionError("a test reached a real subprocess; install a fake")

    monkeypatch.setattr(db, "_spawn", _REAL_SPAWN)
    monkeypatch.setattr(db.subprocess, "Popen", _refuse)
    monkeypatch.setattr(db.subprocess, "run", _refuse)


def _install(monkeypatch: pytest.MonkeyPatch, *scripts: _Script) -> _FakeDocker:
    fake = _FakeDocker(list(scripts))
    monkeypatch.setattr(db.subprocess, "Popen", fake)
    return fake


def _stream(view: _RecordingView, *, timeout: float = 5.0) -> db.StreamResult:
    return db._stream(
        ["docker", "compose", "build"],
        cwd="/checkout",
        env=None,
        timeout=timeout,
        view=view,
        tick_seconds=_FAST_TICK_SECONDS,
    )


@pytest.mark.criterion("REQ-ING-034")
def test_feeds_every_line_in_order_and_returns_the_exit_code(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Validates ``docker_bootstrap._stream``: lines, exit code and view lifecycle."""
    fake = _install(monkeypatch, _Script(lines=["#1 one\n", "#1 DONE\n"], returncode=3))
    view = _RecordingView()

    result = _stream(view)

    assert result.returncode == 3
    assert view.lines == ["#1 one\n", "#1 DONE\n"]
    assert view.events[0] == ("start",)
    assert view.events[-1] == ("stop", 3)
    assert result.tail == ("#1 one", "#1 DONE")
    child = fake.children[0]
    assert child.kwargs["stdout"] is subprocess.PIPE
    assert child.kwargs["stderr"] is subprocess.STDOUT
    assert child.kwargs["text"] is True
    assert child.kwargs["bufsize"] == 1
    assert child.kwargs["cwd"] == "/checkout"
    assert "shell" not in child.kwargs
    assert child.stdout.closed


@pytest.mark.criterion("REQ-ING-034")
def test_keeps_only_the_tail_of_the_output(monkeypatch: pytest.MonkeyPatch) -> None:
    """Validates ``docker_bootstrap._stream``: the tail is bounded to the last lines."""
    _install(monkeypatch, _Script(lines=[f"line {n}\n" for n in range(100)]))
    view = _RecordingView()

    result = _stream(view)

    assert len(view.lines) == 100
    assert result.tail == tuple(f"line {n}" for n in range(100 - db._TAIL_LINES, 100))
    assert result.output.splitlines() == list(result.tail)


@pytest.mark.criterion("REQ-ING-034")
def test_a_hung_command_is_killed_and_reported_like_a_captured_one(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Validates ``docker_bootstrap._stream``: the timeout kills the child."""
    fake = _install(monkeypatch, _Script(lines=["#1 [a 1/2] RUN x\n"], hang=True))
    view = _RecordingView()

    with pytest.raises(db.DockerError, match=r"`docker compose build` did not finish"):
        _stream(view, timeout=0.2)

    assert fake.children[0].killed
    assert view.events[-1] == ("stop", None)


@pytest.mark.criterion("REQ-ING-034")
def test_ctrl_c_kills_the_child_and_propagates(monkeypatch: pytest.MonkeyPatch) -> None:
    """Validates ``docker_bootstrap._stream`` on a ``KeyboardInterrupt``."""
    fake = _install(monkeypatch, _Script(lines=["#1 [a 1/2] RUN x\n"], hang=True))
    view = _RecordingView(raise_in="line", error=KeyboardInterrupt())

    with pytest.raises(KeyboardInterrupt):
        _stream(view)

    assert fake.children[0].killed
    assert view.events[-1] == ("stop", None)


@pytest.mark.criterion("REQ-ING-034")
@pytest.mark.parametrize("hook", ["start", "line", "tick", "stop"])
def test_a_broken_view_never_aborts_the_command(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture, hook: str
) -> None:
    """Validates ``docker_bootstrap._stream``: display errors are logged at DEBUG."""
    gate = threading.Event()
    _install(monkeypatch, _Script(lines=["#1 [a 1/1] RUN x\n", "#1 DONE\n"], gate=gate))
    view = _RecordingView(raise_in=hook, open_after_ticks=(1, gate))
    caplog.set_level(logging.DEBUG, logger=db.__name__)

    result = _stream(view)

    assert result.returncode == 0
    assert result.tail == ("#1 [a 1/1] RUN x", "#1 DONE")
    failures = [r for r in caplog.records if r.name == db.__name__]
    assert failures
    assert {r.levelno for r in failures} == {logging.DEBUG}
    assert all(r.exc_info for r in failures)


@pytest.mark.criterion("REQ-ING-034")
def test_ticks_the_view_while_the_command_is_quiet(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Validates ``docker_bootstrap._stream``: ``tick`` runs between output lines."""
    gate = threading.Event()
    _install(monkeypatch, _Script(lines=["waiting\n"], gate=gate))
    view = _RecordingView(open_after_ticks=(3, gate))

    result = _stream(view)

    assert result.returncode == 0
    assert view.ticks >= 3


@pytest.mark.criterion("REQ-ING-034")
def test_a_command_that_cannot_start_raises_before_the_view_starts(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Validates ``docker_bootstrap._stream`` when the docker CLI is missing."""

    def _missing(*args: object, **kwargs: object) -> None:
        raise FileNotFoundError("docker")

    monkeypatch.setattr(db.subprocess, "Popen", _missing)
    view = _RecordingView()

    with pytest.raises(FileNotFoundError):
        _stream(view)

    assert view.events == []


class _CapturedRun:
    """Stands in for ``subprocess.run`` and records what ``_compose`` handed it."""

    def __init__(self) -> None:
        self.calls: list[tuple[list[str], dict[str, Any]]] = []

    def __call__(self, cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess:
        self.calls.append((cmd, kwargs))
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")


_RUNNER_UID = 1001
_RUNNER_GID = 118
# The hosts `docker_bootstrap.fund_user_env` tells apart: one that adds the fund's
# user ids to the compose environment (a Linux user other than root or 1000, as on
# a CI runner) and one that adds nothing.
_HOSTS = {"linux-user": ("linux", _RUNNER_UID), "macos": ("darwin", 501)}


def _pin_host(monkeypatch: pytest.MonkeyPatch, host: str) -> None:
    platform, uid = _HOSTS[host]
    monkeypatch.setattr(db.sys, "platform", platform)
    monkeypatch.setattr(db.os, "getuid", lambda: uid, raising=False)
    monkeypatch.setattr(db.os, "getgid", lambda: _RUNNER_GID, raising=False)
    monkeypatch.delenv("PORTOPT_FUND_UID", raising=False)
    monkeypatch.delenv("CA_BUNDLE_FILE", raising=False)


@pytest.mark.criterion("REQ-ING-034")
@pytest.mark.parametrize("host", list(_HOSTS))
@pytest.mark.parametrize(
    ("extra_env", "corporate_bundle"),
    [(None, False), ({"PORTOPT_FUND_SOURCE_HASH": "abc"}, True)],
)
def test_streamed_compose_runs_exactly_what_compose_would_run(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    extra_env: dict[str, str] | None,
    corporate_bundle: bool,
    host: str,
) -> None:
    """Validates ``docker_bootstrap._stream_compose`` against ``_compose``."""
    _pin_host(monkeypatch, host)
    if corporate_bundle:
        bundle = tmp_path / ca_bundle.DEFAULT_BUNDLE_PATH
        bundle.parent.mkdir()
        bundle.write_text("CORP BUNDLE", encoding="utf-8")
    captured = _CapturedRun()
    monkeypatch.setattr(db.subprocess, "run", captured)
    db._compose("--profile", "fund", "build", repo=tmp_path, extra_env=extra_env)
    fake = _install(monkeypatch, _Script())

    db._stream_compose(
        "--profile",
        "fund",
        "build",
        repo=tmp_path,
        extra_env=extra_env,
        timeout=5.0,
        view=_RecordingView(),
    )

    (compose_cmd, compose_kwargs) = captured.calls[0]
    child = fake.children[0]
    assert child.cmd == compose_cmd
    assert child.kwargs["cwd"] == compose_kwargs["cwd"]
    expected = _expected_changes(host, extra_env, corporate_bundle, tmp_path)
    assert _env_changes(child.kwargs["env"]) == expected
    assert _env_changes(compose_kwargs["env"]) == expected


def _expected_changes(
    host: str,
    extra_env: dict[str, str] | None,
    corporate_bundle: bool,
    checkout: Path,
) -> dict[str, str] | None:
    """What the compose layer should add to this process's environment."""
    changes: dict[str, str] = dict(extra_env or {})
    if corporate_bundle:
        changes["CA_BUNDLE_FILE"] = str(checkout / ca_bundle.DEFAULT_BUNDLE_PATH)
    if host == "linux-user":
        changes["PORTOPT_FUND_UID"] = str(_RUNNER_UID)
        changes["PORTOPT_FUND_GID"] = str(_RUNNER_GID)
    return changes or None


def _env_changes(env: dict[str, str] | None) -> dict[str, str] | None:
    """Return what ``env`` adds to or changes in ``os.environ``; ``None`` inherits it.

    Comparing only the changes keeps a failure from printing the whole process
    environment, and with it whatever credentials the shell or the CI runner holds.
    """
    if env is None:
        return None
    dropped = sorted(set(os.environ) - set(env))
    assert dropped == [], "the compose environment dropped inherited variables"
    return {key: value for key, value in env.items() if os.environ.get(key) != value}


_NEW_HASH = "checkout-hash"
_ACK_ENV = {"YAHOO_TERMS_ACKNOWLEDGED": "true"}
_DURATION = r"\d+(m\d\ds)?s?"


def _ps_json(**health_by_service: str) -> str:
    rows = [
        {"Service": name, "State": "running", "Health": health}
        for name, health in health_by_service.items()
    ]
    return "\n".join(json.dumps(row) for row in rows) + "\n"


class _Ps:
    """Stands in for ``subprocess.run`` behind the status poll's ``compose ps``."""

    def __init__(
        self,
        stdout: str = "",
        *,
        returncode: int = 0,
        error: BaseException | None = None,
        polled: threading.Event | None = None,
    ) -> None:
        self.calls: list[tuple[list[str], dict[str, Any]]] = []
        self._stdout = stdout
        self._returncode = returncode
        self._error = error
        self._polled = polled

    def __call__(self, cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess:
        self.calls.append((cmd, kwargs))
        if self._polled is not None:
            self._polled.set()
        if self._error is not None:
            raise self._error
        return subprocess.CompletedProcess(
            cmd, self._returncode, stdout=self._stdout, stderr=""
        )


@pytest.fixture
def checkout(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A checkout whose images are stale, and fast ticks."""
    monkeypatch.setattr(db, "compose_dir", lambda: tmp_path)
    monkeypatch.setattr(db, "warn_stale_versions", list)
    monkeypatch.setattr(db.image_source, "source_hash", lambda repo, image: _NEW_HASH)
    monkeypatch.setattr(db, "_image_source_hash", lambda ref: "built-from-older-code")
    monkeypatch.setattr(db, "_TICK_SECONDS", _FAST_TICK_SECONDS)
    return tmp_path


def _start_stale_stack(monkeypatch: pytest.MonkeyPatch) -> tuple[_FakeDocker, _Ps]:
    """Start over a stale image: a streamed build, then ``up`` until one status poll."""
    polled = threading.Event()
    fake = _install(
        monkeypatch,
        _Script(lines=sample.SUCCESS_LINES),
        _Script(lines=[" Container optimizer_db  Healthy\n"], gate=polled),
    )
    ps = _Ps(_ps_json(db="healthy", scheduler="starting"), polled=polled)
    monkeypatch.setattr(db.subprocess, "run", ps)

    assert db.build_and_up(profiles=("ingestion",), extra_env=_ACK_ENV) == []
    return fake, ps


@pytest.mark.criterion("REQ-ING-034")
def test_a_stale_image_streams_the_build_then_shows_the_services_until_healthy(
    checkout: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Validates ``docker_bootstrap.build_and_up`` end to end: what it prints."""
    _start_stale_stack(monkeypatch)

    out = capsys.readouterr().out.splitlines()
    steps = len(sample.STARTED_LABELS) - 1
    assert out[0] == "Rebuilding images: the checkout changed since they were built."
    assert out[1 : 1 + steps] == sample.STARTED_LABELS[:-1]
    assert re.fullmatch(f"Build finished in {_DURATION}", out[1 + steps])
    assert out[2 + steps : -1] == [
        "Starting the services and waiting until they report healthy...",
        "  db healthy, scheduler starting",
    ]
    assert re.fullmatch(f"Services up in {_DURATION}", out[-1])


@pytest.mark.criterion("REQ-ING-034")
def test_the_build_up_and_status_poll_run_the_expected_commands(
    checkout: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Validates ``docker_bootstrap.build_and_up`` end to end: what it runs."""
    fake, ps = _start_stale_stack(monkeypatch)

    build, up = fake.children
    assert build.cmd[-4:] == ["--progress", "plain", "build", "--pull"]
    assert up.cmd[up.cmd.index("up") :] == [
        "up",
        "-d",
        "--wait",
        "--wait-timeout",
        "300",
    ]
    up_changes = _env_changes(up.kwargs["env"])
    assert up_changes is not None
    assert up_changes["PORTOPT_SCHEDULER_SOURCE_HASH"] == _NEW_HASH
    ps_cmd, ps_kwargs = ps.calls[0]
    assert ps_cmd[ps_cmd.index("ps") :] == ["ps", "--all", "--format", "json"]
    assert ps_cmd[ps_cmd.index("--profile") + 1] == "ingestion"
    assert _env_changes(ps_kwargs["env"]) == up_changes
    assert ps_kwargs["timeout"] < db._QUICK_TIMEOUT


@pytest.mark.criterion("REQ-ING-034")
def test_a_failed_build_raises_with_the_tail_of_its_output(
    checkout: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Validates ``docker_bootstrap.build_and_up``: a failed build quotes its tail."""
    fake = _install(monkeypatch, _Script(lines=sample.LINES, returncode=1))
    monkeypatch.setattr(db.subprocess, "run", _Ps())

    with pytest.raises(db.DockerError) as caught:
        db.build_and_up(profiles=("fund", "ingestion"))

    message = str(caught.value).splitlines()
    assert message[0] == "`docker compose build` failed:"
    assert message[1:] == [
        line.rstrip("\n") for line in sample.LINES[-db._TAIL_LINES :]
    ]
    assert any(line.startswith("#12 ERROR: process") for line in message)
    assert len(fake.children) == 1
    assert re.search(f"^Build failed after {_DURATION}$", capsys.readouterr().out, re.M)


@pytest.mark.criterion("REQ-ING-034")
def test_a_failed_start_raises_with_the_tail_of_its_output(
    checkout: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Validates ``docker_bootstrap.build_and_up``: a failed ``up`` quotes its tail."""
    monkeypatch.setattr(db, "_image_source_hash", lambda ref: _NEW_HASH)
    unhealthy = "dependency failed to start: container optimizer_scheduler is unhealthy"
    fake = _install(
        monkeypatch,
        _Script(
            lines=[" Container optimizer_db  Healthy\n", f"{unhealthy}\n"], returncode=1
        ),
    )
    monkeypatch.setattr(db.subprocess, "run", _Ps())

    with pytest.raises(db.DockerError) as caught:
        db.build_and_up(profiles=("ingestion",))

    assert str(caught.value) == (
        "`docker compose up --wait` failed:\n"
        f" Container optimizer_db  Healthy\n{unhealthy}"
    )
    assert len(fake.children) == 1
    out = capsys.readouterr().out
    assert "Building" not in out and "Rebuilding" not in out
    assert re.search(f"^Services not up after {_DURATION}$", out, re.M)


@pytest.mark.criterion("REQ-ING-034")
@pytest.mark.parametrize(
    "ps",
    [
        pytest.param({"error": subprocess.TimeoutExpired("docker", 10)}, id="hung"),
        pytest.param({"error": FileNotFoundError("docker")}, id="vanished"),
        pytest.param({"returncode": 1}, id="failed"),
        pytest.param({"stdout": "not json\n"}, id="garbled"),
    ],
)
def test_a_failing_status_poll_never_fails_the_start(
    checkout: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    ps: dict[str, Any],
) -> None:
    """Validates ``docker_bootstrap.build_and_up`` when ``compose ps`` misbehaves."""
    monkeypatch.setattr(db, "_image_source_hash", lambda ref: _NEW_HASH)
    polled = threading.Event()
    _install(monkeypatch, _Script(lines=["ok\n"], gate=polled))
    monkeypatch.setattr(db.subprocess, "run", _Ps(polled=polled, **ps))

    assert db.build_and_up(profiles=("ingestion",)) == []

    out = capsys.readouterr().out.splitlines()
    assert out[0] == "Starting the services and waiting until they report healthy..."
    assert re.fullmatch(f"Services up in {_DURATION}", out[1])
    assert len(out) == 2


@pytest.mark.criterion("REQ-ING-034")
def test_a_display_that_cannot_be_built_never_fails_the_start(
    checkout: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Validates ``docker_bootstrap.build_and_up`` when no view can be created."""

    def _no_terminal(*args: object, **kwargs: object) -> None:
        raise OSError("the terminal is gone")

    monkeypatch.setattr(db.start_progress, "build_view", _no_terminal)
    monkeypatch.setattr(db.start_progress, "wait_view", _no_terminal)
    fake = _install(monkeypatch, _Script(lines=sample.SUCCESS_LINES), _Script())
    monkeypatch.setattr(db.subprocess, "run", _Ps())

    assert db.build_and_up(profiles=("ingestion",)) == []

    assert len(fake.children) == 2
    assert capsys.readouterr().out.splitlines() == [
        "Rebuilding images: the checkout changed since they were built."
    ]


@pytest.mark.criterion("REQ-ING-034")
@pytest.mark.parametrize("hook", ["start", "line", "tick", "stop"])
def test_a_view_that_exits_never_aborts_the_command(
    monkeypatch: pytest.MonkeyPatch, hook: str
) -> None:
    """Validates ``docker_bootstrap._stream`` when a view hook raises ``SystemExit``.

    rich answers a write to a closed stdout with ``SystemExit``; the command it
    displays must still finish and hand back its result.
    """
    gate = threading.Event()
    fake = _install(monkeypatch, _Script(lines=["#1 [a 1/1] RUN x\n"], gate=gate))
    view = _RecordingView(
        raise_in=hook, error=SystemExit(1), open_after_ticks=(1, gate)
    )

    result = _stream(view)

    assert result == db.StreamResult(0, ("#1 [a 1/1] RUN x",))
    child = fake.children[0]
    assert not child.killed
    assert child.waited
    assert view.events[-1] == ("stop", 0)


@pytest.mark.criterion("REQ-ING-034")
def test_ctrl_c_in_the_view_start_still_reaps_the_child_and_stops_the_view(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Validates ``docker_bootstrap._stream`` on a ``KeyboardInterrupt`` in ``start``."""
    fake = _install(monkeypatch, _Script(lines=["#1 [a 1/2] RUN x\n"], hang=True))
    view = _RecordingView(raise_in="start", error=KeyboardInterrupt())

    with pytest.raises(KeyboardInterrupt):
        _stream(view)

    child = fake.children[0]
    assert child.killed
    assert child.waited
    assert view.events == [("start",), ("stop", None)]


class _InterruptedLiveBuildView(start_progress.LiveBuildView):
    """A live bar whose start is cut short by a Ctrl-C after the cursor was hidden."""

    def start(self) -> None:
        """Start the bar, then take the Ctrl-C."""
        super().start()
        raise KeyboardInterrupt


@pytest.mark.criterion("REQ-ING-034")
def test_ctrl_c_while_the_live_bar_starts_restores_the_cursor(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Validates ``docker_bootstrap._stream`` with a live view interrupted in ``start``."""
    fake = _install(monkeypatch, _Script(lines=["#1 [a 1/2] RUN x\n"], hang=True))
    screen = _Screen()
    view = _InterruptedLiveBuildView(Console(file=screen, width=80))

    with pytest.raises(KeyboardInterrupt):
        _stream(view)

    assert fake.children[0].killed
    output = screen.getvalue()
    assert output.rindex(_SHOW_CURSOR) > output.index(_HIDE_CURSOR)


def _real_stream(
    code: str, cwd: Path, view: _RecordingView, *, timeout: float
) -> db.StreamResult:
    return db._stream(
        # Isolated: no PYTHON* variable or user site of the host changes the child.
        [sys.executable, "-I", "-c", code],
        cwd=str(cwd),
        env=None,
        timeout=timeout,
        view=view,
        tick_seconds=_FAST_TICK_SECONDS,
    )


@pytest.mark.criterion("REQ-ING-034")
def test_a_real_child_streams_its_merged_output_through_the_pipe(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Validates ``docker_bootstrap._stream`` over a real pipe and reader thread."""
    monkeypatch.setattr(db.subprocess, "Popen", _REAL_POPEN)
    view = _RecordingView()

    result = _real_stream(
        "import sys\n"
        "print('to stdout', flush=True)\n"
        "print('to stderr', file=sys.stderr, flush=True)\n"
        "sys.exit(3)\n",
        tmp_path,
        view,
        timeout=_REAL_CHILD_TIMEOUT_SECONDS,
    )

    assert result == db.StreamResult(3, ("to stdout", "to stderr"))
    assert view.lines == ["to stdout\n", "to stderr\n"]
    assert view.events[-1] == ("stop", 3)


@pytest.mark.criterion("REQ-ING-034")
def test_a_real_child_that_hangs_is_killed_on_the_timeout(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Validates ``docker_bootstrap._stream``: the timeout kills a real process."""
    spawned: list[subprocess.Popen[str]] = []

    def _recording_popen(*args: Any, **kwargs: Any) -> subprocess.Popen[str]:
        child = _REAL_POPEN(*args, **kwargs)
        spawned.append(child)
        return child

    monkeypatch.setattr(db.subprocess, "Popen", _recording_popen)
    view = _RecordingView()

    with pytest.raises(db.DockerError, match="did not finish within"):
        _real_stream(
            "import time\nprint('up', flush=True)\ntime.sleep(60)\n",
            tmp_path,
            view,
            timeout=_HUNG_CHILD_TIMEOUT_SECONDS,
        )

    assert spawned[0].poll() is not None
    assert view.events[-1] == ("stop", None)


@pytest.mark.criterion("REQ-ING-034")
def test_the_status_poll_reads_a_docker_it_cannot_launch_as_no_states(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Validates ``docker_bootstrap._poll_service_states`` on an ``OSError``."""

    def _vanished(*args: object, **kwargs: object) -> None:
        raise FileNotFoundError("docker")

    monkeypatch.setattr(db.subprocess, "run", _vanished)

    states = db._poll_service_states(
        ["--profile", "ingestion"], repo=tmp_path, extra_env={}
    )

    assert states == {}


@pytest.mark.criterion("REQ-ING-034")
@pytest.mark.parametrize("tty", [False, True], ids=["pipe", "terminal"])
def test_a_closed_stdout_never_aborts_the_build_or_the_start(
    checkout: Path, monkeypatch: pytest.MonkeyPatch, tty: bool
) -> None:
    """Validates ``docker_bootstrap.build_and_up`` when stdout's reader went away."""
    closed = start_progress.ProgressConsole(file=_ClosedPipe(tty=tty), width=80)
    build_view, wait_view = start_progress.build_view, start_progress.wait_view
    monkeypatch.setattr(db.start_progress, "build_view", lambda: build_view(closed))
    monkeypatch.setattr(
        db.start_progress, "wait_view", lambda poll: wait_view(poll, closed)
    )
    polled = threading.Event()
    fake = _install(
        monkeypatch,
        _Script(lines=sample.SUCCESS_LINES),
        _Script(lines=["ok\n"], gate=polled),
    )
    monkeypatch.setattr(
        db.subprocess, "run", _Ps(_ps_json(db="healthy"), polled=polled)
    )

    assert db.build_and_up(profiles=("ingestion",)) == []

    assert [child.killed for child in fake.children] == [False, False]
    assert closed.quiet
