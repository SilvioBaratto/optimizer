"""The progress views ``portopt start`` shows while it builds and starts the stack.

On a terminal a rich progress line redraws in place; anywhere else (a pipe, a CI
log, ``TERM=dumb``, ``NO_COLOR``) each build step gets one plain line when it starts
and the wait gets one line per change of the services' states, without escape
codes. Every view ends with one line saying how long it took, and none of them lets
a closed stdout (``portopt start | head``) end the command.
"""

from __future__ import annotations

import io
import re
import sys
from collections.abc import Callable

import pytest
from rich.console import Console

from app.setup import start_progress
from app.setup.build_progress import shorten
from app.setup.docker_bootstrap import ServiceState, StreamView
from tests.unit.setup import _buildkit_sample as sample

_WIDE = 200
_NARROW = 60
# Elapsed seconds the fake clock reports when a view stops: 4m12s.
_TOOK = 252.0
_CSI = re.compile(r"\x1b\[[0-?]*[ -/]*[@-~]")


class _Clock:
    """A clock the test moves by hand."""

    def __init__(self) -> None:
        self.now = 0.0

    def __call__(self) -> float:
        return self.now


def _plain_console(width: int = _WIDE) -> Console:
    return Console(file=io.StringIO(), width=width)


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


def _terminal_console(width: int = _WIDE) -> Console:
    return Console(file=_Screen(), width=width, force_terminal=True)


def _text(console: Console) -> str:
    file = console.file
    assert isinstance(file, io.StringIO)
    return file.getvalue()


def _visible_lines(console: Console) -> list[str]:
    """The output as a terminal would show its lines, escape sequences removed."""
    return [line.split("\r")[-1] for line in _CSI.sub("", _text(console)).split("\n")]


@pytest.fixture(autouse=True)
def _no_inherited_terminal_settings(monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep a developer's FORCE_COLOR, NO_COLOR or TERM from choosing the mode."""
    for name in ("FORCE_COLOR", "NO_COLOR", "TTY_COMPATIBLE", "TTY_INTERACTIVE"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("TERM", "xterm-256color")


@pytest.mark.criterion("REQ-ING-034")
def test_plain_build_view_prints_one_line_per_step_then_the_total_time() -> None:
    """Validates ``start_progress.PlainBuildView`` over a successful build."""
    clock = _Clock()
    console = _plain_console()
    view = start_progress.PlainBuildView(console, clock=clock)

    view.start()
    for line in sample.SUCCESS_LINES:
        view.line(line)
        view.tick()
    clock.now = _TOOK
    view.stop(0)

    assert _text(console).splitlines() == [
        *sample.STARTED_LABELS[:-1],
        "Build finished in 4m12s",
    ]


@pytest.mark.criterion("REQ-ING-034")
def test_plain_build_view_reports_a_failed_build_without_escape_codes() -> None:
    """Validates ``start_progress.PlainBuildView``: truncation, no control chars."""
    clock = _Clock()
    console = _plain_console(_NARROW)
    view = start_progress.PlainBuildView(console, clock=clock)

    view.start()
    for line in sample.LINES:
        view.line(line)
    clock.now = _TOOK
    view.stop(1)

    text = _text(console)
    assert text.splitlines() == [
        *(shorten(label, _NARROW) for label in sample.STARTED_LABELS),
        "Build failed after 4m12s",
    ]
    assert all(char == "\n" or char.isprintable() for char in text)


@pytest.mark.criterion("REQ-ING-034")
def test_plain_build_view_says_when_the_build_was_stopped() -> None:
    """Validates ``start_progress.PlainBuildView`` on a killed build."""
    console = _plain_console()
    view = start_progress.PlainBuildView(console, clock=_Clock())

    view.stop(None)

    assert _text(console) == "Build stopped after 0s\n"


@pytest.mark.criterion("REQ-ING-034")
def test_live_build_view_shows_the_bar_steps_current_step_and_elapsed_time() -> None:
    """Validates ``start_progress.LiveBuildView`` on a terminal console."""
    clock = _Clock()
    console = _terminal_console()
    view = start_progress.LiveBuildView(console, clock=clock)

    view.start()
    for line in sample.SUCCESS_LINES:
        view.line(line)
    clock.now = _TOOK
    view.stop(0)

    lines = _visible_lines(console)
    final_bar = next(line for line in reversed(lines) if "steps" in line)
    assert f"{sample.TOTAL_STEPS}/{sample.TOTAL_STEPS} steps" in final_bar
    assert "0:04:12" in final_bar
    assert "[fund builder 4/10] COPY fund/src ./src" in final_bar
    assert "━" in final_bar
    assert lines[-2:] == ["Build finished in 4m12s", ""]


@pytest.mark.criterion("REQ-ING-034")
def test_live_build_view_cuts_the_step_to_the_terminal_width() -> None:
    """Validates ``start_progress.LiveBuildView`` on a narrow terminal."""
    console = _terminal_console(_NARROW)
    view = start_progress.LiveBuildView(console, clock=_Clock())

    view.start()
    for line in sample.LINES:
        view.line(line)
    view.stop(1)

    lines = _visible_lines(console)
    assert any("steps" in line for line in lines)
    assert all(len(line) <= _NARROW for line in lines)


@pytest.mark.criterion("REQ-ING-034")
def test_describe_services_lists_health_or_state_in_start_order() -> None:
    """Validates ``start_progress.describe_services`` on a ``ps`` snapshot."""
    states = {
        "fund": ServiceState("running", "starting"),
        "zeta": ServiceState("created", ""),
        "scheduler": ServiceState("running", "starting"),
        "db": ServiceState("running", "healthy"),
        "adminer": ServiceState("running", ""),
        "old": ServiceState("exited", ""),
        "odd": ServiceState("", ""),
    }

    assert start_progress.describe_services(states) == (
        "db healthy, adminer running, scheduler starting, fund starting, "
        "odd unknown, old exited, zeta created"
    )
    assert start_progress.describe_services({}) == ""


@pytest.mark.criterion("REQ-ING-034")
def test_plain_wait_view_prints_each_change_of_the_services_states() -> None:
    """Validates ``start_progress.PlainWaitView`` over a sequence of ``ps`` polls."""
    polls = iter(
        [
            {},
            {"db": ServiceState("running", "healthy")},
            {"db": ServiceState("running", "healthy")},
            {
                "db": ServiceState("running", "healthy"),
                "scheduler": ServiceState("running", "starting"),
            },
        ]
    )
    clock = _Clock()
    console = _plain_console()
    view = start_progress.PlainWaitView(console, lambda: next(polls), clock=clock)

    view.start()
    for _ in range(4):
        view.tick()
    view.line(" Container optimizer_db  Healthy\n")
    clock.now = 41.0
    view.stop(0)

    assert _text(console).splitlines() == [
        "Starting the services and waiting until they report healthy...",
        "  db healthy",
        "  db healthy, scheduler starting",
        "Services up in 41s",
    ]


@pytest.mark.criterion("REQ-ING-034")
@pytest.mark.parametrize(
    ("returncode", "outcome"),
    [(1, "Services not up after 0s"), (None, "Stopped waiting after 0s")],
)
def test_plain_wait_view_reports_a_failed_or_stopped_wait(
    returncode: int | None, outcome: str
) -> None:
    """Validates ``start_progress.PlainWaitView`` when ``up --wait`` does not finish."""
    console = _plain_console()
    view = start_progress.PlainWaitView(console, dict, clock=_Clock())

    view.stop(returncode)

    assert _text(console) == f"{outcome}\n"


@pytest.mark.criterion("REQ-ING-034")
def test_live_wait_view_shows_the_services_state_and_elapsed_time() -> None:
    """Validates ``start_progress.LiveWaitView`` on a terminal console."""
    states = {
        "db": ServiceState("running", "healthy"),
        "scheduler": ServiceState("running", "starting"),
        "fund": ServiceState("running", "starting"),
    }
    clock = _Clock()
    console = _terminal_console()
    view = start_progress.LiveWaitView(console, lambda: states, clock=clock)

    view.start()
    view.tick()
    clock.now = 41.0
    view.stop(0)

    lines = _visible_lines(console)
    final = next(line for line in reversed(lines) if "Starting the services" in line)
    assert "db healthy, scheduler starting, fund starting" in final
    assert "0:00:41" in final
    assert lines[-2:] == ["Services up in 41s", ""]


@pytest.mark.criterion("REQ-ING-034")
def test_terminals_get_a_live_view_and_everything_else_plain_lines(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Validates ``start_progress.build_view``, ``wait_view`` and ``is_live``."""
    terminal = _terminal_console()
    pipe = _plain_console()

    assert isinstance(start_progress.build_view(terminal), start_progress.LiveBuildView)
    assert isinstance(start_progress.build_view(pipe), start_progress.PlainBuildView)
    assert isinstance(
        start_progress.wait_view(dict, terminal), start_progress.LiveWaitView
    )
    assert isinstance(
        start_progress.wait_view(dict, pipe), start_progress.PlainWaitView
    )

    monkeypatch.setenv("NO_COLOR", "1")
    assert not start_progress.is_live(_terminal_console())
    monkeypatch.delenv("NO_COLOR")
    monkeypatch.setenv("TERM", "dumb")
    assert not start_progress.is_live(_terminal_console())


@pytest.mark.criterion("REQ-ING-034")
def test_views_default_to_stdout(capsys: pytest.CaptureFixture[str]) -> None:
    """Validates ``start_progress.build_view`` without a console: stdout, plain."""
    view = start_progress.build_view()

    view.stop(0)

    assert isinstance(view, start_progress.PlainBuildView)
    assert capsys.readouterr().out.startswith("Build finished in ")


@pytest.mark.criterion("REQ-ING-034")
@pytest.mark.parametrize("forcing", ["FORCE_COLOR", "TTY_COMPATIBLE"])
def test_a_pipe_forced_to_look_like_a_terminal_still_gets_plain_lines(
    monkeypatch: pytest.MonkeyPatch, forcing: str
) -> None:
    """Validates ``start_progress.is_live`` on a pipe that rich treats as a terminal."""
    monkeypatch.setenv(forcing, "1")
    console = Console(file=io.StringIO(), width=_WIDE)
    assert console.is_terminal

    view = start_progress.build_view(console)
    view.start()
    for line in sample.SUCCESS_LINES:
        view.line(line)
    view.stop(0)

    assert isinstance(view, start_progress.PlainBuildView)
    assert "\x1b" not in _text(console)
    assert _text(console).splitlines()[0] == sample.STARTED_LABELS[0]


@pytest.mark.criterion("REQ-ING-034")
def test_live_build_view_fills_the_bar_when_the_build_succeeds() -> None:
    """Validates ``start_progress.LiveBuildView.stop`` after a shared-vertex build."""
    console = _terminal_console()
    view = start_progress.LiveBuildView(console, clock=_Clock())

    view.start()
    for line in sample.SUCCESS_LINES:
        view.line(line)
    view.stop(0)

    final_bar = next(
        line for line in reversed(_visible_lines(console)) if "steps" in line
    )
    total = sample.TOTAL_STEPS
    assert f"{total}/{total} steps" in final_bar
    assert "━" in final_bar
    assert "╸" not in final_bar and "╺" not in final_bar


@pytest.mark.criterion("REQ-ING-034")
@pytest.mark.parametrize("returncode", [1, None])
def test_live_build_view_leaves_a_failed_build_where_it_stopped(
    returncode: int | None,
) -> None:
    """Validates ``start_progress.LiveBuildView.stop`` after a failed or killed build."""
    console = _terminal_console()
    view = start_progress.LiveBuildView(console, clock=_Clock())

    view.start()
    for line in sample.LINES:
        view.line(line)
    view.stop(returncode)

    final_bar = next(
        line for line in reversed(_visible_lines(console)) if "steps" in line
    )
    assert f"{sample.DONE_STEPS}/{sample.TOTAL_STEPS} steps" in final_bar


def _every_hook(view: StreamView) -> None:
    view.start()
    for line in sample.SUCCESS_LINES:
        view.line(line)
    view.tick()
    view.stop(0)


_RUNNING_DB = {"db": ServiceState("running", "healthy")}
_VIEWS: dict[str, Callable[[Console], StreamView]] = {
    "plain build": lambda console: start_progress.PlainBuildView(console),
    "live build": lambda console: start_progress.LiveBuildView(console),
    "plain wait": lambda console: start_progress.PlainWaitView(
        console, lambda: _RUNNING_DB
    ),
    "live wait": lambda console: start_progress.LiveWaitView(
        console, lambda: _RUNNING_DB
    ),
}


@pytest.mark.criterion("REQ-ING-034")
@pytest.mark.parametrize("kind", list(_VIEWS))
def test_a_closed_stdout_quiets_every_hook_of_every_view(kind: str) -> None:
    """Validates ``start_progress.ProgressConsole`` under each view and hook."""
    console = start_progress.ProgressConsole(
        file=_ClosedPipe(tty=kind.startswith("live")), width=_WIDE
    )

    _every_hook(_VIEWS[kind](console))

    assert console.quiet


@pytest.mark.criterion("REQ-ING-034")
def test_the_default_console_survives_a_closed_stdout(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Validates ``start_progress.build_view`` and ``wait_view`` on a closed stdout."""
    monkeypatch.setattr(sys, "stdout", _ClosedPipe())

    _every_hook(start_progress.build_view())
    _every_hook(start_progress.wait_view(lambda: _RUNNING_DB))
