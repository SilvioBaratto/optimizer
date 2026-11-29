"""Progress display for ``portopt start``: the image build and the wait for health.

``portopt start`` pipes ``docker compose`` so it can quote the output's tail in an
error, which leaves BuildKit and compose printing to nobody until the call ends.
These views, fed line by line by ``docker_bootstrap``'s streaming runner, show the
progress instead: a live line on a terminal, and plain lines without escape codes in
a pipe, a CI log, ``TERM=dumb`` or under ``NO_COLOR``. They only present; the runner
swallows any error they raise, and :class:`ProgressConsole` keeps a closed stdout
from raising at all.

A SIGTERM while a live view is up kills the process with the terminal's cursor
hidden (``tput cnorm`` shows it again). No handler is installed for it, because one
would change how ``portopt start`` dies on SIGTERM: the default action ends it at
once with the signal's exit status, while a handler has to run Python code first and
then re-deliver the signal by hand.
"""

from __future__ import annotations

import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Protocol

from rich.console import Console
from rich.progress import (
    BarColumn,
    Progress,
    ProgressColumn,
    SpinnerColumn,
    TaskID,
    TextColumn,
    TimeElapsedColumn,
)
from rich.table import Column

from app.setup.build_progress import BuildProgress, format_duration, shorten

# Known services in the order compose starts them, so the line reads that way.
_SERVICE_ORDER = ("db", "adminer", "scheduler", "fund")
_RUNNING = "running"
_UNKNOWN_STATE = "unknown"
_WAIT_LABEL = "Starting the services"
_WAIT_ANNOUNCEMENT = "Starting the services and waiting until they report healthy..."
_STATUS_INDENT = "  "
# Narrow enough that an 80-column terminal keeps half its width for the step text.
_BAR_WIDTH = 24


class ServiceSnapshot(Protocol):  # pragma: no cover - stub-only interface
    """A compose service's container as one status poll saw it."""

    @property
    def state(self) -> str:
        """The container state (``running``, ``restarting``, ``exited``, ...)."""
        ...

    @property
    def health(self) -> str:
        """The healthcheck verdict, empty for a container without one."""
        ...


ServicePoll = Callable[[], Mapping[str, ServiceSnapshot]]


class ProgressConsole(Console):
    """A rich console that goes quiet when the reader of its output goes away.

    rich's own answer to a ``BrokenPipeError`` points stdout at ``/dev/null`` and
    raises ``SystemExit``, which would end ``portopt start`` because its output was
    piped into ``head``. Here the console only stops printing; the build or start it
    shows carries on.
    """

    def on_broken_pipe(self) -> None:
        """Print nothing more, without exiting."""
        self.quiet = True


def is_live(console: Console) -> bool:
    """Return whether ``console`` can redraw a progress line in place.

    A pipe or a CI log would keep every redraw, ``TERM=dumb`` cannot move the
    cursor, and ``NO_COLOR`` asks for output without escape codes, so all three get
    plain lines instead. ``FORCE_COLOR`` or ``TTY_COMPATIBLE`` make rich take a pipe
    for a terminal, so the stream itself must also be one; the plain lines carry no
    style, so they stay free of escape codes even then.
    """
    if console.is_dumb_terminal or console.no_color or not console.is_terminal:
        return False
    return _is_tty(console.file)


def _is_tty(stream: object) -> bool:
    isatty = getattr(stream, "isatty", None)
    try:
        return bool(isatty()) if callable(isatty) else False
    except ValueError:
        # A closed stream: nothing to redraw on.
        return False


def build_view(console: Console | None = None) -> LiveBuildView | PlainBuildView:
    """Return the build display that suits ``console``.

    Args:
        console: Where to draw; a :class:`ProgressConsole` on standard output when
            omitted.
    """
    target = console if console is not None else ProgressConsole()
    return LiveBuildView(target) if is_live(target) else PlainBuildView(target)


def wait_view(
    poll: ServicePoll, console: Console | None = None
) -> LiveWaitView | PlainWaitView:
    """Return the display for ``up --wait`` that suits ``console``.

    Args:
        poll: Reads the services' states. It is called on every tick, so it must be
            cheap and answer an empty mapping when it cannot read them.
        console: Where to draw; a :class:`ProgressConsole` on standard output when
            omitted.
    """
    target = console if console is not None else ProgressConsole()
    return (
        LiveWaitView(target, poll) if is_live(target) else PlainWaitView(target, poll)
    )


def describe_services(states: Mapping[str, ServiceSnapshot]) -> str:
    """Summarise service states as ``db healthy, scheduler starting, fund starting``.

    Args:
        states: Service name to its container as last polled.

    Returns:
        Each service with its healthcheck verdict, or its container state when it
        has no healthcheck or is not running; the stack's services first, in start
        order, any other after them by name. Empty for no services.
    """
    names = sorted(states, key=_service_rank)
    return ", ".join(f"{name} {_status_word(states[name])}" for name in names)


def _service_rank(name: str) -> tuple[int, str]:
    known = name in _SERVICE_ORDER
    return (_SERVICE_ORDER.index(name) if known else len(_SERVICE_ORDER), name)


def _status_word(snapshot: ServiceSnapshot) -> str:
    if snapshot.state == _RUNNING and snapshot.health:
        return snapshot.health
    return snapshot.state or _UNKNOWN_STATE


@dataclass(frozen=True)
class _Outcomes:
    """How a view's closing line reads for a finished, failed or stopped command."""

    finished: str
    failed: str
    stopped: str

    def line(self, returncode: int | None, seconds: float) -> str:
        took = format_duration(seconds)
        if returncode == 0:
            return f"{self.finished} {took}"
        if returncode is None:
            return f"{self.stopped} {took}"
        return f"{self.failed} {took}"


_BUILD_OUTCOMES = _Outcomes(
    finished="Build finished in",
    failed="Build failed after",
    stopped="Build stopped after",
)
_WAIT_OUTCOMES = _Outcomes(
    finished="Services up in",
    failed="Services not up after",
    stopped="Stopped waiting after",
)


def _say(console: Console, text: str) -> None:
    # Soft wrap: a long line stays one line (the caller already cut it to width), and
    # no markup or highlighting, so a `[stage 1/2]` label prints as it is.
    console.print(text, markup=False, highlight=False, emoji=False, soft_wrap=True)


def _ellipsis_column(field: str) -> TextColumn:
    """A text column that takes the width the others leave, cut with ``…``."""
    return TextColumn(
        f"{{task.fields[{field}]}}",
        markup=False,
        table_column=Column(no_wrap=True, overflow="ellipsis", ratio=1),
    )


def _live_bar(
    console: Console, clock: Callable[[], float], *columns: ProgressColumn
) -> Progress:
    # Expanded, so the ratio column shrinks before rich squeezes the fixed columns
    # out of a narrow terminal; transient, so the closing line replaces the bar.
    return Progress(
        *columns, console=console, transient=True, expand=True, get_time=clock
    )


class _BuildDisplay:
    """What both build views share: the parser and the closing line."""

    def __init__(
        self, console: Console, *, clock: Callable[[], float] = time.monotonic
    ) -> None:
        self._console = console
        self._build = BuildProgress(clock=clock)

    def tick(self) -> None:
        """Do nothing: a build has nothing to poll, and rich redraws the clock itself."""

    def _close(self, returncode: int | None) -> None:
        _say(self._console, _BUILD_OUTCOMES.line(returncode, self._build.elapsed))


class PlainBuildView(_BuildDisplay):
    """One line per build step as it starts, then the time the build took.

    Args:
        console: Where to print; each step line is cut to its width.
        clock: Seconds from an arbitrary origin, for the elapsed time.
    """

    def start(self) -> None:
        """Print nothing: the first step prints itself."""

    def line(self, text: str) -> None:
        """Print the step ``text`` starts, if it starts one."""
        step = self._build.feed(text)
        if step is not None:
            _say(self._console, shorten(step.label, self._console.width))

    def stop(self, returncode: int | None) -> None:
        """Print how the build ended and how long it took."""
        self._close(returncode)


class LiveBuildView(_BuildDisplay):
    """A redrawn line: bar, ``n/m steps``, elapsed time and the step running now.

    Args:
        console: The terminal to draw on.
        clock: Seconds from an arbitrary origin, for the elapsed time.
    """

    def __init__(
        self, console: Console, *, clock: Callable[[], float] = time.monotonic
    ) -> None:
        super().__init__(console, clock=clock)
        self._bar = _live_bar(
            console,
            clock,
            SpinnerColumn(),
            BarColumn(bar_width=_BAR_WIDTH),
            TextColumn("{task.fields[steps]}"),
            TimeElapsedColumn(),
            _ellipsis_column("step"),
        )
        self._task: TaskID | None = None

    def start(self) -> None:
        """Show the bar at zero."""
        self._bar.start()
        # The bar runs on the parser's monotonic fraction, not on done/total, which
        # drops whenever BuildKit reaches a stage it had not shown yet.
        self._task = self._bar.add_task(
            "build", total=1.0, steps=self._steps(), step=""
        )

    def line(self, text: str) -> None:
        """Advance the bar with what ``text`` reports."""
        self._build.feed(text)
        if self._task is None:
            return
        current = self._build.current
        self._bar.update(
            self._task,
            completed=self._build.fraction,
            steps=self._steps(),
            step=current.label if current is not None else "",
        )

    def stop(self, returncode: int | None) -> None:
        """Remove the bar and print how the build ended and how long it took.

        A successful build fills the bar first: steps both images share count once,
        so the step count alone ends a few steps short of the total.
        """
        if returncode == 0 and self._task is not None:
            total = self._build.total
            self._bar.update(self._task, completed=1.0, steps=f"{total}/{total} steps")
        self._bar.stop()
        self._close(returncode)

    def _steps(self) -> str:
        return f"{self._build.done}/{self._build.total} steps"


class _WaitDisplay:
    """What both wait views share: the status poll, the clock and the closing line."""

    def __init__(
        self,
        console: Console,
        poll: ServicePoll,
        *,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._console = console
        self._poll = poll
        self._clock = clock
        self._started_at = clock()

    def line(self, text: str) -> None:
        """Ignore compose's own lines: they only feed the error tail."""

    def _close(self, returncode: int | None) -> None:
        elapsed = self._clock() - self._started_at
        _say(self._console, _WAIT_OUTCOMES.line(returncode, elapsed))


class PlainWaitView(_WaitDisplay):
    """One line when the wait starts, one per change of the services' states, one at the end.

    Args:
        console: Where to print; each status line is cut to its width.
        poll: Reads the services' states on every tick.
        clock: Seconds from an arbitrary origin, for the elapsed time.
    """

    def __init__(
        self,
        console: Console,
        poll: ServicePoll,
        *,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        super().__init__(console, poll, clock=clock)
        self._shown = ""

    def start(self) -> None:
        """Say what is being waited for."""
        self._started_at = self._clock()
        _say(self._console, _WAIT_ANNOUNCEMENT)

    def tick(self) -> None:
        """Poll the services and print their states when they changed."""
        summary = describe_services(self._poll())
        if summary and summary != self._shown:
            self._shown = summary
            _say(self._console, shorten(_STATUS_INDENT + summary, self._console.width))

    def stop(self, returncode: int | None) -> None:
        """Print how the wait ended and how long it took."""
        self._close(returncode)


class LiveWaitView(_WaitDisplay):
    """A redrawn line: spinner, elapsed time and the services' states.

    Args:
        console: The terminal to draw on.
        poll: Reads the services' states on every tick.
        clock: Seconds from an arbitrary origin, for the elapsed time.
    """

    def __init__(
        self,
        console: Console,
        poll: ServicePoll,
        *,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        super().__init__(console, poll, clock=clock)
        self._bar = _live_bar(
            console,
            clock,
            SpinnerColumn(),
            TextColumn(_WAIT_LABEL),
            TimeElapsedColumn(),
            _ellipsis_column("services"),
        )
        self._task: TaskID | None = None

    def start(self) -> None:
        """Show the spinner."""
        self._started_at = self._clock()
        self._bar.start()
        self._task = self._bar.add_task("up", total=None, services="")

    def tick(self) -> None:
        """Poll the services and show their states."""
        if self._task is not None:
            self._bar.update(self._task, services=describe_services(self._poll()))

    def stop(self, returncode: int | None) -> None:
        """Remove the spinner and print how the wait ended and how long it took."""
        self._bar.stop()
        self._close(returncode)
