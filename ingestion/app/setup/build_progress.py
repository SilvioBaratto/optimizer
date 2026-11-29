"""Follow ``docker compose --progress plain build`` output to report build progress.

BuildKit's plain output names each vertex once with a header such as
``#8 [scheduler builder  3/9] RUN uv sync --frozen`` and later reports its status
(``#8 DONE 3.4s``, ``#8 CACHED``, ``#8 ERROR: ...``); everything else is the vertex's
own output or BuildKit's bookkeeping. :class:`BuildProgress` keeps only what a
progress display needs from that stream. It is pure: no I/O, no terminal, and the
clock is injected.
"""

from __future__ import annotations

import re
import time
from collections.abc import Callable
from dataclasses import dataclass

# `#<vertex> [<stage> <n>/<m>] <command>`. The stage is everything in the brackets
# before the step counter: the service compose prefixes ("scheduler builder"), or
# nothing for a plain `docker build` of an unnamed stage. BuildKit pads `n` to the
# width of `m`, hence the optional run of spaces before it.
_STEP_HEADER = re.compile(
    r"^#(?P<vertex>\d+) \[(?P<stage>[^\]]*?)\s*(?P<index>\d+)/(?P<count>\d+)\] "
    r"(?P<command>.+)$"
)
_STEP_STATUS = re.compile(r"^#(?P<vertex>\d+) (?P<status>DONE|CACHED|ERROR|CANCELED)\b")
_FINISHED = frozenset({"DONE", "CACHED"})
# A colour escape a Dockerfile's own echo may carry, then any C0/C1 control left.
_ANSI_ESCAPE = re.compile(r"\x1b\[[0-?]*[ -/]*[@-~]")
_CONTROL_CHARS = re.compile(r"[\x00-\x1f\x7f-\x9f]")

_ELLIPSIS = "..."
_SECONDS_PER_MINUTE = 60
_SECONDS_PER_HOUR = 3600


@dataclass(frozen=True)
class BuildStep:
    """One Dockerfile instruction of one stage, as BuildKit announced it.

    Attributes:
        vertex: BuildKit's ``#N`` id for the step.
        stage: The bracket text before the step counter; empty for an unnamed stage.
        index: The step's position in its stage, from 1.
        count: The number of steps the header gave for the stage.
        command: The instruction, with runs of whitespace collapsed.
    """

    vertex: int
    stage: str
    index: int
    count: int
    command: str

    @property
    def label(self) -> str:
        """The step as one line: ``[scheduler builder 3/9] RUN uv sync --frozen``."""
        prefix = f"{self.stage} " if self.stage else ""
        return f"[{prefix}{self.index}/{self.count}] {self.command}"


class BuildProgress:
    """Progress of one ``docker compose build``, fed its plain output line by line.

    Both images build in the same call, so their steps interleave; a step is known by
    its ``#N`` id, and a header printed again for an id already seen (BuildKit does
    that whenever the step's output resumes) starts nothing.

    Args:
        clock: Seconds from an arbitrary origin; :attr:`elapsed` is measured from
            the moment the object is created.
    """

    def __init__(self, *, clock: Callable[[], float] = time.monotonic) -> None:
        self._clock = clock
        self._started_at = clock()
        self._steps: dict[int, BuildStep] = {}
        # Per stage, the (index, count) of its highest-numbered step seen so far.
        self._stage_sizes: dict[str, tuple[int, int]] = {}
        self._finished: set[int] = set()
        # Insertion order is start order; a dict keeps it and removes in O(1).
        self._running: dict[int, BuildStep] = {}
        self._last_started: BuildStep | None = None
        self._fraction = 0.0

    def feed(self, line: str) -> BuildStep | None:
        """Consume one output line.

        Args:
            line: A line of the build's merged output, with or without its newline.

        Returns:
            The step this line started, or ``None`` for every other line (a step's
            output or status, a repeated header, bookkeeping, or anything unknown).
        """
        text = _clean(line)
        header = _STEP_HEADER.match(text)
        if header is not None:
            return self._announce(header)
        status = _STEP_STATUS.match(text)
        if status is not None:
            self._settle(int(status["vertex"]), status["status"])
        return None

    @property
    def total(self) -> int:
        """The steps of every stage seen so far.

        It grows as BuildKit reaches stages it had not started yet, so it is a lower
        bound until the last stage has appeared.
        """
        return sum(count for _, count in self._stage_sizes.values())

    @property
    def done(self) -> int:
        """The steps that reported ``DONE`` or ``CACHED``, never more than :attr:`total`."""
        return min(len(self._finished), self.total)

    @property
    def fraction(self) -> float:
        """The share of the build done, between 0 and 1, and never lower than before.

        :attr:`total` grows when a new stage appears, which would pull ``done/total``
        back; the bar keeps its highest value instead of moving backwards.
        """
        return self._fraction

    @property
    def current(self) -> BuildStep | None:
        """The most recently started step still running, else the last one started."""
        if self._running:
            return next(reversed(self._running.values()))
        return self._last_started

    @property
    def elapsed(self) -> float:
        """Seconds since this object was created."""
        return self._clock() - self._started_at

    def _announce(self, header: re.Match[str]) -> BuildStep | None:
        step = BuildStep(
            vertex=int(header["vertex"]),
            stage=header["stage"].strip(),
            index=int(header["index"]),
            count=int(header["count"]),
            command=" ".join(header["command"].split()),
        )
        self._size_stage(step)
        if step.vertex in self._steps:
            return None
        self._steps[step.vertex] = step
        self._running[step.vertex] = step
        self._last_started = step
        return step

    def _size_stage(self, step: BuildStep) -> None:
        # BuildKit runs a vertex two images share once and may name it after one
        # image's stage with the other's step count ("[scheduler builder 1/16]" in a
        # 12-step stage), so a stage's size comes from its highest-numbered step.
        known = self._stage_sizes.get(step.stage)
        if known is None or step.index > known[0]:
            self._stage_sizes[step.stage] = (step.index, step.count)
        self._raise_fraction()

    def _settle(self, vertex: int, status: str) -> None:
        if vertex not in self._steps:
            return
        self._running.pop(vertex, None)
        if status in _FINISHED:
            self._finished.add(vertex)
            self._raise_fraction()

    def _raise_fraction(self) -> None:
        total = self.total
        if total:
            self._fraction = max(self._fraction, min(1.0, self.done / total))


def _clean(line: str) -> str:
    """Return ``line`` without escape sequences, control characters or edge spaces."""
    return _CONTROL_CHARS.sub(" ", _ANSI_ESCAPE.sub("", line)).strip()


def shorten(text: str, width: int) -> str:
    """Cut ``text`` to at most ``width`` characters, marking a cut with an ellipsis.

    Args:
        text: The text to fit.
        width: The most characters the result may have; a width too narrow for the
            ellipsis gets a plain cut, and zero or less an empty string.

    Returns:
        ``text`` itself when it fits, else its head followed by ``...``.
    """
    if len(text) <= width:
        return text
    if width <= len(_ELLIPSIS):
        return text[: max(width, 0)]
    return text[: width - len(_ELLIPSIS)] + _ELLIPSIS


def format_duration(seconds: float) -> str:
    """Render a duration the way the progress lines print it.

    Args:
        seconds: The duration; fractions are dropped and a negative value reads as 0.

    Returns:
        ``12s`` below a minute, ``4m12s`` below an hour, ``1h02m03s`` above.
    """
    whole = max(0, int(seconds))
    hours, rest = divmod(whole, _SECONDS_PER_HOUR)
    minutes, secs = divmod(rest, _SECONDS_PER_MINUTE)
    if hours:
        return f"{hours}h{minutes:02d}m{secs:02d}s"
    if minutes:
        return f"{minutes}m{secs:02d}s"
    return f"{secs}s"
