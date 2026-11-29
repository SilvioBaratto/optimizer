"""The BuildKit plain-output parser behind the ``portopt start`` build bar.

``BuildProgress`` reads ``docker compose --progress plain build`` line by line: it
counts the steps of every stage it has seen, the steps that finished, the step
that runs now and the time spent, and ignores every line it does not know.
"""

from __future__ import annotations

import pytest

from app.setup.build_progress import BuildProgress, format_duration, shorten
from tests.unit.setup import _buildkit_sample as sample


def _fed(lines: list[str]) -> BuildProgress:
    build = BuildProgress(clock=lambda: 0.0)
    for line in lines:
        build.feed(line)
    return build


@pytest.mark.criterion("REQ-ING-034")
def test_counts_the_steps_of_every_stage_seen() -> None:
    """Validates ``BuildProgress.total`` and ``BuildProgress.done`` on the sample."""
    build = _fed(sample.LINES)

    assert build.total == sample.TOTAL_STEPS
    assert build.done == sample.DONE_STEPS


@pytest.mark.criterion("REQ-ING-034")
def test_progress_is_monotonic_and_never_above_one() -> None:
    """Validates ``BuildProgress.fraction`` line by line over the sample."""
    build = BuildProgress(clock=lambda: 0.0)
    fractions = []
    for line in sample.LINES:
        build.feed(line)
        fractions.append(build.fraction)

    assert fractions == sorted(fractions)
    assert all(0.0 <= fraction <= 1.0 for fraction in fractions)
    assert fractions[-1] == pytest.approx(sample.DONE_STEPS / sample.TOTAL_STEPS)


@pytest.mark.criterion("REQ-ING-034")
def test_a_stage_that_appears_late_does_not_pull_the_bar_back() -> None:
    """Validates ``BuildProgress.fraction`` when the total grows after steps finished."""
    build = _fed(["#1 [a 1/2] RUN one\n", "#1 DONE 0.1s\n", "#2 [a 2/2] RUN two\n"])
    build.feed("#2 DONE 0.1s\n")
    assert build.fraction == 1.0

    build.feed("#3 [b 1/2] RUN three\n")

    assert build.total == 4
    assert build.fraction == 1.0


@pytest.mark.criterion("REQ-ING-034")
def test_done_never_exceeds_total() -> None:
    """Validates ``BuildProgress.done`` when two vertices claim the same step."""
    build = _fed(
        ["#1 [a 1/1] RUN x\n", "#1 DONE 0.1s\n", "#2 [a 1/1] RUN x\n", "#2 CACHED\n"]
    )

    assert build.total == 1
    assert build.done == 1
    assert build.fraction == 1.0


@pytest.mark.criterion("REQ-ING-034")
def test_feed_returns_each_step_once_when_it_starts() -> None:
    """Validates ``BuildProgress.feed``: a repeated header is not a new step."""
    build = BuildProgress(clock=lambda: 0.0)

    started = [step.label for line in sample.LINES if (step := build.feed(line))]

    assert started == sample.STARTED_LABELS


@pytest.mark.criterion("REQ-ING-034")
def test_current_step_is_the_latest_one_still_running() -> None:
    """Validates ``BuildProgress.current`` across interleaved and finished steps."""
    build = BuildProgress(clock=lambda: 0.0)
    assert build.current is None

    build.feed("#8 [scheduler builder 3/4] RUN uv sync\n")
    build.feed("#9 [fund builder  3/10] RUN uv sync --package portopt-fund\n")
    build.feed("#8 [scheduler builder 3/4] RUN uv sync\n")
    assert build.current is not None
    assert (
        build.current.label == "[fund builder 3/10] RUN uv sync --package portopt-fund"
    )

    build.feed("#9 DONE 1.0s\n")
    assert build.current is not None
    assert build.current.label == "[scheduler builder 3/4] RUN uv sync"

    build.feed("#8 DONE 2.0s\n")
    assert build.current is not None
    assert (
        build.current.label == "[fund builder 3/10] RUN uv sync --package portopt-fund"
    )


@pytest.mark.criterion("REQ-ING-034")
@pytest.mark.parametrize(
    "line",
    [
        "",
        "\n",
        "------\n",
        " > [fund builder  5/10] RUN python -m compileall -q src:\n",
        "#9 0.388 [1/3] a bracket inside a step's own output\n",
        "#7 [internal] load build context\n",
        "#4 [auth] library/python:pull token for registry-1.docker.io\n",
        "#11 [scheduler] FROM ghcr.io/astral-sh/uv:0.11.19@sha256:b46b\n",
        "#99 DONE 0.1s\n",
        "#abc [a 1/2] RUN x\n",
        "failed to solve: exit code: 1\n",
        "\x1b[31m#1 [a 1/2]\x1b[0m\n",
        "Container optimizer_db  Healthy\n",
    ],
)
def test_unknown_lines_are_ignored(line: str) -> None:
    """Validates ``BuildProgress.feed`` on lines that are not a step or its status."""
    build = BuildProgress(clock=lambda: 0.0)

    assert build.feed(line) is None
    assert (build.total, build.done, build.fraction) == (0, 0, 0.0)
    assert build.current is None


@pytest.mark.criterion("REQ-ING-034")
def test_a_failed_or_canceled_step_is_not_counted_as_done() -> None:
    """Validates ``BuildProgress.done`` on ``ERROR`` and ``CANCELED`` statuses."""
    build = _fed(
        [
            "#1 [a 1/2] RUN broken\n",
            "#1 ERROR: process did not complete successfully: exit code: 1\n",
            "#2 [a 2/2] RUN next\n",
            "#2 CANCELED\n",
        ]
    )

    assert build.done == 0
    assert build.fraction == 0.0


@pytest.mark.criterion("REQ-ING-034")
def test_elapsed_comes_from_the_clock() -> None:
    """Validates ``BuildProgress.elapsed`` against an injected clock."""
    now = [100.0]
    build = BuildProgress(clock=lambda: now[0])

    now[0] = 352.5

    assert build.elapsed == pytest.approx(252.5)


@pytest.mark.criterion("REQ-ING-034")
def test_labels_drop_padding_and_control_characters() -> None:
    """Validates ``BuildStep.label`` on padded, multi-space and escaped headers."""
    build = BuildProgress(clock=lambda: 0.0)

    step = build.feed(
        "#5 [scheduler builder  1/10] RUN  a \x1b[31m&&\x1b[0m\tb\x07\r\n"
    )

    assert step is not None
    assert step.label == "[scheduler builder 1/10] RUN a && b"


@pytest.mark.criterion("REQ-ING-034")
def test_a_stage_without_a_name_is_labelled_by_its_step_alone() -> None:
    """Validates ``BuildStep.label`` for a plain ``docker build`` header."""
    step = BuildProgress(clock=lambda: 0.0).feed("#3 [2/5] WORKDIR /app\n")

    assert step is not None
    assert step.label == "[2/5] WORKDIR /app"


@pytest.mark.criterion("REQ-ING-034")
@pytest.mark.parametrize(
    ("text", "width", "expected"),
    [
        ("short", 10, "short"),
        ("exactly ten", 11, "exactly ten"),
        ("a longer step description", 12, "a longer ..."),
        ("abcdef", 2, "ab"),
        ("abcdef", 0, ""),
    ],
)
def test_shorten_cuts_to_the_width_with_an_ellipsis(
    text: str, width: int, expected: str
) -> None:
    """Validates ``build_progress.shorten``."""
    assert shorten(text, width) == expected
    assert len(shorten(text, width)) <= max(width, 0)


@pytest.mark.criterion("REQ-ING-034")
@pytest.mark.parametrize(
    ("seconds", "expected"),
    [
        (0.0, "0s"),
        (12.9, "12s"),
        (252.0, "4m12s"),
        (305.0, "5m05s"),
        (3723.0, "1h02m03s"),
        (-3.0, "0s"),
    ],
)
def test_format_duration(seconds: float, expected: str) -> None:
    """Validates ``build_progress.format_duration``."""
    assert format_duration(seconds) == expected
