"""The bookkeeping of the CAL screen's read: when to read, what is stale, what is held.

The channel is pure, so every rule is proved with a fake failure log and no terminal;
the view test proves that the screen follows what it says.
"""

from __future__ import annotations

import datetime as dt

from _stored_fakes import make_calendar
from portopt_db.stored_views import CalendarKind

from fund.tui._views.cal_reads import CalendarReads, CalIdentity, ReadStatus

_START = dt.date(2026, 12, 12)
_EARNINGS = CalIdentity(CalendarKind.EARNINGS, _START, dt.date(2026, 12, 19))
_IPO = CalIdentity(CalendarKind.IPO, _START, dt.date(2026, 12, 19))
_NEXT_DAY = CalIdentity(
    CalendarKind.EARNINGS, dt.date(2026, 12, 13), dt.date(2026, 12, 20)
)


class _Failures:
    """A failure log that keeps what it was told, in order."""

    def __init__(self) -> None:
        self.recorded: list[tuple[str, str]] = []
        self.cleared = 0

    def record(self, ref: str, exc: BaseException) -> None:
        self.recorded.append((ref, type(exc).__name__))

    def clear(self) -> None:
        self.cleared += 1


def _reads() -> tuple[CalendarReads, _Failures]:
    failures = _Failures()
    return CalendarReads(failures), failures


def test_an_identity_is_read_once_and_a_reload_reads_it_again() -> None:
    reads, _ = _reads()

    assert reads.wants(_EARNINGS, shown=True)
    request = reads.begin(_EARNINGS)
    assert not reads.wants(_EARNINGS, shown=True)
    reads.accept(request, _EARNINGS, make_calendar(), _EARNINGS)
    assert not reads.wants(_EARNINGS, shown=True)

    reads.reload()
    assert reads.wants(_EARNINGS, shown=True)
    reads.begin(_EARNINGS)
    assert not reads.wants(_EARNINGS, shown=True)


def test_a_hidden_panel_wants_no_read_even_after_a_reload() -> None:
    reads, _ = _reads()
    reads.reload()

    assert not reads.wants(_EARNINGS, shown=False)


def test_another_calendar_or_window_is_a_new_identity() -> None:
    reads, _ = _reads()
    reads.begin(_EARNINGS)

    assert reads.wants(_IPO, shown=True)
    assert reads.wants(_NEXT_DAY, shown=True)


def test_an_answer_is_painted_and_held_for_its_own_identity_only() -> None:
    reads, failures = _reads()
    view = make_calendar()
    request = reads.begin(_EARNINGS)

    outcome = reads.accept(request, _EARNINGS, view, _EARNINGS)

    assert outcome.status is ReadStatus.PAINT
    assert outcome.view is view
    assert reads.view_for(_EARNINGS) is view
    assert reads.view_for(_IPO) is None
    assert failures.cleared == 1


def test_an_answer_older_than_the_newest_read_is_dropped() -> None:
    reads, _ = _reads()
    old = reads.begin(_EARNINGS)
    reads.begin(_IPO)

    outcome = reads.accept(old, _EARNINGS, make_calendar(), _IPO)

    assert outcome.status is ReadStatus.STALE
    assert reads.view_for(_EARNINGS) is None


def test_an_answer_for_a_window_the_screen_left_is_dropped_and_asked_again() -> None:
    reads, _ = _reads()
    request = reads.begin(_EARNINGS)

    outcome = reads.accept(request, _EARNINGS, make_calendar(), _NEXT_DAY)

    assert outcome.status is ReadStatus.STALE
    assert reads.wants(_EARNINGS, shown=True)


def test_a_failure_is_told_once_per_answer_and_settles_the_identity() -> None:
    reads, failures = _reads()
    request = reads.begin(_EARNINGS)

    outcome = reads.accept(request, _EARNINGS, RuntimeError("down"), _EARNINGS)

    assert outcome.status is ReadStatus.FAILED
    assert outcome.view is None
    assert reads.failed_for(_EARNINGS)
    assert not reads.failed_for(_IPO)
    assert not reads.wants(_EARNINGS, shown=True)
    assert failures.recorded == [("earnings 2026-12-12..2026-12-19", "RuntimeError")]


def test_a_failure_that_arrives_too_late_is_still_logged_but_not_shown() -> None:
    reads, failures = _reads()
    old = reads.begin(_EARNINGS)
    reads.begin(_IPO)

    outcome = reads.accept(old, _EARNINGS, RuntimeError("down"), _IPO)

    assert outcome.status is ReadStatus.STALE
    assert not reads.failed_for(_EARNINGS)
    assert len(failures.recorded) == 1


def test_a_failed_read_keeps_the_rows_held_for_the_same_identity() -> None:
    reads, _ = _reads()
    view = make_calendar()
    reads.accept(reads.begin(_EARNINGS), _EARNINGS, view, _EARNINGS)
    reads.reload()

    outcome = reads.accept(reads.begin(_EARNINGS), _EARNINGS, OSError("x"), _EARNINGS)

    assert outcome.status is ReadStatus.FAILED
    assert reads.view_for(_EARNINGS) is view
    assert reads.failed_for(_EARNINGS)


def test_a_good_answer_after_a_failure_clears_it() -> None:
    reads, _ = _reads()
    reads.accept(reads.begin(_EARNINGS), _EARNINGS, OSError("x"), _EARNINGS)
    reads.reload()

    reads.accept(reads.begin(_EARNINGS), _EARNINGS, make_calendar(), _EARNINGS)

    assert not reads.failed_for(_EARNINGS)
