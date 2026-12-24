"""``fund.tui._views.instrument_detail``: the bookkeeping of a screen's second read.

The channel is pure, so what it decides is tested without a terminal: which identity
still needs a read, which answer is dropped, that a failure is logged once and told
without its cause, and what a reset forgets. The view that runs it is tested in
``test_tui_instrument_view``.
"""

from __future__ import annotations

import logging
from contextlib import contextmanager
from typing import Any

import pytest

from fund.tui._views.instrument_detail import (
    DetailChannel,
    DetailIdentity,
    DetailStatus,
    detail_note,
    make_detail_read,
)
from fund.tui._views.table_failures import FailureLog

_LOGGER = "fund.tui.views"
_FIRST = DetailIdentity("AAA", "overview", "article-1")
_SECOND = DetailIdentity("AAA", "overview", "article-2")
_OTHER_SYMBOL = DetailIdentity("BBB", "overview", "article-1")


class _DriverError(Exception):
    pgcode = "57014"


def _channel() -> DetailChannel:
    return DetailChannel("n", FailureLog(action="read detail", subject="instrument"))


def _messages(caplog: pytest.LogCaptureFixture) -> list[str]:
    return [r.getMessage() for r in caplog.records if r.name == _LOGGER]


def test_a_fresh_channel_wants_every_identity() -> None:
    channel = _channel()

    assert channel.wants(_FIRST)
    assert channel.wants(_SECOND)
    assert channel.requested is None
    assert channel.held is None
    assert channel.failed is None


def test_an_identity_that_was_asked_for_is_not_wanted_again() -> None:
    channel = _channel()

    channel.begin(_FIRST)

    assert not channel.wants(_FIRST)
    assert channel.wants(_SECOND)
    assert channel.wants(_OTHER_SYMBOL)


def test_a_current_answer_is_painted_and_held() -> None:
    channel = _channel()
    request = channel.begin(_FIRST)

    outcome = channel.accept(request, _FIRST, "the body", current=_FIRST)

    assert outcome.status is DetailStatus.PAINT
    assert outcome.value == "the body"
    assert channel.held == _FIRST
    assert channel.failed is None
    assert not channel.wants(_FIRST)


def test_an_answer_older_than_the_newest_read_is_dropped() -> None:
    channel = _channel()
    stale = channel.begin(_FIRST)
    channel.begin(_SECOND)

    outcome = channel.accept(stale, _FIRST, "the body", current=_SECOND)

    assert outcome.status is DetailStatus.STALE
    assert channel.held is None
    assert channel.requested == _SECOND


def test_an_answer_for_a_selection_that_moved_on_is_dropped_and_asked_for_again() -> (
    None
):
    channel = _channel()
    request = channel.begin(_FIRST)

    outcome = channel.accept(request, _FIRST, "the body", current=_SECOND)

    assert outcome.status is DetailStatus.STALE
    assert channel.held is None
    # Without this the user coming back to the first selection would wait for a read
    # that was thrown away.
    assert channel.wants(_FIRST)


def test_an_answer_with_no_detail_wanted_any_more_is_dropped() -> None:
    channel = _channel()
    request = channel.begin(_FIRST)

    outcome = channel.accept(request, _FIRST, "the body", current=None)

    assert outcome.status is DetailStatus.STALE
    assert channel.held is None


def test_a_failure_is_told_and_is_not_asked_for_again_by_itself() -> None:
    channel = _channel()
    request = channel.begin(_FIRST)

    outcome = channel.accept(request, _FIRST, RuntimeError("boom"), current=_FIRST)

    assert outcome.status is DetailStatus.FAILED
    assert outcome.value is None
    assert channel.failed == _FIRST
    assert not channel.wants(_FIRST)


def test_a_later_success_clears_the_failure() -> None:
    channel = _channel()
    channel.accept(channel.begin(_FIRST), _FIRST, RuntimeError("boom"), current=_FIRST)

    channel.accept(channel.begin(_SECOND), _SECOND, "the body", current=_SECOND)

    assert channel.failed is None
    assert channel.held == _SECOND


def test_a_failure_is_logged_once_for_the_same_cause(caplog) -> None:
    channel = _channel()
    with caplog.at_level(logging.WARNING, logger=_LOGGER):
        for _ in range(3):
            request = channel.begin(_FIRST)
            channel.accept(request, _FIRST, RuntimeError("boom"), current=_FIRST)
            channel.reset()

    assert len(_messages(caplog)) == 1
    assert "n AAA read detail failed" in _messages(caplog)[0]


def test_a_failure_is_logged_afresh_after_a_success(caplog) -> None:
    channel = _channel()
    with caplog.at_level(logging.WARNING, logger=_LOGGER):
        channel.accept(
            channel.begin(_FIRST), _FIRST, RuntimeError("boom"), current=_FIRST
        )
        channel.accept(channel.begin(_SECOND), _SECOND, "the body", current=_SECOND)
        channel.accept(
            channel.begin(_FIRST), _FIRST, RuntimeError("boom"), current=_FIRST
        )

    assert len(_messages(caplog)) == 2


def test_a_dropped_failure_is_still_logged(caplog) -> None:
    channel = _channel()
    stale = channel.begin(_FIRST)
    channel.begin(_SECOND)
    with caplog.at_level(logging.WARNING, logger=_LOGGER):
        outcome = channel.accept(stale, _FIRST, RuntimeError("boom"), current=_SECOND)

    assert outcome.status is DetailStatus.STALE
    assert channel.failed is None
    assert len(_messages(caplog)) == 1


def test_the_log_names_the_driver_and_never_a_statement_or_its_values(caplog) -> None:
    from sqlalchemy.exc import OperationalError

    channel = _channel()
    error = OperationalError(
        "SELECT secret FROM t WHERE token = :p", {"p": "hunter2"}, _DriverError("boom")
    )
    with caplog.at_level(logging.WARNING, logger=_LOGGER):
        channel.accept(channel.begin(_FIRST), _FIRST, error, current=_FIRST)

    logged = " ".join(_messages(caplog))
    assert "sqlstate 57014" in logged
    assert "hunter2" not in logged
    assert "SELECT" not in logged


def test_a_reset_forgets_every_identity_and_drops_a_read_still_out() -> None:
    channel = _channel()
    channel.accept(channel.begin(_FIRST), _FIRST, "the body", current=_FIRST)
    out = channel.begin(_SECOND)

    channel.reset()

    assert channel.requested is None
    assert channel.held is None
    assert channel.failed is None
    assert channel.wants(_FIRST)
    assert channel.accept(out, _SECOND, "x", current=_SECOND).status is (
        DetailStatus.STALE
    )


def test_a_reset_does_not_log_the_same_fault_again(caplog) -> None:
    channel = _channel()
    with caplog.at_level(logging.WARNING, logger=_LOGGER):
        channel.accept(
            channel.begin(_FIRST), _FIRST, RuntimeError("down"), current=_FIRST
        )
        channel.reset()
        channel.accept(
            channel.begin(_FIRST), _FIRST, RuntimeError("down"), current=_FIRST
        )

    assert len(_messages(caplog)) == 1


def test_the_note_names_what_could_not_be_read_and_never_a_cause() -> None:
    assert detail_note("the article") == "could not read the article; press Reload (r)"


@contextmanager
def _scope_recording(events: list[str]):
    events.append("open")
    try:
        yield "session"
    finally:
        events.append("close")


def test_the_read_runs_inside_the_session_scope_with_the_symbol_and_the_key() -> None:
    events: list[str] = []
    seen: list[tuple[Any, str, Any]] = []

    def read(session: Any, symbol: str, key: Any) -> str:
        events.append("read")
        seen.append((session, symbol, key))
        return "the body"

    answer = make_detail_read(7, _FIRST, lambda: _scope_recording(events), read)()

    assert answer.request == 7
    assert answer.identity == _FIRST
    assert answer.outcome == "the body"
    assert seen == [("session", "AAA", "article-1")]
    assert events == ["open", "read", "close"]


def test_a_read_that_raises_comes_back_as_its_exception() -> None:
    events: list[str] = []
    error = RuntimeError("boom")

    def read(session: Any, symbol: str, key: Any) -> str:
        raise error

    answer = make_detail_read(3, _FIRST, lambda: _scope_recording(events), read)()

    assert answer.outcome is error
    assert events == ["open", "close"]
