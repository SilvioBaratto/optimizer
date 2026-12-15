"""The log of failed TABLE reads: one line for each table and cause, never a value."""

from __future__ import annotations

import logging

import pytest
from portopt_db.table_browser import TableRef

from fund.tui._views.table_failures import FailureLog, failure_cause

_LOGGER = "fund.tui.views"
_BARS = TableRef("public", "bars")
_OTHER = TableRef("public", "other")


def _messages(caplog: pytest.LogCaptureFixture) -> list[str]:
    return [r.getMessage() for r in caplog.records if r.name == _LOGGER]


@pytest.fixture
def log(caplog: pytest.LogCaptureFixture) -> FailureLog:
    caplog.set_level(logging.WARNING, logger=_LOGGER)
    return FailureLog()


def test_the_same_fault_on_the_same_table_is_logged_once(
    log: FailureLog, caplog: pytest.LogCaptureFixture
) -> None:
    for _ in range(3):
        log.record(_BARS, ConnectionError("down"))

    assert _messages(caplog) == ["table public.bars read failed: ConnectionError: down"]


def test_the_same_cause_on_another_table_is_logged_too(
    log: FailureLog, caplog: pytest.LogCaptureFixture
) -> None:
    log.record(_BARS, ConnectionError("down"))
    log.record(_OTHER, ConnectionError("down"))

    assert [m.split()[1] for m in _messages(caplog)] == ["public.bars", "public.other"]


def test_another_cause_on_the_same_table_is_logged_too(
    log: FailureLog, caplog: pytest.LogCaptureFixture
) -> None:
    log.record(_BARS, ConnectionError("down"))
    log.record(_BARS, TimeoutError("slow"))

    assert len(_messages(caplog)) == 2


def test_a_cleared_log_reports_the_same_fault_again(
    log: FailureLog, caplog: pytest.LogCaptureFixture
) -> None:
    log.record(_BARS, ConnectionError("down"))
    log.clear()
    log.record(_BARS, ConnectionError("down"))

    assert len(_messages(caplog)) == 2


def test_a_table_name_with_a_terminal_escape_is_logged_without_it(
    log: FailureLog, caplog: pytest.LogCaptureFixture
) -> None:
    log.record(TableRef("public", "ba\x1b[2Jd"), ConnectionError("down"))

    assert all("\x1b" not in message for message in _messages(caplog))


def test_another_subject_names_itself_and_is_logged_once_for_each_name(
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.WARNING, logger=_LOGGER)
    instruments = FailureLog(subject="instrument")

    for _ in range(3):
        instruments.record("sec AAA", ConnectionError("down"))
    instruments.record("sec BBB", ConnectionError("down"))

    assert _messages(caplog) == [
        "instrument sec AAA read failed: ConnectionError: down",
        "instrument sec BBB read failed: ConnectionError: down",
    ]


def test_a_name_given_as_text_is_logged_without_terminal_escapes(
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.WARNING, logger=_LOGGER)

    FailureLog(subject="instrument").record("sec A\x1b[2JB", ConnectionError("down"))

    assert all("\x1b" not in message for message in _messages(caplog))


def test_a_failure_with_a_driver_error_keeps_only_its_class_and_sqlstate() -> None:
    class DriverError(Exception):
        pgcode = "57014"

    class WrappedError(Exception):
        orig = DriverError("SELECT ... WHERE secret = 'hunter2'")

    cause = failure_cause(WrappedError("params: hunter2"))

    assert cause == "WrappedError: DriverError (sqlstate 57014)"
    assert "hunter2" not in cause
