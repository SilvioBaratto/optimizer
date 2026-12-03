"""``portopt <job> --detach``: ask the scheduler to run a data job, then return.

The host writes one ``background_jobs`` request row through the repository, waits a
few seconds for the scheduler's poller to claim it and prints one line. The poller's
part is played by the tests: the injected ``sleep`` claims or settles the row, so no
test waits and no child process starts. The sessions come from a private in-memory
SQLite engine that drops whatever the code under test did not commit, which is what
``database_manager.get_session`` does on exit.
"""

from __future__ import annotations

import logging
import re
import uuid
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from click.testing import Result
from portopt_db.config import DbConfig
from portopt_db.data_job_requests import RequestRecord
from portopt_db.data_jobs import DATA_JOB_NAMES
from portopt_db.engine import DatabaseManager, summarize_db_error
from portopt_db.models import BackgroundJob, BackgroundJobError
from portopt_db.repositories.jobs import DataJobRequestRepository
from portopt_db.resilience import DatabaseUnavailableError
from sqlalchemy import create_engine, text
from sqlalchemy.exc import InterfaceError, OperationalError, ProgrammingError
from sqlalchemy.orm import Session, sessionmaker
from sqlalchemy.pool import StaticPool
from typer.testing import CliRunner

from app import cli, data_detach
from app import database as app_database
from app.services.jobs import scheduler

pytestmark = pytest.mark.criterion("REQ-ING-051")

_LOGGER = "app.data_detach"
_ENGINE_LOGGER = "portopt_db.engine"
_JOB = "fx"
_ID_LENGTH = 8
_STARTED = (
    "{name}: started in the scheduler (request {short}). "
    "Follow it in the cockpit's Data view.\n"
)
_NOT_PICKED_UP = (
    "{name}: the scheduler did not pick the request up within {seconds} s. "
    "Is it running? Check `portopt status`.\n"
)
_UNREACHABLE = "{name}: the database is not reachable\n"
_OUTCOME_UNREADABLE = (
    "{name}: the request was written but its outcome could not be read; "
    "check `portopt status`.\n"
)
_NO_MESSAGE = "the request failed; see the scheduler log"
_SLOT_TAKEN = "A job is already in progress (id=abc)"
_EXPIRED = "expired: the scheduler did not pick this request up within 120 s"
_MAX_AGE_SECONDS = 120
_DEFAULT_POLL_SECONDS = 1.0
_DEFAULT_WAIT_SECONDS = 15
_CONNECTION_DETAIL = 'connection to server at "10.1.2.3", port 5432 failed'
_CIRCUIT_DETAIL = "the database circuit breaker is open"
_MISSING_TABLE_DETAIL = 'relation "background_jobs" does not exist'
_CLOSED_DETAIL = "connection already closed"
_CHILD_LINE = "daily-events: Invalid --backfill range"
_MODE_REFUSAL = "Mode must be one of: incremental, full."
_BAD_MODE_ARGS = {"mode": "sideways"}
_DAILY_EVENTS_RANGE = "2026-01-01:2026-01-31"

_FAULT_CASES = [
    pytest.param(DatabaseUnavailableError(_CIRCUIT_DETAIL), id="breaker-open"),
    pytest.param(
        OperationalError("SELECT 1", {}, Exception(_CONNECTION_DETAIL)),
        id="operational-error",
    ),
    pytest.param(
        ProgrammingError("SELECT 1", {}, Exception(_MISSING_TABLE_DETAIL)),
        id="programming-error",
    ),
    pytest.param(
        InterfaceError("SELECT 1", {}, Exception(_CLOSED_DETAIL)),
        id="interface-error",
    ),
]


def _short(request_id: uuid.UUID) -> str:
    return str(request_id)[:_ID_LENGTH]


def _raising(error: Exception) -> Callable[..., None]:
    def raise_it(*_args: object, **_kwargs: object) -> None:
        raise error

    return raise_it


@dataclass
class Store:
    """The request table, the poller's moves on it and the faults the test arms."""

    sessions: sessionmaker[Session]
    calls: int = 0
    faults: dict[int, Exception] = field(default_factory=dict)

    @contextmanager
    def get_session(self) -> Iterator[Session]:
        """Open a session the way ``database_manager`` does: no commit on exit.

        Like the engine, it refuses an open breaker before any session exists and
        without a log, and logs at ERROR whatever exception leaves the body, which
        is the record a person sees on the terminal next to the command's own line.
        """
        self.calls += 1
        error = self.faults.get(self.calls)
        # The None test is explicit so the narrowing survives a pyright run that
        # cannot resolve the error class (no project venv).
        if error is not None and isinstance(error, DatabaseUnavailableError):
            raise error
        session = self.sessions()
        if error is not None:
            session.execute = _raising(error)  # type: ignore[method-assign]
        try:
            yield session
        except Exception as exc:
            logging.getLogger(_ENGINE_LOGGER).error(
                "Database error: %s", summarize_db_error(exc)
            )
            session.rollback()
            raise
        finally:
            session.close()

    def fail_call(self, number: int, error: Exception) -> None:
        """Make the ``number``-th use of ``get_session`` fail with ``error``.

        An open breaker is raised on entry; any other error is raised by the first
        statement the caller runs in the session.
        """
        self.faults[number] = error

    def submit(self, name: str) -> uuid.UUID:
        """Leave a request, as another requester would, and commit it."""
        with self.sessions() as session:
            request_id = DataJobRequestRepository(session).submit(
                name, {}, requested_by="test"
            )
            session.commit()
        return request_id

    def claim(self, *, later_by: timedelta = timedelta(0)) -> uuid.UUID | None:
        """Play the poller taking the oldest waiting request.

        A ``later_by`` past the maximum age makes the poller expire the waiting
        request instead, so nothing is claimed.
        """
        with self.sessions() as session:
            claimed = DataJobRequestRepository(session).claim_next(
                now=datetime.now(timezone.utc) + later_by,
                max_age_seconds=_MAX_AGE_SECONDS,
                worker_host="test",
                worker_pid=1,
            )
            session.commit()
        return claimed.id if claimed is not None else None

    def finish(self, request_id: uuid.UUID, *, ok: bool, message: str) -> None:
        """Play the poller recording how the child ended."""
        with self.sessions() as session:
            DataJobRequestRepository(session).finish(
                request_id, ok=ok, message=message, now=datetime.now(timezone.utc)
            )
            session.commit()

    def requests(self) -> list[RequestRecord]:
        """Read the newest request of each job through a fresh session."""
        with self.sessions() as session:
            repository = DataJobRequestRepository(session)
            return list(repository.latest_by_name().values())

    def only_request(self) -> RequestRecord:
        """Return the one request that exists."""
        (request,) = self.requests()
        return request


@pytest.fixture
def store(monkeypatch: pytest.MonkeyPatch) -> Iterator[Store]:
    """A private in-memory request table, installed as the CLI's session source."""
    engine = create_engine(
        "sqlite://",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    for model in (BackgroundJob, BackgroundJobError):
        model.__table__.create(engine)  # type: ignore[attr-defined]
    created = Store(sessions=sessionmaker(bind=engine))
    monkeypatch.setattr(
        data_detach.database_manager, "get_session", created.get_session
    )
    yield created
    engine.dispose()


class Poller:
    """An injected ``sleep`` that records the waits and plays the scheduler's poller.

    The first call runs the first scripted move, the second call the second, and so
    on; a call past the script only records the wait.
    """

    def __init__(self, *moves: Callable[[], None]) -> None:
        self.sleeps: list[float] = []
        self._moves = list(moves)

    def __call__(self, seconds: float) -> None:
        self.sleeps.append(seconds)
        if self._moves:
            self._moves.pop(0)()


def _claims(store: Store) -> Callable[[], None]:
    def move() -> None:
        store.claim()

    return move


def _claims_and_finishes(store: Store, *, ok: bool, message: str) -> Callable[[], None]:
    def move() -> None:
        claimed = store.claim()
        assert claimed is not None
        store.finish(claimed, ok=ok, message=message)

    return move


def _expires(store: Store) -> Callable[[], None]:
    def move() -> None:
        store.claim(later_by=timedelta(seconds=_MAX_AGE_SECONDS + 1))

    return move


def _warnings(caplog: pytest.LogCaptureFixture) -> list[logging.LogRecord]:
    return [r for r in caplog.records if r.levelno >= logging.WARNING]


def _only_warning(caplog: pytest.LogCaptureFixture) -> str:
    records = _warnings(caplog)
    assert len(records) == 1, [(r.name, r.getMessage()) for r in records]
    assert records[0].name == _LOGGER
    return records[0].getMessage()


def _debug_messages(caplog: pytest.LogCaptureFixture) -> list[str]:
    return [
        r.getMessage()
        for r in caplog.records
        if r.name == _LOGGER and r.levelno == logging.DEBUG
    ]


def test_a_started_request_prints_started_and_returns_true(
    store: Store, capsys: pytest.CaptureFixture[str]
) -> None:
    """Validates data_detach.request_detached: a request the poller claims is
    reported as started on stdout with its short id, the call returns True, and the
    row is committed under the requester ``portopt``."""
    poller = Poller(_claims(store))

    started = data_detach.request_detached(_JOB, {}, sleep=poller)

    request = store.only_request()
    captured = capsys.readouterr()
    assert started is True
    assert captured.out == _STARTED.format(name=_JOB, short=_short(request.id))
    assert captured.err == ""
    assert (request.name, request.status, request.requested_by) == (
        _JOB,
        "running",
        "portopt",
    )
    assert poller.sleeps == [_DEFAULT_POLL_SECONDS]


def test_a_request_that_already_completed_counts_as_started(
    store: Store, capsys: pytest.CaptureFixture[str]
) -> None:
    """Validates data_detach.request_detached: a job so quick that the first poll
    already finds it completed is reported as started, not as a failure."""
    poller = Poller(_claims_and_finishes(store, ok=True, message="done"))

    assert data_detach.request_detached(_JOB, {}, sleep=poller) is True

    request = store.only_request()
    assert request.status == "completed"
    assert capsys.readouterr().out == _STARTED.format(
        name=_JOB, short=_short(request.id)
    )


def test_the_request_stores_the_arguments_it_was_given(store: Store) -> None:
    """Validates data_detach.request_detached: the arguments are validated and stored
    on the row, so the poller starts the job with the same values."""
    poller = Poller(_claims(store))
    args = {"mode": "full", "period": "10y", "workers": 6}

    data_detach.request_detached("yfinance", args, sleep=poller)

    assert store.only_request().args == args


def test_a_refused_request_prints_the_poller_message_and_returns_false(
    store: Store,
    capsys: pytest.CaptureFixture[str],
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Validates data_detach.request_detached: a request the poller fails is
    reported on stderr with the stored message as it stands, the call returns False
    and one WARNING names the job and the request id while the message itself is
    logged at DEBUG only."""
    poller = Poller(_claims_and_finishes(store, ok=False, message=_SLOT_TAKEN))

    with caplog.at_level(logging.DEBUG):
        started = data_detach.request_detached("yfinance", {}, sleep=poller)

    captured = capsys.readouterr()
    request = store.only_request()
    assert started is False
    assert captured.out == ""
    assert captured.err == f"yfinance: {_SLOT_TAKEN}\n"
    warning = _only_warning(caplog)
    assert "yfinance" in warning
    assert str(request.id) in warning
    assert _SLOT_TAKEN not in warning
    assert any(_SLOT_TAKEN in message for message in _debug_messages(caplog))


@pytest.mark.parametrize(
    ("job", "stored", "printed"),
    [
        ("daily-events", _CHILD_LINE, _CHILD_LINE),
        ("fx", "fxrates is down", "fx: fxrates is down"),
    ],
    ids=["child-line-already-prefixed", "name-only-starts-the-text"],
)
def test_a_failed_message_is_prefixed_with_the_job_only_once(
    store: Store,
    capsys: pytest.CaptureFixture[str],
    job: str,
    stored: str,
    printed: str,
) -> None:
    """Validates data_detach.request_detached: the child's own ``<job>: <text>`` line
    is printed as stored, so the job name is not doubled, while a message that only
    begins with the job's letters still gets the prefix."""
    poller = Poller(_claims_and_finishes(store, ok=False, message=stored))

    assert data_detach.request_detached(job, {}, sleep=poller) is False

    assert capsys.readouterr().err == f"{printed}\n"


def test_a_request_the_poller_expired_prints_the_expiry_message(
    store: Store, capsys: pytest.CaptureFixture[str]
) -> None:
    """Validates data_detach.request_detached: the expiry the repository records for
    a request nobody took reaches the person as the stored message."""
    poller = Poller(_expires(store))

    assert data_detach.request_detached(_JOB, {}, sleep=poller) is False

    assert capsys.readouterr().err == f"{_JOB}: {_EXPIRED}\n"


def test_a_failed_request_with_no_message_still_says_it_failed(
    store: Store, capsys: pytest.CaptureFixture[str]
) -> None:
    """Validates data_detach.request_detached: a failed row that carries no text
    prints a generic failure line rather than an empty one."""
    poller = Poller(_claims_and_finishes(store, ok=False, message=""))

    assert data_detach.request_detached(_JOB, {}, sleep=poller) is False

    assert capsys.readouterr().err == f"{_JOB}: {_NO_MESSAGE}\n"


def test_a_second_request_while_one_is_pending_is_refused(
    store: Store,
    capsys: pytest.CaptureFixture[str],
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Validates data_detach.request_detached: a job that already has a pending
    request is refused at once, naming that request, with nothing written and no
    wait, and a WARNING records the refusal."""
    existing = store.submit(_JOB)
    poller = Poller()

    with caplog.at_level(logging.WARNING, logger=_LOGGER):
        started = data_detach.request_detached(_JOB, {}, sleep=poller)

    captured = capsys.readouterr()
    assert started is False
    assert captured.out == ""
    assert (
        captured.err
        == f"{_JOB}: a request is already pending (id {_short(existing)})\n"
    )
    assert [request.id for request in store.requests()] == [existing]
    assert poller.sleeps == []
    assert str(existing) in _only_warning(caplog)


def test_a_request_while_one_is_running_is_refused(
    store: Store, capsys: pytest.CaptureFixture[str]
) -> None:
    """Validates data_detach.request_detached: a job whose request the poller already
    started is refused with the status ``running`` and the id of that request."""
    existing = store.submit(_JOB)
    store.claim()

    assert data_detach.request_detached(_JOB, {}, sleep=Poller()) is False

    assert capsys.readouterr().err == (
        f"{_JOB}: a request is already running (id {_short(existing)})\n"
    )


def test_no_verdict_within_the_wait_returns_false_and_names_the_scheduler(
    store: Store,
    capsys: pytest.CaptureFixture[str],
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Validates data_detach.request_detached: when the row is still pending at the
    end of the wait the call returns False, tells the person the scheduler did not
    pick it up, leaves the row pending for the poller to expire and logs a WARNING
    with the request id."""
    poller = Poller()

    with caplog.at_level(logging.WARNING, logger=_LOGGER):
        started = data_detach.request_detached(
            _JOB, {}, wait_seconds=3.0, poll_seconds=1.0, sleep=poller
        )

    captured = capsys.readouterr()
    request = store.only_request()
    assert started is False
    assert captured.out == ""
    assert captured.err == _NOT_PICKED_UP.format(name=_JOB, seconds=3)
    assert poller.sleeps == [1.0, 1.0, 1.0]
    assert request.status == "pending"
    assert str(request.id) in _only_warning(caplog)


@pytest.mark.usefixtures("store")
def test_the_default_wait_is_fifteen_seconds(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Validates data_detach.request_detached: with no wait given the call polls for
    15 seconds before it gives up, and says so."""
    poller = Poller()

    assert data_detach.request_detached(_JOB, {}, sleep=poller) is False

    assert sum(poller.sleeps) == _DEFAULT_WAIT_SECONDS
    assert capsys.readouterr().err == _NOT_PICKED_UP.format(
        name=_JOB, seconds=_DEFAULT_WAIT_SECONDS
    )


def test_a_non_positive_poll_interval_is_refused_before_anything_is_written(
    store: Store,
) -> None:
    """Validates data_detach.request_detached: an interval that could never reach the
    end of the wait is a programming error, raised before the request is written."""
    with pytest.raises(ValueError, match="poll_seconds"):
        data_detach.request_detached(_JOB, {}, poll_seconds=0.0, sleep=Poller())

    assert store.requests() == []


def test_a_bad_argument_is_refused_before_anything_is_written(
    store: Store,
    capsys: pytest.CaptureFixture[str],
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Validates data_detach.request_detached: an argument the job table refuses is
    reported with the table's own message, nothing is written, there is no wait and
    one WARNING records the refusal without repeating that message, which goes to
    DEBUG."""
    poller = Poller()

    with caplog.at_level(logging.DEBUG):
        started = data_detach.request_detached("yfinance", _BAD_MODE_ARGS, sleep=poller)

    captured = capsys.readouterr()
    assert started is False
    assert captured.out == ""
    assert captured.err == f"yfinance: {_MODE_REFUSAL}\n"
    assert store.requests() == []
    assert poller.sleeps == []
    warning = _only_warning(caplog)
    assert "yfinance" in warning
    assert _MODE_REFUSAL not in warning
    assert any(_MODE_REFUSAL in message for message in _debug_messages(caplog))


@pytest.mark.parametrize(
    ("job", "args", "occupied", "detail"),
    [
        (_JOB, {}, True, "pending"),
        ("yfinance", _BAD_MODE_ARGS, False, _MODE_REFUSAL),
    ],
    ids=["already-active", "invalid-argument"],
)
def test_a_refusal_never_reaches_the_engines_session_error_log(
    store: Store,
    caplog: pytest.LogCaptureFixture,
    job: str,
    args: dict[str, object],
    occupied: bool,
    detail: str,
) -> None:
    """Validates data_detach.request_detached: a refusal is settled inside the
    session, so the engine logs nothing and the only record at WARNING or above is
    the command's own, which holds no detail. Left to escape the session, the refusal
    would add an ERROR line to the terminal next to the printed one."""
    if occupied:
        store.submit(job)

    with caplog.at_level(logging.DEBUG):
        data_detach.request_detached(job, args, sleep=Poller())

    assert [record.name for record in _warnings(caplog)] == [_LOGGER]
    assert [r for r in caplog.records if r.name == _ENGINE_LOGGER] == []
    assert detail not in _only_warning(caplog)
    assert any(detail in message for message in _debug_messages(caplog))


def _assert_fault_logged_once(
    caplog: pytest.LogCaptureFixture, error: Exception
) -> str:
    """Check the records a database fault leaves and return the command's WARNING.

    The engine adds one ERROR of its own for a fault inside a session (never for an
    open breaker); the command adds one WARNING without the driver's text and keeps
    that text at DEBUG.
    """
    engine_records = 0 if isinstance(error, DatabaseUnavailableError) else 1
    names = sorted(record.name for record in _warnings(caplog))
    assert names == sorted([_LOGGER] + [_ENGINE_LOGGER] * engine_records)
    warning = next(r for r in _warnings(caplog) if r.name == _LOGGER).getMessage()
    driver_text = str(getattr(error, "orig", error))
    assert driver_text not in warning
    assert any(driver_text in message for message in _debug_messages(caplog))
    return warning


@pytest.mark.parametrize("error", _FAULT_CASES)
class TestDatabaseFaults:
    """A database fault is one fixed line, with the driver's text kept off the terminal."""

    def test_it_is_reported_when_the_request_is_not_written(
        self,
        store: Store,
        capsys: pytest.CaptureFixture[str],
        caplog: pytest.LogCaptureFixture,
        error: Exception,
    ) -> None:
        """Validates data_detach.request_detached: a database fault before the
        request is written prints the fixed line without the driver's text, returns
        False, writes nothing and logs one WARNING of its own, the text going to
        DEBUG."""
        store.fail_call(1, error)

        with caplog.at_level(logging.DEBUG):
            started = data_detach.request_detached(_JOB, {}, sleep=Poller())

        captured = capsys.readouterr()
        assert started is False
        assert captured.out == ""
        assert captured.err == _UNREACHABLE.format(name=_JOB)
        _assert_fault_logged_once(caplog, error)
        assert store.requests() == []

    def test_it_is_reported_apart_when_the_outcome_cannot_be_read(
        self,
        store: Store,
        capsys: pytest.CaptureFixture[str],
        caplog: pytest.LogCaptureFixture,
        error: Exception,
    ) -> None:
        """Validates data_detach.request_detached: a database fault on a poll, after
        the request was written, prints the line that says the request exists and its
        outcome is unknown, returns False, leaves the row pending and names the
        request id in its one WARNING."""
        store.fail_call(2, error)

        with caplog.at_level(logging.DEBUG):
            started = data_detach.request_detached(_JOB, {}, sleep=Poller())

        captured = capsys.readouterr()
        request = store.only_request()
        assert started is False
        assert captured.out == ""
        assert captured.err == _OUTCOME_UNREADABLE.format(name=_JOB)
        assert request.status == "pending"
        assert str(request.id) in _assert_fault_logged_once(caplog, error)


# --- the --detach option of the twelve job commands --------------------------------

runner = CliRunner()

# Each job: the arguments that follow its name, and the request the command builds.
# add-instrument has no counterpart: it claims no job slot and takes no --detach.
_DETACH_REQUESTS: dict[str, tuple[list[str], dict[str, object] | None]] = {
    "daily": ([], {}),
    "refetch-all": ([], {}),
    "universe": ([], {}),
    "yfinance": (["--mode", "full"], {"mode": "full", "period": "5y"}),
    "fx": ([], {}),
    "fred": ([], {"incremental": True}),
    "news": ([], {}),
    "market-structure": ([], {}),
    "calendars": ([], {}),
    "market-summary": ([], {}),
    "options": ([], {}),
    "daily-events": ([], {}),
    "add-instrument": (["VWCE.DE"], None),
}


@pytest.fixture
def fake_request(monkeypatch: pytest.MonkeyPatch) -> MagicMock:
    """Replace the request channel and both boots, so a command reaches only its option."""
    fake = MagicMock(return_value=True)
    monkeypatch.setattr(cli, "request_detached", fake)
    monkeypatch.setattr(cli, "_boot", lambda: None)
    monkeypatch.setattr(cli, "_boot_detach_logging", lambda: None)
    monkeypatch.setattr(cli, "init_db", lambda: None)
    return fake


@pytest.fixture
def steps(monkeypatch: pytest.MonkeyPatch) -> dict[str, MagicMock]:
    """Replace every ``run_*`` step of the scheduler, and the backfill, by a mock."""
    replaced: dict[str, MagicMock] = {}
    for name in dir(scheduler):
        if name.startswith("run_") and callable(getattr(scheduler, name)):
            replaced[name] = MagicMock(return_value=True)
            monkeypatch.setattr(scheduler, name, replaced[name])
    replaced["_run_daily_events_backfill"] = MagicMock(return_value=True)
    monkeypatch.setattr(
        cli, "_run_daily_events_backfill", replaced["_run_daily_events_backfill"]
    )
    return replaced


def test_the_requests_table_covers_every_data_job() -> None:
    """Validates portopt_db.data_jobs.DATA_JOB_NAMES: the table above lists each of
    the 13 data jobs in the job table's order, so a job added to that table cannot
    escape the detach tests."""
    assert tuple(_DETACH_REQUESTS) == DATA_JOB_NAMES


@pytest.mark.parametrize("command", _DETACH_REQUESTS)
def test_each_job_command_has_a_detach_option_except_add_instrument(
    fake_request: MagicMock, command: str
) -> None:
    """Validates cli.app: each of the 12 job commands accepts ``--detach`` and hands
    its name and arguments to the request channel once; ``add-instrument`` refuses
    the option and requests nothing."""
    argv, expected = _DETACH_REQUESTS[command]

    result = runner.invoke(cli.app, [command, *argv, "--detach"])

    if expected is None:
        assert result.exit_code == 2
        fake_request.assert_not_called()
    else:
        assert result.exit_code == 0, result.output
        fake_request.assert_called_once_with(command, expected)


def test_yfinance_sends_the_workers_only_when_they_were_typed(
    fake_request: MagicMock,
) -> None:
    """Validates cli.yfinance: ``--workers`` joins the request only when the person
    typed it, so the host's own default never overrides the scheduler container's."""
    runner.invoke(cli.app, ["yfinance", "--detach", "--mode", "full", "--workers", "6"])

    fake_request.assert_called_once_with(
        "yfinance", {"mode": "full", "period": "5y", "workers": 6}
    )


def test_yfinance_sends_the_period_it_was_given(fake_request: MagicMock) -> None:
    """Validates cli.yfinance: the period typed with ``--detach`` reaches the request
    unchanged."""
    runner.invoke(cli.app, ["yfinance", "--detach", "--period", "10y"])

    fake_request.assert_called_once_with(
        "yfinance", {"mode": "incremental", "period": "10y"}
    )


def test_a_period_yfinance_would_reject_is_refused_before_a_request_is_made(
    fake_request: MagicMock,
) -> None:
    """Validates cli.yfinance: the option's own check still runs with ``--detach``,
    so a malformed period is a usage error and nothing is requested."""
    result = runner.invoke(cli.app, ["yfinance", "--detach", "--period", "5yrs"])

    assert result.exit_code == 2
    fake_request.assert_not_called()


@pytest.mark.parametrize(
    ("argv", "expected"),
    [
        (["--no-incremental"], {"incremental": False}),
        (["--incremental"], {"incremental": True}),
    ],
    ids=["no-incremental", "incremental"],
)
def test_fred_sends_the_incremental_choice(
    fake_request: MagicMock, argv: list[str], expected: dict[str, object]
) -> None:
    """Validates cli.fred: both spellings of the incremental option reach the
    request as a boolean."""
    runner.invoke(cli.app, ["fred", "--detach", *argv])

    fake_request.assert_called_once_with("fred", expected)


@pytest.mark.parametrize(
    ("argv", "expected"),
    [
        (
            ["--backfill", _DAILY_EVENTS_RANGE],
            {"backfill": _DAILY_EVENTS_RANGE, "force": False},
        ),
        (
            ["--backfill", _DAILY_EVENTS_RANGE, "--force"],
            {"backfill": _DAILY_EVENTS_RANGE, "force": True},
        ),
        (["--force"], {}),
    ],
    ids=["backfill", "backfill-force", "force-alone"],
)
def test_daily_events_sends_a_backfill_only_when_one_was_given(
    fake_request: MagicMock, argv: list[str], expected: dict[str, object]
) -> None:
    """Validates cli.daily_events: the range and ``--force`` travel together, and
    ``--force`` without a range is dropped as it is on a local run."""
    runner.invoke(cli.app, ["daily-events", "--detach", *argv])

    fake_request.assert_called_once_with("daily-events", expected)


@pytest.mark.parametrize("started", [True, False], ids=["started", "not-started"])
def test_the_exit_status_follows_the_request(
    fake_request: MagicMock, started: bool
) -> None:
    """Validates cli.app: ``--detach`` exits 0 when the request was started and 1
    when it was not, so a script can gate on it."""
    fake_request.return_value = started

    result = runner.invoke(cli.app, ["fx", "--detach"])

    assert result.exit_code == (0 if started else 1)


@pytest.mark.parametrize(
    "argv",
    [
        [command, *arguments]
        for command, (arguments, expected) in _DETACH_REQUESTS.items()
        if expected is not None
    ]
    + [["daily-events", "--backfill", _DAILY_EVENTS_RANGE]],
    ids=" ".join,
)
def test_detach_never_runs_the_step_locally(
    fake_request: MagicMock, steps: dict[str, MagicMock], argv: list[str]
) -> None:
    """Validates cli.app: a command typed with ``--detach`` only asks the scheduler,
    so none of the scheduler's steps, and not the backfill, runs in this process."""
    result = runner.invoke(cli.app, [*argv, "--detach"])

    assert result.exit_code == 0, result.output
    fake_request.assert_called_once()
    assert [name for name, step in steps.items() if step.called] == []


def test_a_command_without_detach_still_runs_its_step(
    fake_request: MagicMock, steps: dict[str, MagicMock]
) -> None:
    """Validates cli.app: the new option changes nothing for a plain run, which
    still goes through the scheduler step and never asks for a request."""
    result = runner.invoke(cli.app, ["fx"])

    assert result.exit_code == 0
    steps["run_fx_step"].assert_called_once_with()
    fake_request.assert_not_called()


# --- what --detach prints at the default settings ----------------------------------

_STARTED_LINE = re.compile(
    r"fx: started in the scheduler \(request [0-9a-f]{8}\)\. "
    r"Follow it in the cockpit's Data view\.\n"
)
_WARNING_RECORD = re.compile(
    r"\S+ \S+ - app\.data_detach - WARNING - "
    r"data request fx (was not written: database fault|"
    r"\(request [0-9a-f-]{36}\) was written but its outcome could not be read)\n"
)
_DRIVER_TEXT = "unable to open database file"
_ENGINE_SESSION_LABEL = "Database connection error"
_INIT_FAILURE = "Database initialization failed"
_INIT_NOTE = "Initializing database system..."


@dataclass(frozen=True)
class _SqliteConfig(DbConfig):
    """``DbConfig`` whose connect args SQLite accepts (psycopg2 keys are not)."""

    def connect_args(self) -> dict[str, object]:
        return {}


@pytest.fixture
def console(monkeypatch: pytest.MonkeyPatch) -> Callable[[list[str]], Result]:
    """Return a runner of ``portopt`` commands that lets them log as in a terminal.

    pytest puts its own handlers on the root logger for the length of a test, and
    ``logging.basicConfig`` does nothing while the root has one, so the command's
    records would never reach the stream the runner captures. The returned function
    takes those handlers off for one invocation. LOG_LEVEL is pinned to its default so
    a shell's value cannot change what is asserted.
    """
    monkeypatch.setattr(cli.settings, "log_level", "INFO")

    def invoke(argv: list[str]) -> Result:
        root = logging.getLogger()
        handlers, level = root.handlers[:], root.level
        root.handlers = []
        try:
            return runner.invoke(cli.app, argv)
        finally:
            root.handlers = handlers
            root.setLevel(level)

    return invoke


def _use_database(monkeypatch: pytest.MonkeyPatch, url: str) -> DatabaseManager:
    """Make a real manager on ``url`` the one the CLI boots and opens sessions on."""
    manager = DatabaseManager(_SqliteConfig(url=url))
    monkeypatch.setattr(app_database, "database_manager", manager)
    monkeypatch.setattr(data_detach, "database_manager", manager)
    return manager


@pytest.fixture
def migrated_database(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> Iterator[Store]:
    """A real ``DatabaseManager`` on a SQLite file that holds the request table.

    The manager is the CLI's, so ``init_db`` and the sessions behave as they do
    against PostgreSQL, logs included. The returned store plays the poller.
    """
    url = f"sqlite:///{tmp_path / 'requests.sqlite'}"
    engine = create_engine(url)
    for model in (BackgroundJob, BackgroundJobError):
        model.__table__.create(engine)  # type: ignore[attr-defined]
    with engine.begin() as connection:
        connection.execute(text("CREATE TABLE alembic_version (version_num TEXT)"))
    manager = _use_database(monkeypatch, url)
    yield Store(sessions=sessionmaker(bind=engine))
    manager.close()
    engine.dispose()


@pytest.fixture
def unreachable_database(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> Iterator[DatabaseManager]:
    """A real ``DatabaseManager`` whose database file cannot be opened."""
    url = f"sqlite:///{tmp_path / 'no-such-directory' / 'requests.sqlite'}"
    manager = _use_database(monkeypatch, url)
    yield manager
    manager.close()


def _record_and_line(result: Result) -> tuple[str, str]:
    """Split stderr into the command's WARNING record and its one printed line."""
    lines = result.stderr.splitlines(keepends=True)
    assert len(lines) == 2, result.stderr
    record, line = lines
    return record, line


def _scheduler_claims(monkeypatch: pytest.MonkeyPatch, store: Store) -> None:
    """Make the command's request wait for a poller that claims it at the first poll."""
    real = data_detach.request_detached
    poller = Poller(_claims(store))
    monkeypatch.setattr(
        cli, "request_detached", lambda name, args: real(name, args, sleep=poller)
    )


@pytest.mark.criterion("REQ-ING-051")
def test_a_started_detach_prints_its_one_line_and_nothing_else(
    console: Callable[[list[str]], Result],
    migrated_database: Store,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Validates cli.fx --detach: at the default settings a started request prints
    the one started line on stdout and nothing on stderr, although the boot
    initialises a real database that logs at INFO."""
    _scheduler_claims(monkeypatch, migrated_database)

    result = console(["fx", "--detach"])

    assert result.exit_code == 0, result.output
    assert _STARTED_LINE.fullmatch(result.stdout)
    assert result.stderr == ""


@pytest.mark.criterion("REQ-ING-051")
@pytest.mark.parametrize(
    "development", [True, False], ids=["development", "production"]
)
def test_an_unreachable_database_prints_one_line_without_driver_text(
    console: Callable[[list[str]], Result],
    unreachable_database: DatabaseManager,
    monkeypatch: pytest.MonkeyPatch,
    development: bool,
) -> None:
    """Validates cli.fx --detach: with the database unreachable, in development
    (where the boot tolerates the fault) and in production (where it raises), stderr
    holds the command's one WARNING record and its one ``not reachable`` line, with no
    driver text, no traceback and none of the boot's own failure records."""
    monkeypatch.setattr(
        app_database, "settings", SimpleNamespace(is_development=development)
    )

    result = console(["fx", "--detach"])

    assert result.exit_code == 1
    assert result.stdout == ""
    record, line = _record_and_line(result)
    assert _WARNING_RECORD.fullmatch(record)
    assert line == _UNREACHABLE.format(name="fx")
    for forbidden in (_DRIVER_TEXT, "Traceback", _INIT_FAILURE, "no-such-directory"):
        assert forbidden not in result.stderr


@pytest.mark.criterion("REQ-ING-051")
def test_the_engines_session_error_stays_off_the_terminal(
    console: Callable[[list[str]], Result],
    store: Store,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Validates cli.fx --detach: the engine's ERROR record for a fault inside a
    session, which carries the driver's first message line, is not printed; the
    command's own WARNING record and line are."""
    monkeypatch.setattr(cli, "init_db", lambda: None)
    store.fail_call(2, OperationalError("SELECT 1", {}, Exception(_CONNECTION_DETAIL)))

    result = console(["fx", "--detach"])

    assert result.exit_code == 1
    record, line = _record_and_line(result)
    assert _WARNING_RECORD.fullmatch(record)
    assert line == _OUTCOME_UNREADABLE.format(name="fx")
    assert _CONNECTION_DETAIL not in result.stderr


@pytest.mark.criterion("REQ-ING-051")
def test_debug_logging_keeps_the_boots_own_records(
    console: Callable[[list[str]], Result],
    migrated_database: Store,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Validates cli.fx --detach under LOG_LEVEL=DEBUG: the level set to diagnose
    keeps the database layer's records on the terminal."""
    monkeypatch.setattr(cli.settings, "log_level", "DEBUG")
    _scheduler_claims(monkeypatch, migrated_database)

    result = console(["fx", "--detach"])

    assert result.exit_code == 0, result.output
    assert _INIT_NOTE in result.stderr


@pytest.mark.criterion("REQ-ING-051")
def test_detach_never_takes_the_full_boot(
    fake_request: MagicMock, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Validates cli.fx --detach: the request path configures its own quiet logging
    and does not run the boot of a local run, which would configure yfinance and
    log at INFO."""
    boot = MagicMock()
    monkeypatch.setattr(cli, "_boot", boot)

    result = runner.invoke(cli.app, ["fx", "--detach"])

    assert result.exit_code == 0, result.output
    boot.assert_not_called()
