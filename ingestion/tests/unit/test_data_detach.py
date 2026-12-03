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
import uuid
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from unittest.mock import MagicMock

import pytest
from portopt_db.data_job_requests import RequestRecord
from portopt_db.data_jobs import DATA_JOB_NAMES
from portopt_db.models import BackgroundJob, BackgroundJobError
from portopt_db.repositories.jobs import DataJobRequestRepository
from portopt_db.resilience import DatabaseUnavailableError
from sqlalchemy import create_engine
from sqlalchemy.exc import OperationalError
from sqlalchemy.orm import Session, sessionmaker
from sqlalchemy.pool import StaticPool
from typer.testing import CliRunner

from app import cli, data_detach
from app.services.jobs import scheduler

pytestmark = pytest.mark.criterion("REQ-ING-051")

_LOGGER = "app.data_detach"
_JOB = "fx"
_ID_LENGTH = 8
_STARTED = (
    "{name}: started in the scheduler (request {short}). "
    "Follow it with `portopt status` or the Data view.\n"
)
_NOT_PICKED_UP = (
    "{name}: the scheduler did not pick the request up within {seconds} s. "
    "Is it running? Check `portopt status`.\n"
)
_UNREACHABLE = "{name}: the database is not reachable\n"
_NO_MESSAGE = "the request failed; see the scheduler log"
_SLOT_TAKEN = "A job is already in progress (id=abc)"
_EXPIRED = "expired: the scheduler did not pick this request up within 120 s"
_MAX_AGE_SECONDS = 120
_DEFAULT_POLL_SECONDS = 1.0
_DEFAULT_WAIT_SECONDS = 15
_CONNECTION_DETAIL = 'connection to server at "10.1.2.3", port 5432 failed'
_CIRCUIT_DETAIL = "the database circuit breaker is open"
_DAILY_EVENTS_RANGE = "2026-01-01:2026-01-31"


def _short(request_id: uuid.UUID) -> str:
    return str(request_id)[:_ID_LENGTH]


@dataclass
class Store:
    """The request table, the poller's moves on it and the faults the test arms."""

    sessions: sessionmaker[Session]
    calls: int = 0
    faults: dict[int, Exception] = field(default_factory=dict)

    @contextmanager
    def get_session(self) -> Iterator[Session]:
        """Open a session the way ``database_manager`` does: no commit on exit."""
        self.calls += 1
        if self.calls in self.faults:
            raise self.faults[self.calls]
        session = self.sessions()
        try:
            yield session
        except Exception:
            session.rollback()
            raise
        finally:
            session.close()

    def fail_call(self, number: int, error: Exception) -> None:
        """Make the ``number``-th use of ``get_session`` raise ``error``."""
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


def _only_warning(caplog: pytest.LogCaptureFixture) -> str:
    records = [r for r in caplog.records if r.levelno >= logging.WARNING]
    assert len(records) == 1, [r.getMessage() for r in records]
    return records[0].getMessage()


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
    and a WARNING names the job and the request id."""
    poller = Poller(_claims_and_finishes(store, ok=False, message=_SLOT_TAKEN))

    with caplog.at_level(logging.WARNING, logger=_LOGGER):
        started = data_detach.request_detached("yfinance", {}, sleep=poller)

    captured = capsys.readouterr()
    request = store.only_request()
    assert started is False
    assert captured.out == ""
    assert captured.err == f"yfinance: {_SLOT_TAKEN}\n"
    warning = _only_warning(caplog)
    assert "yfinance" in warning
    assert str(request.id) in warning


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


def test_the_default_wait_is_fifteen_seconds(
    store: Store, capsys: pytest.CaptureFixture[str]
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
    a WARNING records the refusal."""
    poller = Poller()

    with caplog.at_level(logging.WARNING, logger=_LOGGER):
        started = data_detach.request_detached(
            "yfinance", {"mode": "sideways"}, sleep=poller
        )

    captured = capsys.readouterr()
    assert started is False
    assert captured.out == ""
    assert captured.err == "yfinance: Mode must be one of: incremental, full.\n"
    assert store.requests() == []
    assert poller.sleeps == []
    assert "yfinance" in _only_warning(caplog)


@pytest.mark.parametrize(
    "error",
    [
        pytest.param(DatabaseUnavailableError(_CIRCUIT_DETAIL), id="breaker-open"),
        pytest.param(
            OperationalError("SELECT 1", {}, Exception(_CONNECTION_DETAIL)),
            id="operational-error",
        ),
    ],
)
class TestUnreachableDatabase:
    """A database that cannot be reached is one fixed line, with the detail logged."""

    def test_it_is_reported_when_the_request_is_written(
        self,
        store: Store,
        capsys: pytest.CaptureFixture[str],
        caplog: pytest.LogCaptureFixture,
        error: Exception,
    ) -> None:
        """Validates data_detach.request_detached: a database failure while the
        request is written prints the fixed line without the driver's text, returns
        False and logs the detail at WARNING for the operator."""
        store.fail_call(1, error)

        with caplog.at_level(logging.WARNING, logger=_LOGGER):
            started = data_detach.request_detached(_JOB, {}, sleep=Poller())

        captured = capsys.readouterr()
        assert started is False
        assert captured.out == ""
        assert captured.err == _UNREACHABLE.format(name=_JOB)
        assert str(error) in _only_warning(caplog)

    def test_it_is_reported_while_the_verdict_is_awaited(
        self,
        store: Store,
        capsys: pytest.CaptureFixture[str],
        caplog: pytest.LogCaptureFixture,
        error: Exception,
    ) -> None:
        """Validates data_detach.request_detached: a database failure on a poll,
        after the request was written, prints the same fixed line, returns False and
        logs the detail together with the request id."""
        store.fail_call(3, error)

        with caplog.at_level(logging.WARNING, logger=_LOGGER):
            started = data_detach.request_detached(_JOB, {}, sleep=Poller())

        captured = capsys.readouterr()
        request = store.only_request()
        assert started is False
        assert captured.err == _UNREACHABLE.format(name=_JOB)
        warning = _only_warning(caplog)
        assert str(error) in warning
        assert str(request.id) in warning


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
    """Replace the request channel and the boot, so a command reaches only its option."""
    fake = MagicMock(return_value=True)
    monkeypatch.setattr(cli, "request_detached", fake)
    monkeypatch.setattr(cli, "_boot", lambda: None)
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
    """Validates cli.app: the table above names each of the 13 data jobs, so a job
    added to the CLI cannot escape the detach tests."""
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
