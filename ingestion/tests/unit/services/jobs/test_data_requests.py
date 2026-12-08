"""The scheduler's data job request poller.

A request to start an ingestion data job is one ``background_jobs`` row. Each tick of
the poller settles the children it started, claims waiting requests while it has room
and starts each one as ``python -m app.cli <job> ...``. The row is untrusted input:
these tests drive hostile rows through the real repository on a SQLite file, with
``subprocess.Popen`` replaced by a scripted fake so no child ever runs.
"""

from __future__ import annotations

import io
import logging
import signal
import subprocess
import sys
import threading
import time
import uuid
from collections import deque
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock

import pytest
from portopt_db.data_job_requests import RequestRecord
from portopt_db.data_jobs import DATA_JOB_NAMES, request_job_type
from portopt_db.models import BackgroundJob, BackgroundJobError
from portopt_db.repositories.jobs import DataJobRequestRepository
from portopt_db.resilience import DatabaseUnavailableError
from sqlalchemy import create_engine, select
from sqlalchemy.orm import Session, sessionmaker

from app.config import settings
from app.repositories.jobs.background_job_repository import BackgroundJobRepository
from app.services.jobs import data_requests, scheduler
from app.services.universe import add_instrument as add_instrument_service

pytestmark = pytest.mark.criterion("REQ-ING-049")

_POPEN = "app.services.jobs.data_requests.subprocess.Popen"
# The real class, kept before any test replaces it: the one test that runs an actual
# child puts it back.
_REAL_POPEN = subprocess.Popen
_FAILED_COUNTER = "app.metrics.jobs_failed_total"
_STOPPED = "stopped: the scheduler is shutting down"
_GENERIC_FAILURE = "exited with status {status}; see the scheduler log"
_NOT_STARTED = "could not start the job; see the scheduler log"
_STEPS_MESSAGE = "finished; see the rows of its steps"
_COMPOSITE_JOBS = frozenset({"daily", "refetch-all"})
# The one job that has a required argument; the rest take none to start.
_VALID_ARGS: dict[str, dict[str, object]] = {
    "add-instrument": {"yahoo_ticker": "VWCE.DE"}
}
_WITHHELD = "last output withheld from the row: "
_POLLER_LABEL = "data_request:poller"
# Taken when the module loads, so a request made during a test is never older than the
# clock the poller reads, which would expire it before it is claimed.
_NOW = datetime.now(timezone.utc)
_TICK = timedelta(seconds=5)
_ORPHAN_LEASE_SECONDS = 300
_OVER_THE_SIZE_LIMIT = "x" * 5000


class FakeProcess:
    """A child whose exit, output and signal handling the test scripts."""

    def __init__(
        self,
        output: str = "",
        *,
        ignores_sigterm: bool = False,
        on_terminate: Callable[[], None] | None = None,
    ) -> None:
        self.stdout = io.StringIO(output)
        self.returncode: int | None = None
        self.signals: list[str] = []
        self._ignores_sigterm = ignores_sigterm
        self._on_terminate = on_terminate

    def exit_with(self, status: int) -> None:
        self.returncode = status

    def poll(self) -> int | None:
        return self.returncode

    def terminate(self) -> None:
        self.signals.append("terminate")
        if self._on_terminate is not None:
            self._on_terminate()
        if not self._ignores_sigterm:
            self.returncode = -signal.SIGTERM

    def kill(self) -> None:
        self.signals.append("kill")
        self.returncode = -signal.SIGKILL

    def wait(self, timeout: float | None = None) -> int:
        if self.returncode is None:
            raise subprocess.TimeoutExpired("fake", timeout or 0)
        return self.returncode


@dataclass
class PopenRecorder:
    """Stands in for ``subprocess.Popen`` and hands out the scripted children."""

    scripted: list[FakeProcess] = field(default_factory=list)
    calls: list[tuple[list[str], dict[str, Any]]] = field(default_factory=list)
    on_start: Callable[[], None] | None = None
    error: Exception | None = None

    def __call__(self, argv: list[str], **kwargs: Any) -> FakeProcess:
        self.calls.append((argv, kwargs))
        if self.on_start is not None:
            self.on_start()
        if self.error is not None:
            raise self.error
        return self.scripted.pop(0) if self.scripted else FakeProcess()


@dataclass
class Store:
    """A SQLite file the poller's sessions and the test's own reads share."""

    sessions: sessionmaker[Session]

    @contextmanager
    def session(self) -> Iterator[Session]:
        with self.sessions() as session:
            yield session

    def submit(self, name: str, args: dict[str, object] | None = None) -> uuid.UUID:
        with self.session() as session:
            request_id = DataJobRequestRepository(session).submit(
                name, args or {}, requested_by="test"
            )
            session.commit()
        return request_id

    def insert_row(
        self,
        job_type: str,
        extra: object,
        *,
        status: str = "pending",
        heartbeat: datetime | None = None,
    ) -> uuid.UUID:
        with self.session() as session:
            row = BackgroundJob(
                job_type=job_type,
                status=status,
                extra=extra,
                started_at=datetime.now(timezone.utc),
                last_heartbeat_at=heartbeat or datetime.now(timezone.utc),
            )
            session.add(row)
            session.commit()
            return row.id

    def request(self, request_id: uuid.UUID) -> RequestRecord:
        with self.session() as session:
            record = DataJobRequestRepository(session).get(request_id)
        assert record is not None
        return record

    def heartbeat(self, request_id: uuid.UUID) -> datetime:
        with self.session() as session:
            value = session.execute(
                select(BackgroundJob.last_heartbeat_at).where(
                    BackgroundJob.id == request_id
                )
            ).scalar_one()
        assert value is not None
        # SQLite hands a timezone-aware column back naive.
        return value if value.tzinfo else value.replace(tzinfo=timezone.utc)


@pytest.fixture
def store(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Store]:
    """A file database whose sessions drop what the caller did not commit.

    That is what ``database_manager.get_session`` does on exit. A fixture that wraps
    the test in a SAVEPOINT would let a missing ``commit`` pass unnoticed.
    """
    engine = create_engine(f"sqlite:///{tmp_path / 'requests.sqlite'}")
    for model in (BackgroundJob, BackgroundJobError):
        model.__table__.create(engine)  # type: ignore[attr-defined]
    sessions = sessionmaker(bind=engine)

    @contextmanager
    def get_session() -> Iterator[Session]:
        session = sessions()
        try:
            yield session
        except Exception:
            session.rollback()
            raise
        finally:
            session.close()

    monkeypatch.setattr(data_requests.database_manager, "get_session", get_session)
    monkeypatch.setattr(data_requests, "_children", {})
    monkeypatch.setattr(data_requests, "_stopping", False)
    yield Store(sessions=sessions)
    engine.dispose()


@pytest.fixture(autouse=True)
def _no_real_child(monkeypatch: pytest.MonkeyPatch) -> None:
    """Fail a test that reaches ``subprocess.Popen`` without scripting it.

    ``popen`` replaces this guard, and so does the one test that runs a real child.
    """

    def _refuse(*_args: object, **_kwargs: object) -> None:
        raise AssertionError("a test started a real child process")

    monkeypatch.setattr(_POPEN, _refuse)


@pytest.fixture
def popen(monkeypatch: pytest.MonkeyPatch) -> PopenRecorder:
    recorder = PopenRecorder()
    monkeypatch.setattr(_POPEN, recorder)
    return recorder


@pytest.fixture
def failed_counter(monkeypatch: pytest.MonkeyPatch) -> MagicMock:
    """The ``jobs_failed_total`` counter, replaced so a test reads what was counted."""
    counter = MagicMock()
    monkeypatch.setattr(settings, "enable_metrics", True)
    monkeypatch.setattr(_FAILED_COUNTER, counter)
    return counter


def _tick(when: datetime = _NOW) -> None:
    data_requests.run_data_request_poller(clock=lambda: when)


def test_a_pending_request_spawns_the_fixed_argv(
    store: Store, popen: PopenRecorder, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Validates run_data_request_poller: a claimed request starts as one fixed
    ``python -m app.cli`` argv with no shell, and its row turns running. The child
    keeps the daemon's environment and writes unbuffered, so its last line is the
    last thing it wrote."""
    monkeypatch.setenv("DATA_REQUEST_TEST_SENTINEL", "inherited")
    request_id = store.submit(
        "yfinance", {"mode": "full", "period": "5y", "workers": 4}
    )

    _tick()

    assert len(popen.calls) == 1
    argv, kwargs = popen.calls[0]
    assert argv == [
        sys.executable,
        "-m",
        "app.cli",
        "yfinance",
        "--mode",
        "full",
        "--period",
        "5y",
        "--workers",
        "4",
    ]
    assert not kwargs.get("shell")
    assert kwargs["stdin"] == subprocess.DEVNULL
    assert kwargs["stdout"] == subprocess.PIPE
    assert kwargs["stderr"] == subprocess.STDOUT
    assert kwargs["env"]["PYTHONUNBUFFERED"] == "1"
    assert kwargs["env"]["DATA_REQUEST_TEST_SENTINEL"] == "inherited"
    assert store.request(request_id).status == "running"


def test_the_claim_is_committed_before_the_child_starts(
    store: Store, popen: PopenRecorder
) -> None:
    """Validates run_data_request_poller: a crash after the spawn must not leave the
    row pending while its child runs, so the claim is committed first."""
    request_id = store.submit("fx")
    seen: list[str] = []
    popen.on_start = lambda: seen.append(store.request(request_id).status)

    _tick()

    assert seen == ["running"]


def test_a_busy_slot_refuses_with_the_slots_own_message(
    store: Store, popen: PopenRecorder
) -> None:
    """Validates run_data_request_poller: a job whose slot a scheduler run holds is
    refused with the slot's own message and never started."""
    busy_id = store.insert_row("yfinance_fetch", None, status="running")
    request_id = store.submit("yfinance", {})

    _tick()

    record = store.request(request_id)
    assert record.status == "failed"
    assert record.message == f"A job is already in progress (id={busy_id})"
    assert popen.calls == []


@pytest.mark.parametrize(
    ("job_name", "extra"),
    [
        pytest.param("fx", None, id="extra-is-null"),
        pytest.param("fx", ["fx", {}], id="extra-is-a-list"),
        pytest.param("fx", {"name": "rm", "args": {}}, id="unknown-name"),
        pytest.param("fx", {"name": "yfinance", "args": {}}, id="name-of-another-job"),
        pytest.param(
            "add-instrument",
            {"name": "add-instrument", "args": {"yahoo_ticker": "--pin"}},
            id="ticker-looks-like-an-option",
        ),
        pytest.param(
            "fx",
            {"name": "fx", "args": {}, "requested_by": _OVER_THE_SIZE_LIMIT},
            id="extra-over-4096-bytes",
        ),
        pytest.param(
            "yfinance",
            {"name": "yfinance", "args": {"workers": "4"}},
            id="workers-as-a-string",
        ),
        pytest.param(
            "yfinance",
            {"name": "yfinance", "args": {"workers": True}},
            id="workers-as-a-boolean",
        ),
        pytest.param(
            "fx",
            {"name": "fx", "args": {"mode": "full"}},
            id="argument-the-job-does-not-take",
        ),
    ],
)
def test_a_hostile_row_never_spawns(
    store: Store, popen: PopenRecorder, job_name: str, extra: object
) -> None:
    """Validates run_data_request_poller: the stored request is re-validated, so a
    row nobody checked is failed with a ``refused`` message and nothing runs."""
    request_id = store.insert_row(request_job_type(job_name), extra)

    _tick()

    record = store.request(request_id)
    assert record.status == "failed"
    assert record.message.startswith("refused")
    assert popen.calls == []


def _warnings(caplog: pytest.LogCaptureFixture) -> list[logging.LogRecord]:
    return [r for r in caplog.records if r.levelno >= logging.WARNING]


@pytest.mark.usefixtures("popen")
def test_a_refused_request_is_logged_and_counted(
    store: Store, caplog: pytest.LogCaptureFixture, failed_counter: MagicMock
) -> None:
    """Validates run_data_request_poller: a refusal is a failed outcome, so it
    reaches the log at WARNING with the job name and the request id, and counts as a
    failure of that job."""
    busy_id = store.insert_row("yfinance_fetch", None, status="running")
    request_id = store.submit("yfinance", {})
    caplog.set_level(logging.INFO, logger=data_requests.__name__)

    _tick()

    (record,) = _warnings(caplog)
    assert record.levelno == logging.WARNING
    assert "yfinance" in record.getMessage()
    assert str(request_id) in record.getMessage()
    assert str(busy_id) in record.getMessage()
    failed_counter.labels.assert_called_once_with(domain="data_request:yfinance")
    failed_counter.labels.return_value.inc.assert_called_once_with()


@pytest.mark.usefixtures("popen")
def test_a_damaged_request_is_counted_under_the_unknown_label(
    store: Store, caplog: pytest.LogCaptureFixture, failed_counter: MagicMock
) -> None:
    """Validates run_data_request_poller: a row whose name cannot be trusted is
    counted under a fixed label, so a hostile name cannot add metric series."""
    request_id = store.insert_row(request_job_type("fx"), ["not", "an", "object"])

    _tick()

    (record,) = _warnings(caplog)
    assert str(request_id) in record.getMessage()
    failed_counter.labels.assert_called_once_with(domain="data_request:unknown")


@pytest.mark.usefixtures("popen")
def test_a_failure_is_not_counted_when_metrics_are_off(
    store: Store, monkeypatch: pytest.MonkeyPatch, failed_counter: MagicMock
) -> None:
    """Validates data_requests._report_failure: ENABLE_METRICS=false switches the
    counter off, and the failure still reaches the row."""
    monkeypatch.setattr(settings, "enable_metrics", False)
    request_id = store.insert_row(request_job_type("fx"), None)

    _tick()

    assert store.request(request_id).status == "failed"
    failed_counter.labels.assert_not_called()


def test_exit_zero_completes_the_row(
    store: Store, popen: PopenRecorder, failed_counter: MagicMock
) -> None:
    """Validates run_data_request_poller: a child that exits 0 completes its row and
    counts as no failure."""
    request_id = store.submit("fx")
    process = FakeProcess("INFO done\n")
    popen.scripted.append(process)
    _tick()

    process.exit_with(0)
    _tick(_NOW + _TICK)

    record = store.request(request_id)
    assert (record.status, record.message) == ("completed", "completed")
    assert record.finished_at is not None
    failed_counter.labels.assert_not_called()


@pytest.mark.parametrize("name", sorted(_COMPOSITE_JOBS))
def test_a_finished_composite_points_at_the_rows_of_its_steps(
    store: Store, popen: PopenRecorder, name: str
) -> None:
    """Validates data_requests._settle_exited: ``daily`` and ``refetch-all`` own no
    slot row and exit 0 whatever their steps did, so ``completed`` would say more
    than the request row knows; the row reads ``finished; see the rows of its
    steps`` while its status stays ``completed``."""
    request_id = store.submit(name)
    process = FakeProcess("INFO done\n")
    popen.scripted.append(process)
    _tick()

    process.exit_with(0)
    _tick(_NOW + _TICK)

    record = store.request(request_id)
    assert (record.status, record.message) == ("completed", _STEPS_MESSAGE)


@pytest.mark.parametrize(
    "name", [name for name in DATA_JOB_NAMES if name not in _COMPOSITE_JOBS]
)
def test_every_other_job_still_stores_completed(
    store: Store, popen: PopenRecorder, name: str
) -> None:
    """Validates data_requests._settle_exited: a job that owns its slot row, or that
    ran one bounded task, keeps the plain ``completed`` message."""
    request_id = store.submit(name, _VALID_ARGS.get(name))
    process = FakeProcess("INFO done\n")
    popen.scripted.append(process)
    _tick()

    process.exit_with(0)
    _tick(_NOW + _TICK)

    record = store.request(request_id)
    assert (record.status, record.message) == ("completed", "completed")


def test_a_failing_child_reports_its_last_stderr_line(
    store: Store, popen: PopenRecorder
) -> None:
    """Validates data_requests._describe_failure: the failure message is the last
    non-empty line the child wrote when the CLI wrote it for a person, shaped as
    ``add-instrument: <text>``."""
    request_id = store.submit("add-instrument", _VALID_ARGS["add-instrument"])
    process = FakeProcess("INFO x\nadd-instrument: ISIN check digit is wrong\n\n")
    popen.scripted.append(process)
    _tick()

    process.exit_with(1)
    _tick(_NOW + _TICK)

    record = store.request(request_id)
    assert record.status == "failed"
    assert record.message == "add-instrument: ISIN check digit is wrong"


def test_a_failing_child_with_no_output_reports_its_status(
    store: Store, popen: PopenRecorder
) -> None:
    """Validates data_requests._describe_failure: a child that said nothing is reported
    by its exit status, with a pointer to the scheduler log."""
    request_id = store.submit("fx")
    process = FakeProcess("")
    popen.scripted.append(process)
    _tick()

    process.exit_with(3)
    _tick(_NOW + _TICK)

    assert store.request(request_id).message == _GENERIC_FAILURE.format(status=3)


def test_a_failing_child_is_logged_and_counted(
    store: Store,
    popen: PopenRecorder,
    caplog: pytest.LogCaptureFixture,
    failed_counter: MagicMock,
) -> None:
    """Validates run_data_request_poller: a non-zero exit reaches the log at WARNING
    with the job name, the request id and the status, and counts as a failure. The
    child's last line is kept on the row and was logged by the reader, so the failure
    record does not repeat it."""
    request_id = store.submit("add-instrument", _VALID_ARGS["add-instrument"])
    process = FakeProcess("add-instrument: the vendor refused the request\n")
    popen.scripted.append(process)
    caplog.set_level(logging.INFO, logger=data_requests.__name__)
    _tick()

    process.exit_with(1)
    _tick(_NOW + _TICK)

    (record,) = _warnings(caplog)
    assert "add-instrument" in record.getMessage()
    assert str(request_id) in record.getMessage()
    assert "exited with status 1" in record.getMessage()
    assert "vendor refused" not in record.getMessage()
    assert _WITHHELD not in record.getMessage()
    failed_counter.labels.assert_called_once_with(domain="data_request:add-instrument")
    failed_counter.labels.return_value.inc.assert_called_once_with()


@pytest.mark.parametrize(
    ("last_line", "leaked"),
    [
        pytest.param(
            "ConnectionError: GET https://api.example.com/v1/series?api_key=SECRET9&id=1",
            "SECRET9",
            id="api-key-in-a-query",
        ),
        pytest.param(
            "HTTPError: https://api.example.com/v1?access_token=TOKEN-XYZ failed",
            "TOKEN-XYZ",
            id="access-token-in-a-query",
        ),
        pytest.param(
            "OperationalError: postgresql://portopt:hunter2@db:5432/optimizer_db",
            "hunter2",
            id="password-in-a-url",
        ),
        pytest.param(
            "add-instrument: GET https://api.example.com/v1/series?api_key=SECRET9",
            "SECRET9",
            id="cli-shaped-line-carrying-a-url",
        ),
    ],
)
def test_a_failure_never_stores_or_logs_a_credential(
    store: Store,
    popen: PopenRecorder,
    caplog: pytest.LogCaptureFixture,
    last_line: str,
    leaked: str,
) -> None:
    """Validates data_requests._describe_failure: a last line that echoes a URL is
    withheld from the row, and the failure record that holds it has the credential
    masked."""
    request_id = store.submit("fx")
    process = FakeProcess(f"INFO start\n{last_line}\n")
    popen.scripted.append(process)
    _tick()

    process.exit_with(1)
    _tick(_NOW + _TICK)

    message = store.request(request_id).message
    assert message == _GENERIC_FAILURE.format(status=1)
    (record,) = _warnings(caplog)
    assert _WITHHELD + last_line.split()[0] in record.getMessage()
    assert leaked not in record.getMessage()
    assert "***" in record.getMessage()


def test_a_kept_failure_message_still_has_its_credentials_masked(
    store: Store, popen: PopenRecorder
) -> None:
    """Validates data_requests._describe_failure: a line the CLI wrote for a person is
    stored, and a credential it names is masked on the way."""
    request_id = store.submit("add-instrument", _VALID_ARGS["add-instrument"])
    process = FakeProcess("add-instrument: the vendor rejected api_key=SECRET9\n")
    popen.scripted.append(process)
    _tick()

    process.exit_with(1)
    _tick(_NOW + _TICK)

    assert (
        store.request(request_id).message
        == "add-instrument: the vendor rejected api_key=***"
    )


@pytest.mark.parametrize(
    "output",
    [
        pytest.param(
            "INFO start\nTraceback (most recent call last):\n"
            '  File "/app/cli.py", line 9, in run\nValueError: boom\n',
            id="traceback-ending-in-an-exception",
        ),
        pytest.param(
            "Traceback (most recent call last):\n"
            '  File "/app/cli.py", line 9, in run\n'
            "add-instrument: ISIN check digit is wrong\n",
            id="cli-shaped-line-after-a-traceback-header",
        ),
        pytest.param(
            "2026-12-03 07:00:01 ERROR app.services.fx step failed\n",
            id="log-record",
        ),
        pytest.param(
            "vendor: the request was refused\n",
            id="prefix-that-is-not-a-job-name",
        ),
        pytest.param(
            "add-instrument: sqlalchemy.exc.OperationalError: server closed\n",
            id="cli-shaped-line-naming-an-exception",
        ),
        pytest.param(
            "add-instrument: could not reach db:5432\n",
            id="cli-shaped-line-naming-a-host-and-port",
        ),
        pytest.param(
            "add-instrument: cannot read /var/run/portopt/fx.lock\n",
            id="cli-shaped-line-naming-a-path",
        ),
        pytest.param(
            "add-instrument: login as portopt@db refused\n",
            id="cli-shaped-line-naming-a-login",
        ),
        pytest.param(
            "add-instrument: no answer from 10.0.4.17\n",
            id="cli-shaped-line-naming-an-address",
        ),
        pytest.param(
            "add-instrument: the Host did not answer\n",
            id="cli-shaped-line-naming-a-host",
        ),
        pytest.param("add-instrument:\n", id="prefix-with-no-text"),
        pytest.param(
            f"add-instrument: {'x' * 1500}\n", id="line-too-long-to-be-a-message"
        ),
        pytest.param(
            "fx: the vendor refused the request\n",
            id="cli-shaped-line-of-a-job-that-prints-none-on-purpose",
        ),
        pytest.param(
            "fx: could not reach the server on a Windows path C:\\data\\fx.db\n",
            id="job-prefix-slipping-past-the-deny-list",
        ),
        pytest.param(
            "daily: Authorization: Bearer abc.def.ghi\n",
            id="job-prefix-with-a-bearer-token",
        ),
    ],
)
def test_technical_output_is_withheld_from_the_row_and_logged(
    store: Store,
    popen: PopenRecorder,
    caplog: pytest.LogCaptureFixture,
    output: str,
) -> None:
    """Validates data_requests._describe_failure: output that is not a message the
    CLI wrote for a person stays out of the row, which holds the exit status and a
    pointer to the log, and the failure record carries the withheld last line."""
    request_id = store.submit("fx")
    process = FakeProcess(output)
    popen.scripted.append(process)
    _tick()

    process.exit_with(1)
    _tick(_NOW + _TICK)

    record = store.request(request_id)
    assert (record.status, record.message) == (
        "failed",
        _GENERIC_FAILURE.format(status=1),
    )
    last_line = output.splitlines()[-1]
    (logged,) = _warnings(caplog)
    assert _WITHHELD + last_line[:200] in logged.getMessage()


_ISIN = add_instrument_service._clean_isin
_CLASSIFICATION = add_instrument_service._validated_classification
_EXCHANGE = add_instrument_service._resolve_exchange


def _raised_message(call: Callable[[], object]) -> str:
    with pytest.raises(add_instrument_service.AddInstrumentError) as raised:
        call()
    return str(raised.value)


def _unknown_exchange_message() -> str:
    exchanges = MagicMock()
    exchanges.get_exchange_by_name.return_value = None
    return _raised_message(lambda: _EXCHANGE(exchanges, None, "Nowhere"))


@pytest.mark.parametrize(
    "message",
    [
        pytest.param(_raised_message(lambda: _ISIN("US12")), id="invalid-isin"),
        pytest.param(
            _raised_message(lambda: _CLASSIFICATION("ETF", None, None, None)),
            id="etf-without-an-asset-class",
        ),
        pytest.param(
            _raised_message(lambda: _CLASSIFICATION("EQUITY", "nope", None, None)),
            id="unknown-asset-class",
        ),
        pytest.param(
            _raised_message(lambda: _EXCHANGE(MagicMock(), None, None)),
            id="no-exchange-from-yahoo",
        ),
        pytest.param(_unknown_exchange_message(), id="exchange-not-in-the-universe"),
    ],
)
def test_every_message_add_instrument_prints_for_a_person_is_kept(message: str) -> None:
    """Validates data_requests._is_cli_failure_message against the failures
    ``add-instrument`` really reports: each is long or punctuated enough to trip a
    filter that is too eager, and each must reach the row."""
    assert data_requests._is_cli_failure_message(f"add-instrument: {message}", [])


@pytest.mark.parametrize("name", DATA_JOB_NAMES)
def test_only_add_instrument_is_a_trusted_prefix(name: str) -> None:
    """Validates data_requests._is_cli_failure_message: ``add-instrument`` is the one
    job that prints ``<job>: <text>`` on purpose for a person, so it is the one
    prefix a last line is kept under; the other 12 report through log records and
    library output, and a line in their shape can be whatever the child printed."""
    kept = data_requests._is_cli_failure_message(f"{name}: nothing to do", [])

    assert kept is (name == "add-instrument")


def test_a_last_line_with_nothing_printable_falls_back_to_the_status(
    store: Store, popen: PopenRecorder, caplog: pytest.LogCaptureFixture
) -> None:
    """Validates data_requests._describe_failure: a last line that holds only
    non-printable characters says nothing, so the row gets the exit status and the
    failure record has no output to add."""
    request_id = store.submit("fx")
    process = FakeProcess("INFO start\n\x00\x01\n")
    popen.scripted.append(process)
    _tick()

    process.exit_with(4)
    _tick(_NOW + _TICK)

    assert store.request(request_id).message == _GENERIC_FAILURE.format(status=4)
    (logged,) = _warnings(caplog)
    assert _WITHHELD not in logged.getMessage()


def test_the_child_output_is_logged_line_by_line(
    store: Store, popen: PopenRecorder, caplog: pytest.LogCaptureFixture
) -> None:
    """Validates run_data_request_poller: every non-empty output line of a child
    reaches the daemon log at INFO under the job's name."""
    store.submit("fx")
    process = FakeProcess("first\n\nsecond\n")
    popen.scripted.append(process)
    caplog.set_level("INFO", logger=data_requests.__name__)
    _tick()
    process.exit_with(0)

    _tick(_NOW + _TICK)

    messages = [r.getMessage() for r in caplog.records if r.levelname == "INFO"]
    assert messages == ["data-request fx: first", "data-request fx: second"]


@pytest.mark.usefixtures("popen")
def test_a_running_child_gets_a_heartbeat_each_tick(store: Store) -> None:
    """Validates run_data_request_poller: a live child renews its row's lease on
    every tick, so the orphan reaper leaves it alone."""
    request_id = store.submit("fx")
    _tick()
    assert store.heartbeat(request_id) == _NOW

    later = _NOW + _TICK
    _tick(later)

    assert store.request(request_id).status == "running"
    assert store.heartbeat(request_id) == later


def test_the_child_cap_leaves_the_row_pending(
    store: Store, popen: PopenRecorder, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Validates run_data_request_poller: with the cap of children alive no further
    request is claimed, and it stays pending."""
    monkeypatch.setattr(settings, "scheduler_data_request_max_children", 3)
    ids = [store.submit(name) for name in ("fx", "news", "calendars", "options")]

    _tick()

    statuses = [store.request(request_id).status for request_id in ids]
    assert statuses == ["running", "running", "running", "pending"]
    assert len(popen.calls) == 3


def test_a_finished_child_makes_room_for_a_waiting_request(
    store: Store, popen: PopenRecorder, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Validates run_data_request_poller: a place freed by an exit is used in the
    same tick."""
    monkeypatch.setattr(settings, "scheduler_data_request_max_children", 1)
    first = FakeProcess()
    popen.scripted.append(first)
    first_id = store.submit("fx")
    _tick()
    second_id = store.submit("news")
    _tick(_NOW + _TICK)
    assert store.request(second_id).status == "pending"

    first.exit_with(0)
    _tick(_NOW + 2 * _TICK)

    assert store.request(first_id).status == "completed"
    assert store.request(second_id).status == "running"


def test_a_day_old_request_is_expired_never_started(
    store: Store, popen: PopenRecorder
) -> None:
    """Validates run_data_request_poller: a request nobody took within the maximum
    age is expired and never started late. claim_next writes the expiry even when it
    returns nothing, and the session drops what is not committed, so this also pins
    the commit after a claim that finds no request."""
    request_id = store.submit("fx")

    _tick(datetime.now(timezone.utc) + timedelta(days=1))

    record = store.request(request_id)
    assert record.status == "failed"
    assert record.message.startswith("expired")
    assert popen.calls == []


def test_popen_oserror_fails_the_row(
    store: Store,
    popen: PopenRecorder,
    caplog: pytest.LogCaptureFixture,
    failed_counter: MagicMock,
) -> None:
    """Validates data_requests._start: an interpreter that cannot start fails the row
    with a pointer to the log and no error detail, while the log keeps the error's
    class, text and traceback at ERROR with the job name and the request id, and the
    failure is counted."""
    request_id = store.submit("fx")
    popen.error = FileNotFoundError("/no/such/python")

    _tick()

    record = store.request(request_id)
    assert record.status == "failed"
    assert record.message == _NOT_STARTED
    (logged,) = _warnings(caplog)
    assert logged.levelno == logging.ERROR
    assert "fx" in logged.getMessage()
    assert str(request_id) in logged.getMessage()
    assert "FileNotFoundError: /no/such/python" in logged.getMessage()
    assert logged.exc_info is not None
    failed_counter.labels.assert_called_once_with(domain="data_request:fx")
    failed_counter.labels.return_value.inc.assert_called_once_with()


def test_any_error_from_popen_ends_the_row_not_the_tick(
    store: Store, popen: PopenRecorder, caplog: pytest.LogCaptureFixture
) -> None:
    """Validates run_data_request_poller: an error that is not an OSError must not
    leave a row committed as running with no child, nor abort the tick for the
    requests behind it."""
    first_id = store.submit("fx")
    second_id = store.submit("news")
    popen.error = ValueError("embedded null byte")
    _tick()
    assert store.request(first_id).message == _NOT_STARTED
    assert store.request(second_id).message == _NOT_STARTED
    assert [r.levelno for r in _warnings(caplog)] == [logging.ERROR, logging.ERROR]


def test_a_reader_that_cannot_start_kills_the_child_and_fails_the_row(
    store: Store, popen: PopenRecorder, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Validates data_requests._launch: a child whose output nobody can read would
    block on a full pipe, so it is killed, the row is failed and nothing is
    registered for a later tick to wait on."""

    class _CannotStart(threading.Thread):
        def start(self) -> None:
            raise RuntimeError("can't start new thread")

    request_id = store.submit("fx")
    process = FakeProcess()
    popen.scripted.append(process)
    monkeypatch.setattr(
        data_requests,
        "threading",
        SimpleNamespace(Thread=_CannotStart, Lock=threading.Lock),
    )

    _tick()

    assert store.request(request_id).message == _NOT_STARTED
    assert process.signals == ["kill"]
    assert data_requests._children == {}


@pytest.mark.parametrize(
    "fault", [RuntimeError("database is down"), DatabaseUnavailableError("open")]
)
def test_a_failed_tick_does_not_raise_and_is_logged_and_counted(
    popen: PopenRecorder,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    failed_counter: MagicMock,
    fault: Exception,
) -> None:
    """Validates run_data_request_poller: the registry's function never raises, so
    a fault is logged, counted as a failure of the poller under one fixed label, and
    the next tick tries again; an unexpected fault keeps its traceback."""
    monkeypatch.setattr(
        data_requests.database_manager, "get_session", MagicMock(side_effect=fault)
    )

    data_requests.run_data_request_poller()

    assert popen.calls == []
    (logged,) = _warnings(caplog)
    assert (logged.exc_info is not None) == (
        not isinstance(fault, DatabaseUnavailableError)
    )
    failed_counter.labels.assert_called_once_with(domain=_POLLER_LABEL)
    failed_counter.labels.return_value.inc.assert_called_once_with()


def test_terminate_children_sends_sigterm_then_kills(
    store: Store, popen: PopenRecorder
) -> None:
    """Validates terminate_children: every live child gets SIGTERM, and one still
    alive when the timeout ends is killed."""
    polite = FakeProcess()
    stubborn = FakeProcess(ignores_sigterm=True)
    popen.scripted.extend([polite, stubborn])
    store.submit("fx")
    store.submit("news")
    _tick()

    data_requests.terminate_children(timeout_seconds=0.05)

    assert polite.signals == ["terminate"]
    assert stubborn.signals == ["terminate", "kill"]


def test_terminate_children_settles_each_row_after_the_children_have_exited(
    store: Store, popen: PopenRecorder, caplog: pytest.LogCaptureFixture
) -> None:
    """Validates terminate_children: no tick follows the shutdown, so the rows of
    the children it stops are failed as stopped once they have exited, not left
    running with a lease that looks alive."""
    seen_at_sigterm: list[str] = []
    ids: list[uuid.UUID] = []
    polite = FakeProcess(
        on_terminate=lambda: seen_at_sigterm.append(store.request(ids[0]).status)
    )
    stubborn = FakeProcess(ignores_sigterm=True)
    popen.scripted.extend([polite, stubborn])
    ids.extend([store.submit("fx"), store.submit("news")])
    _tick()

    data_requests.terminate_children(timeout_seconds=0.05)

    assert seen_at_sigterm == ["running"]
    for request_id in ids:
        record = store.request(request_id)
        assert (record.status, record.message) == ("failed", _STOPPED)
    assert len(_warnings(caplog)) == 2
    assert data_requests._children == {}


def test_a_child_that_already_exited_keeps_its_real_outcome_at_shutdown(
    store: Store, popen: PopenRecorder
) -> None:
    """Validates terminate_children: a child that finished before the shutdown is
    settled through the exit-code path of a tick, so a success stays a success and
    a failure keeps the message the child wrote for a person."""
    done = FakeProcess("INFO done\n")
    broken = FakeProcess("INFO start\nadd-instrument: the vendor refused the request\n")
    running = FakeProcess()
    popen.scripted.extend([done, broken, running])
    done_id = store.submit("fx")
    broken_id = store.submit("add-instrument", _VALID_ARGS["add-instrument"])
    running_id = store.submit("calendars")
    _tick()
    done.exit_with(0)
    broken.exit_with(1)

    data_requests.terminate_children(timeout_seconds=0.05)

    assert store.request(done_id).status == "completed"
    broken_record = store.request(broken_id)
    assert broken_record.status == "failed"
    assert broken_record.message == "add-instrument: the vendor refused the request"
    assert store.request(running_id).message == _STOPPED


@pytest.mark.parametrize("name", sorted(_COMPOSITE_JOBS))
def test_a_composite_that_exited_before_the_shutdown_points_at_its_steps(
    store: Store, popen: PopenRecorder, name: str
) -> None:
    """Validates terminate_children: the shutdown settles a composite that already
    exited 0 with the same message a tick gives it, not the plain ``completed``."""
    finished = FakeProcess("INFO done\n")
    popen.scripted.append(finished)
    request_id = store.submit(name)
    _tick()
    finished.exit_with(0)

    data_requests.terminate_children(timeout_seconds=0.05)

    record = store.request(request_id)
    assert (record.status, record.message) == ("completed", _STEPS_MESSAGE)


def test_a_child_that_exited_with_technical_output_gets_the_generic_message_at_shutdown(
    store: Store, popen: PopenRecorder, caplog: pytest.LogCaptureFixture
) -> None:
    """Validates terminate_children: the shutdown settles an exited child by the same
    rule as a tick, so output that is not a message for a person stays out of the
    row and is logged in the failure record."""
    broken = FakeProcess("INFO start\nValueError: boom\n")
    popen.scripted.append(broken)
    request_id = store.submit("fx")
    _tick()
    broken.exit_with(1)

    data_requests.terminate_children(timeout_seconds=0.05)

    record = store.request(request_id)
    assert (record.status, record.message) == (
        "failed",
        _GENERIC_FAILURE.format(status=1),
    )
    (logged,) = _warnings(caplog)
    assert _WITHHELD + "ValueError: boom" in logged.getMessage()


def test_a_database_fault_while_settling_at_shutdown_is_logged_and_counted(
    store: Store,
    popen: PopenRecorder,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    failed_counter: MagicMock,
) -> None:
    """Validates terminate_children: the daemon is exiting, so a fault while settling
    the rows does not raise; it is a WARNING with its traceback, counted as a failure
    of the poller, and the rows are left to the orphan reaper."""
    request_id = store.submit("fx")
    process = FakeProcess()
    popen.scripted.append(process)
    _tick()
    monkeypatch.setattr(
        data_requests.database_manager,
        "get_session",
        MagicMock(side_effect=RuntimeError("database is down")),
    )

    data_requests.terminate_children(timeout_seconds=0.05)

    assert process.signals == ["terminate"]
    (record,) = _warnings(caplog)
    assert record.levelno == logging.WARNING
    assert "database is down" in record.getMessage()
    assert record.exc_info is not None
    failed_counter.labels.assert_called_once_with(domain=_POLLER_LABEL)
    failed_counter.labels.return_value.inc.assert_called_once_with()
    assert store.request(request_id).status == "running"
    assert data_requests._children == {}


def test_nothing_is_claimed_once_terminate_children_has_run(
    store: Store, popen: PopenRecorder
) -> None:
    """Validates run_data_request_poller: a daemon that is shutting down leaves a
    waiting request for the next one instead of claiming it."""
    data_requests.terminate_children(timeout_seconds=0.05)
    request_id = store.submit("fx")

    _tick()

    assert store.request(request_id).status == "pending"
    assert popen.calls == []


def test_a_request_claimed_as_shutdown_begins_is_failed_not_started(
    store: Store,
    popen: PopenRecorder,
    monkeypatch: pytest.MonkeyPatch,
    failed_counter: MagicMock,
) -> None:
    """Validates run_data_request_poller: a tick that claimed a request just before
    terminate_children ran must not start a child nobody will terminate, and counts
    the request as failed."""
    request_id = store.submit("fx")
    claim = DataJobRequestRepository.claim_next

    def claim_then_shut_down(self: DataJobRequestRepository, **kwargs: Any) -> Any:
        record = claim(self, **kwargs)
        data_requests.terminate_children(timeout_seconds=0.05)
        return record

    monkeypatch.setattr(DataJobRequestRepository, "claim_next", claim_then_shut_down)

    _tick()

    record = store.request(request_id)
    assert record.status == "failed"
    assert record.message == _STOPPED
    assert popen.calls == []
    failed_counter.labels.assert_called_once_with(domain="data_request:fx")


def test_a_stale_running_request_is_reaped_by_the_orphan_reaper(store: Store) -> None:
    """Validates BackgroundJobRepository.reap_orphans and scheduler._reclaim_dispatchable:
    a running request whose heartbeat is older than the lease is failed as an orphan,
    and no reclaim dispatcher re-runs it, so the row stays failed until a real child
    outcome overwrites it."""
    stale = datetime.now(timezone.utc) - timedelta(hours=1)
    request_id = store.insert_row(
        request_job_type("fx"),
        {"name": "fx", "args": {}, "requested_by": "test"},
        status="running",
        heartbeat=stale,
    )

    with store.session() as session:
        reaped = BackgroundJobRepository(session).reap_orphans(
            "stale", heartbeat_timeout_seconds=_ORPHAN_LEASE_SECONDS
        )
        session.commit()

    assert reaped == [{"job_type": "data_request:fx", "attempt": 0}]
    record = store.request(request_id)
    assert record.status == "failed"
    assert record.message.startswith("orphaned")
    assert not scheduler._reclaim_dispatchable("data_request:fx")
    assert all(not key.startswith("data_request:") for key in scheduler._RECLAIM_STEP)


def test_a_child_outliving_its_reaped_row_still_reports_its_outcome(
    store: Store, popen: PopenRecorder
) -> None:
    """Validates run_data_request_poller: when the reaper fails the row of a child
    that is still alive, the child's own outcome replaces that verdict."""
    request_id = store.submit("fx")
    process = FakeProcess("INFO done\n")
    popen.scripted.append(process)
    _tick(datetime.now(timezone.utc) - timedelta(hours=1))
    with store.session() as session:
        BackgroundJobRepository(session).reap_orphans(
            "stale", heartbeat_timeout_seconds=_ORPHAN_LEASE_SECONDS
        )
        session.commit()
    assert store.request(request_id).status == "failed"

    process.exit_with(0)
    _tick()

    assert store.request(request_id).status == "completed"


def test_a_job_with_no_slot_starts_whatever_slots_are_busy(
    store: Store, popen: PopenRecorder
) -> None:
    """Validates run_data_request_poller: a composite job holds no slot of its own,
    so a busy step slot does not refuse it; its steps claim theirs in the child."""
    store.insert_row("yfinance_fetch", None, status="running")
    request_id = store.submit("daily")

    _tick()

    assert store.request(request_id).status == "running"
    assert len(popen.calls) == 1


@pytest.mark.parametrize("stream", [None, io.StringIO("never read\n")])
def test_a_reader_whose_pipe_is_gone_ends_quietly(stream: io.StringIO | None) -> None:
    """Validates data_requests._pump: a pipe that is missing or closed under the
    reader ends it without an exception in a daemon thread."""
    if stream is not None:
        stream.close()
    tail: deque[str] = deque()

    data_requests._pump("fx", stream, tail)

    assert not tail


def test_a_real_child_that_floods_its_pipe_is_read_and_settled(
    store: Store, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Validates data_requests._launch and _settle_children against a real process:
    a child that writes far more than a pipe holds and then fails is not blocked by
    an unread pipe, its reader ends, and its last line becomes the row's message."""
    monkeypatch.setattr(_POPEN, _REAL_POPEN)
    flood = (
        "import sys\n"
        "for number in range(4000):\n"
        "    print('line', number, 'x' * 40)\n"
        "print('add-instrument: the vendor refused the request', file=sys.stderr)\n"
        "sys.exit(3)\n"
    )
    request_id = store.submit("add-instrument", _VALID_ARGS["add-instrument"])
    record = store.request(request_id)

    with store.session() as session:
        tick = data_requests._Tick(
            session=session,
            queue=DataJobRequestRepository(session),
            jobs=BackgroundJobRepository(session),
            now=_NOW,
        )
        data_requests._launch(record, [sys.executable, "-c", flood])
        child = data_requests._children[request_id]
        deadline = time.monotonic() + 30
        while data_requests._children and time.monotonic() < deadline:
            data_requests._settle_children(tick)
            time.sleep(0.05)

    assert data_requests._children == {}
    assert not child.reader.is_alive()
    assert child.process.returncode == 3
    settled = store.request(request_id)
    assert settled.status == "failed"
    assert settled.message == "add-instrument: the vendor refused the request"
