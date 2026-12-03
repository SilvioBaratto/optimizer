"""The scheduler's data job request poller.

A request to start an ingestion data job is one ``background_jobs`` row. Each tick of
the poller settles the children it started, claims waiting requests while it has room
and starts each one as ``python -m app.cli <job> ...``. The row is untrusted input:
these tests drive hostile rows through the real repository on a SQLite file, with
``subprocess.Popen`` replaced by a scripted fake so no child ever runs.
"""

from __future__ import annotations

import io
import signal
import subprocess
import sys
import uuid
from collections import deque
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import pytest
from portopt_db.data_job_requests import RequestRecord
from portopt_db.data_jobs import request_job_type
from portopt_db.models import BackgroundJob, BackgroundJobError
from portopt_db.repositories.jobs import DataJobRequestRepository
from portopt_db.resilience import DatabaseUnavailableError
from sqlalchemy import create_engine, select
from sqlalchemy.orm import Session, sessionmaker

from app.config import settings
from app.repositories.jobs.background_job_repository import BackgroundJobRepository
from app.services.jobs import data_requests, scheduler

pytestmark = pytest.mark.criterion("REQ-ING-049")

_POPEN = "app.services.jobs.data_requests.subprocess.Popen"
# Taken when the module loads, so a request made during a test is never older than the
# clock the poller reads, which would expire it before it is claimed.
_NOW = datetime.now(timezone.utc)
_TICK = timedelta(seconds=5)
_ORPHAN_LEASE_SECONDS = 300
_OVER_THE_SIZE_LIMIT = "x" * 5000


class FakeProcess:
    """A child whose exit, output and signal handling the test scripts."""

    def __init__(self, output: str = "", *, ignores_sigterm: bool = False) -> None:
        self.stdout = io.StringIO(output)
        self.returncode: int | None = None
        self.signals: list[str] = []
        self._ignores_sigterm = ignores_sigterm

    def exit_with(self, status: int) -> None:
        self.returncode = status

    def poll(self) -> int | None:
        return self.returncode

    def terminate(self) -> None:
        self.signals.append("terminate")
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
    error: OSError | None = None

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


@pytest.fixture
def popen(monkeypatch: pytest.MonkeyPatch) -> PopenRecorder:
    recorder = PopenRecorder()
    monkeypatch.setattr(_POPEN, recorder)
    return recorder


def _tick(when: datetime = _NOW) -> None:
    data_requests.run_data_request_poller(clock=lambda: when)


def test_a_pending_request_spawns_the_fixed_argv(
    store: Store, popen: PopenRecorder
) -> None:
    """Validates run_data_request_poller: a claimed request starts as one fixed
    ``python -m app.cli`` argv with no shell, and its row turns running."""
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


def test_exit_zero_completes_the_row(store: Store, popen: PopenRecorder) -> None:
    """Validates run_data_request_poller: a child that exits 0 completes its row."""
    request_id = store.submit("fx")
    process = FakeProcess("INFO done\n")
    popen.scripted.append(process)
    _tick()

    process.exit_with(0)
    _tick(_NOW + _TICK)

    record = store.request(request_id)
    assert (record.status, record.message) == ("completed", "completed")
    assert record.finished_at is not None


def test_a_failing_child_reports_its_last_stderr_line(
    store: Store, popen: PopenRecorder
) -> None:
    """Validates run_data_request_poller: the failure message is the last non-empty
    line the child wrote, which is the reason it gave."""
    request_id = store.submit("fx")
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
    """Validates run_data_request_poller: a child that said nothing is reported by
    its exit status."""
    request_id = store.submit("fx")
    process = FakeProcess("")
    popen.scripted.append(process)
    _tick()

    process.exit_with(3)
    _tick(_NOW + _TICK)

    assert store.request(request_id).message == "exited with status 3"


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


def test_a_running_child_gets_a_heartbeat_each_tick(
    store: Store, popen: PopenRecorder
) -> None:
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


def test_popen_oserror_fails_the_row(store: Store, popen: PopenRecorder) -> None:
    """Validates run_data_request_poller: an interpreter that cannot start fails the
    row with the error class, and the poller carries on."""
    request_id = store.submit("fx")
    popen.error = FileNotFoundError("/no/such/python")

    _tick()

    record = store.request(request_id)
    assert record.status == "failed"
    assert record.message == "could not start: FileNotFoundError"


@pytest.mark.parametrize(
    "fault", [RuntimeError("database is down"), DatabaseUnavailableError("open")]
)
def test_a_database_fault_ends_the_tick_without_raising(
    store: Store,
    popen: PopenRecorder,
    monkeypatch: pytest.MonkeyPatch,
    fault: Exception,
) -> None:
    """Validates run_data_request_poller: the registry's function never raises, so
    a transient database fault is logged and the next tick tries again."""
    monkeypatch.setattr(
        data_requests.database_manager, "get_session", MagicMock(side_effect=fault)
    )

    data_requests.run_data_request_poller()

    assert popen.calls == []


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
    store: Store, popen: PopenRecorder, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Validates run_data_request_poller: a tick that claimed a request just before
    terminate_children ran must not start a child nobody will terminate."""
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
    assert record.message.startswith("stopped")
    assert popen.calls == []


def test_a_stale_running_request_is_reaped_by_the_orphan_reaper(
    store: Store, popen: PopenRecorder
) -> None:
    """Validates the reaper interplay: a running request whose heartbeat is older
    than the lease is failed as an orphan, and no reclaim dispatcher re-runs it, so
    the row stays failed until a real child outcome overwrites it."""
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
    """Validates the output reader: a pipe that is missing or closed under it ends the
    reader without an exception in a daemon thread."""
    if stream is not None:
        stream.close()
    tail: deque[str] = deque()

    data_requests._pump("fx", stream, tail)

    assert not tail
