"""Starts the data jobs people ask for, each as a child process of the scheduler.

The cockpit runs outside the daemon, so a request to start one of the ingestion data
jobs is one ``background_jobs`` row of job type ``data_request:<name>`` (see
:mod:`portopt_db.data_jobs`). :func:`run_data_request_poller` is the scheduler job
that serves them. One tick, in this order:

1. every child the poller started is polled: a live one has its row's lease renewed,
   a finished one ends its row as completed or failed;
2. while fewer than ``SCHEDULER_DATA_REQUEST_MAX_CHILDREN`` children live, the oldest
   waiting request is claimed;
3. a claimed request is checked again, because the row is untrusted input, and then
   started as ``python -m app.cli <job> ...``.

The child runs the same CLI an operator would, so the job claims its own slot, writes
its own progress and ends the way a manual run does. The poller only reports how the
process ended. At shutdown :func:`terminate_children` stops the children and settles
their rows, because nothing runs the next tick.
"""

from __future__ import annotations

import contextlib
import json
import logging
import os
import re
import socket
import subprocess
import sys
import threading
import time
import uuid
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import IO

from portopt_db.data_job_requests import DataJobRequestPort, RequestRecord
from portopt_db.data_jobs import (
    DATA_JOB_NAMES,
    REQUEST_JOB_PREFIX,
    DataJobError,
    build_argv,
    request_job_type,
    slot_for,
    validate_args,
)
from portopt_db.repositories.jobs import DataJobRequestRepository
from portopt_db.resilience import DatabaseUnavailableError
from sqlalchemy.orm import Session

from app.config import settings
from app.database import database_manager
from app.repositories.jobs.background_job_repository import BackgroundJobRepository
from app.services.jobs.background_job import JobAlreadyRunningError
from app.utils.log_redaction import redact_secrets

logger = logging.getLogger(__name__)

# A stored request is a name, a handful of short arguments and a requester label, a few
# hundred bytes at most; anything larger was not written by the cockpit.
MAX_REQUEST_BYTES = 4096

# How long the children together get to exit after SIGTERM before the rest are killed.
# The shutdown budget is this plus _KILL_REAP_SECONDS for each child that has to be
# killed, ahead of the scheduler drain (see app.worker._drain_and_shutdown).
CHILD_STOP_TIMEOUT_SECONDS = 10.0

_TAIL_LINES = 20
_READER_JOIN_SECONDS = 2.0
_KILL_REAP_SECONDS = 2.0
# The redaction patterns can backtrack quadratically on a very long line, so only the
# head of a line is scanned.
_REDACTION_SCAN_CHARS = 4096
_COMPLETED_MESSAGE = "completed"
# `daily` and `refetch-all` run their steps one after the other and exit 0 whatever those
# steps did, and they own no slot row, so the request row cannot say more than that they
# ended. The steps' own rows say how each went.
_COMPOSITE_JOBS = frozenset({"daily", "refetch-all"})
_STEPS_MESSAGE = "finished; see the rows of its steps"
_REFUSED_PREFIX = "refused: "
_STOPPED_MESSAGE = "stopped: the scheduler is shutting down"
_SEE_SCHEDULER_LOG = "see the scheduler log"
_START_FAILED_MESSAGE = f"could not start the job; {_SEE_SCHEDULER_LOG}"
# Metric labels for what is not one of the 13 jobs: a request whose job name cannot be
# trusted, and a fault of the poller itself. Fixed values keep the cardinality bounded.
_UNKNOWN_DOMAIN = f"{REQUEST_JOB_PREFIX}unknown"
_POLLER_DOMAIN = f"{REQUEST_JOB_PREFIX}poller"
# The CLI has no common format for the reason a job failed. `add-instrument` prefixes
# the one line it prints for a person with its own name, and its `AddInstrumentError`
# texts are written for that person; every other job reports through log records and
# library output. Only that line is trusted to be meant for a reader, because a line in
# any other shape, or under another job's name, can be whatever the child's code printed.
_ADD_INSTRUMENT = "add-instrument"
_CLI_FAILURE_LINE = re.compile(re.escape(_ADD_INSTRUMENT) + r": \S")
# What a user must not see (standard 2.15.2) even behind the CLI's prefix: an exception
# name, a URL or connection string, a host or port, an address or a path.
_TECHNICAL_DETAIL = re.compile(
    r"""(?x)
    (?:Error|Exception)\b
    | ://
    | @\w
    | \b\d{1,3}(?:\.\d{1,3}){3}\b
    | [\w.-]:\d{2,5}\b
    | (?<![\w/])/[\w.-]+/
    | (?i:\b(?:localhost|hostname|host|port|dsn|dbname|password|passwd)\b)
    """
)
_TRACEBACK_HEADER = "Traceback (most recent call last)"
# A message written for a person is a sentence; a longer line is dumped output.
_MAX_KEPT_CHARS = 1000
# Without this the child's stdout is block-buffered when it is a pipe, so its stderr
# lines overtake it: the last line read is then not the last one written, and the
# daemon log shows the output late.
_CHILD_ENV = {"PYTHONUNBUFFERED": "1"}


class _ShuttingDown(Exception):
    """A child was about to start while the daemon was already stopping its own."""


@dataclass(frozen=True)
class _Child:
    """A running job: its process, the last lines it wrote and the thread reading them."""

    name: str
    process: subprocess.Popen[str]
    tail: deque[str]
    reader: threading.Thread


@dataclass(frozen=True)
class _FailureText:
    """What a failed child's row tells the user and what only the log adds to it."""

    stored: str
    logged: str


@dataclass(frozen=True)
class _Tick:
    """What one tick works with; the session belongs to the tick alone."""

    session: Session
    queue: DataJobRequestPort
    jobs: BackgroundJobRepository
    now: datetime


# The poller thread and the shutdown path both reach the children. APScheduler runs
# one tick at a time (max_instances is 1), so only the shutdown thread competes.
_lock = threading.Lock()
_children: dict[uuid.UUID, _Child] = {}
_stopping = False


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


def run_data_request_poller(clock: Callable[[], datetime] = _utc_now) -> None:
    """Run one tick of the data job request poller; the scheduler's registry calls it.

    Never raises: a fault is logged and counted as a failure of the poller, and the
    next tick tries again.

    Args:
        clock: Returns the current UTC time; a test injects its own.
    """
    try:
        with database_manager.get_session() as session:
            tick = _Tick(
                session=session,
                queue=DataJobRequestRepository(session),
                jobs=BackgroundJobRepository(session),
                now=clock(),
            )
            _settle_children(tick)
            _claim_and_dispatch(tick)
    except DatabaseUnavailableError as exc:
        logger.warning("data-request poller: tick skipped, %s", exc)
        _count_failure(_POLLER_DOMAIN)
    except Exception:
        logger.exception("data-request poller: tick failed (non-fatal)")
        _count_failure(_POLLER_DOMAIN)


def terminate_children(timeout_seconds: float = CHILD_STOP_TIMEOUT_SECONDS) -> None:
    """Stop every child the poller started and settle their rows, for shutdown.

    Each live child gets SIGTERM and then up to ``timeout_seconds`` in all to exit;
    one that is still alive after that is killed. Afterwards the poller claims and
    starts nothing more. The row of each child is then ended in a session of its
    own, because no later tick will do it: a child that was signalled is failed as
    stopped, one that had already exited keeps its real outcome. A database fault
    while settling is logged and counted, and the rows are left to the orphan reaper.

    Args:
        timeout_seconds: How long the children together may take to exit before the
            rest are killed.
    """
    global _stopping
    with _lock:
        _stopping = True
        children = list(_children.items())
    signalled = {request_id for request_id, c in children if c.process.poll() is None}
    _stop_processes(
        [c.process for request_id, c in children if request_id in signalled],
        timeout_seconds,
    )
    _settle_stopped(children, signalled)


def _stop_processes(
    processes: list[subprocess.Popen[str]], timeout_seconds: float
) -> None:
    for process in processes:
        process.terminate()
    deadline = time.monotonic() + timeout_seconds
    for process in processes:
        try:
            process.wait(timeout=max(0.0, deadline - time.monotonic()))
        except subprocess.TimeoutExpired:
            _kill(process)


def _kill(process: subprocess.Popen[str]) -> None:
    process.kill()
    with contextlib.suppress(subprocess.TimeoutExpired):
        process.wait(timeout=_KILL_REAP_SECONDS)


def _settle_stopped(
    children: list[tuple[uuid.UUID, _Child]], signalled: set[uuid.UUID]
) -> None:
    if not children:
        return
    # A session of its own: the tick that owns the poller's may still be running.
    try:
        with database_manager.get_session() as session:
            queue = DataJobRequestRepository(session)
            now = _utc_now()
            for request_id, child in children:
                _settle_stopped_child(queue, now, request_id, child, signalled)
            session.commit()
    except Exception as exc:
        logger.warning(
            "data-request poller: could not settle %d request(s) at shutdown: %s",
            len(children),
            exc,
            exc_info=True,
        )
        _count_failure(_POLLER_DOMAIN)
    with _lock:
        for request_id, _child in children:
            _children.pop(request_id, None)


def _settle_stopped_child(
    queue: DataJobRequestPort,
    now: datetime,
    request_id: uuid.UUID,
    child: _Child,
    signalled: set[uuid.UUID],
) -> None:
    status = child.process.poll()
    if status == 0:
        queue.finish(request_id, ok=True, message=_success_message(child.name), now=now)
        return
    if status is None or request_id in signalled:
        queue.finish(request_id, ok=False, message=_STOPPED_MESSAGE, now=now)
        _report_failure(request_id, child.name, _STOPPED_MESSAGE)
        return
    child.reader.join(_READER_JOIN_SECONDS)
    failure = _describe_failure(status, child)
    queue.finish(request_id, ok=False, message=failure.stored, now=now)
    _report_failure(request_id, child.name, failure.logged)


def _live_children() -> list[tuple[uuid.UUID, _Child]]:
    with _lock:
        return list(_children.items())


def _has_room() -> bool:
    with _lock:
        return (
            not _stopping
            and len(_children) < settings.scheduler_data_request_max_children
        )


def _settle_children(tick: _Tick) -> None:
    for request_id, child in _live_children():
        status = child.process.poll()
        if status is None:
            tick.queue.heartbeat(request_id, now=tick.now)
        else:
            _settle_exited(tick, request_id, child, status)
    tick.session.commit()


def _settle_exited(
    tick: _Tick, request_id: uuid.UUID, child: _Child, status: int
) -> None:
    # The pipe can hold output the reader has not logged yet, and the last line is
    # the reason the child gives for failing.
    child.reader.join(_READER_JOIN_SECONDS)
    if status == 0:
        _end(tick, request_id, ok=True, message=_success_message(child.name))
    else:
        failure = _describe_failure(status, child)
        _end(tick, request_id, ok=False, message=failure.stored)
        _report_failure(request_id, child.name, failure.logged)
    with _lock:
        _children.pop(request_id, None)


def _success_message(name: str) -> str:
    return _STEPS_MESSAGE if name in _COMPOSITE_JOBS else _COMPLETED_MESSAGE


def _exit_status_text(status: int) -> str:
    return f"exited with status {status}"


def _describe_failure(status: int, child: _Child) -> _FailureText:
    """Decide what a failed child's row says and what the log keeps for itself.

    The row is shown in the cockpit, so it holds the child's last line only when that
    is a message the CLI wrote for a person. Any other last line (a log record, an
    exception, a driver error) is technical detail: the row gets the exit status and a
    pointer to the log, and the log record of the failure carries the withheld line.
    A kept line is not logged again, because the reader already logged it at INFO.

    Args:
        status: The child's non-zero exit status.
        child: The failed child, whose reader has been joined.

    Returns:
        The text to store on the row and the detail for the failure's log record.
    """
    summary = _exit_status_text(status)
    tail = list(child.tail)
    # Redacted first because the line is stored or logged, and a child can echo a URL
    # that carries a credential (an uncaught HTTP error, for one).
    last = _printable(redact_secrets(tail[-1][:_REDACTION_SCAN_CHARS])) if tail else ""
    if _is_cli_failure_message(last, tail):
        return _FailureText(stored=last, logged=summary)
    withheld = f"; last output withheld from the row: {last}" if last else ""
    return _FailureText(
        stored=f"{summary}; {_SEE_SCHEDULER_LOG}", logged=f"{summary}{withheld}"
    )


def _is_cli_failure_message(line: str, tail: list[str]) -> bool:
    # A traceback anywhere in the tail means the last line is the end of one, or follows
    # one, whatever prefix it carries.
    return (
        len(line) <= _MAX_KEPT_CHARS
        and _CLI_FAILURE_LINE.match(line) is not None
        and _TECHNICAL_DETAIL.search(line) is None
        and not any(_TRACEBACK_HEADER in entry for entry in tail)
    )


def _printable(text: str) -> str:
    return "".join(c if c.isprintable() else " " for c in text).strip()


def _metric_domain(name: str) -> str:
    return request_job_type(name) if name in DATA_JOB_NAMES else _UNKNOWN_DOMAIN


def _report_failure(
    request_id: uuid.UUID,
    name: str,
    detail: str,
    level: int = logging.WARNING,
    *,
    exc_info: bool = False,
) -> None:
    logger.log(
        level,
        "data-request %s (request %s): %s",
        name or "unknown",
        request_id,
        detail,
        exc_info=exc_info,
    )
    _count_failure(_metric_domain(name))


def _count_failure(domain: str) -> None:
    if not settings.enable_metrics:
        return
    from app import metrics

    metrics.jobs_failed_total.labels(domain=domain).inc()


def _end(tick: _Tick, request_id: uuid.UUID, *, ok: bool, message: str) -> None:
    tick.queue.finish(request_id, ok=ok, message=message, now=tick.now)
    tick.session.commit()


def _claim_and_dispatch(tick: _Tick) -> None:
    host, pid = socket.gethostname(), os.getpid()
    while _has_room():
        record = tick.queue.claim_next(
            now=tick.now,
            max_age_seconds=settings.scheduler_data_request_max_age_seconds,
            worker_host=host,
            worker_pid=pid,
        )
        # claim_next writes the expiry of stale requests even when it claims nothing,
        # and the claim has to be durable before the child exists: a crash after the
        # spawn would otherwise leave a pending row whose child is running.
        tick.session.commit()
        if record is None:
            return
        _dispatch(tick, record)


def _dispatch(tick: _Tick, record: RequestRecord) -> None:
    reason = _refusal(tick, record)
    if reason is None:
        _start(tick, record)
        return
    _end(tick, record.id, ok=False, message=reason)
    _report_failure(record.id, record.name, reason)


def _refusal(tick: _Tick, record: RequestRecord) -> str | None:
    problem = _invalid_request(record)
    if problem is not None:
        return f"{_REFUSED_PREFIX}{problem}"
    holder = _slot_holder(tick, record)
    if holder is not None:
        return str(JobAlreadyRunningError(holder))
    return None


def _invalid_request(record: RequestRecord) -> str | None:
    if not record.name:
        return "the stored request is damaged"
    stored = {
        "name": record.name,
        "args": record.args,
        "requested_by": record.requested_by,
    }
    if len(json.dumps(stored)) > MAX_REQUEST_BYTES:
        return "the stored request is too large"
    try:
        validate_args(record.name, record.args)
    except DataJobError as exc:
        return str(exc)
    return None


def _slot_holder(tick: _Tick, record: RequestRecord) -> str | None:
    slot = slot_for(record.name, record.args)
    if slot is None:
        return None
    busy, existing_id = tick.jobs.is_any_running(slot)
    return existing_id if busy else None


def _start(tick: _Tick, record: RequestRecord) -> None:
    try:
        argv = [sys.executable, "-m", "app.cli", *build_argv(record.name, record.args)]
        _launch(record, argv)
    except _ShuttingDown:
        _end(tick, record.id, ok=False, message=_STOPPED_MESSAGE)
        _report_failure(record.id, record.name, _STOPPED_MESSAGE)
    except Exception as exc:
        # The exception can quote paths or environment details that a cockpit user has
        # no use for, so the row says only that the start failed. The log keeps it.
        _end(tick, record.id, ok=False, message=_START_FAILED_MESSAGE)
        _report_failure(
            record.id,
            record.name,
            f"could not start: {type(exc).__name__}: {exc}",
            logging.ERROR,
            exc_info=True,
        )


def _launch(record: RequestRecord, argv: list[str]) -> None:
    # The stop check and the spawn share the lock with terminate_children, so a child
    # is either in its snapshot or never starts.
    with _lock:
        if _stopping:
            raise _ShuttingDown
        # A list argv with no shell: the request row is untrusted and no part of it is
        # ever parsed by one. Undecodable output is replaced, because a reader that
        # dies on it would leave the pipe full and the child blocked on its next write.
        process = subprocess.Popen(  # noqa: S603 - validated tokens, no shell
            argv,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            env={**os.environ, **_CHILD_ENV},
            shell=False,
        )
        try:
            child = _watch(record.name, process)
        except Exception:
            # A child nobody reads would block on a full pipe and never be settled.
            _kill(process)
            raise
        # Registered only once its reader runs, so a failed start leaves no entry
        # that a later tick would wait on forever.
        _children[record.id] = child


def _watch(name: str, process: subprocess.Popen[str]) -> _Child:
    tail: deque[str] = deque(maxlen=_TAIL_LINES)
    reader = threading.Thread(
        target=_pump,
        args=(name, process.stdout, tail),
        name=f"data-request-{name}",
        daemon=True,
    )
    reader.start()
    return _Child(name=name, process=process, tail=tail, reader=reader)


def _pump(name: str, stream: IO[str] | None, tail: deque[str]) -> None:
    if stream is None:
        return
    try:
        with stream:
            for raw_line in stream:
                line = raw_line.strip()
                if line:
                    tail.append(line)
                    logger.info("data-request %s: %s", name, line)
    except (OSError, ValueError):
        # The pipe was closed under the reader; what was read stays in the tail.
        return
