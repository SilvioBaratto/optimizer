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
process ended.
"""

from __future__ import annotations

import contextlib
import json
import logging
import os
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
from portopt_db.data_jobs import DataJobError, build_argv, slot_for, validate_args
from portopt_db.repositories.jobs import DataJobRequestRepository
from portopt_db.resilience import DatabaseUnavailableError
from sqlalchemy.orm import Session

from app.config import settings
from app.database import database_manager
from app.repositories.jobs.background_job_repository import BackgroundJobRepository
from app.services.jobs.background_job import JobAlreadyRunningError

logger = logging.getLogger(__name__)

# A stored request is a name, a handful of short arguments and a requester label, a few
# hundred bytes at most; anything larger was not written by the cockpit.
MAX_REQUEST_BYTES = 4096

_TAIL_LINES = 20
_READER_JOIN_SECONDS = 2.0
_KILL_REAP_SECONDS = 2.0
_COMPLETED_MESSAGE = "completed"
_REFUSED_PREFIX = "refused: "
_STOPPED_MESSAGE = "stopped: the scheduler is shutting down"


class _ShuttingDown(Exception):
    """A child was about to start while the daemon was already stopping its own."""


@dataclass(frozen=True)
class _Child:
    """A running job: its process, the last lines it wrote and the thread reading them."""

    process: subprocess.Popen[str]
    tail: deque[str]
    reader: threading.Thread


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

    Never raises: a database fault is logged and the next tick tries again.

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
    except Exception:
        logger.exception("data-request poller: tick failed (non-fatal)")


def terminate_children(timeout_seconds: float = 10.0) -> None:
    """Stop every child the poller started, for the daemon's shutdown.

    Each live child gets SIGTERM and then up to ``timeout_seconds`` in all to exit;
    one that is still alive after that is killed. Afterwards the poller claims and
    starts nothing more.

    Args:
        timeout_seconds: How long the children together may take to exit before the
            rest are killed.
    """
    global _stopping
    with _lock:
        _stopping = True
        live = [c.process for c in _children.values() if c.process.poll() is None]
    for process in live:
        process.terminate()
    deadline = time.monotonic() + timeout_seconds
    for process in live:
        try:
            process.wait(timeout=max(0.0, deadline - time.monotonic()))
        except subprocess.TimeoutExpired:
            _kill(process)


def _kill(process: subprocess.Popen[str]) -> None:
    process.kill()
    with contextlib.suppress(subprocess.TimeoutExpired):
        process.wait(timeout=_KILL_REAP_SECONDS)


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
            continue
        # The pipe can hold output the reader has not logged yet, and the last line is
        # the reason the child gives for failing.
        child.reader.join(_READER_JOIN_SECONDS)
        message = _COMPLETED_MESSAGE if status == 0 else _failure_message(status, child)
        _end(tick, request_id, ok=status == 0, message=message)
        with _lock:
            _children.pop(request_id, None)
    tick.session.commit()


def _failure_message(status: int, child: _Child) -> str:
    lines = list(child.tail)
    return lines[-1] if lines else f"exited with status {status}"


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
    else:
        _end(tick, record.id, ok=False, message=reason)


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
    argv = [sys.executable, "-m", "app.cli", *build_argv(record.name, record.args)]
    try:
        _launch(record, argv)
    except _ShuttingDown:
        _end(tick, record.id, ok=False, message=_STOPPED_MESSAGE)
    except OSError as exc:
        _end(
            tick,
            record.id,
            ok=False,
            message=f"could not start: {type(exc).__name__}",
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
            shell=False,
        )
        tail: deque[str] = deque(maxlen=_TAIL_LINES)
        reader = threading.Thread(
            target=_pump,
            args=(record.name, process.stdout, tail),
            name=f"data-request-{record.name}",
            daemon=True,
        )
        _children[record.id] = _Child(process=process, tail=tail, reader=reader)
        reader.start()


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
