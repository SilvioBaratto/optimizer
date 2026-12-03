"""Start requests for the ingestion data jobs, kept as ``background_jobs`` rows.

The cockpit and ``portopt <job> --detach`` run in a process that does not own the
scheduler, so they leave a request in the database and the scheduler's poller picks
it up. A request is one row of job type ``data_request:<name>`` (see
:func:`portopt_db.data_jobs.request_job_type`): ``pending`` until the poller claims
it, ``running`` while the child process works, then ``completed`` or ``failed``. The
prefix keeps these rows out of the scheduler's own job slots, and the table's
partial unique index on active rows allows one request per job name at a time.

The repository never commits; the caller owns the transaction.
"""

from __future__ import annotations

import unicodedata
import uuid
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Any, cast

from sqlalchemy import ColumnElement, CursorResult, and_, func, select, update
from sqlalchemy.exc import IntegrityError

from portopt_db.data_jobs import (
    DATA_JOB_NAMES,
    REQUEST_JOB_PREFIX,
    request_job_type,
    validate_args,
)
from portopt_db.models.jobs.background_job import BackgroundJob
from portopt_db.repository import RepositoryBase

_PENDING = "pending"
_RUNNING = "running"
_COMPLETED = "completed"
_FAILED = "failed"
_ACTIVE_STATUSES = (_PENDING, _RUNNING)

MESSAGE_LIMIT = 300
_REQUESTER_LIMIT = 100

# Control, format (bidi overrides, zero-width), surrogate, line-separator and
# paragraph-separator characters: invisible in a status line, they can reorder or
# split what a person reads, and a lone surrogate cannot be encoded for the driver.
_HIDDEN_CATEGORIES = frozenset({"Cc", "Cf", "Cs", "Zl", "Zp"})

# Rows are written with UPDATE statements, so an object the session already holds
# would otherwise be returned with the attributes it had before the write.
_FRESH_READ = {"populate_existing": True}


class RequestAlreadyActiveError(Exception):
    """A data job already has a request waiting or running.

    Attributes:
        existing_id: The id of the request that holds the job name.
        status: Its status, ``pending`` or ``running``.
    """

    def __init__(self, name: str, existing_id: uuid.UUID, status: str) -> None:
        super().__init__(f"A request for {name} is already {status}.")
        self.existing_id = existing_id
        self.status = status


@dataclass(frozen=True)
class RequestRecord:
    """One request as the cockpit and the poller read it.

    Attributes:
        id: The request's ``background_jobs`` id.
        name: The data job's CLI name, or ``""`` for a row whose stored request is
            damaged (not an object, or naming no data job of its job type); the
            poller refuses such a row.
        args: The validated arguments the requester stored.
        status: ``pending``, ``running``, ``completed`` or ``failed``.
        message: The result text of a completed request or the error of a failed
            one, ``""`` when neither is set.
        requested_by: Who asked, as the requester labelled itself.
        requested_at: When the request was made (UTC).
        finished_at: When it reached a terminal status, or ``None``.
    """

    id: uuid.UUID
    name: str
    args: dict[str, object]
    status: str
    message: str
    requested_by: str
    requested_at: datetime
    finished_at: datetime | None


def _as_utc(value: datetime) -> datetime:
    # SQLite returns a timezone-aware column naive; the stored value is UTC.
    if value.tzinfo is None:
        return value.replace(tzinfo=timezone.utc)
    return value.astimezone(timezone.utc)


def _cleaned(text: object, limit: int) -> str:
    # Cut before scanning so a huge value costs no more than a short one.
    shown = str(text)[:limit]
    return "".join(
        " " if unicodedata.category(char) in _HIDDEN_CATEGORIES else char
        for char in shown
    )


def _is_request_row() -> ColumnElement[bool]:
    # The prefix holds a LIKE wildcard, so it has to be escaped.
    return BackgroundJob.job_type.startswith(REQUEST_JOB_PREFIX, autoescape=True)


def _known_name(job_type: str, stored_name: object) -> str:
    # The name must agree with the job type whose slot the row holds, or a request
    # could run one job under another's slot.
    if (
        isinstance(stored_name, str)
        and stored_name in DATA_JOB_NAMES
        and job_type == request_job_type(stored_name)
    ):
        return stored_name
    return ""


def _stored_message(row: BackgroundJob) -> str:
    if row.error:
        return row.error
    stored = row.result.get("message") if isinstance(row.result, Mapping) else None
    return stored if isinstance(stored, str) else ""


def _to_record(row: BackgroundJob) -> RequestRecord:
    extra = row.extra if isinstance(row.extra, Mapping) else {}
    stored_args = extra.get("args")
    requested_by = extra.get("requested_by")
    return RequestRecord(
        id=row.id,
        name=_known_name(row.job_type, extra.get("name")),
        args=dict(stored_args) if isinstance(stored_args, Mapping) else {},
        status=row.status,
        message=_stored_message(row),
        requested_by=requested_by if isinstance(requested_by, str) else "",
        requested_at=_as_utc(row.started_at),
        finished_at=_as_utc(row.finished_at) if row.finished_at else None,
    )


class DataJobRequestRepository(RepositoryBase):
    """Reads and writes the ``data_request:<name>`` rows of ``background_jobs``."""

    def submit(
        self, name: str, args: Mapping[str, object], *, requested_by: str
    ) -> uuid.UUID:
        """Record a request to start a data job.

        The row is stamped with a start time and a heartbeat when it is inserted:
        the ingestion orphan reaper fails any pending or running row whose heartbeat
        is missing or older than its lease, so a request without one could be failed
        before the poller claims it. The poller expires an unclaimed request sooner
        than that lease, so a person sees the expiry message, not the orphan one.

        Args:
            name: The data job's CLI name.
            args: The job's arguments; checked and normalised before they are stored.
            requested_by: A short label for the requester, such as ``cockpit``.

        Returns:
            The new request's id.

        Raises:
            DataJobError: If ``name`` or ``args`` are not a valid request.
            RequestAlreadyActiveError: If the job already has a pending or running
                request, including one that another writer inserted since the check.
        """
        clean_args = validate_args(name, args)
        job_type = request_job_type(name)
        self._refuse_if_active(name, job_type)
        now = datetime.now(timezone.utc)
        row = BackgroundJob(
            job_type=job_type,
            status=_PENDING,
            extra={
                "name": name,
                "args": clean_args,
                "requested_by": _cleaned(requested_by, _REQUESTER_LIMIT),
            },
            started_at=now,
            last_heartbeat_at=now,
        )
        # A lost race on the active-slot unique index aborts a PostgreSQL
        # transaction; the SAVEPOINT confines that to this insert and leaves the
        # caller's session usable.
        try:
            with self.session.begin_nested():
                self.session.add(row)
        except IntegrityError:
            self._refuse_if_active(name, job_type)
            raise
        return row.id

    def claim_next(
        self,
        *,
        now: datetime,
        max_age_seconds: int,
        worker_host: str,
        worker_pid: int,
    ) -> RequestRecord | None:
        """Take the oldest waiting request, after expiring the ones nobody took.

        Every pending request older than ``max_age_seconds`` is first failed with an
        ``expired`` message. The oldest remaining one is then claimed with an UPDATE
        guarded on ``status = 'pending'``, so two claimers never get the same row,
        even under PostgreSQL's READ COMMITTED isolation.

        Args:
            now: The current time; the claim's heartbeat and the expiry cut-off.
            max_age_seconds: How long a request may wait before it expires.
            worker_host: The claiming host, kept for observability.
            worker_pid: The claiming process id, kept for observability.

        Returns:
            The claimed request, now ``running``, or ``None`` when none is waiting.
        """
        moment = _as_utc(now)
        self._expire_stale(moment, max_age_seconds)
        for request_id in self._pending_ids():
            if self._claim(request_id, moment, worker_host, worker_pid):
                return self.get(request_id)
        return None

    def heartbeat(self, request_id: uuid.UUID, *, now: datetime) -> None:
        """Renew the lease of a running request.

        A request that is not running, for example one the reaper already failed, is
        left as it is.

        Args:
            request_id: The request's id.
            now: The heartbeat time.
        """
        self.session.execute(
            update(BackgroundJob)
            .where(BackgroundJob.id == request_id, BackgroundJob.status == _RUNNING)
            .values(last_heartbeat_at=_as_utc(now))
            .execution_options(synchronize_session=False)
        )

    def finish(
        self, request_id: uuid.UUID, *, ok: bool, message: str, now: datetime
    ) -> None:
        """Record how a request ended.

        The message is cut at 300 characters and each control character becomes a
        space. It is stored as ``result`` for a completed request and as ``error``
        for a failed one. The outcome is written whatever the row's status, so a
        child's real result replaces an orphan verdict the reaper reached first.

        Args:
            request_id: The request's id.
            ok: Whether the job succeeded.
            message: A one-line summary of the outcome.
            now: The finish time.
        """
        text = _cleaned(message, MESSAGE_LIMIT)
        outcome: dict[str, Any] = (
            {"status": _COMPLETED, "result": {"message": text}, "error": None}
            if ok
            else {"status": _FAILED, "result": None, "error": text}
        )
        self.session.execute(
            update(BackgroundJob)
            .where(BackgroundJob.id == request_id)
            .values(finished_at=_as_utc(now), **outcome)
            .execution_options(synchronize_session=False)
        )

    def get(self, request_id: uuid.UUID) -> RequestRecord | None:
        """Read one request.

        Args:
            request_id: The request's id.

        Returns:
            The request, or ``None`` when no request row has that id.
        """
        row = self.session.execute(
            select(BackgroundJob).where(
                BackgroundJob.id == request_id, _is_request_row()
            ),
            execution_options=_FRESH_READ,
        ).scalar_one_or_none()
        return _to_record(row) if row is not None else None

    def latest_by_name(self) -> dict[str, RequestRecord]:
        """Read the newest request of each data job, whatever its status.

        Returns:
            The newest request per job name; a name never requested is absent. A
            damaged row is still the newest of its name and reads back with an
            empty ``name``.
        """
        newest = (
            select(
                BackgroundJob.job_type,
                func.max(BackgroundJob.started_at).label("started_at"),
            )
            .where(_is_request_row())
            .group_by(BackgroundJob.job_type)
            .subquery()
        )
        rows = self.session.execute(
            select(BackgroundJob)
            .join(
                newest,
                and_(
                    BackgroundJob.job_type == newest.c.job_type,
                    BackgroundJob.started_at == newest.c.started_at,
                ),
            )
            .order_by(BackgroundJob.started_at, BackgroundJob.id),
            execution_options=_FRESH_READ,
        ).scalars()
        latest: dict[str, RequestRecord] = {}
        for row in rows:
            name = row.job_type.removeprefix(REQUEST_JOB_PREFIX)
            if name in DATA_JOB_NAMES:
                latest[name] = _to_record(row)
        return latest

    def _active_row(self, job_type: str) -> BackgroundJob | None:
        return self.session.execute(
            select(BackgroundJob)
            .where(
                BackgroundJob.job_type == job_type,
                BackgroundJob.status.in_(_ACTIVE_STATUSES),
            )
            .limit(1),
            execution_options=_FRESH_READ,
        ).scalar_one_or_none()

    def _refuse_if_active(self, name: str, job_type: str) -> None:
        active = self._active_row(job_type)
        if active is not None:
            raise RequestAlreadyActiveError(name, active.id, active.status)

    def _expire_stale(self, now: datetime, max_age_seconds: int) -> None:
        self.session.execute(
            update(BackgroundJob)
            .where(
                _is_request_row(),
                BackgroundJob.status == _PENDING,
                BackgroundJob.started_at < now - timedelta(seconds=max_age_seconds),
            )
            .values(
                status=_FAILED,
                error=(
                    "expired: the scheduler did not pick this request up "
                    f"within {max_age_seconds} s"
                ),
                finished_at=now,
            )
            .execution_options(synchronize_session=False)
        )

    def _pending_ids(self) -> list[uuid.UUID]:
        return list(
            self.session.execute(
                select(BackgroundJob.id)
                .where(_is_request_row(), BackgroundJob.status == _PENDING)
                .order_by(BackgroundJob.started_at, BackgroundJob.id)
            ).scalars()
        )

    def _claim(
        self, request_id: uuid.UUID, now: datetime, worker_host: str, worker_pid: int
    ) -> bool:
        result = self.session.execute(
            update(BackgroundJob)
            .where(BackgroundJob.id == request_id, BackgroundJob.status == _PENDING)
            .values(
                status=_RUNNING,
                last_heartbeat_at=now,
                worker_host=worker_host,
                worker_pid=worker_pid,
            )
            .execution_options(synchronize_session=False)
        )
        return cast("CursorResult[Any]", result).rowcount == 1
