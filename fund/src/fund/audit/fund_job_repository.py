"""``FundJobRepository`` — atomic job-slot mechanics for the fund daemon.

The ``background_jobs`` *model* lives in ``portopt_db`` (shared schema,
Alembic-owned); the fund daemon needs its own *behavior* over it — a
boundary-clean mirror of the ingestion ``BackgroundJobRepository`` that never
imports ``ingestion.app``. :meth:`claim_or_create` keeps at most one active row per
``job_type``; :data:`FUND_JOB_TYPES` names the three fund job types (the rebalance
sweep, the drift monitor and the NAV mark).

Unlike the other ``fund.audit`` repositories (which open no session and leave the
commit to the caller, D1), this repo **owns its own short transactions**: the
atomic slot claim and every lifecycle transition (``mark_running`` →
``update_heartbeat`` → ``mark_done``) must *land* — be durable and visible to a
reaper or observer running in another process — the moment they succeed. That is
the one documented exception to the fund "no commit" rule. The two bulk failures
are the exception's exception and do **not** commit, their callers own the commit:
:meth:`reap_orphans` flushes, mirroring the ingestion reaper, and
:meth:`fail_active_slots_of` calls no ``flush``.

Liveness is a **heartbeat lease**, not a host/PID identity check: a claim is
reaped only once ``last_heartbeat_at`` is NULL or older than the lease TTL, with
**no** ``worker_host``/``worker_pid`` clause. Those columns serve observability and
:meth:`fail_active_slots_of`, which ``fund.worker`` calls on a forced exit (a
timed-out drain or a dead scheduler thread). Run exactly one daemon per DB.
"""

from __future__ import annotations

import os
import socket
import uuid
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import Any, cast

from portopt_db.models import BackgroundJob
from portopt_db.models.jobs.background_job import FUND_JOB_TYPES
from portopt_db.repository import RepositoryBase
from sqlalchemy import (
    CursorResult,
    Integer,
    Result,
    Select,
    and_,
    exists,
    func,
    insert,
    literal,
    or_,
    select,
    update,
)
from sqlalchemy.exc import IntegrityError

_ACTIVE_STATUSES: tuple[str, ...] = ("pending", "running")

# First key of the two-int advisory lock (ASCII "fund"), so the per-job_type lock
# cannot collide with another subsystem hashing into the same one-int key space.
_CLAIM_LOCK_NAMESPACE = 0x66756E64


@dataclass(frozen=True)
class StartedJob:
    """When one ``background_jobs`` row started and how it stands.

    Attributes:
        job_type: The row's ``job_type``.
        status: The row's ``status`` as stored.
        started_at: The row's stored start time.
        finished_at: The stored finish time, or ``None`` when none is stored.
    """

    job_type: str
    status: str
    started_at: datetime
    finished_at: datetime | None


@dataclass(frozen=True)
class JobProgress:
    """How far the newest ``background_jobs`` row of one job type has got.

    Attributes:
        job_type: The row's ``job_type``.
        status: The row's ``status`` as stored.
        current: Units of work done, as the job reported them.
        total: Units of work expected, ``0`` while the job has not said.
        finished_at: The stored finish time, or ``None`` when none is stored.
    """

    job_type: str
    status: str
    current: int
    total: int
    finished_at: datetime | None


def _newest_row_per_type(
    job_types: Sequence[str],
) -> Select[str, str, int, int, datetime | None]:
    """Select the progress columns of the newest row of each of ``job_types``."""
    newest = (
        select(
            BackgroundJob.job_type,
            func.max(BackgroundJob.started_at).label("started_at"),
        )
        .where(BackgroundJob.job_type.in_(job_types))
        .group_by(BackgroundJob.job_type)
        .subquery()
    )
    return (
        select(
            BackgroundJob.job_type,
            BackgroundJob.status,
            BackgroundJob.current,
            BackgroundJob.total,
            BackgroundJob.finished_at,
        )
        .join(
            newest,
            and_(
                BackgroundJob.job_type == newest.c.job_type,
                BackgroundJob.started_at == newest.c.started_at,
            ),
        )
        .order_by(BackgroundJob.started_at, BackgroundJob.id)
    )


def _rows_affected(result: Result[Any]) -> int:
    """DML rows-affected for a slot transition.

    SQLAlchemy's ``Result`` stub omits ``rowcount`` — it lives on the
    ``CursorResult`` a DML ``execute`` actually returns — so the cast restores the
    attribute without changing runtime behaviour.
    """
    return int(cast("CursorResult[Any]", result).rowcount or 0)


class FundJobRepository(RepositoryBase):
    """Atomic per-``job_type`` slot + heartbeat-lease reaper on ``background_jobs``."""

    def _recover_session(self) -> None:
        """Roll back a session a failed flush left refusing every statement.

        The slot transitions share the caller's work session, so a flush error
        swallowed by the work leaves it in the partial-rollback state, where even
        the terminal ``mark_done`` would raise ``PendingRollbackError`` and strand
        the slot as ``running`` until the lease expires. The failed flush already
        rolled the database transaction back, so this only discards state that is
        gone anyway.
        """
        if not self.session.is_active:
            self.session.rollback()

    def _serialise_claims(self, job_type: str) -> None:
        """Queue concurrent claimants of *job_type* behind one another.

        ``background_jobs`` has no unique guard on active rows, and under
        PostgreSQL's READ COMMITTED two concurrent ``INSERT … WHERE NOT EXISTS``
        statements cannot see each other's uncommitted row, so both would insert.
        A transaction-scoped advisory lock makes the second claimant wait for the
        first one's commit, after which its guard sees the committed row. SQLite
        already serialises writers, so it takes no lock.
        """
        if self.session.get_bind().dialect.name != "postgresql":
            return
        self.session.execute(
            select(
                func.pg_advisory_xact_lock(
                    literal(_CLAIM_LOCK_NAMESPACE, type_=Integer),
                    func.hashtext(job_type),
                )
            )
        )

    def claim_or_create(self, job_type: str) -> uuid.UUID | None:
        """Atomically create a ``pending`` job iff no active row of *job_type* exists.

        A single ``INSERT … FROM SELECT … WHERE NOT EXISTS(active row)``, run under a
        per-``job_type`` advisory lock (:meth:`_serialise_claims`), keeps at most one
        active row per ``job_type``: exactly one insert affects a row (``rowcount == 1``
        → the new UUID), the rest see the existing row and no-op (``None``). Under
        READ COMMITTED a racing claimer that slips past the lock still cannot see the
        winner's uncommitted row, so the partial unique index
        ``uq_background_jobs_active_type`` holds the line too: the loser's INSERT
        violates it and is reported as a busy slot (``None``) as well. Stamps
        ``worker_pid`` / ``worker_host`` / ``last_heartbeat_at = now`` (observability +
        the initial lease) and commits so the slot is immediately visible to other
        processes. Dialect-agnostic (PostgreSQL + SQLite).
        """
        self._recover_session()
        self._serialise_claims(job_type)
        new_id = uuid.uuid4()
        now = datetime.now(UTC)
        pid = os.getpid()
        host = socket.gethostname()
        tbl = BackgroundJob.__table__

        conflict_exists = exists().where(
            BackgroundJob.job_type == job_type,
            BackgroundJob.status.in_(_ACTIVE_STATUSES),
        )
        source = select(
            literal(new_id, type_=tbl.c.id.type).label("id"),
            literal(job_type, type_=tbl.c.job_type.type).label("job_type"),
            literal("pending", type_=tbl.c.status.type).label("status"),
            literal(0, type_=tbl.c.current.type).label("current"),
            literal(0, type_=tbl.c.total.type).label("total"),
            literal(now, type_=tbl.c.started_at.type).label("started_at"),
            literal(pid, type_=tbl.c.worker_pid.type).label("worker_pid"),
            literal(host, type_=tbl.c.worker_host.type).label("worker_host"),
            literal(now, type_=tbl.c.last_heartbeat_at.type).label("last_heartbeat_at"),
            literal(0, type_=tbl.c.attempt.type).label("attempt"),
            literal(now, type_=tbl.c.created_at.type).label("created_at"),
            literal(now, type_=tbl.c.updated_at.type).label("updated_at"),
        ).where(~conflict_exists)
        stmt = insert(BackgroundJob).from_select(
            [
                "id",
                "job_type",
                "status",
                "current",
                "total",
                "started_at",
                "worker_pid",
                "worker_host",
                "last_heartbeat_at",
                "attempt",
                "created_at",
                "updated_at",
            ],
            source,
        )
        try:
            result = self.session.execute(stmt)
        except IntegrityError:
            self.session.rollback()
            return None
        self.session.commit()
        return new_id if _rows_affected(result) == 1 else None

    def mark_running(self, job_id: uuid.UUID) -> bool:
        """Flip a claimed slot from active → ``running``; ``True`` if a row moved.

        Status-guarded on the active statuses so a terminal row is never
        resurrected. Commits so the running state is visible to the reaper.
        """
        self._recover_session()
        stmt = (
            update(BackgroundJob)
            .where(
                BackgroundJob.id == job_id,
                BackgroundJob.status.in_(_ACTIVE_STATUSES),
            )
            .values(status="running")
        )
        result = self.session.execute(stmt)
        self.session.commit()
        return _rows_affected(result) == 1

    def update_heartbeat(self, job_id: uuid.UUID) -> bool:
        """Stamp ``last_heartbeat_at`` iff the row is still ``running``.

        Returns ``True`` when a running row was renewed, ``False`` otherwise
        (terminal, never started, or unknown ``job_id``). Commits so the reaper in
        another process sees the fresh lease and spares a live long-running step.
        """
        # Application clock, like the claim stamp and the reaper cutoff: a lease
        # renewed on the database clock but compared on this one would be reaped
        # mid-run whenever the two hosts' clocks drift by more than the TTL.
        stmt = (
            update(BackgroundJob)
            .where(
                BackgroundJob.id == job_id,
                BackgroundJob.status == "running",
            )
            .values(last_heartbeat_at=datetime.now(UTC))
        )
        result = self.session.execute(stmt)
        self.session.commit()
        return _rows_affected(result) == 1

    def mark_done(
        self,
        job_id: uuid.UUID,
        *,
        status: str,
        error: str | None = None,
    ) -> bool:
        """Move an active slot to a terminal *status* and stamp ``finished_at``.

        Status-guarded on the active statuses so a slot is finalised at most once
        (a late failure can't overwrite an already-completed row). ``True`` if a
        row moved. Commits so the slot re-opens for the next scheduled run.
        """
        self._recover_session()
        # Wall clock, not ``func.now()``: PostgreSQL's now() is the *transaction*
        # start, and the shared work session's transaction opens when the step
        # starts, so a long sweep would record a ~0s duration.
        finished = datetime.now(UTC)
        stmt = (
            update(BackgroundJob)
            .where(
                BackgroundJob.id == job_id,
                BackgroundJob.status.in_(_ACTIVE_STATUSES),
            )
            .values(
                status=status, error=error, finished_at=finished, updated_at=finished
            )
        )
        result = self.session.execute(stmt)
        self.session.commit()
        return _rows_affected(result) == 1

    def reap_orphans(
        self,
        error_msg: str,
        *,
        heartbeat_timeout_seconds: int,
    ) -> int:
        """Fail every lease-expired fund slot; return how many were reaped.

        Liveness is a pure **heartbeat lease**: a ``pending``/``running`` row is
        failed once ``last_heartbeat_at`` is NULL or older than
        ``heartbeat_timeout_seconds`` — there is deliberately **no** host/PID
        clause, so a stale row is reaped even if stamped with this very process's
        live PID (the lease *renewal*, not an identity check, is what protects a
        live long-running step). Scoped to :data:`FUND_JOB_TYPES` so a stale
        ingestion job is never touched. Caller owns the commit.
        """
        now = datetime.now(UTC)
        cutoff = now - timedelta(seconds=heartbeat_timeout_seconds)
        stale_active = (
            BackgroundJob.job_type.in_(FUND_JOB_TYPES),
            BackgroundJob.status.in_(_ACTIVE_STATUSES),
            or_(
                BackgroundJob.last_heartbeat_at.is_(None),
                BackgroundJob.last_heartbeat_at < cutoff,
            ),
        )
        stmt = (
            update(BackgroundJob)
            .where(*stale_active)
            .values(status="failed", error=error_msg, finished_at=now, updated_at=now)
        )
        # A bulk maintenance sweep: don't synchronise the caller's identity map
        # (callers re-read after the caller-owned commit). This also keeps the
        # server-side heartbeat/timeout comparison out of the ORM evaluator.
        result = self.session.execute(
            stmt, execution_options={"synchronize_session": False}
        )
        self.session.flush()
        return _rows_affected(result)

    def fail_active_slots_of(
        self, worker_pid: int, worker_host: str, *, error: str
    ) -> int:
        """Fail the active fund slots one process claimed; return how many.

        For a daemon about to exit: a running step's heartbeat dies with it, so its
        slot would otherwise stay active until a reaper fails it after its lease has
        expired. Only ``pending``/``running`` rows of :data:`FUND_JOB_TYPES` stamped
        with both ``worker_pid`` and ``worker_host`` are failed. It calls neither
        ``flush`` nor ``commit``: the caller owns the commit.

        Args:
            worker_pid: The process id stamped on the slots to fail.
            worker_host: The host name stamped on the slots to fail.
            error: The ``error`` text recorded on each failed slot.

        Returns:
            The number of rows failed.
        """
        now = datetime.now(UTC)
        result = self.session.execute(
            update(BackgroundJob)
            .where(
                BackgroundJob.job_type.in_(FUND_JOB_TYPES),
                BackgroundJob.status.in_(_ACTIVE_STATUSES),
                BackgroundJob.worker_pid == worker_pid,
                BackgroundJob.worker_host == worker_host,
            )
            .values(status="failed", error=error, finished_at=now, updated_at=now),
            execution_options={"synchronize_session": False},
        )
        return _rows_affected(result)

    def jobs_started_since(
        self, job_types: Sequence[str], since: datetime
    ) -> list[StartedJob]:
        """Return the rows of ``job_types`` that started at or after ``since``.

        Reads any job type, an ingestion one included, so a fund step can see how
        far the ingestion daemon got. Rows come in no guaranteed order.

        Args:
            job_types: The ``job_type`` values to read.
            since: Inclusive lower bound on ``started_at``.

        Returns:
            One :class:`StartedJob` per matching row; empty when none matches.
        """
        rows = self.session.execute(
            select(
                BackgroundJob.job_type,
                BackgroundJob.status,
                BackgroundJob.started_at,
                BackgroundJob.finished_at,
            ).where(
                BackgroundJob.job_type.in_(job_types),
                BackgroundJob.started_at >= since,
            )
        ).all()
        return [
            StartedJob(
                job_type=row.job_type,
                status=row.status,
                started_at=row.started_at,
                finished_at=row.finished_at,
            )
            for row in rows
        ]

    def latest_progress(self, job_types: Sequence[str]) -> dict[str, JobProgress]:
        """Read the newest row of each of ``job_types``, whatever its status.

        Reads any job type, an ingestion one included, so the cockpit can show how
        far a data job has got. Read-only: nothing is written or committed.

        Args:
            job_types: The ``job_type`` values to read.

        Returns:
            The newest row per job type, by ``started_at``; a type with no row is
            absent.
        """
        rows = self.session.execute(_newest_row_per_type(job_types)).all()
        # Two rows of one type sharing a start time resolve to the later id.
        return {
            row.job_type: JobProgress(
                job_type=row.job_type,
                status=row.status,
                current=row.current,
                total=row.total,
                finished_at=row.finished_at,
            )
            for row in rows
        }

    def get(self, job_id: uuid.UUID) -> BackgroundJob | None:
        return self.session.get(BackgroundJob, job_id)


__all__ = ["FUND_JOB_TYPES", "FundJobRepository", "JobProgress", "StartedJob"]
