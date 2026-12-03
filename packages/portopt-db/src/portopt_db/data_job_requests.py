"""The data job request queue as its consumers see it: a port and its two value types.

The cockpit, the ingestion poller and ``portopt <job> --detach`` all read and write
start requests for the ingestion data jobs, which live as ``background_jobs`` rows
(see :mod:`portopt_db.data_jobs` for the jobs themselves).
:class:`DataJobRequestPort` is the queue they type against;
``DataJobRequestRepository`` implements it, and
``tests/test_data_job_request_port.py`` holds the two to the same signatures. The
module imports only the standard library, so a consumer can type against the port
without importing SQLAlchemy or a repository.
"""

from __future__ import annotations

import uuid
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import datetime
from typing import Protocol, runtime_checkable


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


@runtime_checkable
class DataJobRequestPort(Protocol):
    """Writes and reads of the data job request queue.

    No method commits: the caller owns the transaction.
    """

    def submit(
        self, name: str, args: Mapping[str, object], *, requested_by: str
    ) -> uuid.UUID:
        """Record a request to start a data job.

        Args:
            name: The data job's CLI name.
            args: The job's arguments; checked and normalised before they are stored.
            requested_by: A short label for the requester, such as ``cockpit``.

        Returns:
            The new request's id.

        Raises:
            DataJobError: If ``name`` or ``args`` are not a valid request.
            RequestAlreadyActiveError: If the job already has a pending or running
                request.
        """
        ...

    def claim_next(
        self,
        *,
        now: datetime,
        max_age_seconds: int,
        worker_host: str,
        worker_pid: int,
    ) -> RequestRecord | None:
        """Take the oldest waiting request, after expiring the ones nobody took.

        Every pending request older than ``max_age_seconds`` is failed first, so a
        request is never claimed after the time it was allowed to wait. Two
        claimers never get the same request.

        Args:
            now: The current time; the claim's heartbeat and the expiry cut-off.
            max_age_seconds: How long a request may wait before it expires.
            worker_host: The claiming host, kept for observability.
            worker_pid: The claiming process id, kept for observability.

        Returns:
            The claimed request, now ``running``, or ``None`` when none is waiting.
        """
        ...

    def heartbeat(self, request_id: uuid.UUID, *, now: datetime) -> None:
        """Renew the lease of a running request.

        A request that is not running, or an id that is not a request, is left as it
        is.

        Args:
            request_id: The request's id.
            now: The heartbeat time.
        """
        ...

    def finish(
        self, request_id: uuid.UUID, *, ok: bool, message: str, now: datetime
    ) -> None:
        """Record how a request ended.

        The message is cut at 300 characters, and each control, format, surrogate,
        line-separator or paragraph-separator character in it becomes a space (a
        visible space is kept). It is stored as the result of a completed request and
        as the error of a failed one. The outcome is written whatever status the
        request has, so a child's real result replaces a verdict the orphan reaper
        reached first. An id that is not a request, or that belongs to a row of the
        scheduler's own job types, is left as it is.

        Args:
            request_id: The request's id.
            ok: Whether the job succeeded.
            message: A one-line summary of the outcome.
            now: The finish time.
        """
        ...

    def get(self, request_id: uuid.UUID) -> RequestRecord | None:
        """Read one request.

        Args:
            request_id: The request's id.

        Returns:
            The request, or ``None`` when no request has that id.
        """
        ...

    def latest_by_name(self) -> dict[str, RequestRecord]:
        """Read the newest request of each data job, whatever its status.

        Returns:
            The newest request per job name; a name never requested is absent.
        """
        ...


__all__ = ["DataJobRequestPort", "RequestAlreadyActiveError", "RequestRecord"]
