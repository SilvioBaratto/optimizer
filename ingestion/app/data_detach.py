"""``portopt <job> --detach``: ask the scheduler to run a data job, then return.

The command runs on the host, which cannot start a child process in the scheduler
container. It leaves a start request, one ``background_jobs`` row of job type
``data_request:<job>``, and waits briefly for the poller in the scheduler
(:mod:`app.services.jobs.data_requests`) to claim it. The person gets one line and the
process ends; the job's own progress is read with ``portopt status``.

A pending row that the wait leaves behind stays: the poller expires it once it is too
old, so a request made while the scheduler was down never starts long afterwards.
"""

from __future__ import annotations

import logging
import sys
import time
import uuid
from collections.abc import Callable, Mapping

from portopt_db.data_job_requests import RequestAlreadyActiveError, RequestRecord
from portopt_db.data_jobs import DataJobError
from portopt_db.repositories.jobs import DataJobRequestRepository
from portopt_db.resilience import DatabaseUnavailableError
from sqlalchemy.exc import OperationalError

from app.database import database_manager

logger = logging.getLogger(__name__)

_REQUESTER = "portopt"
_WAIT_SECONDS = 15.0
_POLL_SECONDS = 1.0
_ID_LENGTH = 8

_FAILED = "failed"
_STARTED = frozenset({"running", "completed"})
_VERDICTS = _STARTED | {_FAILED}

# The text a failed row would otherwise leave empty; the scheduler log has the cause.
_NO_MESSAGE = "the request failed; see the scheduler log"
_DATABASE_DOWN = "the database is not reachable"
_STARTED_LINE = (
    "{name}: started in the scheduler (request {short}). "
    "Follow it with `portopt status` or the Data view."
)
_ALREADY_ACTIVE_LINE = "{name}: a request is already {status} (id {short})"
_NOT_PICKED_UP_LINE = (
    "{name}: the scheduler did not pick the request up within {seconds:g} s. "
    "Is it running? Check `portopt status`."
)

# A driver's text for these names a host and a port, so it goes to the log only.
_UNREACHABLE = (DatabaseUnavailableError, OperationalError)


def request_detached(
    name: str,
    args: Mapping[str, object],
    *,
    wait_seconds: float = _WAIT_SECONDS,
    poll_seconds: float = _POLL_SECONDS,
    sleep: Callable[[float], None] = time.sleep,
) -> bool:
    """Leave a start request for a data job and report what the scheduler did with it.

    The request is committed before the first read, then read again every
    ``poll_seconds`` until its status leaves ``pending`` or the wait is used up. Each
    read is a session of its own, so no connection is held while waiting. One line
    is printed: on stdout when the job started, on stderr otherwise. A refusal or a
    failure is also logged at WARNING with the job name and the request id, for
    the operator; the line shown holds nothing beyond the job's own message.

    Args:
        name: The data job's CLI name.
        args: The job's arguments, as ``validate_args`` accepts them.
        wait_seconds: How long to wait for the scheduler's verdict, in seconds of
            waiting asked of ``sleep``.
        poll_seconds: The pause between two reads; must be positive.
        sleep: The pause itself, replaceable so a test never waits.

    Returns:
        ``True`` when the request reached ``running`` or ``completed``; ``False`` when
        it was refused, failed, was not picked up in time or the database could not
        be reached.

    Raises:
        ValueError: If ``poll_seconds`` is not positive.
    """
    if poll_seconds <= 0:
        raise ValueError("poll_seconds must be positive")
    try:
        request_id = _submit(name, args)
    except RequestAlreadyActiveError as exc:
        return _refused_as_active(name, exc)
    except DataJobError as exc:
        logger.warning("data request %s refused: %s", name, exc)
        return _complain(f"{name}: {exc}")
    except _UNREACHABLE as exc:
        return _database_down(name, None, exc)
    try:
        record = _await_verdict(request_id, wait_seconds, poll_seconds, sleep)
    except _UNREACHABLE as exc:
        return _database_down(name, request_id, exc)
    return _report(name, request_id, record, wait_seconds)


def _submit(name: str, args: Mapping[str, object]) -> uuid.UUID:
    with database_manager.get_session() as session:
        request_id = DataJobRequestRepository(session).submit(
            name, args, requested_by=_REQUESTER
        )
        session.commit()
    return request_id


def _read(request_id: uuid.UUID) -> RequestRecord | None:
    with database_manager.get_session() as session:
        return DataJobRequestRepository(session).get(request_id)


def _await_verdict(
    request_id: uuid.UUID,
    wait_seconds: float,
    poll_seconds: float,
    sleep: Callable[[float], None],
) -> RequestRecord | None:
    """Read the request until the scheduler has decided or the wait is used up."""
    waited = 0.0
    while True:
        record = _read(request_id)
        if record is not None and record.status in _VERDICTS:
            return record
        if waited >= wait_seconds:
            return record
        sleep(poll_seconds)
        waited += poll_seconds


def _report(
    name: str,
    request_id: uuid.UUID,
    record: RequestRecord | None,
    wait_seconds: float,
) -> bool:
    if record is not None and record.status in _STARTED:
        print(_STARTED_LINE.format(name=name, short=_short(request_id)))
        return True
    if record is not None and record.status == _FAILED:
        logger.warning(
            "data request %s failed (request %s): %s", name, request_id, record.message
        )
        return _complain(f"{name}: {record.message or _NO_MESSAGE}")
    logger.warning(
        "data request %s (request %s) was not picked up within %g s",
        name,
        request_id,
        wait_seconds,
    )
    return _complain(_NOT_PICKED_UP_LINE.format(name=name, seconds=wait_seconds))


def _refused_as_active(name: str, error: RequestAlreadyActiveError) -> bool:
    logger.warning(
        "data request %s refused: a request is already %s (request %s)",
        name,
        error.status,
        error.existing_id,
    )
    return _complain(
        _ALREADY_ACTIVE_LINE.format(
            name=name, status=error.status, short=_short(error.existing_id)
        )
    )


def _database_down(name: str, request_id: uuid.UUID | None, error: Exception) -> bool:
    logger.warning(
        "data request %s (request %s): the database was not reachable: %s",
        name,
        request_id or "not written",
        error,
    )
    return _complain(f"{name}: {_DATABASE_DOWN}")


def _complain(line: str) -> bool:
    print(line, file=sys.stderr)
    return False


def _short(request_id: uuid.UUID) -> str:
    return str(request_id)[:_ID_LENGTH]
