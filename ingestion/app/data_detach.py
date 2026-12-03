"""``portopt <job> --detach``: ask the scheduler to run a data job, then return.

The command runs on the host, which cannot start a child process in the scheduler
container. It leaves a start request, one ``background_jobs`` row of job type
``data_request:<job>``, and waits briefly for the poller in the scheduler
(:mod:`app.services.jobs.data_requests`) to claim it. It does not follow the job once
it has started: the job's progress is in the scheduler's log.

What reaches the terminal: the one line this module prints (stdout when the job
started, stderr otherwise) and, because the CLI sends its logs to stderr, one WARNING
record of this module that names the job, and the request id when one exists. This
module's own records carry no driver text above DEBUG. The engine's records do: its
session ERROR record, its failure to initialise and the boot's own notes carry the
driver's first message line, which can name the host and port. The ``--detach``
branch of :mod:`app.cli` therefore logs at WARNING and holds ``app.database`` and
``portopt_db.engine`` at CRITICAL, and a failure to initialise ends in
:func:`report_database_unreachable`. Raising a logger's level swallows no exception,
so the circuit breaker still sees every fault; ``LOG_LEVEL=DEBUG`` keeps every record.
An ordinary refusal (an argument the job table rejects, a job that already has a
request) is settled inside the session, because the engine treats anything that
leaves it as a session error, and a refusal is the request's own answer. The stored
message of a failed request, the status of a blocking request and the driver's text
go to this module's DEBUG records.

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
from sqlalchemy.exc import InterfaceError, OperationalError, ProgrammingError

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
    "Follow it in the cockpit's Data view."
)
_ALREADY_ACTIVE_LINE = "{name}: a request is already {status} (id {short})"
_OUTCOME_UNREADABLE_LINE = (
    "{name}: the request was written but its outcome could not be read; "
    "check `portopt status`."
)
_NOT_PICKED_UP_LINE = (
    "{name}: the scheduler did not pick the request up within {seconds:g} s. "
    "Is it running? Check `portopt status`."
)

# A driver's text for these names a host and a port, so it is logged at DEBUG only.
# A dropped or unmigrated database raises the last two instead of OperationalError.
_DATABASE_FAULTS = (
    DatabaseUnavailableError,
    OperationalError,
    ProgrammingError,
    InterfaceError,
)
_REFUSALS = (DataJobError, RequestAlreadyActiveError)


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
    failure is also logged at WARNING with the job name, and the request id when one
    exists; the line shown holds nothing beyond the job's own message, and the detail
    behind it is logged at DEBUG.

    Args:
        name: The data job's CLI name.
        args: The job's arguments, as ``validate_args`` accepts them.
        wait_seconds: How long to wait for the scheduler's verdict, in seconds of
            waiting asked of ``sleep``.
        poll_seconds: The pause between two reads; must be positive.
        sleep: The pause itself, replaceable so a test never waits.

    Returns:
        ``True`` when the request reached ``running`` or ``completed``; ``False`` when
        it was refused, failed, was not picked up in time, or the database could not
        be reached before or after the request was written.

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
        return _refused_as_invalid(name, exc)
    except _DATABASE_FAULTS as exc:
        return report_database_unreachable(name, exc)
    try:
        record = _await_verdict(request_id, wait_seconds, poll_seconds, sleep)
    except _DATABASE_FAULTS as exc:
        return _outcome_unreadable(name, request_id, exc)
    return _report(name, request_id, record, wait_seconds)


def _submit(name: str, args: Mapping[str, object]) -> uuid.UUID:
    """Write and commit the request, or raise the refusal once the session is closed."""
    refusal: DataJobError | RequestAlreadyActiveError
    with database_manager.get_session() as session:
        try:
            request_id = DataJobRequestRepository(session).submit(
                name, args, requested_by=_REQUESTER
            )
            session.commit()
        except _REFUSALS as exc:
            # The engine logs and counts as a failure anything that leaves the block,
            # and a refusal is the request's own answer, not a session error.
            refusal = exc
        else:
            return request_id
    raise refusal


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
        logger.warning("data request %s failed (request %s)", name, request_id)
        logger.debug(
            "data request %s (request %s) failed with: %s",
            name,
            request_id,
            record.message,
        )
        return _complain(_failure_line(name, record.message))
    logger.warning(
        "data request %s (request %s) was not picked up within %g s",
        name,
        request_id,
        wait_seconds,
    )
    return _complain(_NOT_PICKED_UP_LINE.format(name=name, seconds=wait_seconds))


def _failure_line(name: str, message: str) -> str:
    # The poller stores a child's own `<job>: <text>` line as it is (only add-instrument
    # prints one for a person), so the prefix may already be there.
    if not message:
        return f"{name}: {_NO_MESSAGE}"
    prefix = f"{name}: "
    return message if message.startswith(prefix) else prefix + message


def _refused_as_active(name: str, error: RequestAlreadyActiveError) -> bool:
    logger.warning(
        "data request %s refused: a request is already active (request %s)",
        name,
        error.existing_id,
    )
    logger.debug("data request %s: the active request is %s", name, error.status)
    return _complain(
        _ALREADY_ACTIVE_LINE.format(
            name=name, status=error.status, short=_short(error.existing_id)
        )
    )


def _refused_as_invalid(name: str, error: DataJobError) -> bool:
    logger.warning("data request %s refused: its arguments were not accepted", name)
    logger.debug("data request %s refused with: %s", name, error)
    return _complain(f"{name}: {error}")


def report_database_unreachable(name: str, error: Exception) -> bool:
    """Report that a request could not be written because the database is unreachable.

    Prints the one fixed line on stderr and logs one WARNING record that names the
    job; the fault's own text, which can name the host and port, goes to DEBUG only.

    Args:
        name: The data job's CLI name.
        error: The fault that stopped the request, from the connection, the schema
            check or the first write.

    Returns:
        Always ``False``, the value ``request_detached`` returns for a request that did
        not start.
    """
    logger.warning("data request %s was not written: database fault", name)
    logger.debug("data request %s: database fault: %s", name, error)
    return _complain(f"{name}: {_DATABASE_DOWN}")


def _outcome_unreadable(name: str, request_id: uuid.UUID, error: Exception) -> bool:
    logger.warning(
        "data request %s (request %s) was written but its outcome could not be read",
        name,
        request_id,
    )
    logger.debug(
        "data request %s (request %s): database fault: %s", name, request_id, error
    )
    return _complain(_OUTCOME_UNREADABLE_LINE.format(name=name))


def _complain(line: str) -> bool:
    print(line, file=sys.stderr)
    return False


def _short(request_id: uuid.UUID) -> str:
    return str(request_id)[:_ID_LENGTH]
