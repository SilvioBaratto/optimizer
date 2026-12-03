"""``apply_action("data_job", ...)``: the cockpit's request to run a data job.

Validates ``fund/src/fund/actions.py`` (``ActionKind.DATA_JOB`` and its handler): the
action records one pending ``data_request:<name>`` row through
``DataJobRequestRepository`` and one ``human_audit_log`` row, refuses a bad or a
second request without writing either, replays an idempotency key, never commits, and
never invents an argument the user left out. Driven on the in-memory SQLite
``db_session`` harness; no scheduler runs here, so every request stays pending.
"""

from __future__ import annotations

import uuid
from typing import Any
from unittest import mock

import pytest
from portopt_db.models import BackgroundJob, HumanAuditLog
from sqlalchemy import select

from fund.actions import ActionKind, ActionResult, apply_action

_REQUEST_PREFIX = "data_request:"
_START_MESSAGE = "{name} requested; the scheduler starts it within a few seconds"


def _requests(session: Any) -> list[BackgroundJob]:
    return list(
        session.scalars(
            select(BackgroundJob).where(
                BackgroundJob.job_type.startswith(_REQUEST_PREFIX)
            )
        )
    )


def _audit_rows(session: Any) -> list[HumanAuditLog]:
    return list(
        session.scalars(select(HumanAuditLog).where(HumanAuditLog.action == "data_job"))
    )


def _request(session: Any, name: Any, args: Any = None, **extra: Any) -> ActionResult:
    return apply_action(
        "data_job", session=session, target=name, new_value=args, **extra
    )


@pytest.mark.criterion("REQ-ING-052")
def test_data_job_is_an_action_kind() -> None:
    """Validates ActionKind: the cockpit's data request is one registered kind."""
    assert ActionKind.DATA_JOB == "data_job"


@pytest.mark.criterion("REQ-ING-052")
def test_data_job_writes_a_pending_row_and_an_audit_row(db_session) -> None:
    """Validates the data_job handler: one pending request row with the checked
    arguments, one audit row naming the job and the request, and no commit."""
    with mock.patch.object(db_session, "commit", side_effect=AssertionError):
        result = _request(
            db_session,
            "yfinance",
            {"mode": "full", "period": "1y"},
            actor="analyst",
            source="tui",
        )

    (request,) = _requests(db_session)
    assert request.job_type == "data_request:yfinance"
    assert request.status == "pending"
    assert request.extra["args"] == {"mode": "full", "period": "1y"}
    assert request.extra["requested_by"] == "analyst"
    (audit,) = _audit_rows(db_session)
    assert (audit.target, audit.actor, audit.source) == ("yfinance", "analyst", "tui")
    assert audit.portfolio_id is None
    assert audit.run_id is None
    assert audit.new_value == {
        "args": {"mode": "full", "period": "1y"},
        "request_id": str(request.id),
    }
    assert result == ActionResult(
        action="data_job",
        run_id=None,
        portfolio_id=None,
        audit_id=audit.id,
        message=_START_MESSAGE.format(name="yfinance"),
        detail={"request_id": str(request.id)},
    )


@pytest.mark.criterion("REQ-ING-052")
def test_a_job_without_arguments_takes_no_new_value(db_session) -> None:
    """Validates the data_job handler: a job with no arguments is requested with
    ``new_value=None`` and stores an empty argument mapping."""
    result = _request(db_session, "fx")

    (request,) = _requests(db_session)
    assert request.extra["args"] == {}
    (audit,) = _audit_rows(db_session)
    assert audit.new_value == {"args": {}, "request_id": result.detail["request_id"]}


@pytest.mark.criterion("REQ-ING-052")
@pytest.mark.parametrize("workers", [None, 4])
def test_workers_is_stored_only_when_the_user_fills_it(db_session, workers) -> None:
    """Validates the data_job handler: ``workers`` has no default, so the action
    sends it only when the user gave one and never injects a value."""
    arguments: dict[str, Any] = {"mode": "incremental"}
    if workers is not None:
        arguments["workers"] = workers

    _request(db_session, "yfinance", arguments)

    (request,) = _requests(db_session)
    assert request.extra["args"].get("workers") == workers
    assert ("workers" in request.extra["args"]) is (workers is not None)
    (audit,) = _audit_rows(db_session)
    assert audit.new_value["args"] == request.extra["args"]


@pytest.mark.criterion("REQ-ING-052")
@pytest.mark.parametrize(
    ("name", "arguments", "refusal"),
    [
        ("yfinance", {"mode": "weekly"}, "Mode"),
        ("yfinance", {"unknown": 1}, "takes no argument"),
        ("yfinance", {"workers": 0}, "Workers"),
        ("fx", {"mode": "full"}, "takes no argument"),
        ("not-a-job", None, "is not a data job"),
        (None, None, "requires a job name"),
        ("yfinance", ["mode"], "must be a mapping"),
    ],
)
def test_a_bad_argument_writes_nothing(db_session, name, arguments, refusal) -> None:
    """Validates the data_job handler: a refused request raises ValueError with the
    validator's message and leaves neither a request row nor an audit row."""
    with pytest.raises(ValueError, match=refusal):
        _request(db_session, name, arguments)

    assert _requests(db_session) == []
    assert _audit_rows(db_session) == []


@pytest.mark.criterion("REQ-ING-052")
def test_a_second_request_for_the_same_job_says_a_request_is_already_active(
    db_session,
) -> None:
    """Validates the data_job handler: while a request is pending, another for the
    same job is refused as ValueError and adds no audit row."""
    first = _request(db_session, "fx")

    with pytest.raises(ValueError, match="A request for fx is already pending"):
        _request(db_session, "fx")

    assert len(_requests(db_session)) == 1
    assert [row.id for row in _audit_rows(db_session)] == [first.audit_id]
    _request(db_session, "fred", {"incremental": True})
    assert len(_requests(db_session)) == 2


@pytest.mark.criterion("REQ-ING-052")
def test_data_job_is_idempotent_under_the_same_key(db_session) -> None:
    """Validates apply_action: a replayed key returns the first result and writes
    no second request and no second audit row, even while the first is pending."""
    key = f"data-job:{uuid.uuid4()}"

    first = _request(db_session, "fx", idempotency_key=key)
    replay = _request(db_session, "fx", idempotency_key=key)

    assert replay.audit_id == first.audit_id
    assert replay.action == "data_job"
    assert "idempotent replay" in replay.message
    assert len(_requests(db_session)) == 1
    (audit,) = _audit_rows(db_session)
    assert audit.idempotency_key == key
