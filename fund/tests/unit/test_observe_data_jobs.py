"""``fund.observe.data_jobs_summary``: what the cockpit's Data view reads.

Validates ``fund/src/fund/observe.py`` (``DataJobRow``, ``data_jobs_summary``): one row
per ingestion data job in the CLI's order, the progress of each job from the newest
``background_jobs`` row of its scheduler slot, and the state of its newest start
request from ``DataJobRequestRepository``. The composite jobs claim no slot, so they
carry no progress. Driven on the in-memory SQLite ``db_session`` harness.
"""

from __future__ import annotations

import dataclasses
from datetime import UTC, datetime, timedelta
from typing import Any

import pytest
from portopt_db.data_jobs import DATA_JOB_NAMES, DATA_JOBS
from portopt_db.models import BackgroundJob
from portopt_db.repositories.jobs import DataJobRequestRepository

from fund import observe
from fund.observe import DataJobRow

_NOW = datetime(2026, 12, 2, 12, 0, tzinfo=UTC)
_COMPOSITES = ("daily", "refetch-all", "add-instrument")


def _slot_row(
    session: Any,
    slot: str,
    *,
    status: str,
    started_at: datetime = _NOW,
    current: int = 0,
    total: int = 0,
    finished_at: datetime | None = None,
) -> None:
    session.add(
        BackgroundJob(
            job_type=slot,
            status=status,
            current=current,
            total=total,
            started_at=started_at,
            finished_at=finished_at,
        )
    )
    session.flush()


def _by_name(session: Any) -> dict[str, DataJobRow]:
    return {row.name: row for row in observe.data_jobs_summary(session)}


@pytest.mark.criterion("REQ-ING-053")
def test_the_summary_lists_the_thirteen_jobs_in_order(db_session) -> None:
    """Validates data_jobs_summary: on an empty database every job has a row, in
    the order of the CLI, with its description and nothing recorded yet."""
    rows = observe.data_jobs_summary(db_session)

    assert [row.name for row in rows] == list(DATA_JOB_NAMES)
    assert len(rows) == 13
    assert [row.description for row in rows] == [job.description for job in DATA_JOBS]
    assert all(
        (row.slot_status, row.current, row.total, row.finished_at) == (None, 0, 0, None)
        and (row.request_status, row.request_message) == (None, "")
        for row in rows
    )


@pytest.mark.criterion("REQ-ING-053")
def test_the_summary_row_is_a_frozen_value() -> None:
    """Validates DataJobRow: a row the view holds cannot be changed under it."""
    assert DataJobRow.__dataclass_params__.frozen
    assert [field.name for field in dataclasses.fields(DataJobRow)] == [
        "name",
        "description",
        "slot_status",
        "current",
        "total",
        "finished_at",
        "request_status",
        "request_message",
    ]


@pytest.mark.criterion("REQ-ING-053")
def test_the_summary_reads_progress_from_the_slot_row(db_session) -> None:
    """Validates data_jobs_summary: a running ``yfinance_fetch`` row shows its
    status and its counters on the yfinance job only."""
    _slot_row(db_session, "yfinance_fetch", status="running", current=40, total=200)

    rows = _by_name(db_session)

    yfinance = rows["yfinance"]
    assert (yfinance.slot_status, yfinance.current, yfinance.total) == (
        "running",
        40,
        200,
    )
    assert yfinance.finished_at is None
    assert all(
        row.slot_status is None for name, row in rows.items() if name != "yfinance"
    )


@pytest.mark.criterion("REQ-ING-053")
def test_the_summary_reads_the_newest_row_of_the_slot(db_session) -> None:
    """Validates data_jobs_summary: of several rows of one slot the newest start
    wins, and its finish time is read as UTC."""
    finished = _NOW - timedelta(hours=1)
    _slot_row(
        db_session,
        "fx_fetch",
        status="failed",
        started_at=_NOW - timedelta(days=2),
        finished_at=_NOW - timedelta(days=2),
    )
    _slot_row(
        db_session,
        "fx_fetch",
        status="completed",
        started_at=_NOW - timedelta(hours=2),
        current=9,
        total=9,
        finished_at=finished,
    )

    fx = _by_name(db_session)["fx"]

    assert (fx.slot_status, fx.current, fx.total) == ("completed", 9, 9)
    assert fx.finished_at == finished
    assert fx.finished_at.tzinfo is not None


@pytest.mark.criterion("REQ-ING-053")
def test_the_summary_reads_the_latest_request_message(db_session) -> None:
    """Validates data_jobs_summary: a failed ``data_request:fx`` row shows its
    status and the message the repository stores for it, unchanged."""
    requests = DataJobRequestRepository(db_session)
    request_id = requests.submit("fx", {}, requested_by="cockpit")
    requests.finish(request_id, ok=False, message="exited with status 1", now=_NOW)

    rows = _by_name(db_session)

    assert rows["fx"].request_status == "failed"
    assert rows["fx"].request_message == "exited with status 1"
    assert rows["fx"].slot_status is None
    assert rows["fred"].request_status is None


@pytest.mark.criterion("REQ-ING-053")
def test_a_pending_request_has_an_empty_message(db_session) -> None:
    """Validates data_jobs_summary: a request nobody has claimed yet is pending and
    carries no message."""
    DataJobRequestRepository(db_session).submit(
        "yfinance", {"mode": "full"}, requested_by="cockpit"
    )

    yfinance = _by_name(db_session)["yfinance"]

    assert (yfinance.request_status, yfinance.request_message) == ("pending", "")


@pytest.mark.criterion("REQ-ING-053")
def test_composites_have_no_slot_columns(db_session) -> None:
    """Validates data_jobs_summary: a job that claims no slot reports no progress
    whatever the table holds, but still shows its request."""
    for slot in ("yfinance_fetch", "daily", "refetch-all", "add-instrument"):
        _slot_row(db_session, slot, status="running", current=3, total=7)
    DataJobRequestRepository(db_session).submit("daily", {}, requested_by="cockpit")

    rows = _by_name(db_session)

    for name in _COMPOSITES:
        assert (
            rows[name].slot_status,
            rows[name].current,
            rows[name].total,
            rows[name].finished_at,
        ) == (None, 0, 0, None)
    assert rows["daily"].request_status == "pending"
