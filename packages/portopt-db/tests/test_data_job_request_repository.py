"""The data job request repository: start requests kept as background_jobs rows."""

from __future__ import annotations

import uuid
from datetime import datetime, timedelta, timezone

import pytest
from sqlalchemy import func, or_, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from portopt_db.data_jobs import DataJobError, request_job_type
from portopt_db.models import BackgroundJob
from portopt_db.repositories.jobs import (
    DataJobRequestRepository,
    RequestAlreadyActiveError,
    RequestRecord,
)

# The ingestion orphan reaper's lease: a pending or running row with no heartbeat
# for this long is failed.
_LEASE_SECONDS = 300
_MAX_AGE_SECONDS = 120


def _utc(value: datetime) -> datetime:
    # SQLite hands a timezone-aware column back naive.
    return value if value.tzinfo else value.replace(tzinfo=timezone.utc)


def _now() -> datetime:
    return datetime.now(timezone.utc)


def _row(session: Session, request_id: uuid.UUID) -> BackgroundJob:
    # The repository writes through UPDATE statements, so the identity map must be
    # emptied before a row is read back.
    session.flush()
    session.expire_all()
    row = session.get(BackgroundJob, request_id)
    assert row is not None
    return row


def _claim(
    repo: DataJobRequestRepository, now: datetime | None = None
) -> RequestRecord | None:
    return repo.claim_next(
        now=now or _now(),
        max_age_seconds=_MAX_AGE_SECONDS,
        worker_host="host-a",
        worker_pid=4242,
    )


@pytest.mark.criterion("REQ-ING-048")
def test_submit_inserts_a_pending_row_under_the_name_job_type(db_session) -> None:
    """Validates DataJobRequestRepository.submit: a request is one pending row of
    job type ``data_request:<name>`` holding the name, the normalised arguments and
    the requester."""
    repo = DataJobRequestRepository(db_session)

    request_id = repo.submit("fx", {}, requested_by="cockpit")

    row = _row(db_session, request_id)
    assert row.job_type == "data_request:fx" == request_job_type("fx")
    assert row.status == "pending"
    assert row.extra == {"name": "fx", "args": {}, "requested_by": "cockpit"}
    record = repo.get(request_id)
    assert record is not None
    assert (record.name, record.status, record.requested_by) == (
        "fx",
        "pending",
        "cockpit",
    )
    assert record.finished_at is None
    assert record.message == ""


@pytest.mark.criterion("REQ-ING-048")
def test_submit_stores_the_arguments_the_validator_normalised(db_session) -> None:
    """Validates DataJobRequestRepository.submit: the stored arguments are the
    validator's output, so a default is filled in and ``workers`` stays out unless
    the requester set it."""
    repo = DataJobRequestRepository(db_session)

    request_id = repo.submit("yfinance", {"mode": "full"}, requested_by="cli")

    record = repo.get(request_id)
    assert record is not None
    assert record.args == {"mode": "full", "period": "5y"}


@pytest.mark.criterion("REQ-ING-048")
def test_a_second_submit_for_the_same_name_is_refused_with_the_existing_id(
    db_session,
) -> None:
    """Validates DataJobRequestRepository.submit: a name with a pending request takes
    no second one, and the refusal names the first request and its status."""
    repo = DataJobRequestRepository(db_session)
    first = repo.submit("fx", {}, requested_by="cockpit")

    with pytest.raises(RequestAlreadyActiveError) as refused:
        repo.submit("fx", {}, requested_by="cli")

    assert refused.value.existing_id == first
    assert refused.value.status == "pending"
    assert "fx" in str(refused.value)


@pytest.mark.criterion("REQ-ING-048")
def test_a_running_request_also_holds_the_name(db_session) -> None:
    """Validates DataJobRequestRepository.submit: a claimed (running) request still
    holds its name, and the refusal reports ``running``."""
    repo = DataJobRequestRepository(db_session)
    first = repo.submit("fx", {}, requested_by="cockpit")
    assert _claim(repo) is not None

    with pytest.raises(RequestAlreadyActiveError) as refused:
        repo.submit("fx", {}, requested_by="cockpit")

    assert refused.value.existing_id == first
    assert refused.value.status == "running"


@pytest.mark.criterion("REQ-ING-048")
def test_different_names_can_be_pending_together(db_session) -> None:
    """Validates DataJobRequestRepository.submit: the one-active-row limit is per
    name, so two different jobs may wait at once."""
    repo = DataJobRequestRepository(db_session)

    first = repo.submit("fx", {}, requested_by="cockpit")
    second = repo.submit("fred", {}, requested_by="cockpit")

    assert first != second
    assert {_row(db_session, i).status for i in (first, second)} == {"pending"}


@pytest.mark.criterion("REQ-ING-048")
@pytest.mark.parametrize("ok", [True, False])
def test_a_finished_request_frees_the_name(db_session, ok: bool) -> None:
    """Validates DataJobRequestRepository.finish: once a request completes or fails,
    the same job can be requested again."""
    repo = DataJobRequestRepository(db_session)
    first = repo.submit("fx", {}, requested_by="cockpit")
    assert _claim(repo) is not None
    repo.finish(first, ok=ok, message="done", now=_now())

    second = repo.submit("fx", {}, requested_by="cockpit")

    assert second != first


@pytest.mark.criterion("REQ-ING-048")
def test_submit_validates(db_session) -> None:
    """Validates DataJobRequestRepository.submit: a bad request raises the data job
    error before anything is written."""
    repo = DataJobRequestRepository(db_session)

    with pytest.raises(DataJobError):
        repo.submit("yfinance", {"workers": 99}, requested_by="cockpit")
    with pytest.raises(DataJobError):
        repo.submit("rm -rf", {}, requested_by="cockpit")

    assert db_session.scalar(select(func.count()).select_from(BackgroundJob)) == 0


@pytest.mark.criterion("REQ-ING-048")
def test_a_new_request_carries_a_heartbeat_so_the_reaper_does_not_fail_it(
    db_session,
) -> None:
    """Validates DataJobRequestRepository.submit: the row is stamped with a start and
    a heartbeat at insert, so the ingestion orphan reaper (NULL or older than its
    300 s lease) does not fail it before the poller claims it."""
    repo = DataJobRequestRepository(db_session)
    before = _now()

    request_id = repo.submit("fx", {}, requested_by="cockpit")

    row = _row(db_session, request_id)
    assert row.last_heartbeat_at is not None
    assert abs(_utc(row.last_heartbeat_at) - before) < timedelta(seconds=1)
    assert abs(_utc(row.started_at) - before) < timedelta(seconds=1)
    cutoff = _now() - timedelta(seconds=_LEASE_SECONDS)
    reapable = db_session.scalar(
        select(func.count())
        .select_from(BackgroundJob)
        .where(
            BackgroundJob.status.in_(("pending", "running")),
            or_(
                BackgroundJob.last_heartbeat_at.is_(None),
                BackgroundJob.last_heartbeat_at < cutoff,
            ),
        )
    )
    assert reapable == 0


@pytest.mark.criterion("REQ-ING-048")
def test_a_lost_race_leaves_the_session_usable(db_session, monkeypatch) -> None:
    """Validates DataJobRequestRepository.submit: when another writer takes the name
    between the check and the insert, the unique index refuses the insert, the
    caller gets the same refusal as for a plain duplicate, and the session still
    reads and inserts."""
    repo = DataJobRequestRepository(db_session)
    first = repo.submit("fx", {}, requested_by="cockpit")
    real_lookup = repo._active_row
    lookups: list[str] = []

    def stale_first_lookup(job_type: str) -> BackgroundJob | None:
        lookups.append(job_type)
        return None if len(lookups) == 1 else real_lookup(job_type)

    monkeypatch.setattr(repo, "_active_row", stale_first_lookup)

    with pytest.raises(RequestAlreadyActiveError) as refused:
        repo.submit("fx", {}, requested_by="cli")

    assert len(lookups) == 2
    assert refused.value.__suppress_context__
    assert refused.value.existing_id == first
    assert refused.value.status == "pending"
    assert db_session.scalar(select(func.count()).select_from(BackgroundJob)) == 1
    other = repo.submit("fred", {}, requested_by="cockpit")
    assert repo.get(other) is not None
    assert repo.get(first) is not None


@pytest.mark.criterion("REQ-ING-048")
def test_an_insert_failure_with_no_active_row_to_blame_is_re_raised(
    db_session, monkeypatch
) -> None:
    """Validates DataJobRequestRepository.submit: an integrity error that no active
    request explains is not disguised as a taken name; it propagates and the session
    stays usable."""
    repo = DataJobRequestRepository(db_session)
    repo.submit("fx", {}, requested_by="cockpit")
    monkeypatch.setattr(repo, "_active_row", lambda job_type: None)

    with pytest.raises(IntegrityError):
        repo.submit("fx", {}, requested_by="cli")

    assert db_session.scalar(select(func.count()).select_from(BackgroundJob)) == 1


@pytest.mark.criterion("REQ-ING-048")
def test_claim_next_takes_the_oldest_pending_and_marks_it_running(db_session) -> None:
    """Validates DataJobRequestRepository.claim_next: the oldest pending request is
    returned as running, with a fresh heartbeat and the worker's host and pid."""
    repo = DataJobRequestRepository(db_session)
    newer = repo.submit("fred", {}, requested_by="cockpit")
    older = repo.submit("fx", {}, requested_by="cockpit")
    base = _now()
    _row(db_session, older).started_at = base - timedelta(seconds=30)
    _row(db_session, newer).started_at = base - timedelta(seconds=10)
    db_session.flush()
    claim_time = base + timedelta(seconds=5)

    record = _claim(repo, claim_time)

    assert record is not None
    assert (record.id, record.name, record.status) == (older, "fx", "running")
    row = _row(db_session, older)
    assert row.status == "running"
    assert _utc(row.last_heartbeat_at) == claim_time
    assert (row.worker_host, row.worker_pid) == ("host-a", 4242)
    assert _row(db_session, newer).status == "pending"


@pytest.mark.criterion("REQ-ING-048")
def test_claim_next_with_nothing_pending_returns_none(db_session) -> None:
    """Validates DataJobRequestRepository.claim_next: an empty queue claims nothing,
    and a row of the scheduler's own job types is not a request."""
    db_session.add(BackgroundJob(job_type="fx_fetch", status="pending"))
    db_session.flush()

    assert _claim(DataJobRequestRepository(db_session)) is None


@pytest.mark.criterion("REQ-ING-048")
def test_a_claimed_row_is_not_claimed_twice(db_session) -> None:
    """Validates DataJobRequestRepository.claim_next: a request taken once is no
    longer pending, so a second call returns nothing."""
    repo = DataJobRequestRepository(db_session)
    repo.submit("fx", {}, requested_by="cockpit")

    assert _claim(repo) is not None
    assert _claim(repo) is None


@pytest.mark.criterion("REQ-ING-048")
def test_claim_skips_a_row_taken_between_the_select_and_the_update(
    db_session, monkeypatch
) -> None:
    """Validates DataJobRequestRepository.claim_next: the claim is an UPDATE guarded
    on ``status = 'pending'``, so a row another claimer took after it was listed is
    skipped and the next candidate is claimed instead."""
    repo = DataJobRequestRepository(db_session)
    taken = repo.submit("fx", {}, requested_by="cockpit")
    free = repo.submit("fred", {}, requested_by="cockpit")
    claimed = _claim(repo)
    assert claimed is not None
    assert claimed.id == taken
    monkeypatch.setattr(repo, "_pending_ids", lambda: [taken, free])

    record = _claim(repo)

    assert record is not None
    assert record.id == free


@pytest.mark.criterion("REQ-ING-048")
def test_claim_next_expires_a_stale_pending_row(db_session) -> None:
    """Validates DataJobRequestRepository.claim_next: a request nobody claimed within
    ``max_age_seconds`` is failed with an ``expired`` message, frees its name and is
    never returned."""
    repo = DataJobRequestRepository(db_session)
    request_id = repo.submit("fx", {}, requested_by="cockpit")
    started = _utc(_row(db_session, request_id).started_at)

    claimed = _claim(repo, started + timedelta(seconds=_MAX_AGE_SECONDS + 1))

    assert claimed is None
    record = repo.get(request_id)
    assert record is not None
    assert record.status == "failed"
    assert record.message == (
        f"expired: the scheduler did not pick this request up within "
        f"{_MAX_AGE_SECONDS} s"
    )
    assert record.finished_at is not None
    assert repo.submit("fx", {}, requested_by="cockpit") != request_id


@pytest.mark.criterion("REQ-ING-048")
def test_claim_next_keeps_a_pending_row_at_the_age_limit(db_session) -> None:
    """Validates DataJobRequestRepository.claim_next: a request exactly
    ``max_age_seconds`` old is still claimed; only an older one expires."""
    repo = DataJobRequestRepository(db_session)
    request_id = repo.submit("fx", {}, requested_by="cockpit")
    started = _utc(_row(db_session, request_id).started_at)

    record = _claim(repo, started + timedelta(seconds=_MAX_AGE_SECONDS))

    assert record is not None
    assert record.id == request_id


@pytest.mark.criterion("REQ-ING-048")
def test_heartbeat_renews_a_running_row_only(db_session) -> None:
    """Validates DataJobRequestRepository.heartbeat: a running request's heartbeat
    moves to ``now``; a finished one is left as it was."""
    repo = DataJobRequestRepository(db_session)
    request_id = repo.submit("fx", {}, requested_by="cockpit")
    assert _claim(repo) is not None
    later = _now() + timedelta(seconds=30)

    repo.heartbeat(request_id, now=later)
    assert _utc(_row(db_session, request_id).last_heartbeat_at) == later

    repo.finish(request_id, ok=True, message="done", now=later)
    repo.heartbeat(request_id, now=later + timedelta(seconds=30))
    assert _utc(_row(db_session, request_id).last_heartbeat_at) == later


def _scheduler_row(session: Session, **values) -> BackgroundJob:
    row = BackgroundJob(job_type="fx_fetch", status="running", **values)
    session.add(row)
    session.flush()
    return row


@pytest.mark.criterion("REQ-ING-048")
def test_heartbeat_leaves_a_row_of_the_schedulers_own_job_types_alone(
    db_session,
) -> None:
    """Validates DataJobRequestRepository.heartbeat: the id of a row that is not a
    request is never written through, whatever its status."""
    earlier = _now() - timedelta(minutes=5)
    row = _scheduler_row(db_session, last_heartbeat_at=earlier)

    DataJobRequestRepository(db_session).heartbeat(row.id, now=_now())

    assert _utc(_row(db_session, row.id).last_heartbeat_at) == earlier


@pytest.mark.criterion("REQ-ING-048")
@pytest.mark.parametrize("ok", [True, False])
def test_finish_leaves_a_row_of_the_schedulers_own_job_types_alone(
    db_session, ok: bool
) -> None:
    """Validates DataJobRequestRepository.finish: the id of a row that is not a
    request is never written through, so a stray id cannot close a scheduler slot."""
    row = _scheduler_row(db_session)

    DataJobRequestRepository(db_session).finish(
        row.id, ok=ok, message="done", now=_now()
    )

    untouched = _row(db_session, row.id)
    assert (untouched.status, untouched.result, untouched.error) == (
        "running",
        None,
        None,
    )
    assert untouched.finished_at is None


@pytest.mark.criterion("REQ-ING-048")
def test_finish_records_a_result_for_a_completed_row_and_an_error_for_a_failed_one(
    db_session,
) -> None:
    """Validates DataJobRequestRepository.finish: a completed request keeps its
    message as ``result``, a failed one as ``error``, and the record reads either
    back as its message."""
    repo = DataJobRequestRepository(db_session)
    done = repo.submit("fx", {}, requested_by="cockpit")
    broken = repo.submit("fred", {}, requested_by="cockpit")
    finished_at = _now()

    repo.finish(done, ok=True, message="12 rates", now=finished_at)
    repo.finish(broken, ok=False, message="no API key", now=finished_at)

    done_row = _row(db_session, done)
    assert (done_row.status, done_row.result, done_row.error) == (
        "completed",
        {"message": "12 rates"},
        None,
    )
    assert _utc(done_row.finished_at) == finished_at
    broken_row = _row(db_session, broken)
    assert (broken_row.status, broken_row.result, broken_row.error) == (
        "failed",
        None,
        "no API key",
    )
    done_record, broken_record = repo.get(done), repo.get(broken)
    assert done_record is not None
    assert broken_record is not None
    assert done_record.message == "12 rates"
    assert broken_record.message == "no API key"
    assert done_record.finished_at is not None


@pytest.mark.criterion("REQ-ING-048")
def test_finish_cuts_and_cleans_the_message(db_session) -> None:
    """Validates DataJobRequestRepository.finish: the stored message is at most 300
    characters and has no control characters (each becomes a space), so a child's
    output cannot flood a status line or break a text column."""
    repo = DataJobRequestRepository(db_session)
    request_id = repo.submit("fx", {}, requested_by="cockpit")

    repo.finish(request_id, ok=False, message="a\nb\x00c\td" + "x" * 500, now=_now())

    record = repo.get(request_id)
    assert record is not None
    assert record.message.startswith("a b c d")
    assert len(record.message) == 300
    assert all(char.isprintable() for char in record.message)


_HIDDEN = {
    "control": "\x00",
    "next-line": chr(0x85),
    "format": chr(0x202E),
    "zero-width": chr(0x200B),
    "surrogate": chr(0xD800),
    "line-separator": chr(0x2028),
    "paragraph-separator": chr(0x2029),
}


@pytest.mark.criterion("REQ-ING-048")
@pytest.mark.parametrize("character", list(_HIDDEN.values()), ids=list(_HIDDEN))
def test_finish_replaces_invisible_characters_with_a_space(
    db_session, character: str
) -> None:
    """Validates DataJobRequestRepository.finish: a control, format, surrogate, line
    or paragraph separator character becomes a space, so a message cannot reorder or
    split what a person reads, and a visible space is kept."""
    repo = DataJobRequestRepository(db_session)
    request_id = repo.submit("fx", {}, requested_by="cockpit")

    repo.finish(request_id, ok=True, message=f"a{character}b c", now=_now())

    record = repo.get(request_id)
    assert record is not None
    assert record.message == "a b c"


@pytest.mark.criterion("REQ-ING-048")
@pytest.mark.parametrize("character", list(_HIDDEN.values()), ids=list(_HIDDEN))
def test_submit_cleans_and_cuts_the_requester_label(db_session, character: str) -> None:
    """Validates DataJobRequestRepository.submit: the requester label is cut at 100
    characters, the length the free-text arguments of ``portopt_db.data_jobs`` have,
    and each invisible character in it becomes a space."""
    repo = DataJobRequestRepository(db_session)

    request_id = repo.submit("fx", {}, requested_by=f"co{character}ckpit" + "x" * 200)

    record = repo.get(request_id)
    assert record is not None
    assert record.requested_by.startswith("co ckpit")
    assert len(record.requested_by) == 100


@pytest.mark.criterion("REQ-ING-048")
def test_get_returns_none_for_an_unknown_id(db_session) -> None:
    """Validates DataJobRequestRepository.get: an id with no row reads as None."""
    assert DataJobRequestRepository(db_session).get(uuid.uuid4()) is None


@pytest.mark.criterion("REQ-ING-048")
def test_latest_by_name_returns_the_newest_row_per_name(db_session) -> None:
    """Validates DataJobRequestRepository.latest_by_name: each name maps to its
    newest request of any status, and names never requested are absent."""
    repo = DataJobRequestRepository(db_session)
    old = repo.submit("fx", {}, requested_by="cockpit")
    assert _claim(repo) is not None
    repo.finish(old, ok=False, message="boom", now=_now())
    _row(db_session, old).started_at = _now() - timedelta(minutes=10)
    new = repo.submit("fx", {}, requested_by="cli")
    other = repo.submit("fred", {}, requested_by="cockpit")

    latest = repo.latest_by_name()

    assert set(latest) == {"fx", "fred"}
    assert latest["fx"].id == new
    assert latest["fx"].status == "pending"
    assert latest["fred"].id == other


@pytest.mark.criterion("REQ-ING-048")
def test_latest_by_name_ignores_rows_that_are_not_requests(db_session) -> None:
    """Validates DataJobRequestRepository.latest_by_name: the scheduler's own rows
    and request rows for a name that is not a data job are left out."""
    db_session.add_all(
        [
            BackgroundJob(job_type="fx_fetch", status="completed"),
            BackgroundJob(job_type="data_request:rm -rf", status="pending"),
            BackgroundJob(job_type="dataXrequest:fx", status="pending"),
        ]
    )
    db_session.flush()

    assert DataJobRequestRepository(db_session).latest_by_name() == {}


@pytest.mark.criterion("REQ-ING-048")
@pytest.mark.parametrize(
    "extra",
    [
        None,
        ["fx"],
        "fx",
        {"name": "rm -rf", "args": {}, "requested_by": "x"},
        {"name": 7, "args": {}, "requested_by": "x"},
        {"name": "fred", "args": {}, "requested_by": "x"},
    ],
    ids=["null", "list", "text", "unknown-name", "non-text-name", "other-job-type"],
)
def test_a_corrupt_row_reads_back_with_an_empty_name(db_session, extra) -> None:
    """Validates DataJobRequestRepository.get: a row whose extra is not an object,
    names no data job, or names a different job than its job type reads back with an
    empty name and no error, for the poller to refuse."""
    row = BackgroundJob(job_type="data_request:fx", status="pending", extra=extra)
    db_session.add(row)
    db_session.flush()
    repo = DataJobRequestRepository(db_session)

    record = repo.get(row.id)

    assert record is not None
    assert record.name == ""
    assert record.args == {}
    assert repo.latest_by_name()["fx"].name == ""


@pytest.mark.criterion("REQ-ING-048")
def test_a_corrupt_row_can_still_be_claimed_and_finished(db_session) -> None:
    """Validates DataJobRequestRepository.claim_next and finish: a corrupt pending
    row is claimable so the poller can fail it, and nothing raises on the way."""
    row = BackgroundJob(job_type="data_request:fx", status="pending", extra=None)
    db_session.add(row)
    db_session.flush()
    repo = DataJobRequestRepository(db_session)

    record = _claim(repo)
    assert record is not None
    assert record.name == ""
    repo.finish(record.id, ok=False, message="not a data job", now=_now())

    failed = repo.get(record.id)
    assert failed is not None
    assert (failed.status, failed.message) == ("failed", "not a data job")
