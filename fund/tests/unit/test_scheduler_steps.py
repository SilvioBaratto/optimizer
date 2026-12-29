"""Fund scheduler step functions, exercised headless (no started scheduler).

Contracts under test:

* ``run_rebalance_sweep`` drives every ``triggers.cron`` mandate once, in
  deterministic ``portfolio_id`` order, skips non-cron mandates, survives one
  portfolio erroring, marks its slot completed, and **never approves/resumes**.
* ``run_drift_monitor`` auto-enqueues **only** breached (``drift_l1 > threshold``)
  ``triggers.drift`` portfolios, skips in-band ones, skips a portfolio already
  awaiting HITL, and logs a re-profiling marker when the profile is stale.
* ``_drive_rebalance`` resolves the mandate + active ``ConstraintSet`` (a missing
  set is a clean skip, not fatal) and **returns without resuming** the run.
* ``run_orphan_reaper`` fails lease-expired fund slots and commits.
* Every step claims a slot and heartbeats while it runs.

Because ``FundJobRepository`` owns its own transactions (each mutator ``commit``s
so the slot lands for a reaper in another process — and the heartbeat pulses from
a **separate thread + connection**), these tests use a private, function-scoped
**file-based** SQLite engine rather than the shared SAVEPOINT ``db_session``. A
file DB gives each session/thread its own connection, so the cross-thread heartbeat
is safe.
"""

from __future__ import annotations

import json
import logging
import threading
import uuid
from collections.abc import Callable, Generator
from contextlib import contextmanager
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from _fund_fakes import ASOF, make_constraint_set, seed_panel
from langgraph.checkpoint.memory import MemorySaver
from langgraph.store.memory import InMemoryStore
from portopt_db.models import AgentDecision, AgentRun, BackgroundJob, Base
from sqlalchemy import create_engine
from sqlalchemy.orm import Session

import fund.observe as observe
from fund.audit.fund_job_repository import FundJobRepository
from fund.audit.mandate_repository import MandateRepository
from fund.audit.mifid_repository import MifidProfileRepository, put_constraint_set
from fund.audit.positions_repository import PositionRepository
from fund.audit.repository import AgentRunRepository
from fund.config import settings
from fund.scheduler import (
    SchedulerRuntime,
    _drive_rebalance,
    _heartbeat,
    configure_runtime,
    run_drift_monitor,
    run_orphan_reaper,
    run_rebalance_sweep,
)
from fund.schemas.mandate import PortfolioMandate, RunTriggers
from fund.tools.orders import place_orders

# Letter-bearing UUIDs (SQLite numeric-affinity trap) in a<b<c order so the
# deterministic ``list_active`` sweep is easy to assert.
PID_A = uuid.UUID("aaaaaaaa-aaaa-4aaa-8aaa-aaaaaaaaaaaa")
PID_B = uuid.UUID("bbbbbbbb-bbbb-4bbb-8bbb-bbbbbbbbbbbb")
PID_C = uuid.UUID("cccccccc-cccc-4ccc-8ccc-cccccccccccc")

SessionFactory = Callable[[], "contextmanager[Session]"]


# --- fixtures ---------------------------------------------------------------


@pytest.fixture
def session_factory(tmp_path) -> Generator[SessionFactory, None, None]:
    """A function-scoped file-based SQLite engine + a session-context factory.

    File-based (not ``:memory:``/StaticPool) so the step's working session and the
    heartbeat thread's session each get their own connection — no cross-thread
    single-connection hazard — while committing to one shared DB. Discarded on
    teardown.
    """
    engine = create_engine(
        f"sqlite:///{tmp_path / 'sched.db'}",
        connect_args={"check_same_thread": False, "timeout": 30},
    )
    Base.metadata.create_all(bind=engine)

    @contextmanager
    def _factory() -> Generator[Session, None, None]:
        session = Session(bind=engine)
        try:
            yield session
        finally:
            session.close()

    try:
        yield _factory
    finally:
        engine.dispose()


@pytest.fixture(autouse=True)
def _reset_module_runtime() -> Generator[None, None, None]:
    """Clear the module-level ``_runtime`` any test installs so it never leaks."""
    yield
    configure_runtime(None)


# --- seeding helpers --------------------------------------------------------


def _seed_mandate(
    factory: SessionFactory,
    pid: uuid.UUID,
    *,
    cron: bool,
    drift: bool,
    threshold: float = 0.1,
) -> None:
    mandate = PortfolioMandate(
        portfolio_id=str(pid),
        capital=Decimal("100000"),
        base_currency="EUR",
        drift_l1_threshold=threshold,
        triggers=RunTriggers(cron=cron, drift=drift),
    )
    with factory() as session:
        MandateRepository(session).upsert(mandate)
        session.commit()


def _seed_pre_bound_mandate(factory: SessionFactory, pid: uuid.UUID) -> None:
    """A stored mandate whose drift threshold predates the ``(0, 2)`` schema bound."""
    _seed_mandate(factory, pid, cron=True, drift=True)
    with factory() as session:
        row = MandateRepository(session).get(pid)
        row.mandate = {**row.mandate, "drift_l1_threshold": 5.0}
        row.drift_l1_threshold = 5.0
        session.commit()


def _seed_paused_run(factory: SessionFactory, pid: uuid.UUID) -> None:
    with factory() as session:
        repo = AgentRunRepository(session)
        run = repo.create_run(
            portfolio_id=pid, asof=ASOF, seed=1, universe=[], optimizer_config={}
        )
        repo.mark_paused(run.id)
        session.commit()


def _seed_run(
    factory: SessionFactory,
    pid: uuid.UUID,
    *,
    status: str,
    ended_ago: timedelta,
    weights: dict[str, float] | None = None,
    proposal: dict[str, float] | None = None,
) -> None:
    """A finished run that ended ``ended_ago`` ago, optionally with a proposal."""
    ended = datetime.now(UTC) - ended_ago
    with factory() as session:
        run = AgentRun(
            portfolio_id=pid,
            asof=ASOF,
            seed=1,
            universe=["AAA", "BBB"],
            optimizer_config={},
            status=status,
            weights=weights,
            created_at=ended - timedelta(minutes=5),
            finished_at=ended,
        )
        session.add(run)
        session.flush()
        if proposal is not None:
            AgentRunRepository(session).append_decision(
                run.id,
                agent="allocator",
                step="optimize_portfolio",
                llm_response=json.dumps({"weights": proposal}),
            )
        session.commit()


def _insert_stale_slot(factory: SessionFactory, job_type: str) -> None:
    with factory() as session:
        session.add(
            BackgroundJob(
                job_type=job_type,
                status="running",
                started_at=datetime.now(UTC),
                last_heartbeat_at=datetime.now(UTC) - timedelta(seconds=10_000),
            )
        )
        session.commit()


def _job_rows(factory: SessionFactory, job_type: str) -> list[BackgroundJob]:
    with factory() as session:
        return list(session.query(BackgroundJob).filter_by(job_type=job_type).all())


def _state(pid: uuid.UUID, drift_l1: float) -> observe.PortfolioState:
    return observe.PortfolioState(
        portfolio_id=pid, current={}, target={}, drift_l1=drift_l1, metrics={}
    )


def _not_due(session, pid, **_kwargs) -> observe.ReprofileStatus:
    return observe.ReprofileStatus(
        portfolio_id=pid,
        due=False,
        reasons=(),
        profiled_at=None,
        profile_age_days=None,
        reprofile_interval_days=365,
    )


# --- run_rebalance_sweep ----------------------------------------------------


def test_sweep_drives_each_cron_mandate_in_order(session_factory, monkeypatch):
    _seed_mandate(session_factory, PID_A, cron=True, drift=False)
    _seed_mandate(session_factory, PID_B, cron=True, drift=False)
    _seed_mandate(session_factory, PID_C, cron=False, drift=True)  # not cron → skip

    driven: list[uuid.UUID] = []
    monkeypatch.setattr(
        "fund.scheduler._drive_rebalance",
        lambda pid, asof, **_kw: driven.append(pid),
    )

    ok = run_rebalance_sweep(session_factory=session_factory, asof=ASOF)

    assert ok is True
    assert driven == [PID_A, PID_B]  # ordered by portfolio_id; C skipped
    rows = _job_rows(session_factory, "fund_rebalance_sweep")
    assert len(rows) == 1
    assert rows[0].status == "completed"


def test_sweep_survives_one_portfolio_error(session_factory, monkeypatch):
    _seed_mandate(session_factory, PID_A, cron=True, drift=False)
    _seed_mandate(session_factory, PID_B, cron=True, drift=False)

    driven: list[uuid.UUID] = []

    def _spy(pid, asof, **_kw):
        if pid == PID_A:
            raise RuntimeError("boom")
        driven.append(pid)

    monkeypatch.setattr("fund.scheduler._drive_rebalance", _spy)

    ok = run_rebalance_sweep(session_factory=session_factory, asof=ASOF)

    assert ok is True  # one portfolio erroring never aborts the sweep
    assert driven == [PID_B]
    assert _job_rows(session_factory, "fund_rebalance_sweep")[0].status == "completed"


def test_sweep_survives_a_stored_mandate_that_no_longer_validates(
    session_factory, monkeypatch
):
    _seed_mandate(session_factory, PID_A, cron=True, drift=False)
    _corrupt_mandate(session_factory, PID_A)
    _seed_mandate(session_factory, PID_B, cron=True, drift=False)

    driven: list[uuid.UUID] = []
    monkeypatch.setattr(
        "fund.scheduler._drive_rebalance",
        lambda pid, asof, **_kw: driven.append(pid),
    )

    ok = run_rebalance_sweep(session_factory=session_factory, asof=ASOF)

    assert ok is True
    assert driven == [PID_B]  # A's unreadable mandate is skipped, B still rebalances
    assert _job_rows(session_factory, "fund_rebalance_sweep")[0].status == "completed"


def _open_gate(session: Session, pid: uuid.UUID) -> None:
    """What a driven round leaves behind: a paused run, flushed but not committed."""
    repo = AgentRunRepository(session)
    repo.mark_paused(
        repo.create_run(
            portfolio_id=pid, asof=ASOF, seed=1, universe=[], optimizer_config={}
        ).id
    )


def test_sweep_commits_each_portfolio_so_its_gate_is_visible_mid_sweep(
    session_factory, monkeypatch
):
    _seed_mandate(session_factory, PID_A, cron=True, drift=False)
    _seed_mandate(session_factory, PID_B, cron=True, drift=False)
    seen: dict[str, int] = {}

    def _drive(pid, asof, *, session, **_kw):
        if pid == PID_A:
            _open_gate(session, pid)
            return
        with session_factory() as other:  # e.g. the TUI / a freeze, mid-sweep
            seen["gates_of_a"] = len(AgentRunRepository(other).list_paused_runs(PID_A))

    monkeypatch.setattr("fund.scheduler._drive_rebalance", _drive)

    assert run_rebalance_sweep(session_factory=session_factory, asof=ASOF) is True

    assert seen["gates_of_a"] == 1  # A's gate was committed before B was driven


def test_drift_monitor_commits_each_portfolio_so_its_gate_is_visible_mid_run(
    session_factory, monkeypatch
):
    _seed_mandate(session_factory, PID_A, cron=False, drift=True, threshold=0.1)
    _seed_mandate(session_factory, PID_B, cron=False, drift=True, threshold=0.1)
    monkeypatch.setattr(observe, "portfolio_state", lambda s, pid: _state(pid, 0.9))
    monkeypatch.setattr(observe, "reprofile_status", _not_due)
    seen: dict[str, int] = {}

    def _drive(pid, asof, *, session, **_kw):
        if pid == PID_A:
            _open_gate(session, pid)
            return
        with session_factory() as other:
            seen["gates_of_a"] = len(AgentRunRepository(other).list_paused_runs(PID_A))

    monkeypatch.setattr("fund.scheduler._drive_rebalance", _drive)

    assert run_drift_monitor(session_factory=session_factory, asof=ASOF) is True

    assert seen["gates_of_a"] == 1


# --- a failing portfolio must not leak into, or poison, the rest of the step ------

_STEPS = ("sweep", "drift")
_STEP_JOB_TYPE = {"sweep": "fund_rebalance_sweep", "drift": "fund_drift_monitor"}


def _run_step(step: str, factory: SessionFactory, monkeypatch) -> bool:
    """Run the sweep or the drift monitor over breached, cron+drift mandates."""
    monkeypatch.setattr(observe, "portfolio_state", lambda s, pid: _state(pid, 0.9))
    monkeypatch.setattr(observe, "reprofile_status", _not_due)
    if step == "sweep":
        return run_rebalance_sweep(session_factory=factory, asof=ASOF)
    return run_drift_monitor(session_factory=factory, asof=ASOF)


def _poison_session(session: Session, pid: uuid.UUID) -> None:
    """Write a half-run then fail a flush, leaving the session needing a rollback."""
    repo = AgentRunRepository(session)
    run = repo.create_run(
        portfolio_id=pid, asof=ASOF, seed=1, universe=[], optimizer_config={}
    )
    repo.append_decision(run.id, agent="allocator", step="optimize_portfolio")
    session.add(
        AgentDecision(run_id=run.id, decision_index=0, agent="x", step="duplicate")
    )
    session.flush()  # uq_agent_decision_run_index -> IntegrityError


def _runs_of(factory: SessionFactory, pid: uuid.UUID) -> list[AgentRun]:
    with factory() as session:
        return list(session.query(AgentRun).filter_by(portfolio_id=pid).all())


@pytest.mark.parametrize("step", _STEPS)
def test_failed_portfolio_leaves_no_half_written_run_behind(
    session_factory, monkeypatch, step
):
    _seed_mandate(session_factory, PID_A, cron=True, drift=True, threshold=0.1)
    _seed_mandate(session_factory, PID_B, cron=True, drift=True, threshold=0.1)

    def _drive(pid, asof, *, session, **_kw):
        if pid == PID_A:
            AgentRunRepository(session).create_run(  # flushed, then the LLM dies
                portfolio_id=pid, asof=ASOF, seed=1, universe=[], optimizer_config={}
            )
            raise RuntimeError("LLM 429")
        _open_gate(session, pid)

    monkeypatch.setattr("fund.scheduler._drive_rebalance", _drive)

    assert _run_step(step, session_factory, monkeypatch) is True

    assert _runs_of(session_factory, PID_A) == []  # no zombie 'pending' row
    assert [r.status for r in _runs_of(session_factory, PID_B)] == ["paused"]


@pytest.mark.parametrize("step", _STEPS)
def test_database_error_in_one_portfolio_does_not_stop_the_rest(
    session_factory, monkeypatch, step
):
    _seed_mandate(session_factory, PID_A, cron=True, drift=True, threshold=0.1)
    _seed_mandate(session_factory, PID_B, cron=True, drift=True, threshold=0.1)

    def _drive(pid, asof, *, session, **_kw):
        if pid == PID_A:
            _poison_session(session, pid)
        _open_gate(session, pid)

    monkeypatch.setattr("fund.scheduler._drive_rebalance", _drive)

    assert _run_step(step, session_factory, monkeypatch) is True

    assert _runs_of(session_factory, PID_A) == []
    assert [r.status for r in _runs_of(session_factory, PID_B)] == ["paused"]
    assert _job_rows(session_factory, _STEP_JOB_TYPE[step])[0].status == "completed"


@pytest.mark.parametrize("step", _STEPS)
def test_step_aborted_on_a_poisoned_session_still_marks_its_slot_failed(
    session_factory, monkeypatch, step
):
    _seed_mandate(session_factory, PID_A, cron=True, drift=True, threshold=0.1)

    def _poisoned_then_boom(session, *_a, **_k):
        _poison_session(session, PID_A)

    monkeypatch.setattr("fund.scheduler._sweep_cron_mandates", _poisoned_then_boom)
    monkeypatch.setattr("fund.scheduler._monitor_drift_mandates", _poisoned_then_boom)

    assert _run_step(step, session_factory, monkeypatch) is False

    rows = _job_rows(session_factory, _STEP_JOB_TYPE[step])
    assert [r.status for r in rows] == ["failed"]  # not stuck 'running' for the reaper


@pytest.mark.parametrize("step", _STEPS)
def test_partial_failure_is_recorded_on_the_completed_slot(
    session_factory, monkeypatch, step
):
    _seed_mandate(session_factory, PID_A, cron=True, drift=True, threshold=0.1)
    _seed_mandate(session_factory, PID_B, cron=True, drift=True, threshold=0.1)

    def _drive(pid, asof, *, session, **_kw):
        if pid == PID_A:
            raise RuntimeError("LLM 429")

    monkeypatch.setattr("fund.scheduler._drive_rebalance", _drive)

    assert _run_step(step, session_factory, monkeypatch) is True

    row = _job_rows(session_factory, _STEP_JOB_TYPE[step])[0]
    assert row.status == "completed"  # B still ran, so the slot did its job
    assert row.error is not None
    assert "1 of 2" in row.error
    assert str(PID_A) in row.error
    assert str(PID_B) not in row.error


@pytest.mark.parametrize("step", _STEPS)
def test_step_where_every_portfolio_errors_is_reported_failed(
    session_factory, monkeypatch, step
):
    _seed_mandate(session_factory, PID_A, cron=True, drift=True, threshold=0.1)
    _seed_mandate(session_factory, PID_B, cron=True, drift=True, threshold=0.1)

    def _drive(pid, asof, *, session, **_kw):
        raise RuntimeError("LLM outage")

    monkeypatch.setattr("fund.scheduler._drive_rebalance", _drive)

    ok = _run_step(step, session_factory, monkeypatch)

    assert ok is False  # so ``python -m fund.scheduler`` exits non-zero
    row = _job_rows(session_factory, _STEP_JOB_TYPE[step])[0]
    assert row.status == "failed"
    assert row.error is not None
    assert "2 of 2" in row.error


@pytest.mark.parametrize("step", _STEPS)
def test_step_with_nothing_to_drive_is_not_reported_failed(
    session_factory, monkeypatch, step
):
    monkeypatch.setattr("fund.scheduler._drive_rebalance", lambda *a, **k: None)

    assert _run_step(step, session_factory, monkeypatch) is True

    row = _job_rows(session_factory, _STEP_JOB_TYPE[step])[0]
    assert (row.status, row.error) == ("completed", None)


def _corrupt_mandate(factory: SessionFactory, pid: uuid.UUID) -> None:
    """Strip a required field from the persisted JSON, as a schema change would."""
    with factory() as session:
        row = MandateRepository(session).get(pid)
        assert row is not None
        row.mandate = {k: v for k, v in row.mandate.items() if k != "triggers"}
        session.commit()


@pytest.mark.parametrize("step", _STEPS)
def test_invalid_mandate_row_does_not_stop_the_portfolios_after_it(
    session_factory, monkeypatch, step
):
    # PID_A sorts first, so a validation error that escapes the per-portfolio
    # isolation would starve every portfolio behind it on every run.
    _seed_mandate(session_factory, PID_A, cron=True, drift=True, threshold=0.1)
    _seed_mandate(session_factory, PID_B, cron=True, drift=True, threshold=0.1)
    _corrupt_mandate(session_factory, PID_A)

    driven: list[uuid.UUID] = []
    monkeypatch.setattr(
        "fund.scheduler._drive_rebalance",
        lambda pid, asof, **_kw: driven.append(pid),
    )

    assert _run_step(step, session_factory, monkeypatch) is True

    assert driven == [PID_B]
    row = _job_rows(session_factory, _STEP_JOB_TYPE[step])[0]
    assert row.status == "completed"  # B still ran
    assert row.error is not None
    assert "1 of 2" in row.error
    assert str(PID_A) in row.error


@pytest.mark.parametrize("step", _STEPS)
def test_step_where_every_mandate_is_invalid_is_reported_failed(
    session_factory, monkeypatch, step
):
    _seed_mandate(session_factory, PID_A, cron=True, drift=True, threshold=0.1)
    _corrupt_mandate(session_factory, PID_A)
    monkeypatch.setattr("fund.scheduler._drive_rebalance", lambda *a, **k: None)

    assert _run_step(step, session_factory, monkeypatch) is False

    row = _job_rows(session_factory, _STEP_JOB_TYPE[step])[0]
    assert row.status == "failed"
    assert row.error is not None
    assert str(PID_A) in row.error


def test_sweep_skips_when_slot_busy(session_factory, monkeypatch):
    _seed_mandate(session_factory, PID_A, cron=True, drift=False)
    with session_factory() as session:
        FundJobRepository(session).claim_or_create("fund_rebalance_sweep")  # occupy

    driven: list[int] = []
    monkeypatch.setattr(
        "fund.scheduler._drive_rebalance", lambda *a, **k: driven.append(1)
    )

    ok = run_rebalance_sweep(session_factory=session_factory, asof=ASOF)

    assert ok is False
    assert driven == []


def test_sweep_claims_slot_and_heartbeats(session_factory, monkeypatch):
    _seed_mandate(session_factory, PID_A, cron=True, drift=False)

    pulses: list[uuid.UUID] = []
    original = FundJobRepository.update_heartbeat

    def _counting(self, job_id):
        pulses.append(job_id)
        return original(self, job_id)

    monkeypatch.setattr(FundJobRepository, "update_heartbeat", _counting)
    monkeypatch.setattr("fund.scheduler._drive_rebalance", lambda *a, **k: None)

    ok = run_rebalance_sweep(session_factory=session_factory, asof=ASOF)

    assert ok is True
    assert len(pulses) >= 1  # the heartbeat thread pulsed while the step ran


# --- per-portfolio transaction boundaries -----------------------------------


@pytest.fixture(params=["sweep", "drift"])
def three_portfolio_step(request, session_factory, monkeypatch) -> Callable[[], bool]:
    """A step over PID_A/B/C that reaches ``_drive_rebalance`` once per portfolio."""
    is_sweep = request.param == "sweep"
    for pid in (PID_A, PID_B, PID_C):
        _seed_mandate(
            session_factory, pid, cron=is_sweep, drift=not is_sweep, threshold=0.1
        )
    if not is_sweep:
        monkeypatch.setattr(observe, "portfolio_state", lambda s, pid: _state(pid, 0.9))
        monkeypatch.setattr(observe, "reprofile_status", _not_due)
    step = run_rebalance_sweep if is_sweep else run_drift_monitor
    return lambda: step(session_factory=session_factory, asof=ASOF)


def _pause_a_run(session: Session, pid: uuid.UUID) -> None:
    """Leave an ``agent_runs`` row paused at the gate, flushed but not committed."""
    repo = AgentRunRepository(session)
    run = repo.create_run(
        portfolio_id=pid, asof=ASOF, seed=1, universe=[], optimizer_config={}
    )
    repo.mark_paused(run.id)


def _paused_portfolios(factory: SessionFactory) -> set[uuid.UUID | None]:
    """Portfolios with a paused run, as an independent (other-process) reader sees."""
    with factory() as session:
        return {r.portfolio_id for r in AgentRunRepository(session).list_paused_runs()}


def test_step_commits_each_portfolio_before_driving_the_next(
    three_portfolio_step, session_factory, monkeypatch
):
    seen_by_others: dict[uuid.UUID, set[uuid.UUID | None]] = {}

    def _drive(pid, asof, *, session, **_kw):
        seen_by_others[pid] = _paused_portfolios(session_factory)
        _pause_a_run(session, pid)

    monkeypatch.setattr("fund.scheduler._drive_rebalance", _drive)

    assert three_portfolio_step() is True

    # A gate must be visible to the adviser (and survive a crash) the moment its
    # portfolio is done, not only when the whole sweep ends.
    assert seen_by_others == {
        PID_A: set(),
        PID_B: {PID_A},
        PID_C: {PID_A, PID_B},
    }


def test_step_survives_a_database_error_in_one_portfolio(
    three_portfolio_step, session_factory, monkeypatch
):
    def _drive(pid, asof, *, session, **_kw):
        if pid == PID_B:
            # Not JSON-serialisable: the INSERT fails inside flush, which leaves the
            # session needing a rollback.
            AgentRunRepository(session).create_run(
                portfolio_id=pid,
                asof=ASOF,
                seed=1,
                universe=[],
                optimizer_config={"bad": object()},
            )
        _pause_a_run(session, pid)

    monkeypatch.setattr("fund.scheduler._drive_rebalance", _drive)

    assert three_portfolio_step() is True

    assert _paused_portfolios(session_factory) == {PID_A, PID_C}
    with session_factory() as session:
        statuses = {r.status for r in session.query(BackgroundJob).all()}
    assert statuses == {"completed"}


class _SaturdayClock(datetime):
    """``datetime`` frozen to the Saturday after the panel's last stored bar."""

    @classmethod
    def now(cls, tz=None):  # type: ignore[override]
        return datetime(2024, 2, 10, 3, 0, tzinfo=tz)  # panel's last bar: Fri 02-09


def _ticket_at_default_bar(session_factory, monkeypatch, run_step) -> dict:
    """Run a step with no ``asof`` and try to place a ticket at the bar it drove."""
    with session_factory() as session:
        seed_panel(session)
        session.commit()
    monkeypatch.setattr("fund.scheduler.datetime", _SaturdayClock)
    driven: list[object] = []
    monkeypatch.setattr(
        "fund.scheduler._drive_rebalance", lambda pid, asof, **_kw: driven.append(asof)
    )

    assert run_step() is True

    with session_factory() as session:
        return place_orders(session, driven[0], {"AAA": 1.0}, PID_A)


def test_sweep_default_decision_bar_leaves_a_fill_bar_for_place_orders(
    session_factory, monkeypatch
):
    _seed_mandate(session_factory, PID_A, cron=True, drift=False)

    result = _ticket_at_default_bar(
        session_factory,
        monkeypatch,
        lambda: run_rebalance_sweep(session_factory=session_factory),
    )

    assert result["ok"] is True, result  # asof=today left no bar to fill at


def test_drift_monitor_default_decision_bar_leaves_a_fill_bar_for_place_orders(
    session_factory, monkeypatch
):
    _seed_mandate(session_factory, PID_A, cron=False, drift=True, threshold=0.1)
    monkeypatch.setattr(observe, "portfolio_state", lambda s, pid: _state(pid, 0.9))
    monkeypatch.setattr(observe, "reprofile_status", _not_due)

    result = _ticket_at_default_bar(
        session_factory,
        monkeypatch,
        lambda: run_drift_monitor(session_factory=session_factory),
    )

    assert result["ok"] is True, result


# --- run_drift_monitor ------------------------------------------------------


@pytest.mark.criterion("REQ-FUND-014")
def test_drift_monitor_enqueues_only_breached(session_factory, monkeypatch):
    _seed_mandate(
        session_factory, PID_A, cron=False, drift=True, threshold=0.1
    )  # breach
    _seed_mandate(
        session_factory, PID_B, cron=False, drift=True, threshold=0.1
    )  # in-band
    _seed_mandate(session_factory, PID_C, cron=True, drift=False)  # not drift → skip

    drifts = {PID_A: 0.5, PID_B: 0.05}
    monkeypatch.setattr(
        observe, "portfolio_state", lambda s, pid: _state(pid, drifts[pid])
    )
    monkeypatch.setattr(observe, "reprofile_status", _not_due)

    driven: list[uuid.UUID] = []
    monkeypatch.setattr(
        "fund.scheduler._drive_rebalance",
        lambda pid, asof, **_kw: driven.append(pid),
    )

    ok = run_drift_monitor(session_factory=session_factory, asof=ASOF)

    assert ok is True
    assert driven == [PID_A]  # only the breached drift portfolio
    assert _job_rows(session_factory, "fund_drift_monitor")[0].status == "completed"


@pytest.mark.criterion("REQ-FUND-014")
def test_drift_monitor_skips_already_paused(session_factory, monkeypatch):
    _seed_mandate(session_factory, PID_A, cron=False, drift=True, threshold=0.1)
    _seed_paused_run(session_factory, PID_A)  # already awaiting HITL

    monkeypatch.setattr(
        observe, "portfolio_state", lambda s, pid: _state(pid, 0.9)
    )  # breach
    monkeypatch.setattr(observe, "reprofile_status", _not_due)

    driven: list[uuid.UUID] = []
    monkeypatch.setattr(
        "fund.scheduler._drive_rebalance",
        lambda pid, asof, **_kw: driven.append(pid),
    )

    ok = run_drift_monitor(session_factory=session_factory, asof=ASOF)

    assert ok is True
    assert driven == []  # breached but already paused → skipped (no stacking)


@pytest.mark.criterion("REQ-FUND-014")
def test_drift_monitor_ignores_a_proposal_no_adviser_approved(
    session_factory, monkeypatch
):
    _seed_mandate(session_factory, PID_A, cron=False, drift=True, threshold=0.1)
    # Never invested: the only run was rejected, but its allocator proposal survives.
    _seed_run(
        session_factory,
        PID_A,
        status="rejected",
        ended_ago=timedelta(days=30),
        proposal={"AAA": 0.6, "BBB": 0.4},
    )
    monkeypatch.setattr(observe, "reprofile_status", _not_due)
    driven: list[uuid.UUID] = []
    monkeypatch.setattr(
        "fund.scheduler._drive_rebalance",
        lambda pid, asof, **_kw: driven.append(pid),
    )

    ok = run_drift_monitor(session_factory=session_factory, asof=ASOF)

    assert ok is True
    assert driven == []  # an uninvested book has no approved target to drift from


def _seed_drifted_invested_portfolio(
    factory: SessionFactory, *, discarded_ago: timedelta
) -> None:
    """Approved 60/40 target, book held 100/0 (breach), then a rejected re-run."""
    _seed_mandate(factory, PID_A, cron=False, drift=True, threshold=0.1)
    _seed_run(
        factory,
        PID_A,
        status="completed",
        ended_ago=timedelta(days=60),
        weights={"AAA": 0.6, "BBB": 0.4},
    )
    with factory() as session:
        PositionRepository(session).set_holdings(
            PID_A, [{"ticker": "AAA", "weight": 1.0}], asof=ASOF
        )
        session.commit()
    _seed_run(
        factory,
        PID_A,
        status="rejected",
        ended_ago=discarded_ago,
        proposal={"AAA": 0.5, "BBB": 0.5},
    )


@pytest.mark.criterion("REQ-FUND-014")
def test_drift_monitor_does_not_rerun_a_never_approved_rejected_portfolio(
    session_factory, monkeypatch
):
    # The first round of a new portfolio was rejected: nothing is held and the
    # declined proposal must not become the drift target, or every tick would
    # start another paid LLM round against a 1.0 "breach".
    _seed_mandate(session_factory, PID_A, cron=False, drift=True, threshold=0.1)
    with session_factory() as session:
        repo = AgentRunRepository(session)
        run = repo.create_run(
            portfolio_id=PID_A, asof=ASOF, seed=1, universe=[], optimizer_config={}
        )
        repo.append_decision(
            run.id,
            agent="allocator",
            step="optimize_portfolio",
            llm_response='{"weights": {"AAA": 0.6, "BBB": 0.4}}',
        )
        repo.finalize_run(run.id, weights={}, status="rejected")
        session.commit()
    monkeypatch.setattr(observe, "reprofile_status", _not_due)

    driven: list[uuid.UUID] = []
    monkeypatch.setattr(
        "fund.scheduler._drive_rebalance",
        lambda pid, asof, **_kw: driven.append(pid),
    )

    ok = run_drift_monitor(session_factory=session_factory, asof=ASOF)

    assert ok is True
    assert driven == []


@pytest.mark.criterion("REQ-FUND-014")
def test_drift_monitor_waits_out_the_cooldown_after_a_rejected_rebalance(
    session_factory, monkeypatch
):
    _seed_drifted_invested_portfolio(session_factory, discarded_ago=timedelta(hours=1))
    monkeypatch.setattr(observe, "reprofile_status", _not_due)
    driven: list[uuid.UUID] = []
    monkeypatch.setattr(
        "fund.scheduler._drive_rebalance",
        lambda pid, asof, **_kw: driven.append(pid),
    )

    ok = run_drift_monitor(session_factory=session_factory, asof=ASOF)

    assert ok is True
    assert driven == []  # the adviser's rejection is not overridden on the next tick


@pytest.mark.criterion("REQ-FUND-014")
def test_drift_monitor_retries_once_the_cooldown_has_elapsed(
    session_factory, monkeypatch
):
    _seed_drifted_invested_portfolio(session_factory, discarded_ago=timedelta(days=3))
    monkeypatch.setattr(observe, "reprofile_status", _not_due)
    driven: list[uuid.UUID] = []
    monkeypatch.setattr(
        "fund.scheduler._drive_rebalance",
        lambda pid, asof, **_kw: driven.append(pid),
    )

    ok = run_drift_monitor(session_factory=session_factory, asof=ASOF)

    assert ok is True
    assert driven == [PID_A]


def test_drift_monitor_logs_reprofile_marker_when_due(
    session_factory, monkeypatch, caplog
):
    _seed_mandate(session_factory, PID_A, cron=False, drift=True, threshold=0.1)

    monkeypatch.setattr(
        observe, "portfolio_state", lambda s, pid: _state(pid, 0.01)
    )  # in-band
    monkeypatch.setattr(
        observe,
        "reprofile_status",
        lambda s, pid, **_kw: observe.ReprofileStatus(
            portfolio_id=pid,
            due=True,
            reasons=("annual",),
            profiled_at=None,
            profile_age_days=None,
            reprofile_interval_days=365,
        ),
    )
    monkeypatch.setattr("fund.scheduler._drive_rebalance", lambda *a, **k: None)

    with caplog.at_level(logging.WARNING, logger="fund.scheduler"):
        run_drift_monitor(session_factory=session_factory, asof=ASOF)

    assert "re-profiling" in caplog.text


# --- _drive_rebalance -------------------------------------------------------


def test_drive_rebalance_skips_missing_constraint_set(session_factory, monkeypatch):
    _seed_mandate(session_factory, PID_A, cron=True, drift=False)
    persistence = SimpleNamespace(store=InMemoryStore(), saver=MemorySaver())  # empty

    called: list[int] = []
    monkeypatch.setattr("fund.agents.graph.run_fund", lambda *a, **k: called.append(1))

    with session_factory() as session:
        _drive_rebalance(
            PID_A,
            ASOF,
            session=session,
            persistence=persistence,
            model=object(),
            fallback=None,
        )

    assert called == []  # no active ConstraintSet → run_fund never invoked


def test_drive_rebalance_refills_a_lost_store_entry_from_the_profile(
    session_factory, monkeypatch
):
    _seed_mandate(session_factory, PID_A, cron=True, drift=False)
    with session_factory() as session:
        MifidProfileRepository(session).add_version(
            portfolio_id=PID_A,
            questionnaire={},
            constraint_set=make_constraint_set(PID_A).model_dump(mode="json"),
            suitability={},
            store_key=settings.constraint_set_store_key,
        )
        session.commit()
    store = InMemoryStore()  # the langgraph schema was recreated: cache is empty
    persistence = SimpleNamespace(store=store, saver=MemorySaver())

    fake_run = MagicMock()
    fake_run.run_id = uuid.uuid4()
    fake_run.status = "paused"
    called: list[int] = []
    monkeypatch.setattr(
        "fund.agents.graph.run_fund", lambda *a, **k: called.append(1) or fake_run
    )

    with session_factory() as session:
        _drive_rebalance(
            PID_A,
            ASOF,
            session=session,
            persistence=persistence,
            model=object(),
            fallback=None,
        )

    assert called == [1]  # the persisted profile, not the cache, gates the run


def test_drive_rebalance_reaches_gate_but_never_resumes(session_factory, monkeypatch):
    _seed_mandate(session_factory, PID_A, cron=True, drift=False)
    store = InMemoryStore()
    put_constraint_set(
        store, make_constraint_set(PID_A), store_key=settings.constraint_set_store_key
    )
    persistence = SimpleNamespace(store=store, saver=MemorySaver())

    fake_run = MagicMock()
    fake_run.run_id = uuid.uuid4()
    fake_run.status = "paused"
    monkeypatch.setattr("fund.agents.graph.run_fund", lambda *a, **k: fake_run)

    with session_factory() as session:
        _drive_rebalance(
            PID_A,
            ASOF,
            session=session,
            persistence=persistence,
            model=object(),
            fallback=None,
        )

    fake_run.resume.assert_not_called()  # driver drives to the gate, never approves


@pytest.mark.parametrize("status", ["rejected", "incomplete"])
def test_drive_rebalance_does_not_claim_a_gate_for_a_run_that_has_none(
    session_factory, monkeypatch, caplog, status
):
    """A run halted by a freeze or cut short never paused; the log must not say so."""
    _seed_mandate(session_factory, PID_A, cron=True, drift=False)
    store = InMemoryStore()
    put_constraint_set(
        store, make_constraint_set(PID_A), store_key=settings.constraint_set_store_key
    )
    persistence = SimpleNamespace(store=store, saver=MemorySaver())
    fake_run = MagicMock()
    fake_run.run_id = uuid.uuid4()
    fake_run.status = status
    monkeypatch.setattr("fund.agents.graph.run_fund", lambda *a, **k: fake_run)

    with (
        caplog.at_level(logging.INFO, logger="fund.scheduler"),
        session_factory() as session,
    ):
        _drive_rebalance(
            PID_A,
            ASOF,
            session=session,
            persistence=persistence,
            model=object(),
            fallback=None,
        )

    assert "HITL gate" not in caplog.text
    assert f"status={status}" in caplog.text
    assert "no approval gate" in caplog.text


def test_drive_rebalance_skips_already_paused(session_factory, monkeypatch):
    _seed_mandate(session_factory, PID_A, cron=True, drift=False)
    _seed_paused_run(session_factory, PID_A)
    store = InMemoryStore()
    put_constraint_set(
        store, make_constraint_set(PID_A), store_key=settings.constraint_set_store_key
    )
    persistence = SimpleNamespace(store=store, saver=MemorySaver())

    called: list[int] = []
    monkeypatch.setattr("fund.agents.graph.run_fund", lambda *a, **k: called.append(1))

    with session_factory() as session:
        _drive_rebalance(
            PID_A,
            ASOF,
            session=session,
            persistence=persistence,
            model=object(),
            fallback=None,
        )

    assert called == []  # a paused run already awaits HITL → no second run


def test_drive_rebalance_flags_a_paused_run_too_old_to_approve(
    session_factory, monkeypatch, caplog
):
    """A gate left open past the approval window can only be rejected; the skip must
    say so, or the portfolio's rebalances stay silently blocked behind it."""
    _seed_mandate(session_factory, PID_A, cron=True, drift=False)
    _seed_paused_run(session_factory, PID_A)
    with session_factory() as session:
        (run,) = AgentRunRepository(session).list_paused_runs(PID_A)
        stale_id = run.id
        run.started_at = datetime.now(UTC) - timedelta(
            days=settings.approval_max_age_days + 1
        )
        session.commit()
    store = InMemoryStore()
    put_constraint_set(
        store, make_constraint_set(PID_A), store_key=settings.constraint_set_store_key
    )
    persistence = SimpleNamespace(store=store, saver=MemorySaver())
    called: list[int] = []
    monkeypatch.setattr("fund.agents.graph.run_fund", lambda *a, **k: called.append(1))

    with (
        caplog.at_level(logging.WARNING, logger="fund.scheduler"),
        session_factory() as session,
    ):
        _drive_rebalance(
            PID_A,
            ASOF,
            session=session,
            persistence=persistence,
            model=object(),
            fallback=None,
        )

    assert called == []
    flagged = [
        r.getMessage()
        for r in caplog.records
        if r.levelno >= logging.WARNING and "stale" in r.getMessage()
    ]
    assert len(flagged) == 1
    assert str(stale_id) in flagged[0]


# --- run_orphan_reaper ------------------------------------------------------


def test_orphan_reaper_fails_stale_slots(session_factory):
    _insert_stale_slot(session_factory, "fund_rebalance_sweep")

    ok = run_orphan_reaper(session_factory=session_factory)

    assert ok is True
    rows = _job_rows(session_factory, "fund_rebalance_sweep")
    assert rows[0].status == "failed"


def test_orphan_reaper_spares_fresh_slots(session_factory):
    with session_factory() as session:
        FundJobRepository(session).claim_or_create("fund_drift_monitor")  # fresh

    ok = run_orphan_reaper(session_factory=session_factory)

    assert ok is True
    rows = _job_rows(session_factory, "fund_drift_monitor")
    assert rows[0].status == "pending"  # fresh lease untouched


def test_orphan_reaper_returns_false_on_error(session_factory, monkeypatch):
    def _boom(*_a, **_k):
        raise RuntimeError("db down")

    monkeypatch.setattr(FundJobRepository, "reap_orphans", _boom)

    ok = run_orphan_reaper(session_factory=session_factory)

    assert ok is False  # a reaper tick failure is non-fatal (logged), never raised


# --- _drive_rebalance additional guards -------------------------------------


def test_drive_rebalance_skips_missing_mandate(session_factory, monkeypatch):
    # No mandate seeded for PID_A → clean skip, run_fund never invoked.
    persistence = SimpleNamespace(store=InMemoryStore(), saver=MemorySaver())
    called: list[int] = []
    monkeypatch.setattr("fund.agents.graph.run_fund", lambda *a, **k: called.append(1))

    with session_factory() as session:
        _drive_rebalance(
            PID_A,
            ASOF,
            session=session,
            persistence=persistence,
            model=object(),
            fallback=None,
        )

    assert called == []


def test_drive_rebalance_skips_without_persistence(session_factory, monkeypatch):
    _seed_mandate(session_factory, PID_A, cron=True, drift=False)
    called: list[int] = []
    monkeypatch.setattr("fund.agents.graph.run_fund", lambda *a, **k: called.append(1))

    with session_factory() as session:
        _drive_rebalance(
            PID_A,
            ASOF,
            session=session,
            persistence=None,  # no persistence store available → skip
            model=object(),
            fallback=None,
        )

    assert called == []


# --- configure_runtime + infra-error / heartbeat branches -------------------


def test_configured_runtime_is_passed_to_the_driver(session_factory, monkeypatch):
    _seed_mandate(session_factory, PID_A, cron=True, drift=False)
    sentinel_model = object()
    sentinel_persistence = SimpleNamespace(store=InMemoryStore(), saver=MemorySaver())
    configure_runtime(
        SchedulerRuntime(
            model=sentinel_model, fallback=None, persistence=sentinel_persistence
        )
    )

    seen: dict[str, object] = {}
    monkeypatch.setattr(
        "fund.scheduler._drive_rebalance",
        lambda pid, asof, *, session, persistence, model, fallback: seen.update(
            model=model, persistence=persistence
        ),
    )

    ok = run_rebalance_sweep(session_factory=session_factory, asof=ASOF)  # runtime=None

    assert ok is True
    assert seen["model"] is sentinel_model
    assert seen["persistence"] is sentinel_persistence


def test_sweep_marks_slot_failed_on_infra_error(session_factory, monkeypatch):
    _seed_mandate(session_factory, PID_A, cron=True, drift=False)
    monkeypatch.setattr(
        MandateRepository,
        "list_active",
        lambda self: (_ for _ in ()).throw(RuntimeError("db exploded")),
    )

    ok = run_rebalance_sweep(session_factory=session_factory, asof=ASOF)

    assert ok is False
    assert _job_rows(session_factory, "fund_rebalance_sweep")[0].status == "failed"


@pytest.mark.criterion("REQ-FUND-015")
def test_drift_monitor_skips_when_slot_busy(session_factory, monkeypatch):
    with session_factory() as session:
        FundJobRepository(session).claim_or_create("fund_drift_monitor")  # occupy

    monkeypatch.setattr("fund.scheduler._drive_rebalance", lambda *a, **k: None)

    ok = run_drift_monitor(session_factory=session_factory, asof=ASOF)

    assert ok is False


@pytest.mark.criterion("REQ-FUND-015")
def test_drift_monitor_marks_slot_failed_on_infra_error(session_factory, monkeypatch):
    _seed_mandate(session_factory, PID_A, cron=False, drift=True)
    monkeypatch.setattr(
        MandateRepository,
        "list_active",
        lambda self: (_ for _ in ()).throw(RuntimeError("db exploded")),
    )

    ok = run_drift_monitor(session_factory=session_factory, asof=ASOF)

    assert ok is False
    assert _job_rows(session_factory, "fund_drift_monitor")[0].status == "failed"


def test_drift_monitor_survives_one_portfolio_error(session_factory, monkeypatch):
    _seed_mandate(session_factory, PID_A, cron=False, drift=True, threshold=0.1)
    _seed_mandate(session_factory, PID_B, cron=False, drift=True, threshold=0.1)

    def _state_or_boom(session, pid):
        if pid == PID_A:
            raise RuntimeError("state unavailable")
        return _state(pid, 0.01)  # B in-band

    monkeypatch.setattr(observe, "portfolio_state", _state_or_boom)
    monkeypatch.setattr(observe, "reprofile_status", _not_due)
    driven: list[uuid.UUID] = []
    monkeypatch.setattr(
        "fund.scheduler._drive_rebalance",
        lambda pid, asof, **_kw: driven.append(pid),
    )

    ok = run_drift_monitor(session_factory=session_factory, asof=ASOF)

    assert ok is True  # A erroring does not abort the monitor
    assert driven == []  # A errored (no enqueue); B in-band (no enqueue)


def test_drift_monitor_survives_a_stored_mandate_that_no_longer_validates(
    session_factory, monkeypatch
):
    _seed_pre_bound_mandate(session_factory, PID_A)
    _seed_mandate(session_factory, PID_B, cron=False, drift=True, threshold=0.1)

    monkeypatch.setattr(observe, "portfolio_state", lambda s, pid: _state(pid, 0.5))
    monkeypatch.setattr(observe, "reprofile_status", _not_due)
    driven: list[uuid.UUID] = []
    monkeypatch.setattr(
        "fund.scheduler._drive_rebalance",
        lambda pid, asof, **_kw: driven.append(pid),
    )

    ok = run_drift_monitor(session_factory=session_factory, asof=ASOF)

    assert ok is True
    assert driven == [PID_B]  # B's breach is still acted on
    assert _job_rows(session_factory, "fund_drift_monitor")[0].status == "completed"


# Each pulse commits to a file-backed SQLite database, so on a loaded machine the pulses
# can outlast a fixed sleep. The tests wait for them instead, with a cap so that a dead
# pulse thread fails the test instead of hanging it.
_PULSE_WAIT_CAP_S = 10.0


def test_heartbeat_thread_pulses_repeatedly(session_factory, monkeypatch):
    """Test ``fund.scheduler._heartbeat``: after its immediate pulse the thread pulses
    again while the block is still running."""
    with session_factory() as session:
        repo = FundJobRepository(session)
        job_id = repo.claim_or_create("fund_rebalance_sweep")
        repo.mark_running(job_id)

    calls: list[uuid.UUID] = []
    pulsed_again = threading.Event()
    original = FundJobRepository.update_heartbeat

    def _counting(self, jid):
        calls.append(jid)
        if len(calls) > 1:
            pulsed_again.set()
        return original(self, jid)

    monkeypatch.setattr(FundJobRepository, "update_heartbeat", _counting)

    with _heartbeat(job_id, cadence=0.02, session_factory=session_factory):
        reached = pulsed_again.wait(timeout=_PULSE_WAIT_CAP_S)

    assert reached


# Five pulses mean three ran after the failing second one.
_WANTED_PULSES = 5


def test_heartbeat_keeps_pulsing_after_a_failed_pulse(session_factory, monkeypatch):
    """Test ``fund.scheduler._heartbeat``: a pulse that raises does not stop the
    thread, which goes on renewing the lease."""
    with session_factory() as session:
        repo = FundJobRepository(session)
        job_id = repo.claim_or_create("fund_rebalance_sweep")
        repo.mark_running(job_id)

    calls: list[uuid.UUID] = []
    enough_pulses = threading.Event()
    original = FundJobRepository.update_heartbeat

    def _flaky(self, jid):
        calls.append(jid)
        if len(calls) >= _WANTED_PULSES:
            enough_pulses.set()
        if len(calls) == 2:
            raise RuntimeError("connection reset")  # one transient DB blip
        return original(self, jid)

    monkeypatch.setattr(FundJobRepository, "update_heartbeat", _flaky)

    # Each pulse commits to a file-backed SQLite database, so on a loaded machine the
    # pulses can outlast a fixed sleep; wait for them instead, with a cap.
    with _heartbeat(job_id, cadence=0.02, session_factory=session_factory):
        reached = enough_pulses.wait(timeout=_PULSE_WAIT_CAP_S)

    # A dead pulse thread would leave the lease unrenewed past the blip and let the
    # reaper fail a step that is still running.
    assert reached
    assert len(calls) >= _WANTED_PULSES


# --- work transaction: per-portfolio commit/rollback ------------------------


def _run_portfolios(factory: SessionFactory) -> set[uuid.UUID]:
    """Portfolio ids that have a *committed* ``agent_runs`` row."""
    with factory() as session:
        return {run.portfolio_id for run in session.query(AgentRun).all()}


def _create_run(session: Session, pid: uuid.UUID) -> None:
    AgentRunRepository(session).create_run(
        portfolio_id=pid, asof=ASOF, seed=1, universe=[], optimizer_config={}
    )


def _fail_flush(session: Session) -> None:
    """Duplicate-PK insert: the flush error leaves the session needing a rollback."""
    existing = session.query(BackgroundJob.id).first()
    assert existing is not None
    session.add(BackgroundJob(id=existing[0], job_type="fund_nav_mark"))
    session.flush()


def test_sweep_rolls_back_a_failed_portfolio_and_keeps_the_others(
    session_factory, monkeypatch
):
    _seed_mandate(session_factory, PID_A, cron=True, drift=False)
    _seed_mandate(session_factory, PID_B, cron=True, drift=False)

    def _drive(pid, asof, *, session, **_kw):
        _create_run(session, pid)
        if pid == PID_A:
            raise RuntimeError("agent exploded after creating its run row")

    monkeypatch.setattr("fund.scheduler._drive_rebalance", _drive)

    ok = run_rebalance_sweep(session_factory=session_factory, asof=ASOF)

    assert ok is True
    # A's half-finished run is discarded, never committed with the slot transition.
    assert _run_portfolios(session_factory) == {PID_B}


def test_sweep_commits_each_portfolio_before_the_slot_is_finalised(
    session_factory, monkeypatch
):
    _seed_mandate(session_factory, PID_A, cron=True, drift=False)
    _seed_mandate(session_factory, PID_B, cron=True, drift=False)

    seen_by_b: list[set[uuid.UUID]] = []

    def _drive(pid, asof, *, session, **_kw):
        if pid == PID_B:
            seen_by_b.append(_run_portfolios(session_factory))
        _create_run(session, pid)

    monkeypatch.setattr("fund.scheduler._drive_rebalance", _drive)

    assert run_rebalance_sweep(session_factory=session_factory, asof=ASOF) is True

    # A's paused run is already visible to CLI/TUI readers while B is still running.
    assert seen_by_b == [{PID_A}]


def test_sweep_survives_a_portfolio_that_poisons_the_session(
    session_factory, monkeypatch
):
    _seed_mandate(session_factory, PID_A, cron=True, drift=False)
    _seed_mandate(session_factory, PID_B, cron=True, drift=False)

    def _drive(pid, asof, *, session, **_kw):
        if pid == PID_A:
            _fail_flush(session)
        _create_run(session, pid)

    monkeypatch.setattr("fund.scheduler._drive_rebalance", _drive)

    ok = run_rebalance_sweep(session_factory=session_factory, asof=ASOF)

    assert ok is True
    assert _job_rows(session_factory, "fund_rebalance_sweep")[0].status == "completed"
    assert _run_portfolios(session_factory) == {PID_B}


def test_aborted_sweep_does_not_commit_partial_work_with_the_failed_mark(
    session_factory, monkeypatch
):
    _seed_mandate(session_factory, PID_A, cron=True, drift=False)

    def _boom(session, runtime, asof):
        _create_run(session, PID_A)
        raise RuntimeError("sweep aborted mid-way")

    monkeypatch.setattr("fund.scheduler._sweep_cron_mandates", _boom)

    ok = run_rebalance_sweep(session_factory=session_factory, asof=ASOF)

    assert ok is False
    assert _job_rows(session_factory, "fund_rebalance_sweep")[0].status == "failed"
    assert _run_portfolios(session_factory) == set()


@pytest.mark.criterion("REQ-FUND-015")
def test_drift_monitor_survives_a_portfolio_that_poisons_the_session(
    session_factory, monkeypatch
):
    _seed_mandate(session_factory, PID_A, cron=False, drift=True, threshold=0.1)
    _seed_mandate(session_factory, PID_B, cron=False, drift=True, threshold=0.1)
    monkeypatch.setattr(observe, "portfolio_state", lambda s, pid: _state(pid, 0.9))
    monkeypatch.setattr(observe, "reprofile_status", _not_due)

    def _drive(pid, asof, *, session, **_kw):
        if pid == PID_A:
            _fail_flush(session)
        _create_run(session, pid)

    monkeypatch.setattr("fund.scheduler._drive_rebalance", _drive)

    ok = run_drift_monitor(session_factory=session_factory, asof=ASOF)

    assert ok is True
    assert _job_rows(session_factory, "fund_drift_monitor")[0].status == "completed"
    assert _run_portfolios(session_factory) == {PID_B}


def _arrange_drift_breach(
    factory: SessionFactory, monkeypatch: pytest.MonkeyPatch, *pids: uuid.UUID
) -> None:
    for pid in pids:
        _seed_mandate(factory, pid, cron=False, drift=True, threshold=0.1)
    monkeypatch.setattr(observe, "portfolio_state", lambda s, pid: _state(pid, 0.9))
    monkeypatch.setattr(observe, "reprofile_status", _not_due)


@pytest.mark.criterion("REQ-FUND-015")
def test_drift_monitor_rolls_back_a_failed_portfolio_and_keeps_the_others(
    session_factory, monkeypatch
):
    _arrange_drift_breach(session_factory, monkeypatch, PID_A, PID_B)

    def _drive(pid, asof, *, session, **_kw):
        _create_run(session, pid)
        if pid == PID_A:
            raise RuntimeError("agent exploded after creating its run row")

    monkeypatch.setattr("fund.scheduler._drive_rebalance", _drive)

    ok = run_drift_monitor(session_factory=session_factory, asof=ASOF)

    assert ok is True
    assert _run_portfolios(session_factory) == {PID_B}


def test_drift_monitor_commits_each_portfolio_before_the_slot_is_finalised(
    session_factory, monkeypatch
):
    _arrange_drift_breach(session_factory, monkeypatch, PID_A, PID_B)

    seen_by_b: list[set[uuid.UUID]] = []

    def _drive(pid, asof, *, session, **_kw):
        if pid == PID_B:
            seen_by_b.append(_run_portfolios(session_factory))
        _create_run(session, pid)

    monkeypatch.setattr("fund.scheduler._drive_rebalance", _drive)

    assert run_drift_monitor(session_factory=session_factory, asof=ASOF) is True

    assert seen_by_b == [{PID_A}]


def test_aborted_drift_monitor_does_not_commit_partial_work_with_the_failed_mark(
    session_factory, monkeypatch
):
    _seed_mandate(session_factory, PID_A, cron=False, drift=True, threshold=0.1)

    def _boom(session, runtime, asof, config):
        _create_run(session, PID_A)
        raise RuntimeError("drift monitor aborted mid-way")

    monkeypatch.setattr("fund.scheduler._monitor_drift_mandates", _boom)

    ok = run_drift_monitor(session_factory=session_factory, asof=ASOF)

    assert ok is False
    assert _job_rows(session_factory, "fund_drift_monitor")[0].status == "failed"
    assert _run_portfolios(session_factory) == set()


def _corrupt_stored_mandate(factory: SessionFactory, pid: uuid.UUID, **fields) -> None:
    """Overwrite stored mandate JSON fields, bypassing the schema (a legacy row)."""
    with factory() as session:
        row = MandateRepository(session).get(pid)
        row.mandate = {**row.mandate, **fields}
        session.commit()


def test_sweep_skips_an_unreadable_mandate_and_drives_the_rest(
    session_factory, monkeypatch
):
    _seed_mandate(session_factory, PID_A, cron=True, drift=False)
    _seed_mandate(session_factory, PID_B, cron=True, drift=False)
    _corrupt_stored_mandate(session_factory, PID_A, capital="-1")  # cannot be repaired

    driven: list[uuid.UUID] = []
    monkeypatch.setattr(
        "fund.scheduler._drive_rebalance",
        lambda pid, asof, **_kw: driven.append(pid),
    )

    ok = run_rebalance_sweep(session_factory=session_factory, asof=ASOF)

    assert ok is True  # one unreadable row never aborts the sweep
    assert driven == [PID_B]
    assert _job_rows(session_factory, "fund_rebalance_sweep")[0].status == "completed"


def test_sweep_still_drives_a_legacy_over_bound_threshold(session_factory, monkeypatch):
    _seed_mandate(session_factory, PID_A, cron=True, drift=False)
    _seed_mandate(session_factory, PID_B, cron=True, drift=False)
    _corrupt_stored_mandate(session_factory, PID_A, drift_l1_threshold=5.0)

    driven: list[uuid.UUID] = []
    monkeypatch.setattr(
        "fund.scheduler._drive_rebalance",
        lambda pid, asof, **_kw: driven.append(pid),
    )

    ok = run_rebalance_sweep(session_factory=session_factory, asof=ASOF)

    assert ok is True
    assert driven == [PID_A, PID_B]


def test_drift_monitor_skips_an_unreadable_mandate_and_checks_the_rest(
    session_factory, monkeypatch
):
    _seed_mandate(session_factory, PID_A, cron=False, drift=True, threshold=0.1)
    _seed_mandate(session_factory, PID_B, cron=False, drift=True, threshold=0.1)
    _corrupt_stored_mandate(session_factory, PID_A, capital="-1")  # cannot be repaired

    monkeypatch.setattr(
        observe, "portfolio_state", lambda session, pid: _state(pid, 0.5)
    )
    monkeypatch.setattr(observe, "reprofile_status", _not_due)
    driven: list[uuid.UUID] = []
    monkeypatch.setattr(
        "fund.scheduler._drive_rebalance",
        lambda pid, asof, **_kw: driven.append(pid),
    )

    ok = run_drift_monitor(session_factory=session_factory, asof=ASOF)

    assert ok is True
    assert driven == [PID_B]  # A unreadable (skipped); B breached → enqueued
