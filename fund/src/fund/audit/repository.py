"""``AgentRunRepository`` — fund-side behavior over the audit models.

The ``agent_runs`` / ``agent_decisions`` *models* live in ``portopt_db`` (shared
schema, Alembic-owned); their *behavior* lives here, mirroring the
``background_jobs`` model/repo split. Sits on ``portopt_db.repository``'s
``RepositoryBase`` and opens no session of its own — the caller injects a sync
session (D1). No ``commit``: the caller owns the transaction boundary.
"""

from __future__ import annotations

import hashlib
import json
import logging
import threading
import uuid
from collections.abc import Iterable, Iterator, Mapping, Sequence
from datetime import UTC, date, datetime, timedelta
from typing import Any, TypeVar, cast

from portopt_db.models import AgentDecision, AgentRun
from portopt_db.repository import RepositoryBase
from sqlalchemy import Select, func, select, update
from sqlalchemy.engine import CursorResult
from sqlalchemy.orm import Session

from fund.audit.orders_repository import weights_hash

logger = logging.getLogger(__name__)

_T = TypeVar("_T")

# Rows fetched per round trip when a caller streams a history and usually stops
# after the first few.
_STREAM_BATCH = 20

# Statuses at a live HITL gate: the only runs a user decision may resolve. A
# "pending" row is a run still being driven (or one that crashed before the gate), so
# it is deliberately absent.
RESUMABLE_RUN_STATUSES: tuple[str, ...] = ("paused", "responded")

# Statuses a run may still be finalised from; every other status is terminal.
_OPEN_RUN_STATUSES: tuple[str, ...] = ("pending", *RESUMABLE_RUN_STATUSES)

_ALLOCATOR = "allocator"
_COMPUTE_CANDIDATES_STEP = "compute_candidates"
_OPTIMIZE_STEP = "optimize_portfolio"
# The ``hitl_decision`` kinds a human writes on an allocator ``optimize_portfolio``
# row: a candidate chosen from the set, or weights the user typed. The bound
# optimizer's own rows carry no ``hitl_decision``.
SELECT_CANDIDATE_DECISION = "select_candidate"
EDIT_DECISION = "edit"
_ADVISER_CHOICES = frozenset({SELECT_CANDIDATE_DECISION, EDIT_DECISION})


def _canonical_payload(payload: Mapping[str, Any]) -> tuple[str, str]:
    """``(json, sha256)`` of ``payload`` with sorted keys, the audited text form."""
    text = json.dumps(payload, sort_keys=True, default=str)
    return text, hashlib.sha256(text.encode("utf-8")).hexdigest()


def _stored_candidate_set(row: AgentDecision) -> dict[str, Any] | None:
    """``row``'s stored candidate set as a JSON object, or ``None`` with a warning.

    A corrupt audit row must not read silently as a run that never computed a set,
    so what was wrong with it is logged before the reader treats it as missing.
    """
    try:
        payload = json.loads(row.llm_response or "")
    except (ValueError, TypeError) as exc:
        problem = type(exc).__name__
    else:
        if isinstance(payload, dict):
            return payload
        problem = f"not a JSON object but a {type(payload).__name__}"
    logger.warning(
        "run %s: candidate set at decision %d is unreadable (%s)",
        row.run_id,
        row.decision_index,
        problem,
    )
    return None


def _newest(decisions: Sequence[AgentDecision], step: str) -> AgentDecision | None:
    matching = [
        decision
        for decision in decisions
        if decision.agent == _ALLOCATOR and decision.step == step
    ]
    return max(matching, key=lambda decision: decision.decision_index, default=None)


def current_adviser_choice(
    decisions: Sequence[AgentDecision],
) -> AgentDecision | None:
    """The user's choice still in force among one run's ``decisions``, if any.

    The newest allocator ``optimize_portfolio`` row counts only when a human made it
    (a candidate selection or an edit) and no candidate set was computed after it: a
    newer set supersedes every earlier choice, and a newer optimizer proposal is not
    a choice at all.

    Args:
        decisions: The run's decision rows, in any order.

    Returns:
        That row, or ``None`` when no user choice is in force.
    """
    proposal = _newest(decisions, _OPTIMIZE_STEP)
    if proposal is None:
        return None
    newest_set = _newest(decisions, _COMPUTE_CANDIDATES_STEP)
    if newest_set is not None and newest_set.decision_index > proposal.decision_index:
        return None
    kind = (proposal.hitl_decision or {}).get("decision")
    return proposal if kind in _ADVISER_CHOICES else None


def run_age(run: AgentRun, *, now: datetime | None = None) -> timedelta:
    """How long ago ``run`` opened.

    ``started_at`` is stored in UTC; SQLite returns it without a zone, so a naive
    value is read as UTC rather than compared against an aware ``now``.
    """
    started = run.started_at
    if started.tzinfo is None:
        started = started.replace(tzinfo=UTC)
    return (now or datetime.now(UTC)) - started


class RunNotOpenError(ValueError):
    """A run was finalised while it was no longer pending or at a live gate.

    Another resolver (a reject, a freeze, a completed approve) got there first. A
    ``ValueError`` so the shells treat it like the resume guard's own refusals.
    """


_APPEND_LOCK_KEY = "fund.audit.append_decision_lock"
_APPEND_LOCK_GUARD = threading.Lock()


def _append_lock(session: Session) -> threading.RLock:
    """Return the lock that serialises decision appends on ``session``.

    The lock lives in ``session.info`` so every repository instance wrapping the
    same session shares it, however many ``AgentRunRepository`` objects the bound
    tools construct.
    """
    with _APPEND_LOCK_GUARD:
        lock = session.info.get(_APPEND_LOCK_KEY)
        if lock is None:
            lock = session.info[_APPEND_LOCK_KEY] = threading.RLock()
        return lock


class AgentRunRepository(RepositoryBase):
    """Create/append/read the allocator audit trail on an injected sync session."""

    def create_run(
        self,
        *,
        portfolio_id: uuid.UUID | None,
        asof: date,
        seed: int | None,
        universe: Sequence[str],
        optimizer_config: dict[str, Any],
        status: str = "pending",
    ) -> AgentRun:
        """Insert a pending run and return the flushed row (id/defaults populated)."""
        run = AgentRun(
            portfolio_id=portfolio_id,
            asof=asof,
            seed=seed,
            universe=list(universe),
            optimizer_config=optimizer_config,
            status=status,
        )
        self.session.add(run)
        self.session.flush()
        self.session.refresh(run)
        return run

    def append_decision(
        self,
        run_id: uuid.UUID,
        *,
        agent: str,
        step: str,
        constraint_set: dict[str, Any] | None = None,
        views: dict[str, Any] | None = None,
        llm_prompt: str | None = None,
        llm_response: str | None = None,
        llm_response_hash: str | None = None,
        hitl_decision: dict[str, Any] | None = None,
    ) -> AgentDecision:
        """Append a decision with the next 0-based ``decision_index`` for the run.

        The index is derived from a ``count()`` of existing decisions, so reading
        it and inserting the row run under a per-session lock: the tool calls of
        one assistant message execute on a thread pool that shares the run's
        session, and two unserialised appenders would pick the same index and
        poison the session on the unique-constraint failure. A writer in another
        process still collides on ``uq_agent_decision_run_index``, which is the
        backstop (IntegrityError, not a duplicated index). The caller owns the
        transaction boundary and rolls back a failed session.
        """
        with _append_lock(self.session):
            next_index = self.session.execute(
                select(func.count()).where(AgentDecision.run_id == run_id)
            ).scalar_one()
            decision = AgentDecision(
                run_id=run_id,
                decision_index=next_index,
                agent=agent,
                step=step,
                constraint_set=constraint_set,
                views=views,
                llm_prompt=llm_prompt,
                llm_response=llm_response,
                llm_response_hash=llm_response_hash,
                hitl_decision=hitl_decision,
            )
            self.session.add(decision)
            self.session.flush()
            self.session.refresh(decision)
            return decision

    def finalize_run(
        self,
        run_id: uuid.UUID,
        *,
        weights: dict[str, float],
        status: str = "completed",
        finished_at: datetime | None = None,
        error: str | None = None,
    ) -> AgentRun | None:
        """Stamp the run's output weights + terminal status; ``None`` if not found.

        ``error`` records why a run ended ``"failed"``; successful finalisations leave
        it unset. A terminal status is final: the write is a compare-and-set on the
        stored status, not on the session's loaded copy, so a resolver that lost a race
        (an approve overtaken by a reject or a freeze, or the reverse) cannot overwrite
        the winner's outcome. Re-stamping the *same* outcome is an idempotent replay:
        it succeeds and leaves the first finalisation's weights and timestamp alone.

        Raises:
            RunNotOpenError: The run was already finalised with a different outcome.
        """
        run = self.get_run(run_id)
        if run is None:
            return None
        values: dict[str, Any] = {
            "weights": weights,
            "status": status,
            "finished_at": finished_at or datetime.now(UTC),
        }
        if error is not None:
            values["error"] = error
        # Autoflush is off in the shells' sessions; flush so the UPDATE sees the row.
        self.session.flush()
        result = self.session.execute(
            update(AgentRun)
            .where(AgentRun.id == run_id, AgentRun.status.in_(_OPEN_RUN_STATUSES))
            .values(**values)
            .execution_options(synchronize_session=False)
        )
        self.session.refresh(run)
        # A replay of the outcome the run already holds changes nothing: the first
        # finalisation's weights and timestamp stand.
        if cast("CursorResult[Any]", result).rowcount != 1 and run.status != status:
            raise RunNotOpenError(
                f"agent_run {run_id} is {run.status!r}, already finalised; cannot "
                f"finalise it {status!r}"
            )
        return run

    def claim_for_resume(self, run_id: uuid.UUID) -> bool:
        """Take the run for one user decision; ``False`` if it left its live gate.

        The compare-and-set a resolver must win before it drives the run's graph
        thread: a conditional UPDATE on the stored status, so a resolver that read
        ``"paused"`` before a concurrent approve, reject or freeze finalised the run
        matches no row and backs off. On PostgreSQL the UPDATE also holds the row's
        lock until the caller's transaction ends, so a concurrent resolver blocks and
        then re-evaluates against the committed status instead of resuming the same
        thread alongside this one. Changes nothing else.
        """
        # Autoflush is off in the shells' sessions; flush so the UPDATE sees the row.
        self.session.flush()
        result = self.session.execute(
            update(AgentRun)
            .where(AgentRun.id == run_id, AgentRun.status.in_(RESUMABLE_RUN_STATUSES))
            .values(status=AgentRun.status)
            .execution_options(synchronize_session=False)
        )
        return bool(cast("CursorResult[Any]", result).rowcount == 1)

    def reject_gate(
        self, run_id: uuid.UUID, *, via: str | None = None
    ) -> AgentRun | None:
        """Finalise a run rejected at its HITL gate, recording the decision behind it.

        Appends the gate's reject decision (the profiler's ``save_profile`` or the PM's
        ``place_orders``, by the run's recorded step) and finalises the run
        ``rejected`` with no weights. ``via`` names what rejected it when it was not
        the user's own reject (e.g. ``"freeze"``), so the trail can tell the two
        apart. The caller guards the run's state; ``None`` if the run is absent.
        """
        run = self.get_run(run_id)
        if run is None:
            return None
        if (run.optimizer_config or {}).get("step") == "profiler":
            agent, step = "profiler", "save_profile"
        else:
            agent, step = "orchestrator", "place_orders"
        decision: dict[str, Any] = {"decision": "reject"}
        if via is not None:
            decision["via"] = via
        # Finalised first: the compare-and-set refuses a run another resolver already
        # settled, and the decision row must not be left behind for a reject that lost.
        finalized = self.finalize_run(run_id, weights={}, status="rejected")
        self.append_decision(run_id, agent=agent, step=step, hitl_decision=decision)
        return finalized

    def latest_optimizer_weights(self, run_id: uuid.UUID) -> dict[str, float]:
        """The single authoritative read of a run's optimizer weights.

        Returns the allocator's latest audited ``optimize_portfolio`` weights (the
        skfolio output logged inside the bound tool). Both the paper ticket and the
        finalised ``agent_runs.weights`` derive from THESE, never from what the
        PM/LLM passed — keeping ``optimize_portfolio`` the single source of weights.
        Returns ``{}`` when the allocator never produced a proposal (or the payload
        is missing/unparseable).
        """
        stmt = (
            select(AgentDecision)
            .where(
                AgentDecision.run_id == run_id,
                AgentDecision.agent == "allocator",
                AgentDecision.step == "optimize_portfolio",
            )
            .order_by(AgentDecision.decision_index.desc())
        )
        row = self.session.execute(stmt).scalars().first()
        return self.decode_weights(row)

    @staticmethod
    def decode_weights(decision: AgentDecision | None) -> dict[str, float]:
        """Decode one allocator decision's logged optimizer weights, or ``{}``.

        Parses the ``{"weights": {ticker: float}}`` payload the bound
        ``optimize_portfolio`` tool logs in ``llm_response`` (the skfolio output, never
        PM/LLM-passed). The per-step drill-down reads a specific selected proposal with
        this; :meth:`latest_optimizer_weights` reads the run's newest. Returns ``{}``
        when ``decision`` is ``None``, carries no response, or the payload is
        missing/unparseable.
        """
        if decision is None or not decision.llm_response:
            return {}
        try:
            payload = json.loads(decision.llm_response)
        except (ValueError, TypeError):
            return {}
        weights = payload.get("weights") or {}
        return {str(k): float(v) for k, v in weights.items()}

    def append_candidate_set(
        self,
        run_id: uuid.UUID,
        *,
        constraint_set: dict[str, Any] | None,
        payload: Mapping[str, Any],
    ) -> AgentDecision:
        """Record one candidate computation as the allocator's decision.

        Args:
            run_id: The run the set belongs to.
            constraint_set: The client's mapped profile the set was computed under,
                ``None`` when the run had none.
            payload: The candidate set as JSON-safe data. It is stored with sorted
                keys, so the row's hash equals the set's own digest.

        Returns:
            The appended ``agent="allocator"`` / ``step="compute_candidates"`` row.
        """
        text, digest = _canonical_payload(payload)
        return self.append_decision(
            run_id,
            agent=_ALLOCATOR,
            step=_COMPUTE_CANDIDATES_STEP,
            constraint_set=constraint_set,
            llm_response=text,
            llm_response_hash=digest,
        )

    def latest_candidate_set(
        self, run_id: uuid.UUID
    ) -> tuple[int, dict[str, Any]] | None:
        """The run's newest candidate set, as stored.

        Returns:
            ``(decision_index, payload)`` of the newest ``compute_candidates`` row, or
            ``None`` when the run has none or its payload is not a JSON object (that
            case is logged as a warning naming the run and the decision index).
        """
        row = self._latest_candidate_row(run_id)
        if row is None or not row.llm_response:
            return None
        payload = _stored_candidate_set(row)
        return None if payload is None else (row.decision_index, payload)

    def latest_candidate_constraints(self, run_id: uuid.UUID) -> dict[str, Any] | None:
        """The constraint set the run's newest candidate set was computed under.

        Returns:
            What is stored on the row :meth:`latest_candidate_set` reads, or
            ``None`` when the run has no candidate set or that row records none.
        """
        row = self._latest_candidate_row(run_id)
        return None if row is None else row.constraint_set

    def _latest_candidate_row(self, run_id: uuid.UUID) -> AgentDecision | None:
        stmt = (
            select(AgentDecision)
            .where(
                AgentDecision.run_id == run_id,
                AgentDecision.agent == _ALLOCATOR,
                AgentDecision.step == _COMPUTE_CANDIDATES_STEP,
            )
            .order_by(AgentDecision.decision_index.desc())
        )
        return self.session.execute(stmt).scalars().first()

    def append_candidate_selection(
        self,
        run_id: uuid.UUID,
        *,
        candidate_id: str,
        candidate_set_hash: str,
        weights: dict[str, float],
        metrics: Mapping[str, Any],
        settings: Mapping[str, Any],
    ) -> AgentDecision:
        """Record the user's choice of one candidate as the run's proposal.

        Written as the allocator ``optimize_portfolio`` row the edit path also
        writes, so every reader of a run's proposal (its weights, metrics and
        optimizer config) reads the chosen candidate.

        Args:
            run_id: The run the choice belongs to.
            candidate_id: The chosen candidate's id.
            candidate_set_hash: The digest of the set it was chosen from.
            weights: The chosen candidate's weights.
            metrics: Its neutral measures.
            settings: Its effective optimizer configuration.

        Returns:
            The appended row, its ``hitl_decision`` a ``select_candidate`` naming the
            id and the set.
        """
        payload = {
            "weights": weights,
            "metrics": dict(metrics),
            "optimizer_config": dict(settings),
            "candidate_id": candidate_id,
            "candidate_set_hash": candidate_set_hash,
        }
        text, digest = _canonical_payload(payload)
        return self.append_decision(
            run_id,
            agent=_ALLOCATOR,
            step=_OPTIMIZE_STEP,
            llm_response=text,
            llm_response_hash=digest,
            hitl_decision={
                "decision": SELECT_CANDIDATE_DECISION,
                "candidate_id": candidate_id,
                "candidate_set_hash": candidate_set_hash,
            },
        )

    def adviser_choice_in_force(self, run_id: uuid.UUID) -> AgentDecision | None:
        """The row of the user's choice still in force for the run, read fresh.

        See :func:`current_adviser_choice`. Queried rather than read from a loaded
        run's ``decisions``, which do not see a row appended in the same session
        since they loaded.

        Returns:
            The choice row (its ``hitl_decision`` says whether a candidate was
            selected or weights were edited), or ``None`` when no choice is in force.
        """
        stmt = select(AgentDecision).where(
            AgentDecision.run_id == run_id,
            AgentDecision.agent == _ALLOCATOR,
            AgentDecision.step.in_((_OPTIMIZE_STEP, _COMPUTE_CANDIDATES_STEP)),
        )
        return current_adviser_choice(list(self.session.execute(stmt).scalars()))

    def latest_selected_weights(self, run_id: uuid.UUID) -> dict[str, float]:
        """The weights of the user's choice still in force for the run.

        See :func:`current_adviser_choice`: a candidate selection or an edit counts
        only while no newer candidate set exists, and never an optimizer proposal.

        Returns:
            Ticker to weight, or ``{}`` when no user choice is in force.
        """
        return self.decode_weights(self.adviser_choice_in_force(run_id))

    @staticmethod
    def weights_digest(weights: dict[str, float]) -> str:
        """sha256 of the canonical weights JSON, order-free.

        The same canonical form as a paper ticket's ``weights_hash`` (shared through
        :func:`fund.audit.orders_repository.weights_hash`), so a risk verdict and the
        ticket it cleared cross-reference.
        """
        return weights_hash(weights)

    def append_risk_verdict(
        self,
        run_id: uuid.UUID,
        *,
        weights: dict[str, float],
        passed: bool,
        violations: Sequence[dict[str, Any]],
        not_enforced: Sequence[str] = (),
        source: str = "risk_check",
    ) -> AgentDecision:
        """Record the risk gate's verdict on ``weights`` as an audited decision.

        Args:
            run_id: The run the verdict belongs to.
            weights: The vector the gate evaluated; only its digest is stored, so the
                verdict is bound to exactly these weights.
            passed: Whether the gate passed them.
            violations: The structured breach records (empty when ``passed``).
            not_enforced: Saved risk limits the gate cannot enforce yet, so a pass
                is not read as every limit holding.
            source: What produced the verdict (``"risk_check"`` for the bound tool,
                ``"adviser_edit"`` for a user's weight edit).

        Returns:
            The appended ``agent="risk"`` / ``step="risk_check"`` decision.
        """
        payload = json.dumps(
            {
                "passed": passed,
                "violations": list(violations),
                "not_enforced": list(not_enforced),
                "weights_hash": self.weights_digest(weights),
                "source": source,
            },
            sort_keys=True,
            default=str,
        )
        return self.append_decision(
            run_id,
            agent="risk",
            step="risk_check",
            llm_response=payload,
            llm_response_hash=hashlib.sha256(payload.encode("utf-8")).hexdigest(),
        )

    def risk_gate(self, run_id: uuid.UUID, weights: dict[str, float]) -> dict[str, Any]:
        """The run's newest risk verdict, read against exactly ``weights``.

        Args:
            run_id: The run whose verdicts to read.
            weights: The vector the verdict must have judged to count.

        Returns:
            ``{"status", "violations", "not_enforced", "source"}`` where ``status`` is
            ``"passed"`` (the newest verdict passed these weights), ``"failed"`` (it
            judged these weights and found breaches), ``"stale"`` (it judged a
            different vector, so a superseded proposal) or ``"not_run"`` (no usable
            verdict). Anything but ``"passed"`` is a closed gate.
        """
        stmt = (
            select(AgentDecision)
            .where(
                AgentDecision.run_id == run_id,
                AgentDecision.agent == "risk",
                AgentDecision.step == "risk_check",
            )
            .order_by(AgentDecision.decision_index.desc())
        )
        row = self.session.execute(stmt).scalars().first()
        not_run: dict[str, Any] = {
            "status": "not_run",
            "violations": [],
            "not_enforced": [],
            "source": None,
        }
        if row is None or not row.llm_response:
            return not_run
        try:
            verdict = json.loads(row.llm_response)
        except (ValueError, TypeError):
            return not_run
        if not isinstance(verdict, dict):
            return not_run
        if verdict.get("weights_hash") != self.weights_digest(weights):
            status = "stale"
        elif verdict.get("passed") is True:
            status = "passed"
        else:
            status = "failed"
        return {
            "status": status,
            "violations": list(verdict.get("violations") or []),
            "not_enforced": list(verdict.get("not_enforced") or []),
            "source": verdict.get("source"),
        }

    def risk_passed(self, run_id: uuid.UUID, weights: dict[str, float]) -> bool:
        """Whether the run's newest risk verdict passed exactly ``weights``.

        Fails closed: no verdict, an unparseable one, a failed one, or one computed
        on a different vector (a superseded proposal) all return ``False``.
        """
        return self.risk_gate(run_id, weights)["status"] == "passed"

    def latest_profiler_answers(self, run_id: uuid.UUID) -> str | None:
        """The typed ``MiFIDAnswers`` JSON the profiler logged at ``normalize_answers``.

        The single authoritative read of a profiler run's interpreted answers — the
        cross-process :func:`~fund.agents.profiler.resume_profiler` recovers them
        from here. The MiFID→knob mapping is a *pure* function of these answers, so
        the ``ConstraintSet`` need not be persisted before the HITL gate: it is
        re-derived on resume. Returns ``None`` when the step never ran or its payload
        is missing/empty (a caller treats that as an unresumable run).
        """
        stmt = (
            select(AgentDecision)
            .where(
                AgentDecision.run_id == run_id,
                AgentDecision.agent == "profiler",
                AgentDecision.step == "normalize_answers",
            )
            .order_by(AgentDecision.decision_index.desc())
        )
        row = self.session.execute(stmt).scalars().first()
        if row is None or not row.llm_response:
            return None
        return row.llm_response

    def set_thread_id(self, run_id: uuid.UUID, thread_id: str) -> AgentRun | None:
        """Stamp the run's LangGraph checkpointer thread id; ``None`` if not found.

        Defaults to ``str(run_id)`` at run start so the resume path can rebuild
        the PM agent against the same thread.
        """
        run = self.get_run(run_id)
        if run is None:
            return None
        run.thread_id = thread_id
        self.session.flush()
        self.session.refresh(run)
        return run

    def set_universe(
        self, run_id: uuid.UUID, universe: Sequence[str]
    ) -> AgentRun | None:
        """Record the tickers the allocator optimised over; ``None`` if not found.

        A run is opened with an empty universe because the allocator picks its
        candidates at runtime. Each successful optimisation replaces it, so the stored
        universe is always the one behind the run's latest audited weights. Pass the
        tickers the optimiser actually fitted, not the ones requested: a requested
        ticker it dropped for lack of prices was not allocated and does not belong here.
        """
        run = self.get_run(run_id)
        if run is None:
            return None
        run.universe = list(universe)
        self.session.flush()
        self.session.refresh(run)
        return run

    def mark_paused(self, run_id: uuid.UUID) -> AgentRun | None:
        """Flip the run to ``"paused"`` at a HITL gate; ``None`` if not found.

        A run already finalised (a concurrent reject or freeze) keeps its outcome and
        is never resurrected to a live gate.
        """
        return self._set_live_status(run_id, "paused")

    def mark_responded(self, run_id: uuid.UUID) -> AgentRun | None:
        """Flip the run to ``"responded"`` after a barge-in re-gate; ``None`` if absent.

        Mirrors :meth:`mark_paused`. A ``respond`` decision threads the user's
        directive back to the PM, which may re-gate (call ``place_orders`` again): the
        run then stays alive as ``"responded"`` — distinct from ``"paused"`` so an
        observer tells a plain pause from a barged-in re-gate — and remains in
        :meth:`list_paused_runs`, still awaiting approval. A run that is no longer at a
        live gate (finalised by a concurrent reject or freeze) keeps its outcome.
        """
        return self._set_live_status(run_id, "responded")

    def _set_live_status(self, run_id: uuid.UUID, status: str) -> AgentRun | None:
        """Move a run to a live-gate ``status`` unless it has already been finalised.

        A compare-and-set on the stored status, not on the loaded copy: the caller read
        the run before a long agent turn, so a freeze or reject that committed
        ``rejected`` meanwhile must stay final instead of being flipped back to a live
        gate (last-writer-wins would re-open a halted run).
        """
        run = self.get_run(run_id)
        if run is None:
            return None
        self.session.flush()
        self.session.execute(
            update(AgentRun)
            .where(
                AgentRun.id == run_id,
                AgentRun.status.in_(_OPEN_RUN_STATUSES),
            )
            .values(status=status)
            .execution_options(synchronize_session=False)
        )
        self.session.refresh(run)
        return run

    def list_paused_runs(self, portfolio_id: uuid.UUID | None = None) -> list[AgentRun]:
        """Runs awaiting a human decision, newest first.

        Returns rows at a live HITL gate — ``status`` in ``("paused", "responded")`` —
        so a barged-in run that re-gated stays visible and approvable alongside a plain
        pause. Optionally scoped to one ``portfolio_id``. This is the pending-HITL query
        the observers and the resume driver read.
        """
        stmt = select(AgentRun).where(AgentRun.status.in_(RESUMABLE_RUN_STATUSES))
        if portfolio_id is not None:
            stmt = stmt.where(AgentRun.portfolio_id == portfolio_id)
        stmt = stmt.order_by(AgentRun.created_at.desc())
        return list(self.session.execute(stmt).scalars().all())

    def newer_completed_rebalance_run(self, run: AgentRun) -> AgentRun | None:
        """The newest completed rebalance run of ``run``'s portfolio that began later.

        "Newer" is ``started_at`` order, so a round opened later on fresher data wins
        over one that merely finished later. Profiler runs are skipped: completing a
        risk profile sets no holdings. A run with no portfolio has nothing to compare
        against. A tie on ``started_at`` is not "newer".

        Returns:
            The most recently started such run, or ``None`` when ``run`` is current.
        """
        if run.portfolio_id is None:
            return None
        stmt = (
            select(AgentRun)
            .where(
                AgentRun.portfolio_id == run.portfolio_id,
                AgentRun.status == "completed",
                AgentRun.started_at > run.started_at,
            )
            .order_by(AgentRun.started_at.desc())
        )
        for candidate in self.session.execute(stmt).scalars():
            if (candidate.optimizer_config or {}).get("step") != "profiler":
                return candidate
        return None

    def get_run(self, run_id: uuid.UUID) -> AgentRun | None:
        """Return the run by id, or ``None``."""
        return self.session.get(AgentRun, run_id)

    def insert_run_if_absent(
        self, run: Mapping[str, Any], decisions: Iterable[Mapping[str, Any]]
    ) -> None:
        """Insert a run and its decisions from column snapshots unless the run exists.

        Re-creates a run whose own transaction was rolled back, from the
        ``to_dict()`` snapshots of its rows. A run already on record is left as it is
        and none of ``decisions`` is added. The run row is flushed and the decisions
        are only added to the session; nothing is committed, the caller owns the
        transaction.

        Args:
            run: Column values of the ``agent_runs`` row, ``id`` included.
            decisions: Column values of each of its ``agent_decisions`` rows.
        """
        if self.session.get(AgentRun, run["id"]) is not None:
            return
        self.session.add(AgentRun(**run))
        self.session.flush()
        self.session.add_all(AgentDecision(**row) for row in decisions)

    def list_runs_for_portfolio(
        self,
        portfolio_id: uuid.UUID,
        *,
        since: date | None = None,
        limit: int | None = None,
    ) -> list[AgentRun]:
        """Runs for a portfolio, newest first.

        Args:
            portfolio_id: Owning portfolio.
            since: Keep only runs whose ``asof`` is on or after this date.
            limit: Maximum rows to return; ``None`` returns the full history.

        Returns:
            The matching runs, ordered by ``created_at`` descending. Decisions are
            not loaded; read them per run when a caller needs them.
        """
        stmt = select(AgentRun).where(AgentRun.portfolio_id == portfolio_id)
        if since is not None:
            stmt = stmt.where(AgentRun.asof >= since)
        stmt = stmt.order_by(AgentRun.created_at.desc())
        if limit is not None:
            stmt = stmt.limit(limit)
        return list(self.session.execute(stmt).scalars().all())

    def iter_runs_for_portfolio(
        self, portfolio_id: uuid.UUID, *, status: str | None = None
    ) -> Iterator[AgentRun]:
        """Stream a portfolio's runs newest first so a caller can stop early.

        Args:
            portfolio_id: Owning portfolio.
            status: Keep only runs in this status (e.g. ``"completed"``).

        Yields:
            Runs ordered by ``created_at`` descending, fetched in batches. Closing
            the iterator early releases the cursor without reading the tail.
        """
        stmt = select(AgentRun).where(AgentRun.portfolio_id == portfolio_id)
        if status is not None:
            stmt = stmt.where(AgentRun.status == status)
        yield from self._stream(stmt.order_by(AgentRun.created_at.desc()))

    def iter_optimizer_decisions(
        self,
        portfolio_id: uuid.UUID,
        *,
        run_statuses: Sequence[str] | None = None,
    ) -> Iterator[AgentDecision]:
        """Stream the allocator ``optimize_portfolio`` decisions, newest first.

        Spans every run of the portfolio in one query, so the observers can find the
        latest proposal without a per-run lookup.

        Args:
            portfolio_id: Owning portfolio.
            run_statuses: Keep only decisions of runs in one of these statuses (e.g.
                the live HITL gate pair); ``None`` keeps every run's.

        Yields:
            Decisions ordered newest run first, then ``decision_index`` descending
            within a run, fetched in batches.
        """
        stmt = (
            select(AgentDecision)
            .join(AgentRun, AgentDecision.run_id == AgentRun.id)
            .where(
                AgentRun.portfolio_id == portfolio_id,
                AgentDecision.agent == "allocator",
                AgentDecision.step == "optimize_portfolio",
            )
            .order_by(AgentRun.created_at.desc(), AgentDecision.decision_index.desc())
        )
        if run_statuses is not None:
            stmt = stmt.where(AgentRun.status.in_(run_statuses))
        yield from self._stream(stmt)

    def _stream(self, stmt: Select[_T]) -> Iterator[_T]:
        result = self.session.execute(stmt.execution_options(yield_per=_STREAM_BATCH))
        try:
            yield from result.scalars()
        finally:
            result.close()

    def list_portfolio_ids(self) -> list[uuid.UUID]:
        """Distinct non-null portfolio ids that have at least one run.

        ``AgentRun.portfolio_id`` is nullable — a fund-wide/backtest run carries
        no portfolio — so those rows are excluded. Order is unspecified; the
        caller (``observe.list_portfolios``) dedups across sources and sorts.
        """
        stmt = (
            select(AgentRun.portfolio_id)
            .where(AgentRun.portfolio_id.is_not(None))
            .distinct()
        )
        # is_not(None) drops NULLs in SQL; re-narrow the Optional for the checker.
        return [pid for pid in self.session.execute(stmt).scalars() if pid is not None]

    def list_decisions(
        self,
        *,
        portfolio_id: uuid.UUID | None = None,
        step: str | None = None,
        start: datetime | None = None,
        end: datetime | None = None,
        limit: int | None = 200,
    ) -> list[tuple[AgentDecision, uuid.UUID | None]]:
        """Agent decisions joined to their run's portfolio, newest first.

        The cross-portfolio read the Audit view unions with ``human_audit_log``: each
        row carries the owning ``portfolio_id`` (from the joined run, nullable for a
        fund-wide run). Every filter is optional and ANDs with the rest.

        Args:
            portfolio_id: Keep only decisions whose run targets this portfolio.
            step: Keep only decisions at this step (the decision "type").
            start: Lower ``created_at`` bound (inclusive).
            end: Upper ``created_at`` bound (inclusive).
            limit: Maximum rows to return; ``None`` for no cap.

        Returns:
            ``(decision, portfolio_id)`` pairs ordered by ``created_at`` descending,
            ties broken per run by ``decision_index`` descending.
        """
        stmt = select(AgentDecision, AgentRun.portfolio_id).join(
            AgentRun, AgentDecision.run_id == AgentRun.id
        )
        if portfolio_id is not None:
            stmt = stmt.where(AgentRun.portfolio_id == portfolio_id)
        if step is not None:
            stmt = stmt.where(AgentDecision.step == step)
        if start is not None:
            stmt = stmt.where(AgentDecision.created_at >= start)
        if end is not None:
            stmt = stmt.where(AgentDecision.created_at <= end)
        # Rows stamped inside one transaction before per-statement clocks (and
        # any same-microsecond pair) tie on created_at; keep a run's steps
        # grouped and newest-first rather than leaving the tie to the planner.
        stmt = stmt.order_by(
            AgentDecision.created_at.desc(),
            AgentDecision.run_id,
            AgentDecision.decision_index.desc(),
        ).limit(limit)
        return [(dec, pid) for dec, pid in self.session.execute(stmt).all()]


__all__ = [
    "EDIT_DECISION",
    "RESUMABLE_RUN_STATUSES",
    "SELECT_CANDIDATE_DECISION",
    "AgentRunRepository",
    "RunNotOpenError",
    "current_adviser_choice",
    "run_age",
]
