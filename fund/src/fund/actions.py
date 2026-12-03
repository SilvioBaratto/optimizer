"""``fund.actions`` — the single confirm→apply→audit path for every human mutation.

The shell's oversight views (Decisions, Mandate, killswitch, and the Phase-1 drive
flows) never mutate state directly: they funnel every human action through
:func:`apply_action`, which applies the change and appends one immutable
``human_audit_log`` row, so no mutation can bypass the audit trail. The two flags the
Audit view surfaces — ⚑ ``override_flag`` (a guardrail edited past its MiFID band)
and ⚠ ``suitability_flag`` — are stamped here.

This module may drive the agent stack (``resume_run``), but imports it **lazily
inside the action bodies**, mirroring ``fund.observe`` / ``fund.agents.graph``:
``import fund.actions`` itself stays agent-stack-free, and the TUI imports it lazily
inside a ``@work(thread=True)`` worker so ``import fund.tui.app`` keeps its light,
keyless import.

Transaction discipline (D1): :func:`apply_action` opens no session of its own and
never commits — the caller injects a sync session and owns the transaction boundary
(the TUI worker commits once the action lands, exactly like ``resume_run``). The one
exception is a ``profile`` action whose inputs block the profile (a hard breach):
``run_profiler`` then rolls the session back and commits only the blocked run's
trail (see its docstring), so the staged work of that action sequence is discarded.
"""

from __future__ import annotations

import contextlib
import datetime as dt
import json
import logging
import math
import uuid
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from enum import Enum
from functools import partial
from typing import TYPE_CHECKING, Any

from fund.config import FundConfig, settings

logger = logging.getLogger(__name__)

if TYPE_CHECKING:
    from collections.abc import Iterable

    from portopt_db.models import HumanAuditLog
    from sqlalchemy.orm import Session

    from fund.agents.graph_candidates import ApprovalChoice

# Each resume-style action maps to the ``resume_run`` verb it drives the paused run
# with. approve/reject/respond are self-named; killswitch finalises a paused run as a
# reject but is logged distinctly (its own audit action, no paired undo). ``respond``
# is a ``place_orders``-only barge-in that threads the user's ``pm_directive`` back
# to the PM — not a terminal decision: the run re-gates as ``responded`` (still
# awaiting approval) or finalises incomplete. The keys are the kinds ACTION_HANDLERS
# routes to the resume handler.
_RESUME_DECISION = {
    "approve": "approve",
    "reject": "reject",
    "respond": "respond",
    "killswitch": "reject",
}

# Actions that settle in the DB alone, so a caller needs no model, store or
# checkpointer to drive them (the human's emergency stop must not depend on the LLM
# provider being up).
MODEL_FREE_ACTIONS = frozenset({"reject", "killswitch"})

# A run in one of these states is finished; resuming or re-rejecting it would rewrite
# a terminal outcome (mirrors the guard in ``resume_fund``).
_FINAL_STATUSES = ("completed", "rejected", "incomplete", "blocked", "failed")

# Resolution of the weights the shell shows and the user edits (4 decimals).
_EDIT_RESOLUTION = 1e-4
# Float noise on the headroom comparison, so a residual exactly at capacity is absorbed.
_ROUNDING_EPS = 1e-12
# Float noise in ``budget / cap``, so a cap of exactly 1/n needs n names, not n + 1.
_CAPACITY_EPS = 1e-9

# Past-tense verb per action, for the status line the shell reports.
_PAST = {
    "approve": "approved",
    "reject": "rejected",
    "respond": "responded",
    "killswitch": "killswitched",
    "edit": "approved with edited weights",
    "freeze": "frozen",
    "rearm": "re-armed",
}


@dataclass(frozen=True)
class ActionResult:
    """Outcome of an applied action — what the shell reports plus the audit row id.

    Attributes:
        action: The action kind that was applied (e.g. ``"approve"``).
        run_id: The run the action resolved, or ``None`` for a run-less action.
        portfolio_id: The affected portfolio, or ``None`` for a fund-wide action.
        audit_id: Primary key of the ``human_audit_log`` row written.
        message: A one-line summary for the status bar.
        detail: The underlying driver's return value (e.g. ``resume_run``'s result;
            ``{"status": ...}`` for ``run``), a ``{"blocked": True, "reason": ...}``
            marker for a ``profile`` its inputs blocked (``SuitabilityBreachError``),
            ``{"warnings": [...]}`` for a mandate saved with a benchmark that cannot
            be priced, or ``None`` when the action produces none.
    """

    action: str
    run_id: uuid.UUID | None
    portfolio_id: uuid.UUID | None
    audit_id: uuid.UUID
    message: str
    detail: dict[str, Any] | None = None


class ActionKind(str, Enum):
    """Every action :func:`apply_action` applies, valued by the string callers pass."""

    APPROVE = "approve"
    REJECT = "reject"
    RESPOND = "respond"
    KILLSWITCH = "killswitch"
    EDIT = "edit"
    FREEZE = "freeze"
    REARM = "rearm"
    MANDATE_EDIT = "mandate_edit"
    GUARDRAIL_OVERRIDE = "guardrail_override"
    NEW_PORTFOLIO = "new_portfolio"
    PROFILE = "profile"
    RUN = "run"
    DATA_JOB = "data_job"


@dataclass(frozen=True)
class ActionTarget:
    """What an action is applied to; see :func:`apply_action` for each argument.

    Attributes:
        run_id: The run to act on.
        portfolio_id: The affected portfolio, or ``None`` to derive it from the run.
        scope: Autonomy scope for ``freeze`` / ``rearm``.
    """

    run_id: uuid.UUID | str | None
    portfolio_id: uuid.UUID | None
    scope: str | None


@dataclass(frozen=True)
class ActionPayload:
    """What the user supplied, and the provenance its audit row records.

    Attributes:
        mandate: The mandate to save (``mandate_edit`` / ``new_portfolio``) or run.
        questionnaire: MiFID answers for ``profile``.
        asof: Decision bar for a ``profile`` / ``run`` drive.
        base_currency: Reporting currency override for ``profile``.
        target: The field or guardrail the action touched.
        prev_value: Prior value recorded on the audit row.
        new_value: New value recorded on the audit row (the weights of an ``edit``).
        actor: Who acted.
        source: Provenance recorded on the audit row.
        override_flag: A guardrail edited past its MiFID band.
        suitability_flag: Outside the risk-limit band.
        idempotency_key: Dedup key; a repeated key replays the first result.
        rationale: Free-text reason recorded with the action.
        pm_directive: User text threaded to the PM by ``respond``.
        candidate_id: The candidate an ``approve`` of a rebalance gate places.
    """

    mandate: Any | None
    questionnaire: Any | None
    asof: dt.date | None
    base_currency: str | None
    target: str | None
    prev_value: Any | None
    new_value: Any | None
    actor: str
    source: str | None
    override_flag: bool
    suitability_flag: bool
    idempotency_key: str | None
    rationale: str | None
    pm_directive: str | None
    candidate_id: str | None


@dataclass(frozen=True)
class ActionDeps:
    """The collaborators an action runs with, all owned by the caller.

    Attributes:
        session: Injected sync session; never committed by the action.
        checkpointer: LangGraph checkpointer for the resume / drive flows.
        store: LangGraph store for the resume / drive flows.
        model: Chat model the resumed or driven run uses.
        fallback: Chat model its subagents retry on, or ``None``.
        config: Fund settings threaded to the resumer and the drives.
    """

    session: Session
    checkpointer: Any | None
    store: Any | None
    model: Any | None
    fallback: Any | None
    config: FundConfig


@dataclass(frozen=True)
class ActionRequest:
    """The arguments of one :func:`apply_action` call, as its kind's handler gets them.

    Attributes:
        target: What the action is applied to.
        payload: What the user supplied, with its audit provenance.
        deps: The collaborators the action runs with.
    """

    target: ActionTarget
    payload: ActionPayload
    deps: ActionDeps


ActionHandler = Callable[[ActionRequest], ActionResult]


def apply_action(
    action: str,
    *,
    session: Session,
    run_id: uuid.UUID | str | None = None,
    portfolio_id: uuid.UUID | None = None,
    checkpointer: Any | None = None,
    store: Any | None = None,
    model: Any | None = None,
    fallback: Any | None = None,
    mandate: Any | None = None,
    questionnaire: Any | None = None,
    asof: dt.date | None = None,
    base_currency: str | None = None,
    target: str | None = None,
    prev_value: Any | None = None,
    new_value: Any | None = None,
    actor: str = "human",
    source: str | None = None,
    override_flag: bool = False,
    suitability_flag: bool = False,
    idempotency_key: str | None = None,
    rationale: str | None = None,
    pm_directive: str | None = None,
    scope: str | None = None,
    config: FundConfig = settings,
    candidate_id: str | None = None,
) -> ActionResult:
    """Apply one human action and append its ``human_audit_log`` row.

    The single entry point every shell mutation routes through. This phase handles the
    resume actions (``approve`` / ``reject`` / ``respond`` / ``killswitch``), the policy
    edits (``mandate_edit`` / ``guardrail_override``), and the onboarding drive flows
    (``new_portfolio`` / ``profile`` / ``run``) so a full cycle — create → profile →
    rebalance → approve — funnels through one audited path. Opens no session and never
    commits: the caller injects ``session`` and owns the transaction (D1).

    ``approve`` resumes the paused run via :func:`fund.agents.graph.resume_run`
    (dispatched by gate); approving a rebalance gate names the ``candidate_id`` the
    user chose, and a missing, unknown or infeasible id is refused before anything
    is written. ``reject`` finalises it rejected in the DB alone, so the
    emergency stop needs no model, store or checkpointer (:data:`MODEL_FREE_ACTIONS`).
    ``respond`` threads the user's ``pm_directive`` back to the PM at the
    ``place_orders`` gate (the run re-gates as ``responded`` or finalises incomplete)
    and, like every action here, is recorded with its own ``human_audit_log`` row;
    ``killswitch`` finalises a paused run through the same reject path but is logged
    under its own action (no paired undo).
    ``edit`` validates the user-supplied ``new_value`` weights against the risk
    invariants, logs them as a fresh allocator decision, and resumes via the approve
    path so the ticket/positions/run all commit the edited allocation (⚑ override).
    ``freeze`` / ``rearm`` flip the autonomy posture at ``scope``: a ``run`` freeze is
    the killswitch (reject-finalise, no autonomy change), while ``portfolio`` / ``fund``
    freeze FROZEN (halting live runs) and ``rearm`` restores ARMED — a **fund** re-arm
    requires a non-empty ``rationale``.
    ``mandate_edit`` upserts the run-policy mandate (persisted);
    ``guardrail_override`` is **audit-only** — it records a guardrail touch and, when
    the caller marks it past the risk-limit band, stamps the ⚑/⚠ flags. Each logs
    the human decision with run/portfolio provenance; a resume action recovers
    ``portfolio_id`` from its run when omitted. The keywords are grouped into an
    :class:`ActionRequest` for the handler :data:`ACTION_HANDLERS` holds for the
    action's :class:`ActionKind`.

    Args:
        action: The action kind; the resume actions, ``"edit"``, ``"mandate_edit"``,
            ``"guardrail_override"``, a drive flow (``"new_portfolio"`` /
            ``"profile"`` / ``"run"``), or ``"data_job"``, which requests an ingestion
            data job: ``target`` is the job name and ``new_value`` its arguments.
        session: Injected sync session; not owned here (no commit).
        run_id: The run to act on; required for the resume actions.
        portfolio_id: The affected portfolio; derived from the run when omitted.
        checkpointer: LangGraph checkpointer for the resume / drive flows.
        store: LangGraph store for the resume / drive flows.
        model: Chat model the resumed or driven run uses.
        fallback: Chat model its subagents retry on when the primary raises, or
            ``None`` for no retry. The scheduler always supplies one; a human-driven
            drive should too.
        mandate: The ``fund.schemas.mandate.PortfolioMandate`` to upsert
            (``mandate_edit`` / ``new_portfolio``) or run (``run``).
        questionnaire: MiFID answers for the profiler (``profile`` only): free text it
            normalises via the LLM, or a ``MiFIDAnswers`` (instance or JSON) it uses
            verbatim.
        asof: Decision bar for a ``profile`` / ``run`` drive; a ``run`` defaults to
            the newest bar with a stored close after it (``default_decision_bar``).
        base_currency: Reporting currency override for the ``profile`` drive.
        target: The field or guardrail the action touched (edit/override), or the
            name of the ingestion job a ``data_job`` requests.
        prev_value: Prior value recorded on the audit row (edit/override).
        new_value: New value recorded on the audit row (edit/override); for a
            ``data_job`` the job's arguments, ``None`` when it takes none. The audit
            row keeps them as checked, next to the request id.
        actor: Who acted; defaults to ``"human"``.
        source: Provenance recorded on the audit row.
        override_flag: ⚑ a guardrail edited past its MiFID band.
        suitability_flag: ⚠ outside the risk-limit band.
        idempotency_key: Dedup key; a repeated key returns the first audit row. For a
            gate resolution build it with :func:`resolution_key` so it names the gate,
            not just the run.
        rationale: Free-text reason recorded with the action.
        pm_directive: User free text threaded to the PM for a ``respond`` barge-in;
            required (non-empty) for ``respond``, ignored by the other actions.
        scope: Autonomy scope for ``freeze`` (``run`` / ``portfolio`` / ``fund``) or
            ``rearm`` (``portfolio`` / ``fund``); ignored by the other actions.
        config: Fund settings threaded to the resumer.
        candidate_id: The candidate (``hrp``, ``mean_risk``, ``min_risk`` or
            ``risk_parity``) an ``approve`` of a rebalance gate places; required
            there unless a user edit is in force, and refused on every other
            action and on a profiler gate.

    Returns:
        An :class:`ActionResult` describing the outcome and the audit row id.

    Raises:
        ValueError: The action kind is unknown, or a required argument is missing
            (``run_id`` for a resume action; ``pm_directive`` for ``respond``;
            ``mandate`` for ``mandate_edit`` / ``new_portfolio`` / ``run``;
            ``portfolio_id`` for ``profile`` / ``run``); or the approve of a
            rebalance gate names no candidate, an unknown or infeasible one, or one
            the current mandate refuses, the run has no candidate set, or a
            candidate is named where none belongs; or a ``data_job`` names no
            ingestion job, its arguments are refused, or a request for that job is
            already pending or running. Nothing is committed: every refusal but the
            mandate re-check comes before the audit row, and for that one the
            caller's rollback drops the audit row already appended.
        LookupError: ``run_id`` names no run (propagated from ``resume_run``).
        RuntimeError: ``run`` on a portfolio with no active ``ConstraintSet``
            (propagated from ``run_fund`` — profile it first); or ``approve`` /
            ``respond`` / ``edit`` on a gate whose fund or portfolio is FROZEN (only
            ``reject`` / ``killswitch`` still close it).
        sqlalchemy.exc.DBAPIError: A resume-style action whose ``idempotency_key`` is
            held by a concurrent in-flight submit; that submit owns the action.
    """
    request = ActionRequest(
        target=ActionTarget(run_id=run_id, portfolio_id=portfolio_id, scope=scope),
        payload=ActionPayload(
            mandate=mandate,
            questionnaire=questionnaire,
            asof=asof,
            base_currency=base_currency,
            target=target,
            prev_value=prev_value,
            new_value=new_value,
            actor=actor,
            source=source,
            override_flag=override_flag,
            suitability_flag=suitability_flag,
            idempotency_key=idempotency_key,
            rationale=rationale,
            pm_directive=pm_directive,
            candidate_id=candidate_id,
        ),
        deps=ActionDeps(
            session=session,
            checkpointer=checkpointer,
            store=store,
            model=model,
            fallback=fallback,
            config=config,
        ),
    )
    return _dispatch(action, request)


def _dispatch(action: str, request: ActionRequest) -> ActionResult:
    """Replay an action already applied under its key, else run its kind's handler.

    The replay is looked up before the action is, so a repeated key returns the first
    result whatever the action string says now.

    Raises:
        ValueError: ``action`` names no :class:`ActionKind`.
    """
    key = request.payload.idempotency_key
    if key is not None:
        replay = _replayed_action(request.deps.session, key)
        if replay is not None:
            return replay
    kind = _KINDS_BY_NAME.get(action)
    if kind is None:
        raise ValueError(f"unknown action {action!r}")
    return ACTION_HANDLERS[kind](request)


def _handle_resume(kind: ActionKind, request: ActionRequest) -> ActionResult:
    """Log a gate decision of ``kind``, then resume the paused run with its verb."""
    target, payload, deps = request.target, request.payload, request.deps
    return _apply_resume(
        kind.value,
        decision=_RESUME_DECISION[kind.value],
        session=deps.session,
        run_id=target.run_id,
        portfolio_id=target.portfolio_id,
        checkpointer=deps.checkpointer,
        store=deps.store,
        model=deps.model,
        fallback=deps.fallback,
        pm_directive=payload.pm_directive,
        candidate_id=payload.candidate_id,
        actor=payload.actor,
        source=payload.source,
        override_flag=payload.override_flag,
        suitability_flag=payload.suitability_flag,
        idempotency_key=payload.idempotency_key,
        rationale=payload.rationale,
        config=deps.config,
    )


def _handle_edit(request: ActionRequest) -> ActionResult:
    """Approve a paused run with the user's edited weights."""
    target, payload, deps = request.target, request.payload, request.deps
    return _apply_edit(
        session=deps.session,
        run_id=target.run_id,
        portfolio_id=target.portfolio_id,
        checkpointer=deps.checkpointer,
        store=deps.store,
        model=deps.model,
        fallback=deps.fallback,
        new_value=payload.new_value,
        actor=payload.actor,
        source=payload.source,
        idempotency_key=payload.idempotency_key,
        rationale=payload.rationale,
        config=deps.config,
    )


def _handle_freeze(request: ActionRequest) -> ActionResult:
    """Freeze autonomy at the requested scope."""
    target, payload = request.target, request.payload
    return _apply_freeze(
        session=request.deps.session,
        scope=target.scope,
        run_id=target.run_id,
        portfolio_id=target.portfolio_id,
        actor=payload.actor,
        source=payload.source,
        idempotency_key=payload.idempotency_key,
        rationale=payload.rationale,
    )


def _handle_rearm(request: ActionRequest) -> ActionResult:
    """Re-arm autonomy at the requested scope."""
    target, payload = request.target, request.payload
    return _apply_rearm(
        session=request.deps.session,
        scope=target.scope,
        portfolio_id=target.portfolio_id,
        actor=payload.actor,
        source=payload.source,
        idempotency_key=payload.idempotency_key,
        rationale=payload.rationale,
    )


def _handle_mandate_edit(request: ActionRequest) -> ActionResult:
    """Save an edited mandate."""
    payload = request.payload
    return _apply_mandate_edit(
        session=request.deps.session,
        portfolio_id=request.target.portfolio_id,
        mandate=payload.mandate,
        actor=payload.actor,
        source=payload.source,
        prev_value=payload.prev_value,
        idempotency_key=payload.idempotency_key,
        rationale=payload.rationale,
    )


def _handle_guardrail_override(request: ActionRequest) -> ActionResult:
    """Record a guardrail touch, with its flags, in the audit trail only."""
    payload = request.payload
    return _apply_guardrail_override(
        session=request.deps.session,
        portfolio_id=request.target.portfolio_id,
        target=payload.target,
        prev_value=payload.prev_value,
        new_value=payload.new_value,
        actor=payload.actor,
        source=payload.source,
        override_flag=payload.override_flag,
        suitability_flag=payload.suitability_flag,
        idempotency_key=payload.idempotency_key,
        rationale=payload.rationale,
    )


def _handle_new_portfolio(request: ActionRequest) -> ActionResult:
    """Create a portfolio with its initial mandate."""
    payload = request.payload
    return _apply_new_portfolio(
        session=request.deps.session,
        portfolio_id=request.target.portfolio_id,
        mandate=payload.mandate,
        actor=payload.actor,
        source=payload.source,
        idempotency_key=payload.idempotency_key,
        rationale=payload.rationale,
    )


def _handle_profile(request: ActionRequest) -> ActionResult:
    """Drive the MiFID profiler for a portfolio."""
    payload, deps = request.payload, request.deps
    return _apply_profile(
        session=deps.session,
        portfolio_id=request.target.portfolio_id,
        questionnaire=payload.questionnaire,
        model=deps.model,
        fallback=deps.fallback,
        checkpointer=deps.checkpointer,
        store=deps.store,
        base_currency=payload.base_currency,
        asof=payload.asof,
        actor=payload.actor,
        source=payload.source,
        idempotency_key=payload.idempotency_key,
        rationale=payload.rationale,
        config=deps.config,
    )


def _handle_run(request: ActionRequest) -> ActionResult:
    """Drive one rebalance round of a portfolio to its gate."""
    payload, deps = request.payload, request.deps
    return _apply_run(
        session=deps.session,
        portfolio_id=request.target.portfolio_id,
        mandate=payload.mandate,
        model=deps.model,
        fallback=deps.fallback,
        checkpointer=deps.checkpointer,
        store=deps.store,
        asof=payload.asof,
        actor=payload.actor,
        source=payload.source,
        idempotency_key=payload.idempotency_key,
        rationale=payload.rationale,
        config=deps.config,
    )


def _handle_data_job(request: ActionRequest) -> ActionResult:
    """Request an ingestion data job."""
    payload = request.payload
    return _apply_data_job(
        session=request.deps.session,
        target=payload.target,
        new_value=payload.new_value,
        actor=payload.actor,
        source=payload.source,
        idempotency_key=payload.idempotency_key,
        rationale=payload.rationale,
    )


# Exactly one handler per kind: a kind left out would only fail once a user used it.
ACTION_HANDLERS: dict[ActionKind, ActionHandler] = {
    ActionKind.APPROVE: partial(_handle_resume, ActionKind.APPROVE),
    ActionKind.REJECT: partial(_handle_resume, ActionKind.REJECT),
    ActionKind.RESPOND: partial(_handle_resume, ActionKind.RESPOND),
    ActionKind.KILLSWITCH: partial(_handle_resume, ActionKind.KILLSWITCH),
    ActionKind.EDIT: _handle_edit,
    ActionKind.FREEZE: _handle_freeze,
    ActionKind.REARM: _handle_rearm,
    ActionKind.MANDATE_EDIT: _handle_mandate_edit,
    ActionKind.GUARDRAIL_OVERRIDE: _handle_guardrail_override,
    ActionKind.NEW_PORTFOLIO: _handle_new_portfolio,
    ActionKind.PROFILE: _handle_profile,
    ActionKind.RUN: _handle_run,
    ActionKind.DATA_JOB: _handle_data_job,
}
_KINDS_BY_NAME: dict[str, ActionKind] = {kind.value: kind for kind in ActionKind}


def _apply_resume(
    action: str,
    *,
    decision: str,
    session: Session,
    run_id: uuid.UUID | str | None,
    portfolio_id: uuid.UUID | None,
    checkpointer: Any | None,
    store: Any | None,
    model: Any | None,
    fallback: Any | None,
    pm_directive: str | None,
    candidate_id: str | None,
    actor: str,
    source: str | None,
    override_flag: bool,
    suitability_flag: bool,
    idempotency_key: str | None,
    rationale: str | None,
    config: FundConfig,
) -> ActionResult:
    """Log the decision (claiming its idempotency key), then resume the paused run.

    ``decision`` is the ``resume_run`` verb (``approve`` / ``reject`` / ``respond``);
    ``action`` is what gets logged — they coincide for approve/reject/respond but
    diverge for killswitch (logged distinctly, resumed as a reject). ``respond`` threads
    the user's ``pm_directive`` (required) back to the PM at the ``place_orders``
    gate, and an approve of that gate names the ``candidate_id`` the user chose,
    which is checked against the run's candidate set before the audit row is written.
    The agent stack is imported here, never at module scope.
    """
    rid = _require_resume_args(action, run_id, pm_directive, candidate_id)
    pid = portfolio_id if portfolio_id is not None else _portfolio_of(session, rid)
    ticketed = _ticketed_weights(session, rid, decision, candidate_id, checkpointer)
    # Claim the idempotency key before resuming: the checkpointer commits on its own
    # connection, so once the graph has moved nothing rolls it back, and the audit row's
    # unique key is the only thing that can turn a concurrent duplicate submit away.
    row = _append_audit(
        session,
        action=action,
        run_id=rid,
        portfolio_id=pid,
        actor=actor,
        target="weights" if ticketed else None,
        new_value=ticketed,
        source=source,
        override_flag=override_flag,
        suitability_flag=suitability_flag,
        idempotency_key=idempotency_key,
        rationale=rationale,
    )
    result: dict[str, Any] | None = None
    if decision == "reject":
        _reject_at_gate(session, rid)
    else:
        from fund.agents.graph import resume_run

        result = resume_run(
            rid,
            decision,
            session=session,
            checkpointer=checkpointer,
            store=store,
            model=model,
            fallback=fallback,
            pm_directive=pm_directive,
            candidate_id=candidate_id,
            config=config,
        )
    return ActionResult(
        action=action,
        run_id=rid,
        portfolio_id=pid,
        audit_id=row.id,
        message=resume_message(session, rid, action, result),
        detail=result,
    )


def _require_resume_args(
    action: str,
    run_id: uuid.UUID | str | None,
    pm_directive: str | None,
    candidate_id: str | None,
) -> uuid.UUID:
    """The run a resume action targets, once its arguments are complete.

    A candidate belongs to an approve alone: naming one on a reject, killswitch or
    respond would read as a choice the user never made.

    Raises:
        ValueError: ``run_id`` is missing, ``respond`` has no ``pm_directive``, or a
            ``candidate_id`` is named on anything but an approve.
    """
    from fund.agents.graph_candidates import refuse_candidate_outside_approve

    if run_id is None:
        raise ValueError(f"{action!r} requires a run_id")
    if action == "respond" and not pm_directive:
        raise ValueError("'respond' requires a pm_directive")
    refuse_candidate_outside_approve(action, candidate_id)
    return run_id if isinstance(run_id, uuid.UUID) else uuid.UUID(str(run_id))


def resume_message(
    session: Session, run_id: uuid.UUID, action: str, result: dict[str, Any] | None
) -> str:
    """The status line for a resumed run, honest about what the resume really did.

    ``place_orders`` reports a missing fill bar or unknown ticker as a soft failure, so
    the resume itself succeeds. An approve/edit whose run did not end ``completed``
    (finalised ``incomplete``, or re-gated and left ``paused`` / ``responded``) placed
    no paper ticket; claiming plain success would hide that from the user. A respond
    the PM answered without re-gating is reported ``incomplete``, not ``responded``.
    A PM follow-up turn that failed after the gate was consumed (``resume_error``) is
    appended: the decision stands, but the user should know the model did not finish.

    Args:
        session: A sync session that sees the resume's writes; not committed here.
        run_id: The resumed run.
        action: The logged action (``approve`` / ``edit`` / ``reject`` / ...).
        result: The ``resume_run`` return value, or ``None``.

    Returns:
        The one-line status message.
    """
    from fund.audit.repository import AgentRunRepository

    message = f"run {run_id} {_PAST.get(action, action)}"
    if action in ("approve", "edit"):
        run = AgentRunRepository(session).get_run(run_id)
        if run is not None and run.status != "completed":
            message += f", but no paper ticket was placed (run is {run.status})"
    elif action == "respond":
        run = AgentRunRepository(session).get_run(run_id)
        if run is not None and run.status == "incomplete":
            # The PM answered without re-gating, so the run was finalised: "responded"
            # alone would send the user to wait for a gate that never appears.
            message = (
                f"run {run_id} incomplete (the orchestrator did not re-gate after the "
                "response)"
            )
    error = (result or {}).get("resume_error")
    if error:
        message += f" (orchestrator follow-up failed: {error})"
    return message


def _ticketed_weights(
    session: Session,
    run_id: uuid.UUID,
    decision: str,
    candidate_id: str | None,
    checkpointer: Any | None,
) -> dict[str, Any] | None:
    """The allocation an approve will ticket, in the shape the audit row records.

    The gated ``place_orders`` ignores the PM's own args and places only the
    candidate the user names (or weights the user typed in an edit still in
    force), so that choice is what the approval commits. It is resolved against the
    gate the run is paused at (read from ``checkpointer``; with none, the order
    gate's rule applies) and the run's stored candidate set here, before the audit
    row exists, so a refused id writes nothing.

    Returns:
        ``{"weights", "weights_hash"}`` plus ``candidate_id`` and
        ``candidate_set_hash`` for a named candidate; ``None`` for any decision but
        an approve and when the approve commits no weights (a profiler gate, an
        unknown run, or a gate other than ``place_orders``).

    Raises:
        ValueError: A candidate is named on a profiler gate or another gate that
            shows no candidates, or the approve of the order gate is refused (see
            :func:`fund.agents.graph_candidates.resolve_approval`).
    """
    from fund import observe
    from fund.agents.graph_candidates import (
        pending_gate_names,
        refuse_candidate_at_profiler_gate,
        resolve_approval,
    )
    from fund.audit.repository import AgentRunRepository

    run = AgentRunRepository(session).get_run(run_id)
    if decision != "approve" or run is None:
        return None
    if observe.is_profiler_run(run):
        refuse_candidate_at_profiler_gate(run_id, candidate_id)
        return None
    interrupt = (
        observe.interrupt_for(checkpointer, run) if checkpointer is not None else None
    )
    return _approval_record(
        resolve_approval(
            session, run_id, candidate_id, pending=pending_gate_names(interrupt)
        )
    )


def _approval_record(choice: ApprovalChoice) -> dict[str, Any] | None:
    """The approve row's ``new_value`` for ``choice``: its weights and their hash,
    plus the candidate and its set when one was named; ``None`` without weights."""
    from fund.audit.orders_repository import weights_hash

    if not choice.weights:
        return None
    record: dict[str, Any] = {
        "weights": choice.weights,
        "weights_hash": weights_hash(choice.weights),
    }
    if choice.candidate is not None:
        record["candidate_id"] = choice.candidate.candidate_id
        record["candidate_set_hash"] = choice.candidate_set_hash
    return record


def _apply_edit(
    *,
    session: Session,
    run_id: uuid.UUID | str | None,
    portfolio_id: uuid.UUID | None,
    checkpointer: Any | None,
    store: Any | None,
    model: Any | None,
    fallback: Any | None,
    new_value: Any | None,
    actor: str,
    source: str | None,
    idempotency_key: str | None,
    rationale: str | None,
    config: FundConfig,
) -> ActionResult:
    """Commit user-edited weights, then resume the paused run via ``approve``.

    The edit never touches the gated tool's args. It resolves ``new_value`` (the
    ``{ticker: weight}`` the user typed) onto the run's tickers, those of every
    allocator row plus the universe of its newest candidate set (see
    :func:`_edit_universe`; case/whitespace-insensitive; anything else is refused),
    validates it
    against the same gate the risk agent's ``risk_check`` applies (long-only /
    fully-invested bounds, the K&E position cap, the ESG and instrument screen; a book
    that misses the budget only by display rounding is nudged onto it first, see
    :func:`_absorb_rounding`), confirms every line can fill, then appends a fresh
    **allocator / optimize_portfolio** decision carrying the edited weights and resumes
    through the existing approve path, with no candidate id.
    ``_place_orders_impl`` places ``latest_selected_weights`` (the user's choice in
    force, which an edit newer than the candidate set is), so that appended row is the
    single source every downstream record (the paper ticket + ``weights_hash``,
    ``agent_runs.weights``, and the positions snapshot) derives from — no graph
    change, no divergence. The audit row is stamped ⚑
    ``override_flag`` since the human overrode the optimizer's allocation.

    Raises:
        ValueError: ``run_id`` or ``new_value`` is missing, a ticker is outside the
            run's allocator universe (or listed twice), the edited weights fail the
            risk invariants (the structured ``violations`` are reported), or a line
            has no fill bar.
        LookupError: ``run_id`` names no run.
    """
    import dataclasses

    from fund import observe
    from fund.agents.graph import resume_run
    from fund.agents.toolsets import (
        RunContext,
        active_constraint_set,
        check_weights_against_mandate,
        mandate_bounds,
    )
    from fund.audit.repository import EDIT_DECISION, AgentRunRepository
    from fund.tools.eligibility import resolve_mandate_eligibility
    from fund.tools.orders import fill_shortfalls

    if run_id is None:
        raise ValueError("'edit' requires a run_id")
    if not new_value:
        raise ValueError("'edit' requires new_value (the edited weights)")
    rid = run_id if isinstance(run_id, uuid.UUID) else uuid.UUID(str(run_id))

    run_repo = AgentRunRepository(session)
    run = run_repo.get_run(rid)
    if run is None:
        raise LookupError(f"no agent_run {rid}")
    if run.portfolio_id is None:
        raise ValueError(f"agent_run {rid} has no portfolio_id")
    edited = _canonical_weights(new_value, _edit_universe(session, run))
    ctx = RunContext(
        session=session,
        asof=run.asof,
        store=store,
        config=config,
        run_id=rid,
        portfolio_id=run.portfolio_id,
    )
    # The edit has no mandate of its own; without the persisted allowlist it would
    # let a user type the run into a name the portfolio may not hold.
    ctx = dataclasses.replace(
        ctx,
        eligible=resolve_mandate_eligibility(
            session,
            observe.get_mandate(session, run.portfolio_id),
            run.asof,
            constraint_set=active_constraint_set(ctx),
        ),
    )
    edited = _absorb_rounding(edited, mandate_bounds(ctx))
    check = check_weights_against_mandate(ctx, edited)
    if not check.get("ok"):
        raise ValueError(f"'edit' rejected: {check.get('error')}")
    report = check["data"]
    if not report["passed"]:
        raise ValueError(f"'edit' violates risk invariants: {report['violations']}")
    shortfalls = fill_shortfalls(session, run.asof, edited)
    if shortfalls:
        raise ValueError(f"'edit' cannot be ticketed: {'; '.join(shortfalls)}")

    # Claimed before the resume: the checkpointer commits on its own connection, so a
    # second submit of the same keyed action must be turned away by the unique
    # idempotency key before it can drive the same gate again.
    pid = portfolio_id if portfolio_id is not None else run.portfolio_id
    row = _append_audit(
        session,
        action="edit",
        run_id=rid,
        portfolio_id=pid,
        actor=actor,
        target="weights",
        new_value=edited,
        source=source,
        override_flag=True,
        suitability_flag=False,
        idempotency_key=idempotency_key,
        rationale=rationale,
    )
    run_repo.append_decision(
        rid,
        agent="allocator",
        step="optimize_portfolio",
        llm_response=json.dumps({"weights": edited}),
        hitl_decision={"decision": EDIT_DECISION, "human_override": True},
    )
    # The bound ``place_orders`` refuses weights the risk gate has not passed. The
    # edit just cleared the same mandate check ``risk_check`` applies, so record that
    # as the verdict, labelled as the user's.
    run_repo.append_risk_verdict(
        rid, weights=edited, passed=True, violations=[], source="adviser_edit"
    )
    result = resume_run(
        rid,
        "approve",
        session=session,
        checkpointer=checkpointer,
        store=store,
        model=model,
        fallback=fallback,
        config=config,
    )
    return ActionResult(
        action="edit",
        run_id=rid,
        portfolio_id=pid,
        audit_id=row.id,
        message=resume_message(session, rid, "edit", result),
        detail=result,
    )


def _edit_universe(session: Session, run: Any) -> set[str]:
    """The tickers a user edit may weight for ``run``.

    Every allocator row, not just the latest, since a prior edit may have dropped a
    name the user now wants back, plus the universe the run's newest candidate set
    was fitted on, the one the candidates the user reviewed hold.
    """
    from fund import observe
    from fund.audit.repository import AgentRunRepository

    repo = AgentRunRepository(session)
    proposed = {
        ticker
        for decision in run.decisions
        if decision.agent == "allocator" and decision.step == "optimize_portfolio"
        for ticker in repo.decode_weights(decision)
    }
    candidate_set = observe.candidate_set(session, run.id)
    fitted = set(candidate_set.universe) if candidate_set is not None else set()
    return proposed | fitted


def _absorb_rounding(
    weights: dict[str, float], bounds: dict[str, float] | None
) -> dict[str, float]:
    """Spread a display-rounding residual over ``weights`` without breaching ``bounds``.

    The shell shows and parses weights at :data:`_EDIT_RESOLUTION`, so a book that is
    economically fully invested (a third each) comes back summing to 0.9999, which the
    risk gate's 1e-6 budget tolerance would bounce. Each name is only known to within
    half a step, so the residual is shared out in proportion to how far each held name
    can move in the needed direction: at most half a step, never past its min/max
    bound, and a name the user dropped stays dropped. A residual that headroom
    cannot cover is a real hole in the book and is left for ``risk_check`` to refuse.
    """
    limits = bounds or {}
    residual = limits.get("budget", 1.0) - sum(weights.values())
    half_step = _EDIT_RESOLUTION / 2
    if residual > 0:
        ceiling = limits.get("max_weights", 1.0)
        room = {
            ticker: min(half_step, max(ceiling - weight, 0.0)) if weight > 0 else 0.0
            for ticker, weight in weights.items()
        }
    else:
        floor = limits.get("min_weights", 0.0)
        room = {
            ticker: min(half_step, max(weight - floor, 0.0))
            for ticker, weight in weights.items()
        }
    capacity = sum(room.values())
    # ``not 0 < ...`` also turns a NaN residual (a non-finite weight) away.
    if capacity <= 0 or not 0 < abs(residual) <= capacity + _ROUNDING_EPS:
        return weights
    share = max(-1.0, min(1.0, residual / capacity))
    return {ticker: weight + share * room[ticker] for ticker, weight in weights.items()}


def _canonical_weights(new_value: Any, universe: set[str]) -> dict[str, float]:
    """Map the user's typed ``{ticker: weight}`` onto the allocator's own tickers.

    Matching ignores case and surrounding whitespace so ``" aaa "`` lands on ``AAA``
    instead of becoming a phantom position. Tickers outside ``universe`` bypass the
    run's universe screen and are refused, as is one name spelled two ways (the later
    weight would silently win).

    Raises:
        ValueError: A ticker is outside ``universe`` or appears twice.
    """
    canonical = {ticker.strip().upper(): ticker for ticker in universe}
    edited: dict[str, float] = {}
    unknown: list[str] = []
    for raw, weight in dict(new_value).items():
        ticker = canonical.get(str(raw).strip().upper())
        if ticker is None:
            unknown.append(str(raw))
        elif ticker in edited:
            raise ValueError(f"'edit' lists {ticker!r} twice")
        else:
            edited[ticker] = float(weight)
    if unknown:
        raise ValueError(
            f"'edit' rejected: {sorted(unknown)} not in the run's allocator universe "
            f"{sorted(universe)}"
        )
    return edited


_FREEZE_SCOPES = ("run", "portfolio", "fund")
_REARM_SCOPES = ("portfolio", "fund")


def _reject_at_gate(
    session: Session, run_id: uuid.UUID, *, via: str | None = None
) -> None:
    """Finalise one paused run as rejected straight in the DB — no graph, no model.

    Reject / killswitch / run-scope freeze are the human's emergency stop, so they must
    work with the provider down or the portfolio's ConstraintSet gone. Resuming the
    graph cannot promise that (it rebuilds the PM agent, re-guards the ConstraintSet and
    takes a post-reject model turn), and a failure there consumes the checkpoint's
    interrupt without recording the reject. The standing interrupt is left alone, as a
    portfolio/fund freeze leaves it: the finalised status keeps ``resume_fund`` from
    ever re-driving it. Writes the same decision row the graph path logs for the gate,
    tagged with ``via`` when something other than the user's own reject closed it.
    No commit (the caller owns it).

    Raises:
        LookupError: ``run_id`` names no run.
        ValueError: The run is already finalised.
    """
    from fund.audit.repository import AgentRunRepository

    repo = AgentRunRepository(session)
    run = repo.get_run(run_id)
    if run is None:
        raise LookupError(f"no agent_run {run_id}")
    if run.status in _FINAL_STATUSES:
        raise ValueError(
            f"agent_run {run_id} is {run.status!r}, already finalised and not "
            "rejectable (it completed, failed, or was rejected/frozen/blocked since "
            "the gate opened)"
        )
    repo.reject_gate(run_id, via=via)


def _reject_live_runs(
    session: Session, portfolio_id: uuid.UUID | None
) -> list[uuid.UUID]:
    """Finalise any paused/responded runs in scope as rejected (DB-level halt).

    A portfolio/fund freeze halts in-flight runs: each live gate is marked rejected
    without a graph resume (an emergency stop needs no model/checkpointer), with a
    decision tagged ``via="freeze"`` so the run's own trail says why. Scoped to
    ``portfolio_id`` when given, else fund-wide. No commit (the caller owns it).

    Returns:
        The ids of the runs halted, for the freeze's audit row.
    """
    from fund.audit.repository import AgentRunRepository

    repo = AgentRunRepository(session)
    halted: list[uuid.UUID] = []
    for run in repo.list_paused_runs(portfolio_id=portfolio_id):
        # A resolver that finalised the run since the listing (an approve in flight)
        # won the race (a ``ValueError``: the run is no longer open); its outcome must
        # stand instead of being rewritten to rejected.
        with contextlib.suppress(ValueError):
            _reject_at_gate(session, run.id, via="freeze")
            halted.append(run.id)
    return halted


def halt_run_if_frozen(
    session: Session, run_id: uuid.UUID, portfolio_id: uuid.UUID | None
) -> bool:
    """Reject a round's just-opened gate when its scope froze while the round ran.

    A freeze halts live runs by rejecting the *committed* paused gates, but a round in
    flight holds its run row uncommitted, so the freeze cannot see it and the round
    would go on to commit an approvable gate on a frozen scope. Call this at the point
    a round reaches its gate, before the caller commits: it re-reads the fund and
    portfolio posture and, when either is frozen, finalises the run ``rejected`` exactly
    as the freeze would have. No commit (the caller owns the transaction).

    Args:
        session: The round's session, still holding its uncommitted run row.
        run_id: The run that just reached its gate.
        portfolio_id: The run's portfolio (fund scope is always checked).

    Returns:
        ``True`` when the run was halted (finalised ``rejected``), else ``False``.
    """
    from fund.audit.autonomy_repository import AutonomyRepository
    from fund.audit.repository import AgentRunRepository

    if AutonomyRepository(session).frozen_scope(portfolio_id) is None:
        return False
    AgentRunRepository(session).finalize_run(run_id, weights={}, status="rejected")
    return True


def _apply_freeze(
    *,
    session: Session,
    scope: str | None,
    run_id: uuid.UUID | str | None,
    portfolio_id: uuid.UUID | None,
    actor: str,
    source: str | None,
    idempotency_key: str | None,
    rationale: str | None,
) -> ActionResult:
    """Freeze autonomy at ``scope`` (``run`` / ``portfolio`` / ``fund``) and audit it.

    ``run`` keeps the killswitch semantics — reject-finalise the paused run in the DB
    (no model needed), touching no autonomy posture. ``portfolio`` / ``fund`` flip the
    autonomy row FROZEN (via :class:`AutonomyRepository`, recording ``rationale`` as the
    frozen reason) and halt any live run in scope. Every path appends one ⚑
    ``human_audit_log`` row.

    Raises:
        ValueError: ``scope`` is not one of ``run`` / ``portfolio`` / ``fund``, or the
            required ``run_id`` (``run``) / ``portfolio_id`` (``portfolio``) is missing.
    """
    if scope not in _FREEZE_SCOPES:
        raise ValueError(f"'freeze' requires scope in {_FREEZE_SCOPES}, got {scope!r}")

    if scope == "run":
        if run_id is None:
            raise ValueError("'freeze' scope='run' requires a run_id")
        rid = run_id if isinstance(run_id, uuid.UUID) else uuid.UUID(str(run_id))
        pid = portfolio_id if portfolio_id is not None else _portfolio_of(session, rid)
        row = _append_audit(
            session,
            action="freeze",
            run_id=rid,
            portfolio_id=pid,
            actor=actor,
            target="run",
            source=source,
            override_flag=False,
            suitability_flag=False,
            idempotency_key=idempotency_key,
            rationale=rationale,
        )
        _reject_at_gate(session, rid)
        return ActionResult(
            action="freeze",
            run_id=rid,
            portfolio_id=pid,
            audit_id=row.id,
            message=f"run {rid} {_PAST['freeze']}",
        )

    from fund.audit.autonomy_repository import (
        AutonomyRepository,
        AutonomyScope,
        AutonomyState,
    )

    repo = AutonomyRepository(session)
    if scope == "fund":
        repo.set_state(AutonomyScope.FUND, None, AutonomyState.FROZEN, reason=rationale)
        pid = None
    else:
        if portfolio_id is None:
            raise ValueError("'freeze' scope='portfolio' requires a portfolio_id")
        repo.set_state(
            AutonomyScope.PORTFOLIO,
            portfolio_id,
            AutonomyState.FROZEN,
            reason=rationale,
        )
        pid = portfolio_id
    halted = _reject_live_runs(session, pid)
    row = _append_audit(
        session,
        action="freeze",
        run_id=None,
        portfolio_id=pid,
        actor=actor,
        target=scope,
        new_value={
            "state": "frozen",
            "reason": rationale,
            "halted_runs": [str(run_id) for run_id in halted],
        },
        source=source,
        override_flag=False,
        suitability_flag=False,
        idempotency_key=idempotency_key,
        rationale=rationale,
    )
    return ActionResult(
        action="freeze",
        run_id=None,
        portfolio_id=pid,
        audit_id=row.id,
        message=f"{_scope_subject(scope, pid)} {_PAST['freeze']}",
    )


def _apply_rearm(
    *,
    session: Session,
    scope: str | None,
    portfolio_id: uuid.UUID | None,
    actor: str,
    source: str | None,
    idempotency_key: str | None,
    rationale: str | None,
) -> ActionResult:
    """Re-arm autonomy at ``scope`` (``portfolio`` / ``fund``) and audit it.

    Flips the autonomy row back to ARMED (clearing the frozen provenance) and appends
    one ``human_audit_log`` row. A **fund** re-arm requires a non-empty ``rationale``
    (the graduated ceremony for the fund-wide killswitch); a portfolio re-arm does not.

    Raises:
        ValueError: ``scope`` is not ``portfolio`` / ``fund``; a ``portfolio`` re-arm is
            missing its ``portfolio_id``; or a ``fund`` re-arm has no ``rationale``.
    """
    if scope not in _REARM_SCOPES:
        raise ValueError(f"'rearm' requires scope in {_REARM_SCOPES}, got {scope!r}")

    from fund.audit.autonomy_repository import (
        AutonomyRepository,
        AutonomyScope,
        AutonomyState,
    )

    repo = AutonomyRepository(session)
    if scope == "fund":
        if not rationale:
            raise ValueError("'rearm' scope='fund' requires a non-empty rationale")
        repo.set_state(AutonomyScope.FUND, None, AutonomyState.ARMED)
        pid = None
    else:
        if portfolio_id is None:
            raise ValueError("'rearm' scope='portfolio' requires a portfolio_id")
        repo.set_state(AutonomyScope.PORTFOLIO, portfolio_id, AutonomyState.ARMED)
        pid = portfolio_id
    row = _append_audit(
        session,
        action="rearm",
        run_id=None,
        portfolio_id=pid,
        actor=actor,
        target=scope,
        new_value={"state": "armed"},
        source=source,
        override_flag=False,
        suitability_flag=False,
        idempotency_key=idempotency_key,
        rationale=rationale,
    )
    return ActionResult(
        action="rearm",
        run_id=None,
        portfolio_id=pid,
        audit_id=row.id,
        message=f"{_scope_subject(scope, pid)} {_PAST['rearm']}",
    )


def _scope_subject(scope: str, portfolio_id: uuid.UUID | None) -> str:
    """The status-line subject of an autonomy change: the portfolio it hit, else scope.

    Naming the portfolio matters because the Decisions queue is fund-wide, so the
    portfolio a freeze lands on need not be the one the header is focused on.
    """
    if scope == "portfolio" and portfolio_id is not None:
        return f"portfolio {portfolio_id}"
    return scope


def _portfolio_of(session: Session, run_id: uuid.UUID) -> uuid.UUID | None:
    """The run's portfolio id, read lazily through the single-source run repo."""
    from fund.audit.repository import AgentRunRepository

    run = AgentRunRepository(session).get_run(run_id)
    return run.portfolio_id if run is not None else None


class GateMovedError(ValueError):
    """A decision was refused: the run waits at a different gate than the one shown."""


def resolution_key(
    session: Session,
    saver: Any,
    run_id: uuid.UUID | str,
    action: str,
    *,
    expected_gate: str | None = None,
) -> str:
    """The idempotency key for resolving ``run_id``'s current gate with ``action``.

    A run can open more than one gate (an approve whose ``place_orders`` is refused and
    retried, a barge-in), so a key built from the run alone would replay the first
    approve at the second gate and never resume it. While the run is parked at a gate
    the key names that gate, so a repeat submit of the same gate (a double press, a CLI
    retry racing the TUI) still collapses onto one audit row and the next gate gets a
    fresh key. Once the run has no gate left the key is the latest one already logged
    for ``action`` on the run, so a late repeat replays that resolution instead of
    failing against a finished run. ``reject`` and ``killswitch`` finalise the run
    whatever gate it is at, so the run alone identifies them and the key needs no
    checkpoint read (the emergency stop works with the checkpointer down).

    Args:
        session: A sync session that sees the committed audit rows; not committed here.
        saver: The bootstrapped LangGraph checkpointer the gate is read from.
        run_id: The run being resolved.
        action: The logged action (``approve`` / ``reject`` / ``killswitch`` /
            ``edit``).
        expected_gate: The gate id the user was shown (``observe.live_gate_id`` at
            render time). When the run is parked at another gate the decision is
            refused, so an approve never releases orders nobody has seen; a finished
            run still replays, and ``reject`` / ``killswitch`` never wait on it.

    Returns:
        A key for ``apply_action(..., idempotency_key=...)``.

    Raises:
        GateMovedError: ``expected_gate`` is set and the run now waits at a different
            gate.
    """
    from fund import observe
    from fund.audit.human_audit_repository import HumanAuditLogRepository
    from fund.audit.repository import AgentRunRepository

    rid = run_id if isinstance(run_id, uuid.UUID) else uuid.UUID(str(run_id))
    if action in MODEL_FREE_ACTIONS:
        return f"{rid}:{action}"
    run = AgentRunRepository(session).get_run(rid)
    gate = observe.live_gate_id(saver, run)
    if gate is not None:
        if expected_gate is not None and gate != expected_gate:
            raise GateMovedError(
                f"run {str(rid)[:8]} moved to another gate since it was shown; "
                "reopen it and review the new orders before deciding"
            )
        return f"{rid}:{action}:{gate}"
    logged = HumanAuditLogRepository(session).latest_idempotency_key(rid, action)
    return logged or f"{rid}:{action}"


def _replayed_action(session: Session, idempotency_key: str) -> ActionResult | None:
    """The prior outcome for ``idempotency_key``, or ``None`` if unseen.

    Checked at the top of :func:`apply_action`, before any driver runs, so a repeated
    keyed action (a double-submitted approve, a retried drive) neither re-invokes
    ``resume_run`` / the profiler / the rebalance nor creates an orphan run — it replays
    the first audit row's outcome. The row carries no stored ``detail``, so a replay's
    :attr:`ActionResult.detail` is ``None``. This read only sees committed rows; the
    resume-style actions additionally claim the key by writing their audit row before
    any side effect, so a submit racing an in-flight one is stopped by the unique key.
    """
    from fund.audit.human_audit_repository import HumanAuditLogRepository

    row = HumanAuditLogRepository(session).get_by_idempotency_key(idempotency_key)
    if row is None:
        return None
    return ActionResult(
        action=row.action,
        run_id=row.run_id,
        portfolio_id=row.portfolio_id,
        audit_id=row.id,
        message=f"{row.action} already applied (idempotent replay)",
    )


def _append_audit(
    session: Session,
    *,
    action: str,
    run_id: uuid.UUID | None,
    portfolio_id: uuid.UUID | None,
    actor: str,
    source: str | None,
    override_flag: bool,
    suitability_flag: bool,
    idempotency_key: str | None,
    rationale: str | None,
    target: str | None = None,
    prev_value: Any | None = None,
    new_value: Any | None = None,
) -> HumanAuditLog:
    """Append one ``human_audit_log`` row and return it.

    Imports the repo from its submodule, keeping ``fund.actions`` free of the
    ``fund.audit`` package at import time.
    """
    from fund.audit.human_audit_repository import HumanAuditLogRepository

    return HumanAuditLogRepository(session).append(
        action=action,
        run_id=run_id,
        portfolio_id=portfolio_id,
        actor=actor,
        target=target,
        prev_value=prev_value,
        new_value=new_value,
        source=source,
        override_flag=override_flag,
        suitability_flag=suitability_flag,
        idempotency_key=idempotency_key,
        rationale=rationale,
    )


def _check_benchmark(session: Session, mandate: Any) -> tuple[Any, list[str]]:
    """Canonicalise the mandate's benchmark to the stored ticker, or warn about it.

    A benchmark that names no instrument with price history is saved anyway (the
    user may be about to add it), but every NAV point would then carry no
    benchmark, so the caller reports the warning instead of staying silent.

    Returns:
        The mandate (with the benchmark's case fixed when it differs from the stored
        ticker) and the warnings to surface.
    """
    benchmark = mandate.benchmark
    if not benchmark:
        return mandate, []
    from fund.performance import resolve_benchmark

    resolved = resolve_benchmark(session, benchmark)
    if resolved is None:
        warning = (
            f"benchmark {benchmark!r} matches no instrument with price history, "
            "so NAV points will carry no benchmark"
        )
        logger.warning("actions: %s", warning)
        return mandate, [warning]
    if resolved != benchmark:
        mandate = mandate.model_copy(update={"benchmark": resolved})
    return mandate, []


def _normalised_tickers(tickers: Iterable[str]) -> tuple[str, ...]:
    """Strip, upper-case and de-duplicate in order, dropping blanks.

    ``model_copy(update=...)`` skips the mandate's validators, so a list reaching a
    save cannot be assumed normalised.
    """
    return tuple(
        dict.fromkeys(t for raw in tickers if (t := raw.strip().upper()) != "")
    )


def _check_eligible(session: Session, mandate: Any) -> list[str]:
    """One warning naming the eligible tickers that have no priced instrument.

    The allowlist is saved anyway: onboarding sets the mandate first and adds the
    instrument second, so a hard error would block the documented order. The
    resolver bars such a name at run time (``not_priced`` / ``no_instrument``), and
    this tells the user before then.
    """
    tickers = _normalised_tickers(mandate.eligible_tickers)
    if not tickers:
        return []
    from fund.performance import priced_tickers

    priced = priced_tickers(session, tickers)
    unpriced = [t for t in tickers if t not in priced]
    if not unpriced:
        return []
    warning = (
        f"eligible tickers without a priced instrument: {', '.join(unpriced)}; "
        "they stay barred from the portfolio until prices are loaded "
        "(portopt add-instrument)"
    )
    logger.warning("actions: %s", warning)
    return [warning]


def _check_capacity(session: Session, mandate: Any) -> list[str]:
    """One warning when the allowlist is shorter than the book needs names.

    A fully invested long-only book under a per-name cap ``c`` and a budget ``b`` needs
    at least ``ceil(b / c)`` names; fewer leaves the optimizer infeasible, and its own
    advice to "widen the universe" contradicts the allowlist. The cap is the active
    profile's effective ceiling (the K&E position cap included). Nothing is said without
    an allowlist or a readable profile, and the allowlist counts names before the
    resolver bars any, so this is a lower bound on the shortfall.
    """
    tickers = _normalised_tickers(mandate.eligible_tickers)
    if not tickers:
        return []
    from pydantic import ValidationError

    from fund.audit.mifid_repository import MifidProfileRepository
    from fund.schemas.constraint_set import ConstraintSet

    profile = MifidProfileRepository(session).get_active(
        uuid.UUID(mandate.portfolio_id)
    )
    if profile is None:
        return []
    try:
        bounds = ConstraintSet.model_validate(profile.constraint_set).effective_bounds()
    except ValidationError:
        return []
    if bounds.max_weights <= 0:
        return []
    needed = math.ceil(bounds.budget / bounds.max_weights - _CAPACITY_EPS)
    if len(tickers) >= needed:
        return []
    warning = (
        f"{len(tickers)} eligible tickers cannot fill the book: a "
        f"{bounds.max_weights * 100:g}% per-name cap needs at least {needed}; "
        "runs will fail until the allowlist is widened"
    )
    logger.warning("actions: %s", warning)
    return [warning]


def _check_mandate(session: Session, mandate: Any) -> tuple[Any, list[str]]:
    """Canonicalise the benchmark and collect every warning a mandate save reports."""
    checked, warnings = _check_benchmark(session, mandate)
    return checked, [
        *checked.stored_value_warnings(),
        *warnings,
        *_check_eligible(session, checked),
        *_check_capacity(session, checked),
    ]


def _sync_pins(session: Session, mandate: Any) -> None:
    """Make the portfolio's ``mandate:<id>`` pins equal its eligible tickers.

    Without the pins the weekly universe build can delist a hand-added instrument
    and the resolver would then bar it. Idempotent, so the save that every co-pilot
    directive triggers re-syncs harmlessly, and it only flushes: the caller owns the
    transaction. It writes no audit row of its own; the saved mandate JSON that the
    audit row carries already records ``eligible_tickers``.

    A save that loses a race for a pin row re-syncs once its competitor's rows are
    visible, rather than failing on the unique key.

    Known limits: a replayed idempotent action returns before reaching the save, so it
    does not re-sync; code that calls ``MandateRepository.upsert`` directly bypasses it.
    """
    from portopt_db.repositories.universe.pinned_instrument_repository import (
        PinnedInstrumentRepository,
    )
    from sqlalchemy.exc import IntegrityError

    source = f"mandate:{uuid.UUID(mandate.portfolio_id)}"
    tickers = _normalised_tickers(mandate.eligible_tickers)
    repo = PinnedInstrumentRepository(session)
    try:
        with session.begin_nested():
            repo.replace_pins(source, tickers)
    except IntegrityError:
        # A concurrent save inserted the same pin between our read and our insert.
        # Its rows are visible now, so the second pass has only the difference left.
        repo.replace_pins(source, tickers)


def _with_warnings(message: str, warnings: list[str]) -> str:
    return "; ".join([message, *(f"warning: {w}" for w in warnings)])


def _apply_mandate_edit(
    *,
    session: Session,
    portfolio_id: uuid.UUID | None,
    mandate: Any | None,
    actor: str,
    source: str | None,
    prev_value: Any | None,
    idempotency_key: str | None,
    rationale: str | None,
) -> ActionResult:
    """Upsert the run-policy mandate (persisted) and log an unflagged edit row.

    ``mandate`` is a ``fund.schemas.mandate.PortfolioMandate`` — the repo (imported
    from its submodule, never the ``fund.audit`` root) owns the DB write via its
    non-committing ``upsert``; the new value logged is the mandate's JSON form.
    ``prev_value`` is the mandate JSON the edit was built from: when it is a mapping
    the save is refused (``MandateConflictError``) if the stored mandate has moved
    since, rather than overwriting a change the caller never saw.
    """
    if mandate is None:
        raise ValueError("'mandate_edit' requires a mandate")
    from fund.audit.mandate_repository import MandateRepository

    checked, warnings = _check_mandate(session, mandate)
    MandateRepository(session).upsert(
        checked, expected=prev_value if isinstance(prev_value, Mapping) else None
    )
    _sync_pins(session, checked)
    pid = portfolio_id if portfolio_id is not None else uuid.UUID(checked.portfolio_id)
    row = _append_audit(
        session,
        action="mandate_edit",
        run_id=None,
        portfolio_id=pid,
        actor=actor,
        target="run_policy",
        prev_value=prev_value,
        new_value=checked.model_dump(mode="json"),
        source=source,
        override_flag=False,
        suitability_flag=False,
        idempotency_key=idempotency_key,
        rationale=rationale,
    )
    return ActionResult(
        action="mandate_edit",
        run_id=None,
        portfolio_id=pid,
        audit_id=row.id,
        message=_with_warnings(f"settings updated for {pid}", warnings),
        detail={"warnings": warnings} if warnings else None,
    )


def _apply_guardrail_override(
    *,
    session: Session,
    portfolio_id: uuid.UUID | None,
    target: str | None,
    prev_value: Any | None,
    new_value: Any | None,
    actor: str,
    source: str | None,
    override_flag: bool,
    suitability_flag: bool,
    idempotency_key: str | None,
    rationale: str | None,
) -> ActionResult:
    """Log a guardrail touch — **audit-only** this phase (no enforcement, no persist).

    The caller decides whether the proposed value sits past the risk-limit band
    (see :func:`is_within_suitability_band`) and passes the ⚑/⚠ flags; this just records
    the prev/new value on an immutable row. Live enforcement is ``03-copilot``.
    """
    row = _append_audit(
        session,
        action="guardrail_override",
        run_id=None,
        portfolio_id=portfolio_id,
        actor=actor,
        target=target,
        prev_value=prev_value,
        new_value=new_value,
        source=source,
        override_flag=override_flag,
        suitability_flag=suitability_flag,
        idempotency_key=idempotency_key,
        rationale=rationale,
    )
    flagged = " ⚠ override" if suitability_flag else ""
    return ActionResult(
        action="guardrail_override",
        run_id=None,
        portfolio_id=portfolio_id,
        audit_id=row.id,
        message=f"risk-limit override {target} logged{flagged}",
    )


def _apply_new_portfolio(
    *,
    session: Session,
    portfolio_id: uuid.UUID | None,
    mandate: Any | None,
    actor: str,
    source: str | None,
    idempotency_key: str | None,
    rationale: str | None,
) -> ActionResult:
    """Create a portfolio by upserting its initial run-policy mandate + logging it.

    The onboarding entry point: a fresh portfolio exists once it carries a mandate (the
    roster reads ``list_portfolios``, which unions mandate rows). ``mandate`` is a
    ``fund.schemas.mandate.PortfolioMandate``; the repo (imported from its submodule,
    never the ``fund.audit`` root) owns the write via its non-committing ``upsert``.
    """
    if mandate is None:
        raise ValueError("'new_portfolio' requires a mandate")
    from fund.audit.mandate_repository import MandateRepository

    checked, warnings = _check_mandate(session, mandate)
    MandateRepository(session).upsert(checked)
    _sync_pins(session, checked)
    pid = portfolio_id if portfolio_id is not None else uuid.UUID(checked.portfolio_id)
    row = _append_audit(
        session,
        action="new_portfolio",
        run_id=None,
        portfolio_id=pid,
        actor=actor,
        target="portfolio",
        new_value=checked.model_dump(mode="json"),
        source=source,
        override_flag=False,
        suitability_flag=False,
        idempotency_key=idempotency_key,
        rationale=rationale,
    )
    return ActionResult(
        action="new_portfolio",
        run_id=None,
        portfolio_id=pid,
        audit_id=row.id,
        message=_with_warnings(f"portfolio {pid} created", warnings),
        detail={"warnings": warnings} if warnings else None,
    )


def _apply_profile(
    *,
    session: Session,
    portfolio_id: uuid.UUID | None,
    questionnaire: Any | None,
    model: Any | None,
    fallback: Any | None,
    checkpointer: Any | None,
    store: Any | None,
    base_currency: str | None,
    asof: dt.date | None,
    actor: str,
    source: str | None,
    idempotency_key: str | None,
    rationale: str | None,
    config: FundConfig,
) -> ActionResult:
    """Drive the MiFID profiler to its ``save_profile`` gate, then log the run.

    Invocation-only over ``run_profiler`` (no API change): it normalises the
    ``questionnaire`` into typed answers, derives the ``ConstraintSet`` /
    ``SuitabilityAssessment``, and pauses at the always-confirm gate — approving it
    later (through ``apply_action("approve", ...)``) persists the profile and caches
    the active set. The agent stack is imported here, never at module scope.

    Inputs that block the profile (ESG exclusions covering every sector) do not raise:
    the blocked run is audited and returned as an :class:`ActionResult` whose
    ``detail`` is ``{"blocked": True, "reason": ...}``.

    Raises:
        ValueError: ``portfolio_id`` is missing.
        RuntimeError: The profiler ended without pausing at the gate, so there is
            nothing to approve (the run is finalised ``incomplete``).
    """
    if portfolio_id is None:
        raise ValueError("'profile' requires a portfolio_id")
    from fund.agents.profiler import SuitabilityBreachError, run_profiler

    try:
        run = run_profiler(
            model,
            questionnaire,
            portfolio_id=portfolio_id,
            session=session,
            checkpointer=checkpointer,
            store=store,
            base_currency=base_currency,
            asof=asof,
            fallback=fallback,
            config=config,
        )
    except SuitabilityBreachError as exc:
        # A hard breach is a terminal business outcome, not a failure: returning (not
        # raising) lets the caller commit the blocked run and this audit row, which
        # an exception would roll back with the rest of the transaction.
        row = _append_audit(
            session,
            action="profile",
            run_id=exc.run_id,
            portfolio_id=portfolio_id,
            actor=actor,
            target="mifid_profile",
            new_value={"outcome": "blocked", "reason": str(exc)},
            source=source,
            override_flag=False,
            suitability_flag=True,
            idempotency_key=idempotency_key,
            rationale=rationale,
        )
        return ActionResult(
            action="profile",
            run_id=exc.run_id,
            portfolio_id=portfolio_id,
            audit_id=row.id,
            message=f"inputs blocked: {exc}",
            detail={"blocked": True, "reason": str(exc)},
        )
    if run.interrupt is None:
        raise RuntimeError(
            f"inputs run {run.run_id} ended without reaching the approval gate; "
            "no inputs were saved and there is nothing to approve"
        )
    row = _append_audit(
        session,
        action="profile",
        run_id=run.run_id,
        portfolio_id=portfolio_id,
        actor=actor,
        target="mifid_profile",
        source=source,
        override_flag=False,
        suitability_flag=False,
        idempotency_key=idempotency_key,
        rationale=rationale,
    )
    return ActionResult(
        action="profile",
        run_id=run.run_id,
        portfolio_id=portfolio_id,
        audit_id=row.id,
        message=f"inputs run {run.run_id} awaiting approval",
    )


def append_run_audit(
    session: Session,
    *,
    run_id: uuid.UUID,
    portfolio_id: uuid.UUID | None,
    actor: str = "human",
    source: str | None = None,
    idempotency_key: str | None = None,
    rationale: str | None = None,
) -> HumanAuditLog:
    """Append the ``human_audit_log`` ``run`` row for a rebalance a human launched.

    The blocking ``run`` action and the live-streamed round (which drives
    ``stream_fund`` itself so it can push each step to the timeline) both record the
    request through this one row shape, so the Audit view shows who triggered a round
    whichever launchpad they used. No commit (the caller owns the transaction).

    Args:
        session: The round's session; the row joins its transaction.
        run_id: The run the round opened.
        portfolio_id: The portfolio the round rebalanced.
        actor: Who launched the round.
        source: Provenance tag recorded with the row.
        idempotency_key: Dedup key; a repeat returns the first row.
        rationale: Free-text reason recorded with the action.

    Returns:
        The flushed audit row.
    """
    return _append_audit(
        session,
        action="run",
        run_id=run_id,
        portfolio_id=portfolio_id,
        actor=actor,
        target="rebalance",
        source=source,
        override_flag=False,
        suitability_flag=False,
        idempotency_key=idempotency_key,
        rationale=rationale,
    )


def _apply_run(
    *,
    session: Session,
    portfolio_id: uuid.UUID | None,
    mandate: Any | None,
    model: Any | None,
    fallback: Any | None,
    checkpointer: Any | None,
    store: Any | None,
    asof: dt.date | None,
    actor: str,
    source: str | None,
    idempotency_key: str | None,
    rationale: str | None,
    config: FundConfig,
) -> ActionResult:
    """Drive one paper rebalance to the ``place_orders`` gate, then log the run.

    Invocation-only over ``run_fund`` (no API change): it resolves the portfolio's
    active ``ConstraintSet`` from the Store (a missing one raises ``RuntimeError`` —
    the portfolio must be profiled first), runs the PM pipeline, and pauses at the
    HITL gate for approval. A pipeline that ends before the gate finalises
    ``incomplete``; the returned ``detail["status"]`` tells the two apart. The agent
    stack is imported here, never at module scope.
    """
    if portfolio_id is None:
        raise ValueError("'run' requires a portfolio_id")
    if mandate is None:
        raise ValueError("'run' requires a mandate")
    from fund import observe
    from fund.agents.graph import run_fund

    run = run_fund(
        model,
        mandate,
        portfolio_id=portfolio_id,
        asof=asof if asof is not None else observe.default_decision_bar(session),
        session=session,
        checkpointer=checkpointer,
        store=store,
        fallback=fallback,
        config=config,
    )
    # ``run_fund`` itself rejects a round whose scope froze before the gate opened; a
    # freeze that lands after it returned a paused run is caught by the second check.
    halted = run.status == "rejected" or (
        run.status == "paused" and halt_run_if_frozen(session, run.run_id, portfolio_id)
    )
    row = append_run_audit(
        session,
        run_id=run.run_id,
        portfolio_id=portfolio_id,
        actor=actor,
        source=source,
        idempotency_key=idempotency_key,
        rationale=rationale,
    )
    outcome = "awaiting approval" if run.status == "paused" else "no ticket to approve"
    status = "rejected" if halted else run.status
    return ActionResult(
        action="run",
        run_id=run.run_id,
        portfolio_id=portfolio_id,
        audit_id=row.id,
        message=(
            f"run {run.run_id} rejected: autonomy was frozen while it ran"
            if halted
            else f"run {run.run_id} {run.status} ({outcome})"
        ),
        detail={"status": status},
    )


# RiskToleranceBand ordered least→most risk-tolerant. The active SuitabilityAssessment's
# band is the ceiling the saved inputs set; an edit to a *riskier* band is the override
# we flag (moving below the ceiling only takes less risk, so it is never flagged).
_BAND_RANK = {
    "defensive": 0,
    "conservative": 1,
    "balanced": 2,
    "growth": 3,
    "aggressive": 4,
}


def _submit_data_job(
    session: Session, name: str, arguments: Any | None, requested_by: str
) -> tuple[dict[str, object], uuid.UUID]:
    """Check a data job's arguments and queue its request; return both.

    Raises:
        ValueError: The job or its arguments are refused, or a request for the job
            is already pending or running; nothing is written then.
    """
    from portopt_db.data_job_requests import RequestAlreadyActiveError
    from portopt_db.data_jobs import DataJobError, validate_args
    from portopt_db.repositories.jobs.data_job_request_repository import (
        DataJobRequestRepository,
    )

    try:
        checked = validate_args(name, {} if arguments is None else arguments)
        request_id = DataJobRequestRepository(session).submit(
            name, checked, requested_by=requested_by
        )
    except (DataJobError, RequestAlreadyActiveError) as refusal:
        raise ValueError(str(refusal)) from None
    return checked, request_id


def _apply_data_job(
    *,
    session: Session,
    target: str | None,
    new_value: Any | None,
    actor: str,
    source: str | None,
    idempotency_key: str | None,
    rationale: str | None,
) -> ActionResult:
    """Leave a start request for an ingestion data job and log it.

    The cockpit does not own the scheduler, so the request is a pending
    ``background_jobs`` row its poller picks up. ``new_value``, the job's arguments,
    is checked before anything is written and the audit row records the checked
    mapping, so the log shows what the job runs with; an argument the user left out
    stays out (``yfinance`` ``workers`` has no default to inject). Neither the
    repository nor this function commits.

    Raises:
        ValueError: ``target`` is missing or names no data job, the arguments are not
            valid for it, or a request for it is already pending or running. No audit
            row is written then.
    """
    if target is None:
        raise ValueError("'data_job' requires a job name as its target")
    checked, request_id = _submit_data_job(session, target, new_value, actor)
    row = _append_audit(
        session,
        action="data_job",
        run_id=None,
        portfolio_id=None,
        actor=actor,
        target=target,
        new_value={"args": checked, "request_id": str(request_id)},
        source=source,
        override_flag=False,
        suitability_flag=False,
        idempotency_key=idempotency_key,
        rationale=rationale,
    )
    return ActionResult(
        action="data_job",
        run_id=None,
        portfolio_id=None,
        audit_id=row.id,
        message=f"{target} requested; the scheduler starts it within a few seconds",
        detail={"request_id": str(request_id)},
    )


def is_within_suitability_band(proposed_band: str, suitability_band: str) -> bool:
    """Whether a proposed risk band stays within the risk-limit ceiling.

    Args:
        proposed_band: The edited ``RiskToleranceBand`` value.
        suitability_band: The ``RiskToleranceBand`` value of the active saved inputs
            (the ceiling).

    Returns:
        ``True`` when ``proposed_band`` is no riskier than ``suitability_band``. An
        unrecognised band resolves toward *flagging*, not silence (the fail-safe
        direction): an unknown proposal is treated as most-risky and an unknown ceiling
        as most-restrictive, so a typo or an unmapped future band surfaces the override
        rather than hiding it.
    """
    return _BAND_RANK.get(proposed_band, max(_BAND_RANK.values())) <= _BAND_RANK.get(
        suitability_band, 0
    )


__all__ = [
    "ACTION_HANDLERS",
    "MODEL_FREE_ACTIONS",
    "ActionDeps",
    "ActionHandler",
    "ActionKind",
    "ActionPayload",
    "ActionRequest",
    "ActionResult",
    "ActionTarget",
    "GateMovedError",
    "append_run_audit",
    "apply_action",
    "halt_run_if_frozen",
    "is_within_suitability_band",
    "resolution_key",
    "resume_message",
]
