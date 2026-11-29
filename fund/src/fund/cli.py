"""Manual fund operating cycle: ``python -m fund.cli <command>``.

The complete headless human driver, mirroring ``ingestion/app/cli.py``. Every
command is a thin wrapper over :mod:`fund.observe` (the model-free read model),
:func:`fund.actions.apply_action` (the audited path for every human mutation, shared
with the TUI: it drives ``run_fund`` / ``run_profiler`` / ``resume_run`` and appends
the ``human_audit_log`` row), and the ``fund.audit`` repositories. The seven commands
span one cycle::

    mandate set|show   save / display a portfolio's settings (no model)
    profile            record your optimisation inputs up to their approval gate
    run                drive a paper rebalance to the place_orders gate, detach
    approve | reject   resume a paused run — profiler save_profile or rebalance
                       place_orders gate (save the inputs / ticket, or discard)
    status             runs + statuses + awaiting-HITL flag (no model)
    report             tabular audit of one run (no model)

plus ``nav-mark [--rebuild]``, the daily NAV mark run on demand (``--rebuild``
re-marks the whole history, e.g. after the NAV construction changes).

**Transactions:** each command owns its session — ``with get_session() as
session:`` — and commits (writes) or rolls back (reads); the repositories and
``apply_action`` never ``commit``, so an action and its audit row land together.
``run`` / ``profile`` / ``approve`` / ``reject`` also open the LangGraph persistence
via :func:`setup_langgraph` and **close its pool** in a ``finally`` (the caller owns
the pool's lifetime).

**Model:** ``profile`` / ``run`` / ``approve`` / ``reject`` build the chat model
lazily via :func:`build_primary`; a missing ``OLLAMA_API_KEY`` raises a clear
``RuntimeError`` surfaced as a non-zero exit. ``mandate`` / ``status`` / ``report``
build no model. Importing this module reads no environment (``load_project_env``
runs first, then the model/pool are built per command).
"""

from __future__ import annotations

# Load .env FIRST, before importing anything that reads settings at import time. An
# exported variable keeps precedence over the .env (see ``load_project_env``).
from fund.config import load_project_env

load_project_env()

import datetime as dt
import getpass
import logging
import sys
import uuid
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any, NoReturn

import typer
from portopt_db.models import AgentRun, PaperOrder

from fund import observe
from fund.actions import ActionResult, apply_action, resolution_key
from fund.agents.model import build_fallback, build_primary
from fund.audit import (
    AgentRunRepository,
    OrderRepository,
    setup_langgraph,
)
from fund.audit.orders_repository import weights_hash
from fund.config import settings, silence_http_request_logs
from fund.database import get_session
from fund.schemas.candidates import CANDIDATE_IDS, Candidate, ConstraintCheck
from fund.schemas.mandate import PortfolioMandate, RunTriggers

logger = logging.getLogger(__name__)

app = typer.Typer(
    add_completion=False,
    help="Manual fund operating cycle (headless human driver).",
)
mandate_app = typer.Typer(
    add_completion=False,
    help="Per-portfolio settings: capital, currency, drift band, gates, eligibility.",
)
app.add_typer(mandate_app, name="mandate")

# Provenance stamped on every audit row the CLI writes, so the Audit view tells a
# headless action from a TUI one.
_SOURCE = "cli"

# Module-level typer option (B008: a list-typed default must be a shared singleton,
# not an inline call); the gated-tool flag is identical for `mandate set` and `run`.
_INTERRUPT_ON = typer.Option(
    None, "--interrupt-on", help="Gated tool (repeatable); default place_orders."
)
_ELIGIBLE = typer.Option(
    None,
    "--eligible",
    help="Ticker the portfolio may hold (repeatable); replaces the list.",
)


# --- boot / exit / error helpers --------------------------------------------


def _boot() -> None:
    """Configure logging; the DB engine lazy-initialises on first session."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    )
    silence_http_request_logs()


def _exit(ok: bool) -> None:
    raise typer.Exit(code=0 if ok else 1)


def _fail(message: str) -> NoReturn:
    # typer.Exit subclasses RuntimeError, so a command that wraps this in
    # `except RuntimeError` must re-raise typer.Exit first or the handler re-reports
    # it as a second, empty "error: " line.
    typer.echo(f"error: {message}", err=True)
    raise typer.Exit(code=1)


def _uuid(value: str, *, label: str) -> uuid.UUID:
    try:
        return uuid.UUID(value)
    except (ValueError, AttributeError):
        _fail(f"invalid {label}: {value!r}")


def _parse_date(value: str) -> dt.date:
    try:
        return dt.date.fromisoformat(value)
    except (ValueError, TypeError):
        _fail(f"invalid date (expected YYYY-MM-DD): {value!r}")


def _build_model() -> Any:
    """Build the primary chat model, surfacing a missing key as a clean exit."""
    try:
        return build_primary(settings)
    except RuntimeError as exc:
        _fail(str(exc))


def _build_fallback() -> Any | None:
    """Build the model the subagents retry on, or ``None`` when it cannot be built.

    The retry model is a resilience extra: a command that already has its primary
    model must still run when only the fallback is unconfigured.
    """
    try:
        return build_fallback(settings)
    except RuntimeError as exc:
        logger.warning("no fallback model for this command: %s", exc)
        return None


def _actor() -> str:
    """The OS user driving the CLI, recorded as the audit actor."""
    try:
        return getpass.getuser()
    except (OSError, KeyError, ImportError):
        return "human"


def _check_drift(drift: float | None) -> None:
    """Reject a ``--drift`` outside ``(0, 2)``, e.g. ``5`` typed for "5%".

    The mandate schema enforces the same bound; checking here first gives a unit hint
    and fails before the model is built or the stored mandate is read.
    """
    limit = PortfolioMandate.MAX_DRIFT_L1
    if drift is not None and not 0 < drift < limit:
        _fail(
            f"invalid --drift {drift}: the L1 weight drift lies in (0, {limit:g}), "
            "so pass a fraction (0.05 for 5%)"
        )


def _to_decimal(capital: float) -> Decimal:
    try:
        return Decimal(str(capital))
    except (InvalidOperation, ValueError):
        _fail(f"invalid capital: {capital!r}")


# --- mandate construction ---------------------------------------------------


def _build_mandate(
    portfolio_id: uuid.UUID,
    existing: PortfolioMandate | None,
    *,
    capital: float | None,
    base_currency: str | None,
    drift: float | None,
    benchmark: str | None,
    interrupt_on: list[str] | None,
    eligible: list[str] | None = None,
    clear_eligible: bool = False,
) -> PortfolioMandate:
    """Merge CLI flags over any ``existing`` mandate into a new ``PortfolioMandate``."""
    if capital is not None:
        capital_val = _to_decimal(capital)
    elif existing is not None:
        capital_val = existing.capital
    else:
        _fail("--capital is required (no settings saved for this portfolio)")
    currency = base_currency or (existing.base_currency if existing else "EUR")
    drift_val = (
        drift
        if drift is not None
        else (existing.drift_l1_threshold if existing else 0.1)
    )
    benchmark_val = (
        benchmark
        if benchmark is not None
        else (existing.benchmark if existing else None)
    )
    gates = (
        tuple(interrupt_on)
        if interrupt_on
        else (existing.hitl_gates if existing else ("place_orders",))
    )
    triggers = existing.triggers if existing else RunTriggers(cron=True, drift=True)
    # The user saves these from the TUI and no CLI flag can express them, so a
    # rebuild that omitted them would silently erase the persisted source of truth.
    directives = existing.remembered_directives if existing else ()
    if clear_eligible:
        eligible_val: tuple[str, ...] = ()
    elif eligible:
        eligible_val = tuple(eligible)
    else:
        eligible_val = existing.eligible_tickers if existing else ()
    return PortfolioMandate(
        portfolio_id=str(portfolio_id),
        capital=capital_val,
        base_currency=currency,
        drift_l1_threshold=drift_val,
        hitl_gates=gates,
        triggers=triggers,
        benchmark=benchmark_val,
        remembered_directives=directives,
        eligible_tickers=eligible_val,
    )


def _echo_warnings(result: ActionResult) -> None:
    """Print the warnings an action attached to its result, if any."""
    for warning in (result.detail or {}).get("warnings", ()):
        typer.echo(f"warning: {warning}", err=True)


def _save_mandate(
    session: Any,
    portfolio_id: uuid.UUID,
    existing: PortfolioMandate | None,
    mandate: PortfolioMandate,
) -> ActionResult:
    """Persist ``mandate`` through the audited action path (no commit)."""
    return apply_action(
        "mandate_edit" if existing is not None else "new_portfolio",
        session=session,
        portfolio_id=portfolio_id,
        mandate=mandate,
        prev_value=existing.model_dump(mode="json") if existing is not None else None,
        actor=_actor(),
        source=_SOURCE,
    )


# --- mandate set|show -------------------------------------------------------


@mandate_app.command("set")
def mandate_set(
    portfolio_id: str = typer.Argument(..., help="Portfolio UUID."),
    capital: float | None = typer.Option(
        None, "--capital", help="Positive notional; required for a new portfolio."
    ),
    base_currency: str | None = typer.Option(
        None, "--base-currency", help="ISO-4217 code; default EUR for a new portfolio."
    ),
    drift: float | None = typer.Option(
        None,
        "--drift",
        help="L1 drift threshold in (0, 2), 0.05 = 5%; default 0.1 when new.",
    ),
    benchmark: str | None = typer.Option(
        None, "--benchmark", help="Tracking benchmark."
    ),
    interrupt_on: list[str] | None = _INTERRUPT_ON,
    eligible: list[str] | None = _ELIGIBLE,
    clear_eligible: bool = typer.Option(
        False, "--clear-eligible", help="Remove the allowlist (unrestricted)."
    ),
) -> None:
    """Save a portfolio's settings (one row per portfolio).

    Only the flags given are changed on existing settings; everything else
    (triggers, gates, benchmark, saved instructions, eligible tickers) is carried
    over. ``--eligible`` (repeatable) replaces the allowlist of instruments the
    portfolio may hold; ``--clear-eligible`` empties it, meaning unrestricted.
    """
    _boot()
    pid = _uuid(portfolio_id, label="portfolio id")
    _check_drift(drift)
    if eligible and clear_eligible:
        _fail("--eligible and --clear-eligible are mutually exclusive")
    try:
        with get_session() as session:
            existing = observe.get_mandate(session, pid)
            mandate = _build_mandate(
                pid,
                existing,
                capital=capital,
                base_currency=base_currency,
                drift=drift,
                benchmark=benchmark,
                interrupt_on=interrupt_on,
                eligible=eligible,
                clear_eligible=clear_eligible,
            )
            saved = _save_mandate(session, pid, existing, mandate)
            session.commit()
    except ValueError as exc:  # e.g. the base currency is locked by ledger history
        _fail(str(exc))
    typer.echo(f"settings saved for portfolio {pid}")
    _echo_warnings(saved)
    _exit(True)


@mandate_app.command("show")
def mandate_show(
    portfolio_id: str = typer.Argument(..., help="Portfolio UUID."),
) -> None:
    """Display a portfolio's saved settings."""
    _boot()
    pid = _uuid(portfolio_id, label="portfolio id")
    with get_session() as session:
        mandate = observe.get_mandate(session, pid)
        session.rollback()
    if mandate is None:
        _fail(f"no settings for portfolio {pid}")
    typer.echo(
        "\n".join(
            [
                f"portfolio:  {mandate.portfolio_id}",
                f"capital:    {mandate.capital} {mandate.base_currency}",
                f"drift_l1:   {mandate.drift_l1_threshold}",
                f"benchmark:  {mandate.benchmark or '-'}",
                f"hitl_gates: {', '.join(mandate.hitl_gates)}",
                f"eligible:   {', '.join(mandate.eligible_tickers) or '-'}",
            ]
        )
    )
    for warning in mandate.stored_value_warnings():
        typer.echo(f"warning: {warning}", err=True)
    _exit(True)


# --- profile ----------------------------------------------------------------


def _read_answers(answers: str | None, answers_file: str | None) -> str:
    """The questionnaire text from exactly one of ``--answers`` / ``--answers-file``.

    ``--answers-file -`` reads stdin. The file route exists because an argv value is
    visible in shell history and to every local user through the process list.
    """
    if answers is not None:
        if answers_file is not None:
            _fail("pass only one of --answers or --answers-file")
        return answers
    if answers_file is None:
        _fail("pass exactly one of --answers or --answers-file")
    try:
        text = (
            sys.stdin.read()
            if answers_file == "-"
            else Path(answers_file).read_text(encoding="utf-8")
        )
    except (OSError, UnicodeDecodeError) as exc:
        _fail(f"cannot read --answers-file: {exc}")
    text = text.strip()
    if not text:
        _fail("--answers-file is empty")
    return text


@app.command()
def profile(
    portfolio_id: str = typer.Argument(..., help="Portfolio UUID."),
    answers: str | None = typer.Option(
        None,
        "--answers",
        help=(
            "Your optimisation inputs as free text (read by the LLM), or a "
            "MiFIDAnswers JSON used verbatim with no LLM extraction. Visible in "
            "shell history and the process list; prefer --answers-file."
        ),
    ),
    answers_file: str | None = typer.Option(
        None,
        "--answers-file",
        help="File holding the answers, in the same forms; '-' reads stdin.",
    ),
    base_currency: str | None = typer.Option(None, "--base-currency"),
    asof: str | None = typer.Option(None, "--asof", help="ISO date; default today."),
) -> None:
    """Record your optimisation inputs up to their approval gate, then detach.

    The answers are sent to the configured LLM provider.
    """
    _boot()
    pid = _uuid(portfolio_id, label="portfolio id")
    questionnaire = _read_answers(answers, answers_file)
    run_asof = _parse_date(asof) if asof else None
    model = _build_model()
    fallback = _build_fallback()
    persistence = setup_langgraph(settings)
    try:
        with get_session() as session:
            result = apply_action(
                "profile",
                session=session,
                portfolio_id=pid,
                questionnaire=questionnaire,
                model=model,
                fallback=fallback,
                checkpointer=persistence.saver,
                store=persistence.store,
                base_currency=base_currency,
                asof=run_asof,
                actor=_actor(),
                source=_SOURCE,
                config=settings,
            )
            session.commit()
    except typer.Exit:
        raise
    except (RuntimeError, ValueError, LookupError) as exc:
        _fail(str(exc))
    finally:
        persistence.pool.close()
    typer.echo(result.message)
    # A blocked profile is committed as a recorded outcome, but nothing is awaiting
    # approval, so a script must not read the exit as a successful profile.
    _exit(not (result.detail or {}).get("blocked"))


# --- run --------------------------------------------------------------------


@app.command()
def run(
    portfolio_id: str = typer.Argument(..., help="Portfolio UUID."),
    asof: str = typer.Option(..., "--asof", help="Decision bar (ISO date)."),
    capital: float | None = typer.Option(None, "--capital"),
    base_currency: str | None = typer.Option(None, "--base-currency"),
    drift: float | None = typer.Option(
        None, "--drift", help="L1 drift threshold in (0, 2), 0.05 = 5%."
    ),
    benchmark: str | None = typer.Option(None, "--benchmark"),
    interrupt_on: list[str] | None = _INTERRUPT_ON,
) -> None:
    """Resolve the portfolio's settings (flags override and save them), compute the
    candidate portfolios up to the ``place_orders`` gate, print the run id, and
    detach. Orders are paper tickets only; nothing is sent to a broker."""
    _boot()
    pid = _uuid(portfolio_id, label="portfolio id")
    run_asof = _parse_date(asof)
    _check_drift(drift)
    flags_given = (
        capital is not None
        or base_currency is not None
        or drift is not None
        or benchmark is not None
        or bool(interrupt_on)
    )
    model = _build_model()
    fallback = _build_fallback()
    persistence = setup_langgraph(settings)
    try:
        with get_session() as session:
            existing = observe.get_mandate(session, pid)
            if existing is None and capital is None:
                _fail(
                    f"no settings for portfolio {pid}; run "
                    f"'portopt fund mandate set' first or pass --capital"
                )
            paused = AgentRunRepository(session).list_paused_runs(pid)
            if paused:
                # The scheduler skips such a portfolio too: a second round would
                # leave two approvable runs, and the older one can later overwrite
                # the newer holdings.
                ids = ", ".join(str(r.id) for r in paused)
                _fail(
                    f"portfolio {pid} already has a paused run awaiting a decision "
                    f"({ids}); 'portopt fund approve' or 'portopt fund reject' it "
                    f"before starting another"
                )
            if existing is not None and not flags_given:
                mandate = existing
            else:
                mandate = _build_mandate(
                    pid,
                    existing,
                    capital=capital,
                    base_currency=base_currency,
                    drift=drift,
                    benchmark=benchmark,
                    interrupt_on=interrupt_on,
                )
                saved = _save_mandate(session, pid, existing, mandate)
                _echo_warnings(saved)
            result = apply_action(
                "run",
                session=session,
                portfolio_id=pid,
                mandate=mandate,
                asof=run_asof,
                model=model,
                fallback=fallback,
                checkpointer=persistence.saver,
                store=persistence.store,
                actor=_actor(),
                source=_SOURCE,
                config=settings,
            )
            session.commit()
    except typer.Exit:
        raise
    except (RuntimeError, ValueError, LookupError) as exc:
        _fail(str(exc))
    finally:
        persistence.pool.close()
    typer.echo(result.message)
    # A run that finalised without a gate left nothing to approve; a cron caller
    # must be able to tell that from a successful pause.
    _exit((result.detail or {}).get("status") == "paused")


# --- approve / reject -------------------------------------------------------


def _resume(run_id: str, decision: str, candidate_id: str | None = None) -> None:
    """Shared driver for ``approve`` / ``reject``: rebuild-to-resume a paused run.

    ``resume_run`` dispatches on the run's gate — a profiler ``save_profile`` run
    resumes via ``resume_profiler``, a rebalance ``place_orders`` run via
    ``resume_fund`` — so one command drives either HITL gate. ``candidate_id`` is
    the candidate an approve of a rebalance gate places; a refused id fails the
    command and leaves the gate open.
    """
    _boot()
    rid = _uuid(run_id, label="run id")
    model = _build_model()
    fallback = _build_fallback()
    persistence = setup_langgraph(settings)
    try:
        with get_session() as session:
            result = apply_action(
                decision,
                session=session,
                run_id=rid,
                checkpointer=persistence.saver,
                store=persistence.store,
                model=model,
                fallback=fallback,
                actor=_actor(),
                source=_SOURCE,
                idempotency_key=resolution_key(
                    session, persistence.saver, rid, decision
                ),
                config=settings,
                candidate_id=candidate_id,
            )
            session.commit()
            ticketed = _approve_ticketed(session, rid, decision)
    except typer.Exit:
        raise
    except (RuntimeError, ValueError, LookupError) as exc:
        _fail(str(exc))
    finally:
        persistence.pool.close()
    typer.echo(result.message)
    # An approve that placed no ticket is a failed approve for a script driving this.
    _exit(ticketed)


def _approve_ticketed(session: Any, run_id: uuid.UUID, decision: str) -> bool:
    """Whether ``decision`` succeeded: an approve only if it placed a ticket."""
    if decision != "approve":
        return True
    run = AgentRunRepository(session).get_run(run_id)
    return run is not None and run.status == "completed"


@app.command()
def approve(
    run_id: str = typer.Argument(..., help="Paused run UUID."),
    candidate: str | None = typer.Option(
        None,
        "--candidate",
        help=(
            f"The candidate to place, one of {', '.join(CANDIDATE_IDS)}. Required "
            "to approve a rebalance gate (there is no default); refused for an "
            "inputs (profile) gate."
        ),
    ),
) -> None:
    """Approve a paused run: place the named candidate's paper ticket and finalise it.

    A rebalance gate shows four candidate portfolios and you name the one placed
    with ``--candidate``; an inputs (profile) gate is approved without one.
    """
    _resume(run_id, "approve", candidate_id=candidate)


@app.command()
def reject(run_id: str = typer.Argument(..., help="Paused run UUID.")) -> None:
    """Reject a paused run: place no order and finalise it rejected."""
    _resume(run_id, "reject")


# --- status / report --------------------------------------------------------


@app.command()
def status(
    portfolio_id: str | None = typer.Argument(
        None, help="Portfolio UUID; omit for the global paused queue."
    ),
) -> None:
    """Show runs + statuses + awaiting-HITL flag (no model)."""
    _boot()
    lines: list[str] = []
    with get_session() as session:
        if portfolio_id is None:
            for r in AgentRunRepository(session).list_paused_runs():
                lines.append(
                    f"{r.id}\t{r.status}\tportfolio={r.portfolio_id}\tasof={r.asof}"
                )
        else:
            pid = _uuid(portfolio_id, label="portfolio id")
            for s in observe.list_portfolio_runs(session, pid):
                lines.append(
                    f"{s.run_id}\t{s.status}\tasof={s.asof}"
                    f"\tweights={s.n_weights}\thitl={s.awaiting_hitl}"
                )
        session.rollback()
    typer.echo("\n".join(lines) if lines else "(no runs)")
    _exit(True)


def _run_ticket(session: Any, run: AgentRun) -> PaperOrder | None:
    """The paper ticket ``run``'s approval placed or reused, else ``None``.

    ``paper_orders`` carries no run id, so the ticket is found by the same
    ``(portfolio, asof, weights_hash)`` key ``place_orders`` writes. Only a completed
    run has one: a paused, rejected or incomplete run placed nothing, whatever the
    portfolio's newest ticket is.
    """
    if run.status != "completed" or not run.weights or run.portfolio_id is None:
        return None
    return OrderRepository(session).get_by_key(
        portfolio_id=run.portfolio_id,
        asof=run.asof,
        weights_hash=weights_hash(run.weights),
    )


def _report_metric_lines(run: AgentRun) -> list[str]:
    """The ``metrics:`` line of the run's own user choice, or nothing."""
    metrics = observe.run_metrics(run)
    if not metrics:
        return []
    return ["metrics: " + ", ".join(f"{k}={v:.4f}" for k, v in sorted(metrics.items()))]


# The candidate measures in the order every row prints them.
_CANDIDATE_MEASURES = (
    "annualized_volatility",
    "cvar_95",
    "largest_position",
    "n_positions",
    "turnover",
)
_NO_VALUE = "—"


def _report_candidate_lines(session: Any, run: AgentRun) -> list[str]:
    """The run's candidate set as report lines, then the user's choice.

    One row per candidate in the id order the set holds, never re-sorted, each with
    the same columns: id, label, feasibility or its breaches, the five neutral
    measures and the constraint check. The choice line follows only once the user
    has chosen; nothing is listed for a run without a set (a profile run).

    Args:
        session: A read-only session.
        run: The run being reported, with its ``decisions`` loaded.

    Returns:
        The heading, the rows and, when a choice is in force, the choice line.
    """
    candidate_set = observe.candidate_set(session, run.id)
    if candidate_set is None:
        return []
    lines = ["candidates (listed by id; you choose):"]
    lines.extend(_candidate_line(candidate) for candidate in candidate_set.candidates)
    choice = _adviser_choice(run)
    if choice is not None:
        lines.append(f"chosen by you: {choice}")
    return lines


def _candidate_line(candidate: Candidate) -> str:
    """One report row for ``candidate``; a dash stands for a measure it lacks."""
    from fund.agents.toolsets import describe_breaches

    status = (
        "feasible"
        if candidate.feasible
        else f"infeasible: {describe_breaches(list(candidate.breaches))}"
    )
    values = candidate.metrics.model_dump() if candidate.metrics else {}
    measures = "  ".join(
        f"{name}={_measure(values.get(name))}" for name in _CANDIDATE_MEASURES
    )
    return (
        f"  {candidate.candidate_id}  {candidate.label}  {status}  {measures}  "
        f"check={_check_verdict(candidate.constraint_check)}"
    )


def _measure(value: float | int | None) -> str:
    if value is None:
        return _NO_VALUE
    return str(value) if isinstance(value, int) else f"{value:.4f}"


def _check_verdict(check: ConstraintCheck | None) -> str:
    if check is None:
        return _NO_VALUE
    if check.passed:
        return "passed"
    return f"failed ({len(check.violations)} violations)"


def _adviser_choice(run: AgentRun) -> str | None:
    """The candidate the user chose, ``edited weights`` for an edit, or ``None``."""
    from fund.audit.repository import EDIT_DECISION, current_adviser_choice

    choice = current_adviser_choice(list(run.decisions))
    if choice is None:
        return None
    hitl = choice.hitl_decision or {}
    if hitl.get("decision") == EDIT_DECISION:
        return "edited weights (no candidate)"
    return observe.selected_candidate_id(run)


@app.command()
def report(run_id: str = typer.Argument(..., help="Run UUID.")) -> None:
    """Tabular audit of one run: settings, weights, candidates, ticket, decisions.

    The candidates are listed by id with neutral measures, followed by the one you
    chose once a choice exists.
    """
    _boot()
    rid = _uuid(run_id, label="run id")
    lines: list[str] = []
    with get_session() as session:
        run = AgentRunRepository(session).get_run(rid)
        if run is None:
            _fail(f"no run {rid}")
        lines.append(f"run {run.id}  status={run.status}  asof={run.asof}")
        if run.weights:
            lines.append("weights:")
            lines.extend(
                f"  {ticker}: {weight:.4f}"
                for ticker, weight in sorted(run.weights.items())
            )
        pid = run.portfolio_id
        if pid is not None:
            mandate = observe.get_mandate(session, pid)
            if mandate is not None:
                # Runs do not snapshot their mandate, so only the live one can be shown.
                lines.append(
                    f"current settings: capital={mandate.capital} "
                    f"{mandate.base_currency} drift={mandate.drift_l1_threshold}"
                )
            lines.extend(_report_metric_lines(run))
            lines.extend(_report_candidate_lines(session, run))
            ticket = _run_ticket(session, run)
            if ticket is not None:
                lines.append(
                    f"ticket {ticket.id}  status={ticket.status}  "
                    f"notional={ticket.notional}"
                )
            else:
                lines.append("no ticket for this run")
        lines.append("decisions:")
        for d in run.decisions:
            hitl = f"  hitl={d.hitl_decision}" if d.hitl_decision else ""
            lines.append(f"  [{d.decision_index}] {d.agent}/{d.step}{hitl}")
        session.rollback()
    typer.echo("\n".join(lines))
    _exit(True)


# --- nav-mark ---------------------------------------------------------------


@app.command("nav-mark")
def nav_mark(
    rebuild: bool = typer.Option(
        False,
        "--rebuild",
        help="Re-mark every portfolio from its first fill, overwriting stored NAV.",
    ),
) -> None:
    """Mark every active portfolio's NAV into ``nav_history`` now (no model).

    The daily scheduler step, run by hand. ``--rebuild`` re-emits the whole series
    rather than the recent window: use it once when the NAV construction changes, so
    rows persisted under the old scale do not sit beside the new ones.
    """
    _boot()
    from fund.scheduler import run_nav_mark

    _exit(run_nav_mark(full=rebuild))


if __name__ == "__main__":
    app()
