"""Manual ingestion runs: ``python -m app.cli <command>``.

Every step command runs the same step function the scheduler runs, through the
same ``BackgroundJobService`` lifecycle — so a manual run claims a job slot,
writes heartbeats, lands in ``background_jobs``, and is refused if the scheduler
is already running that step. Two commands claim no slot because they work on a
bounded input in seconds: ``add-instrument`` (one ticker) and
``daily-events --backfill``.

    python -m app.cli daily                       # full daily pipeline
    python -m app.cli refetch-all                 # universe + yfinance + fred
    python -m app.cli universe                    # instrument universe rebuild (yfinance)
    python -m app.cli yfinance --mode full --period 5y
    python -m app.cli fx                           # daily FX rates into fx_rates
    python -m app.cli fred
    python -m app.cli news
    python -m app.cli market-structure             # sector/industry rollups
    python -m app.cli calendars                    # earnings/IPO/splits/economic
    python -m app.cli market-summary               # regional market summaries
    python -m app.cli options                      # full option chains
    python -m app.cli add-instrument VWCE.DE --asset-class equity --pin
    python -m app.cli daily-events                  # today's market_journal digest
    python -m app.cli daily-events --backfill 2026-01-01:2026-09-30

Single-step commands exit non-zero when the step did not complete, so shell
drivers can gate on them. The composite commands (``daily``, ``refetch-all``)
apply their own internal gating and always exit 0 — read the logs or
``background_jobs`` for per-step outcomes.
"""

from __future__ import annotations

# Load environment variables FIRST, before any other import reads them. The search
# starts at the working directory: from this file it would reach a stale
# ingestion/.env before the checkout's own .env.
from dotenv import find_dotenv, load_dotenv

load_dotenv(find_dotenv(usecwd=True))

import importlib
import logging
import os
import sys
from collections.abc import Callable, Mapping
from contextlib import suppress
from enum import Enum
from pathlib import Path
from typing import NoReturn

import typer
from typer.models import CommandInfo

from app.config import settings
from app.data_detach import report_database_unreachable, request_detached
from app.database import init_db
from app.setup import terms
from app.utils.log_redaction import install_secret_redaction

logger = logging.getLogger(__name__)

_OPEN_THE_APP = "Open the app: optimizer"
_DETACH_HELP = "Start the job in the scheduler and return."
_TYPED_ON_THE_COMMAND_LINE = "COMMANDLINE"

app = typer.Typer(
    add_completion=False,
    invoke_without_command=True,
    help="Run the stack, the data-ingestion steps and the fund commands.",
    # The cockpit is a separate program, so no command in the panels leads to it.
    epilog=_OPEN_THE_APP,
)

# The three groups `portopt --help` shows; a command with no panel would fall into
# an unlabelled default group, which the panel test forbids.
_STACK_PANEL = "Stack"
_DATA_PANEL = "Data"
_FUND_PANEL = "Fund"
_PANEL_ORDER = (_STACK_PANEL, _DATA_PANEL, _FUND_PANEL)

_START_HERE = f"""\
portopt: market-data ingestion and the fund engine.

  First time:   portopt setup
  {_OPEN_THE_APP}
  All commands: portopt --help"""


@app.callback()
def _start_here(ctx: typer.Context) -> None:
    """Print where to start when `portopt` is run with no command.

    Does no booting (no logging, no database): it must answer instantly on a
    machine where nothing is set up yet, and it must leave every subcommand alone.
    """
    if ctx.invoked_subcommand is None:
        typer.echo(_START_HERE)
        raise typer.Exit(0)


class FetchMode(str, Enum):
    """yfinance fetch mode."""

    INCREMENTAL = "incremental"
    FULL = "full"


_LOG_FORMAT = "%(asctime)s - %(name)s - %(levelname)s - %(message)s"


def _boot() -> None:
    """Configure logging, yfinance and the DB engine — every command needs them."""
    from app.services.market_data.yfinance import configure_yfinance

    logging.basicConfig(level=_log_level(), format=_LOG_FORMAT)
    install_secret_redaction()
    configure_yfinance(log_level=settings.yfinance_log_level)
    init_db()


# The two loggers whose records carry the driver's first message line (it can name the
# host and port): the engine's session ERROR and initialisation failure, and the
# boot's own failure record. A `--detach` run prints one line, so these stay off the
# terminal unless LOG_LEVEL=DEBUG, set to diagnose, keeps everything.
_DETACH_QUIET_LOGGERS = ("app.database", "portopt_db.engine")

# Alembic logs at INFO every plugin it registers when first imported and the
# migration context of every state check, and the lifecycle commands do both on the
# operator's terminal. Their warnings and errors still show, and LOG_LEVEL=DEBUG,
# set to diagnose, keeps everything.
_LIBRARY_LOGGERS = ("alembic", "sqlalchemy.engine")


def _log_level() -> int:
    level: int = getattr(logging, settings.log_level.upper())
    return level


def _boot_detach_logging() -> None:
    """Configure the console for a ``--detach`` run: warnings only, no database noise.

    The request is one line, so the INFO notes of the boot and the driver text of a
    database fault stay off the terminal. ``LOG_LEVEL=DEBUG`` keeps every record. A
    logger's level hides a record without swallowing the exception behind it, so the
    circuit breaker still sees every fault.
    """
    level = _log_level()
    diagnosing = level <= logging.DEBUG
    logging.basicConfig(
        level=level if diagnosing else max(level, logging.WARNING),
        format=_LOG_FORMAT,
    )
    install_secret_redaction()
    if diagnosing:
        return
    for name in _DETACH_QUIET_LOGGERS:
        logging.getLogger(name).setLevel(logging.CRITICAL)


def _detach(name: str, request: Mapping[str, object]) -> bool:
    """Leave the scheduler a start request for ``name`` and report what became of it."""
    _boot_detach_logging()
    try:
        init_db()
    except Exception as exc:
        # In production init_db raises; in development it has already swallowed the
        # fault and the request below meets it again. Either way the person gets the
        # one fixed line, never the driver's text or a traceback.
        return report_database_unreachable(name, exc)
    return request_detached(name, request)


def _detach_or_boot(name: str, request: Mapping[str, object], *, detach: bool) -> None:
    """Hand a ``--detach`` run to the scheduler and exit, or boot for a local run.

    Args:
        name: The data job's CLI name.
        request: The arguments a detached request carries; unused for a local run.
        detach: Whether ``--detach`` was typed.

    Raises:
        typer.Exit: When ``detach`` is set, with status 0 if the scheduler started the
            job and 1 otherwise.
    """
    if detach:
        _exit(_detach(name, request))
    _boot()


def _quiet_library_logs() -> None:
    if _log_level() <= logging.DEBUG:
        return
    for name in _LIBRARY_LOGGERS:
        logging.getLogger(name).setLevel(logging.WARNING)


def _boot_lifecycle_logging() -> None:
    """Configure logging for ``setup`` and ``start`` before they import Alembic.

    One step, so the console handler never exists without the library loggers
    already held at WARNING (unless ``LOG_LEVEL`` is DEBUG); the daemons and
    ``migrate`` keep their own setup.
    """
    logging.basicConfig(level=_log_level())
    _quiet_library_logs()
    install_secret_redaction()


def _check_period(value: str) -> str:
    """Reject a period yfinance would answer with an empty frame, before booting."""
    from pydantic import ValidationError

    from app.schemas.market_data.yfinance_data import YFinanceFetchRequest

    try:
        YFinanceFetchRequest(period=value)
    except ValidationError as exc:
        raise typer.BadParameter(
            f"{value!r} is not a yfinance period (use e.g. 60d, 6mo, 5y, ytd, max)"
        ) from exc
    return value


def _exit(ok: bool) -> NoReturn:
    raise typer.Exit(code=0 if ok else 1)


@app.command(rich_help_panel=_DATA_PANEL)
def daily(
    detach: bool = typer.Option(False, "--detach", help=_DETACH_HELP),
) -> None:
    """Run the full daily pipeline: fx, yfinance, fred, news, digest."""
    _detach_or_boot("daily", {}, detach=detach)
    from app.services.jobs.scheduler import run_daily_pipeline

    run_daily_pipeline()


@app.command(name="refetch-all", rich_help_panel=_DATA_PANEL)
def refetch_all(
    detach: bool = typer.Option(False, "--detach", help=_DETACH_HELP),
) -> None:
    """Full rebuild: universe, then yfinance (5y), then FRED."""
    _detach_or_boot("refetch-all", {}, detach=detach)
    from app.services.jobs.scheduler import (
        run_fred_step,
        run_universe_build,
        run_weekly_refetch,
    )

    run_universe_build()
    run_weekly_refetch()
    run_fred_step(incremental=False)


@app.command(rich_help_panel=_DATA_PANEL)
def universe(
    detach: bool = typer.Option(False, "--detach", help=_DETACH_HELP),
) -> None:
    """Rebuild the instrument universe from the yfinance Screener (exchanges + instruments)."""
    _detach_or_boot("universe", {}, detach=detach)
    from app.services.jobs.scheduler import run_universe_step

    _exit(run_universe_step())


def _yfinance_request(
    ctx: typer.Context, mode: FetchMode, period: str, workers: int
) -> dict[str, object]:
    """Build the request ``yfinance --detach`` sends.

    ``workers`` joins it only when it was typed: the option's own default is this
    host's ``YFINANCE_FETCH_WORKERS``, which must not override the scheduler
    container's.
    """
    request: dict[str, object] = {"mode": mode.value, "period": period}
    source = ctx.get_parameter_source("workers")
    # Typer ships its own copy of click, whose ParameterSource is not the one
    # `click.core` exports, so an identity check against the latter never matches.
    if source is not None and source.name == _TYPED_ON_THE_COMMAND_LINE:
        request["workers"] = workers
    return request


@app.command(rich_help_panel=_DATA_PANEL)
def yfinance(
    ctx: typer.Context,
    mode: FetchMode = typer.Option(
        FetchMode.INCREMENTAL,
        help="'incremental' fetches only what is missing; 'full' re-downloads.",
    ),
    period: str = typer.Option(
        "5y",
        callback=_check_period,
        help=(
            "Minimum lookback window for mode=full; stored bars older than it "
            "are refetched too."
        ),
    ),
    workers: int = typer.Option(
        settings.yfinance_fetch_workers,
        min=1,
        max=16,
        help="Parallel fetch workers. 1 uses the serial path.",
    ),
    detach: bool = typer.Option(False, "--detach", help=_DETACH_HELP),
) -> None:
    """Fetch prices, fundamentals, holders, and news for every instrument."""
    _detach_or_boot(
        "yfinance", _yfinance_request(ctx, mode, period, workers), detach=detach
    )
    from app.services.jobs.scheduler import run_yfinance_step

    _exit(run_yfinance_step(mode=mode.value, period=period, workers=workers))


@app.command(rich_help_panel=_DATA_PANEL)
def fx(
    detach: bool = typer.Option(False, "--detach", help=_DETACH_HELP),
) -> None:
    """Fetch daily FX rates for the universe's currencies into fx_rates."""
    _detach_or_boot("fx", {}, detach=detach)
    from app.services.jobs.scheduler import run_fx_step

    _exit(run_fx_step())


@app.command(rich_help_panel=_DATA_PANEL)
def fred(
    incremental: bool = typer.Option(
        True,
        help=(
            "Re-fetch a trailing window behind the latest stored date (to pick "
            "up restated values) instead of the full history."
        ),
    ),
    detach: bool = typer.Option(False, "--detach", help=_DETACH_HELP),
) -> None:
    """Fetch FRED economic series into fred_observations."""
    _detach_or_boot("fred", {"incremental": incremental}, detach=detach)
    from app.services.jobs.scheduler import run_fred_step

    _exit(run_fred_step(incremental=incremental))


@app.command(rich_help_panel=_DATA_PANEL)
def news(
    detach: bool = typer.Option(False, "--detach", help=_DETACH_HELP),
) -> None:
    """Fetch macro news articles into macro_news."""
    _detach_or_boot("news", {}, detach=detach)
    from app.services.jobs.scheduler import run_news_step

    _exit(run_news_step())


@app.command(name="market-structure", rich_help_panel=_DATA_PANEL)
def market_structure(
    detach: bool = typer.Option(False, "--detach", help=_DETACH_HELP),
) -> None:
    """Fetch sector/industry rollups across regions into sector_* tables."""
    _detach_or_boot("market-structure", {}, detach=detach)
    from app.services.jobs.scheduler import run_market_structure_step

    _exit(run_market_structure_step())


@app.command(rich_help_panel=_DATA_PANEL)
def calendars(
    detach: bool = typer.Option(False, "--detach", help=_DETACH_HELP),
) -> None:
    """Fetch market-wide earnings/IPO/splits/economic calendars."""
    _detach_or_boot("calendars", {}, detach=detach)
    from app.services.jobs.scheduler import run_calendars_step

    _exit(run_calendars_step())


@app.command(name="market-summary", rich_help_panel=_DATA_PANEL)
def market_summary(
    detach: bool = typer.Option(False, "--detach", help=_DETACH_HELP),
) -> None:
    """Fetch regional market summaries into market_summaries."""
    _detach_or_boot("market-summary", {}, detach=detach)
    from app.services.jobs.scheduler import run_market_summary_step

    _exit(run_market_summary_step())


@app.command(rich_help_panel=_DATA_PANEL)
def options(
    detach: bool = typer.Option(False, "--detach", help=_DETACH_HELP),
) -> None:
    """Fetch full option chains into options_chain (own staleness gate)."""
    _detach_or_boot("options", {}, detach=detach)
    from app.services.jobs.scheduler import run_options_step

    _exit(run_options_step())


_BACKFILL_SESSION_CAP = 1000
# The shell convention for a process ended by a signal: 128 + the signal number.
_SIGNAL_EXIT_BASE = 128
_MIGRATE_FAILED_EXIT = 1
_MIGRATE_HELP = (
    "Back up the database (verified pg_dump), then apply pending migrations.\n\n"
    f"An empty or current database is left alone. Exits {_MIGRATE_FAILED_EXIT} when "
    "it refuses or fails: the database is unchanged, except when the check that runs "
    "after a finished upgrade fails (the message says so). Exits "
    f"{_SIGNAL_EXIT_BASE} + the signal number on SIGTERM or SIGHUP, after the same "
    "cleanup as Ctrl-C."
)


@app.command(name="daily-events", rich_help_panel=_DATA_PANEL)
def daily_events(
    backfill: str | None = typer.Option(
        None,
        "--backfill",
        help="Backfill a 'START:END' ISO-date range, one digest per trading day.",
    ),
    force: bool = typer.Option(
        False,
        "--force",
        help=f"Allow a backfill wider than {_BACKFILL_SESSION_CAP} trading sessions.",
    ),
    detach: bool = typer.Option(False, "--detach", help=_DETACH_HELP),
) -> None:
    """Build the global daily digest (market_journal) for today, or a range."""
    # `--force` without a range is dropped, as it is on a local run.
    request: dict[str, object] = (
        {} if backfill is None else {"backfill": backfill, "force": force}
    )
    _detach_or_boot("daily-events", request, detach=detach)
    if backfill is None:
        from app.services.jobs.scheduler import run_daily_events_step

        _exit(run_daily_events_step())
    _exit(_run_daily_events_backfill(backfill, force=force))


def _run_daily_events_backfill(spec: str, *, force: bool = False) -> bool:
    """Build one digest per trading day across a ``START:END`` ISO-date range.

    Runs the builder directly rather than the slotted ``run_daily_events_step``:
    a historical backfill can span hundreds of sessions, so it skips the per-day
    job slot and heartbeat the single-day path uses. Each day is an idempotent
    upsert built from observations dated on or before that day, so re-running the
    range rewrites a row with the same content. The bound is the observation date,
    not the release date, so lagged FRED series (monthly, quarterly) can carry a
    reading published after the digest's date, and the upsert replaces the row the
    daily pipeline built at the time. An END later than today is clamped to
    today: a digest for a future date would be stamped with today's data.

    A per-day build failure is caught and logged, and the backfill continues over
    the remaining days rather than aborting the whole range on one bad day (and
    dumping a traceback through Typer). Ranges wider than ``_BACKFILL_SESSION_CAP``
    sessions are refused unless ``force`` is set, guarding against a typo'd range.

    Args:
        spec: The ``START:END`` inclusive ISO-date range.
        force: Bypass the session-count cap for an intentionally large backfill.

    Returns:
        ``True`` when the range parsed and every session built (or the range held
        no sessions); ``False`` on a malformed or reversed range, a START later
        than today, an over-cap range without ``force``, or any per-day build
        failure.
    """
    from datetime import date

    from app.schemas.market_data.market_journal import MarketJournalBuildRequest
    from app.services._shared.trading_calendar import iter_trading_days
    from app.services.market_data.market_journal_service import (
        run_build_market_journal,
    )

    try:
        start_str, end_str = spec.split(":", 1)
        start = date.fromisoformat(start_str.strip())
        end = date.fromisoformat(end_str.strip())
    except ValueError:
        typer.echo(
            f"Invalid --backfill range {spec!r}; expected 'START:END' ISO dates "
            "(e.g. 2026-01-01:2026-09-30).",
            err=True,
        )
        return False

    if start > end:
        typer.echo(
            f"Invalid --backfill range {spec!r}: START must not be after END.",
            err=True,
        )
        return False

    today = date.today()
    if start > today:
        typer.echo(
            f"Invalid --backfill range {spec!r}: START is in the future.",
            err=True,
        )
        return False
    if end > today:
        typer.echo(
            f"daily-events backfill: END {end.isoformat()} is in the future; "
            f"clamping to {today.isoformat()}."
        )
        end = today

    days = iter_trading_days(start, end)
    if not days:
        typer.echo(
            f"daily-events backfill: no trading sessions in {spec}; nothing to build "
            "(the range may fall outside the exchange calendar)."
        )
        return True

    if len(days) > _BACKFILL_SESSION_CAP and not force:
        typer.echo(
            f"daily-events backfill: {spec} spans {len(days)} trading sessions "
            f"(> {_BACKFILL_SESSION_CAP}); narrow the range or pass --force.",
            err=True,
        )
        return False

    total = len(days)
    failures: list[date] = []
    for idx, day in enumerate(days, start=1):
        try:
            run_build_market_journal(MarketJournalBuildRequest(as_of=day))
        except Exception:
            logger.exception("daily-events backfill failed for %s", day)
            typer.echo(f"  failed: {day.isoformat()}", err=True)
            failures.append(day)
        if idx % 50 == 0 or idx == total:
            typer.echo(f"  daily-events backfill: {idx}/{total} sessions processed")

    built = total - len(failures)
    suffix = f"; {len(failures)} failed" if failures else ""
    typer.echo(
        f"daily-events backfill: built {built}/{total} digest(s) for {spec}{suffix}."
    )
    return not failures


def _choice_check(enum_path: str, label: str) -> Callable[[str | None], str | None]:
    """Build a Typer callback rejecting a value outside an enum, before booting.

    Args:
        enum_path: ``module:Class`` of the enum, imported lazily so the CLI's
            startup stays light.
        label: Option name used in the error message.
    """

    def check(value: str | None) -> str | None:
        if value is None:
            return None
        module_name, class_name = enum_path.split(":")
        enum_type = getattr(importlib.import_module(module_name), class_name)
        choices = [member.value for member in enum_type]
        if value not in choices:
            raise typer.BadParameter(
                f"{value!r} is not a valid {label} (choose one of: "
                f"{', '.join(choices)})"
            )
        return value

    return check


_ENUMS = "app.services.universe.builder.enums"


@app.command(name="add-instrument", rich_help_panel=_DATA_PANEL)
def add_instrument_command(
    yahoo_ticker: str = typer.Argument(
        ..., metavar="YAHOO_TICKER", help="Yahoo symbol, e.g. VWCE.DE or EGLN.L."
    ),
    asset_class: str | None = typer.Option(
        None,
        "--asset-class",
        callback=_choice_check(f"{_ENUMS}:AssetClass", "asset class"),
        help="equity, fixed_income, multi_asset or commodity. Required for an ETF.",
    ),
    isin: str | None = typer.Option(None, "--isin", help="ISIN to store."),
    fi_subclass: str | None = typer.Option(
        None,
        "--fi-subclass",
        callback=_choice_check(f"{_ENUMS}:FiSubclass", "fixed-income subclass"),
        help="Fixed-income subclass; only with --asset-class fixed_income.",
    ),
    duration_bucket: str | None = typer.Option(
        None,
        "--duration-bucket",
        callback=_choice_check(f"{_ENUMS}:DurationBucket", "duration bucket"),
        help="Duration bucket; only with --asset-class fixed_income.",
    ),
    exchange: str | None = typer.Option(
        None,
        "--exchange",
        help="Exchange name overriding the one Yahoo's exchange code resolves to.",
    ),
    name: str | None = typer.Option(
        None, "--name", help="Display name overriding Yahoo's."
    ),
    pin: bool = typer.Option(
        False,
        "--pin",
        help="Keep the instrument through the weekly universe build (source 'manual').",
    ),
) -> None:
    """Add one instrument by hand, fetch 5y of prices and ETF data, optionally pin it."""
    _boot()
    _exit(
        _run_add_instrument(
            yahoo_ticker=yahoo_ticker,
            asset_class=asset_class,
            isin=isin,
            fi_subclass=fi_subclass,
            duration_bucket=duration_bucket,
            exchange=exchange,
            name=name,
            pin=pin,
        )
    )


def _run_add_instrument(
    *,
    yahoo_ticker: str,
    asset_class: str | None,
    isin: str | None,
    fi_subclass: str | None,
    duration_bucket: str | None,
    exchange: str | None,
    name: str | None,
    pin: bool,
) -> bool:
    """Validate and store one instrument, then fetch its 5-year data.

    Claims no job slot: it handles one ticker in seconds, like the
    ``daily-events --backfill`` path. The row (and pin) are committed before the
    fetch, because the fetch opens its own session and must see the row.

    Args:
        yahoo_ticker: Yahoo symbol to add.
        asset_class: ``AssetClass`` value; required for an ETF.
        isin: ISIN to store, if known.
        fi_subclass: ``FiSubclass`` value, only with ``fixed_income``.
        duration_bucket: ``DurationBucket`` value, only with ``fixed_income``.
        exchange: Exchange name overriding the Yahoo-derived one.
        name: Display name overriding Yahoo's.
        pin: Also pin the ticker under source ``manual``.

    Returns:
        ``True`` when the instrument was stored and its prices fetched; ``False``
        when validation refused it, or the row is stored but no prices arrived.
    """
    from portopt_db.models.universe.universe import Instrument
    from portopt_db.repositories.universe.pinned_instrument_repository import (
        PinnedInstrumentRepository,
    )

    from app.database import database_manager
    from app.schemas.market_data.yfinance_data import YFinanceSingleFetchRequest
    from app.services.market_data.yfinance import get_yfinance_client
    from app.services.market_data.yfinance_data_service import (
        _fetch_one_ticker,
        _InstrumentSpec,
    )
    from app.services.universe.add_instrument import AddInstrumentError, add_instrument

    yf_client = get_yfinance_client()
    with database_manager.get_session() as session:
        try:
            result = add_instrument(
                session,
                yf_client,
                yahoo_ticker=yahoo_ticker,
                asset_class=asset_class,
                isin=isin,
                fi_subclass=fi_subclass,
                duration_bucket=duration_bucket,
                exchange=exchange,
                name=name,
            )
        except AddInstrumentError as exc:
            session.rollback()
            typer.echo(f"add-instrument: {exc}", err=True)
            return False
        row = session.get(Instrument, result.instrument_id)
        if row is None:
            raise RuntimeError("add_instrument returned an id with no row")
        symbol = row.yfinance_ticker or ""
        spec = _InstrumentSpec(
            instrument_id=row.id,
            yfinance_ticker=symbol,
            exchange_name=row.exchange.name,
            currency_code=row.currency_code,
            asset_class=row.asset_class,
            instrument_type=row.instrument_type,
        )
        if pin:
            PinnedInstrumentRepository(session).pin(symbol, "manual")
        session.commit()

    state = "added" if result.created else "already present, refreshed"
    typer.echo(
        f"add-instrument: {symbol} {state} on {spec.exchange_name} "
        f"as {spec.asset_class} {spec.instrument_type}"
        + ("; pinned" if pin else "")
        + "."
    )
    for warning in result.warnings:
        typer.echo(f"  warning: {warning}", err=True)

    outcome = _fetch_one_ticker(
        spec,
        YFinanceSingleFetchRequest(mode="full", period="5y"),
        yf_client,
        database_manager,
        request_timeout=float(settings.yfinance_request_timeout_seconds),
    )
    prices = outcome["counts"].get("prices", 0)
    typer.echo(f"  fetched {prices} price rows and the ETF/fundamental data.")
    price_errors = [e for e in outcome["errors"] if e.startswith("prices")]
    for error in outcome["errors"]:
        typer.echo(f"  warning: {error}", err=True)
    return not price_errors


@app.command(rich_help_panel=_STACK_PANEL)
def setup(
    non_interactive: bool = typer.Option(
        False,
        "--non-interactive",
        help=(
            "Run without prompts (CI); credentials come from the flags below or, "
            "preferably, their env vars. Also requires PORTOPT_PASSPHRASE."
        ),
    ),
    fred_key: str | None = typer.Option(
        None,
        "--fred-key",
        envvar="FRED_API_KEY",
        help="FRED API key. Prefer the env var: a flag shows up in `ps`.",
    ),
    llm_provider: str | None = typer.Option(
        None,
        "--llm-provider",
        help="Fund LLM provider (ollama, openai, anthropic, ...).",
    ),
    llm_model: str | None = typer.Option(
        None,
        "--llm-model",
        help="Fund LLM model id ('-' clears the stored one; omitted keeps it).",
    ),
    llm_base_url: str | None = typer.Option(
        None,
        "--llm-base-url",
        help=(
            "Override the hosted default (local ollama, self-hosted NIM, proxy). "
            "'-' clears the stored one; omitted keeps it."
        ),
    ),
    llm_key: str | None = typer.Option(
        None,
        "--llm-key",
        help=(
            "LLM provider API key. Prefer the provider's own env var (e.g. "
            "OPENAI_API_KEY): a flag shows up in `ps`."
        ),
    ),
    corp_ca: bool = typer.Option(
        False,
        "--corp-ca",
        help="Generate .certs/ca-bundle.pem (certifi + machine roots) for TLS-inspecting proxies.",
    ),
    skip_path_install: bool = typer.Option(
        False,
        "--skip-path-install",
        help=(
            "Do not touch PATH: skip adding the tool's bin directory to PATH and "
            "removing an old optimizer launcher link (CI / manual PATH setup). The "
            "checkout is still recorded as repo_path, so `optimizer` finds it from "
            "any directory."
        ),
    ),
    skip_validation: bool = typer.Option(
        False,
        "--skip-validation",
        help="Persist credentials without the live pre-flight checks (offline / CI).",
    ),
    no_launch: bool = typer.Option(
        False,
        "--no-launch",
        help="Configure only; do not bring the stack up at the end of a first setup.",
    ),
    reconfigure: bool = typer.Option(
        False,
        "--reconfigure",
        help="Re-prompt configured sections on a re-run (existing secrets are kept).",
    ),
    accept_yahoo_terms: bool = typer.Option(
        False,
        terms.ACCEPT_FLAG,
        envvar=terms.ACCEPT_ENV_VAR,
        help=(
            "Accept Yahoo's terms (shown by an interactive setup) without the prompt. "
            "A first --non-interactive setup needs it."
        ),
    ),
) -> None:
    """Install wizard: verify Docker, validate keys live, encrypt secrets, migrate the DB."""
    _boot_lifecycle_logging()
    from app.setup import docker_bootstrap, wizard
    from app.setup.ca_bundle import CABundleError
    from app.setup.prompts import PromptError, make_prompter
    from app.setup.validators import ValidationNetworkError

    # CI must not silently edit PATH or ~/.local/bin, so `--non-interactive` implies the
    # skip; the checkout is still recorded, which `optimizer` needs in a new terminal.
    effective_skip_path_install = skip_path_install or non_interactive
    try:
        if corp_ca:
            _trust_corporate_ca()
        if non_interactive:
            wizard.run_setup_noninteractive(
                passphrase=os.getenv("PORTOPT_PASSPHRASE"),
                fred_key=fred_key,
                llm_provider=llm_provider,
                llm_model=llm_model,
                llm_base_url=llm_base_url,
                llm_key=llm_key,
                skip_path_install=effective_skip_path_install,
                skip_validation=skip_validation,
                reconfigure=reconfigure,
                accept_yahoo_terms=accept_yahoo_terms,
            )
        else:
            wizard.run_setup_interactive(
                make_prompter(),
                skip_path_install=effective_skip_path_install,
                skip_validation=skip_validation,
                reconfigure=reconfigure,
                no_launch=no_launch,
                accept_yahoo_terms=accept_yahoo_terms,
            )
    except (
        wizard.SetupError,
        terms.YahooTermsNotAcceptedError,
        docker_bootstrap.DockerError,
        ValidationNetworkError,
        PromptError,
        CABundleError,
    ) as exc:
        # Setup renders no plaintext files before it can fail, so anything under
        # ./secrets or .env.fund was written by an earlier `portopt start` and is still
        # bind-mounted by the running scheduler; deleting it would make Docker plant
        # empty directories there on the next container restart.
        typer.echo(f"Setup failed: {exc}", err=True)
        raise typer.Exit(code=1) from exc
    _print_post_install_note()


def _trust_corporate_ca() -> None:
    """Write the merged CA bundle and point this process's TLS stack at it.

    Runs before the wizard, so its live key validation trusts the root certificate
    of a TLS-inspecting corporate proxy.

    Raises:
        CABundleError: The bundle could not be generated.
    """
    from app.setup import ca_bundle, docker_bootstrap

    bundle = ca_bundle.generate(
        path=docker_bootstrap.compose_dir() / ca_bundle.DEFAULT_BUNDLE_PATH
    )
    os.environ["SSL_CERT_FILE"] = str(bundle)
    os.environ["REQUESTS_CA_BUNDLE"] = str(bundle)
    typer.echo(f"Corporate CA bundle written to {bundle}.")


def _print_post_install_note() -> None:
    typer.echo("Setup complete.")
    typer.echo(
        "  - Back up your PORTOPT_PASSPHRASE — it is never stored and is the only key "
        "to your encrypted secrets."
    )
    typer.echo("  - Adminer: http://localhost:18081   metrics: http://localhost:9000")
    typer.echo("  - Open a new terminal and run `optimizer` to open the app.")


@app.command(rich_help_panel=_STACK_PANEL)
def start(
    rebuild: bool = typer.Option(
        False,
        "--rebuild",
        help="Rebuild images before starting, to pick up code / migration changes.",
    ),
) -> None:
    """Boot Docker if it is down, decrypt secrets, and launch the stack.

    The fund engine starts only when an LLM backend is configured.
    """
    _boot_lifecycle_logging()
    from app.setup import lifecycle
    from app.setup.docker_bootstrap import DockerError
    from app.setup.prompts import PromptError, make_prompter
    from app.setup.secret_store import SecretStoreError

    passphrase = os.getenv("PORTOPT_PASSPHRASE")
    try:
        if not passphrase:
            passphrase = make_prompter().password("Master passphrase:")
        lifecycle.run_start(passphrase, rebuild=rebuild)
    except (
        lifecycle.LifecycleError,
        DockerError,
        SecretStoreError,
        PromptError,
    ) as exc:
        typer.echo(f"Start failed: {exc}", err=True)
        raise typer.Exit(code=1) from exc
    typer.echo("portopt is running.")


@app.command(rich_help_panel=_STACK_PANEL)
def stop(
    all_services: bool = typer.Option(
        False,
        "--all",
        help="Stop the whole stack (daemon + db too) and wipe every rendered secret.",
    ),
    force: bool = typer.Option(
        False,
        "--force",
        help="Stop even while a fund run, approval or the cockpit is running in the "
        "fund container (it is killed mid-flight).",
    ),
) -> None:
    """Stop the fund decision engine (the ingestion daemon + db keep running)."""
    _quiet_library_logs()
    from app.setup import lifecycle
    from app.setup.docker_bootstrap import DockerError

    try:
        lifecycle.run_stop(all_services=all_services, force=force)
    except (lifecycle.LifecycleError, DockerError) as exc:
        typer.echo(f"Stop failed: {exc}", err=True)
        raise typer.Exit(code=1) from exc
    if all_services:
        typer.echo("stack stopped; rendered secrets removed.")
    else:
        typer.echo("fund stopped (ingestion daemon still running).")


@app.command(help=_MIGRATE_HELP, rich_help_panel=_STACK_PANEL)
def migrate(
    backup_dir: Path | None = typer.Option(
        None,
        "--backup-dir",
        file_okay=False,
        help=(
            "Where the dump goes (default: the backup_dir key of config.toml, else "
            "~/.portopt/backups, which is outside the checkout). Avoid a folder the "
            "checkout's sync copies: a dump holds the whole database."
        ),
    ),
    no_backup: bool = typer.Option(
        False,
        "--no-backup",
        help="Migrate without a backup. Revisions that delete data cannot be undone; "
        "needs --yes.",
    ),
    yes: bool = typer.Option(
        False, "--yes", help="Do not ask before stopping the daemons and migrating."
    ),
) -> None:
    """Back up the database, then apply pending migrations (help: ``_MIGRATE_HELP``)."""
    logging.basicConfig(level=getattr(logging, settings.log_level.upper()))
    install_secret_redaction()
    from app.setup import migration
    from app.setup.docker_bootstrap import DockerError
    from app.setup.prompts import PromptError, make_prompter

    options = migration.MigrateOptions(
        backup_dir=backup_dir, no_backup=no_backup, assume_yes=yes
    )
    try:
        migration.run_migrate(
            options,
            confirm=lambda message: make_prompter().confirm(message, default=False),
        )
    except (migration.MigrateError, DockerError, PromptError) as exc:
        typer.echo(f"Migrate failed: {exc}", err=True)
        raise typer.Exit(code=_MIGRATE_FAILED_EXIT) from exc
    except migration.TerminationSignal as exc:
        # After SIGHUP the terminal is gone and writing to it raises EIO; the exit
        # status is what a wrapper script still sees.
        with suppress(OSError):
            typer.echo(f"Migrate stopped: {exc}.", err=True)
        raise typer.Exit(code=_SIGNAL_EXIT_BASE + exc.signum) from exc


@app.command(rich_help_panel=_STACK_PANEL)
def status() -> None:
    """Report Docker + service health (exit non-zero if anything is not ok).

    The fund engine is "disabled", not a failure, while no LLM backend is
    configured or after `portopt stop`.
    """
    _quiet_library_logs()
    from app.setup import lifecycle

    try:
        report = lifecycle.run_status()
    except lifecycle.LifecycleError as exc:
        typer.echo(f"Status failed: {exc}", err=True)
        raise typer.Exit(code=1) from exc
    for name, status_name in report.items():
        typer.echo(f"{name}: {status_name}")
    if lifecycle.STATUS_DISABLED in report.values():
        typer.echo(lifecycle.FUND_DISABLED_HINT)
    _exit(lifecycle.status_ok(report))


# Everything after `fund` belongs to the fund command, including `--help` and options
# portopt has never heard of. Parsing stops at the first word so that a later `--`,
# which the parser would otherwise drop, still reaches a value that starts with a dash.
_FUND_PASSTHROUGH_CONTEXT = {
    "allow_extra_args": True,
    "ignore_unknown_options": True,
    "allow_interspersed_args": False,
    "help_option_names": [],
}


@app.command(
    "fund", rich_help_panel=_FUND_PANEL, context_settings=_FUND_PASSTHROUGH_CONTEXT
)
def fund(ctx: typer.Context) -> None:
    """Run a fund command in the fund container: `portopt fund --help` lists them."""
    from app.fund_passthrough import run_fund

    stdin_tty, stdout_tty = sys.stdin.isatty(), sys.stdout.isatty()
    status = run_fund(ctx.args, stdin_is_tty=stdin_tty, stdout_is_tty=stdout_tty)
    raise typer.Exit(status)


def _order_commands_by_panel() -> None:
    """Register the commands panel by panel: Stack, Data, Fund.

    Typer lists the help panels in the order their first command was registered,
    and the Data commands are defined first in this file. A first-time user needs
    `setup` and `start` before any ingestion step, so the Stack panel has to lead.
    The sort is stable, so each panel keeps its commands in definition order, and
    a command in no known panel goes last (the panel test flags it).
    """
    rank = {panel: position for position, panel in enumerate(_PANEL_ORDER)}

    def position(info: CommandInfo) -> int:
        panel = info.rich_help_panel
        return rank[panel] if isinstance(panel, str) and panel in rank else len(rank)

    app.registered_commands.sort(key=position)


_order_commands_by_panel()


def main() -> None:
    """Console entry point of ``portopt``.

    A data command typed on the host runs in the scheduler container, which holds
    the database and the secrets; everything else, and any command under
    ``PORTOPT_RUN_LOCAL``, runs the Typer app in this process. ``python -m app.cli``
    calls ``app`` directly and so never forwards: it is how the container and the
    ``scheduler/*.sh`` wrappers run a step.
    """
    from app import data_passthrough

    argv = sys.argv[1:]
    if data_passthrough.should_forward(argv, os.environ):
        raise SystemExit(
            data_passthrough.run_data_job(
                argv,
                stdin_is_tty=sys.stdin.isatty(),
                stdout_is_tty=sys.stdout.isatty(),
            )
        )
    app()


if __name__ == "__main__":
    app()
