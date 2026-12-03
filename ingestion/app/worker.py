"""Ingestion daemon entrypoint: ``python -m app.worker``.

Boots the process that owns the scheduled data pipeline:

1. Serve Prometheus metrics on ``settings.metrics_port`` (also the container
   healthcheck target).
2. ``init_db()`` — build the engine and session factory.
3. Reap orphan background jobs left behind by a crashed process, so a job that
   died mid-run does not block its type forever via ``JobAlreadyRunningError``.
4. Start APScheduler and block until SIGTERM / SIGINT, or until the scheduler
   thread dies (the process then exits non-zero so the container restarts).

Before any of these it exits with status 2 unless Yahoo's terms are acknowledged
(``YAHOO_TERMS_ACKNOWLEDGED``, which ``portopt setup`` records; see
``app.setup.terms``).

There is no HTTP API. Manual runs go through ``python -m app.cli``; job
progress is readable from the ``background_jobs`` table and the logs.
"""

from __future__ import annotations

# Load environment variables FIRST, before any other import reads them.
from dotenv import load_dotenv

load_dotenv()

import json
import logging
import os
import signal
import sys
import threading
from types import FrameType

from prometheus_client import start_http_server

from app.config import settings
from app.database import close_db, database_manager, init_db
from app.services.jobs.data_requests import terminate_children
from app.services.jobs.scheduler import SupervisedScheduler, create_scheduler
from app.setup.terms import require_yahoo_terms
from app.utils.log_redaction import install_secret_redaction

logger = logging.getLogger(__name__)

_shutdown = threading.Event()

_SUPERVISION_INTERVAL_SECONDS = 30


class _JsonFormatter(logging.Formatter):
    """Render each record as a single-line JSON object.

    The message and any traceback go through ``json.dumps`` so quotes, newlines
    and multi-line tracebacks cannot break the line for a JSON log shipper.
    """

    def format(self, record: logging.LogRecord) -> str:
        payload = {
            "timestamp": self.formatTime(record),
            "name": record.name,
            "level": record.levelname,
            "message": record.getMessage(),
        }
        if record.exc_info and not record.exc_text:
            record.exc_text = self.formatException(record.exc_info)
        if record.exc_text:
            payload["exception"] = record.exc_text
        if record.stack_info:
            payload["stack"] = self.formatStack(record.stack_info)
        return json.dumps(payload, ensure_ascii=False, default=str)


def _configure_logging_and_require_terms() -> None:
    """Configure logging, then stop the daemon unless Yahoo's terms are acknowledged.

    The check runs right after logging, so its refusal reaches the configured
    handler, and before anything serves metrics, opens the database or calls Yahoo.

    Raises:
        SystemExit: Yahoo's terms are not acknowledged
            (:func:`app.setup.terms.require_yahoo_terms`, exit status 2).
    """
    _configure_logging()
    require_yahoo_terms(settings)


def _configure_logging() -> None:
    from app.services.market_data.yfinance import configure_yfinance

    formatter: logging.Formatter = (
        logging.Formatter("%(asctime)s - %(name)s - %(levelname)s - %(message)s")
        if settings.log_format == "text"
        else _JsonFormatter()
    )
    handler = logging.StreamHandler()
    handler.setFormatter(formatter)
    logging.basicConfig(
        level=getattr(logging, settings.log_level.upper()), handlers=[handler]
    )
    install_secret_redaction()
    configure_yfinance(log_level=settings.yfinance_log_level)


def _serve_metrics() -> None:
    """Expose Prometheus metrics. Doubles as the container healthcheck target."""
    if not settings.enable_metrics:
        logger.info("Prometheus metrics disabled (enable_metrics=False)")
        return

    # Every BackgroundJobService registers its domain's series at zero when it
    # is built (at import of the scheduler module, above). Importing app.metrics
    # here keeps the families on /metrics even if no service was built.
    import app.metrics
    from app.services.infrastructure.external_calls import (
        ExternalService,
        process_breaker,
    )

    app.metrics.track_db_breaker(database_manager.breaker)
    for service in ExternalService:
        app.metrics.track_external_breaker(service.value, process_breaker(service))
    start_http_server(settings.metrics_port)
    logger.info("Prometheus metrics served on :%d/metrics", settings.metrics_port)


def _reconcile_orphans() -> None:
    """Fail jobs whose worker died without writing a terminal status.

    Non-fatal: a failure here must not stop the scheduler from starting.
    """
    from app.repositories.jobs.background_job_repository import BackgroundJobRepository

    try:
        with database_manager.get_session() as session:
            n = BackgroundJobRepository(session).reconcile_orphans(
                "orphaned at startup — process restarted",
                heartbeat_timeout_seconds=(
                    settings.scheduler_orphan_heartbeat_timeout_seconds
                ),
            )
            session.commit()
        logger.info("Reconciled %d orphan job(s) on startup", n)
    except Exception as exc:
        logger.warning("Orphan reconciliation failed: %s", exc)


def _install_signal_handlers() -> None:
    def _handle(signum: int, _frame: FrameType | None) -> None:
        logger.info("Received signal %d — shutting down", signum)
        _shutdown.set()

    signal.signal(signal.SIGTERM, _handle)
    signal.signal(signal.SIGINT, _handle)


def _force_exit(code: int = 0) -> None:  # pragma: no cover - terminates the process
    """Hard-exit when a step outlives the drain window.

    Exit 0 by default, not non-zero: the shutdown was *requested* (SIGTERM) and
    the abandoned in-flight work is safe to re-run (idempotent upserts, §5.4), so
    a drain timeout is a degraded-but-expected outcome, not a crash — a non-zero
    code would misclassify a normal deploy-during-fetch to exit-code alerting.
    A dead scheduler thread is a crash and passes a non-zero ``code``.
    """
    os._exit(code)


def _wait_for_shutdown_or_scheduler_death(scheduler: SupervisedScheduler) -> bool:
    """Block until a shutdown signal arrives or the scheduler thread dies.

    The metrics server runs on its own thread and keeps answering the container
    healthcheck, so a dead scheduler thread would otherwise leave a daemon that
    looks healthy and never fires another job.

    Returns:
        ``True`` if the scheduler thread died, ``False`` on a requested shutdown.
    """
    while not _shutdown.wait(timeout=_SUPERVISION_INTERVAL_SECONDS):
        if not scheduler.loop_alive():
            logger.critical(
                "APScheduler thread died — exiting so the container restarts"
            )
            return True
    return False


def _stop_new_work(scheduler: object) -> None:
    """Pause the scheduler's triggers, then stop the poller's children and settle them.

    The children are not APScheduler jobs, so the drain that follows would not wait
    for them and they would outlive the daemon. A failure in one step must not skip
    the other, or the drain would not start at all.
    """
    try:
        scheduler.pause()  # type: ignore[attr-defined]
    except Exception as exc:
        logger.warning("scheduler.pause() failed during shutdown: %s", exc)
    try:
        terminate_children()
    except Exception as exc:
        logger.warning("terminate_children() failed during shutdown: %s", exc)


def _drain_and_shutdown(scheduler: object, drain_timeout_seconds: int) -> bool:
    """Stop claiming new jobs, then drain in-flight work within a time bound.

    Intercept SIGTERM → stop claiming new jobs → drain and commit in-flight work
    → exit, with a time-bounded drain and a forced-exit fallback so a stuck
    worker cannot hang forever.

    ``scheduler.pause()`` stops new triggers from firing (no new claims). The
    children of the data job request poller are then stopped and their requests
    settled (``terminate_children``: ``CHILD_STOP_TIMEOUT_SECONDS``, 10 s, for them
    to exit and about 2 s more for each one that has to be killed), before
    ``scheduler.shutdown(wait=True)`` blocks until running jobs finish. That call
    has no timeout of its own, so it runs in a helper thread we join with a
    deadline. Returns ``True`` if in-flight work drained cleanly, ``False`` if
    the deadline elapsed first (the caller then force-exits). Abandoned work is
    safe to re-run — every fetch write is an idempotent upsert (§5.4).
    """
    _stop_new_work(scheduler)

    drained = threading.Event()

    def _shutdown_scheduler() -> None:
        try:
            scheduler.shutdown(wait=True)  # type: ignore[attr-defined]
        except Exception as exc:
            logger.warning("scheduler.shutdown(wait=True) raised: %s", exc)
        finally:
            drained.set()

    threading.Thread(
        target=_shutdown_scheduler, daemon=True, name="scheduler-drain"
    ).start()

    if drained.wait(timeout=drain_timeout_seconds):
        logger.info("In-flight jobs drained cleanly")
        return True

    # No second scheduler.shutdown(wait=False) here: the helper thread already
    # called shutdown(wait=True), which set the scheduler to STOPPED, so a second
    # call only raises SchedulerNotRunningError. The caller hard-exits instead.
    logger.warning(
        "Drain timeout (%ds) exceeded — forcing shutdown, in-flight work abandoned",
        drain_timeout_seconds,
    )
    return False


def main() -> None:
    """Run the ingestion daemon until a shutdown signal arrives."""
    _configure_logging_and_require_terms()
    logger.info(
        "Starting %s (environment=%s)", settings.project_name, settings.environment
    )
    # Before the slow boot steps: as a container's PID 1 the process ignores SIGTERM
    # until it has a handler, so a stop during boot would run out the grace period
    # and end in SIGKILL.
    _install_signal_handlers()

    _serve_metrics()

    init_db()
    logger.info("Database initialized")
    if not database_manager.health_check():
        logger.warning("Database health check failed — continuing startup")

    _reconcile_orphans()

    if _shutdown.is_set():
        logger.info("Shutdown requested during boot; not starting the scheduler")
        close_db()
        return

    scheduler = create_scheduler()
    scheduler.start()
    logger.info(
        "APScheduler started — daily=%s, midday_news=%s, universe=%s, "
        "weekly=%s, fred=%s",
        settings.scheduler_daily_pipeline_cron,
        settings.scheduler_midday_news_cron,
        settings.scheduler_universe_build_cron,
        settings.scheduler_weekly_refetch_cron,
        settings.scheduler_fred_monthly_cron,
    )

    scheduler_died = _wait_for_shutdown_or_scheduler_death(scheduler)
    exit_code = 1 if scheduler_died else 0

    logger.info("Shutting down %s...", settings.project_name)
    drained = _drain_and_shutdown(
        scheduler, settings.scheduler_shutdown_drain_timeout_seconds
    )
    if drained:
        close_db()
        logger.info("Shutdown complete")
    else:
        # A step outlived the drain window. Force a hard exit rather than hang;
        # skip close_db, since the stuck job may still hold a pooled connection.
        logger.warning("Shutdown forced after drain timeout")
        _force_exit(exit_code)
    if scheduler_died:
        sys.exit(exit_code)


if __name__ == "__main__":
    main()
