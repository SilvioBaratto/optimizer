"""Ingestion-daemon configuration using Pydantic Settings v2."""

import logging
import os
from pathlib import Path

from portopt_db.resilience import (
    DEFAULT_FAILURE_THRESHOLD,
    DEFAULT_RESET_TIMEOUT_S,
    parse_failure_threshold,
    parse_reset_timeout,
)
from pydantic import Field, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

logger = logging.getLogger(__name__)

# Secret fields overridden by mounted Docker-compose secret files at runtime.
# The container mounts each at ``$PORTOPT_SECRETS_DIR/<field>`` (default
# ``/run/secrets``); a non-empty file wins over env/.env and is stripped.
_SECRET_FILE_FIELDS = ("fred_api_key",)


class Settings(BaseSettings):
    """Application settings with environment variable support"""

    model_config = SettingsConfigDict(
        env_file=".env", env_file_encoding="utf-8", case_sensitive=False, extra="ignore"
    )

    project_name: str = "Optimizer Ingestion Daemon"
    version: str = "1.0.0"

    # Secret fields are repr=False: a log line or traceback that renders the
    # settings object must not print the DB password or an API key.
    database_url: str = Field(
        default="postgresql://postgres:postgres@localhost:54320/optimizer_db",
        alias="DATABASE_URL",
        repr=False,
    )

    database_pool_size: int = Field(default=5)
    database_max_overflow: int = Field(default=10)
    database_pool_timeout: int = Field(default=30)
    database_pool_recycle: int = Field(default=3600)
    database_pool_pre_ping: bool = Field(default=True)
    database_echo: bool = Field(default=False)
    database_pool_reset_on_return: str = Field(default="rollback")
    # Server-side caps, 0 = off (PostgreSQL waits forever). The lock timeout is on
    # by default so a writer queued behind another transaction's row lock fails
    # instead of pinning a pool connection indefinitely; lock waits in healthy
    # runs are sub-second, so 60s only trips on a genuine stall. The statement
    # timeout stays opt-in because it would cancel legitimate bulk writes.
    # Deliberately no idle-in-transaction knob: a ticker is one transaction
    # spanning its Yahoo calls, so that timeout would discard the ticker's writes
    # mid-fetch.
    database_lock_timeout_ms: int = Field(default=60_000, ge=0)
    database_statement_timeout_ms: int = Field(default=0, ge=0)
    # Circuit breaker on DatabaseManager.get_session:
    # consecutive connectivity failures that open it, and seconds it refuses
    # sessions before it admits a probe.
    database_breaker_failure_threshold: int = Field(
        default=DEFAULT_FAILURE_THRESHOLD, ge=1, strict=True
    )
    database_breaker_reset_timeout_s: float = Field(
        default=DEFAULT_RESET_TIMEOUT_S, gt=0, allow_inf_nan=False, strict=True
    )

    # fund reads the same two variables; parsing both through portopt_db keeps the
    # two daemons from accepting different spellings of one value.
    @field_validator("database_breaker_failure_threshold", mode="before")
    @classmethod
    def _parse_breaker_threshold(cls, value: object) -> object:
        if isinstance(value, str):
            return parse_failure_threshold(
                value, name="DATABASE_BREAKER_FAILURE_THRESHOLD"
            )
        return value

    @field_validator("database_breaker_reset_timeout_s", mode="before")
    @classmethod
    def _parse_breaker_timeout(cls, value: object) -> object:
        if isinstance(value, str):
            return parse_reset_timeout(value, name="DATABASE_BREAKER_RESET_TIMEOUT_S")
        return value

    log_level: str = Field(default="INFO")
    log_format: str = Field(default="json")

    # Monitoring — the worker serves Prometheus metrics on this port, and the
    # container healthcheck probes the same endpoint. Disabling metrics
    # therefore also removes the healthcheck target.
    enable_metrics: bool = Field(default=True)
    metrics_port: int = Field(default=9000, alias="METRICS_PORT")

    fred_api_key: str = Field(default="", alias="FRED_API_KEY", repr=False)

    # Scheduler — cron expressions (5-field: min hour dom month dow)
    scheduler_daily_pipeline_cron: str = Field(
        default="0 7 * * *",
        alias="SCHEDULER_DAILY_PIPELINE_CRON",
    )
    scheduler_midday_news_cron: str = Field(
        default="0 14 * * *",
        alias="SCHEDULER_MIDDAY_NEWS_CRON",
    )
    scheduler_universe_build_cron: str = Field(
        default="0 2 * * sat",
        alias="SCHEDULER_UNIVERSE_BUILD_CRON",
        description=(
            "Instrument universe rebuild (yfinance Screener). Saturday 02:00 UTC "
            "by default. Must precede SCHEDULER_WEEKLY_REFETCH_CRON so the "
            "yfinance rebuild fetches the fresh instrument set."
        ),
    )
    scheduler_weekly_refetch_cron: str = Field(
        default="0 3 * * sat",
        alias="SCHEDULER_WEEKLY_REFETCH_CRON",
        description=(
            "Weekly full 5y yfinance rebuild. Saturday 03:00 UTC by "
            "default so it runs after Friday's market close (captures the full "
            "week) and off the weekday incremental path. Runs after "
            "SCHEDULER_UNIVERSE_BUILD_CRON, before SCHEDULER_MARKET_WIDE_CRON. "
            "Weekday name (sat) is used deliberately: APScheduler from_crontab "
            "numbers days 0=Mon..6=Sun, not the standard crontab 0=Sun."
        ),
    )
    scheduler_fred_monthly_cron: str = Field(
        default="0 8 1 * *",
        alias="SCHEDULER_FRED_MONTHLY_CRON",
    )
    scheduler_market_wide_cron: str = Field(
        default="0 4 * * sat",
        alias="SCHEDULER_MARKET_WIDE_CRON",
        description=(
            "Weekly market-wide sweep (sector/industry structure, calendars, "
            "market summaries, full option chains). Saturday 04:00 UTC by "
            "default, after SCHEDULER_WEEKLY_REFETCH_CRON so option chains see "
            "the fresh universe."
        ),
    )
    scheduler_misfire_grace_time_seconds: int = Field(
        default=3600,
        alias="SCHEDULER_MISFIRE_GRACE_TIME_SECONDS",
    )
    # Liveness reaper: heartbeat cadence written by each background worker,
    # and the staleness threshold past which the orphan reaper marks a row failed.
    scheduler_heartbeat_cadence_seconds: int = Field(
        default=30,
        ge=1,
        alias="SCHEDULER_HEARTBEAT_CADENCE_SECONDS",
    )
    scheduler_orphan_heartbeat_timeout_seconds: int = Field(
        default=300,
        ge=1,
        alias="SCHEDULER_ORPHAN_HEARTBEAT_TIMEOUT_SECONDS",
    )
    scheduler_step_stall_timeout_seconds: int = Field(
        default=3600,
        ge=1,
        alias="SCHEDULER_STEP_STALL_TIMEOUT_SECONDS",
        description=(
            "A scheduler-run step that reports no progress for this long stops "
            "renewing its heartbeat lease, so the orphan reaper can free the job "
            "slot of a worker wedged on a lock. Keep it well above the longest "
            "legitimate silent stretch of any step."
        ),
    )
    scheduler_orphan_strategy: str = Field(
        default="fail",
        alias="SCHEDULER_ORPHAN_STRATEGY",
        description=(
            "How the orphan reaper handles a dead-worker job (R3/§5.3). "
            "'fail' marks it failed (the next cron re-runs it). 'reclaim' "
            "additionally re-dispatches the step immediately (at-least-once "
            "self-healing). Keep 'fail' until the idempotent-upsert audit is "
            "signed off — reclaiming a non-idempotent job duplicates rows."
        ),
    )
    scheduler_orphan_max_reclaim_attempts: int = Field(
        default=3,
        ge=1,
        alias="SCHEDULER_ORPHAN_MAX_RECLAIM_ATTEMPTS",
        description=(
            "Cap on RECLAIM re-dispatches for one job lineage, so a job whose "
            "worker keeps dying is not re-dispatched forever."
        ),
    )

    @field_validator("scheduler_orphan_strategy", mode="before")
    @classmethod
    def _normalize_orphan_strategy(cls, v: object) -> object:
        """Accept case-insensitive 'fail'/'reclaim'; reject anything else."""
        if isinstance(v, str):
            normalized = v.strip().lower()
            if normalized not in ("fail", "reclaim"):
                raise ValueError(
                    "SCHEDULER_ORPHAN_STRATEGY must be 'fail' or 'reclaim'"
                )
            return normalized
        return v

    scheduler_data_request_poll_seconds: int = Field(
        default=5,
        ge=1,
        le=60,
        alias="SCHEDULER_DATA_REQUEST_POLL_SECONDS",
        description=(
            "How often the scheduler looks for a request to start a data job, and "
            "how often it renews the lease of the children it started. Keep it well "
            "below SCHEDULER_ORPHAN_HEARTBEAT_TIMEOUT_SECONDS, or the orphan reaper "
            "fails a running request whose child is alive."
        ),
    )
    scheduler_data_request_max_age_seconds: int = Field(
        default=120,
        ge=1,
        alias="SCHEDULER_DATA_REQUEST_MAX_AGE_SECONDS",
        description=(
            "A request nobody picked up within this many seconds is failed as "
            "expired, so a request made while the daemon was down never starts "
            "long after the person asked. Keep it below "
            "SCHEDULER_ORPHAN_HEARTBEAT_TIMEOUT_SECONDS."
        ),
    )
    scheduler_data_request_max_children: int = Field(
        default=3,
        ge=1,
        alias="SCHEDULER_DATA_REQUEST_MAX_CHILDREN",
        description=(
            "How many data jobs the scheduler runs at once as child processes. A "
            "request that arrives while this many are alive waits, and expires if "
            "it waits longer than SCHEDULER_DATA_REQUEST_MAX_AGE_SECONDS."
        ),
    )
    scheduler_shutdown_drain_timeout_seconds: int = Field(
        default=30,
        ge=1,
        alias="SCHEDULER_SHUTDOWN_DRAIN_TIMEOUT_SECONDS",
        description=(
            "On SIGTERM the daemon stops claiming new jobs and waits up to this "
            "many seconds for in-flight steps to finish before a forced exit. "
            "Abandoned work is safe to re-run (fetch writes are idempotent "
            "upserts). Before the drain it stops the child processes of the data "
            "job requests, which takes up to CHILD_STOP_TIMEOUT_SECONDS plus "
            "_KILL_REAP_SECONDS for each child it has to kill, for as many "
            "children as SCHEDULER_DATA_REQUEST_MAX_CHILDREN allows (the constants "
            "are in app.services.jobs.data_requests). Size the container "
            "stop_grace_period / terminationGracePeriodSeconds above this value "
            "plus that budget so Docker/K8s does not SIGKILL mid-drain; the "
            "comment above stop_grace_period in docker-compose.yml works out the "
            "sum. Raise both to drain long fetches cleanly."
        ),
    )

    yfinance_request_timeout_seconds: int = Field(
        default=30,
        alias="YFINANCE_REQUEST_TIMEOUT_SECONDS",
        description=(
            "Wall-clock timeout (seconds) applied to each yfinance network call. "
            "A timed-out call raises TimeoutError and is recorded as a per-ticker "
            "error; the job continues to the next ticker/category."
        ),
    )
    yfinance_fetch_workers: int = Field(
        default=4,
        ge=1,
        le=16,
        alias="YFINANCE_FETCH_WORKERS",
        description=(
            "Number of parallel workers used by the scheduler's daily yfinance "
            "step. Must be in [1, 16]. Setting 1 uses the serial path."
        ),
    )
    yfinance_log_level: str = Field(
        default="CRITICAL",
        alias="YFINANCE_LOG_LEVEL",
        description=(
            "Level for yfinance's own logger. yfinance logs Yahoo's routine "
            "'no data' answers (e.g. 404 'No fundamentals data found' for most "
            "non-US listings) at ERROR, so its output is hidden by default. "
            "Set DEBUG to troubleshoot yfinance itself."
        ),
    )
    yfinance_news_scrape_delay_seconds: float = Field(
        default=0.5,
        ge=0.0,
        le=10.0,
        alias="YFINANCE_NEWS_SCRAPE_DELAY_SECONDS",
        description=(
            "Seconds the yfinance sweep waits before each article page it scrapes "
            "for a ticker's news, so the news sites are not hit back to back. "
            "Must be in [0, 10]; 0 scrapes without a pause."
        ),
    )

    # External HTTP sources. A breaker's max_attempts is the failure count at which
    # it refuses calls while its back-off window is open; request attempts count
    # the first try; timeouts are passed to requests.
    breaker_yfinance_max_attempts: int = Field(
        default=10, ge=1, alias="BREAKER_YFINANCE_MAX_ATTEMPTS"
    )
    breaker_fred_max_attempts: int = Field(
        default=8, ge=1, alias="BREAKER_FRED_MAX_ATTEMPTS"
    )
    fred_request_attempts: int = Field(default=5, ge=1, alias="FRED_REQUEST_ATTEMPTS")
    fred_request_timeout_seconds: float = Field(
        default=30.0, gt=0, allow_inf_nan=False, alias="FRED_REQUEST_TIMEOUT_SECONDS"
    )
    fred_retry_base_delay_seconds: float = Field(
        default=1.0,
        gt=0,
        allow_inf_nan=False,
        alias="FRED_RETRY_BASE_DELAY_SECONDS",
        description=(
            "Base of the full-jitter exponential backoff between FRED attempts: each "
            "wait is drawn from 0 to the smaller of FRED_RETRY_MAX_DELAY_SECONDS and "
            "base * 2**attempt. An error that is_transient_network_error flags trips "
            "the FRED circuit breaker instead; when attempts remain it sleeps a short "
            "jitter this base does not scale, and the next attempt goes through the "
            "breaker's check, which, while a window is open, sleeps it out, or refuses "
            "the attempt when BREAKER_FRED_MAX_ATTEMPTS or more failures are counted."
        ),
    )
    fred_retry_max_delay_seconds: float = Field(
        default=60.0,
        gt=0,
        allow_inf_nan=False,
        alias="FRED_RETRY_MAX_DELAY_SECONDS",
        description="Cap on one wait of that backoff.",
    )

    news_retention_days: int = Field(
        default=365,
        ge=0,
        alias="NEWS_RETENTION_DAYS",
        description=(
            "Days of per-ticker news kept in ticker_news; the weekly refetch "
            "deletes older articles. Each row stores the scraped article body, "
            "so the table grows by the day without it. 0 keeps everything."
        ),
    )

    yahoo_terms_acknowledged: bool = Field(
        default=False,
        alias="YAHOO_TERMS_ACKNOWLEDGED",
        description=(
            "Whether the operator acknowledged Yahoo's terms. `portopt setup` asks "
            "and `portopt start` passes the answer to the scheduler container; the "
            "daemon refuses to start while it is false (app/setup/terms.py). Manual "
            "one-shot CLI runs do not check it."
        ),
    )

    # Webhook URLs (Slack, Discord) carry their token in the path.
    notification_webhook_url: str | None = Field(
        default=None,
        alias="NOTIFICATION_WEBHOOK_URL",
        repr=False,
    )

    debug: bool = Field(default=False)
    environment: str = Field(default="development")

    @model_validator(mode="after")
    def _apply_docker_secret_files(self) -> "Settings":
        """Override secret fields from mounted Docker-compose secret files.

        In the container each secret is mounted at ``$PORTOPT_SECRETS_DIR/<field>``
        (default ``/run/secrets``). A file with content wins over env/.env (the
        compose secret is source of truth), value stripped. Missing or empty files
        leave the env/default value: ``compose_secrets.render`` writes an empty
        placeholder for every secret the store lacks, and that must not shadow a
        key supplied through ``.env``. An unset secret stays "". An unreadable
        file (compose bind-mounts keep the 0600 host owner, which the container
        user may not match) also falls back, with a warning, instead of crashing
        the daemon at import.
        """
        secrets_dir = Path(os.getenv("PORTOPT_SECRETS_DIR", "/run/secrets"))
        for field in _SECRET_FILE_FIELDS:
            secret_path = secrets_dir / field
            if not secret_path.is_file():
                continue
            try:
                value = secret_path.read_text(encoding="utf-8").strip()
            except OSError as exc:
                logger.warning(
                    "Ignoring unreadable secret file %s (%s); using env/default",
                    secret_path,
                    exc.strerror or type(exc).__name__,
                )
                continue
            if value:
                setattr(self, field, value)
        return self

    @property
    def is_production(self) -> bool:
        return self.environment == "production"

    @property
    def is_development(self) -> bool:
        return self.environment == "development" or self.debug


settings = Settings()
