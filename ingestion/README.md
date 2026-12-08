# Ingestion daemon

Headless data-ingestion service for the optimizer database. APScheduler runs in-process;
there is **no HTTP API**. It fetches market, fundamental, and macro data into PostgreSQL on
a schedule, and exposes Prometheus metrics.

It does not depend on the `optimizer` library — this side ingests, it does not optimize.

The database layer (models, repositories, connection manager, and the Alembic migration
tree) lives in the shared **`portopt-db`** package (`packages/portopt-db/`), a `uv`-workspace
sibling. The daemon imports it as `portopt_db` and keeps only services, the scheduler, the
CLI, schemas, and the `jobs` repository behavior. Migrations are owned by `portopt-db` and
run from there.

## Run

The daemon fetches its data from Yahoo Finance through yfinance, an unofficial client,
and Yahoo's terms (https://legal.yahoo.com/us/en/yahoo/terms/otos/index.html) restrict
automated access and commercial use. `portopt setup` shows them and records your
acknowledgement in `~/.portopt/config.toml` (non-interactively: `--accept-yahoo-terms`
or `PORTOPT_ACCEPT_YAHOO_TERMS=1`), and `portopt start` passes it to the scheduler
container as `YAHOO_TERMS_ACKNOWLEDGED` (it stops, naming `portopt setup`, when there is
none). Without it the worker logs why and exits with status 2 before it serves metrics
or starts the scheduler; in the container, the entrypoint has already waited for the
database and applied the migrations by then. Run it any other way and you
set `YAHOO_TERMS_ACKNOWLEDGED=true` yourself, once you have read the terms: in the shell
or the root `.env` for `docker compose`, in the shell or `ingestion/.env` for a daemon
run on the host. Manual `python -m app.cli` commands do not check it.

```bash
export YAHOO_TERMS_ACKNOWLEDGED=true       # after reading Yahoo's terms
docker compose --profile ingestion up -d   # db + adminer + scheduler
docker compose logs -f scheduler
```

Locally (from the workspace root):

```bash
uv sync --all-packages --all-extras
export DATABASE_URL=postgresql://postgres:postgres@localhost:54320/optimizer_db   # alembic reads only this variable, never .env
(cd packages/portopt-db && alembic upgrade head)   # migration owner
YAHOO_TERMS_ACKNOWLEDGED=true uv run --package portopt python -m app.worker   # blocks until SIGTERM/SIGINT
```

## Scheduled jobs

| Job | Default | What it does |
|-----|---------|--------------|
| `daily_pipeline` | `0 7 * * *` | fx → yfinance → daily FRED series → news → digest |
| `midday_news` | `0 14 * * *` | news (afternoon refresh) |
| `universe_build` | `0 2 * * sat` | instrument universe from the yfinance Screener (Saturday) |
| `weekly_refetch` | `0 3 * * sat` | full yfinance rebuild (5y), Saturday after Friday close |
| `weekly_market_wide` | `0 4 * * sat` | sector/industry structure, calendars, market summaries, full option chains |
| `fred_monthly` | `0 8 1 * *` | every FRED series (daily-frequency ones also run in `daily_pipeline`) |
| `orphan_reaper` | every 300s | fails (or reclaims) jobs whose heartbeat lease expired |
| `data_request_poller` | every 5s (`SCHEDULER_DATA_REQUEST_POLL_SECONDS`) | starts the data jobs that `--detach` and the cockpit's Data view ask for |

`daily_pipeline` gates news on the yfinance step succeeding, so a failed fetch skips the
news scrape rather than layering it over stale data.
`universe_build` runs before `weekly_refetch` because every other step iterates the
`instruments` table it writes. `weekly_market_wide` runs after `weekly_refetch` so the
option-chain sweep sees the freshly rebuilt universe.

## Manual runs

Same job-slot, heartbeat, and progress path as the scheduler — so a manual run is refused
with `JobAlreadyRunningError` if the scheduler is already running that step, instead of
double-fetching.

On the host, `portopt <job>` runs the job in the scheduler container for you: it runs
`python -m app.cli <job> ...` there with `docker compose exec`, in the foreground, so you
see the output and get the job's own exit status. The scheduler has to be running; if it
is not, the command exits 1 and names `portopt start`. The container's environment
applies, not the host's. `portopt <job> --detach` instead leaves a start request and
returns (see *Data job requests* below), and `--help` is answered on the host.

```bash
portopt daily
portopt yfinance --mode full --period 5y
portopt yfinance --mode full --period 5y --detach
```

Typed in the container, or with `python -m app.cli`, nothing is forwarded: `python -m app.cli`
never forwards, and `PORTOPT_RUN_LOCAL=1` (the `scheduler` service sets it) makes `portopt
<job>` run the step in its own process. Each of these runs the job directly:

```bash
docker compose exec scheduler python -m app.cli daily
docker compose exec scheduler python -m app.cli refetch-all
docker compose exec scheduler python -m app.cli yfinance --mode full --period 5y
docker compose exec scheduler python -m app.cli universe
docker compose exec scheduler python -m app.cli fx
docker compose exec scheduler python -m app.cli fred
docker compose exec scheduler python -m app.cli news
docker compose exec scheduler python -m app.cli market-structure
docker compose exec scheduler python -m app.cli calendars
docker compose exec scheduler python -m app.cli market-summary
docker compose exec scheduler python -m app.cli options
docker compose exec scheduler python -m app.cli add-instrument VWCE.DE --asset-class equity --pin
docker compose exec scheduler python -m app.cli daily-events
docker compose exec scheduler python -m app.cli daily-events --backfill 2026-01-01:2026-09-30
```

`add-instrument` is the way to put an instrument the Screener misses, or classifies wrongly
(the build labels ETFs from their names), into the universe. It
checks the ticker on Yahoo (type, venue, price history), stores the instrument row, fetches 5y
of prices and the ETF fund data, and with `--pin` records the ticker in `pinned_instruments`
under source `manual` so the weekly universe build keeps it, leaves its classification alone,
and never marks it delisted. An ETF needs an explicit `--asset-class`.
Unlike the step commands it claims no job slot, like `daily-events --backfill`. It runs in
the scheduler container like every data command, so `portopt add-instrument` needs the
scheduler running (`portopt start` always starts it; a stack brought up by hand with
`docker compose --profile fund up -d` has none; setting `PORTOPT_RUN_LOCAL=1` on the command
runs it in the host process against the database `DATABASE_URL` names, `localhost:54320` by
default, with no scheduler container), and it has no `--detach`. The host
`portopt` shim runs a non-editable snapshot of `app/`, so a new command or entry point
appears there only after
`uv tool install --reinstall --force --from ./ingestion portopt` (`--force` lets uv replace an
`optimizer` link an older setup left in `~/.local/bin`; without it uv stops with "Executable
already exists" when that link still points at an existing script); in the container it needs an image rebuild (`portopt start --rebuild`).
The console entry of `portopt` is `app.cli:main`, and only that entry forwards a data command
to the scheduler container: an install made before it kept the old entry script and runs every
job in the host process. The version number does not change between pulls, so reinstall with
`--reinstall-package portopt` (`--reinstall` covers every package, as above) or uv reuses its
cached build.

Single-step commands exit non-zero when the step did not complete, so shell drivers can gate
on them. The composite commands `daily` and `refetch-all` always exit 0, even when a step
failed or was refused, so read the logs or `background_jobs` for per-step outcomes.
`scheduler/fetch.sh` and `scheduler/refetch_all.sh` are thin wrappers over them and hand that
exit status through unchanged, so they are not a failure signal either.

### Data job requests

`portopt <job> --detach` and the cockpit's Data view start a job without holding a terminal
open. Each leaves one `background_jobs` row of job type `data_request:<job>` (no migration:
the table is the one the scheduler already uses) and the `data_request_poller` picks it up.
Only a few facts matter to an operator:

- The scheduler checks the row again, builds a fixed argument list with
  `portopt_db.data_jobs.build_argv` and starts `python -m app.cli <job> ...` as a child
  process with no shell and no standard input. The job claims its own slot and writes its
  own progress, as a manual run does. At most `SCHEDULER_DATA_REQUEST_MAX_CHILDREN` (3)
  children run at once.
- A job with a request already pending or running refuses a second one. The poller fails a
  request nobody took within `SCHEDULER_DATA_REQUEST_MAX_AGE_SECONDS` (120) as `expired`,
  so a request made while the scheduler was down never starts long afterwards. Only the
  poller expires: with the scheduler stopped the row stays `pending` and the job refuses a
  new request until the scheduler runs again.
- A failed `add-instrument` request carries the command's own `add-instrument: <text>` line,
  the one message a data command's CLI prints for a person. Every other failed request
  reads `exited with status <N>; see the scheduler log`, or `could not start the job; see
  the scheduler log`. The scheduler log (`docker compose logs -f scheduler`) has every line
  the child wrote, as `data-request <job>: <line>`.
- A finished `daily` or `refetch-all` request reads `completed: finished; see the rows of its
  steps`. The two composites exit 0 whatever their steps did and own no slot row, so the
  Data view's rows for `fx`, `yfinance`, `fred` and the other steps say how each went.
- `portopt <job> --detach` prints `<job>: started in the scheduler (request <id>). Follow it
  in the cockpit's Data view.` once the scheduler has started the job. Progress is in the
  Data view and the scheduler log; `portopt status` reports Docker and service health only.
- Keep `SCHEDULER_DATA_REQUEST_POLL_SECONDS` (5) and `SCHEDULER_DATA_REQUEST_MAX_AGE_SECONDS`
  well below `SCHEDULER_ORPHAN_HEARTBEAT_TIMEOUT_SECONDS`, or the orphan reaper fails a running
  request whose child is alive.

## Observability

No polling endpoint. Job state lives in three places:

- **Logs** — `docker compose logs -f scheduler`
- **`background_jobs` table** — status, progress, errors, heartbeat, worker host/pid
- **Prometheus** — `http://localhost:9000/metrics`: `jobs_started_total`,
  `jobs_completed_total`, `jobs_failed_total`, `job_duration_seconds`, `jobs_in_progress`,
  all labeled by `domain`. Also the container healthcheck target.

Set `NOTIFICATION_WEBHOOK_URL` for a Discord/Slack POST on job failure.

## Operational notes

- **Run exactly one daemon per database.** APScheduler 3.x forbids sharing a job store
  between schedulers, so one process owns the cron triggers. This is the correct standard
  mitigation, not a defect — see *Scaling* below for the sanctioned multi-replica path.
- **Liveness is a heartbeat lease.** A running job renews `last_heartbeat_at` every
  `SCHEDULER_HEARTBEAT_CADENCE_SECONDS` (30s); the orphan reaper only touches a claim once the
  lease TTL (`SCHEDULER_ORPHAN_HEARTBEAT_TIMEOUT_SECONDS`, 300s = 10× cadence) elapses with no
  renewal. It is the renewal — not a flat timeout — that keeps a long synchronous step (the
  multi-minute yfinance fetch, the full option-chain sweep) from being falsely reaped. Host and
  PID are no longer part of the decision, so the daemon is portable (Windows/macOS dev) and
  two daemons never reap each other's live jobs. The renewal also needs progress: a step that
  reports none for `SCHEDULER_STEP_STALL_TIMEOUT_SECONDS` (3600s) stops renewing, so a step
  wedged on a lock is reaped instead of holding its job slot until the next restart.
- **Orphan strategy — `SCHEDULER_ORPHAN_STRATEGY` (`fail` | `reclaim`, default `fail`).**
  `fail` marks a dead-worker job failed; the next cron re-runs it. `reclaim` additionally
  re-dispatches the step immediately (at-least-once self-healing), capped by
  `SCHEDULER_ORPHAN_MAX_RECLAIM_ATTEMPTS` (default 3). **Only enable `reclaim` once every
  fetch write is an idempotent upsert** — re-running a non-idempotent job duplicates rows.
- **Clean shutdown.** On SIGTERM the daemon stops claiming new jobs and drains in-flight work
  for up to `SCHEDULER_SHUTDOWN_DRAIN_TIMEOUT_SECONDS` (30s), then force-exits. Before the
  drain it stops the child processes of data job requests: up to `CHILD_STOP_TIMEOUT_SECONDS`
  plus `_KILL_REAP_SECONDS` for each child it has to kill (both in
  `app.services.jobs.data_requests`), for as many children as
  `SCHEDULER_DATA_REQUEST_MAX_CHILDREN` allows. Size the container `stop_grace_period` /
  `terminationGracePeriodSeconds` above the drain plus that (compose ships `60s`, and the
  comment above it works the sum out; the compose default is only 10s) so the drain is not
  SIGKILLed mid-write. Raise both together to drain long fetches cleanly.
- **Migration `d1e2f3a4b5c6` is one-way.** It drops the 17 non-ingestion tables and its
  `downgrade()` raises. Restore from a dump taken before the upgrade.

## Scaling

One daemon per database is the design now. The workload is a few dozen long-running jobs a
day (a yfinance fetch over thousands of tickers, a full option-chain sweep); the cost is network
latency to the sources, which a bigger scheduler does not remove — so a distributed task
queue would add operational weight for no gain.

If fetch wall-clock time ever exceeds the daily window, the sanctioned path is **leader
election with a PostgreSQL advisory lock** (`pg_try_advisory_xact_lock`): replicas compete,
only the lock-holder fires the cron triggers, the rest stay hot standby or fetch-only
workers. It reuses the existing Postgres — no Redis, no Redlock. Not built; documented so the
next person does not re-derive it.

> **Deployment caveat:** PgBouncer *transaction* pooling breaks session-level advisory locks.
> Use the transaction-scoped variant of the lock.

APScheduler 4.x sanctions multi-scheduler job stores explicitly, but was pre-release at this
project's cutoff — **do not plan a scale-out on 4.x without re-validating this section.**

## Layout

```
app/
  worker.py        daemon entrypoint (terms check → metrics → init_db → reap orphans → bootstrap → scheduler)
  cli.py           manual runs (Typer)
  database.py      thin factory: builds DbConfig from settings → portopt_db.DatabaseManager
  services/
    jobs/          APScheduler wiring + BackgroundJobService
    market_data/   yfinance client + bulk fetch, FX, calendars, market structure/summary, options
    macro/         FRED series fetch, macro news scraping
    universe/      yfinance-Screener universe build
    infrastructure/ circuit breaker, rate limiter, retry, TTL cache
  repositories/
    jobs/          BackgroundJobRepository (behavior stays here); domain repos re-exported
                   from portopt_db.repositories
  schemas/         typed step arguments + progress payloads

# Models, domain repositories, engine, and Alembic live in the shared package:
../packages/portopt-db/src/portopt_db/   base, models/, repositories/, engine, config
../packages/portopt-db/alembic/          the single migration tree
```

## Tests

```bash
pytest                                              # in ingestion/
pytest --cov=app --cov-branch --cov-fail-under=80   # CI gate: one blended statement+branch floor
```

SQLite in-memory, SAVEPOINT-per-test. There is no `client` fixture — tests drive service,
repository, and scheduler functions directly.
