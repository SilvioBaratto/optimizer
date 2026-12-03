# portopt-db

Shared data-access package for the portopt Postgres database: SQLAlchemy `Base` +
models, repositories, the `DatabaseManager` engine/session layer, and the **single**
Alembic migration tree.

Internal workspace package (not published), consumed by `ingestion` and by `fund`.
`portopt-core` (the optimizer library) must **never** depend on this — it stays DB-free.

## Consumers and versioning

The package is versioned with the rest of the workspace and resolved through
`[tool.uv.sources]`, so a consumer always builds against the checkout it sits in. What a
consumer may rely on is the surface it imports: the models, the repositories, `RepositoryBase`,
`DatabaseManager`, `portopt_db.ports` (the `PriceReader`, `FxRateReader` and `UniverseReader`
protocols and the frozen dataclasses they return), `portopt_db.data_jobs` (the table of the
13 ingestion data jobs, `validate_args`, `build_argv` and `slot_for`; standard library only),
`portopt_db.data_job_requests` (the stdlib-only `DataJobRequestPort`, `RequestRecord` and
`RequestAlreadyActiveError`), `DataJobRequestRepository` (the queue of data job start
requests over `background_jobs`) and `portopt_db.resilience` (the `CircuitBreaker` protocol, `DbCircuitBreaker`,
`BreakerConfig`, `DatabaseUnavailableError`, `BreakerState`, `ProbeTicket`,
`is_connectivity_failure`, the breaker defaults, the validator and the environment parsers
`parse_failure_threshold` and `parse_reset_timeout`) and `portopt_db.migration_state` (whether
a database is empty, at the migration head or behind it, which the container entrypoints and
`portopt start` / `portopt migrate` ask before migrating). A change to that surface, or to a table a consumer reads, goes in
`CHANGELOG.md`, and the consumer's tests change in the same pull request.

## Migrations

Migrations run **only** from here. `alembic.ini` lives in this directory, so run
alembic from it, and export `DATABASE_URL` first: `alembic/env.py` reads only that
process variable (never a `.env` file) and refuses to run without it.

```bash
export DATABASE_URL=postgresql://postgres:postgres@localhost:54320/optimizer_db
cd packages/portopt-db && uv run --package portopt-db alembic upgrade head
```

### Commands

Every command needs the database URL and the package directory. Point `DATABASE_URL` at
a scratch database when you are rehearsing.

```bash
export DATABASE_URL=postgresql://postgres:postgres@localhost:54320/optimizer_db
cd packages/portopt-db

# Generate a revision: the id is hex, never typed by hand, and the file name is dated
uv run alembic revision -m "short description" --head <current head>

# Validate: models match the migrations, then a window of revisions round-trips
uv run alembic upgrade head
uv run alembic check
uv run alembic downgrade 70393a606218
uv run alembic upgrade head

# Roll back one revision, or to a named one
uv run alembic downgrade -1
```

### Writing a revision

- Generate it with the revision command above. New revision files get a dated prefix from
  `file_template` in `alembic.ini`, so the file names sort in execution order. Existing
  files keep their names.
- A revision is atomic and takes the migration advisory lock (`alembic/env.py`). Keep it
  to one concern.
- It needs a working `downgrade()`. A revision that cannot be undone, because it deletes
  data, instead raises `NotImplementedError` **and** declares a module-level
  `IRREVERSIBLE_REASON` that says what was destroyed and where the restore source is.
  `tests/test_irreversible_migrations_declare_reason.py` fails without the constant.
- Take a database dump before applying a destructive revision. Restoring from it is the
  only way back for the revisions listed in that test. A revision that deletes data but
  keeps a structure-only `downgrade()` is recorded under "Destructive migrations" below.
- Two branches that each add a head are joined by a merge revision (for example
  `70393a606218`). `tests/test_alembic_single_head.py` and
  `tests/test_alembic_chain_integrity.py` keep exactly one head and an unbroken chain.

### Validation before a deploy

The `postgres-integration` CI job builds an empty database and runs the validation
sequence from the commands block (upgrade, check, the downgrade window and back) and then
the integration suite below. A model that changed without a migration fails the check, and
one of the seven most recent revisions that cannot be reversed fails the round trip. Run the
same sequence against a scratch database before you merge a revision.

### Rolling back

Stop the daemons first (one daemon per database), then use the downgrade command from the
block above. A revision whose `downgrade()` raises is a one-way door: restore the dump
instead. Rehearse a rollback on a scratch database before doing it on a live one.

### Destructive migrations

The preferred rule (standard 3.7) is a migration that can be reversed without losing data.
Two revisions deliberately break it. This section records the deviation (standard 1.3):
what each deletes, why, and the backup step.

Both deletions have the same reason. The integrations whose data they remove were taken
out of this public repository because their terms conflict with an open repository, so
their stored data is intentionally not kept, and neither revision archives it first. Neither
runs on its own against a database that holds data: before the upgrade, the scheduler and
fund entrypoints ask `python -m portopt_db.migration_state`, which exits 3 when revisions
are pending over data, and the container then stops without migrating. `portopt start`
asks the same before it starts or recreates the scheduler or fund (it brings up only the
db service to ask), and `portopt setup` does not migrate such a database either. Only an
empty database (a fresh install) or one already at head is migrated on start, unless
`PORTOPT_AUTO_MIGRATE=true` restores migrating on every start for a stamped database that
is behind. A database with tables but no Alembic stamp is never migrated, not even with
that opt-out or by `portopt migrate`: nothing can tell which revisions already ran there.
Dump it yourself, record the revision its schema matches with Alembic's stamp command,
then run `portopt migrate`; or restore a dump of a stamped database into a new database.

| Revision | What `upgrade()` deletes | What `downgrade()` restores |
| --- | --- | --- |
| `2266e24c509f` (`drop_trading_212_columns`) | The data in `exchanges.t212_id`, `instruments.t212_ticker` and `instruments.is_t212_tradeable`: the removed broker's exchange ids, ticker mapping and tradability flag. | The three columns, nullable and empty. |
| `8ed6504aee6a` (`drop_macro_scraper_tables`) | The six tables `economic_indicators`, `economic_indicator_observations`, `trading_economics_indicators`, `trading_economics_observations`, `bond_yields` and `bond_yield_observations`, with all their rows: the stored macro-indicator forecasts and bond-yield history of the two removed scrapers. | The six tables, empty, with their columns, constraints and indexes. |

Backup step: when a start stops on pending migrations, run `portopt migrate` from the
checkout. It lists the pending revisions and asks, stops the scheduler and fund, takes a
`pg_dump --format=custom` of the whole database with the db container's own client
tools, and accepts it only once `pg_restore --list` shows the data of every table and a
full `pg_restore` read succeeds. Only then does it upgrade the database to head; if the
dump or its check fails, nothing is migrated. The dump is written to
`~/.portopt/backups/optimizer_db-<YYYYmmdd>-<HHMMSS>-pre-migrate.dump` (a folder created
with mode `0700`, outside the checkout because a checkout may be synced between machines);
`--backup-dir` or a `backup_dir` key in `~/.portopt/config.toml` chooses another folder.
Old dumps are never deleted. `--no-backup --yes` migrates without one. The docstring of
`8ed6504aee6a` asks for a dump before that revision runs; `portopt migrate` is what now
enforces it.

For a database outside the compose stack, take the dump yourself before you migrate:

```bash
pg_dump --format=custom --file=optimizer-before-migration.dump "$DATABASE_URL"
```

A downgrade restores structure only, never the deleted rows. The dump is the only way
back to the data (`pg_restore` it into a scratch database to read it). Rehearse the
upgrade and the downgrade on a scratch database first, as under "Validation before a
deploy".

## Tests

The default suite runs on in-memory SQLite and needs nothing:

```bash
cd packages/portopt-db && uv run pytest
```

The tests marked `integration` need a real PostgreSQL, because SQLite drops the
`ON CONFLICT ON CONSTRAINT` target and never installs the `human_audit_log` triggers.
They skip unless `PORTOPT_TEST_DATABASE_URL` is set. They fail before connecting when that
URL could reach a database they must not touch (`tests/_live_database_guard.py`):

- a database whose name does not end in `_test`;
- port 54320, where the compose stack publishes its database;
- the same host, port and database as `DATABASE_URL` (`localhost` and `127.0.0.1` count as
  one host, and an omitted port as 5432). A `_test` database on the same server as
  `DATABASE_URL` is allowed: CI runs that way, with one service container.

The guard reads the connection parameters SQLAlchemy's psycopg2 dialect would hand libpq
for that URL: the host, port and database in the URL itself and in its query string
(`?host=`, including `host:port` and comma-separated lists, `?hostaddr=`, `?port=`,
`?dbname=`). For each of the host, the host address, the port and the database that
the URL leaves out, it uses `PGHOST`, `PGHOSTADDR`, `PGPORT` or `PGDATABASE`; the first
three may be comma-separated lists, `PGDATABASE` is one name. A URL, or a `PGPORT` it
needs, that it cannot read is refused with a reason naming it. It does not read a
`service=` entry (`PGSERVICE`, `pg_service.conf`), so do not use one for the test
database.

```bash
docker run -d --rm --name portopt_test_pg -e POSTGRES_PASSWORD=postgres \
  -e POSTGRES_DB=portopt_test -p 127.0.0.1:54399:5432 postgres:16
cd packages/portopt-db && \
  PORTOPT_TEST_DATABASE_URL=postgresql://postgres:postgres@localhost:54399/portopt_test \
  uv run pytest tests/integration -m integration
```

## Schema

The schema has 62 tables. Most hang off `instruments`; the rest stand alone. The diagram
shows the foreign keys that exist, not every column.

```mermaid
erDiagram
    exchanges ||--o{ instruments : "exchange_id"
    instruments ||--o{ price_history : "instrument_id"
    instruments ||--o{ ticker_profiles : "instrument_id"
    instruments ||--o{ financial_statements : "instrument_id"
    instruments ||--o{ dividends : "instrument_id"
    instruments ||--o{ ticker_news : "instrument_id"
    instruments ||--o{ etf_metadata : "instrument_id"
    background_jobs ||--o{ background_job_errors : "job_id"
    macro_news ||--o{ macro_news_themes : "news_id"
    agent_runs ||--o{ agent_decisions : "run_id"
    paper_orders ||--o{ positions : "paper_order_id"
```

The other 28 per-instrument tables (holders, estimates, ETF holdings, options) reference
`instruments` the same way as `price_history`: all 34 have `ON DELETE CASCADE`, so deleting
an instrument deletes its rows in every one of them. These tables carry no foreign key: `human_audit_log` (append-only, protected by
triggers), `pinned_instruments` (keyed by ticker text), `fred_observations` (keyed by
series id) and `macro_news` (keyed by its article id).
