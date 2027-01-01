# Optimizer

> Portfolio optimization in one **uv workspace**: a composable skfolio /
> scikit-learn optimization **library**, a scheduled market-data **ingestion
> daemon** that keeps PostgreSQL fresh, a shared **database layer**, and an agentic
> **bridge** (`fund`) where the optimizer computes candidate portfolios, you choose,
> and orders are paper tickets only — four packages, one shared virtual environment.

![Python](https://img.shields.io/badge/python-3.12%20%7C%203.13-blue)
![License](https://img.shields.io/badge/license-PolyForm--Noncommercial--1.0.0-orange)
![Lint: Ruff](https://img.shields.io/badge/lint-ruff-000000)
![Types: mypy | pyright](https://img.shields.io/badge/types-mypy%20%7C%20pyright-2a6db2)

---

## Notices

- **Not investment advice.** Optimizer is research and education software. Its output
  (weights, candidate portfolios, scenarios, simulated orders) is the result of a model
  run under assumptions you set. It is not a personal recommendation, investment advice,
  portfolio management, or an offer to buy or sell any instrument, and nothing here is
  provided by a regulated firm. You alone decide whether to act on any output.
  Simulations and backtests do not predict future results; you can lose money.
- **No broker execution.** The software places no orders with any broker. The `fund`
  component records simulated (paper) orders only.
- **Your data and LLM providers.** The `fund` component sends the data you give it
  (holdings, constraints, your optimisation inputs, ESG preferences) to the LLM provider
  you configure (Ollama Cloud by default). Choose a provider whose terms you accept, or
  run a local model. Do not enter data you are not willing to share.
- **Third-party data.** Market data comes from third parties (Yahoo Finance through the
  unofficial yfinance library, FRED). You, not the project, are the party to their
  terms; use is limited to personal, non-commercial research. The ingestion's news step
  also downloads the full text of the articles Yahoo's news feeds link to, from the
  news publishers' own sites, and each publisher's terms apply to what you fetch.
  `portopt setup` shows Yahoo's terms and asks you to acknowledge them (`--accept-yahoo-terms` in a
  non-interactive setup), and the ingestion daemon will not start without that
  acknowledgement. The project is not affiliated with, endorsed by or sponsored by
  Yahoo or any data provider. Do not redistribute data this software downloads.
- **Licence.** Source-available under PolyForm Noncommercial 1.0.0 (not an OSI-approved
  licence). No warranty and no liability, to the extent the law allows. No hosted
  service, no fees, no individual support.

---

## What's in here

This repository is not a single program — it is a workspace of four cooperating
Python packages that share one virtual environment but keep strict import
boundaries:

| You want to… | Use | Needs a database / Docker? |
|---|---|---|
| Build and tune portfolio-optimization pipelines in your own code | the **`optimizer`** library (`portopt-core`) | **No** — pure Python (numpy/pandas/skfolio) |
| Keep a PostgreSQL store of market / fundamental / macro data fresh on a schedule | the **`portopt`** ingestion daemon | Yes — PostgreSQL (via Docker) |
| Share models, repositories and migrations across packages | the **`portopt-db`** layer | Yes — it *is* the DB layer |
| Have the optimizer compute candidate portfolios that LLM agents prepare and describe, then choose one yourself (paper tickets only) | the **`fund`** bridge (`portopt-fund`) | Yes — PostgreSQL + a chat-model endpoint (DeepSeek on Ollama Cloud by default; any of ten providers via `LLM_PROVIDER`) |

The **library installs and runs with zero Docker/DB dependency**. Docker +
PostgreSQL are required only for the ingestion daemon and the fund bridge, which
persist data. If all you want is optimization, install `portopt-core` and skip
the rest.

---

## Quick start

Two commands are installed. **`portopt`** runs the stack and the data jobs.
**`optimizer`** starts the stack and opens the app.

```bash
# macOS / Linux (Windows: see Installation below). Needs git; it also runs the wizard.
curl -LsSf https://raw.githubusercontent.com/SilvioBaratto/optimizer/development/install.sh | bash

portopt setup   # the installer ran it once; run it again to change a key or a setting
optimizer       # in a new terminal: start the stack (asks for your passphrase), open the cockpit
```

On a fresh machine the installer puts `~/.local/bin` on your PATH for shells started
afterwards, so run `optimizer` in a new terminal.
`optimizer` brings the stack up as `portopt start` does and opens the cockpit, a
terminal app with ten views, a price chart, screens of stored data and a table browser,
inside the fund container; `optimizer <portfolio-uuid>` opens it on one portfolio. It needs
the fund engine, which `portopt start` runs only when a model backend is configured:
without one, `optimizer` says so and exits 1.

The cockpit's Stack view starts, stops, migrates, sets up and checks the stack by closing
the cockpit, running the matching `portopt` command in the same terminal and reopening
the cockpit while the fund engine runs (not after a stop, which leaves it closed). Its
Data view lists the ingestion jobs with their last run and progress and starts one in the
background, with the cockpit still open. The same jobs are `portopt` commands:
`portopt <job>` runs the job in the scheduler container, and `portopt <job> --detach`
starts it there and returns. `portopt --help` lists the commands in three groups, Stack,
Data and Fund.

---

## Architecture

Four workspace members, one shared venv (`uv sync` resolves them together):

| Directory | Dist name | Import name | Role |
|---|---|---|---|
| `packages/portopt-core/` (declared from the repo-root `pyproject.toml`) | `portopt-core` | `optimizer` | Pure-Python optimization library (DB-agnostic, sklearn/skfolio-based) |
| `ingestion/` | `portopt` | `app` | Headless ingestion daemon (APScheduler in-process, no HTTP API) + the `portopt` CLI |
| `packages/portopt-db/` | `portopt-db` | `portopt_db` | Shared SQLAlchemy `Base` + models + repositories + `DatabaseManager` + the single Alembic tree |
| `fund/` | `portopt-fund` | `fund` | deepagents/langgraph bridge: *the optimizer computes candidate portfolios; you choose; paper tickets only* |

### Import boundaries (enforced by static import-scan tests)

Because there is one shared venv, install-time isolation does not exist — the
boundaries below are guarded by source-scan hygiene tests, not by what's
installed:

- `ingestion/` and `portopt-db/` do **not** import `optimizer`.
- `portopt-db/` carries no sklearn/skfolio stack.
- `optimizer` (`portopt-core`) does **not** import `portopt_db` — the library
  stays DB-free.
- `fund/` is the **only** member allowed to import both `optimizer` **and**
  `portopt_db`; `deepagents`/`langgraph` live only in `fund/`.

> The ingestion daemon *does* ship `scikit-learn` — not for optimization, but
> because yfinance's price-repair path (`repair=True`) imports
> `sklearn.cluster.DBSCAN`. Without it ~22% of tickers return empty history and
> get dropped. It is a data-layer dependency there.

### The optimization library

`optimizer` is a set of **composable primitives**, not a fixed end-to-end
runner. There is no `run_full_pipeline`; opinionated, DB-connected orchestration
lives in `fund/`. Every module follows the same convention: a **frozen
`@dataclass` config** + a **factory function** + **`str, Enum` types**.
Transformers are sklearn `BaseEstimator + TransformerMixin` and compose in
`sklearn.pipeline.Pipeline`.

**Module flow:**

```
prices → preprocessing → pre_selection → moments → views
       → optimization → validation → tuning → rebalancing
```

Plus the cross-cutting modules `factors/`, `synthetic/`, `scoring/`,
`universe/`, `distance/`, `cluster/`, `uncertainty_set/`, `linear_model/`,
`online/`, `fx/` and eight research tools that sit beside the pipeline and are not
part of it — **26 submodules** in total:

| Tool | What it gives you |
|------|-------------------|
| `risk/` | Value-at-Risk (historical, parametric, Cornish-Fisher, Monte Carlo) with expected shortfall, and a Kupiec / Christoffersen backtest of the forecasts |
| `simulation/` | GBM and bootstrap price paths, path summaries, and a Kelly-criterion toolkit |
| `strategies/` | Moving-average and momentum signals and a no-look-ahead weight backtest with proportional costs |
| `regression/` | OLS with Newey-West errors, a CAPM report, a security market line and Fama-French-style factor regressions |
| `plotting/` | plotly figures: correlation heatmap, efficient frontier, returns and volatility, security market line |
| `derivatives/` | Black-Scholes prices, Greeks and implied volatility, a binomial tree, a delta-hedging simulator |
| `credit/` | The Merton structural credit model: asset value and volatility, distance to default, spread |
| `statarb/` | Cointegration tests, a Kalman hedge ratio, z-score signals and PCA residual models (research only: the fund is long-only and paper-only) |

`validation/` also holds the probabilistic and deflated Sharpe ratio.

The `optimization` module exposes **fifteen optimizer builders** (each a frozen
config + `build_*` factory): Mean-Risk (`build_mean_risk`) and its
regime-blended and robust variants, HRP, HERC, NCO, Schur-Complementary, Risk
Budgeting, Max-Diversification, Distributionally-Robust CVaR, Stacking,
Benchmark-Tracker, and three naive baselines (Equal-Weighted,
Inverse-Volatility, Random). Full per-module inventories (covariance/mu
estimators, factor definitions, investability screens, presets) live in each
submodule's source and docstrings under `packages/portopt-core/optimizer/`.

---

## Requirements

- **Python ≥ 3.12** (all four packages; the numpy 2.5 / pandas 3.1 pins make
  3.12 a hard floor). CI runs 3.12 and 3.13.
- **[uv](https://docs.astral.sh/uv/)** — the workspace resolver / runner.
- **Docker + the `docker compose` v2 plugin** — only for the ingestion daemon
  and the fund bridge (they need PostgreSQL 16). Not needed for the library.
- Optional API key (ingestion): `FRED_API_KEY`. The universe is built from the
  yfinance Screener and needs no key.

---

## Installation

### 1. The optimization library only (no Docker, no DB)

```bash
# From a clone, into the current environment (the repo root declares `portopt-core`):
pip install -e .                            # editable install of dist `portopt-core`
```

Then `import optimizer` works with nothing else running. The library has no
sibling-package dependencies, so plain pip is safe here. The daemon and the fund
bridge are not: they depend on `portopt-db` / `portopt-core`, which exist only as
workspace paths that uv resolves (pip ignores `[tool.uv.sources]` and would look
those unpublished names up on PyPI), so install those two through uv.

### 2. The full platform (ingestion daemon)

The daemon ships an install wizard. The one-line bootstrap needs **git**: it clones
this repo, installs `uv`, installs the `portopt` CLI straight from it (the CLI and the
daemon are never published to PyPI, and this repo uploads nothing there;
`release.yml` builds only the `portopt-core` library), then launches the wizard:

```bash
# macOS / Linux
curl -LsSf https://raw.githubusercontent.com/SilvioBaratto/optimizer/development/install.sh | bash
# Windows (PowerShell)
powershell -c "irm https://raw.githubusercontent.com/SilvioBaratto/optimizer/development/install.ps1 | iex"
```

Both scripts pull from the `development` branch by default; set `PORTOPT_REF`
(a branch, tag or commit SHA) or `PORTOPT_REPO` before running to install a
different ref or fork.

`portopt` runs `docker compose` and renders its plaintext secrets inside a **checkout**
of this repo (it owns `docker-compose.yml`), and installing the CLI into a `uv` tool
venv does not provide one. The scripts therefore clone into `~/optimizer`
(`%USERPROFILE%\optimizer` on Windows; set `PORTOPT_HOME` to choose elsewhere, which
`install.sh` also accepts as `PORTOPT_DIR`), reuse that directory if it already holds a
checkout, and export `OPTIMIZER_REPO` for the wizard, which then remembers the location
in `~/.portopt/config.toml`, so `optimizer` finds the checkout from any directory (a
`--non-interactive` setup, or `--skip-path-install`, skips the PATH edit and the removal
of an old launcher link, and still records it). `install.sh` also launches the wizard
from inside the checkout and, on a re-run, updates an existing git checkout to
`PORTOPT_REF`; it refuses to touch a directory that is a checkout of some other repo.
Without a checkout,
`portopt setup` stops with "Cannot locate the optimizer checkout" before it persists
anything.

Equivalently, by hand — clone first, then run the from-clone front door:

```bash
git clone https://github.com/SilvioBaratto/optimizer && cd optimizer
./setup.sh      # setup.cmd / setup.ps1 on Windows; interactive wizard (see below)
```

To install the CLI yourself, point it at an existing checkout:

```bash
uv tool install --force "git+https://github.com/SilvioBaratto/optimizer.git@development#subdirectory=ingestion"
OPTIMIZER_REPO=/path/to/optimizer portopt setup
```

`--force` lets uv replace an `optimizer` link that an older setup left in `~/.local/bin`;
without it uv stops with "Executable already exists" when that link still points at an
existing script.

**`portopt setup`** first shows Yahoo's terms and asks you to acknowledge them
(declining stops it before any key or setting is stored; a `--non-interactive`
setup needs `--accept-yahoo-terms` or `PORTOPT_ACCEPT_YAHOO_TERMS=1`, and a re-run
does not ask again). It then verifies Docker + the compose plugin, validates your
FRED and LLM provider keys live, encrypts them (Fernet + scrypt) to
`~/.portopt/secrets.enc` (mode `0600`, passphrase never persisted), brings up
PostgreSQL (`docker compose up -d --wait db`), and applies the Alembic migrations.
It seeds no data. Re-run any time with `portopt setup`. The acknowledgement is kept
in `~/.portopt/config.toml`, and `portopt start` hands it to the scheduler as
`YAHOO_TERMS_ACKNOWLEDGED`: the ingestion daemon refuses to start (exit status 2)
without it. The LLM provider prompt says where your portfolio data goes: to the
provider you choose.

The stack commands (the Stack group of `portopt --help`):

```bash
portopt start     # decrypt secrets → render as compose secrets → docker compose up -d --wait (ingestion always, fund when an LLM backend is configured)
portopt stop      # stop the fund engine + delete its plaintext LLM keys (daemon + db keep running)
portopt stop --all  # stop the whole stack + delete every rendered plaintext secret
portopt status    # report Docker + service health (non-zero exit if anything is down)
portopt migrate   # back up the database (verified pg_dump), then apply pending migrations; asks first (--yes, --backup-dir, --no-backup)
```

> `portopt start` brings up the fund engine only when an LLM backend is configured
> (a local Ollama base URL, or the selected provider's key plus an explicit model
> id; Ollama Cloud is the default provider). Without one it starts the data
> pipeline alone and prints one line saying so; run `portopt setup --reconfigure`
> to add a backend, then `portopt start` again. Until then `optimizer` and
> `portopt fund` explain that the fund engine is not running instead of running.
>
> While it builds the images and waits for the services to report healthy,
> `portopt start` shows its progress. On a terminal that is one redrawn line with a
> bar, the BuildKit step count, the elapsed time and the step running now, then a
> spinner with the services' states (`db healthy, scheduler starting`). In a pipe, a CI
> log, `TERM=dumb` or with `NO_COLOR` set it prints one plain line per build step and
> per change of the states instead. Each phase ends with the time it took, and a build
> or start that fails ends with the last 40 lines of Docker's output.
>
> `portopt start` renders the encrypted secrets into git-ignored
> `./secrets/<name>` files. `portopt stop` deletes the LLM keys only the fund
> mounts, but keeps the FRED key the ingestion daemon mounts: the daemon
> restarts on its own and needs it. Run
> `portopt stop --all` to stop the daemon too and leave no plaintext on disk.
> It removes only the files this version renders: if you upgraded, delete by hand
> any file an earlier version left in `./secrets/` that this version no longer
> creates (the keys of an integration it no longer has).
> Both refuse while a fund command (`portopt fund run`, `portopt fund approve`) or the
> cockpit is running inside the fund container, because stopping it would kill that
> round mid-flight; add `--force` to stop anyway.

**Upgrading.** After you pull a new version, re-run the installer (`install.sh` or
`install.ps1`, or `setup.sh`, `setup.ps1` or `setup.cmd` in the checkout): it reinstalls
the `portopt` and `optimizer` commands from the new code. This matters for the data jobs:
`portopt <job>` forwards to the scheduler container only through the entry `app.cli:main`,
and an install made before that change keeps running them in the host process. To reinstall
by hand from a checkout: `uv tool install --force --reinstall-package portopt --from ./ingestion portopt`
(the version number does not change between pulls, so without `--reinstall-package` uv
can reuse its cached build). Then `portopt start` checks
the database before it rebuilds or starts anything. If the new code brings migrations the
database has not run yet and the database already holds data, the start stops and
says which revision the database is at and how far behind it is, because some
migrations delete data (see "Destructive migrations" in
[`packages/portopt-db/README.md`](packages/portopt-db/README.md)). Run
`portopt migrate`. It lists the revisions and asks, refuses while a round, an approval
or the cockpit is running in the fund
container, stops the scheduler and fund, writes a `pg_dump` of the whole database to
`~/.portopt/backups/optimizer_db-<YYYYmmdd>-<HHMMSS>-pre-migrate.dump`, checks that the
dump lists every table and reads back in full, and only then applies the
migrations. A folder portopt creates for the dumps is private (mode `0700`), and the
default one is outside the checkout; `--backup-dir` or a `backup_dir` key in
`~/.portopt/config.toml` picks another, which keeps its own mode (with a warning when
other users can read it), and old dumps are never deleted. If the dump, its check or
the upgrade fails or is interrupted by Ctrl-C, SIGTERM or SIGHUP (a closed terminal or a
dropped SSH session), the partial dump is removed and the scheduler and fund come back
on their previous code while the database is still at its earlier revision. Under
`nohup` an ignored SIGHUP stays ignored, so the migrate carries on; on Windows only
SIGTERM is handled. A `kill -9` or a power loss cannot be caught: it may leave the
`.partial` file and the stopped daemons behind, and a `kill -9` during the upgrade
leaves Alembic running, which can still commit. Delete a leftover `.partial`, rerun
`portopt migrate` (it says when nothing is left to do), then run `portopt start`
again. `portopt setup` does not
migrate such a database either. The scheduler and fund containers refuse it on their
own as well (exit status 3), so a plain `docker compose up` stops there too (`--wait`
fails at once, and `docker compose logs scheduler` shows the reason): Docker retries
them with a growing delay (measured at 3, 7, 13, 25 and 52 seconds, then about once a
minute), and they start once the database is at head. A
fresh install is still migrated on its first start. For an unattended setup,
`PORTOPT_AUTO_MIGRATE=true` (in the shell or the root `.env`) restores migrating on
every start, without a backup. A database whose tables carry no Alembic stamp is never
migrated, not even with that variable or `portopt migrate --no-backup`: nothing can tell
which migrations already ran there. The refusal says how to go on: dump it yourself,
record the revision its schema matches with Alembic's stamp command, then run
`portopt migrate`, or restore a dump of a stamped database into a new database.
Once the database is current, the start rebuilds the images when any one's sources
changed ("Rebuilding images: the checkout changed since they were built."), each of
them mostly from the build cache, and shows the build's progress as it goes; the
first build after an upgrade can take several minutes.

**First run.** Setup seeds no data, so a fresh database has an empty `instruments`
table. The first `daily_pipeline` (07:00, or run it straight away with
`docker compose exec scheduler python -m app.cli daily`) therefore builds the
universe first, a multi-minute yfinance Screener sweep, and then downloads prices
and fundamentals for every instrument it found. Plan for many hours: about 8,700
tickers on 14 exchanges took roughly 14 hours on the first reported install. The
scheduler logs a notice when it starts that download, later daily runs are
incremental and short, and an interrupted bootstrap resumes on the next run
because already-fresh data is skipped.

### 3. Developer setup (all four packages)

```bash
git clone https://github.com/SilvioBaratto/optimizer
cd optimizer
uv sync --all-packages --all-extras     # one venv with every member + every extra
export YAHOO_TERMS_ACKNOWLEDGED=true    # after reading Yahoo's terms; the scheduler needs it
docker compose --profile ingestion up -d # PostgreSQL (54320) + Adminer (18081) + scheduler (metrics 9000)
export DATABASE_URL=postgresql://postgres:postgres@localhost:54320/optimizer_db   # alembic reads only this variable, never .env
cd packages/portopt-db && alembic upgrade head   # apply migrations (single owner)
```

---

## Usage

### The optimization library

Feed **linear** returns (never log returns), keep temporal order, and compose
pre-selection + an optimizer into one flat sklearn `Pipeline`:

```python
from skfolio.preprocessing import prices_to_returns
from optimizer.optimization import MeanRiskConfig, build_mean_risk
from optimizer.pre_selection import PreSelectionConfig, build_portfolio_pipeline

# `prices`: a wide DataFrame — DatetimeIndex, one column per ticker.
X = prices_to_returns(prices)            # linear returns; runs OUTSIDE the pipeline

estimator = build_mean_risk(MeanRiskConfig())          # frozen config + factory
pipeline = build_portfolio_pipeline(                   # flattens pre-selection + optimizer
    estimator,
    pre_selection_config=PreSelectionConfig(),
)
pipeline.fit(X)
weights = pipeline[-1].weights_          # fitted skfolio optimizer exposes weights_
```

`build_portfolio_pipeline` flattens the steps so nested params are tunable via
`get_params()` (e.g. `"optimizer__l2_coef"`, `"drop_correlated__threshold"`).
`sector_mapping`, `expiration_dates` and an `outlier_protection_mask` are
optional keyword arguments (plain values, not queried from any database).

See each submodule's source and docstrings under
`packages/portopt-core/optimizer/` for every config, factory, preset and shape
contract, and the `skfolio`/`yfinance` skills under
[`.claude/skills/`](.claude/skills/) for API-level guidance.

### The ingestion daemon

Run the daemon (blocks; SIGTERM to stop) — normally via Docker Compose, but it
can run in-process:

```bash
YAHOO_TERMS_ACKNOWLEDGED=true uv run --package portopt python -m app.worker
```

It refuses to start (exit status 2) until Yahoo's terms are acknowledged: set the
variable only once you have read them, or let `portopt setup` record it for
`portopt start`.

It schedules eight jobs with APScheduler in-process (a `SQLAlchemyJobStore`):

| Job | Cadence |
|---|---|
| `daily_pipeline` | daily 07:00 |
| `midday_news` | daily 14:00 |
| `universe_build` | Saturday 02:00 |
| `weekly_refetch` | Saturday 03:00 |
| `weekly_market_wide` | Saturday 04:00 |
| `fred_monthly` | 1st of month 08:00 |
| `orphan_reaper` | on an interval |
| `data_request_poller` | on an interval, every 5 s by default |

`universe_build` runs **before** `weekly_refetch` (a stale universe caps
yfinance). `daily_pipeline` additionally builds the universe itself when
`instruments` has no active rows (a fresh install), so prices do not wait for the
first Saturday. The reaper is a pure **heartbeat lease**: it fails any active
(`pending`/`running`) job whose `last_heartbeat_at` is NULL or older than the
lease TTL — so **run exactly one daemon per database**. The poller starts the jobs that
`--detach` and the cockpit's Data view ask for (below).

Trigger the same work manually (same job-slot / heartbeat path). The data commands run
in the scheduler container, so `portopt <job>` typed on the host runs them there, in the
foreground, streams their output and hands back their exit status:

```bash
portopt daily
portopt refetch-all
portopt yfinance --mode full --period 5y
portopt yfinance --mode full --period 5y --detach   # start it in the scheduler and return
```

`--detach` is on every data command except `add-instrument`. It writes one start request
for the scheduler's poller, waits briefly for the poller to take it and prints
one line (`<job>: started in the scheduler (request <id>). Follow it in the cockpit's
Data view.`). Progress is in the cockpit's Data view and in the scheduler log; `portopt
status` reports Docker and service health, not a job's progress. A job that already has
a request pending or running is refused. Only the scheduler's poller expires a request
nobody took within `SCHEDULER_DATA_REQUEST_MAX_AGE_SECONDS` (120 by default), so with the
scheduler stopped the request stays pending and the job refuses a new one until the
scheduler runs again.

Running the same work in the container directly behaves as before and never forwards:

```bash
docker compose exec scheduler python -m app.cli daily
docker compose exec scheduler python -m app.cli refetch-all
docker compose exec scheduler python -m app.cli yfinance --mode full --period 5y
```

`PORTOPT_RUN_LOCAL=1` (set on the `scheduler` service in `docker-compose.yml`) makes
`portopt <job>` run the step in the current process, so the command typed inside the
container does not look for Docker. A forwarded run uses the container's environment,
not the host's. The host `portopt` forwards only from the entry `app.cli:main`, so after
pulling a new version reinstall it (see Upgrading); an older install keeps running the
jobs in the host process.

Full CLI surface (`portopt <command>` or `python -m app.cli <command>`), in the three
groups of `portopt --help`:
- **Stack**: `setup`, `start`, `stop`, `status`, `migrate`.
- **Data**, 13 commands: `daily`, `refetch-all`, `universe`, `yfinance`, `fx`, `fred`,
  `news`, `market-structure`, `calendars`, `market-summary`, `options`,
  `add-instrument` (validates one Yahoo ticker, stores 5y of prices; `--pin` keeps it
  through the weekly universe build) and `daily-events` (`--backfill START:END`
  rebuilds a date range).
- **Fund**: `fund`, which runs one fund command in the fund container (`portopt fund
  <command>`, the eight commands below).

### The fund component (`fund`)

In the `fund` bridge the optimizer computes candidate portfolios, you choose, and
orders are paper tickets only. LLM agents prepare the inputs and describe the
results; every weight comes from `optimizer`, no agent chooses a candidate, and
nothing is sent to a broker. Runs persist to PostgreSQL via `portopt_db`, and by
default a round pauses at a human-in-the-loop gate before `place_orders` (each
portfolio's settings set its gates). The chat
model is chosen by `LLM_PROVIDER` from a ten-provider registry (ollama, openai,
openrouter, anthropic, google, groq, nvidia, huggingface, aws, microsoft); set
nothing and it stays on the verified default — DeepSeek on Ollama Cloud. Install
a provider's SDK with the matching extra (`uv sync --package portopt-fund
--extra <provider>`, or `--extra all-llm`; `openrouter` and `microsoft` use
`--extra openai`, `ollama` needs none). The commands run from the host as
`portopt fund <command>`, with the fund engine running (`portopt start`):

| Command | What it does |
|---|---|
| `portopt fund profile <portfolio_id>` | Record or refresh a portfolio's optimisation inputs (the answers go to the configured LLM provider) |
| `portopt fund mandate set <portfolio_id>` / `portopt fund mandate show <portfolio_id>` | Write or display a portfolio's settings (capital, base currency, drift threshold, benchmark, eligible tickers via repeatable `--eligible` / `--clear-eligible`) |
| `portopt fund run <portfolio_id> --asof <date>` | Compute the candidate portfolios for a rebalance bar |
| `portopt fund approve <run_id> --candidate <id>` / `portopt fund reject <run_id>` | Resolve a paused (human-in-the-loop) run; a rebalance gate is approved by naming one of its candidates, an inputs (profile) gate without `--candidate` |
| `portopt fund status [portfolio_id]` | Show the paused-run queue |
| `portopt fund report <run_id>` | Tabular audit of one run, with its candidates and the one you chose |
| `portopt fund nav-mark [--rebuild]` | Mark every active portfolio's NAV now (the daily step, run by hand) |

`portopt fund --help` lists these commands only while the fund engine runs: the `fund`
CLI exists only inside its container, and with the engine stopped every `portopt fund`
command (the help included) prints a two-line message and exits 1. The message says the
fund engine is not running and names `portopt start`, which starts it only when a model
backend is configured. The arguments reach the command untouched, the exit status is the
command's own, and a terminal is passed to it only when both stdin and stdout are
terminals, so `portopt fund report <run_id> > report.txt` writes no carriage returns.
Under Git Bash (mintty) on Windows stdin is often a pipe, so `portopt fund` runs there
without a terminal and its output is plain text.

#### The cockpit

`optimizer` opens the cockpit, a Textual oversight cockpit with thirty-eight functions: ten
views (Posture, Deliberation, Decisions, Constraints, Audit, Performance, Ask, Daily
brief, Data, Stack), the GP price chart, twelve read-only screens of one listing's stored
data, TICKETS (a portfolio's paper tickets), the five market-wide screens of the Macro
menu (ECO, FX, MKTS, TOP and CAL), RISK, PORT, LIST, CORR, EST, VIEWS, OPT and FRONT of the
Analytics menu and TABLE,
a read-only browser of the database's 71 tables (paged by key, with sort, filters, a column
chooser, a chart and CSV export; a table of over a million rows is filtered and sorted only
on an indexed column, and the cockpit adds no index). The twelve screens follow the linked
instrument: SEC is the hub (a row for GP and for each screen; HOLD and MIX only for an
ETF), DES the stored profile (with the fee and size of an ETF), FA the financial
statements, valuation, estimates and earnings surprises (a line-item chart, annual or
quarterly), ANR the analyst ratings, price targets and rating changes, HDS the holders,
INS the insider transactions, OMON the options by expiry, FIL the SEC filings, N the news
with the article text, EVT the earnings dates, dividends and splits, HOLD an ETF's
holdings and MIX its asset, sector, valuation and bond mix. TICKETS follows the portfolio
picked in the header: each paper ticket's lines, costs, sold-out names and drift. A holding,
a ticket's ticker or a sector's company opens its DES when it is in the universe. The five
Macro screens follow no instrument: ECO lists the stored economic series and FX the stored
currency pairs, each row with a chart of its history; MKTS the index, rate, commodity,
currency and crypto quotes by market, and the sectors of a region with their industries
and largest companies; TOP the newest macro news by theme, with the article text; CAL the
earnings, IPO, split or economic calendar for a window of up to 30 days. The screens of
stored market data read it in a `READ ONLY` transaction with a 5-second limit, convert no
currency and flag data as stale when it is older than 4 days (profile, analysts, holders,
insiders, company and macro news, events, daily economic series, currency rates), 10 days
(financials, options, filings, calendars, ETF data, market summary) or 40 days (monthly
economic series).

**RISK** and **PORT** show figures on the portfolio picked in the header: what it holds, or
one of the four candidates of its latest run. They are computed from stored prices as if
today's weights had been held all along, so they are a simulated history, not what the
portfolio did, and the screens say so. RISK gives the one-day value at risk and expected
shortfall, volatility, drawdown and each holding's share of the risk. PORT gives the
return and risk ratios, the comparison with the portfolio's benchmark, the growth of 100,
a rolling 6-month figure, what the portfolio is made of and which holdings or sectors
earned the return. Both look back 1, 3 or 5 years or over all shared prices, name what
they had to leave out, can leave out a holding whose short history cuts the period, and
only read.

**LIST**, **CORR**, **EST** and **VIEWS** work on a list you saved, on what the portfolio holds
or on a candidate of its latest run, and share that choice; a list needs no portfolio. LIST
shows each name's currency, first and last price date, days without a price, average return
and volatility a year, all from the name's own history (another market's holiday counts as a
day without a price). It is also where lists are made, renamed, deleted, filled and emptied;
a list holds at most 200 names. CORR shows a heatmap of correlation or covariance over the
days the names share, ordered by a grouping tree, and more names than the screen has rows are
shown as groups that open. EST sets each name's volatility and return a year under several
estimation methods side by side, marking the methods behind the run's candidates. VIEWS
applies views you type (on a return, volatility, correlation, skew, kurtosis, value at risk or
expected shortfall) by entropy pooling or Black-Litterman, shows each name's return and
volatility before and after, and names the views that cannot be met. The only thing these
screens write is your lists, with the views typed on them; a view on holdings or a candidate
lasts until the cockpit closes, and no change is written to the audit log.

**OPT** sets optimisers side by side on the same choice. It starts with the four methods
behind the run's candidates, and you can add rows from fourteen optimisers, each with its own
settings, up to 12 rows. A row shows return, volatility and Sharpe over all the shared days
and held out (fitted on the first three quarters of the period, measured on the last), its
largest weight and a mark when it breaks a limit of the portfolio's profile; under the table
are the chosen row's settings, broken limits and weights. On a candidate it chooses among
every name the run chose from. `c` adds a row, `m` edits it, `d` removes it and `h` puts the
four back. The only thing it writes is the rows: nothing on it reaches a run, a candidate or
a mandate, and no row is ranked.

**FRONT** draws the efficient frontier of the same choice, from the least risk to the most
return: within limits that start from the portfolio's profile, without limits and held out,
with each OPT row and each name as a point. It saves only its risk measure and limits, beside
the rows. `v` on OPT or FRONT shows the row or point under the cursor on RISK, and PORT offers
it **From OPT**: a copy that is never saved, measured on the history it was fitted on.

Every action it takes on the fund (approve, reject, freeze, settings edits, starting a data
job) lands in the audit log;
approving a rebalance gate's candidate, a killswitch, a re-arm and every action
typed in Ask ask for a confirm first. **Ask** answers questions about the fund in plain
language by reading its data, docs and source (read-only), keeps a saved
conversation per portfolio, and `/clear` deletes it. Press `?` for the key map.

The cockpit runs inside the fund container, not on the host. Ask calls the configured
model, and the model keys are mounted into that container only, as Docker secrets, so
the cockpit runs next to them and no key has to be in your shell.

**The Data view** has one row per data job: its last run, its progress and its newest start
request, each status as a dot and a label. `l` launches the selected job and `d` adds an
instrument. A job with options opens a form first, where a blank field is left out and a
value the job refuses stays on the form with the reason; then a confirm names the command
and says that it runs in the background, in the scheduler, while the cockpit stays open.
The key leaves a start request that the scheduler's poller picks up within a few seconds,
so it works however the cockpit was started, and it needs the scheduler container
running: only the poller expires a request nobody took within
`SCHEDULER_DATA_REQUEST_MAX_AGE_SECONDS` (120 by default), so with the scheduler stopped
(a stack brought up with `--profile fund` alone) the row stays pending, the view shows it
pending, and the job refuses a new request until the scheduler runs and expires it. A job
that already has a request pending or running is refused. A finished `daily` or
`refetch-all` reads `● completed: finished; see the rows of its steps`, because the two
exit 0 whatever their steps did; the rows of the steps say how each went. Both keys write
to the database, so they are disabled while its circuit breaker is open. Ask has no
data-job action.

#### Inside the fund container

Three entry points exist only in the fund container, and the host does not install
them. `fund` is the CLI behind `portopt fund`. `fund-tui` is the cockpit that
`optimizer` opens (`fund-tui [<portfolio-uuid>]`). `fund-worker` is the daemon, the
container's main process: a weekly rebalance sweep, an interval drift monitor, a daily
NAV mark and an orphan-job reaper (a heartbeat lease, like the ingestion reaper). The
NAV mark waits for the day's ingestion price sweep to finish (up to
`FUND_NAV_MARK_WAIT_SECONDS`, 4 h by default) so it values holdings at fresh closes.
To run one by hand:

```bash
docker compose --profile fund exec fund fund status
docker compose --profile fund exec fund fund-tui
```

#### Choosing a candidate at the rebalance gate

A rebalance round computes four candidate portfolios over the same eligible universe,
constraints and ESG exclusions: `hrp` (hierarchical risk parity), `mean_risk` (a
mean-risk optimisation, labelled by its objective and risk measure), `min_risk` (minimum
variance) and `risk_parity` (equal risk contribution). They are always listed in that
id order, each with the same measures: annualised volatility, CVaR 95%, largest
position, number of positions, turnover from current holdings and the constraint check.
A candidate that fails or breaches a constraint is shown as infeasible with its
breaches. The agents present and compare the candidates and never choose one; there is
no default.

You choose at the `place_orders` gate, and paper orders are placed from the
chosen candidate's weights only:

```bash
portopt fund report <run_id>                           # the candidates, by id, with their measures
portopt fund approve <run_id> --candidate min_risk     # approve that candidate
portopt fund reject <run_id>                           # or place nothing
```

An approve without `--candidate`, or with an unknown or infeasible id, is refused and
the gate stays open. In the cockpit the Decisions view lists the candidates in a table:
select a feasible row (`↵`), press `a`, and accept the confirm that names the candidate,
its weights and its measures. Ask does not approve a rebalance gate; it points to
Decisions.

#### Restricting a portfolio to a set of instruments

A portfolio can be limited to a hand-picked list (an ETF-only book, say). The list is
a hard allowlist: the fund tools only list, optimise, risk-check and order tickers on
it, and an empty list (the default) leaves the portfolio unrestricted. To set one up:

```bash
# 1. put each ticker in the universe (validates it on Yahoo, stores 5y of prices and the
#    ETF fund data; --pin keeps it through the weekly universe build)
portopt add-instrument VWCE.DE --asset-class equity --pin
portopt add-instrument IBGS.L --asset-class fixed_income --fi-subclass government --pin

# 2. allowlist them in the portfolio's settings (repeatable; replaces the list)
portopt fund mandate set <portfolio_id> --eligible VWCE.DE --eligible IBGS.L
portopt fund mandate set <portfolio_id> --clear-eligible   # back to unrestricted
```

`portopt add-instrument` runs in the scheduler container like the other data commands, so
the scheduler has to be running. `portopt start` always starts it; a stack brought up by
hand with `docker compose --profile fund up -d` has none, and the command exits 1 saying
so. `PORTOPT_RUN_LOCAL=1 portopt add-instrument ...` runs it in the host process instead,
against the database `DATABASE_URL` names (`localhost:54320` by default), with no
scheduler container. The cockpit's Data view adds an instrument with `d`, through the
scheduler container.

The same field is on the cockpit's Constraints view ("eligible tickers", comma-separated,
saved with `ctrl+s`). A ticker with no priced instrument yet is accepted with a
warning, so the settings can be saved before the instrument exists; until it has prices
the ticker stays barred. Saving the settings also pins the tickers (source
`mandate:<portfolio_id>`) so the weekly build cannot delist them.

Excluding sectors on ESG grounds is optional: leave the list empty and nothing is
screened on ESG grounds. With ESG exclusions in your inputs, a fund is allowed by
look-through: its latest sector snapshot must keep the excluded share within your
stated tolerance (`look_through_tolerance`, strict 0 by default). Commodity funds and
government or inflation-linked bond funds pass; any other fund whose snapshot is
missing, older than `FUND_ESG_SECTOR_WEIGHTS_MAX_AGE_DAYS` (180) or incomplete is
barred, so most corporate and aggregate bond ETFs are out under exclusions. The
orchestrator's instruction names every barred ticker with its reason.

---

## Dependencies

Each member declares its own; the single shared venv installs one version of
each shared pin. Exact runtime pins:

**`portopt-core`** (library): `numpy==2.5.5`, `pandas==3.1.1`, `scipy==1.18.1`,
`scikit-learn==1.9.1`, `skfolio==1.14.6`, `jinja2==3.1.6`, `plotly==7.2.0`.
*(`arch` is **not** declared — it reaches bootstrap uncertainty-set classes
transitively via skfolio. Code importing it directly must guard with
`try/except ImportError` or declare it.)*

**`portopt-db`** (DB layer): `SQLAlchemy==2.1.9`, `psycopg2-binary==2.9.13`,
`alembic==1.20.1`, `pandas==3.1.1`, `pydantic==2.14.4`. Owns the SQLAlchemy pin
the whole workspace inherits.

**`portopt`** (ingestion): `yfinance==1.8.0`, `scikit-learn==1.9.1` (declared,
for DBSCAN price-repair), `numpy==2.5.5`, `pandas==3.1.1`, `APScheduler==3.11.3`,
`SQLAlchemy==2.1.9`, `exchange_calendars==4.13.3`, `httpx==0.28.1`,
`beautifulsoup4==4.15.0`, `requests==2.34.2`, `prometheus-client==0.26.0`,
`typer==0.29.3`, `questionary==2.1.1`, `rich==15.0.0`, `cryptography==50.0.2`,
`pydantic==2.14.4`, `pydantic-settings==2.16.3`, `python-dotenv==1.2.4`, plus
`portopt-db` (workspace; psycopg2-binary/alembic arrive transitively).

**`portopt-fund`** (bridge): `deepagents==0.7.42` (the only exact pin),
`langgraph`, `langgraph-checkpoint-postgres`, `psycopg[binary]`, `psycopg-pool`,
`langchain-ollama`, `APScheduler`, `typer`, `textual`, `pydantic`,
`python-dotenv`, plus `portopt-core` + `portopt-db` (workspace).

---

## Development

`uv` drives everything. Run per-package with `uv run --package <name> …`.

```bash
# Library (portopt-core) — tests, lint, types
uv run --package portopt-core pytest tests/ -v
uv run --package portopt-core pytest -k "test_name"
uv run --package portopt-core ruff check packages/portopt-core/optimizer/ tests/
uv run --package portopt-core mypy packages/portopt-core/optimizer/
uv run pyright                              # all four packages, via [tool.pyright] include

# Ingestion daemon (portopt) — member suites run from the member directory
cd ingestion && uv run pytest tests/

# Shared DB layer (portopt-db)
cd packages/portopt-db && uv run pytest
cd packages/portopt-db && DATABASE_URL=postgresql://postgres:postgres@localhost:54320/optimizer_db alembic upgrade head   # head: 8ed6504aee6a

# Fund bridge (portopt-fund)
cd fund && uv run pytest tests/
```

`--package` only selects the dependency set; it does not change the working
directory. Run from the repo root, `pytest` always collects the root
`testpaths = ["tests"]` (the library suite), so a member suite must be started
from its own directory, exactly as CI does.

The root `Makefile` (`make lint | format | typecheck | test | all`) runs the same
ruff and mypy gates as the CI `lint`/`typecheck` jobs: ruff over the library,
`ingestion/`, `fund/` and `packages/portopt-db/`, and mypy over the library,
`portopt-db` and `ingestion`. `make test` runs only the library
suite.

**CI** (`.github/workflows/ci.yml`, push/PR to `main` and `development`, Ubuntu, Python 3.12 &
3.13, uv-driven) runs eleven jobs: `lint` (ruff check → ruff format --check on
all four members → the complexity ratchet → shellcheck → pip-audit), `typecheck` (mypy), `pyright` (pinned `1.1.414`), `test`
(`--cov=optimizer` ≥ 90%), `ingestion-test` (`--cov=app` ≥ 80%),
`portopt-db-test` (`--cov=portopt_db` ≥ 90%), `fund-test` (`--cov=fund` ≥
80%), `postgres-integration` (the Alembic upgrade to head on a real PostgreSQL,
`alembic check`, a downgrade/upgrade of the seven most recent revisions, then the
`integration`-marked tests of `portopt-db` and `fund`), `changelog` (advisory, pull
requests only: shipped code needs a `CHANGELOG.md` entry), `docker-images` (compose config + build of
both images, then a boot of both stacks), and `windows-install` (`install.ps1` on a
Windows runner under Windows PowerShell 5.1 and PowerShell 7). `release.yml` builds `portopt-core` on `v*` tags, but only
after checking that the tagged commit is on `main`, that the tag equals
`v<pyproject version>`, and that the whole CI workflow passes on it. It uploads
nothing to PyPI.

---

## Repository layout

```
optimizer/
├── pyproject.toml                 # root = dist `portopt-core`; declares the uv workspace
├── packages/
│   ├── portopt-core/optimizer/    # the optimization library (import `optimizer`)
│   └── portopt-db/                # shared DB layer + the single Alembic tree
├── ingestion/                     # the `portopt` daemon + CLI (import `app`)
├── fund/                          # the `portopt-fund` bridge (import `fund`)
├── tests/                         # library test suite (mirrors optimizer/ + scheduler/)
├── scheduler/                     # shell wrappers over the CLI
├── install.sh / install.ps1       # one-line bootstrap (clone + uv + the setup wizard)
├── setup.sh / .cmd / .ps1         # the from-clone setup front door
└── docker-compose.yml             # db + adminer + scheduler + fund (every service profile-gated)
```

---

## License

Source-available under
[PolyForm Noncommercial 1.0.0](https://polyformproject.org/licenses/noncommercial/1.0.0/),
not an OSI-approved licence. No warranty and no liability, to the extent the law allows
(see [Notices](#notices)).
