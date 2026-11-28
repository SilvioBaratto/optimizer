# Contributing to Portfolio Optimizer

Thank you for your interest in contributing! This guide will help you get started.

## Development Setup

The repository is a uv workspace of four packages that share one virtualenv. Install
through `uv`: the daemon and the fund bridge depend on sibling packages that only uv can
resolve.

```bash
# Clone the repository
git clone https://github.com/SilvioBaratto/optimizer.git
cd optimizer

# One environment for all four packages, with every extra
uv sync --all-packages --all-extras

# Install pre-commit hooks
pre-commit install
```

## Running Tests

Run each suite from the directory CI runs it from. From the repository root, `pytest`
always collects the library suite, whichever `--package` you pass.

```bash
# Library suite (portopt-core), from the repository root
uv run --package portopt-core pytest tests/ -v
uv run --package portopt-core pytest -k "test_name"

# Member suites, each from its own directory
cd ingestion && uv run pytest tests/
cd packages/portopt-db && uv run pytest
cd fund && uv run pytest tests/
```

### PostgreSQL integration suites

`portopt-db` and `fund` have tests that need a real server (`ON CONFLICT ON CONSTRAINT`,
the append-only audit triggers, the LangGraph schema). They skip unless a scratch
database is configured, and they refuse any database that is the live one. Never point
them at `optimizer_db`. The `portopt-db` suite fails before connecting when
`PORTOPT_TEST_DATABASE_URL` names a database not ending in `_test`, port 54320 (the compose
stack's database), or the same host, port and database as `DATABASE_URL`. It reads the
host, port and database the psycopg2 driver would get from the URL and its query string
(`host:port` included), and `PGHOST`, `PGHOSTADDR`, `PGPORT` (each may be a list) and
`PGDATABASE` for what those leave out, and refuses input it cannot read; it does not read a
`service=` entry. A `_test` database next to `DATABASE_URL`'s on the
same server is fine; see `packages/portopt-db/README.md`.

```bash
docker run -d --rm --name portopt_test_pg -e POSTGRES_PASSWORD=postgres \
  -e POSTGRES_DB=portopt_test -p 127.0.0.1:54399:5432 postgres:16

# portopt-db: a _test database, not on port 54320, not DATABASE_URL's database
cd packages/portopt-db && \
  PORTOPT_TEST_DATABASE_URL=postgresql://postgres:postgres@localhost:54399/portopt_test \
  uv run pytest tests/integration -m integration

# fund: FUND_TEST_DATABASE_URL, see fund/tests/integration
docker stop portopt_test_pg
```

## Code Quality

```bash
# Lint (the library plus ingestion/, fund/ and packages/portopt-db/)
ruff check packages/portopt-core/optimizer/ tests/ ingestion/ fund/ packages/portopt-db/

# Auto-fix lint issues
ruff check packages/portopt-core/optimizer/ tests/ ingestion/ fund/ packages/portopt-db/ --fix

# Format
ruff format packages/portopt-core/optimizer/ tests/ ingestion/ fund/ packages/portopt-db/

# Type check
mypy packages/portopt-core/optimizer/
```

Or use the Makefile, which runs through `uv` (run `make sync` once to build the
workspace venv):

```bash
make lint            # ruff check + format check (core, ingestion, fund and portopt-db)
make typecheck       # mypy on portopt-core, plus strict mypy on portopt-db and ingestion
make pyright         # pyright over all four implementation trees
make test            # portopt-core pytest with the 90% coverage floor
make test-db         # portopt-db pytest with the 90% coverage floor
make test-ingestion  # ingestion pytest with the 80% coverage floor
make test-fund       # fund pytest with the 80% coverage floor
make all             # every target above: a local mirror of the CI jobs
```

`make all` gates every workspace member, so it runs far longer than the
portopt-core slice. It leaves out `pip-audit` and the Python 3.12/3.13 matrix, which
only CI runs.

## Coding Standards

### Architecture Pattern

Every module follows the same pattern: **frozen `@dataclass` config** + **factory function** + **`str, Enum` types**.

- **Configs** hold only primitives, enums, and nested frozen dataclasses (serializable)
- **Non-serializable objects** (estimator instances, numpy arrays, callables) are passed as factory `**kwargs`
- All transformers follow the sklearn `BaseEstimator + TransformerMixin` API

### Example

```python
from dataclasses import dataclass
from enum import Enum

class MyMethodType(str, Enum):
    METHOD_A = "method_a"
    METHOD_B = "method_b"

@dataclass(frozen=True)
class MyConfig:
    method: MyMethodType = MyMethodType.METHOD_A
    threshold: float = 0.05

    @classmethod
    def for_conservative(cls) -> "MyConfig":
        return cls(method=MyMethodType.METHOD_A, threshold=0.01)

def build_my_estimator(config: MyConfig, **kwargs):
    """Factory function that creates the estimator from config."""
    ...
```

### Style

- **ruff** for linting and formatting (line-length 88, target py310)
- **mypy** strict mode for type checking
- Use lazy `%s`/`%d` formatting for log calls, never f-strings
- Follow sklearn naming conventions: `X`, `y` for data parameters

## Pull Request Process

1. Create a branch from `development` named `feature/<slug>`, `bugfix/<slug>` or
   `hotfix/<slug>`
2. Make your changes with tests
3. Ensure all checks pass: `make all` (or the targets for the packages you touched)
4. Update `CHANGELOG.md` under `[Unreleased]`
5. Push the branch. CI runs on every push to a prefixed branch, and `development` and
   `main` accept only commits whose twelve required checks are green
6. Open a pull request into `development` and merge it once the checks pass

### PR Checklist

- [ ] Tests added/updated for new functionality
- [ ] `ruff check` passes with no errors
- [ ] `ruff format --check` passes
- [ ] `make typecheck` passes
- [ ] `CHANGELOG.md` updated

### Commit Messages

Use conventional commit style:

- `feat:` new feature
- `fix:` bug fix
- `test:` adding or updating tests
- `docs:` documentation changes
- `ci:` CI/CD changes
- `refactor:` code refactoring
- `deps:` dependency updates

## Releasing

`main` receives releases only; direct commits to it are blocked. While the major
version is 0, a breaking change raises the minor version (0.1.0 to 0.2.0): SemVer 2.0.0
item 4 treats major version zero as initial development, so this is the one place the
repository departs from the MAJOR rule of standard 5.1.1, until 1.0.0.

1. Branch `release/0.x.0` from `development`
2. Set the version to `0.x.0` in the root `pyproject.toml` and keep the three member
   `pyproject.toml` files equal to it, then refresh `uv.lock`. Two modules hold the
   version as a literal (`fund/src/fund/__init__.py` and
   `packages/portopt-db/src/portopt_db/__init__.py`), `fund/tests/unit/test_package.py`
   asserts the `fund` one, and `CITATION.cff` carries the version and the release date,
   so change those too
3. Move `[Unreleased]` entries in `CHANGELOG.md` to a new `[0.x.0]` section dated the
   day the tag is pushed
4. Open a pull request from the release branch into `main` and merge it once green
5. Tag the merge commit on `main`: `git tag -a v0.x.0` and `git push origin v0.x.0`
6. The release workflow rejects the tag unless its commit is on `main` and the tag
   equals `v` plus the `pyproject.toml` version, re-runs the full CI workflow, and
   only then builds the `portopt-core` sdist and wheel. Nothing is uploaded to PyPI
7. Merge `main` back into `development` through a pull request, so that `development`
   carries the release version, the new `[0.x.0]` section and the empty `[Unreleased]`

## Questions?

Open a [GitHub Discussion](https://github.com/SilvioBaratto/optimizer/discussions) or file an [issue](https://github.com/SilvioBaratto/optimizer/issues).
