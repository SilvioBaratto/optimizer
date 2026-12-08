"""Unit-suite fixtures shared across modules."""

from __future__ import annotations

import logging
from collections.abc import Iterator
from pathlib import Path

import pytest


@pytest.fixture(autouse=True)
def _offline_news_search(monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep the news search fallback off the network across the unit suite.

    ``fetch_yahoo_news`` falls back to ``yf.Search`` whenever the ticker feed is
    empty or fails, so any test stubbing an empty or failing feed would otherwise
    issue a real request. Only the fallback indirection is stubbed —
    patching ``yf.Search`` itself would break the search sub-client tests that
    inspect the HTTP layer.
    """
    from app.services.market_data.yfinance.news import client as news_client_module

    monkeypatch.setattr(news_client_module, "_search_news", lambda symbol, count: [])


@pytest.fixture(autouse=True)
def _fresh_ticker_feed_health(monkeypatch: pytest.MonkeyPatch) -> None:
    """Give every test its own ticker-feed gate.

    The gate is process-wide state that opens after repeated feed failures, so a
    test that fails the feed on purpose would otherwise make every later test skip
    the feed.
    """
    from app.services.market_data.yfinance.news import client as news_client_module
    from app.services.market_data.yfinance.news.feed_health import TickerFeedHealth

    monkeypatch.setattr(news_client_module, "TICKER_FEED_HEALTH", TickerFeedHealth())


@pytest.fixture(autouse=True)
def _isolated_checkout(
    tmp_path_factory: pytest.TempPathFactory, monkeypatch: pytest.MonkeyPatch
) -> Path:
    """Pin ``OPTIMIZER_REPO`` to a throwaway checkout for every unit test.

    ``path_install.locate_repo`` falls back to ``repo_path`` in the developer's
    ``~/.portopt/config.toml`` and then to a cwd walk-up, so a test that reaches
    ``lifecycle.cleanup_rendered`` or ``docker_bootstrap.compose_dir`` without
    patching them would resolve, and delete the rendered plaintext secrets of, the
    real checkout. The env var outranks both fallbacks; tests that exercise the
    resolution order still override it with their own ``monkeypatch`` calls.
    """
    repo = tmp_path_factory.mktemp("isolated-checkout")
    (repo / "docker-compose.yml").write_text("services: {}\n", encoding="utf-8")
    monkeypatch.setenv("OPTIMIZER_REPO", str(repo))
    return repo


@pytest.fixture(autouse=True)
def _no_host_database_reads(monkeypatch: pytest.MonkeyPatch) -> None:
    """Fail any test that would read the compose database's migration state.

    ``portopt start``, ``setup`` and ``migrate`` read it on the host through
    ``localhost:54320``, which on a developer machine is the live stack's database.
    A test that reaches the read without replacing it fails here instead of
    connecting; tests of the read itself install their own fake over this one.
    """

    def _refuse(database_url: str, alembic_dir: Path) -> None:
        raise AssertionError(
            "a unit test reached host_database.inspect_migration_state; patch it "
            "(or the function that calls it) instead of reading a real database"
        )

    monkeypatch.setattr("app.setup.host_database.inspect_migration_state", _refuse)


@pytest.fixture(autouse=True)
def _no_real_home_path_edits(
    tmp_path_factory: pytest.TempPathFactory, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Keep the PATH step of ``portopt setup`` away from the developer's real home.

    ``path_install.remove_legacy_launcher`` deletes the old ``optimizer`` link from
    ``~/.local/bin`` and ``ensure_bin_dir_on_path`` appends that directory to the
    shell startup files (the Windows User PATH on Windows) through ``userpath``. A
    wizard test that forgets to patch either would change the machine it runs on. The
    bin directory is therefore a throwaway one and the ``userpath`` calls are inert:
    the directory already counts as on PATH, and an append reports success without
    writing. They are inert rather than refusing because ``ensure_bin_dir_on_path``
    turns every exception into a warning, which would hide a refusal. Tests of the
    PATH step itself install their own fakes over these.
    """
    import userpath

    from app.setup import path_install

    monkeypatch.setattr(path_install, "_BIN_DIR", tmp_path_factory.mktemp("bin"))
    monkeypatch.setattr(userpath, "in_current_path", lambda location: True)
    monkeypatch.setattr(userpath, "in_new_path", lambda location: True)
    monkeypatch.setattr(userpath, "append", lambda location, app_name=None: True)


# The loggers `app.cli._LIBRARY_LOGGERS` names, spelled out so this conftest does not
# import the CLI (whose import loads the `.env` of the working directory).
_LIFECYCLE_QUIETED_LOGGERS = ("alembic", "sqlalchemy.engine")
# The same for `app.cli._DETACH_QUIET_LOGGERS`.
_DETACH_QUIETED_LOGGERS = ("app.database", "portopt_db.engine")


@pytest.fixture(autouse=True)
def _restore_library_log_levels() -> Iterator[None]:
    """Undo the library log levels a command sets for its whole process.

    ``portopt start``, ``setup``, ``stop`` and ``status`` hold Alembic and
    SQLAlchemy at WARNING, and a ``--detach`` run holds the database layer's own
    loggers at CRITICAL, for the rest of the process, which in the test session would
    silence them for every later test.
    """
    levels = {
        name: logging.getLogger(name).level
        for name in (*_LIFECYCLE_QUIETED_LOGGERS, *_DETACH_QUIETED_LOGGERS)
    }
    yield
    for name, level in levels.items():
        logging.getLogger(name).setLevel(level)


@pytest.fixture(autouse=True)
def _no_streamed_docker_calls(monkeypatch: pytest.MonkeyPatch) -> None:
    """Fail any test that would launch a streamed ``docker compose`` command.

    ``portopt start`` builds the images and starts the stack through
    ``docker_bootstrap._spawn``, which on a developer machine reaches the live
    stack. The runner's own tests fake ``subprocess.Popen`` and put the real
    ``_spawn`` back; every other test fakes the call above it.
    """

    def _refuse(cmd: list[str], **kwargs: object) -> None:
        raise AssertionError(
            f"a unit test reached docker_bootstrap._spawn ({cmd[:3]}); fake the "
            "streamed call instead of running Docker"
        )

    monkeypatch.setattr("app.setup.docker_bootstrap._spawn", _refuse)


@pytest.fixture(autouse=True)
def _populated_universe_by_default(monkeypatch: pytest.MonkeyPatch) -> None:
    """Report a populated universe so ``run_daily_pipeline`` never probes a database.

    The daily pipeline asks the ``instruments`` table whether it needs a first-run
    bootstrap. Tests that call it with only ``_run_step`` patched would otherwise
    open a real session against the configured ``DATABASE_URL``. Tests of the
    bootstrap itself shadow this fixture by name.
    """
    monkeypatch.setattr("app.services.jobs.scheduler._universe_is_empty", lambda: False)
