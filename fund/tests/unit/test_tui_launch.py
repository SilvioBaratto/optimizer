"""The ``fund-tui`` command line: the view it opens on and the status it exits with.

``fund-tui [<portfolio>] --view <key>`` opens the cockpit on a chosen view, and the
process exits with the status the app returned so a caller can tell why it closed.
Both are checked end to end: the argument parsing in ``main``, the work ``launch``
does, and the shell opening on the view it was given. The shell runs under Textual's
headless pilot over an empty SQLite database; ``launch`` runs against fake
persistence and a fake shell, so no database, model or terminal is involved.
"""

from __future__ import annotations

import os
import re
from collections.abc import Callable
from contextlib import contextmanager
from types import SimpleNamespace

import pytest
import typer
from _fund_fakes import PORTFOLIO_ID, threaded_sqlite_engine
from langgraph.checkpoint.memory import MemorySaver
from langgraph.store.memory import InMemoryStore
from sqlalchemy.orm import sessionmaker

from fund.tui import app as tui_app
from fund.tui.app import ShellApp, launch, resolve_view
from fund.tui.handoff import HANDOFF_EXIT_STATUS
from fund.tui.views import VIEW_SPECS, ShellView

_SIZE = (120, 40)
_VIEW_KEYS = tuple(key for key, _title in VIEW_SPECS)
# Typer forces Rich colour when GITHUB_ACTIONS is set, which puts escape codes inside
# an option name and hides `--view` from a plain substring check in CI only.
_ANSI_ESCAPE = re.compile(r"\x1b\[[0-9;]*m")


@pytest.fixture
def shell_env(tmp_path):
    """An empty isolated SQLite and in-memory LangGraph handles for the shell."""
    engine = threaded_sqlite_engine(tmp_path / "launch.db")
    session_local = sessionmaker(bind=engine, autoflush=False, expire_on_commit=False)

    @contextmanager
    def get_session():
        """Yield a session on the shared engine, closed on exit."""
        session = session_local()
        try:
            yield session
        finally:
            session.close()

    yield SimpleNamespace(
        get_session=get_session,
        persistence=SimpleNamespace(
            saver=MemorySaver(), store=InMemoryStore(), pool=None
        ),
    )
    engine.dispose()


def _make_shell(env, **kwargs) -> ShellApp:
    """Build a shell on ``env``; a long poll interval keeps timer ticks away."""
    return ShellApp(
        session_factory=env.get_session,
        persistence=env.persistence,
        model_factory=lambda: None,
        poll_interval=30.0,
        **kwargs,
    )


# --- the shell opens on the requested view -----------------------------------


@pytest.mark.criterion("REQ-ING-044")
@pytest.mark.asyncio
@pytest.mark.parametrize("key", _VIEW_KEYS)
async def test_opens_on_the_requested_view(shell_env, key) -> None:
    """Validates ShellApp(initial_view=...): the content pane shows that view and focus
    sits inside it, for every view."""
    app = _make_shell(shell_env, initial_view=key)
    async with app.run_test(size=_SIZE) as pilot:
        await pilot.pause()

        assert app.workspace.active_key == key
        focused = app.focused
        assert focused is not None
        assert app.query_one(f"#view-{key}", ShellView) in focused.ancestors_with_self


@pytest.mark.criterion("REQ-ING-044")
@pytest.mark.asyncio
async def test_the_default_view_is_posture(shell_env) -> None:
    """Validates ShellApp(): without an initial view the shell opens on Posture."""
    app = _make_shell(shell_env)
    async with app.run_test(size=_SIZE) as pilot:
        await pilot.pause()

        assert app.workspace.active_key == "posture"


@pytest.mark.criterion("REQ-ING-044")
@pytest.mark.parametrize("key", ["nope", "", "Posture"])
def test_the_shell_refuses_a_view_it_does_not_have(shell_env, key) -> None:
    """Validates ShellApp(initial_view=...): a key that is not a view is refused when
    the shell is built, not when Textual fails to find the view it should show."""
    with pytest.raises(ValueError, match="is not a view"):
        _make_shell(shell_env, initial_view=key)


# --- resolving the --view value ----------------------------------------------


@pytest.mark.criterion("REQ-ING-044")
@pytest.mark.parametrize("key", _VIEW_KEYS)
def test_every_view_key_resolves_to_itself(key) -> None:
    """Validates resolve_view(): each view key is accepted unchanged."""
    assert resolve_view(key) == key


@pytest.mark.criterion("REQ-ING-044")
def test_no_view_resolves_to_no_preference() -> None:
    """Validates resolve_view(): an absent --view names no view, so the shell can
    reopen the last layout instead of forcing Posture over it."""
    assert resolve_view(None) is None


@pytest.mark.criterion("REQ-ING-044")
@pytest.mark.parametrize(
    "value",
    ["nope", "", " ", "Decisions", "POSTURE", " audit", "audit ", "view-audit", "../x"],
)
def test_an_unknown_view_is_a_usage_error(value) -> None:
    """Validates resolve_view(): anything but an exact view key, an empty value
    included, is a usage error that lists the keys the user can choose from."""
    with pytest.raises(typer.BadParameter) as excinfo:
        resolve_view(value)

    message = str(excinfo.value)
    for key in _VIEW_KEYS:
        assert key in message


# --- launch and the exit status ----------------------------------------------


class _FakePool:
    """Counts ``close`` calls on the persistence pool ``launch`` builds."""

    def __init__(self) -> None:
        self.closed = 0

    def close(self) -> None:
        """Record that the pool was closed."""
        self.closed += 1


def _shell_stand_in(
    return_code: int | None,
    run_error: Exception | None = None,
    on_run: Callable[[], object] | None = None,
):
    """A ``ShellApp`` replacement that records its construction and returns a status.

    Args:
        return_code: The status the stand-in reports once it has run.
        run_error: When given, ``run`` raises it, as a crashing shell would.
        on_run: When given, ``run`` calls it, as work done under the screen would.

    Returns:
        The class and the list its instances append their constructor arguments to,
        so a test sees what ``launch`` built without starting Textual.
    """
    built: list[dict] = []

    class FakeShell:
        """Records how ``launch`` built the shell and reports a fixed status."""

        def __init__(self, portfolio_id, **kwargs) -> None:
            built.append({"portfolio_id": portfolio_id, **kwargs})
            self.return_code = return_code

        def watch_db_breaker(self, breaker) -> None:
            """Accept the breaker ``launch`` hands every shell."""

        def run(self) -> None:
            """Return at once, as if the user had quit at the first frame."""
            if on_run is not None:
                on_run()
            if run_error is not None:
                raise run_error

    return FakeShell, built


def _opened_on(built: list[dict]) -> list[tuple]:
    """The ``(portfolio, view)`` pair of each shell the stand-in recorded."""
    return [(shell["portfolio_id"], shell["initial_view"]) for shell in built]


@pytest.fixture
def persistence(monkeypatch):
    """Replace the LangGraph setup ``launch`` runs with a pool that counts closes."""
    import fund.audit as audit_mod

    handles = SimpleNamespace(
        saver=MemorySaver(), store=InMemoryStore(), pool=_FakePool(), setups=0
    )

    def setup_langgraph(*_args, **_kwargs):
        """Count the call and hand back the shared handles."""
        handles.setups += 1
        return handles

    monkeypatch.setattr(audit_mod, "setup_langgraph", setup_langgraph)
    return handles


@pytest.mark.criterion("REQ-ING-044")
@pytest.mark.parametrize("return_code", [None, 0, 1, 3, HANDOFF_EXIT_STATUS])
def test_launch_exits_with_the_status_the_app_returned(
    persistence, monkeypatch, return_code
) -> None:
    """Validates launch(): the process exits with the status the shell returned
    (none counts as 0), the shell got the requested view and the pool is closed."""
    shell, built = _shell_stand_in(return_code)
    monkeypatch.setattr(tui_app, "ShellApp", shell)

    with pytest.raises(typer.Exit) as excinfo:
        launch(PORTFOLIO_ID, "decisions")

    assert excinfo.value.exit_code == (return_code or 0)
    assert persistence.pool.closed == 1
    assert _opened_on(built) == [(PORTFOLIO_ID, "decisions")]


def test_launch_keeps_native_output_off_the_screen(
    persistence, monkeypatch, capfd
) -> None:
    """Validates launch(): what a library writes to descriptor 1 while the shell runs
    never reaches the terminal the shell is drawn on."""
    shell, _built = _shell_stand_in(0, on_run=lambda: os.write(1, b"solver line\n"))
    monkeypatch.setattr(tui_app, "ShellApp", shell)

    with pytest.raises(typer.Exit):
        launch(PORTFOLIO_ID, "audit")

    assert "solver line" not in capfd.readouterr().out


@pytest.mark.criterion("REQ-ING-044")
def test_launch_closes_the_pool_when_the_shell_crashes(
    persistence, monkeypatch
) -> None:
    """Validates launch(): a shell that raises still releases the persistence pool,
    and the error reaches the caller instead of being turned into an exit status."""
    shell, built = _shell_stand_in(0, run_error=RuntimeError("shell crashed"))
    monkeypatch.setattr(tui_app, "ShellApp", shell)

    with pytest.raises(RuntimeError, match="shell crashed"):
        launch(PORTFOLIO_ID, "audit")

    assert len(built) == 1
    assert persistence.pool.closed == 1


@pytest.mark.criterion("REQ-ING-044")
def test_launch_builds_nothing_for_an_unknown_view(persistence, monkeypatch) -> None:
    """Validates launch(): an unknown view fails before persistence or the shell is
    built, so a bad flag never opens a database connection."""
    shell, built = _shell_stand_in(0)
    monkeypatch.setattr(tui_app, "ShellApp", shell)

    with pytest.raises(typer.BadParameter):
        launch(None, "nope")

    assert persistence.setups == 0
    assert built == []


# --- the command line --------------------------------------------------------


def _run_main(monkeypatch, *args: str) -> int:
    """Run the ``fund-tui`` entry point on ``args`` and return its exit status."""
    monkeypatch.setattr("sys.argv", ["fund-tui", *args])
    with pytest.raises(SystemExit) as excinfo:
        tui_app.main()
    return excinfo.value.code


@pytest.mark.criterion("REQ-ING-044")
@pytest.mark.parametrize(
    ("args", "portfolio", "view"),
    [
        ((), None, None),
        (("--view", "audit"), None, "audit"),
        ((str(PORTFOLIO_ID),), PORTFOLIO_ID, None),
        ((str(PORTFOLIO_ID), "--view", "decisions"), PORTFOLIO_ID, "decisions"),
        (("--view", "decisions", str(PORTFOLIO_ID)), PORTFOLIO_ID, "decisions"),
    ],
)
def test_the_command_line_passes_the_portfolio_and_view_on(
    persistence, monkeypatch, args, portfolio, view
) -> None:
    """Validates main(): the optional portfolio argument and the --view option, in
    either order, reach the shell, and a shell that quits normally exits 0."""
    shell, built = _shell_stand_in(0)
    monkeypatch.setattr(tui_app, "ShellApp", shell)

    assert _run_main(monkeypatch, *args) == 0

    assert _opened_on(built) == [(portfolio, view)]


@pytest.mark.criterion("REQ-ING-044")
def test_the_command_exits_with_the_status_the_shell_returned(
    persistence, monkeypatch
) -> None:
    """Validates main(): the status the shell returned, the reserved hand-off status
    here, is the process exit status, and the pool is closed on the way out."""
    shell, _built = _shell_stand_in(HANDOFF_EXIT_STATUS)
    monkeypatch.setattr(tui_app, "ShellApp", shell)

    assert _run_main(monkeypatch, "--view", "audit") == HANDOFF_EXIT_STATUS
    assert persistence.pool.closed == 1


@pytest.mark.criterion("REQ-ING-044")
def test_an_unknown_view_on_the_command_line_is_a_usage_error(
    persistence, monkeypatch, capsys
) -> None:
    """Validates main(): `--view nope` exits 2 with a usage error that names the
    option and the valid keys, and no shell is built."""
    shell, built = _shell_stand_in(0)
    monkeypatch.setattr(tui_app, "ShellApp", shell)

    assert _run_main(monkeypatch, "--view", "nope") == 2

    error = _ANSI_ESCAPE.sub("", capsys.readouterr().err)
    assert "--view" in error
    assert "posture" in error
    assert built == []
