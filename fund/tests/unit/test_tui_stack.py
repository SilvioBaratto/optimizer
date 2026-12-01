"""The cockpit's stack actions: confirm, record the host request, exit with status 75.

The five actions are called directly: the Stack view that binds keys to them is not
part of this change. Each runs under Textual's headless pilot over an empty SQLite
database, in a cockpit launched the way ``optimizer`` launches it (a nonce in the
environment and the exports directory under ``tmp_path``) unless a test says otherwise.
"""

from __future__ import annotations

import json
import logging
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

import pytest
from _fund_fakes import PORTFOLIO_ID, threaded_sqlite_engine
from langgraph.checkpoint.memory import MemorySaver
from langgraph.store.memory import InMemoryStore
from sqlalchemy.orm import sessionmaker
from textual.widgets import Button, ContentSwitcher

from fund.tui import ask as tui_ask
from fund.tui import handoff
from fund.tui._mixins import stack
from fund.tui.app import ShellApp
from fund.tui.screens import ConfirmScreen, ScopePickScreen
from fund.tui.views import VIEW_SPECS

_SIZE = (120, 40)
_NONCE = "0123456789abcdef0123456789abcdef"
_ACTION_NAMES = (
    "action_stack_start",
    "action_stack_stop",
    "action_stack_migrate",
    "action_stack_setup",
    "action_stack_status",
)
# Entry points that confirm on a plain Confirm | Cancel dialog, with the host action
# each one asks for; the stop has its own scope dialog.
_CONFIRMED = [
    ("action_stack_start", "stack.start"),
    ("action_stack_migrate", "stack.migrate"),
    ("action_stack_setup", "stack.setup"),
    ("action_stack_status", "stack.status"),
]


@pytest.fixture(autouse=True)
def exports(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Path:
    """Launch every test as ``optimizer`` launches the cockpit, exports under tmp.

    The directory is not created: recording a request creates it, as a first run does.
    """
    directory = tmp_path / "exports"
    monkeypatch.setenv(handoff.NONCE_ENV, _NONCE)
    monkeypatch.setenv("FUND_EXPORT_DIR", str(directory))
    return directory


@pytest.fixture
def shell_env(tmp_path):
    """An empty isolated SQLite and in-memory LangGraph handles for the shell."""
    engine = threaded_sqlite_engine(tmp_path / "stack.db")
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
        kwargs.pop("portfolio_id", None),
        session_factory=env.get_session,
        persistence=env.persistence,
        model_factory=lambda: None,
        poll_interval=30.0,
        **kwargs,
    )


def _request_file(exports: Path) -> Path:
    return exports / handoff.REQUEST_FILENAME


def _written(exports: Path) -> dict:
    return json.loads(_request_file(exports).read_text(encoding="utf-8"))


def _modal_open(app: ShellApp) -> bool:
    return isinstance(app.screen, (ConfirmScreen, ScopePickScreen))


async def _press(app: ShellApp, pilot, button_id: str) -> None:
    """Press a button of the dialog on screen and let the app settle."""
    await pilot.pause()
    app.screen.query_one(button_id, Button).press()
    await pilot.pause()


# --- outside optimizer --------------------------------------------------------


@pytest.mark.criterion("REQ-ING-045")
@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("method", "command"),
    [
        ("action_stack_start", "portopt start"),
        ("action_stack_stop", "portopt stop"),
        ("action_stack_migrate", "portopt migrate"),
        ("action_stack_setup", "portopt setup --reconfigure"),
        ("action_stack_status", "portopt status"),
    ],
)
async def test_without_the_optimizer_nonce_nothing_is_written_and_the_app_stays_open(
    shell_env, exports, monkeypatch, method, command
) -> None:
    """Validates StackMixin: a cockpit not started by optimizer says so, names the
    portopt command to run instead, opens no dialog, writes nothing and stays open."""
    monkeypatch.delenv(handoff.NONCE_ENV)
    app = _make_shell(shell_env)
    async with app.run_test(size=_SIZE) as pilot:
        await pilot.pause()
        getattr(app, method)()
        await pilot.pause()

        assert "optimizer" in app.last_status
        assert command in app.last_status
        assert not _modal_open(app)
        assert app.return_code is None
    assert not _request_file(exports).exists()


@pytest.mark.criterion("REQ-ING-045")
@pytest.mark.asyncio
@pytest.mark.parametrize(
    "nonce", ["", "not-hex", "0123456789ABCDEF0123456789ABCDEF", _NONCE[:-1]]
)
async def test_a_malformed_nonce_counts_as_not_launched_by_optimizer(
    shell_env, exports, monkeypatch, nonce
) -> None:
    """Validates StackMixin: an empty, non-hex, upper-case or short nonce is the same
    as none, so a stray environment variable cannot open the dialog."""
    monkeypatch.setenv(handoff.NONCE_ENV, nonce)
    app = _make_shell(shell_env)
    async with app.run_test(size=_SIZE) as pilot:
        await pilot.pause()
        app.action_stack_migrate()
        await pilot.pause()

        assert "optimizer" in app.last_status
        assert not _modal_open(app)
        assert app.return_code is None
    assert not _request_file(exports).exists()


# --- the confirm -------------------------------------------------------------


@pytest.mark.criterion("REQ-ING-045")
@pytest.mark.asyncio
@pytest.mark.parametrize(("method", "action"), _CONFIRMED)
async def test_confirm_writes_the_request_and_exits_75(
    shell_env, exports, method, action
) -> None:
    """Validates StackMixin: Confirm records the action's host request and the app
    exits with the reserved status 75, for each action that confirms on one dialog."""
    app = _make_shell(shell_env)
    async with app.run_test(size=_SIZE) as pilot:
        await pilot.pause()
        getattr(app, method)()
        await pilot.pause()
        assert isinstance(app.screen, ConfirmScreen)
        await _press(app, pilot, "#confirm-yes")

    assert _written(exports) == {
        "version": handoff.PROTOCOL_VERSION,
        "nonce": _NONCE,
        "action": action,
        "view": "posture",
        "portfolio": None,
    }
    assert app.return_code == handoff.HANDOFF_EXIT_STATUS == 75


@pytest.mark.criterion("REQ-ING-045")
@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("view", "portfolio"), [("posture", None), ("audit", PORTFOLIO_ID)]
)
async def test_the_request_names_the_current_view_and_the_focused_portfolio(
    shell_env, exports, view, portfolio
) -> None:
    """Validates StackMixin: the request carries the view key shown when the key was
    pressed and the focused portfolio (or null fund-wide), so the cockpit reopens on
    them."""
    app = _make_shell(shell_env, portfolio_id=portfolio)
    async with app.run_test(size=_SIZE) as pilot:
        await pilot.pause()
        app.query_one(ContentSwitcher).current = f"view-{view}"
        await pilot.pause()
        app.action_stack_migrate()
        await _press(app, pilot, "#confirm-yes")

    written = _written(exports)
    assert written["view"] == view
    assert written["portfolio"] == (None if portfolio is None else str(portfolio))


@pytest.mark.criterion("REQ-ING-045")
@pytest.mark.asyncio
async def test_with_no_view_shown_the_request_reopens_on_the_first_view(
    shell_env, exports
) -> None:
    """Validates StackMixin: a cockpit with no content pane selected still records a
    view key the host accepts, the first of the sidebar, rather than failing."""
    app = _make_shell(shell_env)
    async with app.run_test(size=_SIZE) as pilot:
        await pilot.pause()
        app.query_one(ContentSwitcher).current = None
        await pilot.pause()
        app.action_stack_migrate()
        await _press(app, pilot, "#confirm-yes")

    assert _written(exports)["view"] == VIEW_SPECS[0][0]


@pytest.mark.criterion("REQ-ING-045")
@pytest.mark.asyncio
@pytest.mark.parametrize("method", [method for method, _action in _CONFIRMED])
@pytest.mark.parametrize("way", ["button", "escape"])
async def test_cancel_writes_nothing_and_keeps_the_app_open(
    shell_env, exports, method, way
) -> None:
    """Validates StackMixin: Cancel and escape both close the dialog with nothing
    recorded, a status line saying so and the cockpit still running."""
    app = _make_shell(shell_env)
    async with app.run_test(size=_SIZE) as pilot:
        await pilot.pause()
        getattr(app, method)()
        await pilot.pause()
        if way == "button":
            await _press(app, pilot, "#confirm-no")
        else:
            await pilot.press("escape")
            await pilot.pause()

        assert not _modal_open(app)
        assert "cancelled" in app.last_status
        assert app.return_code is None
    assert not _request_file(exports).exists()


@pytest.mark.criterion("REQ-ING-045")
@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("method", "words"),
    [
        (
            "action_stack_migrate",
            ("portopt migrate", "closes", "this terminal", "reopens here"),
        ),
        ("action_stack_setup", ("portopt setup --reconfigure",)),
    ],
)
async def test_the_confirm_says_what_will_happen(shell_env, method, words) -> None:
    """Validates StackMixin: the dialog names the command, says the cockpit closes,
    that the command runs in this terminal and that the cockpit reopens here."""
    app = _make_shell(shell_env)
    async with app.run_test(size=_SIZE) as pilot:
        await pilot.pause()
        getattr(app, method)()
        await pilot.pause()

        prompt = app.screen._prompt
    for word in words:
        assert word in prompt


# --- the stop -----------------------------------------------------------------


@pytest.mark.criterion("REQ-ING-045")
@pytest.mark.asyncio
async def test_stop_offers_the_fund_engine_or_the_whole_stack(shell_env) -> None:
    """Validates StackMixin: the stop dialog offers exactly the fund engine and the
    whole stack, names both commands and says the cockpit does not reopen afterwards."""
    app = _make_shell(shell_env)
    async with app.run_test(size=_SIZE) as pilot:
        await pilot.pause()
        app.action_stack_stop()
        await pilot.pause()

        assert isinstance(app.screen, ScopePickScreen)
        assert [value for _label, value in app.screen._scopes] == ["stop", "stop_all"]
        prompt = app.screen._prompt
        assert "portopt stop" in prompt
        assert "portopt stop --all" in prompt
        assert "does not reopen" in prompt


@pytest.mark.criterion("REQ-ING-045")
@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("button", "action"),
    [("#scope-stop", "stack.stop"), ("#scope-stop_all", "stack.stop_all")],
)
async def test_each_stop_scope_records_its_own_action(
    shell_env, exports, button, action
) -> None:
    """Validates StackMixin: picking the fund engine records stack.stop and picking
    the whole stack records stack.stop_all, and the app exits with status 75."""
    app = _make_shell(shell_env)
    async with app.run_test(size=_SIZE) as pilot:
        await pilot.pause()
        app.action_stack_stop()
        await _press(app, pilot, button)

    assert _written(exports)["action"] == action
    assert app.return_code == handoff.HANDOFF_EXIT_STATUS


@pytest.mark.criterion("REQ-ING-045")
@pytest.mark.asyncio
@pytest.mark.parametrize("way", ["button", "escape"])
async def test_cancelling_the_stop_writes_nothing(shell_env, exports, way) -> None:
    """Validates StackMixin: Cancel and escape on the stop dialog record nothing and
    leave the cockpit open."""
    app = _make_shell(shell_env)
    async with app.run_test(size=_SIZE) as pilot:
        await pilot.pause()
        app.action_stack_stop()
        await pilot.pause()
        if way == "button":
            await _press(app, pilot, "#scope-cancel")
        else:
            await pilot.press("escape")
            await pilot.pause()

        assert not _modal_open(app)
        assert "cancelled" in app.last_status
        assert app.return_code is None
    assert not _request_file(exports).exists()


# --- work in flight -----------------------------------------------------------


@pytest.mark.criterion("REQ-ING-045")
@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("holds_round", "ask_pending", "named"),
    [
        (False, 0, ()),
        (True, 0, ("a run or an inputs save",)),
        (False, 1, ("an Ask question",)),
        (True, 2, ("a run or an inputs save", "an Ask question")),
    ],
)
@pytest.mark.parametrize("method", ["action_stack_migrate", "action_stack_stop"])
async def test_the_confirm_names_a_run_in_flight_and_a_pending_ask_turn(
    shell_env, method, holds_round, ask_pending, named
) -> None:
    """Validates StackMixin: each dialog names a run or inputs save in flight and a
    pending Ask question, alone or together, and says closing the cockpit ends it;
    with neither in flight it says nothing of the kind."""
    app = _make_shell(shell_env)
    async with app.run_test(size=_SIZE) as pilot:
        await pilot.pause()
        if holds_round:
            assert app._round_lock.acquire(blocking=False)
        app._ask_pending = ask_pending
        try:
            assert app.stack_in_flight() == (", ".join(named) or None)
            getattr(app, method)()
            await pilot.pause()
            prompt = app.screen._prompt
        finally:
            if holds_round:
                app._round_lock.release()
            app._ask_pending = 0

    for name in named:
        assert name in prompt
    assert ("ends what is still in progress" in prompt) == bool(named)


@pytest.mark.criterion("REQ-ING-045")
@pytest.mark.asyncio
@pytest.mark.parametrize("method", _ACTION_NAMES)
async def test_an_approval_being_applied_refuses_without_a_confirm(
    shell_env, exports, method
) -> None:
    """Validates StackMixin: while a gate-mutating action holds the action lock every
    stack action refuses with the single-flight text, opening no dialog."""
    app = _make_shell(shell_env)
    async with app.run_test(size=_SIZE) as pilot:
        await pilot.pause()
        assert app._action_lock.acquire(blocking=False)
        try:
            getattr(app, method)()
            await pilot.pause()
        finally:
            app._action_lock.release()

        assert "another action is still in progress" in app.last_status
        assert not _modal_open(app)
        assert app.return_code is None
    assert not _request_file(exports).exists()


@pytest.mark.criterion("REQ-ING-045")
@pytest.mark.asyncio
async def test_an_approval_that_starts_behind_an_open_confirm_refuses_the_request(
    shell_env, exports
) -> None:
    """Validates StackMixin: a gate change that begins while the dialog is open is
    caught when Confirm is pressed, so closing the cockpit cannot cut it mid-commit."""
    app = _make_shell(shell_env)
    async with app.run_test(size=_SIZE) as pilot:
        await pilot.pause()
        app.action_stack_migrate()
        await pilot.pause()
        assert isinstance(app.screen, ConfirmScreen)
        assert app._action_lock.acquire(blocking=False)
        try:
            await _press(app, pilot, "#confirm-yes")
        finally:
            app._action_lock.release()

        assert "another action is still in progress" in app.last_status
        assert app.return_code is None
    assert not _request_file(exports).exists()


# --- failures -----------------------------------------------------------------


@pytest.mark.criterion("REQ-ING-045")
@pytest.mark.asyncio
@pytest.mark.parametrize(
    "error", [PermissionError("denied: /private/exports"), ValueError("too large")]
)
async def test_a_failed_write_keeps_the_app_open_and_says_so(
    shell_env, exports, monkeypatch, caplog, error
) -> None:
    """Validates StackMixin: a request that cannot be written leaves the cockpit open,
    puts a status line up and logs one record with the exception class and nothing
    taken from the error text or the nonce."""

    def refuse(*_args: object, **_kwargs: object) -> None:
        """Fail as a read-only or full exports directory would."""
        raise error

    monkeypatch.setattr(stack, "write_request", refuse)
    caplog.set_level(logging.WARNING, logger=stack.logger.name)
    app = _make_shell(shell_env)
    async with app.run_test(size=_SIZE) as pilot:
        await pilot.pause()
        app.action_stack_migrate()
        await _press(app, pilot, "#confirm-yes")

        assert app.last_status == stack._WRITE_FAILED
        assert app.return_code is None

    records = [r for r in caplog.records if r.name == stack.logger.name]
    assert len(records) == 1
    message = records[0].getMessage()
    assert type(error).__name__ in message
    assert str(error) not in message
    assert _NONCE not in message
    assert not _request_file(exports).exists()


@pytest.mark.criterion("REQ-ING-045")
@pytest.mark.asyncio
async def test_a_nonce_lost_after_the_confirm_is_reported_as_not_launched(
    shell_env, exports, monkeypatch
) -> None:
    """Validates StackMixin: when the write itself finds no valid nonce, the user gets
    the same not-started-by-optimizer line and the cockpit stays open."""

    def unavailable(*_args: object, **_kwargs: object) -> None:
        """Fail as the write does when the nonce is gone."""
        raise handoff.HandoffUnavailable("not started by optimizer")

    monkeypatch.setattr(stack, "write_request", unavailable)
    app = _make_shell(shell_env)
    async with app.run_test(size=_SIZE) as pilot:
        await pilot.pause()
        app.action_stack_migrate()
        await _press(app, pilot, "#confirm-yes")

        assert "optimizer" in app.last_status
        assert "portopt migrate" in app.last_status
        assert app.return_code is None
    assert not _request_file(exports).exists()


# --- the Ask agent ------------------------------------------------------------


@pytest.mark.criterion("REQ-ING-045")
def test_ask_has_no_stack_or_data_verb() -> None:
    """Validates fund.tui.ask: no verb the Ask agent turns into an action is a stack
    command, so a typed sentence can never start, stop or migrate the stack."""
    words = set(tui_ask._ACTION_VERBS) | set(tui_ask._ACTION_VERBS.values())

    assert not words & {"start", "stop", "migrate", "setup", "status"}
