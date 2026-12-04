"""The cockpit hosts its ten views in a workspace of one to four panels.

The first group are the parity checks for the swap from a content switcher: the shell
opens on its initial view, a sidebar pick shows a view and moves focus into it, every
view stays mounted under its ``view-<key>`` id, and the key the host handoff records
follows the view on screen. The second group covers several panels at once: the poll
tick repaints every visible view, the layout selector and a terminal resize pick the
arrangement, and the app-level keys act only on the active panel. The shell runs under
Textual's headless pilot over an empty SQLite database, or one holding a paused gate.
"""

from __future__ import annotations

import threading
import time
from collections.abc import Callable
from contextlib import contextmanager
from types import SimpleNamespace

import pytest
from _fund_fakes import MEAN_RISK, PORTFOLIO_ID, threaded_sqlite_engine
from langgraph.checkpoint.memory import MemorySaver
from langgraph.store.memory import InMemoryStore
from sqlalchemy.orm import sessionmaker
from test_tui import _screen_lines, tui_env  # noqa: F401  (resolved by name in ``gate_env``)
from textual.pilot import Pilot
from textual.widgets import ContentSwitcher, Input, ListView, OptionList, Select, Static

from fund.audit import AgentRunRepository, HumanAuditLogRepository
from fund.tui.app import ShellApp
from fund.tui.screens import ConfirmScreen, ScopePickScreen
from fund.tui.views import VIEW_SPECS, ShellView
from fund.tui.workspace import Arrangement, LayoutSpec
from fund.tui.workspace.workspace import Workspace

_SIZE = (120, 40)
_WIDE = (200, 50)
_VIEW_KEYS = tuple(key for key, _title in VIEW_SPECS)
_FOUR_KEYS = ("posture", "decisions", "audit", "performance")
_LAYOUT_LABELS = ("One panel", "Two side by side", "Two stacked", "Four panels")
_WAIT_SECONDS = 10.0


@pytest.fixture
def shell_env(tmp_path):
    """An empty isolated SQLite and in-memory LangGraph handles for the shell."""
    engine = threaded_sqlite_engine(tmp_path / "workspace.db")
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


@pytest.fixture
def gate_env(request):
    """The seeded database with one paused rebalance gate, as ``test_tui.tui_env``."""
    return request.getfixturevalue("tui_env")


def _make_shell(env) -> ShellApp:
    """Build a shell on ``env``; a long poll interval keeps timer ticks away."""
    return ShellApp(
        session_factory=env.get_session,
        persistence=env.persistence,
        model_factory=lambda: None,
        poll_interval=30.0,
    )


async def _pick_from_sidebar(app: ShellApp, pilot, key: str) -> ShellView:
    """Open ``key`` the way a user does: highlight it in the rail, press Enter."""
    sidebar = app.query_one("#sidebar", ListView)
    sidebar.focus()
    sidebar.index = _VIEW_KEYS.index(key)
    await pilot.pause()
    await pilot.press("enter")
    await pilot.pause()
    return app.query_one(f"#view-{key}", ShellView)


@pytest.mark.asyncio
async def test_shell_opens_on_the_initial_view_in_one_panel(shell_env) -> None:
    app = _make_shell(shell_env)
    async with app.run_test(size=_SIZE) as pilot:
        await pilot.pause()

        workspace = app.query_one("#content", Workspace)
        assert workspace.visible_keys() == ("posture",)
        assert workspace.active_key == "posture"
        posture = app.query_one("#view-posture", ShellView)
        assert posture.display
        assert posture.region.height > 0
        assert not app.query(ContentSwitcher)


@pytest.mark.asyncio
async def test_sidebar_pick_shows_the_view_and_focuses_it(shell_env) -> None:
    app = _make_shell(shell_env)
    async with app.run_test(size=_SIZE) as pilot:
        await pilot.pause()

        audit = await _pick_from_sidebar(app, pilot, "audit")

        assert app.workspace.active_key == "audit"
        assert app.workspace.visible_keys() == ("audit",)
        assert audit.display
        focused = app.focused
        assert focused is not None
        assert audit in focused.ancestors_with_self


@pytest.mark.asyncio
async def test_all_ten_views_stay_mounted_with_their_ids(shell_env) -> None:
    app = _make_shell(shell_env)
    async with app.run_test(size=_SIZE) as pilot:
        await pilot.pause()

        assert len(_VIEW_KEYS) == 10
        for key in _VIEW_KEYS:
            view = app.query_one(f"#view-{key}", ShellView)
            assert view.view_key == key
            assert app.workspace.view(key) is view


@pytest.mark.asyncio
@pytest.mark.parametrize("key", _VIEW_KEYS)
async def test_current_view_key_matches_the_active_view(shell_env, key) -> None:
    app = _make_shell(shell_env)
    async with app.run_test(size=_SIZE) as pilot:
        await pilot.pause()

        await _pick_from_sidebar(app, pilot, key)

        assert app._current_view_key() == key


# --- several panels at once ---------------------------------------------------


def _show(app: ShellApp, keys: tuple[str, ...]) -> None:
    """Put ``keys`` into the workspace, one per slot, in the arrangement they need."""
    arrangement = {
        1: Arrangement.ONE,
        2: Arrangement.SIDE_BY_SIDE,
        4: Arrangement.FOUR,
    }[len(keys)]
    app.workspace.apply(
        LayoutSpec("test", arrangement, keys, (True,) * len(keys), None)
    )


async def _until(pilot: Pilot, condition: Callable[[], bool]) -> None:
    """Let the app run until ``condition`` holds, failing after a fixed wait."""
    end = time.monotonic() + _WAIT_SECONDS
    while not condition():
        assert time.monotonic() < end, "timed out waiting for the condition"
        await pilot.pause(0.02)


def _blocking_poll_task(
    key: str, gate: threading.Event, reads: list[str], painted: list[str]
) -> Callable[[], tuple[Callable[[], str], Callable[[str], None]]]:
    """A ``poll_task`` whose read starts at once and ends only when ``gate`` opens."""

    def poll_task() -> tuple[Callable[[], str], Callable[[str], None]]:
        def read() -> str:
            reads.append(key)
            assert gate.wait(_WAIT_SECONDS)
            return key

        return read, painted.append

    return poll_task


def _run_status(env) -> str:
    with env.get_session() as session:
        return AgentRunRepository(session).get_run(env.run_id).status


@pytest.mark.asyncio
async def test_four_views_repaint_on_a_tick(shell_env) -> None:
    app = _make_shell(shell_env)
    async with app.run_test(size=_WIDE) as pilot:
        await pilot.pause()
        _show(app, _FOUR_KEYS)
        await pilot.pause()
        await app.workers.wait_for_complete()
        workspace = app.workspace
        before = {key: workspace.view(key).render_count for key in _VIEW_KEYS}

        app._poll()
        await app.workers.wait_for_complete()
        await pilot.pause()

        for key in _FOUR_KEYS:
            assert workspace.view(key).render_count > before[key], key
        for key in set(_VIEW_KEYS) - set(_FOUR_KEYS):
            assert workspace.view(key).render_count == before[key], key


@pytest.mark.asyncio
async def test_heavy_views_poll_independently(shell_env, monkeypatch) -> None:
    app = _make_shell(shell_env)
    async with app.run_test(size=_WIDE) as pilot:
        await pilot.pause()
        _show(app, ("posture", "data"))
        await pilot.pause()
        await app.workers.wait_for_complete()
        gates = {"posture": threading.Event(), "data": threading.Event()}
        reads: list[str] = []
        painted: list[str] = []
        for key, gate in gates.items():
            monkeypatch.setattr(
                app.workspace.view(key),
                "poll_task",
                _blocking_poll_task(key, gate, reads, painted),
            )
        try:
            app._poll()
            await _until(pilot, lambda: sorted(reads) == ["data", "posture"])
            assert app._poll_inflight == {"posture", "data"}

            gates["posture"].set()
            await _until(pilot, lambda: painted == ["posture"])
            assert app._poll_inflight == {"data"}

            # Posture's read finished, so it starts again; data's is still in flight
            # and is skipped rather than piled up behind itself.
            app._poll()
            await _until(pilot, lambda: reads.count("posture") == 2)
            assert reads.count("data") == 1
        finally:
            for gate in gates.values():
                gate.set()
            await app.workers.wait_for_complete()


@pytest.mark.asyncio
async def test_decisions_keys_are_inert_while_another_panel_is_active(
    gate_env,
) -> None:
    env = gate_env
    app = _make_shell(env)
    async with app.run_test(size=_SIZE) as pilot:
        await pilot.pause()
        _show(app, ("decisions", "audit"))
        await pilot.pause()
        app._refresh()
        decisions = app.workspace.view("decisions")
        decisions.select_run(env.run_id)
        await pilot.pause()
        assert decisions.select_candidate(MEAN_RISK)
        app.workspace.activate("audit")
        app.workspace.view("audit").focus_primary()
        await pilot.pause()
        screens = len(app.screen_stack)

        for key in ("a", "r", "k"):
            await pilot.press(key)
            await pilot.pause()
            assert len(app.screen_stack) == screens, key
            assert app.last_worker is None, key
            # The only word a refused key leaves is its hint, never an outcome.
            assert app.last_status in ("", "select a paused run first"), key
        assert _run_status(env) == "paused"
        with env.get_session() as session:
            assert HumanAuditLogRepository(session).list_recent() == []

        app.workspace.activate("decisions")
        decisions.focus_primary()
        await pilot.pause()
        await pilot.press("k")
        await pilot.pause()
        assert isinstance(app.screen, ScopePickScreen)
        await pilot.press("escape")
        await pilot.pause()
        await pilot.press("a")
        await pilot.pause()
        assert isinstance(app.screen, ConfirmScreen)
        await pilot.press("escape")
        await pilot.pause()

        assert _run_status(env) == "paused"


@pytest.mark.asyncio
async def test_resize_collapses_and_restores_the_requested_layout(shell_env) -> None:
    app = _make_shell(shell_env)
    async with app.run_test(size=_WIDE) as pilot:
        await pilot.pause()
        workspace = app.workspace
        _show(app, _FOUR_KEYS)
        await pilot.pause()
        assert workspace.visible_keys() == _FOUR_KEYS

        for size, effective, shown in (
            ((120, 50), "-side", _FOUR_KEYS[:2]),
            ((90, 50), "-stacked", _FOUR_KEYS[:2]),
            ((60, 20), "-one", _FOUR_KEYS[:1]),
            (_WIDE, "-four", _FOUR_KEYS),
        ):
            await pilot.resize_terminal(*size)
            await pilot.pause()

            assert workspace.visible_keys() == shown, size
            assert workspace.has_class(effective), size
            assert workspace.snapshot().arrangement is Arrangement.FOUR, size
            for key in _FOUR_KEYS:
                view = app.query_one(f"#view-{key}", ShellView)
                assert view.display is (key in shown), (size, key)


@pytest.mark.asyncio
async def test_layout_select_offers_the_four_arrangements(shell_env) -> None:
    app = _make_shell(shell_env)
    async with app.run_test(size=_WIDE) as pilot:
        await pilot.pause()

        select = app.query_one("#hdr-layout", Select)
        overlay = select.query_one("SelectOverlay", OptionList)

        labels = [
            str(overlay.get_option_at_index(index).prompt)
            for index in range(overlay.option_count)
        ]
        assert labels == list(_LAYOUT_LABELS)
        assert select.value is Arrangement.ONE


@pytest.mark.asyncio
async def test_layout_select_changes_the_arrangement(shell_env) -> None:
    app = _make_shell(shell_env)
    async with app.run_test(size=_WIDE) as pilot:
        await pilot.pause()
        workspace = app.workspace
        assert len(workspace.visible_keys()) == 1

        app.query_one("#hdr-layout", Select).value = Arrangement.SIDE_BY_SIDE
        await pilot.pause()

        assert len(workspace.visible_keys()) == 2
        assert workspace.snapshot().arrangement is Arrangement.SIDE_BY_SIDE
        # The portfolio handler must not read the layout pick as a portfolio id.
        assert app._portfolio_id is None


@pytest.mark.asyncio
async def test_a_portfolio_pick_leaves_the_layout_alone(gate_env) -> None:
    app = _make_shell(gate_env)
    async with app.run_test(size=_WIDE) as pilot:
        await pilot.pause()
        layout = app.query_one("#hdr-layout", Select)
        layout.value = Arrangement.STACKED
        await pilot.pause()

        app.query_one("#hdr-portfolio", Select).value = str(PORTFOLIO_ID)
        await pilot.pause()

        assert app._portfolio_id == PORTFOLIO_ID
        assert layout.value is Arrangement.STACKED
        assert len(app.workspace.visible_keys()) == 2


@pytest.mark.asyncio
async def test_layout_select_follows_a_panel_closed_from_four(shell_env) -> None:
    app = _make_shell(shell_env)
    async with app.run_test(size=_WIDE) as pilot:
        await pilot.pause()
        _show(app, _FOUR_KEYS)
        await pilot.pause()
        select = app.query_one("#hdr-layout", Select)
        assert select.value is Arrangement.FOUR

        await pilot.click("#panel-audit #panel-close")
        await pilot.pause()

        assert app.workspace.visible_keys() == _FOUR_KEYS[:2]
        assert select.value is Arrangement.SIDE_BY_SIDE


@pytest.mark.asyncio
async def test_header_shows_the_workspace_ticker(shell_env) -> None:
    app = _make_shell(shell_env)
    async with app.run_test(size=_WIDE) as pilot:
        await pilot.pause()
        label = app.query_one("#hdr-ticker", Static)
        assert str(label.render()) == "ticker: -"

        app.workspace.set_ticker("brk-b")
        await pilot.pause()
        assert str(label.render()) == "ticker: BRK-B"

        app.workspace.set_ticker(None)
        await pilot.pause()
        assert str(label.render()) == "ticker: -"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("size", "painted"),
    [((120, 30), True), ((100, 30), True), ((99, 30), False), ((80, 24), False)],
)
async def test_header_ticker_gives_way_when_the_header_is_too_narrow(
    shell_env, size, painted
) -> None:
    app = _make_shell(shell_env)
    async with app.run_test(size=size) as pilot:
        await pilot.pause()

        header = app.query_one("#shell-header")
        row = _screen_lines(app)[header.region.y]
        assert app.query_one("#hdr-ticker", Static).display is painted
        assert ("ticker: -" in row) is painted
        # The prompt of the portfolio picker is what the ticker label must not squeeze.
        assert "fund-wide" in row


@pytest.mark.asyncio
async def test_header_ticker_follows_a_restored_layout_and_shows_markup_as_text(
    shell_env,
) -> None:
    app = _make_shell(shell_env)
    async with app.run_test(size=_WIDE) as pilot:
        await pilot.pause()
        label = app.query_one("#hdr-ticker", Static)

        app.workspace.apply(
            LayoutSpec("test", Arrangement.ONE, ("posture",), (True,), "[b]x")
        )
        await pilot.pause()

        assert str(label.render()) == "ticker: [B]X"


@pytest.mark.asyncio
async def test_close_button_hides_a_panel_but_keeps_its_state(shell_env) -> None:
    app = _make_shell(shell_env)
    async with app.run_test(size=_WIDE) as pilot:
        await pilot.pause()
        workspace = app.workspace
        _show(app, ("audit", "ask"))
        await pilot.pause()
        ask = workspace.view("ask")
        draft = ask.query_one("#ask-input", Input)
        draft.value = "what changed overnight?"
        app._refresh()
        rendered = ask.render_count

        await pilot.click("#panel-ask #panel-close")
        await pilot.pause()

        assert workspace.visible_keys() == ("audit",)
        assert app.query_one("#view-ask", ShellView) is ask
        assert ask.display is False
        app._poll()
        await app.workers.wait_for_complete()
        await pilot.pause()
        assert ask.render_count == rendered
        assert draft.value == "what changed overnight?"

        workspace.show("ask")
        await pilot.pause()
        assert workspace.view("ask") is ask
        assert ask.display is True
        assert draft.value == "what changed overnight?"
