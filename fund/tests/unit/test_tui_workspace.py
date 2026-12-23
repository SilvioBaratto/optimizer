"""The cockpit hosts its ten views in a workspace of one to four panels.

The first group are the parity checks for the swap from a content switcher: the shell
opens on its initial view, a menu pick shows a view and moves focus into it, every
view stays mounted under its ``view-<key>`` id, and the key the host handoff records
follows the view on screen. The second group covers several panels at once: the poll
tick repaints every visible view, the layout selector and a terminal resize pick the
arrangement, and the app-level keys act only on the active panel. The last group covers
the saved layout: the cockpit reopens the way it was left, saves each change off the
event loop, and records the layout before it hands over to the host. The shell runs
under Textual's headless pilot over an empty SQLite database, or one holding a paused
gate.
"""

from __future__ import annotations

import asyncio
import json
import threading
import time
from collections.abc import Awaitable, Callable, Iterator
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from _fund_fakes import MEAN_RISK, PORTFOLIO_ID, threaded_sqlite_engine
from _workspace_helpers import open_view, pick_from_menu
from langgraph.checkpoint.memory import MemorySaver
from langgraph.store.memory import InMemoryStore
from sqlalchemy.orm import sessionmaker
from test_tui import _screen_lines, tui_env  # noqa: F401  (resolved by name in ``gate_env``)
from textual.pilot import Pilot
from textual.widgets import ContentSwitcher, Input, OptionList, Select, Static

from fund.audit import AgentRunRepository, HumanAuditLogRepository
from fund.tui import handoff
from fund.tui._mixins.workspace import _LAYOUT_FLUSH_SECONDS
from fund.tui.app import ShellApp
from fund.tui.screens import ConfirmScreen, ScopePickScreen
from fund.tui.views import VIEW_SPECS, ShellView, build_views
from fund.tui.workspace import (
    LEGACY_KEYS,
    Arrangement,
    LayoutSpec,
    LayoutStore,
    MenuBar,
    NameLayoutScreen,
    layout_to_record,
)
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


def _make_shell(env, **kwargs) -> ShellApp:
    """Build a shell on ``env``; a long poll interval keeps timer ticks away."""
    return ShellApp(
        session_factory=env.get_session,
        persistence=env.persistence,
        model_factory=lambda: None,
        poll_interval=30.0,
        **kwargs,
    )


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
async def test_menu_pick_shows_the_view_and_focuses_it(shell_env) -> None:
    app = _make_shell(shell_env)
    async with app.run_test(size=_SIZE) as pilot:
        await pilot.pause()

        audit = await pick_from_menu(app, "audit", pilot)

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

        await open_view(app, key, pilot)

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


# --- the saved layout ---------------------------------------------------------

_NONCE = "0123456789abcdef0123456789abcdef"
_LAYOUT_NAMESPACE = ("workspace", "layout")
_LAST_KEY = "last"
_LAYOUT_THREAD_PREFIX = "workspace-layout"
# A short wait bound, so a test of a stalled store need not sit out the real one.
_SHORT_FLUSH_BOUND = 0.6
_SAVED_LAYOUT = LayoutSpec(
    "last", Arrangement.SIDE_BY_SIDE, ("audit", "ask"), (True, False), "AAPL"
)


class _WatchedStore:
    """An in-memory store that records layout writes and can slow, fail or stall them.

    Only the layout namespace is affected, so the Ask history that shares the store
    behaves as it does in production.
    """

    def __init__(
        self,
        *,
        delay: float = 0.0,
        fail_writes: bool = False,
        fail_reads: bool = False,
        hold_writes: threading.Event | None = None,
        hold_named_writes: threading.Event | None = None,
        hold_reads: threading.Event | None = None,
    ) -> None:
        self.inner = InMemoryStore()
        self.delay = delay
        self.fail_writes = fail_writes
        self.fail_reads = fail_reads
        self.hold_writes = hold_writes
        self.hold_named_writes = hold_named_writes
        self.hold_reads = hold_reads
        self.layout_writes: list[tuple[str, dict[str, Any]]] = []

    def put(self, namespace: tuple[str, ...], key: str, value: Any, *args, **kwargs):
        if namespace == _LAYOUT_NAMESPACE:
            time.sleep(self.delay)
            if self.hold_writes is not None:
                assert self.hold_writes.wait(_WAIT_SECONDS)
            if self.hold_named_writes is not None and key != _LAST_KEY:
                assert self.hold_named_writes.wait(_WAIT_SECONDS)
            if self.fail_writes:
                raise RuntimeError("store down")
            self.layout_writes.append((threading.current_thread().name, value))
        return self.inner.put(namespace, key, value, *args, **kwargs)

    def get(self, namespace: tuple[str, ...], key: str, *args, **kwargs):
        if namespace == _LAYOUT_NAMESPACE:
            if self.hold_reads is not None:
                assert self.hold_reads.wait(_WAIT_SECONDS)
            if self.fail_reads:
                raise RuntimeError("store down")
        return self.inner.get(namespace, key, *args, **kwargs)

    def __getattr__(self, name: str):
        return getattr(self.inner, name)


@pytest.fixture
def exports(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Path:
    """Launch the cockpit the way ``optimizer`` does, exports under ``tmp_path``."""
    directory = tmp_path / "exports"
    monkeypatch.setenv(handoff.NONCE_ENV, _NONCE)
    monkeypatch.setenv("FUND_EXPORT_DIR", str(directory))
    return directory


def _written(exports: Path) -> dict:
    return json.loads((exports / handoff.REQUEST_FILENAME).read_text(encoding="utf-8"))


def _layouts(store: Any) -> LayoutStore:
    """The layout store over ``store``, which the test reads and seeds through."""
    return LayoutStore(store, frozenset(LEGACY_KEYS))


def _env_with_store(env, store: Any) -> SimpleNamespace:
    """``env`` with its LangGraph store replaced (``None`` for a run without one)."""
    persistence = SimpleNamespace(saver=env.persistence.saver, store=store, pool=None)
    return SimpleNamespace(get_session=env.get_session, persistence=persistence)


async def _flush_layout_io(app: ShellApp) -> None:
    """Wait for every queued layout read and write, leaving the event loop free."""
    await asyncio.to_thread(app._layout_io.submit(lambda: None).result, _WAIT_SECONDS)


@pytest.mark.asyncio
async def test_last_layout_is_restored_on_start(shell_env) -> None:
    _layouts(shell_env.persistence.store).save_last(_SAVED_LAYOUT)
    app = _make_shell(shell_env)
    async with app.run_test(size=_SIZE) as pilot:
        await _until(pilot, lambda: app.workspace.visible_keys() == ("audit", "ask"))
        await pilot.pause()

        workspace = app.workspace
        assert workspace.snapshot() == _SAVED_LAYOUT
        assert workspace.active_key == "audit"
        assert workspace.view("audit").display
        assert workspace.view("ask").display
        assert not workspace.view("posture").display
        assert app.query_one("#hdr-layout", Select).value is Arrangement.SIDE_BY_SIDE
        assert str(app.query_one("#hdr-ticker", Static).render()) == "ticker: AAPL"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("view", "visible", "writes"),
    [
        # Already on screen: only the active panel changes, so nothing is written.
        ("ask", ("audit", "ask"), 0),
        # Not on screen: it takes the active panel's slot, and that layout is saved.
        ("stack", ("stack", "ask"), 1),
    ],
)
async def test_explicit_initial_view_is_shown_in_the_restored_layout(
    shell_env, view, visible, writes
) -> None:
    store = _WatchedStore()
    _layouts(store.inner).save_last(_SAVED_LAYOUT)
    app = _make_shell(_env_with_store(shell_env, store), initial_view=view)
    async with app.run_test(size=_SIZE) as pilot:
        await _until(pilot, lambda: app.workspace.visible_keys() == visible)
        await pilot.pause()
        await _flush_layout_io(app)

        snapshot = app.workspace.snapshot()
        assert app.workspace.active_key == view
        assert snapshot.arrangement is Arrangement.SIDE_BY_SIDE
        assert snapshot.ticker == "AAPL"
        assert snapshot.linked == _SAVED_LAYOUT.linked
        assert len(store.layout_writes) == writes


@pytest.mark.asyncio
async def test_layout_save_failure_does_not_break_the_shell(shell_env) -> None:
    store = _WatchedStore(fail_writes=True)
    app = _make_shell(_env_with_store(shell_env, store))
    async with app.run_test(size=_SIZE) as pilot:
        await pilot.pause()

        _show(app, ("audit", "ask"))
        await pilot.pause()
        await _flush_layout_io(app)
        await open_view(app, "decisions", pilot)

        assert app.workspace.visible_keys() == ("decisions", "ask")
        assert app.workspace.active_key == "decisions"
        assert app.last_status == ""
        assert store.layout_writes == []


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "record",
    [
        {},
        {"arrangement": "nope", "slots": ["audit"]},
        {"arrangement": "side"},
        {"arrangement": "side", "slots": "audit"},
    ],
)
async def test_a_corrupt_saved_layout_falls_back_to_the_default(
    shell_env, record
) -> None:
    shell_env.persistence.store.put(_LAYOUT_NAMESPACE, "last", record, index=False)
    app = _make_shell(shell_env)
    async with app.run_test(size=_SIZE) as pilot:
        await pilot.pause()
        await _flush_layout_io(app)
        await pilot.pause()

        assert app.workspace.visible_keys() == ("posture",)
        assert app.workspace.active_key == "posture"
        assert app.query_one("#hdr-layout", Select).value is Arrangement.ONE
        assert app.last_status == ""


@pytest.mark.asyncio
@pytest.mark.parametrize(("view", "shown"), [(None, "posture"), ("audit", "audit")])
async def test_an_unreadable_store_falls_back_to_the_default(
    shell_env, view, shown
) -> None:
    store = _WatchedStore(fail_reads=True)
    app = _make_shell(_env_with_store(shell_env, store), initial_view=view)
    async with app.run_test(size=_SIZE) as pilot:
        await pilot.pause()
        await _flush_layout_io(app)
        await pilot.pause()

        assert app.workspace.visible_keys() == (shown,)
        assert app.workspace.active_key == shown
        assert app.last_status == ""


@pytest.mark.asyncio
async def test_layout_changes_are_saved_in_order_off_the_loop(shell_env) -> None:
    store = _WatchedStore(delay=0.05)
    app = _make_shell(_env_with_store(shell_env, store))
    async with app.run_test(size=_WIDE) as pilot:
        await pilot.pause()

        _show(app, ("audit", "ask"))
        await pilot.pause()
        _show(app, _FOUR_KEYS)
        await pilot.pause()
        app.workspace.set_ticker("brk-b")
        await pilot.pause()
        await _flush_layout_io(app)
        final = app.workspace.snapshot()

    slots = [record["slots"] for _thread, record in store.layout_writes]
    assert slots == [["audit", "ask"], list(_FOUR_KEYS), list(_FOUR_KEYS)]
    assert store.layout_writes[-1][1] == layout_to_record(final)
    assert final.ticker == "BRK-B"
    for thread_name, _record in store.layout_writes:
        assert thread_name.startswith(_LAYOUT_THREAD_PREFIX)


@pytest.mark.asyncio
async def test_restoring_a_layout_does_not_save_it_again(shell_env) -> None:
    store = _WatchedStore()
    _layouts(store.inner).save_last(_SAVED_LAYOUT)
    app = _make_shell(_env_with_store(shell_env, store))
    async with app.run_test(size=_SIZE) as pilot:
        await _until(pilot, lambda: app.workspace.visible_keys() == ("audit", "ask"))
        await pilot.pause()
        await _flush_layout_io(app)
        await pilot.pause()
        await _flush_layout_io(app)

    assert store.layout_writes == []


@pytest.mark.asyncio
async def test_a_layout_chosen_before_the_saved_one_is_read_is_kept(shell_env) -> None:
    release = threading.Event()
    store = _WatchedStore(hold_reads=release)
    _layouts(store.inner).save_last(_SAVED_LAYOUT)
    app = _make_shell(_env_with_store(shell_env, store))
    async with app.run_test(size=_SIZE) as pilot:
        try:
            await pilot.pause()
            _show(app, ("decisions", "performance"))
            await pilot.pause()
        finally:
            release.set()
        await _flush_layout_io(app)
        await pilot.pause()

        assert app.workspace.visible_keys() == ("decisions", "performance")
        assert store.layout_writes[-1][1]["slots"] == ["decisions", "performance"]


@pytest.mark.asyncio
async def test_a_save_before_the_saved_layout_is_read_leaves_it_alone(
    shell_env,
) -> None:
    release = threading.Event()
    store = _WatchedStore(hold_reads=release)
    _layouts(store.inner).save_last(_SAVED_LAYOUT)
    app = _make_shell(_env_with_store(shell_env, store))
    async with app.run_test(size=_SIZE) as pilot:
        try:
            await pilot.pause()
            app._save_layout_now()
        finally:
            release.set()
        await _until(pilot, lambda: app.workspace.visible_keys() == ("audit", "ask"))

    assert store.layout_writes == []


@pytest.mark.asyncio
async def test_without_a_store_the_shell_works_and_saves_nothing(
    shell_env, exports
) -> None:
    app = _make_shell(_env_with_store(shell_env, None))
    async with app.run_test(size=_SIZE) as pilot:
        await pilot.pause()

        _show(app, ("audit", "ask"))
        await pilot.pause()
        app._save_layout_now()
        assert app.workspace.visible_keys() == ("audit", "ask")
        assert app.last_status == ""

        app._request_host_action("stack.status")
        await pilot.pause()

    assert app.return_code == handoff.HANDOFF_EXIT_STATUS
    assert _written(exports)["view"] == "audit"


@pytest.mark.asyncio
async def test_handoff_saves_the_layout_before_exit(
    shell_env, exports, monkeypatch
) -> None:
    store = _WatchedStore(delay=0.1)
    app = _make_shell(_env_with_store(shell_env, store))
    async with app.run_test(size=_SIZE) as pilot:
        await pilot.pause()
        stored_when_exiting: list[list[dict[str, Any]]] = []
        real_exit = app.exit

        def exit_spy(*args: Any, **kwargs: Any) -> None:
            stored_when_exiting.append([record for _t, record in store.layout_writes])
            real_exit(*args, **kwargs)

        monkeypatch.setattr(app, "exit", exit_spy)

        # No pause: the change has not been handled yet, so only the handoff save can
        # have put this layout in the store.
        _show(app, ("audit", "ask"))
        shown = app.workspace.snapshot()
        app._request_host_action("stack.status")
        await pilot.pause()

    assert stored_when_exiting == [[layout_to_record(shown)]]
    assert _layouts(store.inner).load_last() == shown
    assert app.return_code == handoff.HANDOFF_EXIT_STATUS == 75
    assert _written(exports)["view"] == "audit"


@pytest.mark.asyncio
async def test_the_handoff_save_gives_up_on_a_stalled_store(
    shell_env, monkeypatch
) -> None:
    release = threading.Event()
    store = _WatchedStore(hold_writes=release)
    monkeypatch.setattr("fund.tui._mixins.workspace._LAYOUT_FLUSH_SECONDS", 0.2)
    app = _make_shell(_env_with_store(shell_env, store))
    async with app.run_test(size=_SIZE) as pilot:
        try:
            await pilot.pause()
            _show(app, ("audit", "ask"))
            await pilot.pause()

            started = time.monotonic()
            app._save_layout_now()
            waited = time.monotonic() - started
        finally:
            release.set()
        await _flush_layout_io(app)

    assert 0.15 <= waited < 2.0


@pytest.mark.asyncio
async def test_a_normal_quit_stores_the_last_layout_before_the_app_exits(
    shell_env, monkeypatch
) -> None:
    store = _WatchedStore(delay=0.5)
    app = _make_shell(_env_with_store(shell_env, store))
    async with app.run_test(size=_SIZE) as pilot:
        await pilot.pause()
        stored_after_exit_call: list[list[dict[str, Any]]] = []
        real_exit = app.exit

        def exit_spy(*args: Any, **kwargs: Any) -> None:
            real_exit(*args, **kwargs)
            written = [record for _thread, record in store.layout_writes]
            stored_after_exit_call.append(written)

        monkeypatch.setattr(app, "exit", exit_spy)

        _show(app, ("audit", "ask"))
        await pilot.pause()
        shown = app.workspace.snapshot()
        # The write of this change is still in flight: the process must not go on to
        # close the store's pool before it has landed.
        await pilot.press("q")

    # One write: the quit waits for the queued save instead of writing it again.
    assert stored_after_exit_call == [[layout_to_record(shown)]]
    assert _layouts(store.inner).load_last() == shown


@pytest.mark.asyncio
async def test_a_stalled_store_does_not_hold_the_quit_beyond_the_bound(
    shell_env, monkeypatch
) -> None:
    release = threading.Event()
    store = _WatchedStore(hold_writes=release)
    monkeypatch.setattr(
        "fund.tui._mixins.workspace._LAYOUT_FLUSH_SECONDS", _SHORT_FLUSH_BOUND
    )
    app = _make_shell(_env_with_store(shell_env, store))
    async with app.run_test(size=_SIZE) as pilot:
        try:
            await pilot.pause()
            _show(app, ("audit", "ask"))
            await pilot.pause()

            with _timing_the_flush(app) as spent:
                await pilot.press("q")
                await _until(pilot, lambda: bool(spent))
        finally:
            release.set()

    waited = max(spent)
    assert _SHORT_FLUSH_BOUND * 0.75 <= waited < _SHORT_FLUSH_BOUND + 0.5
    assert app.return_code == 0


@pytest.mark.asyncio
async def test_a_handoff_waits_for_a_stalled_store_only_once(
    shell_env, exports, monkeypatch
) -> None:
    release = threading.Event()
    store = _WatchedStore(hold_writes=release)
    monkeypatch.setattr(
        "fund.tui._mixins.workspace._LAYOUT_FLUSH_SECONDS", _SHORT_FLUSH_BOUND
    )
    app = _make_shell(_env_with_store(shell_env, store))
    async with app.run_test(size=_SIZE) as pilot:
        try:
            await pilot.pause()
            _show(app, ("audit", "ask"))
            await pilot.pause()

            started = time.monotonic()
            app._request_host_action("stack.status")
            waited = time.monotonic() - started
        finally:
            release.set()
        await pilot.pause()

    # The exit the handoff ends in would wait a second time if it did not know that
    # the layout was already given its turn.
    assert _SHORT_FLUSH_BOUND * 0.75 <= waited < _SHORT_FLUSH_BOUND * 1.6
    assert app.return_code == handoff.HANDOFF_EXIT_STATUS


@pytest.mark.asyncio
@pytest.mark.parametrize(("opened", "named"), [("audit", "audit"), (None, "posture")])
async def test_handoff_names_a_legacy_view_when_the_active_panel_is_not_one(
    shell_env, exports, monkeypatch, opened, named
) -> None:
    real_build_views = build_views

    def views_with_a_stub():
        stub = ShellView("watchlist", "Watchlist", id="view-watchlist")
        return [*real_build_views(), stub]

    monkeypatch.setattr("fund.tui.app.build_views", views_with_a_stub)
    app = _make_shell(shell_env)
    async with app.run_test(size=_SIZE) as pilot:
        await pilot.pause()
        if opened is not None:
            await open_view(app, opened, pilot)
        app.workspace.show("watchlist")
        await pilot.pause()
        assert app.workspace.active_key == "watchlist"

        app._request_host_action("stack.status")
        await pilot.pause()

    assert _written(exports)["view"] == named
    assert app.return_code == handoff.HANDOFF_EXIT_STATUS


# --- leaving while the layout thread is still busy -----------------------------

# How long a held store call lasts once the exit is waiting for it. The exit must end
# with the call, not when the flush bound runs out.
_HELD_FOR = 0.3
_CHOSEN_KEYS = ("decisions", "performance")


@contextmanager
def _released_soon(event: threading.Event) -> Iterator[None]:
    """Open ``event`` from another thread a moment after entry, whatever happens."""
    timer = threading.Timer(_HELD_FOR, event.set)
    timer.start()
    try:
        yield
    finally:
        timer.cancel()
        event.set()


async def _quit(app: ShellApp, pilot: Pilot) -> None:
    await pilot.press("q")


async def _hand_off(app: ShellApp, pilot: Pilot) -> None:
    app._request_host_action("stack.status")
    await pilot.pause()


@contextmanager
def _timing_the_flush(app: ShellApp) -> Iterator[list[float]]:
    """Record how long each layout flush of ``app`` takes before it leaves.

    The flush is timed rather than the key press around it: the pilot's own idle waits
    would count against the bound on a loaded runner.
    """
    spent: list[float] = []
    flush = app._save_layout_now

    def timed_flush() -> None:
        started = time.monotonic()
        try:
            flush()
        finally:
            spent.append(time.monotonic() - started)

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(app, "_save_layout_now", timed_flush)
        yield spent


async def _seconds_leaving(
    app: ShellApp,
    pilot: Pilot,
    leave: Callable[[ShellApp, Pilot], Awaitable[None]],
    release: threading.Event,
) -> float:
    """How long the flush takes when ``release`` opens soon after ``leave`` starts."""
    with _released_soon(release), _timing_the_flush(app) as spent:
        await leave(app, pilot)
        await _until(pilot, lambda: bool(spent))
    return max(spent)


def _stored_when_exit_returns(
    monkeypatch: pytest.MonkeyPatch, app: ShellApp, store: _WatchedStore
) -> list[LayoutSpec | None]:
    """Record the last layout the store holds each time ``app.exit`` returns."""
    held: list[LayoutSpec | None] = []
    real_exit = app.exit

    def exit_spy(*args: Any, **kwargs: Any) -> None:
        real_exit(*args, **kwargs)
        held.append(_layouts(store.inner).load_last())

    monkeypatch.setattr(app, "exit", exit_spy)
    return held


@pytest.mark.asyncio
@pytest.mark.parametrize("leave", [_quit, _hand_off], ids=["quit", "handoff"])
async def test_leaving_while_the_saved_layout_is_read_stores_the_layout_chosen(
    shell_env, exports, monkeypatch, leave
) -> None:
    release = threading.Event()
    store = _WatchedStore(hold_reads=release)
    _layouts(store.inner).save_last(_SAVED_LAYOUT)
    app = _make_shell(_env_with_store(shell_env, store))
    async with app.run_test(size=_SIZE) as pilot:
        try:
            await pilot.pause()
            _show(app, _CHOSEN_KEYS)
            await pilot.pause()
            chosen = app.workspace.snapshot()
            stored = _stored_when_exit_returns(monkeypatch, app, store)

            waited = await _seconds_leaving(app, pilot, leave, release)
        finally:
            release.set()

    # The read that came back later did not replace what the user chose, and the
    # layout thread was never waiting for the loop that was waiting for it.
    assert stored == [chosen]
    assert [record for _thread, record in store.layout_writes] == [
        layout_to_record(chosen)
    ]
    assert waited < _LAYOUT_FLUSH_SECONDS / 2


@pytest.mark.asyncio
async def test_a_quit_during_a_named_layout_save_stores_the_last_layout(
    shell_env, monkeypatch
) -> None:
    release = threading.Event()
    store = _WatchedStore(hold_named_writes=release)
    app = _make_shell(_env_with_store(shell_env, store))
    async with app.run_test(size=_SIZE) as pilot:
        try:
            await pilot.pause()
            app.query_one(MenuBar).post_message(MenuBar.SaveLayoutRequested())
            await _until(pilot, lambda: isinstance(app.screen, NameLayoutScreen))
            app.screen.query_one("#layout-name", Input).value = "mine"
            await pilot.press("enter")
            await pilot.pause()
            # The named write is held on the layout thread; this one queues behind it.
            _show(app, _CHOSEN_KEYS)
            await pilot.pause()
            chosen = app.workspace.snapshot()
            stored = _stored_when_exit_returns(monkeypatch, app, store)

            waited = await _seconds_leaving(app, pilot, _quit, release)
        finally:
            release.set()

    assert stored == [chosen]
    assert _layouts(store.inner).names() == ["mine"]
    assert waited < _LAYOUT_FLUSH_SECONDS / 2


@pytest.mark.asyncio
async def test_a_quit_back_on_the_default_still_waits_for_the_queued_writes(
    shell_env, monkeypatch
) -> None:
    release = threading.Event()
    store = _WatchedStore(hold_reads=release)
    _layouts(store.inner).save_last(_SAVED_LAYOUT)
    app = _make_shell(_env_with_store(shell_env, store))
    async with app.run_test(size=_SIZE) as pilot:
        try:
            await pilot.pause()
            default = app.workspace.snapshot()
            _show(app, _CHOSEN_KEYS)
            await pilot.pause()
            app.workspace.apply(default)
            await pilot.pause()
            assert app.workspace.snapshot() == default
            stored = _stored_when_exit_returns(monkeypatch, app, store)

            waited = await _seconds_leaving(app, pilot, _quit, release)
        finally:
            release.set()

    # Both changes were queued behind the read; equal to the default on screen, the
    # last of them is the one the store must hold when the app goes.
    assert stored == [default]
    assert [record["slots"] for _thread, record in store.layout_writes] == [
        list(_CHOSEN_KEYS),
        list(default.slots),
    ]
    assert waited < _LAYOUT_FLUSH_SECONDS / 2


@pytest.mark.asyncio
@pytest.mark.parametrize("loop_refuses", [False, True], ids=["app-gone", "loop-closed"])
async def test_a_delivery_after_the_app_is_gone_does_not_raise(
    shell_env, monkeypatch, loop_refuses
) -> None:
    app = _make_shell(shell_env)
    delivered: list[str] = []
    async with app.run_test(size=_SIZE) as pilot:
        await pilot.pause()

    def refuse(message: object) -> bool:
        raise RuntimeError("Event loop is closed")

    if loop_refuses:
        monkeypatch.setattr(app, "post_message", refuse)

    await asyncio.to_thread(app._deliver_to_loop, delivered.append, "late")

    assert delivered == []
