"""The cockpit hosts its ten views in a workspace that shows one panel at a time.

These are the parity checks for the swap from a content switcher: the shell opens on
its initial view, a sidebar pick shows a view and moves focus into it, every view stays
mounted under its ``view-<key>`` id, and the key the host handoff records follows the
view on screen. The shell runs under Textual's headless pilot over an empty SQLite
database.
"""

from __future__ import annotations

from contextlib import contextmanager
from types import SimpleNamespace

import pytest
from _fund_fakes import threaded_sqlite_engine
from langgraph.checkpoint.memory import MemorySaver
from langgraph.store.memory import InMemoryStore
from sqlalchemy.orm import sessionmaker
from textual.widgets import ContentSwitcher, ListView

from fund.tui.app import ShellApp
from fund.tui.views import VIEW_SPECS, ShellView
from fund.tui.workspace.workspace import Workspace

_SIZE = (120, 40)
_VIEW_KEYS = tuple(key for key, _title in VIEW_SPECS)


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
