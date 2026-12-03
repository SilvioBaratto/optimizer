"""``fund.tui``: the ShellApp oversight cockpit under Textual's headless Pilot.

Exercises the unified ``apply_action`` path, the notification bus, and the full
onboarding→profile→run→approve cycle against the network-free stack — an isolated
in-memory SQLite engine + ``MemorySaver`` + ``InMemoryStore`` + a scripted model —
so zero live LLM/network/PG is required.

Covered views: Posture / Decisions / Mandate / Audit / Deliberation.  ``import
fund.tui.app`` is checked (in a stripped subprocess env) to need no
``OLLAMA_API_KEY``/``DATABASE_URL`` and to drag in neither ``deepagents`` nor
``langgraph``.
"""

from __future__ import annotations

import asyncio
import dataclasses
import logging
import os
import subprocess
import sys
import threading
import time
import uuid
from contextlib import contextmanager, suppress
from datetime import UTC, date, datetime, timedelta
from decimal import Decimal
from types import SimpleNamespace
from typing import Any

import pytest
from _fund_fakes import (
    ASOF,
    MEAN_RISK,
    PORTFOLIO_ID,
    UNIVERSE,
    NoToolsChatModel,
    ScriptedFundModel,
    audit_candidate_set,
    expected_weights,
    make_constraint_set,
    make_mandate,
    seed_panel,
    threaded_sqlite_engine,
)
from langgraph.checkpoint.memory import MemorySaver
from langgraph.store.memory import InMemoryStore
from portopt_db.models import Exchange, HumanAuditLog, PaperOrder
from sqlalchemy import select
from sqlalchemy.orm import sessionmaker
from textual.coordinate import Coordinate
from textual.css.query import NoMatches
from textual.widgets import (
    Button,
    Checkbox,
    ContentSwitcher,
    DataTable,
    Input,
    Label,
    ListItem,
    ListView,
    Select,
    SelectionList,
    Static,
)
from textual.worker import WorkerState

from fund import observe
from fund.agents.graph import run_fund
from fund.audit import (
    AgentRunRepository,
    HumanAuditLogRepository,
    MandateRepository,
    MifidProfileRepository,
    put_constraint_set,
)
from fund.config import settings
from fund.schemas.candidates import CANDIDATE_IDS
from fund.tui import app as tui_app
from fund.tui import views as tui_views
from fund.tui.app import (
    ConfirmScreen,
    HelpScreen,
    OrderEditScreen,
    RationaleConfirmScreen,
    ScopePickScreen,
    ShellApp,
)
from fund.tui.ask import ResolvedAction
from fund.tui.barge_in import BargeInResult, BargeInScreen
from fund.tui.questionnaire import OnboardingSubmission, QuestionnaireScreen
from fund.tui.stream import StepStatus, StreamEvent
from fund.tui.views import (
    AskView,
    AuditView,
    DailyBriefView,
    DecisionsView,
    DeliberationView,
    MandateView,
    PerformanceView,
    PostureView,
    ShellView,
)

_SIZE = (120, 40)  # roomy enough that the Approve/Reject buttons are clickable


class _FakePool:
    """Stand-in for the psycopg pool; records ``main`` releasing it."""

    def __init__(self) -> None:
        self.closed = 0

    def close(self) -> None:
        self.closed += 1


@pytest.fixture
def tui_env(tmp_path):
    """An isolated SQLite engine + in-memory LangGraph handles with a paused run."""
    engine = threaded_sqlite_engine(tmp_path / "tui.db")
    session_local = sessionmaker(bind=engine, autoflush=False, expire_on_commit=False)
    saver = MemorySaver()
    store = InMemoryStore()

    @contextmanager
    def get_session():
        session = session_local()
        try:
            yield session
        finally:
            session.close()

    with get_session() as session:
        seed_panel(session)
        session.commit()
    put_constraint_set(
        store, make_constraint_set(), store_key=settings.constraint_set_store_key
    )
    with get_session() as session:
        expected = expected_weights(session)
    with get_session() as session:
        run = run_fund(
            ScriptedFundModel(universe=UNIVERSE, weights=expected),
            make_mandate(),
            portfolio_id=PORTFOLIO_ID,
            asof=ASOF,
            session=session,
            checkpointer=saver,
            store=store,
        )
        session.commit()
        run_id = run.run_id

    pool = _FakePool()
    yield SimpleNamespace(
        get_session=get_session,
        persistence=SimpleNamespace(saver=saver, store=store, pool=pool),
        model_factory=lambda: ScriptedFundModel(universe=UNIVERSE, weights=expected),
        run_id=run_id,
        expected=expected,
        saver=saver,
        store=store,
        pool=pool,
    )
    engine.dispose()


# --- observe.interrupt_for (the gate read the panel renders) -----------------


def test_interrupt_for_returns_action_requests(tui_env) -> None:
    with tui_env.get_session() as session:
        run_row = AgentRunRepository(session).get_run(tui_env.run_id)
        payload = observe.interrupt_for(tui_env.saver, run_row)
    assert payload is not None
    names = [request["name"] for request in payload["action_requests"]]
    assert "place_orders" in names


def test_interrupt_for_none_when_run_has_no_thread() -> None:
    assert observe.interrupt_for(object(), SimpleNamespace(thread_id=None)) is None


def test_interrupt_value_unwraps_bare_and_rejects_non_dict() -> None:
    from fund.observe import _interrupt_value

    assert _interrupt_value([{"action_requests": []}]) == {"action_requests": []}
    assert _interrupt_value("not-a-dict") is None


# --- main() wiring ----------------------------------------------------------


def _patch_main_deps(monkeypatch) -> tuple[_FakePool, list]:
    """Stub out main()'s persistence/model/session and record ShellApp's focus.

    Returns the fake pool (to assert it was closed) and a list the patched
    ``ShellApp.run`` appends the shell's ``_portfolio_id`` to (to assert wiring).
    """
    import fund.agents.model as model_mod
    import fund.audit as audit_mod
    import fund.database as db_mod

    pool = _FakePool()
    persistence = SimpleNamespace(saver=MemorySaver(), store=InMemoryStore(), pool=pool)
    focused: list = []

    def _record_focus(self) -> None:
        focused.append(self._portfolio_id)

    monkeypatch.setattr(audit_mod, "setup_langgraph", lambda *a, **k: persistence)
    monkeypatch.setattr(model_mod, "build_primary", lambda *a, **k: object())
    monkeypatch.setattr(db_mod, "get_session", lambda: None)
    monkeypatch.setattr(ShellApp, "run", _record_focus)
    return pool, focused


def test_main_wires_app_and_always_closes_pool(monkeypatch) -> None:
    pool, focused = _patch_main_deps(monkeypatch)
    monkeypatch.setattr(sys, "argv", ["fund-tui", str(PORTFOLIO_ID)])

    with suppress(SystemExit):  # Typer/Click exits 0 after the command returns
        tui_app.main()

    assert pool.closed == 1
    assert focused == [PORTFOLIO_ID]  # the id arg focused the shell on that portfolio


def test_main_no_arg_opens_fund_wide_shell(monkeypatch) -> None:
    pool, focused = _patch_main_deps(monkeypatch)
    monkeypatch.setattr(sys, "argv", ["fund-tui"])  # no portfolio id

    with suppress(SystemExit):
        tui_app.main()

    assert pool.closed == 1
    assert focused == [None]  # fund-wide landing (Posture)


def test_main_rejects_a_non_uuid_argument_with_a_usage_error(
    monkeypatch, capsys
) -> None:
    """`optimizer status` reached `fund-tui status` and died in `uuid.UUID` with a
    traceback. The argument is a typed typer parameter, so the command stops at the
    parser with a one-line usage error before persistence or the shell is built."""
    pool, focused = _patch_main_deps(monkeypatch)
    monkeypatch.setattr(sys, "argv", ["fund-tui", "status"])

    with pytest.raises(SystemExit) as excinfo:
        tui_app.main()

    assert excinfo.value.code == 2
    assert "UUID" in capsys.readouterr().err
    assert pool.closed == 0
    assert focused == []


# --- import hygiene: light + keyless -----------------------------------------


def test_import_app_is_light_and_needs_no_keys() -> None:
    env = {
        key: value
        for key, value in os.environ.items()
        if key not in ("OLLAMA_API_KEY", "DATABASE_URL")
    }
    code = (
        "import sys, fund.tui.app; "
        "assert 'deepagents' not in sys.modules, 'deepagents leaked at import'; "
        "assert 'langgraph' not in sys.modules, 'langgraph leaked at import'; "
        # The Performance/Ask views read through fund.observe, which lazy-imports the
        # optimizer/skfolio tracker inside its body — so a bare import must drag in
        # neither (they are allowed in fund, but keep fund.tui light).
        "assert 'optimizer' not in sys.modules, 'optimizer leaked at import'; "
        "assert 'skfolio' not in sys.modules, 'skfolio leaked at import'; "
        "print('ok')"
    )
    result = subprocess.run(  # noqa: S603 — fixed argv, our own interpreter
        [sys.executable, "-c", code],
        env=env,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr
    assert "ok" in result.stdout


def test_thread_workers_take_their_view_as_a_param() -> None:
    """Thread workers must receive their view, never query the DOM on the worker thread.

    The Ask/stream/readout workers run on ``@work(thread=True)`` and touch their view
    only through ``call_from_thread``. The view itself is resolved by the caller on the
    event loop and passed in — a refactor that moved the ``query_one`` resolution back
    inside a worker body would reintroduce a DOM-off-the-event-loop race, so this guards
    the contract at the signature level (``inspect.signature`` sees through ``@work``).
    """
    import inspect

    for name in ("_ask_worker", "_stream_worker", "_recompute_readout_worker"):
        params = inspect.signature(getattr(tui_app.ShellApp, name)).parameters
        assert "view" in params, name


# --- ShellApp: the multi-view shell (T3) ------------------------------------

_VIEW_KEYS = (
    "posture",
    "deliberation",
    "decisions",
    "mandate",
    "audit",
    "performance",
    "ask",
    "brief",
    "data",
    "stack",
)


@pytest.fixture
def shell_env(tmp_path):
    """An empty isolated SQLite + in-memory LangGraph handles for the shell.

    Lighter than ``tui_env`` (no seeded paused run): the shell's Phase-0 slices
    only need a mountable frame and, for the picker, a session to read ids from.
    """
    engine = threaded_sqlite_engine(tmp_path / "shell.db")
    session_local = sessionmaker(bind=engine, autoflush=False, expire_on_commit=False)

    @contextmanager
    def get_session():
        session = session_local()
        try:
            yield session
        finally:
            session.close()

    pool = _FakePool()
    yield SimpleNamespace(
        get_session=get_session,
        persistence=SimpleNamespace(
            saver=MemorySaver(), store=InMemoryStore(), pool=pool
        ),
        model_factory=lambda: None,
        pool=pool,
    )
    engine.dispose()


@pytest.mark.parametrize("env_name", ["tui_env", "shell_env", "onboard_env"])
def test_env_sessions_do_not_share_a_transaction(request, env_name) -> None:
    """The shell polls on one thread while a worker writes on another: one session
    closing must not roll back another's flushed, not yet committed write."""
    env = request.getfixturevalue(env_name)

    def poll() -> None:
        with env.get_session() as poller:
            poller.execute(select(1))

    with env.get_session() as writer:
        writer.add(Exchange(name="EX-isolation"))
        writer.flush()
        poller_thread = threading.Thread(target=poll)
        poller_thread.start()
        poller_thread.join()
        writer.commit()

    with env.get_session() as reader:
        written = reader.scalars(
            select(Exchange).where(Exchange.name == "EX-isolation")
        ).one_or_none()

    assert written is not None


# A config that gates nothing by itself, so the Mandate's own gate set is the only
# thing deciding whether ``place_orders`` pauses (the editable-checkbox branch).
_NO_BASELINE_GATES = dataclasses.replace(settings, interrupt_on=())


def _make_shell(
    env,
    *,
    portfolio_id=None,
    poll_interval: float = 30.0,
    model_factory=None,
    fallback_factory=None,
    config=settings,
) -> ShellApp:
    """Build the shell wired onto ``env`` (a big poll interval keeps ticks away)."""
    extra = {} if fallback_factory is None else {"fallback_factory": fallback_factory}
    return ShellApp(
        portfolio_id,
        session_factory=env.get_session,
        persistence=env.persistence,
        model_factory=model_factory or env.model_factory,
        config=config,
        poll_interval=poll_interval,
        **extra,
    )


@pytest.mark.asyncio
async def test_shell_mounts_frame_and_posture_view(shell_env) -> None:
    # Fund-wide landing (portfolio_id=None): the shell must still mount its frame.
    app = _make_shell(shell_env)
    async with app.run_test(size=_SIZE) as pilot:
        await pilot.pause()
        # Sidebar lists every view; the ContentSwitcher opens on Posture.
        assert len(app.query(ListItem)) == len(_VIEW_KEYS)
        content = app.query_one("#content", ContentSwitcher)
        assert content.current == "view-posture"
        posture = app.query_one("#view-posture", ShellView)
        assert posture.view_title == "Posture"
        # The synchronous per-view refresh entry point drives the active view.
        app._refresh()
        assert posture.render_count >= 1


@pytest.mark.asyncio
async def test_poll_tick_after_teardown_is_a_noop(shell_env) -> None:
    """A timer tick racing the shutdown finds the DOM gone and must not raise.

    The headless harness re-raises an app-level exception on exit, so an unguarded
    tick made every fast-polling test flaky on a loaded machine.
    """
    app = _make_shell(shell_env)
    async with app.run_test(size=_SIZE) as pilot:
        await pilot.pause()
    app._poll()


@pytest.mark.asyncio
async def test_poll_tick_on_a_live_app_does_not_hide_a_missing_widget(
    shell_env, monkeypatch
) -> None:
    """Only the shutdown race is silent: a ``NoMatches`` from a view's repaint while
    the app is running is a real bug and must surface rather than leave the view
    stale on every tick."""
    app = _make_shell(shell_env)
    async with app.run_test(size=_SIZE) as pilot:
        await pilot.pause()
        # Audit repaints in place on the tick; Posture reads on a worker instead.
        app.query_one(ContentSwitcher).current = "view-audit"
        await pilot.pause()
        audit = app.query_one("#view-audit", ShellView)

        def renamed_widget() -> None:
            raise NoMatches("#renamed-widget")

        monkeypatch.setattr(audit, "refresh_view", renamed_widget)
        with pytest.raises(NoMatches):
            app._poll()


def test_shell_accepts_optional_portfolio_id() -> None:
    # The fund-wide landing seam: __init__ must accept portfolio_id=None without a
    # session (`optimizer` opens the shell before any portfolio is focused).
    shell = ShellApp(
        None,
        session_factory=lambda: None,
        persistence=SimpleNamespace(saver=None, store=None),
        model_factory=lambda: None,
    )
    assert shell._portfolio_id is None


@pytest.mark.asyncio
async def test_shell_view_context_seam_reads_collaborators(shell_env) -> None:
    # The view-context seam (T2): a ShellView reads the App's injected collaborators
    # through the narrowed `shell` accessor and opens a short read session.
    app = _make_shell(shell_env)
    async with app.run_test(size=_SIZE) as pilot:
        await pilot.pause()
        view = app.query_one("#view-posture", ShellView)
        assert view.shell is app
        assert view.shell._persistence is app._persistence
        assert view.shell._portfolio_id == app._portfolio_id
        with view.read_session() as session:
            # Empty fund → []; proves the seam opened a usable read session.
            assert observe.list_portfolios(session) == []


@pytest.mark.asyncio
async def test_shell_sidebar_navigates_all_views(shell_env) -> None:
    app = _make_shell(shell_env)
    async with app.run_test(size=_SIZE) as pilot:
        await pilot.pause()
        sidebar = app.query_one("#sidebar", ListView)
        content = app.query_one("#content", ContentSwitcher)
        # Selecting each sidebar entry switches the content pane to that view and
        # repaints it (render_count proves the per-view refresh ran). Re-focus the
        # sidebar each step: a focusable view (Ask / Daily brief) grabs focus on
        # selection, so navigation must return focus to the rail before the next pick.
        for i, key in enumerate(_VIEW_KEYS):
            sidebar.focus()
            sidebar.index = i
            await pilot.pause()
            await pilot.press("enter")
            await pilot.pause()
            assert content.current == f"view-{key}", f"nav to {key} did not switch"
            assert app.query_one(f"#view-{key}", ShellView).render_count >= 1


async def _pick_from_sidebar(app, pilot, key: str) -> ShellView:
    """Open ``key`` the way the adviser does: highlight it in the rail, press Enter."""
    sidebar = app.query_one("#sidebar", ListView)
    sidebar.focus()
    sidebar.index = _VIEW_KEYS.index(key)
    await pilot.pause()
    await pilot.press("enter")
    await pilot.pause()
    return app.query_one(f"#view-{key}", ShellView)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "key", ["posture", "deliberation", "decisions", "mandate", "audit", "performance"]
)
async def test_sidebar_pick_moves_focus_into_the_view(shell_env, key) -> None:
    # View-scoped keys (e/s on Decisions, d on Posture, x on Deliberation/Mandate)
    # only fire while focus sits inside the view, and the views' hints advertise
    # arrow selection - so a pick must not leave focus parked on the rail.
    app = _make_shell(shell_env)
    async with app.run_test(size=_SIZE) as pilot:
        await pilot.pause()
        view = await _pick_from_sidebar(app, pilot, key)
        focused = app.focused
        assert focused is not None
        assert focused is not app.query_one("#sidebar", ListView)
        assert view in focused.ancestors_with_self


@pytest.mark.asyncio
async def test_launch_focus_is_inside_the_landing_view(shell_env) -> None:
    # Textual's auto-focus parks on the first focusable widget - the header portfolio
    # picker - which left the landing view's hinted keys and arrows dead until a Tab.
    app = _make_shell(shell_env)
    async with app.run_test(size=_SIZE) as pilot:
        await pilot.pause()
        focused = app.focused
        assert focused is not None
        assert focused is not app.query_one("#hdr-portfolio", Select)
        assert app.query_one("#view-posture", ShellView) in focused.ancestors_with_self


@pytest.mark.asyncio
async def test_posture_brief_key_works_straight_after_launch(
    shell_env, monkeypatch
) -> None:
    monkeypatch.setattr(observe, "daily_brief", lambda *a, **k: _full_brief(_PID_A))
    app = _make_shell(shell_env, portfolio_id=_PID_A)
    async with app.run_test(size=_SIZE) as pilot:
        await pilot.pause()
        await pilot.press("d")
        await pilot.pause()
        assert app.query_one(ContentSwitcher).current == "view-brief"


@pytest.mark.asyncio
async def test_roster_arrow_selection_works_straight_after_launch(shell_env) -> None:
    with shell_env.get_session() as session:
        _seed_run(session, _PID_A, seed=1)
        _seed_run(session, _PID_B, seed=1)
        session.commit()
    app = _make_shell(shell_env)
    async with app.run_test(size=_SIZE) as pilot:
        await pilot.pause()
        roster = app.query_one("#posture-roster", DataTable)
        assert roster.row_count == 2
        await pilot.press("down")
        await pilot.pause()
        assert roster.cursor_row == 1
        picked = _cursor_key(roster)
        await pilot.press("enter")
        await pilot.pause()
        assert app._portfolio_id == uuid.UUID(str(picked))


def test_help_text_says_how_to_return_focus_to_the_sidebar() -> None:
    # A sidebar pick moves focus into the view, so the keymap must name the way back.
    assert "shift+tab" in tui_app._HELP_TEXT


@pytest.mark.criterion("REQ-FUND-050")
@pytest.mark.asyncio
async def test_decisions_edit_key_works_right_after_a_sidebar_pick(tui_env) -> None:
    """Validates fund.tui._mixins.decisions.DecisionsMixin.action_edit_decision."""
    app = _make_shell(tui_env)
    async with app.run_test(size=_SIZE) as pilot:
        await pilot.pause()
        view = await _pick_from_sidebar(app, pilot, "decisions")
        assert isinstance(view, DecisionsView)
        await pilot.press("enter")  # the queue row the pick left highlighted
        await pilot.pause()
        assert view.selected_run_id == tui_env.run_id
        view.select_candidate(MEAN_RISK)
        await pilot.press("e")
        await pilot.pause()
        assert isinstance(app.screen, OrderEditScreen)


# A letter-bearing UUID avoids SQLite's numeric-affinity coercion of all-digit ids.
_PID_A = uuid.UUID("aaaa0001-0000-4000-8000-000000000001")
_PID_B = uuid.UUID("bbbb0002-0000-4000-8000-000000000002")
_BRIEF_RUN_ID = uuid.UUID("dddd0004-0000-4000-8000-000000000004")


@pytest.mark.asyncio
async def test_shell_picker_lists_portfolios_and_selection_refocuses(shell_env) -> None:
    # Two portfolios surface via their runs → observe.list_portfolios returns both.
    with shell_env.get_session() as session:
        repo = AgentRunRepository(session)
        for seed, pid in enumerate((_PID_A, _PID_B), start=1):
            repo.create_run(
                portfolio_id=pid,
                asof=date(2026, 1, 2),
                seed=seed,
                universe=[],
                optimizer_config={},
            )
        session.commit()

    app = _make_shell(shell_env)  # fund-wide landing (no focus yet)
    async with app.run_test(size=_SIZE) as pilot:
        await pilot.pause()
        # The picker lists the real portfolio ids.
        assert set(app._portfolio_ids) == {_PID_A, _PID_B}
        # Picking one re-focuses the shell and reflects that portfolio's run state
        # (a freshly created run is pending → running glyph).
        app.query_one("#hdr-portfolio", Select).value = str(_PID_A)
        await pilot.pause()
        assert app._portfolio_id == _PID_A
        assert "running" in app._runstate


@pytest.mark.asyncio
async def test_shell_focus_on_portfolio_created_after_startup_syncs_the_picker(
    shell_env,
) -> None:
    # The Posture roster re-lists portfolios every tick, so it can offer one the
    # header picker has never seen (created from the CLI while the shell is open).
    def _create_run(pid, seed) -> None:
        with shell_env.get_session() as session:
            AgentRunRepository(session).create_run(
                portfolio_id=pid,
                asof=date(2026, 1, 2),
                seed=seed,
                universe=[],
                optimizer_config={},
            )
            session.commit()

    _create_run(_PID_A, 1)
    app = _make_shell(shell_env, portfolio_id=_PID_A)
    async with app.run_test(size=_SIZE) as pilot:
        await pilot.pause()
        assert app._portfolio_ids == [_PID_A]
        _create_run(_PID_B, 2)
        app.focus_portfolio(_PID_B)
        await pilot.pause()
        select = app.query_one("#hdr-portfolio", Select)
        assert app._portfolio_id == _PID_B
        assert _PID_B in app._portfolio_ids
        assert select.value == str(_PID_B)
        # The picker must still be able to go back to the first portfolio.
        select.value = str(_PID_A)
        await pilot.pause()
        assert app._portfolio_id == _PID_A


@pytest.mark.asyncio
async def test_shell_reseeding_the_picker_does_not_defocus_the_shell(
    shell_env,
) -> None:
    # Re-seeding resets the Select to blank first; that blank echo must not be taken
    # for the adviser picking fund-wide, even for an id no read model lists.
    with shell_env.get_session() as session:
        AgentRunRepository(session).create_run(
            portfolio_id=_PID_A,
            asof=date(2026, 1, 2),
            seed=1,
            universe=[],
            optimizer_config={},
        )
        session.commit()
    app = _make_shell(shell_env, portfolio_id=_PID_A)
    async with app.run_test(size=_SIZE) as pilot:
        await pilot.pause()
        app.focus_portfolio(_PID_B)  # unknown to every reader
        await pilot.pause()
        assert app._portfolio_id == _PID_B


@pytest.mark.asyncio
async def test_shell_focused_launch_preselects_without_spurious_refocus(
    shell_env, monkeypatch
) -> None:
    # Both ids surface in the picker via runs; the launch focuses _PID_A.
    with shell_env.get_session() as session:
        repo = AgentRunRepository(session)
        for seed, pid in enumerate((_PID_A, _PID_B), start=1):
            repo.create_run(
                portfolio_id=pid,
                asof=date(2026, 1, 2),
                seed=seed,
                universe=[],
                optimizer_config={},
            )
        session.commit()

    # Count real (past-the-guard) focus changes: on_mount paints the glyph once; the
    # mount-time Select.Changed echo must NOT paint it a second time. A mount-window
    # flag can't suppress that echo (Textual dispatches it after on_mount returns, by
    # which point the flag is already cleared), so only the value-equality guard does.
    focus_paints = []
    original = ShellApp._refresh_runstate

    def _counting(self) -> None:
        focus_paints.append(self._portfolio_id)
        original(self)

    monkeypatch.setattr(ShellApp, "_refresh_runstate", _counting)

    app = _make_shell(shell_env, portfolio_id=_PID_A)  # launched focused
    async with app.run_test(size=_SIZE) as pilot:
        await pilot.pause()  # drain the mount-time Select.Changed the seeding echoes
        # Focus is preserved end-to-end and pre-selected in the picker.
        assert app._portfolio_id == _PID_A
        assert app.query_one("#hdr-portfolio", Select).value == str(_PID_A)
        # The echo was dropped: exactly one glyph paint (on_mount), no spurious refocus.
        assert focus_paints == [_PID_A]
        # A genuine pick still moves focus, proving the guard only drops no-ops rather
        # than wedging the picker.
        app.query_one("#hdr-portfolio", Select).value = str(_PID_B)
        await pilot.pause()
        assert app._portfolio_id == _PID_B
        assert focus_paints == [_PID_A, _PID_B]


def _seed_two_portfolio_runs(env) -> None:
    with env.get_session() as session:
        repo = AgentRunRepository(session)
        for seed, pid in enumerate((_PID_A, _PID_B), start=1):
            repo.create_run(
                portfolio_id=pid,
                asof=date(2026, 1, 2),
                seed=seed,
                universe=[],
                optimizer_config={},
            )
        session.commit()


@pytest.mark.asyncio
async def test_picker_reseed_keeps_focus_without_a_fund_wide_bounce(
    shell_env, monkeypatch
) -> None:
    # Re-seeding the options resets the Select to NULL; that intermediate NULL must not
    # reach on_select_changed, or the shell repaints fund-wide before snapping back.
    _seed_two_portfolio_runs(shell_env)
    app = _make_shell(shell_env, portfolio_id=_PID_A)
    async with app.run_test(size=_SIZE) as pilot:
        await pilot.pause()
        seen = []
        original = ShellApp._refresh_runstate

        def _spy(self) -> None:
            seen.append(self._portfolio_id)
            original(self)

        monkeypatch.setattr(ShellApp, "_refresh_runstate", _spy)
        app._populate_picker()
        await pilot.pause()
        assert seen == []  # no focus change ever surfaced
        assert app._portfolio_id == _PID_A
        assert app.query_one("#hdr-portfolio", Select).value == str(_PID_A)


@pytest.mark.asyncio
async def test_picker_reseed_read_error_keeps_options_and_focus(
    shell_env, monkeypatch
) -> None:
    # A transient roster read error must not empty the picker nor drop the focus.
    _seed_two_portfolio_runs(shell_env)
    app = _make_shell(shell_env, portfolio_id=_PID_A)
    async with app.run_test(size=_SIZE) as pilot:
        await pilot.pause()
        assert set(app._portfolio_ids) == {_PID_A, _PID_B}

        def _boom(session):
            raise ConnectionError("pool timeout")

        monkeypatch.setattr(observe, "list_portfolios", _boom)
        app._populate_picker()
        await pilot.pause()
        assert app._portfolio_id == _PID_A
        assert app.query_one("#hdr-portfolio", Select).value == str(_PID_A)
        assert set(app._portfolio_ids) == {_PID_A, _PID_B}


@pytest.mark.asyncio
async def test_shell_blank_pick_returns_fund_wide_without_crashing(shell_env) -> None:
    # Picking the blank "⟨fund-wide⟩" row must return to fund-wide (portfolio_id=None),
    # NOT crash. Its value is the NoSelection sentinel Select.NULL; the guard must test
    # Select.NULL, not Select.BLANK (== Widget.BLANK == False, which never matches and
    # would send the blank value down uuid.UUID("Select.NULL") → ValueError).
    with shell_env.get_session() as session:
        AgentRunRepository(session).create_run(
            portfolio_id=_PID_A,
            asof=date(2026, 1, 2),
            seed=1,
            universe=[],
            optimizer_config={},
        )
        session.commit()

    app = _make_shell(shell_env, portfolio_id=_PID_A)  # launched focused
    async with app.run_test(size=_SIZE) as pilot:
        await pilot.pause()
        assert app._portfolio_id == _PID_A
        # Pick the blank row (its value is the NoSelection sentinel).
        app.query_one("#hdr-portfolio", Select).value = Select.NULL
        await pilot.pause()
        assert app._portfolio_id is None  # fund-wide again, no ValueError
        assert "idle" in app._runstate  # fund-wide reads as idle


def _screen_lines(app: ShellApp) -> list[str]:
    """The text the compositor actually paints, one string per terminal row."""
    return [strip.text for strip in app.screen._compositor.render_strips()]


@pytest.mark.asyncio
@pytest.mark.parametrize("size", [(120, 30), (80, 24)])
async def test_status_message_is_painted_above_the_footer(shell_env, size) -> None:
    app = _make_shell(shell_env)
    async with app.run_test(size=size) as pilot:
        await pilot.pause()
        app._set_status("ACTION FAILED: boom")
        await pilot.pause()
        rows = _screen_lines(app)
        assert any("ACTION FAILED: boom" in row for row in rows)
        status_row = next(i for i, row in enumerate(rows) if "ACTION FAILED" in row)
        footer = app.query_one("Footer")
        assert status_row < footer.region.y  # never painted under the key hints


@pytest.mark.asyncio
@pytest.mark.parametrize("size", [(120, 30), (80, 24)])
async def test_header_portfolio_picker_label_is_painted(shell_env, size) -> None:
    app = _make_shell(shell_env)
    async with app.run_test(size=size) as pilot:
        await pilot.pause()
        picker = app.query_one("#hdr-portfolio", Select)
        header = app.query_one("#shell-header")
        assert picker.region.height == header.region.height == 1
        # The prompt must sit on the header row itself, not on a row the body covers.
        assert "fund-wide" in _screen_lines(app)[header.region.y]
        # The run-state glyphs share that row and must not be pushed off it.
        assert "ARMED" in _screen_lines(app)[header.region.y]


def _seed_portfolio_run(env, pid, *, seed: int = 1) -> None:
    with env.get_session() as session:
        AgentRunRepository(session).create_run(
            portfolio_id=pid,
            asof=date(2026, 1, 2),
            seed=seed,
            universe=[],
            optimizer_config={},
        )
        session.commit()


@pytest.mark.asyncio
async def test_focusing_a_portfolio_created_after_launch_updates_the_header_picker(
    shell_env,
) -> None:
    _seed_portfolio_run(shell_env, _PID_A)
    app = _make_shell(shell_env, portfolio_id=_PID_A)
    async with app.run_test(size=_SIZE) as pilot:
        await pilot.pause()
        picker = app.query_one("#hdr-portfolio", Select)
        assert picker.value == str(_PID_A)

        _seed_portfolio_run(shell_env, _PID_B, seed=2)  # created elsewhere (CLI)
        app.focus_portfolio(_PID_B)
        await pilot.pause()

        assert app._portfolio_id == _PID_B
        assert picker.value == str(_PID_B)  # header names the portfolio actions target
        assert _PID_B in app._portfolio_ids
        # The picker still works as a way back: picking A really moves the focus.
        picker.value = str(_PID_A)
        await pilot.pause()
        assert app._portfolio_id == _PID_A


@pytest.mark.asyncio
async def test_poll_tick_adds_a_new_portfolio_to_the_picker_without_refocusing(
    shell_env, monkeypatch
) -> None:
    _seed_portfolio_run(shell_env, _PID_A)
    app = _make_shell(shell_env, portfolio_id=_PID_A)
    async with app.run_test(size=_SIZE) as pilot:
        await pilot.pause()
        picker = app.query_one("#hdr-portfolio", Select)
        assert app._portfolio_ids == [_PID_A]

        paints: list[object] = []
        original = ShellApp._refresh_runstate

        def _counting(self) -> None:
            paints.append(self._portfolio_id)
            original(self)

        monkeypatch.setattr(ShellApp, "_refresh_runstate", _counting)

        _seed_portfolio_run(shell_env, _PID_B, seed=2)
        app._poll()
        await pilot.pause()

        assert set(app._portfolio_ids) == {_PID_A, _PID_B}
        # Re-seeding the options must not echo a focus change through the picker:
        # one paint (the poll's own), still focused on A and still showing A.
        assert app._portfolio_id == _PID_A
        assert picker.value == str(_PID_A)
        assert paints == [_PID_A]

        # An unchanged roster leaves the options (and an open dropdown) alone.
        before = list(app._portfolio_ids)
        app._poll()
        await pilot.pause()
        assert app._portfolio_ids == before


@pytest.mark.asyncio
async def test_picker_recovers_when_the_mount_time_read_failed(
    shell_env, monkeypatch
) -> None:
    _seed_portfolio_run(shell_env, _PID_A)

    def _boom(*_a, **_k):
        raise RuntimeError("db not ready")

    monkeypatch.setattr(observe, "list_portfolios", _boom)
    app = _make_shell(shell_env)
    async with app.run_test(size=_SIZE) as pilot:
        await pilot.pause()
        assert app._portfolio_ids == []

        monkeypatch.undo()
        app._poll()
        await pilot.pause()
        assert app._portfolio_ids == [_PID_A]


@pytest.mark.asyncio
async def test_picker_keeps_its_options_when_a_poll_time_read_fails(
    shell_env, monkeypatch
) -> None:
    _seed_portfolio_run(shell_env, _PID_A)
    _seed_portfolio_run(shell_env, _PID_B, seed=2)
    app = _make_shell(shell_env, portfolio_id=_PID_A)
    async with app.run_test(size=_SIZE) as pilot:
        await pilot.pause()
        picker = app.query_one("#hdr-portfolio", Select)
        assert set(app._portfolio_ids) == {_PID_A, _PID_B}

        def _boom(*_a, **_k):
            raise RuntimeError("db hiccup")

        monkeypatch.setattr(observe, "list_portfolios", _boom)
        app._poll()
        await pilot.pause()

        # A transient read error is not "the fund has no portfolios": B must stay
        # pickable instead of vanishing until the next good tick.
        assert set(app._portfolio_ids) == {_PID_A, _PID_B}
        assert picker.value == str(_PID_A)


@pytest.mark.asyncio
async def test_launch_on_an_unlisted_portfolio_still_shows_it_in_the_picker(
    shell_env,
) -> None:
    _seed_portfolio_run(shell_env, _PID_A)
    app = _make_shell(shell_env, portfolio_id=_PID_B)  # B has no rows yet
    async with app.run_test(size=_SIZE) as pilot:
        await pilot.pause()
        assert app.query_one("#hdr-portfolio", Select).value == str(_PID_B)
        assert app._portfolio_id == _PID_B


@pytest.mark.asyncio
async def test_shell_collapses_sidebar_to_rail_when_narrow(shell_env) -> None:
    app = _make_shell(shell_env)
    async with app.run_test(size=(60, 40)) as pilot:  # below the rail threshold
        await pilot.pause()
        assert app._narrow is True
        assert app.query_one("#sidebar", ListView).has_class("narrow")
        # The labels collapse to a short rail abbreviation.
        label = app.query_one("#nav-posture", ListItem).query_one(Label)
        assert str(label.render()) == "Po"


@pytest.mark.asyncio
async def test_narrow_rail_gives_every_view_a_distinct_painted_label(
    shell_env,
) -> None:
    # Leading letters collide (Deliberation / Decisions / Daily brief, Posture /
    # Performance, Audit / Ask), leaving the adviser to guess which rail entry is the
    # approve/kill gate.
    app = _make_shell(shell_env)
    async with app.run_test(size=(60, 40)) as pilot:
        await pilot.pause()
        sidebar = app.query_one("#sidebar", ListView)
        lines = _screen_lines(app)
        labels = []
        for key in _VIEW_KEYS:
            item = app.query_one(f"#nav-{key}", ListItem)
            label = str(item.query_one(Label).render())
            labels.append(label)
            row = lines[item.region.y][: sidebar.region.width]
            assert label in row, (key, label, row)
        assert len(set(labels)) == len(labels), labels


@pytest.mark.asyncio
async def test_shell_keeps_full_sidebar_when_wide(shell_env) -> None:
    app = _make_shell(shell_env)
    async with app.run_test(size=_SIZE) as pilot:  # (120, 40) — wide
        await pilot.pause()
        assert app._narrow is False
        assert not app.query_one("#sidebar", ListView).has_class("narrow")
        label = app.query_one("#nav-posture", ListItem).query_one(Label)
        assert str(label.render()) == "Posture"


# --- Decisions view: the cross-portfolio HITL inbox (T3) ---------------------


async def _open_decisions(app, pilot) -> DecisionsView:
    """Switch the shell to the Decisions view and paint its queue."""
    await pilot.pause()
    app.query_one(ContentSwitcher).current = "view-decisions"
    app._refresh()
    await pilot.pause()
    return app.query_one("#view-decisions", DecisionsView)


def _seed_gate(env, portfolio_id: uuid.UUID, pm_weights: dict[str, float]) -> uuid.UUID:
    """Pause one more ``place_orders`` gate for ``portfolio_id`` and return its run id.

    The scripted PM commits ``pm_weights`` to ``place_orders`` while the allocator's
    audited optimizer output stays whatever the real optimizer computed — so passing
    a vector that differs from ``env.expected`` models a PM that mistyped or was
    steered into proposing different weights than will actually execute.
    """
    from fund.agents.graph import run_fund

    put_constraint_set(
        env.store,
        make_constraint_set(portfolio_id),
        store_key=settings.constraint_set_store_key,
    )
    with env.get_session() as session:
        run = run_fund(
            ScriptedFundModel(universe=UNIVERSE, weights=pm_weights),
            make_mandate(portfolio_id),
            portfolio_id=portfolio_id,
            asof=ASOF,
            session=session,
            checkpointer=env.saver,
            store=env.store,
        )
        session.commit()
        return run.run_id


def _order_gates(env, *run_ids_newest_first: uuid.UUID) -> None:
    """Pin the queue order: SQLite's ``created_at`` has one-second resolution.

    ``pending_hitl`` sorts newest first, so gates seeded within the same second would
    otherwise tie and come back in an arbitrary order.
    """
    from datetime import datetime, timedelta

    base = datetime(2030, 1, 1, 12, 0, 0)
    with env.get_session() as session:
        repo = AgentRunRepository(session)
        for rank, run_id in enumerate(run_ids_newest_first):
            repo.get_run(run_id).created_at = base - timedelta(hours=rank)
        session.commit()


@pytest.mark.asyncio
async def test_decisions_queue_is_cross_portfolio_and_gate_shows_why(tui_env) -> None:
    # Fund-wide landing (portfolio_id=None): the queue still lists the paused gate,
    # proving the read is cross-portfolio (pending_hitl(..., None)).
    app = _make_shell(tui_env)
    async with app.run_test(size=_SIZE) as pilot:
        view = await _open_decisions(app, pilot)
        assert view.query_one("#decisions-table", DataTable).row_count == 1
        view.select_run(tui_env.run_id)
        await pilot.pause()
        gate = view.gate_text
        assert "place_orders" in gate  # the reviewable gate
        assert "why" in gate  # full gate context + "why"


@pytest.mark.asyncio
async def test_decisions_row_selection_via_datatable_shows_gate(tui_env) -> None:
    app = _make_shell(tui_env)
    async with app.run_test(size=_SIZE) as pilot:
        view = await _open_decisions(app, pilot)
        table = view.query_one("#decisions-table", DataTable)
        table.focus()
        table.move_cursor(row=0)
        await pilot.pause()
        await pilot.press("enter")
        await pilot.pause()
        assert view.selected_run_id == tui_env.run_id
        assert "place_orders" in view.gate_text


@pytest.mark.criterion("REQ-FUND-049")
@pytest.mark.asyncio
async def test_decisions_approve_resumes_on_worker_and_refreshes(tui_env) -> None:
    """Validates fund.tui._mixins.decisions.DecisionsMixin.action_decide_approve."""
    app = _make_shell(tui_env)
    async with app.run_test(size=_SIZE) as pilot:
        view = await _open_decisions(app, pilot)
        view.select_run(tui_env.run_id)
        await pilot.pause()
        await _approve_candidate(app, pilot, view)
        worker = app.last_worker
        assert worker is not None
        assert worker.group == "action"
        await worker.wait()
        await pilot.pause()
        assert "approved" in app.last_status
        # the completed run left the cross-portfolio queue.
        assert view.query_one("#decisions-table", DataTable).row_count == 0
    with tui_env.get_session() as session:
        run = AgentRunRepository(session).get_run(tui_env.run_id)
        assert run.status == "completed"
        assert run.weights == tui_env.expected
        rows = HumanAuditLogRepository(session).list_recent(action="approve")
        assert len(rows) == 1
        assert rows[0].run_id == tui_env.run_id
        assert rows[0].portfolio_id == PORTFOLIO_ID


@pytest.mark.criterion("REQ-FUND-049")
@pytest.mark.asyncio
async def test_decisions_approve_survives_pm_failure_after_the_ticket(tui_env) -> None:
    """Validates fund.tui._mixins.decisions.DecisionsMixin.action_decide_approve.

    A PM follow-up LLM turn that fails after ``place_orders`` ran does not undo the
    approval: the ticket is kept, the run ends completed, and the status line reports
    the PM failure instead of an action failure."""
    from _fund_fakes import PmFailsAfterOrderModel

    def failing_model():
        return PmFailsAfterOrderModel(universe=UNIVERSE, weights=tui_env.expected)

    app = _make_shell(tui_env, model_factory=failing_model)
    async with app.run_test(size=_SIZE) as pilot:
        view = await _open_decisions(app, pilot)
        view.select_run(tui_env.run_id)
        await pilot.pause()
        await _approve_candidate(app, pilot, view)
        await app.last_worker.wait()
        await pilot.pause()
        assert "action failed" not in app.last_status
        assert "approved" in app.last_status
        assert "orchestrator follow-up failed" in app.last_status
    with tui_env.get_session() as session:
        run = AgentRunRepository(session).get_run(tui_env.run_id)
        assert run.status == "completed"
        assert session.query(PaperOrder).count() == 1


@pytest.mark.asyncio
async def test_decisions_reject_marks_rejected_and_logs(tui_env) -> None:
    app = _make_shell(tui_env)
    async with app.run_test(size=_SIZE) as pilot:
        view = await _open_decisions(app, pilot)
        view.select_run(tui_env.run_id)
        await pilot.pause()
        app.action_decide_reject()
        await pilot.pause()
        worker = app.last_worker
        assert worker is not None
        await worker.wait()
        await pilot.pause()
        assert "rejected" in app.last_status
    with tui_env.get_session() as session:
        run = AgentRunRepository(session).get_run(tui_env.run_id)
        assert run.status == "rejected"
        assert run.weights == {}
        rows = HumanAuditLogRepository(session).list_recent(action="reject")
        assert len(rows) == 1


@pytest.mark.asyncio
async def test_decisions_approve_without_selection_reports_no_worker(tui_env) -> None:
    app = _make_shell(tui_env)
    async with app.run_test(size=_SIZE) as pilot:
        await _open_decisions(app, pilot)
        app.action_decide_approve()  # nothing selected
        await pilot.pause()
        assert app.last_worker is None
        assert "select a paused" in app.last_status


@pytest.mark.asyncio
async def test_decisions_queue_ignores_header_focus(tui_env) -> None:
    # Focus the shell on a DIFFERENT portfolio than the one owning the paused run:
    # the queue must still list it (fund-wide pending_hitl(..., None)). This fails if
    # the view scoped the read to self.shell._portfolio_id instead of None.
    assert _PID_B != PORTFOLIO_ID
    app = _make_shell(tui_env, portfolio_id=_PID_B)
    async with app.run_test(size=_SIZE) as pilot:
        view = await _open_decisions(app, pilot)
        assert app._portfolio_id == _PID_B  # the shell is focused elsewhere
        assert view.query_one("#decisions-table", DataTable).row_count == 1


@pytest.mark.asyncio
async def test_decisions_actions_inert_when_view_not_active(tui_env) -> None:
    # A real selection exists, but the active pane is not Decisions: the active-view
    # guard in _active_decisions_view must block the worker from firing.
    app = _make_shell(tui_env)
    async with app.run_test(size=_SIZE) as pilot:
        view = await _open_decisions(app, pilot)
        view.select_run(tui_env.run_id)
        await pilot.pause()
        app.query_one(ContentSwitcher).current = "view-posture"  # navigate away
        await pilot.pause()
        app.action_decide_approve()
        await pilot.pause()
        assert app.last_worker is None
        assert "select a paused" in app.last_status


@pytest.mark.criterion("REQ-FUND-049")
@pytest.mark.asyncio
async def test_decisions_model_unavailable_surfaces_and_run_stays_paused(
    tui_env,
) -> None:
    """Validates fund.tui._mixins.decisions.DecisionsMixin._action_worker: a
    confirmed approve whose model cannot be built reports why and commits nothing."""

    def _no_model():
        raise RuntimeError("OLLAMA_API_KEY missing")

    app = _make_shell(tui_env, model_factory=_no_model)
    async with app.run_test(size=_SIZE) as pilot:
        view = await _open_decisions(app, pilot)
        view.select_run(tui_env.run_id)
        await pilot.pause()
        await _approve_candidate(app, pilot, view)
        worker = app.last_worker
        assert worker is not None
        await worker.wait()
        await pilot.pause()
        assert "model unavailable" in app.last_status
        assert "OLLAMA_API_KEY" in app.last_status
    with tui_env.get_session() as session:
        # nothing committed: the gate is still open for a later, keyed resume.
        assert AgentRunRepository(session).get_run(tui_env.run_id).status == "paused"


@pytest.mark.asyncio
async def test_decisions_reject_needs_no_model(tui_env) -> None:
    """Reject is the emergency stop: a missing provider key must not block it."""

    def _no_model():
        raise RuntimeError("OLLAMA_API_KEY missing")

    app = _make_shell(tui_env, model_factory=_no_model)
    async with app.run_test(size=_SIZE) as pilot:
        view = await _open_decisions(app, pilot)
        view.select_run(tui_env.run_id)
        await pilot.pause()
        app.action_decide_reject()
        await pilot.pause()
        worker = app.last_worker
        assert worker is not None
        await worker.wait()
        await pilot.pause()
        assert "rejected" in app.last_status
        assert "model unavailable" not in app.last_status
    with tui_env.get_session() as session:
        assert AgentRunRepository(session).get_run(tui_env.run_id).status == "rejected"


@pytest.mark.criterion("REQ-FUND-049")
@pytest.mark.asyncio
async def test_decisions_action_failure_surfaces_and_run_stays_paused(
    tui_env, monkeypatch
) -> None:
    """Validates fund.tui._mixins.decisions.DecisionsMixin._action_worker: a
    confirmed approve that fails reports it and leaves the gate paused."""
    import fund.actions as actions_mod

    def _boom(*args, **kwargs):
        raise RuntimeError("resume exploded")

    # The worker lazy-imports apply_action from the module, so patching the attribute
    # is picked up at call time.
    monkeypatch.setattr(actions_mod, "apply_action", _boom)

    app = _make_shell(tui_env)
    async with app.run_test(size=_SIZE) as pilot:
        view = await _open_decisions(app, pilot)
        view.select_run(tui_env.run_id)
        await pilot.pause()
        await _approve_candidate(app, pilot, view)
        worker = app.last_worker
        assert worker is not None
        await worker.wait()
        await pilot.pause()
        assert "action failed" in app.last_status
    with tui_env.get_session() as session:
        assert AgentRunRepository(session).get_run(tui_env.run_id).status == "paused"


@pytest.mark.asyncio
async def test_decisions_killswitch_confirm_finalizes_rejected_and_logs(
    tui_env,
) -> None:
    # Confirm the explicit-consequence dialog: the paused run finalises rejected and
    # logs a *distinct* killswitch row (not a plain reject), leaving the queue.
    app = _make_shell(tui_env)
    async with app.run_test(size=_SIZE) as pilot:
        view = await _open_decisions(app, pilot)
        view.select_run(tui_env.run_id)
        await pilot.pause()
        app.action_decide_killswitch()
        await pilot.pause()  # let the scope picker mount on top
        assert isinstance(app.screen, ScopePickScreen)
        await pilot.click("#scope-run")  # run scope keeps the reject-finalise kill
        await pilot.pause()
        worker = app.last_worker
        assert worker is not None
        assert worker.group == "action"
        await worker.wait()
        await pilot.pause()
        assert "killswitch" in app.last_status
        assert view.query_one("#decisions-table", DataTable).row_count == 0
    with tui_env.get_session() as session:
        run = AgentRunRepository(session).get_run(tui_env.run_id)
        assert run.status == "rejected"
        assert run.weights == {}
        # logged distinctly: a killswitch row, never a plain reject row.
        assert HumanAuditLogRepository(session).list_recent(action="reject") == []
        rows = HumanAuditLogRepository(session).list_recent(action="killswitch")
        assert len(rows) == 1
        assert rows[0].run_id == tui_env.run_id
        assert rows[0].portfolio_id == PORTFOLIO_ID


@pytest.mark.asyncio
async def test_decisions_killswitch_cancel_is_a_noop_and_run_stays_paused(
    tui_env,
) -> None:
    # Cancel the confirm (escape): no worker fires and the gate stays paused + queued.
    app = _make_shell(tui_env)
    async with app.run_test(size=_SIZE) as pilot:
        view = await _open_decisions(app, pilot)
        view.select_run(tui_env.run_id)
        await pilot.pause()
        app.action_decide_killswitch()
        await pilot.pause()
        assert isinstance(app.screen, ScopePickScreen)
        await pilot.press("escape")
        await pilot.pause()
        assert app.last_worker is None
        assert "cancelled" in app.last_status
        assert view.query_one("#decisions-table", DataTable).row_count == 1
    with tui_env.get_session() as session:
        assert AgentRunRepository(session).get_run(tui_env.run_id).status == "paused"


@pytest.mark.asyncio
async def test_confirm_screen_opens_on_cancel_so_a_stray_enter_is_not_a_confirm(
    shell_env,
) -> None:
    # The dialog opens right after the Enter that submitted the Ask turn, so a
    # double-tap or key repeat lands on it: the safe button must hold focus.
    app = _make_shell(shell_env)
    results: list[bool | None] = []
    async with app.run_test(size=_SIZE) as pilot:
        app.push_screen(ConfirmScreen("FREEZE the fund"), results.append)
        await pilot.pause()
        assert app.focused is not None
        assert app.focused.id == "confirm-no"
        await pilot.press("enter")
        await pilot.pause()
    assert results == [False]


@pytest.mark.asyncio
@pytest.mark.parametrize("key", ["k", "K"])
async def test_scope_pick_screen_opens_on_cancel_so_a_stray_enter_picks_nothing(
    tui_env, key
) -> None:
    # `k` (run killswitch) / `K` (portfolio re-arm) then an immediate Enter must not
    # fire the first, consequential scope button.
    app = _make_shell(tui_env)
    async with app.run_test(size=_SIZE) as pilot:
        view = await _open_decisions(app, pilot)
        view.select_run(tui_env.run_id)
        await pilot.pause()
        await pilot.press(key)
        await pilot.pause()
        assert isinstance(app.screen, ScopePickScreen)
        assert app.focused is not None
        assert app.focused.id == "scope-cancel"
        await pilot.press("enter")
        await pilot.pause()
        assert not isinstance(app.screen, ScopePickScreen)
        assert app.last_worker is None
        assert "cancelled" in app.last_status
    with tui_env.get_session() as session:
        assert AgentRunRepository(session).get_run(tui_env.run_id).status == "paused"


@pytest.mark.asyncio
async def test_decisions_killswitch_without_selection_shows_no_confirm(tui_env) -> None:
    # Guard: nothing selected => no modal, no worker, just the status hint.
    app = _make_shell(tui_env)
    async with app.run_test(size=_SIZE) as pilot:
        await _open_decisions(app, pilot)
        app.action_decide_killswitch()
        await pilot.pause()
        assert not isinstance(app.screen, ScopePickScreen)
        assert app.last_worker is None
        assert "select a paused" in app.last_status


async def _wait_until(pilot, predicate, *, timeout: float = 5.0) -> None:
    """Pump the app until ``predicate()`` holds (a worker thread's side effect)."""
    deadline = time.monotonic() + timeout
    while not predicate():
        assert time.monotonic() < deadline, "condition not reached in time"
        await pilot.pause(0.02)


# Every worker that mutates a gate or re-arms autonomy, keyed by a readable id, each
# dispatched exactly as the app's keybindings, pickers and Ask routing do. ``freeze`` is
# deliberately absent: the emergency stop is never refused (see the freeze tests below).
_GATE_ACTIONS = {
    "approve": lambda app, env: app._action_worker(env.run_id, PORTFOLIO_ID, "approve"),
    "reject": lambda app, env: app._action_worker(env.run_id, PORTFOLIO_ID, "reject"),
    "killswitch": lambda app, env: app._action_worker(
        env.run_id, PORTFOLIO_ID, "killswitch"
    ),
    "edit": lambda app, env: app._edit_worker(env.run_id, PORTFOLIO_ID, {"AAA": 1.0}),
    "steer": lambda app, env: app._barge_in_worker(
        env.run_id, PORTFOLIO_ID, "trim AAA", False
    ),
    "rearm": lambda app, env: app._rearm_worker("portfolio", PORTFOLIO_ID, None),
}

# Only a guard against a hang: each test releases its held action itself, so the
# action stays in flight until then however slow the machine is.
_HANG_GUARD_SECONDS = 30.0


@pytest.mark.criterion("REQ-FUND-049")
@pytest.mark.asyncio
@pytest.mark.parametrize("second", sorted(_GATE_ACTIONS))
async def test_gate_action_is_refused_while_an_approve_is_in_flight(
    tui_env, monkeypatch, second
) -> None:
    """Validates fund.tui._mixins.flight._single_flight: while a confirmed approve is
    in flight, every other gate action is refused with a status line.

    Resuming a gate takes seconds (graph resume + an LLM turn). A repeat or
    conflicting keypress in that window used to start a second thread on the same
    run, because Textual's ``exclusive`` only flags the older Worker cancelled. The
    refused worker is awaited rather than given a fixed time, and the approve is held
    until the test releases it, so the order of events does not depend on timing.
    """
    import fund.actions as actions_mod

    entered, release = threading.Event(), threading.Event()
    calls: list[str] = []

    def _slow_apply(decision, **_kwargs):
        calls.append(decision)
        entered.set()
        release.wait(timeout=_HANG_GUARD_SECONDS)
        return SimpleNamespace(message=f"{decision} done")

    monkeypatch.setattr(actions_mod, "apply_action", _slow_apply)

    app = _make_shell(tui_env)
    async with app.run_test(size=_SIZE) as pilot:
        view = await _open_decisions(app, pilot)
        view.select_run(tui_env.run_id)
        await pilot.pause()
        await _approve_candidate(app, pilot, view)
        first = app.last_worker
        await _wait_until(pilot, entered.is_set)

        refused = _GATE_ACTIONS[second](app, tui_env)
        await refused.wait()
        await pilot.pause()

        assert calls == ["approve"]
        assert "in progress" in app.last_status

        release.set()
        await first.wait()
        await pilot.pause()
        assert app.last_status == "approve done"


@pytest.mark.criterion("REQ-FUND-049")
@pytest.mark.asyncio
@pytest.mark.parametrize("scope", ["portfolio", "fund"])
async def test_freeze_is_not_refused_while_a_gate_action_is_stuck_in_flight(
    tui_env, monkeypatch, scope
) -> None:
    """Validates fund.tui._mixins.decisions.DecisionsMixin._freeze_worker: a freeze
    lands while a confirmed approve is stuck in flight.

    The freeze is the adviser's emergency stop. A hung graph resume (an LLM turn that
    never returns) must not leave every freeze refused until the TUI restarts.
    """
    import fund.actions as actions_mod

    entered, release = threading.Event(), threading.Event()
    calls: list[tuple[str, str | None]] = []

    def _apply(decision, **kwargs):
        calls.append((decision, kwargs.get("scope")))
        if decision == "approve":
            entered.set()
            release.wait(timeout=5)  # bounded so a regression fails instead of hanging
        return SimpleNamespace(message=f"{decision} done")

    monkeypatch.setattr(actions_mod, "apply_action", _apply)

    app = _make_shell(tui_env)
    async with app.run_test(size=_SIZE) as pilot:
        view = await _open_decisions(app, pilot)
        view.select_run(tui_env.run_id)
        await pilot.pause()
        await _approve_candidate(app, pilot, view)
        stuck = app.last_worker
        await _wait_until(pilot, entered.is_set)

        freeze = app._freeze_worker(scope, PORTFOLIO_ID)
        await freeze.wait()  # lands while the approve is still blocked
        await pilot.pause()

        assert ("freeze", scope) in calls
        assert not release.is_set()
        assert app.last_status == "freeze done"

        release.set()
        await stuck.wait()
        await pilot.pause()


@pytest.mark.criterion("REQ-FUND-049")
@pytest.mark.asyncio
async def test_a_stuck_freeze_does_not_strand_later_gate_actions(
    tui_env, monkeypatch
) -> None:
    """Validates fund.tui._mixins.decisions.DecisionsMixin._freeze_worker: a freeze
    stuck in flight does not refuse a confirmed approve.

    The exemption is one-way: a freeze never takes the single-flight lock, so a
    freeze stuck on a slow DB cannot refuse the approve/reject gate either.
    """
    import fund.actions as actions_mod

    entered, release = threading.Event(), threading.Event()
    calls: list[str] = []

    def _apply(decision, **_kwargs):
        calls.append(decision)
        if decision == "freeze":
            entered.set()
            release.wait(timeout=5)
        return SimpleNamespace(message=f"{decision} done")

    monkeypatch.setattr(actions_mod, "apply_action", _apply)

    app = _make_shell(tui_env)
    async with app.run_test(size=_SIZE) as pilot:
        view = await _open_decisions(app, pilot)
        view.select_run(tui_env.run_id)
        await pilot.pause()
        stuck = app._freeze_worker("fund", None)
        await _wait_until(pilot, entered.is_set)

        await _approve_candidate(app, pilot, view)
        approve = app.last_worker
        await approve.wait()
        await pilot.pause()

        assert calls == ["freeze", "approve"]
        assert "in progress" not in app.last_status

        release.set()
        await stuck.wait()
        await pilot.pause()


@pytest.mark.criterion("REQ-FUND-049")
@pytest.mark.asyncio
async def test_gate_action_shows_a_working_status_while_it_runs(
    tui_env, monkeypatch
) -> None:
    """Validates fund.tui._mixins.flight._single_flight: a confirmed approve shows a
    working status while it runs."""
    import fund.actions as actions_mod

    entered, release = threading.Event(), threading.Event()

    def _slow_apply(decision, **_kwargs):
        entered.set()
        release.wait(timeout=_HANG_GUARD_SECONDS)
        return SimpleNamespace(message=f"{decision} done")

    monkeypatch.setattr(actions_mod, "apply_action", _slow_apply)

    app = _make_shell(tui_env)
    async with app.run_test(size=_SIZE) as pilot:
        view = await _open_decisions(app, pilot)
        view.select_run(tui_env.run_id)
        await pilot.pause()
        await _approve_candidate(app, pilot, view)
        first = app.last_worker
        await _wait_until(pilot, entered.is_set)

        assert "resolving" in app.last_status  # no silent seconds-long wait

        release.set()
        await first.wait()
        await pilot.pause()


@pytest.mark.criterion("REQ-FUND-049")
@pytest.mark.asyncio
async def test_gate_action_runs_once_the_previous_one_has_finished(
    tui_env, monkeypatch
) -> None:
    """Validates fund.tui._mixins.flight._single_flight: a failed confirmed approve
    frees the latch for the next gate action."""
    import fund.actions as actions_mod

    calls: list[str] = []

    def _apply(decision, **_kwargs):
        calls.append(decision)
        if len(calls) == 1:
            raise RuntimeError("resume exploded")  # a failure must free the latch too
        return SimpleNamespace(message=f"{decision} done")

    monkeypatch.setattr(actions_mod, "apply_action", _apply)

    app = _make_shell(tui_env)
    async with app.run_test(size=_SIZE) as pilot:
        view = await _open_decisions(app, pilot)
        view.select_run(tui_env.run_id)
        await pilot.pause()
        await _approve_candidate(app, pilot, view)
        await app.last_worker.wait()
        await pilot.pause()
        assert "action failed" in app.last_status

        app.action_decide_reject()
        await app.last_worker.wait()
        await pilot.pause()

        assert calls == ["approve", "reject"]
        assert app.last_status == "reject done"


@pytest.mark.criterion("REQ-FUND-049")
@pytest.mark.asyncio
async def test_reject_pressed_mid_approve_does_not_resume_the_run_twice(
    tui_env, monkeypatch
) -> None:
    # End to end through the real action path: approve then reject on one gate must
    # leave a completed run and a single audit row, never a filled ticket on a run
    # recorded as rejected.
    """Validates fund.tui._mixins.decisions.DecisionsMixin.action_decide_approve."""
    import fund.agents.graph as graph_mod

    real_resume = graph_mod.resume_run
    entered = threading.Event()
    resumed: list[str] = []

    def _slow_resume(run_id, decision, **kwargs):
        resumed.append(decision)
        entered.set()
        time.sleep(0.6)  # stands in for the PM's post-approval LLM turn
        return real_resume(run_id, decision, **kwargs)

    monkeypatch.setattr(graph_mod, "resume_run", _slow_resume)

    app = _make_shell(tui_env)
    async with app.run_test(size=_SIZE) as pilot:
        view = await _open_decisions(app, pilot)
        view.select_run(tui_env.run_id)
        await pilot.pause()
        await _approve_candidate(app, pilot, view)
        await _wait_until(pilot, entered.is_set)

        app.action_decide_reject()
        await _wait_until(pilot, lambda: "approved" in app.last_status, timeout=15)
        await pilot.pause(0.3)

        assert resumed == ["approve"]
    with tui_env.get_session() as session:
        assert AgentRunRepository(session).get_run(tui_env.run_id).status == "completed"
        log = HumanAuditLogRepository(session)
        assert len(log.list_recent(action="approve")) == 1
        assert log.list_recent(action="reject") == []


@pytest.mark.criterion("REQ-FUND-047")
def test_format_decision_gate_renders_why_from_description_else_fallback() -> None:
    """Validates fund.tui._views.decisions._format_decision_gate: the "why" line is
    the gate's description, or a fallback when it has none."""
    from fund.tui.views import _format_decision_gate

    run = SimpleNamespace(id=_PID_A, portfolio_id=_PID_B)
    with_desc = _format_decision_gate(
        {
            "action_requests": [
                {
                    "name": "place_orders",
                    "description": "trimmed energy on macro risk-off",
                    "args": {"weights": {"AAA": 0.5}},
                }
            ]
        },
        run,
    )
    assert "place_orders" in with_desc
    assert "why: trimmed energy on macro risk-off" in with_desc

    no_desc = _format_decision_gate(
        {"action_requests": [{"name": "place_orders", "args": {}}]}, run
    )
    assert "why: review before it executes" in no_desc


@pytest.mark.criterion("REQ-FUND-047")
def test_format_decision_gate_shows_the_risk_verdict() -> None:
    """Validates fund.tui._views.decisions._format_risk_gate: a gate opened before
    candidates existed still spells out the risk verdict it was pinned with."""
    from fund.tui.views import _format_decision_gate

    run = SimpleNamespace(id=_PID_A, portfolio_id=_PID_B)

    def gate(risk_gate: dict) -> str:
        request = {"name": "place_orders", "args": {"risk_gate": risk_gate}}
        return _format_decision_gate({"action_requests": [request]}, run)

    assert "risk gate: passed" in gate({"status": "passed", "violations": []})
    failed = gate(
        {
            "status": "failed",
            "violations": [{"type": "max_weight", "asset": "AAA"}],
        }
    )
    assert "risk gate: FAILED" in failed
    assert "max_weight AAA" in failed
    assert "risk gate: NOT CHECKED" in gate({"status": "not_run"})
    stale = gate(
        {"status": "stale", "violations": [{"type": "max_weight", "asset": "AAA"}]}
    )
    assert "risk gate: STALE" in stale
    assert "max_weight" not in stale  # the breach belongs to a superseded vector
    no_gate = _format_decision_gate(
        {"action_requests": [{"name": "place_orders", "args": {}}]}, run
    )
    assert "risk gate" not in no_gate


@pytest.mark.criterion("REQ-FUND-054")
@pytest.mark.parametrize(
    "args",
    [{"weights": {"SPY": 1.0}}, {"candidates": [], "selectable": []}],
    ids=["gated_before_candidates", "no_candidate_set"],
)
def test_format_decision_gate_says_a_gate_without_candidates_cannot_be_approved(
    args,
) -> None:
    """Validates fund.tui._views.decisions._format_decision_gate: an order gate
    with no candidate set says an approve is refused and shows no weights the PM
    typed as orders."""
    from fund.tui.views import _format_decision_gate

    run = SimpleNamespace(id=_PID_A, portfolio_id=_PID_B)
    text = _format_decision_gate(
        {"action_requests": [{"name": "place_orders", "args": args}]}, run
    )

    assert "an approve is refused" in text
    assert "reject the run" in text
    assert "SPY" not in text
    assert "on approval" not in text


@pytest.mark.criterion("REQ-FUND-054")
def test_format_decision_gate_does_not_repeat_the_candidates_in_the_why() -> None:
    """Validates fund.tui._views.decisions._format_decision_gate: on a candidate
    gate the default description's raw args dump is left out of the "why", since the
    candidates are rendered below it."""
    from fund.tui.views import _format_decision_gate

    run = SimpleNamespace(id=_PID_A, portfolio_id=_PID_B)
    args = {
        "candidate_set": {"hash": "abc"},
        "candidates": [{"candidate_id": "hrp", "label": "HRP", "feasible": True}],
        "selectable": ["hrp"],
    }
    description = (
        f"Tool execution requires approval\n\nTool: place_orders\nArgs: {args}"
    )
    text = _format_decision_gate(
        {
            "action_requests": [
                {"name": "place_orders", "description": description, "args": args}
            ]
        },
        run,
    )

    assert "why: Tool execution requires approval" in text
    assert "Args:" not in text
    assert "  hrp · HRP · feasible" in text


@pytest.mark.criterion("REQ-FUND-047")
@pytest.mark.asyncio
async def test_decisions_gate_shows_the_candidates_not_the_pm_args(
    tui_env,
) -> None:
    """Validates fund.tui._views.decisions._format_decision_gate: a PM that types
    {CCC: 1.0} into place_orders changes nothing on screen; the gate shows the
    candidates the allocator computed (the gate middleware pins the call's args to
    them), here the mean_risk one with tui_env.expected's weights."""
    run_id = _seed_gate(tui_env, _PID_B, {"CCC": 1.0})
    app = _make_shell(tui_env)
    async with app.run_test(size=_SIZE) as pilot:
        view = await _open_decisions(app, pilot)
        view.select_run(run_id)
        await pilot.pause()
        gate = view.gate_text
    assert "CCC: 1.0000" not in gate
    assert f"AAA: {tui_env.expected['AAA']:.4f}" in gate
    assert "differ" not in gate


@pytest.mark.asyncio
async def test_decisions_read_error_keeps_last_queue_and_selection(
    tui_env, monkeypatch
) -> None:
    # A transient read failure must not be painted as "0 awaiting": the queue, the
    # selected gate and the header counter's view of the world all stay as they were.
    app = _make_shell(tui_env)
    async with app.run_test(size=_SIZE) as pilot:
        view = await _open_decisions(app, pilot)
        view.select_run(tui_env.run_id)
        await pilot.pause()
        gate_before = view.gate_text

        def _boom(*_args, **_kwargs):
            raise RuntimeError("db down")

        monkeypatch.setattr(observe, "pending_hitl", _boom)
        view.refresh_view()
        await pilot.pause()

        assert view.query_one("#decisions-table", DataTable).row_count == 1
        assert view.selected_run_id == tui_env.run_id
        assert view.gate_text == gate_before
        count = str(view.query_one("#decisions-count", Label).render())
        assert "1 awaiting" in count
        assert "read failed" in count


@pytest.mark.criterion("REQ-FUND-054")
@pytest.mark.asyncio
async def test_a_failing_queue_read_is_logged_once_per_reason(
    tui_env, monkeypatch, caplog
) -> None:
    """Validates fund.tui._views.decisions.DecisionsView._read: a queue read that
    keeps failing across poll ticks is logged once with its traceback while the
    label says the queue is the last one known; a successful read resets it, so the
    next failure is logged again."""
    original = observe.pending_hitl

    def _boom(*_args, **_kwargs):
        raise RuntimeError(_SQL_ERROR_TEXT)

    def _queue_failures() -> list[logging.LogRecord]:
        return [r for r in caplog.records if "queue read failed" in r.getMessage()]

    app = _make_shell(tui_env)
    async with app.run_test(size=_SIZE) as pilot:
        view = await _open_decisions(app, pilot)
        caplog.clear()
        with caplog.at_level(logging.WARNING, logger="fund.tui.views"):
            monkeypatch.setattr(observe, "pending_hitl", _boom)
            for _tick in range(3):
                view.refresh_view()
            await pilot.pause()
            failed = list(_queue_failures())
            label = str(view.query_one("#decisions-count", Label).render())

            monkeypatch.setattr(observe, "pending_hitl", original)
            view.refresh_view()
            await pilot.pause()
            recovered = str(view.query_one("#decisions-count", Label).render())

            monkeypatch.setattr(observe, "pending_hitl", _boom)
            view.refresh_view()
            await pilot.pause()
            again = _queue_failures()
        running = app.is_running
    assert len(failed) == 1
    assert failed[0].exc_info is not None
    assert "read failed" in label
    assert recovered == "1 awaiting"
    assert len(again) == 2
    assert running


@pytest.mark.asyncio
async def test_decisions_gate_render_error_does_not_empty_the_queue(
    tui_env, monkeypatch
) -> None:
    # One gate whose detail cannot be rendered must not hide the queue (or any other
    # portfolio's pending gate) nor drop the selection.
    app = _make_shell(tui_env)
    async with app.run_test(size=_SIZE) as pilot:
        view = await _open_decisions(app, pilot)
        view.select_run(tui_env.run_id)
        await pilot.pause()

        def _boom(*_args, **_kwargs):
            raise ValueError("unrenderable gate")

        monkeypatch.setattr(observe, "interrupt_for", _boom)
        view.refresh_view()
        await pilot.pause()

        assert view.query_one("#decisions-table", DataTable).row_count == 1
        assert view.selected_run_id == tui_env.run_id
        assert "unavailable" in view.gate_text


# A driver error's text: the statement and bound parameters on lines of their own.
_SQL_ERROR_TEXT = (
    "(psycopg2.OperationalError) server closed the connection unexpectedly\n"
    "[SQL: SELECT agent_decisions.llm_response FROM agent_decisions]\n"
    "[parameters: {'run_id_1': 'f47ac10b'}]"
)


@pytest.mark.criterion("REQ-FUND-054")
@pytest.mark.asyncio
async def test_a_failing_candidate_set_read_shows_one_line_and_logs_once(
    tui_env, monkeypatch, caplog
) -> None:
    """Validates fund.tui._views.decisions.DecisionsView._read: a gate whose
    candidate set cannot be read shows a one-line notice without the statement or
    its parameters, and the failure is logged once however often the poll repeats."""

    def _boom(*_args, **_kwargs):
        raise RuntimeError(_SQL_ERROR_TEXT)

    app = _make_shell(tui_env)
    async with app.run_test(size=_SIZE) as pilot:
        view = await _open_decisions(app, pilot)
        view.select_run(tui_env.run_id)
        await pilot.pause()
        monkeypatch.setattr(observe, "candidate_set", _boom)
        caplog.clear()
        with caplog.at_level(logging.WARNING, logger="fund.tui.views"):
            view.refresh_view()
            view.refresh_view()
            await pilot.pause()
        shown = view.gate_text
        unavailable = view.gate_unavailable
    records = [r for r in caplog.records if "gate read failed" in r.getMessage()]
    assert unavailable
    assert shown == (
        "(gate unavailable: RuntimeError: (psycopg2.OperationalError) server closed "
        "the connection unexpectedly)"
    )
    assert "[SQL:" not in shown
    assert "parameters" not in shown
    assert len(records) == 1
    assert records[0].exc_info is not None


async def _assert_gate_actions_refused_while_unavailable(app, pilot) -> None:
    for action in (app.action_decide_approve, app.action_decide_reject):
        app.last_worker = None
        action()
        await pilot.pause()
        assert app.last_worker is None, action.__name__
        assert "unavailable" in app.last_status.lower(), action.__name__


@pytest.mark.criterion("REQ-FUND-049")
@pytest.mark.asyncio
async def test_decisions_gate_that_stops_rendering_cannot_be_approved_blind(
    tui_env, monkeypatch
) -> None:
    """Validates fund.tui._mixins.decisions.DecisionsMixin.action_decide_approve.

    A gate whose detail is no longer on screen (render error on a poll tick) must
    not be approvable or rejectable. The selected candidate survives the failed
    read, since the gate and its set did not change, and the approve works again,
    behind its confirm, once the gate renders."""
    app = _make_shell(tui_env)
    async with app.run_test(size=_SIZE) as pilot:
        view = await _open_decisions(app, pilot)
        view.select_run(tui_env.run_id)
        view.select_candidate(MEAN_RISK)
        await pilot.pause()
        assert "orders" in view.gate_text
        original = observe.interrupt_for

        def _boom(*_args, **_kwargs):
            raise ValueError("unrenderable gate")

        monkeypatch.setattr(observe, "interrupt_for", _boom)
        view.refresh_view()
        await pilot.pause()
        await _assert_gate_actions_refused_while_unavailable(app, pilot)

        # The refusal lifts as soon as the gate renders again.
        monkeypatch.setattr(observe, "interrupt_for", original)
        view.refresh_view()
        await pilot.pause()
        assert view.selected_candidate_id == MEAN_RISK
        await _approve_candidate(app, pilot, view)
        assert app.last_worker is not None
        await app.last_worker.wait()
    with tui_env.get_session() as session:
        assert AgentRunRepository(session).get_run(tui_env.run_id).status == "completed"


@pytest.mark.asyncio
async def test_decisions_freshly_selected_gate_that_cannot_render_is_not_actionable(
    tui_env, monkeypatch
) -> None:
    app = _make_shell(tui_env)
    async with app.run_test(size=_SIZE) as pilot:
        view = await _open_decisions(app, pilot)

        def _boom(*_args, **_kwargs):
            raise ValueError("unrenderable gate")

        monkeypatch.setattr(observe, "interrupt_for", _boom)
        view.select_run(tui_env.run_id)
        await pilot.pause()
        assert "unavailable" in view.gate_text
        await _assert_gate_actions_refused_while_unavailable(app, pilot)
    with tui_env.get_session() as session:
        assert AgentRunRepository(session).get_run(tui_env.run_id).status == "paused"


def _cursor_key(table: DataTable) -> str | None:
    """The row key under ``table``'s cursor, or ``None`` for an empty table."""
    if not table.row_count:
        return None
    return table.coordinate_to_cell_key(table.cursor_coordinate).row_key.value


@pytest.mark.asyncio
async def test_decisions_repaint_keeps_the_highlighted_gate(tui_env) -> None:
    # The poll tick repaints the queue every couple of seconds; DataTable.clear()
    # resets the cursor to row 0, so without restoring it an Enter after navigating
    # would select the first gate instead of the one the adviser moved to.
    _seed_gate(tui_env, _PID_B, tui_env.expected)
    _seed_gate(tui_env, _PID_A, tui_env.expected)
    app = _make_shell(tui_env)
    async with app.run_test(size=_SIZE) as pilot:
        view = await _open_decisions(app, pilot)
        table = view.query_one("#decisions-table", DataTable)
        assert table.row_count == 3
        table.move_cursor(row=2)
        highlighted = _cursor_key(table)

        view.refresh_view()  # what every poll tick does
        await pilot.pause()

        assert table.cursor_row == 2
        assert _cursor_key(table) == highlighted


@pytest.mark.asyncio
async def test_decisions_repaint_follows_the_highlighted_gate_by_key(tui_env) -> None:
    # A gate landing above the highlighted one shifts its row index; the cursor must
    # stay on the same gate, not on whatever now occupies the old index.
    app = _make_shell(tui_env)
    async with app.run_test(size=_SIZE) as pilot:
        view = await _open_decisions(app, pilot)
        table = view.query_one("#decisions-table", DataTable)
        assert _cursor_key(table) == str(tui_env.run_id)

        newer = _seed_gate(tui_env, _PID_B, tui_env.expected)
        _order_gates(tui_env, newer, tui_env.run_id)  # newest first => row 0
        view.refresh_view()
        await pilot.pause()

        assert table.row_count == 2
        assert table.coordinate_to_cell_key(Coordinate(0, 0)).row_key.value == str(
            newer
        )
        assert _cursor_key(table) == str(tui_env.run_id)


@pytest.mark.asyncio
async def test_decisions_select_run_moves_the_highlight_to_the_selection(
    tui_env,
) -> None:
    newest = _seed_gate(tui_env, _PID_B, tui_env.expected)
    middle = _seed_gate(tui_env, _PID_A, tui_env.expected)
    _order_gates(tui_env, newest, middle, tui_env.run_id)
    app = _make_shell(tui_env)
    async with app.run_test(size=_SIZE) as pilot:
        view = await _open_decisions(app, pilot)
        table = view.query_one("#decisions-table", DataTable)
        assert _cursor_key(table) == str(newest)

        view.select_run(tui_env.run_id)  # the oldest gate => last row
        await pilot.pause()

        assert _cursor_key(table) == str(tui_env.run_id)
        assert table.cursor_row == 2


@pytest.mark.criterion("REQ-FUND-049")
@pytest.mark.asyncio
async def test_decisions_enter_then_approve_acts_on_the_highlighted_gate(
    tui_env,
) -> None:
    """Validates fund.tui._mixins.decisions.DecisionsMixin.action_decide_approve."""
    other_b = _seed_gate(tui_env, _PID_B, tui_env.expected)
    _seed_gate(tui_env, _PID_A, tui_env.expected)
    app = _make_shell(tui_env)
    async with app.run_test(size=_SIZE) as pilot:
        view = await _open_decisions(app, pilot)
        table = view.query_one("#decisions-table", DataTable)
        table.focus()
        table.move_cursor(row=table.get_row_index(str(other_b)))
        highlighted = _cursor_key(table)
        assert highlighted == str(other_b)
        await pilot.press("enter")
        await pilot.pause()

        assert view.selected_run_id == other_b
        assert _cursor_key(table) == highlighted  # Enter must not reset the cursor

        await _approve_candidate(app, pilot, view)
        assert app.last_worker is not None
        await app.last_worker.wait()
        await pilot.pause()
    with tui_env.get_session() as session:
        assert AgentRunRepository(session).get_run(other_b).status == "completed"
        assert AgentRunRepository(session).get_run(tui_env.run_id).status == "paused"


@pytest.mark.asyncio
async def test_decisions_actions_refuse_when_highlight_is_not_the_selected_gate(
    tui_env,
) -> None:
    # Enter on one gate, then arrow to another: a/r/k/e/s would act on the gate that is
    # selected but no longer highlighted. They must refuse until Enter re-selects.
    newer = _seed_gate(tui_env, _PID_B, tui_env.expected)
    app = _make_shell(tui_env)
    async with app.run_test(size=_SIZE) as pilot:
        view = await _open_decisions(app, pilot)
        table = view.query_one("#decisions-table", DataTable)
        view.select_run(tui_env.run_id)
        await pilot.pause()
        table.move_cursor(row=table.get_row_index(str(newer)))  # off the selection
        await pilot.pause()
        assert _cursor_key(table) == str(newer)
        assert view.selected_run_id == tui_env.run_id

        for action, hint_screen in (
            (app.action_decide_approve, None),
            (app.action_decide_reject, None),
            (app.action_decide_killswitch, ScopePickScreen),
            (app.action_edit_decision, OrderEditScreen),
            (app.action_steer_decision, BargeInScreen),
        ):
            app.last_worker = None
            action()
            await pilot.pause()
            assert app.last_worker is None, action.__name__
            assert "press enter" in app.last_status.lower(), action.__name__
            if hint_screen is not None:
                assert not isinstance(app.screen, hint_screen), action.__name__
    with tui_env.get_session() as session:
        assert AgentRunRepository(session).get_run(tui_env.run_id).status == "paused"


@pytest.mark.asyncio
async def test_posture_repaint_keeps_the_highlighted_portfolio(tui_env) -> None:
    _seed_gate(tui_env, _PID_B, tui_env.expected)
    _seed_gate(tui_env, _PID_A, tui_env.expected)
    app = _make_shell(tui_env)
    async with app.run_test(size=_SIZE) as pilot:
        view = await _open_posture(app, pilot)
        table = view.query_one("#posture-roster", DataTable)
        assert table.row_count == 3
        table.move_cursor(row=2)
        highlighted = _cursor_key(table)

        view.refresh_view()
        await pilot.pause()

        assert table.cursor_row == 2
        assert _cursor_key(table) == highlighted


@pytest.mark.criterion("REQ-FUND-050")
@pytest.mark.asyncio
async def test_decisions_edit_modal_is_seeded_from_audited_weights(tui_env) -> None:
    """Validates fund.tui._mixins.decisions.DecisionsMixin.action_edit_decision."""
    run_id = _seed_gate(tui_env, _PID_B, {"CCC": 1.0})
    app = _make_shell(tui_env)
    async with app.run_test(size=_SIZE) as pilot:
        view = await _open_decisions(app, pilot)
        view.select_run(run_id)
        view.select_candidate(MEAN_RISK)
        await pilot.pause()
        app.action_edit_decision()
        await pilot.pause()
        assert isinstance(app.screen, OrderEditScreen)
        seeded = app.screen.query_one("#edit-weights", Input).value
    entries = dict(item.split(":") for item in seeded.split(", "))
    assert float(entries["AAA"]) == pytest.approx(tui_env.expected["AAA"])
    assert float(entries["CCC"]) == pytest.approx(tui_env.expected["CCC"], abs=1e-6)


@pytest.mark.criterion("REQ-FUND-047")
def test_gate_text_lists_every_candidate_in_id_order_not_the_pm_args(tui_env) -> None:
    """Validates fund.tui._views.decisions._format_decision_gate: a rebalance gate's
    text lists every candidate the gate carries, in id order with its weights, and
    no single vector the PM typed."""
    from fund.tui.views import _gate_text

    with tui_env.get_session() as session:
        text = _gate_text(session, tui_env.saver, tui_env.run_id)
        candidate_set = observe.candidate_set(session, tui_env.run_id)

    assert text is not None
    assert "candidates (listed by id; you pick one to approve):" in text
    positions = [text.index(f"  {cid} · ") for cid in CANDIDATE_IDS]
    assert positions == sorted(positions)
    mean_risk = candidate_set.candidate(MEAN_RISK)
    for ticker, weight in mean_risk.weights.items():
        assert f"{ticker}: {weight:.4f}" in text
    assert "differ" not in text


# --- Decisions: the candidate table and the select-then-confirm approve -------

_CANDIDATE_COLUMN_COUNT = 9


async def _select_candidate_row(view, pilot, candidate_id: str) -> None:
    """Move onto ``candidate_id``'s row of the candidate table and press Enter."""
    table = view.query_one("#decisions-candidates", DataTable)
    table.focus()
    await pilot.pause()
    table.move_cursor(row=table.get_row_index(candidate_id))
    await pilot.press("enter")
    await pilot.pause()


async def _approve_candidate(app, pilot, view, candidate_id: str = MEAN_RISK) -> None:
    """Select ``candidate_id`` on the shown gate, press approve, accept the confirm."""
    assert view.select_candidate(candidate_id)
    app.action_decide_approve()
    await pilot.pause()
    assert isinstance(app.screen, ConfirmScreen)
    # The confirm lists every weight, which can push the button below the test
    # terminal; pressing it is what a click does.
    app.screen.query_one("#confirm-yes", Button).press()
    await pilot.pause()


def _approve_audit_rows(env) -> list[HumanAuditLog]:
    with env.get_session() as session:
        return HumanAuditLogRepository(session).list_recent(action="approve")


def _seed_mandate_gate(env, portfolio_id: uuid.UUID, gate: str) -> uuid.UUID:
    """Pause a round for ``portfolio_id`` at ``gate``, which its mandate adds ahead of
    ``place_orders``; return the run id.

    The first round of a portfolio gates on the forced set, so it is spent first and
    the mandate's own gates apply.
    """
    from fund.audit.autonomy_repository import AutonomyRepository

    put_constraint_set(
        env.store,
        make_constraint_set(portfolio_id),
        store_key=settings.constraint_set_store_key,
    )
    mandate = make_mandate(portfolio_id).model_copy(
        update={"hitl_gates": (gate, "place_orders")}
    )
    with env.get_session() as session:
        AutonomyRepository(session).consume_first_round(portfolio_id)
        MandateRepository(session).upsert(mandate)
        run = run_fund(
            ScriptedFundModel(universe=UNIVERSE, weights=env.expected),
            mandate,
            portfolio_id=portfolio_id,
            asof=ASOF,
            session=session,
            checkpointer=env.saver,
            store=env.store,
        )
        session.commit()
    assert {request["name"] for request in run.interrupt["action_requests"]} == {gate}
    return run.run_id


@pytest.mark.criterion("REQ-FUND-054")
@pytest.mark.asyncio
async def test_decisions_shows_four_candidate_rows_in_id_order(tui_env) -> None:
    """Validates fund.tui._views.decisions.DecisionsView: a rebalance gate lists all
    four candidates in id order with the same columns, with nothing selected and no
    row highlighted until the adviser moves into the table."""
    with tui_env.get_session() as session:
        candidate_set = observe.candidate_set(session, tui_env.run_id)
    app = _make_shell(tui_env)
    async with app.run_test(size=_SIZE) as pilot:
        view = await _open_decisions(app, pilot)
        view.select_run(tui_env.run_id)
        await pilot.pause()
        table = view.query_one("#decisions-candidates", DataTable)
        keys = [_row_key_at(table, row) for row in range(table.row_count)]
        rows = [table.get_row_at(row) for row in range(table.row_count)]
        cursor_shown = table.show_cursor
        pick = _rendered(view.query_one("#decisions-pick", Static))
        selected = view.selected_candidate_id
    assert keys == list(CANDIDATE_IDS)
    assert not cursor_shown
    assert selected is None
    assert "selected: none" in pick
    for row, candidate in zip(rows, candidate_set.candidates, strict=True):
        metrics = candidate.metrics
        assert len(row) == _CANDIDATE_COLUMN_COUNT
        assert row[:3] == [candidate.candidate_id, candidate.label, "● feasible"]
        assert row[3] == f"{metrics.annualized_volatility:.2%}"
        assert row[4] == f"{metrics.cvar_95:.2%}"
        assert row[5] == f"{metrics.largest_position:.2%}"
        assert row[6] == str(metrics.n_positions)
        assert row[7] == f"{metrics.turnover:.2%}"
        assert row[8] == "● passed"


@pytest.mark.criterion("REQ-FUND-054")
@pytest.mark.asyncio
async def test_approve_key_without_a_selected_candidate_is_refused(tui_env) -> None:
    """Validates fund.tui._mixins.decisions.DecisionsMixin._approve_candidate: ``a``
    on a rebalance gate with no candidate selected opens no confirm, sends nothing
    and says how to choose."""
    app = _make_shell(tui_env)
    async with app.run_test(size=_SIZE) as pilot:
        view = await _open_decisions(app, pilot)
        view.select_run(tui_env.run_id)
        view.query_one("#decisions-table", DataTable).focus()
        await pilot.pause()
        await pilot.press("a")
        await pilot.pause()
        assert not isinstance(app.screen, ConfirmScreen)
        assert app.last_worker is None
        assert "select a feasible candidate" in app.last_status
    with tui_env.get_session() as session:
        assert AgentRunRepository(session).get_run(tui_env.run_id).status == "paused"
    assert _approve_audit_rows(tui_env) == []


@pytest.mark.criterion("REQ-FUND-054")
@pytest.mark.asyncio
async def test_approve_key_opens_a_confirm_naming_the_candidate(tui_env) -> None:
    """Validates fund.tui._mixins.decisions.DecisionsMixin._approve_candidate: after
    a row is selected, ``a`` opens a confirm naming the candidate's id, label, weights
    and measures, and accepting it places exactly that candidate."""
    chosen = "min_risk"
    with tui_env.get_session() as session:
        candidate = observe.candidate_set(session, tui_env.run_id).candidate(chosen)
    app = _make_shell(tui_env)
    async with app.run_test(size=_SIZE) as pilot:
        view = await _open_decisions(app, pilot)
        view.select_run(tui_env.run_id)
        await pilot.pause()
        await _select_candidate_row(view, pilot, chosen)
        assert view.selected_candidate_id == chosen
        await pilot.press("a")
        await pilot.pause()
        assert isinstance(app.screen, ConfirmScreen)
        prompt = app.screen._prompt
        app.screen.query_one("#confirm-yes", Button).press()
        await pilot.pause()
        await app.last_worker.wait()
        await pilot.pause()
    assert prompt.startswith(f"Approve gate #{str(tui_env.run_id)[:8]}")
    assert f"{chosen} · {candidate.label}" in prompt
    for ticker, weight in candidate.weights.items():
        assert f"{ticker}: {weight:.4f}" in prompt
    assert f"volatility {candidate.metrics.annualized_volatility:.2%}" in prompt
    assert f"turnover {candidate.metrics.turnover:.2%}" in prompt
    assert MEAN_RISK not in prompt
    with tui_env.get_session() as session:
        run = AgentRunRepository(session).get_run(tui_env.run_id)
        assert run.status == "completed"
        assert run.weights == candidate.weights
    (row,) = _approve_audit_rows(tui_env)
    assert row.new_value["candidate_id"] == chosen


@pytest.mark.criterion("REQ-FUND-054")
@pytest.mark.asyncio
async def test_cancelled_confirm_resolves_nothing(tui_env) -> None:
    """Validates fund.tui._mixins.decisions.DecisionsMixin._approve_candidate:
    cancelling the approve confirm sends nothing and leaves the gate open."""
    app = _make_shell(tui_env)
    async with app.run_test(size=_SIZE) as pilot:
        view = await _open_decisions(app, pilot)
        view.select_run(tui_env.run_id)
        await pilot.pause()
        assert view.select_candidate(MEAN_RISK)
        app.action_decide_approve()
        await pilot.pause()
        assert isinstance(app.screen, ConfirmScreen)
        await pilot.press("escape")
        await pilot.pause()
        assert app.last_worker is None
        assert "cancelled" in app.last_status
    with tui_env.get_session() as session:
        assert AgentRunRepository(session).get_run(tui_env.run_id).status == "paused"
        assert session.query(PaperOrder).count() == 0
    assert _approve_audit_rows(tui_env) == []


@pytest.mark.criterion("REQ-FUND-054")
@pytest.mark.asyncio
async def test_infeasible_candidate_row_cannot_be_approved(
    tui_env, monkeypatch
) -> None:
    """Validates fund.tui._views.decisions.DecisionsView.select_candidate: an
    infeasible row shows its breach, cannot be selected, and ``a`` stays refused."""
    from _fund_fakes import mark_candidates_infeasible

    mark_candidates_infeasible(monkeypatch, "hrp")
    run_id = _seed_gate(tui_env, _PID_B, tui_env.expected)
    app = _make_shell(tui_env)
    async with app.run_test(size=_SIZE) as pilot:
        view = await _open_decisions(app, pilot)
        view.select_run(run_id)
        await pilot.pause()
        table = view.query_one("#decisions-candidates", DataTable)
        status = table.get_row_at(table.get_row_index("hrp"))[2]
        await _select_candidate_row(view, pilot, "hrp")
        assert view.selected_candidate_id is None
        pick = _rendered(view.query_one("#decisions-pick", Static))
        assert view.select_candidate("hrp") is False
        await pilot.press("a")
        await pilot.pause()
        assert not isinstance(app.screen, ConfirmScreen)
        assert app.last_worker is None
        assert "select a feasible candidate" in app.last_status
    assert status == "○ infeasible · test_breach"
    assert "cannot select hrp" in pick
    with tui_env.get_session() as session:
        assert AgentRunRepository(session).get_run(run_id).status == "paused"


@pytest.mark.criterion("REQ-FUND-054")
@pytest.mark.asyncio
@pytest.mark.parametrize("move", ["gate", "candidate_set", "run"])
async def test_candidate_selection_clears_when_the_gate_moves(
    tui_env, monkeypatch, move
) -> None:
    """Validates fund.tui._views.decisions.DecisionsView: a repaint of the same gate
    keeps the selection, and a new gate id, a new candidate set or another selected
    run clears it, so a selection never carries over to candidates the adviser did
    not see."""
    other_run = _seed_gate(tui_env, _PID_B, tui_env.expected) if move == "run" else None
    app = _make_shell(tui_env)
    async with app.run_test(size=_SIZE) as pilot:
        view = await _open_decisions(app, pilot)
        view.select_run(tui_env.run_id)
        await pilot.pause()
        assert view.select_candidate(MEAN_RISK)
        view.refresh_view()
        await pilot.pause()
        assert view.selected_candidate_id == MEAN_RISK

        if move == "gate":
            monkeypatch.setattr(observe, "live_gate_id", lambda *_a, **_k: "later")
        elif move == "candidate_set":
            with tui_env.get_session() as session:
                audit_candidate_set(session, tui_env.run_id, {"AAA": 0.5, "CCC": 0.5})
                session.commit()
        else:
            assert other_run is not None
            view.select_run(other_run)
            await pilot.pause()
            view.select_run(tui_env.run_id)
        view.refresh_view()
        await pilot.pause()

        assert view.selected_candidate_id is None
        app.action_decide_approve()
        await pilot.pause()
        assert not isinstance(app.screen, ConfirmScreen)
        assert app.last_worker is None


@pytest.mark.criterion("REQ-FUND-054")
@pytest.mark.asyncio
async def test_a_gate_payload_unlike_the_stored_set_blocks_the_approve(
    tui_env,
) -> None:
    """Validates fund.tui._views.decisions.DecisionsView.approve_refusal: when the
    run's stored set is not the one the gate was opened with, approve fails closed
    with a reason on screen, whatever is selected."""
    with tui_env.get_session() as session:
        audit_candidate_set(session, tui_env.run_id, {"AAA": 0.5, "CCC": 0.5})
        session.commit()
    app = _make_shell(tui_env)
    async with app.run_test(size=_SIZE) as pilot:
        view = await _open_decisions(app, pilot)
        view.select_run(tui_env.run_id)
        await pilot.pause()
        assert view.select_candidate(MEAN_RISK)
        app.action_decide_approve()
        await pilot.pause()
        assert not isinstance(app.screen, ConfirmScreen)
        assert app.last_worker is None
        assert "another candidate set" in app.last_status
        pick = _rendered(view.query_one("#decisions-pick", Static))
    assert "another candidate set" in pick


@pytest.mark.criterion("REQ-FUND-054")
@pytest.mark.asyncio
async def test_edit_seeds_from_the_selected_candidate(tui_env) -> None:
    """Validates fund.tui._mixins.decisions.DecisionsMixin.action_edit_decision:
    ``e`` opens the editor on the weights of the row the adviser selected."""
    from fund.tui.app import _parse_weights

    chosen = "risk_parity"
    with tui_env.get_session() as session:
        weights = observe.candidate_set(session, tui_env.run_id).candidate(chosen)
        expected = dict(weights.weights)
    app = _make_shell(tui_env)
    async with app.run_test(size=_SIZE) as pilot:
        view = await _open_decisions(app, pilot)
        view.select_run(tui_env.run_id)
        await pilot.pause()
        await _select_candidate_row(view, pilot, chosen)
        await pilot.press("e")
        await pilot.pause()
        assert isinstance(app.screen, OrderEditScreen)
        seeded = _parse_weights(app.screen.query_one("#edit-weights", Input).value)
    assert seeded.keys() == expected.keys()
    assert all(abs(seeded[k] - expected[k]) <= 1e-9 for k in expected)


@pytest.mark.criterion("REQ-FUND-054")
@pytest.mark.asyncio
async def test_edit_without_a_selected_candidate_is_refused(tui_env) -> None:
    """Validates fund.tui._mixins.decisions.DecisionsMixin.action_edit_decision: on
    a rebalance gate with no candidate selected ``e`` opens no editor and says to
    select a row first; nothing is seeded for the adviser."""
    app = _make_shell(tui_env)
    async with app.run_test(size=_SIZE) as pilot:
        view = await _open_decisions(app, pilot)
        view.select_run(tui_env.run_id)
        await pilot.pause()
        app.action_edit_decision()
        await pilot.pause()
        assert not isinstance(app.screen, OrderEditScreen)
        assert app.last_worker is None
        assert "select a candidate row first" in app.last_status


@pytest.mark.criterion("REQ-FUND-054")
@pytest.mark.asyncio
async def test_an_approve_is_not_sent_when_the_gate_moves_while_the_confirm_is_open(
    tui_env, monkeypatch
) -> None:
    """Validates fund.tui._mixins.decisions.DecisionsMixin._approve_candidate: a
    confirm accepted after the gate on screen moved sends nothing, since the adviser
    confirmed a gate that is no longer the one shown."""
    app = _make_shell(tui_env)
    async with app.run_test(size=_SIZE) as pilot:
        view = await _open_decisions(app, pilot)
        view.select_run(tui_env.run_id)
        await pilot.pause()
        assert view.select_candidate(MEAN_RISK)
        app.action_decide_approve()
        await pilot.pause()
        assert isinstance(app.screen, ConfirmScreen)

        monkeypatch.setattr(observe, "live_gate_id", lambda *_a, **_k: "later")
        view.refresh_view()  # what a poll tick does behind the open confirm
        app.screen.query_one("#confirm-yes", Button).press()
        await pilot.pause()

        assert app.last_worker is None
        assert "the gate changed while the confirm was open" in app.last_status
    with tui_env.get_session() as session:
        assert AgentRunRepository(session).get_run(tui_env.run_id).status == "paused"
    assert _approve_audit_rows(tui_env) == []


@pytest.mark.criterion("REQ-FUND-054")
@pytest.mark.asyncio
async def test_approve_at_a_gate_ahead_of_the_order_gate_takes_no_candidate(
    tui_env, monkeypatch
) -> None:
    """Validates fund.tui._mixins.decisions.DecisionsMixin._decide: a gate the
    mandate adds ahead of place_orders shows no candidates, and ``a`` approves it at
    once without a candidate id."""
    import fund.actions as actions_mod

    seen: list[tuple[str, str | None]] = []

    def _apply(decision, **kwargs):
        seen.append((decision, kwargs.get("candidate_id")))
        return SimpleNamespace(message=f"{decision} done")

    run_id = _seed_mandate_gate(tui_env, _PID_A, "risk_check")
    monkeypatch.setattr(actions_mod, "apply_action", _apply)
    app = _make_shell(tui_env)
    async with app.run_test(size=_SIZE) as pilot:
        view = await _open_decisions(app, pilot)
        view.select_run(run_id)
        await pilot.pause()
        rows = view.query_one("#decisions-candidates", DataTable).row_count
        assert view.select_candidate(MEAN_RISK) is False
        app.action_decide_approve()
        await pilot.pause()
        assert not isinstance(app.screen, ConfirmScreen)
        await app.last_worker.wait()
        await pilot.pause()
    assert "risk_check" in view.gate_text
    assert rows == 0
    assert seen == [("approve", None)]


# --- Mandate view: run-policy editor + guardrail override (T5) ----------------


def _seed_mandate_and_profile(env, *, band: str = "balanced") -> None:
    """Seed one portfolio's run-policy mandate + an active MiFID profile."""
    with env.get_session() as session:
        MandateRepository(session).upsert(make_mandate())
        MifidProfileRepository(session).add_version(
            portfolio_id=PORTFOLIO_ID,
            questionnaire={},
            constraint_set=make_constraint_set().model_dump(mode="json"),
            suitability={"band": band},
            store_key=settings.constraint_set_store_key,
        )
        session.commit()


async def _open_mandate(app, pilot) -> MandateView:
    """Switch the shell to the Mandate view and paint it."""
    await pilot.pause()
    app.query_one(ContentSwitcher).current = "view-mandate"
    app._refresh()
    await pilot.pause()
    return app.query_one("#view-mandate", MandateView)


@pytest.mark.asyncio
async def test_mandate_renders_run_policy_and_guardrails(shell_env) -> None:
    _seed_mandate_and_profile(shell_env)
    app = _make_shell(shell_env, portfolio_id=PORTFOLIO_ID)
    async with app.run_test(size=_SIZE) as pilot:
        view = await _open_mandate(app, pilot)
        assert view.query_one("#mandate-capital", Input).value == "100000"
        assert view.query_one("#mandate-drift", Input).value == "0.1"
        assert view.suitability_band == "balanced"
        assert view.query_one("#mandate-band", Select).value == "balanced"
        caps = str(view.query_one("#mandate-caps", Static).render())
        assert "ESG exclude" in caps


@pytest.mark.criterion("REQ-FUND-052")
@pytest.mark.asyncio
async def test_constraints_view_labels_settings_limits_and_saved_instructions(
    shell_env,
) -> None:
    """Validates fund.tui._views.mandate.MandateView: the view keyed ``mandate`` is
    titled "Constraints", its sections read as settings, risk limits and saved
    instructions, and the band line names a risk-limit band, not a suitability one."""
    _seed_mandate_and_profile(shell_env)
    app = _make_shell(shell_env, portfolio_id=PORTFOLIO_ID)
    async with app.run_test(size=_SIZE) as pilot:
        view = await _open_mandate(app, pilot)
        sections = [_rendered(label) for label in view.query(".mandate-section")]
        band = _rendered(view.query_one("#mandate-suitability", Static))

    assert view.view_title == "Constraints"
    assert sections == [
        "RUN SETTINGS",
        "RISK LIMITS (from your inputs)",
        "HITL GATES",
        "SAVED INSTRUCTIONS",
    ]
    assert band == "risk-limit band balanced (ceiling)"


def test_format_caps_labels_each_drawdown_tier_and_keeps_precision() -> None:
    from fund.tui.views import _format_caps

    # nu2 is the client's stated loss tolerance (the hard ceiling); nu3 is the 1.5x
    # absolute stop. Showing nu3 alone as "drawdown" overstated the ceiling by 50%.
    caps = _format_caps({"nu1": 0.075, "nu2": 0.15, "nu3": 0.225})

    assert "warn ≤7.5%" in caps
    assert "ceiling ≤15.0%" in caps
    assert "stop ≤22.5%" in caps
    assert "drawdown ≤" not in caps


def test_format_caps_skips_a_drawdown_tier_the_profile_lacks() -> None:
    from fund.tui.views import _format_caps

    caps = _format_caps({"nu2": 0.2})

    assert "ceiling ≤20.0%" in caps
    assert "warn" not in caps
    assert "stop" not in caps


@pytest.mark.asyncio
async def test_mandate_save_run_policy_persists_and_logs(shell_env) -> None:
    _seed_mandate_and_profile(shell_env)
    app = _make_shell(shell_env, portfolio_id=PORTFOLIO_ID)
    async with app.run_test(size=_SIZE) as pilot:
        view = await _open_mandate(app, pilot)
        view.query_one("#mandate-drift", Input).value = "0.25"
        app.action_save_mandate()
        await pilot.pause()
        worker = app.last_worker
        assert worker is not None
        await worker.wait()
        await pilot.pause()
        assert "settings updated" in app.last_status
    with shell_env.get_session() as session:
        reloaded = observe.get_mandate(session, PORTFOLIO_ID)
        assert reloaded.drift_l1_threshold == 0.25  # upsert persisted the edit
        rows = HumanAuditLogRepository(session).list_recent(action="mandate_edit")
        assert len(rows) == 1
        assert rows[0].override_flag is False
        assert rows[0].suitability_flag is False


@pytest.mark.asyncio
async def test_mandate_save_rejects_an_unbreachable_drift_threshold(shell_env) -> None:
    # `5` typed for "5%" exceeds the L1 maximum of 2: the trigger would never fire.
    _seed_mandate_and_profile(shell_env)
    app = _make_shell(shell_env, portfolio_id=PORTFOLIO_ID)
    async with app.run_test(size=_SIZE) as pilot:
        view = await _open_mandate(app, pilot)
        view.query_one("#mandate-drift", Input).value = "5"
        app.action_save_mandate()
        await pilot.pause()
        assert "invalid settings" in app.last_status
    with shell_env.get_session() as session:
        assert observe.get_mandate(session, PORTFOLIO_ID).drift_l1_threshold == 0.1
        assert HumanAuditLogRepository(session).list_recent(action="mandate_edit") == []


@pytest.mark.asyncio
async def test_mandate_invalid_capital_reports_on_status_line_without_crashing(
    shell_env,
) -> None:
    # pydantic's error text carries "[type=..., input_value=..., input_type=...]",
    # which a markup-parsing status line rejects (MarkupError) and kills the cockpit.
    _seed_mandate_and_profile(shell_env)
    app = _make_shell(shell_env, portfolio_id=PORTFOLIO_ID)
    async with app.run_test(size=_SIZE) as pilot:
        view = await _open_mandate(app, pilot)
        view.query_one("#mandate-capital", Input).value = "-5"
        app.action_save_mandate()
        await pilot.pause()
        assert app.last_status.startswith("invalid settings")
        shown = str(app.query_one("#status-bar", Static).render())
        assert shown == app.last_status  # the status line renders as plain text
        assert "capital" in shown  # the shared per-field summary names the field


@pytest.mark.asyncio
async def test_status_bar_renders_bracketed_text_verbatim(shell_env) -> None:
    app = _make_shell(shell_env)
    async with app.run_test(size=_SIZE) as pilot:
        await pilot.pause()
        message = "cash [5%] left; missing key [OLLAMA_API_KEY]; bad [/INST] tag"
        app._set_status(message)
        await pilot.pause()
        assert str(app.query_one("#status-bar", Static).render()) == message


@pytest.mark.asyncio
async def test_mandate_guardrail_override_out_of_band_flags_and_logs(shell_env) -> None:
    # Suitability ceiling is balanced; proposing aggressive sits out of band (flag it).
    _seed_mandate_and_profile(shell_env, band="balanced")
    app = _make_shell(shell_env, portfolio_id=PORTFOLIO_ID)
    async with app.run_test(size=_SIZE) as pilot:
        view = await _open_mandate(app, pilot)
        view.query_one("#mandate-band", Select).value = "aggressive"
        app.action_override_guardrail()
        await pilot.pause()
        worker = app.last_worker
        assert worker is not None
        await worker.wait()
        await pilot.pause()
        assert "⚠" in app.last_status
    with shell_env.get_session() as session:
        rows = HumanAuditLogRepository(session).list_recent(action="guardrail_override")
        assert len(rows) == 1
        assert rows[0].prev_value == "balanced"
        assert rows[0].new_value == "aggressive"
        assert rows[0].override_flag is True
        assert rows[0].suitability_flag is True
        # audit-only: the guardrail edit did not touch the persisted mandate.
        assert observe.get_mandate(session, PORTFOLIO_ID).drift_l1_threshold == 0.1


@pytest.mark.asyncio
async def test_mandate_guardrail_in_band_logs_without_flag(shell_env) -> None:
    # Proposing a more conservative band than the ceiling is always suitable.
    _seed_mandate_and_profile(shell_env, band="balanced")
    app = _make_shell(shell_env, portfolio_id=PORTFOLIO_ID)
    async with app.run_test(size=_SIZE) as pilot:
        view = await _open_mandate(app, pilot)
        view.query_one("#mandate-band", Select).value = "conservative"
        app.action_override_guardrail()
        await pilot.pause()
        await app.last_worker.wait()
        await pilot.pause()
    with shell_env.get_session() as session:
        rows = HumanAuditLogRepository(session).list_recent(action="guardrail_override")
        assert len(rows) == 1
        assert rows[0].override_flag is False
        assert rows[0].suitability_flag is False


@pytest.mark.asyncio
async def test_mandate_actions_inert_without_a_mandate(shell_env) -> None:
    # Fund-wide landing, nothing seeded: both mandate actions no-op with a hint.
    app = _make_shell(shell_env)  # fund-wide landing, no portfolio focused
    async with app.run_test(size=_SIZE) as pilot:
        await _open_mandate(app, pilot)
        app.action_save_mandate()
        await pilot.pause()
        assert app.last_worker is None
        assert "focus a portfolio" in app.last_status
        app.action_override_guardrail()
        await pilot.pause()
        assert app.last_worker is None
        assert "risk-limit band" in app.last_status


# --- Mandate gate checkboxes + remembered-directives list (T10) --------------


@pytest.mark.asyncio
async def test_mandate_gate_checkbox_toggles_hitl_gates(shell_env) -> None:
    _seed_mandate_and_profile(shell_env)
    app = _make_shell(shell_env, portfolio_id=PORTFOLIO_ID, config=_NO_BASELINE_GATES)
    async with app.run_test(size=_SIZE) as pilot:
        view = await _open_mandate(app, pilot)
        place = view.query_one("#gate-place-orders", Checkbox)
        assert place.value is True  # the default mandate gates place_orders
        assert place.disabled is False  # nothing else gates it, so the box is live
        save_profile = view.query_one("#gate-save-profile", Checkbox)
        assert save_profile.disabled is True  # always-on indicator, not toggleable
        assert save_profile.value is True
        place.value = False  # toggle the PM gate off
        app.action_save_mandate()
        await pilot.pause()
        worker = app.last_worker
        assert worker is not None
        await worker.wait()
        await pilot.pause()
        assert "settings updated" in app.last_status
    with shell_env.get_session() as session:
        reloaded = observe.get_mandate(session, PORTFOLIO_ID)
        assert reloaded.hitl_gates == ()  # the toggle persisted into the mandate


@pytest.mark.asyncio
async def test_mandate_remove_directive_drops_it_on_save(shell_env) -> None:
    with shell_env.get_session() as session:
        mandate = make_mandate().model_copy(
            update={"remembered_directives": ("Trim AAA", "Keep 5% cash")}
        )
        MandateRepository(session).upsert(mandate)
        session.commit()
    app = _make_shell(shell_env, portfolio_id=PORTFOLIO_ID)
    async with app.run_test(size=_SIZE) as pilot:
        view = await _open_mandate(app, pilot)
        listview = view.query_one("#mandate-directives", ListView)
        assert listview.children  # the two directives render
        assert view._directives == ["Trim AAA", "Keep 5% cash"]
        listview.index = 0
        view.action_remove_directive()
        await pilot.pause()
        assert view._directives == ["Keep 5% cash"]
        app.action_save_mandate()
        await pilot.pause()
        worker = app.last_worker
        assert worker is not None
        await worker.wait()
        await pilot.pause()
    with shell_env.get_session() as session:
        reloaded = observe.get_mandate(session, PORTFOLIO_ID)
        assert reloaded.remembered_directives == ("Keep 5% cash",)


@pytest.mark.asyncio
async def test_mandate_directive_with_bracket_sequences_renders_literally(
    shell_env,
) -> None:
    """A remembered steer typed by the adviser is data, never Textual markup."""
    directive = "cap energy [max=5%, hard] and never [/] trim"
    with shell_env.get_session() as session:
        mandate = make_mandate().model_copy(
            update={"remembered_directives": (directive,)}
        )
        MandateRepository(session).upsert(mandate)
        session.commit()
    app = _make_shell(shell_env, portfolio_id=PORTFOLIO_ID)
    async with app.run_test(size=_SIZE) as pilot:
        view = await _open_mandate(app, pilot)
        label = view.query_one("#mandate-directives", ListView).query_one(Label)
        assert str(label.render()) == directive


@pytest.mark.asyncio
async def test_poll_tick_keeps_unsaved_mandate_edits(shell_env) -> None:
    with shell_env.get_session() as session:
        mandate = make_mandate().model_copy(
            update={"remembered_directives": ("Trim AAA", "Keep 5% cash")}
        )
        MandateRepository(session).upsert(mandate)
        session.commit()
    app = _make_shell(shell_env, portfolio_id=PORTFOLIO_ID, config=_NO_BASELINE_GATES)
    async with app.run_test(size=_SIZE) as pilot:
        view = await _open_mandate(app, pilot)
        view.query_one("#mandate-drift", Input).value = "0.25"
        view.query_one("#gate-place-orders", Checkbox).value = False
        view.query_one("#mandate-directives", ListView).index = 0
        view.action_remove_directive()
        await pilot.pause()

        app._poll()  # the timer tick must not repaint over what the adviser typed
        await pilot.pause()

        assert view.query_one("#mandate-drift", Input).value == "0.25"
        assert view.query_one("#gate-place-orders", Checkbox).value is False
        assert view._directives == ["Keep 5% cash"]
        app.action_save_mandate()
        await pilot.pause()
        await app.last_worker.wait()
        await pilot.pause()
    with shell_env.get_session() as session:
        reloaded = observe.get_mandate(session, PORTFOLIO_ID)
        assert reloaded.drift_l1_threshold == 0.25
        assert reloaded.hitl_gates == ()
        assert reloaded.remembered_directives == ("Keep 5% cash",)


@pytest.mark.asyncio
async def test_poll_tick_keeps_picked_guardrail_band_so_override_is_flagged(
    shell_env,
) -> None:
    # The ceiling is balanced; the adviser picks aggressive and a tick lands before
    # ``o``. Repainting the ceiling over the pick would log balanced -> balanced with
    # no override flag, silently dropping the MiFID audit signal.
    _seed_mandate_and_profile(shell_env, band="balanced")
    app = _make_shell(shell_env, portfolio_id=PORTFOLIO_ID, config=_NO_BASELINE_GATES)
    async with app.run_test(size=_SIZE) as pilot:
        view = await _open_mandate(app, pilot)
        view.query_one("#mandate-band", Select).value = "aggressive"

        app._poll()
        await pilot.pause()

        assert view.proposed_band() == "aggressive"
        app.action_override_guardrail()
        await pilot.pause()
        await app.last_worker.wait()
        await pilot.pause()
    with shell_env.get_session() as session:
        rows = HumanAuditLogRepository(session).list_recent(action="guardrail_override")
        assert len(rows) == 1
        assert rows[0].new_value == "aggressive"
        assert rows[0].override_flag is True
        assert rows[0].suitability_flag is True


@pytest.mark.asyncio
async def test_poll_tick_still_repaints_an_untouched_mandate_view(shell_env) -> None:
    # The edit guard must not freeze the view: with nothing edited, an external change
    # to the stored mandate shows up on the next tick.
    _seed_mandate_and_profile(shell_env)
    app = _make_shell(shell_env, portfolio_id=PORTFOLIO_ID, config=_NO_BASELINE_GATES)
    async with app.run_test(size=_SIZE) as pilot:
        view = await _open_mandate(app, pilot)
        assert view.query_one("#mandate-drift", Input).value == "0.1"
        with shell_env.get_session() as session:
            MandateRepository(session).upsert(
                make_mandate().model_copy(update={"drift_l1_threshold": 0.3})
            )
            session.commit()

        app._poll()
        await pilot.pause()

        assert view.query_one("#mandate-drift", Input).value == "0.3"


@pytest.mark.asyncio
async def test_mandate_edits_reset_when_the_focused_portfolio_changes(
    shell_env,
) -> None:
    # An explicit refocus (not a timer tick) repaints even a dirty editor: stale
    # inputs from portfolio A must never be saved against portfolio B.
    _seed_mandate_and_profile(shell_env)
    app = _make_shell(shell_env, portfolio_id=PORTFOLIO_ID)
    async with app.run_test(size=_SIZE) as pilot:
        view = await _open_mandate(app, pilot)
        view.query_one("#mandate-drift", Input).value = "0.25"

        app.focus_portfolio(_PID_B)
        await pilot.pause()

        assert view.query_one("#mandate-drift", Input).value == ""


# --- Mandate polling must not repaint over unsaved edits ----------------------

_FAST_POLL = 0.2
_SETTLE = 0.9  # several poll ticks at _FAST_POLL


@pytest.mark.asyncio
async def test_mandate_poll_keeps_unsaved_run_policy_edit(shell_env) -> None:
    _seed_mandate_and_profile(shell_env)
    app = _make_shell(
        shell_env,
        portfolio_id=PORTFOLIO_ID,
        poll_interval=_FAST_POLL,
        config=_NO_BASELINE_GATES,
    )
    async with app.run_test(size=_SIZE) as pilot:
        view = await _open_mandate(app, pilot)
        view.query_one("#mandate-drift", Input).value = "0.25"
        view.query_one("#gate-place-orders", Checkbox).value = False
        await pilot.pause(_SETTLE)
        assert view.query_one("#mandate-drift", Input).value == "0.25"
        assert view.query_one("#gate-place-orders", Checkbox).value is False
        proposed = view.proposed_mandate()
        assert proposed.drift_l1_threshold == 0.25
        assert proposed.hitl_gates == ()
        app.action_save_mandate()
        await pilot.pause()
        await app.last_worker.wait()
        await pilot.pause()
    with shell_env.get_session() as session:
        assert observe.get_mandate(session, PORTFOLIO_ID).drift_l1_threshold == 0.25


@pytest.mark.asyncio
async def test_mandate_poll_keeps_unsaved_band_pick_for_override(shell_env) -> None:
    _seed_mandate_and_profile(shell_env, band="balanced")
    app = _make_shell(shell_env, portfolio_id=PORTFOLIO_ID, poll_interval=_FAST_POLL)
    async with app.run_test(size=_SIZE) as pilot:
        view = await _open_mandate(app, pilot)
        view.query_one("#mandate-band", Select).value = "aggressive"
        await pilot.pause(_SETTLE)
        assert view.proposed_band() == "aggressive"
        app.action_override_guardrail()
        await pilot.pause()
        await app.last_worker.wait()
        await pilot.pause()
    with shell_env.get_session() as session:
        rows = HumanAuditLogRepository(session).list_recent(action="guardrail_override")
        assert len(rows) == 1
        assert rows[0].prev_value == "balanced"
        assert rows[0].new_value == "aggressive"
        assert rows[0].override_flag is True


@pytest.mark.asyncio
async def test_mandate_poll_keeps_removed_directive_removed(shell_env) -> None:
    with shell_env.get_session() as session:
        mandate = make_mandate().model_copy(
            update={"remembered_directives": ("Trim AAA", "Keep 5% cash")}
        )
        MandateRepository(session).upsert(mandate)
        session.commit()
    app = _make_shell(shell_env, portfolio_id=PORTFOLIO_ID, poll_interval=_FAST_POLL)
    async with app.run_test(size=_SIZE) as pilot:
        view = await _open_mandate(app, pilot)
        view.query_one("#mandate-directives", ListView).index = 0
        view.action_remove_directive()
        await pilot.pause(_SETTLE)
        assert view._directives == ["Keep 5% cash"]
        assert view.proposed_mandate().remembered_directives == ("Keep 5% cash",)


@pytest.mark.asyncio
async def test_mandate_poll_still_repaints_fields_the_user_did_not_edit(
    shell_env,
) -> None:
    """Only a dirty field is protected: an external change to a clean field lands."""
    _seed_mandate_and_profile(shell_env)
    app = _make_shell(shell_env, portfolio_id=PORTFOLIO_ID, poll_interval=_FAST_POLL)
    async with app.run_test(size=_SIZE) as pilot:
        view = await _open_mandate(app, pilot)
        view.query_one("#mandate-benchmark", Input).value = "SPY"  # unsaved edit
        with shell_env.get_session() as session:
            external = observe.get_mandate(session, PORTFOLIO_ID).model_copy(
                update={"drift_l1_threshold": 0.3}
            )
            MandateRepository(session).upsert(external)
            session.commit()
        await pilot.pause(_SETTLE)
        assert view.query_one("#mandate-drift", Input).value == "0.3"
        assert view.query_one("#mandate-benchmark", Input).value == "SPY"


@pytest.mark.asyncio
async def test_mandate_saved_field_is_released_even_if_typed_text_is_not_canonical(
    shell_env,
) -> None:
    """A save lands the typed value, but the persisted rendering can differ from the
    typed text (``0.20`` is stored as ``0.2``). The field must still be released, or
    an external change never reaches it and a later save overwrites that change."""
    _seed_mandate_and_profile(shell_env)
    app = _make_shell(shell_env, portfolio_id=PORTFOLIO_ID, poll_interval=_FAST_POLL)
    async with app.run_test(size=_SIZE) as pilot:
        view = await _open_mandate(app, pilot)
        drift = view.query_one("#mandate-drift", Input)
        drift.value = "0.20"
        app.action_save_mandate()
        await pilot.pause()
        await app.last_worker.wait()
        await pilot.pause(_SETTLE)
        assert drift.value == "0.2"
        with shell_env.get_session() as session:
            external = observe.get_mandate(session, PORTFOLIO_ID).model_copy(
                update={"drift_l1_threshold": 0.3}
            )
            MandateRepository(session).upsert(external)
            session.commit()
        await pilot.pause(_SETTLE)
        assert drift.value == "0.3"


@pytest.mark.asyncio
async def test_mandate_save_ack_keeps_text_typed_while_the_save_was_in_flight(
    shell_env,
) -> None:
    """Only the fields still holding the submitted value are released: a keystroke
    typed between ctrl+s and the commit acknowledgement must not be repainted away."""
    _seed_mandate_and_profile(shell_env)
    app = _make_shell(shell_env, portfolio_id=PORTFOLIO_ID, poll_interval=_FAST_POLL)
    async with app.run_test(size=_SIZE) as pilot:
        view = await _open_mandate(app, pilot)
        drift = view.query_one("#mandate-drift", Input)
        capital = view.query_one("#mandate-capital", Input)
        drift.value = "0.20"
        capital.value = "250000"
        submitted = view.proposed_mandate()
        drift.value = "0.205"
        view.mark_saved(submitted)
        assert "capital" not in view._painted  # still the submitted value: released
        assert "drift" in view._painted  # typed again since: still guarded
        await pilot.pause(_SETTLE)
        assert drift.value == "0.205"


@pytest.mark.asyncio
async def test_mandate_edit_made_after_a_save_is_still_protected(shell_env) -> None:
    """Releasing the saved fields must not make the next edit vulnerable again."""
    _seed_mandate_and_profile(shell_env)
    app = _make_shell(shell_env, portfolio_id=PORTFOLIO_ID, poll_interval=_FAST_POLL)
    async with app.run_test(size=_SIZE) as pilot:
        view = await _open_mandate(app, pilot)
        drift = view.query_one("#mandate-drift", Input)
        drift.value = "0.20"
        app.action_save_mandate()
        await pilot.pause()
        await app.last_worker.wait()
        await pilot.pause(_SETTLE)
        drift.value = "0.35"
        await pilot.pause(_SETTLE)
        assert drift.value == "0.35"


# --- Mandate view: the eligible-tickers allowlist field -----------------------


def _seed_mandate_with_allowlist(env, *tickers: str) -> None:
    with env.get_session() as session:
        MandateRepository(session).upsert(
            make_mandate().model_copy(update={"eligible_tickers": tuple(tickers)})
        )
        session.commit()


async def _save_mandate(app, pilot) -> None:
    app.action_save_mandate()
    await pilot.pause()
    await app.last_worker.wait()
    await pilot.pause()


def _stored_allowlist(env) -> tuple[str, ...]:
    with env.get_session() as session:
        mandate = observe.get_mandate(session, PORTFOLIO_ID)
        assert mandate is not None
        return mandate.eligible_tickers


@pytest.mark.asyncio
async def test_mandate_eligible_field_shows_the_persisted_allowlist(shell_env) -> None:
    _seed_mandate_with_allowlist(shell_env, "VWCE.DE", "IBGS.L")
    app = _make_shell(shell_env, portfolio_id=PORTFOLIO_ID)
    async with app.run_test(size=_SIZE) as pilot:
        view = await _open_mandate(app, pilot)

        field = view.query_one("#mandate-eligible", Input)

        assert field.value == "VWCE.DE, IBGS.L"
        assert field.placeholder == "eligible tickers (comma-separated)"


@pytest.mark.asyncio
async def test_mandate_eligible_field_is_empty_for_an_unrestricted_mandate(
    shell_env,
) -> None:
    _seed_mandate_and_profile(shell_env)
    app = _make_shell(shell_env, portfolio_id=PORTFOLIO_ID)
    async with app.run_test(size=_SIZE) as pilot:
        view = await _open_mandate(app, pilot)

        assert view.query_one("#mandate-eligible", Input).value == ""


@pytest.mark.asyncio
async def test_mandate_eligible_edit_saves_normalised_through_the_audited_path(
    shell_env,
) -> None:
    _seed_mandate_and_profile(shell_env)
    app = _make_shell(shell_env, portfolio_id=PORTFOLIO_ID)
    async with app.run_test(size=_SIZE) as pilot:
        view = await _open_mandate(app, pilot)
        view.query_one("#mandate-eligible", Input).value = "vwce.de, ibgs.l  AAA,,"

        await _save_mandate(app, pilot)

    assert _stored_allowlist(shell_env) == ("VWCE.DE", "IBGS.L", "AAA")
    with shell_env.get_session() as session:
        (row,) = HumanAuditLogRepository(session).list_recent(action="mandate_edit")
        assert row.new_value["eligible_tickers"] == ["VWCE.DE", "IBGS.L", "AAA"]


@pytest.mark.asyncio
async def test_mandate_blank_eligible_field_clears_the_allowlist(shell_env) -> None:
    _seed_mandate_with_allowlist(shell_env, "AAA", "BBB")
    app = _make_shell(shell_env, portfolio_id=PORTFOLIO_ID)
    async with app.run_test(size=_SIZE) as pilot:
        view = await _open_mandate(app, pilot)
        view.query_one("#mandate-eligible", Input).value = "  "

        await _save_mandate(app, pilot)

    assert _stored_allowlist(shell_env) == ()


@pytest.mark.asyncio
async def test_mandate_eligible_entry_over_the_width_limit_saves_nothing(
    shell_env,
) -> None:
    _seed_mandate_with_allowlist(shell_env, "AAA")
    app = _make_shell(shell_env, portfolio_id=PORTFOLIO_ID)
    async with app.run_test(size=_SIZE) as pilot:
        view = await _open_mandate(app, pilot)
        view.query_one("#mandate-eligible", Input).value = "A" * 33
        app.action_save_mandate()
        await pilot.pause()

        assert app.last_status.startswith("invalid settings")
        assert "eligible_tickers" in app.last_status

    assert _stored_allowlist(shell_env) == ("AAA",)
    with shell_env.get_session() as session:
        assert HumanAuditLogRepository(session).list_recent(action="mandate_edit") == []


@pytest.mark.asyncio
async def test_mandate_save_reports_the_unpriced_eligible_ticker_in_the_status_bar(
    shell_env,
) -> None:
    _seed_mandate_and_profile(shell_env)
    app = _make_shell(shell_env, portfolio_id=PORTFOLIO_ID)
    async with app.run_test(size=_SIZE) as pilot:
        view = await _open_mandate(app, pilot)
        view.query_one("#mandate-eligible", Input).value = "NEWETF.L"

        await _save_mandate(app, pilot)

        assert "warning" in app.last_status
        assert "NEWETF.L" in app.last_status
        shown = app.query_one("#status-bar", Static).visual.plain
        assert "NEWETF.L" in shown


@pytest.mark.asyncio
async def test_mandate_poll_keeps_an_unsaved_eligible_edit(shell_env) -> None:
    _seed_mandate_with_allowlist(shell_env, "AAA")
    app = _make_shell(shell_env, portfolio_id=PORTFOLIO_ID, poll_interval=_FAST_POLL)
    async with app.run_test(size=_SIZE) as pilot:
        view = await _open_mandate(app, pilot)
        field = view.query_one("#mandate-eligible", Input)
        field.value = "AAA, BBB"

        await pilot.pause(_SETTLE)
        app._poll()
        await pilot.pause()

        assert field.value == "AAA, BBB"
        assert view.proposed_mandate().eligible_tickers == ("AAA", "BBB")


@pytest.mark.asyncio
async def test_mandate_save_ack_releases_the_eligible_field_it_persisted(
    shell_env,
) -> None:
    _seed_mandate_with_allowlist(shell_env, "AAA")
    app = _make_shell(shell_env, portfolio_id=PORTFOLIO_ID)
    async with app.run_test(size=_SIZE) as pilot:
        view = await _open_mandate(app, pilot)
        view.query_one("#mandate-eligible", Input).value = "aaa,  bbb"
        assert "eligible" in view._painted

        view.mark_saved(view.proposed_mandate())

        assert "eligible" not in view._painted


@pytest.mark.asyncio
async def test_mandate_saved_eligible_edit_is_released_so_external_changes_show(
    shell_env,
) -> None:
    _seed_mandate_with_allowlist(shell_env, "AAA")
    app = _make_shell(shell_env, portfolio_id=PORTFOLIO_ID, poll_interval=_FAST_POLL)
    async with app.run_test(size=_SIZE) as pilot:
        view = await _open_mandate(app, pilot)
        field = view.query_one("#mandate-eligible", Input)
        field.value = "aaa,bbb"
        await _save_mandate(app, pilot)
        await pilot.pause(_SETTLE)
        assert field.value == "AAA, BBB"

        with shell_env.get_session() as session:
            external = observe.get_mandate(session, PORTFOLIO_ID).model_copy(
                update={"eligible_tickers": ("CCC",)}
            )
            MandateRepository(session).upsert(external)
            session.commit()
        await pilot.pause(_SETTLE)

        assert field.value == "CCC"


@pytest.mark.asyncio
async def test_mandate_unsaved_eligible_edit_does_not_leak_to_another_portfolio(
    shell_env,
) -> None:
    with shell_env.get_session() as session:
        MandateRepository(session).upsert(make_mandate(_PID_A))
        MandateRepository(session).upsert(make_mandate(_PID_B))
        session.commit()
    app = _make_shell(shell_env, portfolio_id=_PID_A)
    async with app.run_test(size=_SIZE) as pilot:
        view = await _open_mandate(app, pilot)
        view.query_one("#mandate-eligible", Input).value = "AAA"
        app.focus_portfolio(_PID_B)
        await pilot.pause()

        assert view.query_one("#mandate-eligible", Input).value == ""


# --- Posture view: fund roster + fund strip + focused detail (T6) -------------

_PID_C = uuid.UUID("cccc0003-0000-4000-8000-000000000003")


async def _open_posture(app, pilot) -> PostureView:
    """Switch the shell to the Posture view and paint its roster + detail."""
    await pilot.pause()
    app.query_one(ContentSwitcher).current = "view-posture"
    app._refresh()
    await pilot.pause()
    return app.query_one("#view-posture", PostureView)


def _seed_run(session, pid, *, seed: int, status: str | None = None):
    """Create one run for ``pid``; optionally flip it to a terminal/paused status."""
    repo = AgentRunRepository(session)
    run = repo.create_run(
        portfolio_id=pid,
        asof=date(2026, 1, 2),
        seed=seed,
        universe=[],
        optimizer_config={},
    )
    if status == "paused":
        repo.mark_paused(run.id)
    elif status == "responded":
        repo.mark_responded(run.id)
    return run


def test_posture_health_tiers() -> None:
    from fund.tui.views import _posture_health

    # In-band drift → ok; at/above the mandate threshold → warn; a failed/blocked
    # latest run → breach (dot + label, so two tiers sharing ● still read apart).
    assert _posture_health(0.05, 0.1, "completed") == ("●", "ok")
    assert _posture_health(0.2, 0.1, "completed") == ("◐", "warn")
    assert _posture_health(0.0, None, "incomplete") == ("●", "breach")
    assert _posture_health(0.0, 0.1, "running") == ("●", "ok")


def test_responded_run_badges_as_awaiting() -> None:
    """A barge-in that re-gated (status ``"responded"``) reads as awaiting on both the
    roster glyph and the fund strip, exactly like a plain ``"paused"`` gate."""
    import uuid

    from fund.tui.views import _fund_strip, _RosterRow, _run_glyph

    assert _run_glyph("responded") == _run_glyph("paused") == "⏸"

    rows = [
        _RosterRow(uuid.uuid4(), "paused", "⏸", "●", "ok"),
        _RosterRow(uuid.uuid4(), "responded", "⏸", "●", "ok"),
        _RosterRow(uuid.uuid4(), "completed", "✓", "●", "ok"),
    ]
    assert "⏸2 awaiting" in _fund_strip(rows)


@pytest.mark.asyncio
async def test_header_glyph_reads_responded_run_as_awaiting(shell_env) -> None:
    with shell_env.get_session() as session:
        _seed_run(session, _PID_A, seed=1, status="responded")
        session.commit()

    app = _make_shell(shell_env, portfolio_id=_PID_A)
    async with app.run_test(size=_SIZE):
        assert app._run_state_glyph() == "⏸ awaiting"


@pytest.mark.asyncio
async def test_posture_roster_lists_portfolios_and_aggregates(shell_env) -> None:
    # Two portfolios surface via their runs: one pending (running), one paused
    # (awaiting). The roster lists both; the fund strip aggregates the counts.
    with shell_env.get_session() as session:
        _seed_run(session, _PID_A, seed=1)  # pending → running
        _seed_run(session, _PID_B, seed=2, status="paused")  # awaiting
        session.commit()

    app = _make_shell(shell_env)  # fund-wide landing
    async with app.run_test(size=_SIZE) as pilot:
        view = await _open_posture(app, pilot)
        assert view.query_one("#posture-roster", DataTable).row_count == 2
        strip = str(view.query_one("#posture-strip", Static).render())
        assert "2 pf" in strip
        assert "1 awaiting" in strip
        assert "1 running" in strip


@pytest.mark.asyncio
async def test_posture_roster_degrades_one_unreadable_portfolio(shell_env) -> None:
    # One stored mandate that no longer validates must not blank the whole control
    # tower: the healthy portfolio keeps its row and the broken one reads as an error.
    from portopt_db.models import PortfolioMandate as PortfolioMandateModel

    with shell_env.get_session() as session:
        _seed_run(session, _PID_A, seed=1, status="paused")
        _seed_run(session, _PID_B, seed=2)
        session.add(
            PortfolioMandateModel(
                portfolio_id=_PID_B,
                base_currency="EUR",
                capital=1000.0,
                drift_l1_threshold=0.1,
                mandate={"not": "a mandate"},
                status="active",
            )
        )
        session.commit()

    app = _make_shell(shell_env)
    async with app.run_test(size=_SIZE) as pilot:
        view = await _open_posture(app, pilot)
        table = view.query_one("#posture-roster", DataTable)
        assert table.row_count == 2
        health = {
            table.get_row_at(i)[0]: str(table.get_row_at(i)[2])
            for i in range(table.row_count)
        }
        assert "error" in health[_PID_B.hex[:8]]
        assert "ok" in health[_PID_A.hex[:8]]
        strip = str(view.query_one("#posture-strip", Static).render())
        assert "2 pf" in strip
        assert "1 awaiting" in strip  # the healthy gate is still counted
        assert "?1 error" in strip  # the unreadable portfolio is not silently dropped


@pytest.mark.asyncio
async def test_posture_empty_portfolio_shows_profile_hint(shell_env) -> None:
    # A portfolio with a mandate but no runs: roster lists it; focusing shows the
    # "no runs yet · p profile to start" empty-state in the detail pane.
    with shell_env.get_session() as session:
        MandateRepository(session).upsert(make_mandate(_PID_C))
        session.commit()

    app = _make_shell(shell_env, portfolio_id=_PID_C)  # launched focused
    async with app.run_test(size=_SIZE) as pilot:
        view = await _open_posture(app, pilot)
        assert view.query_one("#posture-roster", DataTable).row_count == 1
        assert "no runs yet" in view.detail_text
        assert "p inputs to start" in view.detail_text


@pytest.mark.asyncio
async def test_posture_poll_reads_only_the_latest_run(shell_env, monkeypatch) -> None:
    # The roster, the focused detail and the header glyph each need only the newest
    # run's status, so a 2s tick must not load a portfolio's whole run history.
    with shell_env.get_session() as session:
        for seed in range(3):
            _seed_run(session, _PID_A, seed=seed)
        session.commit()

    rows_read: list[int] = []
    real = observe.list_portfolio_runs

    def spy(session, portfolio_id, **kwargs):
        runs = real(session, portfolio_id, **kwargs)
        rows_read.append(len(runs))
        return runs

    monkeypatch.setattr(observe, "list_portfolio_runs", spy)

    app = _make_shell(shell_env, portfolio_id=_PID_A)
    async with app.run_test(size=_SIZE) as pilot:
        view = await _open_posture(app, pilot)
        assert "ACTIVE RUN" in view.detail_text
        assert app._run_state_glyph() == "▶ running"

    assert rows_read
    assert max(rows_read) == 1


@pytest.mark.asyncio
async def test_posture_roster_selection_focuses_and_reveals_detail(shell_env) -> None:
    # Selecting a roster row sets the header context (focuses that portfolio) and
    # reveals its detail — proving the launchpad wiring through the shell seam.
    with shell_env.get_session() as session:
        _seed_run(session, _PID_A, seed=1)
        session.commit()

    app = _make_shell(shell_env)  # fund-wide landing (nothing focused yet)
    async with app.run_test(size=_SIZE) as pilot:
        view = await _open_posture(app, pilot)
        assert app._portfolio_id is None
        table = view.query_one("#posture-roster", DataTable)
        table.focus()
        table.move_cursor(row=0)
        await pilot.pause()
        await pilot.press("enter")
        await pilot.pause()
        assert app._portfolio_id == _PID_A  # header context set from the roster
        assert "ACTIVE RUN" in view.detail_text  # detail revealed for the focus


@pytest.mark.asyncio
async def test_posture_roster_keeps_cursor_on_selected_row_across_repaints(
    shell_env,
) -> None:
    # The roster is repainted on every poll tick and on every focus change; a repaint
    # must not snap the highlight back to row 0 while the shell is focused on row 2.
    with shell_env.get_session() as session:
        _seed_run(session, _PID_A, seed=1)
        _seed_run(session, _PID_B, seed=2)
        _seed_run(session, _PID_C, seed=3)
        session.commit()

    app = _make_shell(shell_env)
    async with app.run_test(size=_SIZE) as pilot:
        view = await _open_posture(app, pilot)
        table = view.query_one("#posture-roster", DataTable)
        table.focus()
        table.move_cursor(row=2)
        await pilot.pause()

        app._refresh()  # a poll tick landing between the arrow keys and Enter
        await pilot.pause()
        assert table.cursor_row == 2

        await pilot.press("enter")
        await pilot.pause()
        assert app._portfolio_id == _PID_C
        assert table.cursor_row == 2  # highlight still on the focused portfolio

        await pilot.press("enter")  # a repeated Enter re-focuses the same row
        await pilot.pause()
        assert app._portfolio_id == _PID_C


# --- Onboarding + drive flows: questionnaire → profiler → run → approve (T7) ---

_PID_NEW = uuid.UUID("dddd0004-0000-4000-8000-000000000004")


def _fill_questionnaire(screen, answers, *, capital: str) -> None:
    """Populate the questionnaire widgets from a ``MiFIDAnswers`` (+ capital)."""
    screen.query_one("#q-capital", Input).value = capital
    screen.query_one("#q-base-currency", Input).value = answers.base_currency
    screen.query_one("#q-knowledge", Select).value = answers.knowledge.level.value
    screen.query_one("#q-max-loss", Input).value = str(
        answers.capacity.max_1yr_loss_pct
    )
    screen.query_one("#q-buffer", Input).value = str(answers.capacity.buffer_months)
    screen.query_one("#q-goal", Select).value = answers.objectives.goal.value
    screen.query_one("#q-horizon", Select).value = answers.objectives.horizon.value
    screen.query_one("#q-likert", Input).value = ",".join(
        str(item) for item in answers.objectives.likert_items
    )
    screen.query_one(
        "#q-loss-reaction", Select
    ).value = answers.objectives.loss_reaction.value


@pytest.fixture
def onboard_env(tmp_path):
    """A seeded price panel + shared LangGraph handles for the full onboard cycle.

    Unlike ``tui_env`` nothing is pre-seeded beyond prices: the new portfolio, its
    mandate, and its active ``ConstraintSet`` are all created *through the TUI* (the
    profiler's approve caches the set the subsequent run resolves).
    """
    engine = threaded_sqlite_engine(tmp_path / "onboard.db")
    session_local = sessionmaker(bind=engine, autoflush=False, expire_on_commit=False)
    saver = MemorySaver()
    store = InMemoryStore()

    @contextmanager
    def get_session():
        session = session_local()
        try:
            yield session
        finally:
            session.close()

    from _fund_fakes import seed_panel
    from _profiler_fakes import make_answers

    from fund.agents.profiler import build_constraint_set

    with get_session() as session:
        seed_panel(session)
        session.commit()
    # The allocator optimises under the ConstraintSet the TUI's profiler step will
    # derive from these answers, not the stock one.
    onboarded = build_constraint_set(make_answers(), portfolio_id=str(_PID_NEW))
    with get_session() as session:
        expected = expected_weights(session, onboarded)

    pool = _FakePool()
    yield SimpleNamespace(
        get_session=get_session,
        persistence=SimpleNamespace(saver=saver, store=store, pool=pool),
        model_factory=lambda: None,
        expected=expected,
        saver=saver,
        store=store,
        pool=pool,
    )
    engine.dispose()


@pytest.mark.asyncio
async def test_questionnaire_builds_typed_answers(shell_env) -> None:
    from _profiler_fakes import make_answers

    answers = make_answers()
    app = _make_shell(shell_env)
    async with app.run_test(size=_SIZE) as pilot:
        await pilot.pause()
        screen = QuestionnaireScreen(ask_capital=True)
        app.push_screen(screen)
        await pilot.pause()
        _fill_questionnaire(screen, answers, capital="100000")
        submission = screen.build_submission()
    assert submission.capital == Decimal("100000")
    assert submission.answers.base_currency == "EUR"
    assert submission.answers.objectives.goal == answers.objectives.goal
    assert submission.answers.objectives.likert_items == answers.objectives.likert_items


@pytest.mark.asyncio
async def test_questionnaire_rejects_non_positive_capital(shell_env) -> None:
    """Non-positive capital is rejected inline, so the modal and its answers stay."""
    from _profiler_fakes import make_answers

    answers = make_answers()
    app = _make_shell(shell_env)
    async with app.run_test(size=_SIZE) as pilot:
        await pilot.pause()
        screen = QuestionnaireScreen(ask_capital=True)
        app.push_screen(screen)
        await pilot.pause()
        _fill_questionnaire(screen, answers, capital="-5000")
        with pytest.raises(ValueError, match="positive"):
            screen.build_submission()
        # _submit surfaces it inline and does NOT dismiss — the answers are preserved.
        screen._submit()
        await pilot.pause()
        assert isinstance(app.screen, QuestionnaireScreen)


_TOLERANCE_FIELD = "#q-esg-lookthrough"


async def _open_filled_questionnaire(app, pilot):
    """Push a questionnaire pre-filled with valid, exclusion-free answers."""
    from _profiler_fakes import make_answers

    await pilot.pause()
    screen = QuestionnaireScreen(ask_capital=True)
    app.push_screen(screen)
    await pilot.pause()
    _fill_questionnaire(screen, make_answers(), capital="100000")
    return screen


async def _exclude(screen, pilot, *sectors: str) -> None:
    """Tick sectors in the ESG list the way a user does, firing its change event."""
    esg = screen.query_one("#q-esg", SelectionList)
    for sector in sectors:
        esg.select(sector)
    await pilot.pause()


async def _focus_and_settle(pilot, widget) -> None:
    """Focus a widget and wait until the scroll that brings it into view has landed.

    Textual scrolls a newly focused widget in only after the next refresh and animates
    the move, so ``pilot.pause()`` alone can return before the scroll starts or while
    it is mid-flight. Waiting for the animator, then for the queue to drain again,
    makes the offset a test reads the settled one, on a slow runner as well.
    """
    widget.focus()
    await pilot.pause()
    await pilot.wait_for_scheduled_animations()
    await pilot.pause()


@pytest.mark.criterion("REQ-FUND-052")
@pytest.mark.asyncio
async def test_questionnaire_is_titled_optimisation_inputs_with_optional_sectors(
    shell_env,
) -> None:
    """Validates fund.tui.questionnaire.QuestionnaireScreen.compose: the form is
    titled "Optimisation inputs", the ESG list carries an explicit optional label,
    and a form with no sector ticked still validates with nothing excluded."""
    app = _make_shell(shell_env)
    async with app.run_test(size=_SIZE) as pilot:
        screen = await _open_filled_questionnaire(app, pilot)
        title = _rendered(screen.query_one(".q-title", Label))
        esg_label = _rendered(screen.query_one("#q-esg-label", Label))
        answers = screen.build_submission().answers

    assert title == "Optimisation inputs"
    assert esg_label == "Sectors to exclude (optional)"
    assert answers.esg.exclusions == ()


@pytest.mark.criterion("REQ-FUND-055")
@pytest.mark.asyncio
async def test_questionnaire_submits_with_no_sector_excluded(shell_env) -> None:
    """Validates fund.tui.questionnaire.QuestionnaireScreen._submit: Submit with no
    sector ticked dismisses the form with complete answers that map to no ESG block
    and no flag."""
    from _profiler_fakes import make_answers

    from fund.agents.profiler import run_mapping

    submitted: list[object] = []
    app = _make_shell(shell_env)
    async with app.run_test(size=_SIZE) as pilot:
        await pilot.pause()
        screen = QuestionnaireScreen(ask_capital=True)
        app.push_screen(screen, submitted.append)
        await pilot.pause()
        _fill_questionnaire(screen, make_answers(), capital="100000")
        await pilot.click("#q-submit")
        await pilot.pause()
        still_open = isinstance(app.screen, QuestionnaireScreen)

    assert not still_open
    [submission] = submitted
    assert isinstance(submission, OnboardingSubmission)
    assert submission.answers.esg.exclusions == ()
    assert submission.answers.unanswered == ()
    constraint_set, suitability = run_mapping(submission.answers, portfolio_id="pf-1")
    assert constraint_set.esg.exclusions == ()
    assert suitability.inconsistency_flags == ()


@pytest.mark.asyncio
async def test_questionnaire_tolerance_field_follows_the_sector_selection(
    shell_env,
) -> None:
    app = _make_shell(shell_env)
    async with app.run_test(size=_SIZE) as pilot:
        screen = await _open_filled_questionnaire(app, pilot)
        field = screen.query_one(_TOLERANCE_FIELD, Input)
        assert field.display is False  # nothing excluded, nothing to tolerate

        await _exclude(screen, pilot, "energy")
        assert field.display is True
        assert "excluded sector" in field.placeholder
        assert "%" in field.placeholder

        await _exclude(screen, pilot, "utilities")
        assert field.display is True  # still shown with several sectors

        esg = screen.query_one("#q-esg", SelectionList)
        esg.deselect("energy")
        esg.deselect("utilities")
        await pilot.pause()
        assert field.display is False


@pytest.mark.asyncio
@pytest.mark.parametrize("typed", ["5", "5%", " 5 % ", "5.0"])
async def test_questionnaire_tolerance_is_parsed_from_a_percentage(
    shell_env, typed
) -> None:
    app = _make_shell(shell_env)
    async with app.run_test(size=_SIZE) as pilot:
        screen = await _open_filled_questionnaire(app, pilot)
        await _exclude(screen, pilot, "energy")
        screen.query_one(_TOLERANCE_FIELD, Input).value = typed

        answers = screen.build_submission().answers

    assert answers.esg.look_through_tolerance == pytest.approx(0.05)
    assert answers.unanswered == ()  # a stated figure needs no confirmation


@pytest.mark.asyncio
async def test_questionnaire_explicit_zero_is_a_stated_tolerance(shell_env) -> None:
    app = _make_shell(shell_env)
    async with app.run_test(size=_SIZE) as pilot:
        screen = await _open_filled_questionnaire(app, pilot)
        await _exclude(screen, pilot, "energy")
        screen.query_one(_TOLERANCE_FIELD, Input).value = "0"

        answers = screen.build_submission().answers

    assert answers.esg.look_through_tolerance == 0.0
    assert answers.unanswered == ()


@pytest.mark.asyncio
async def test_questionnaire_blank_tolerance_with_sectors_is_left_for_the_gate(
    shell_env,
) -> None:
    """No figure typed: strict 0.0 is submitted and the profiler flags it as assumed."""
    from fund.agents.profiler import run_mapping

    app = _make_shell(shell_env)
    async with app.run_test(size=_SIZE) as pilot:
        screen = await _open_filled_questionnaire(app, pilot)
        await _exclude(screen, pilot, "energy")

        answers = screen.build_submission().answers

    assert answers.esg.look_through_tolerance == 0.0
    assert answers.unanswered == ("esg.look_through_tolerance",)
    _, suitability = run_mapping(answers, portfolio_id="pf-1")
    assert (
        "unanswered_input:esg.look_through_tolerance" in suitability.inconsistency_flags
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("typed", ["150", "100.5", "-1", "five", "nan"])
async def test_questionnaire_rejects_an_out_of_range_tolerance_inline(
    shell_env, typed
) -> None:
    app = _make_shell(shell_env)
    async with app.run_test(size=_SIZE) as pilot:
        screen = await _open_filled_questionnaire(app, pilot)
        await _exclude(screen, pilot, "energy")
        screen.query_one(_TOLERANCE_FIELD, Input).value = typed

        with pytest.raises(ValueError, match="between 0 and 100"):
            screen.build_submission()
        screen._submit()
        await pilot.pause()

        assert isinstance(app.screen, QuestionnaireScreen)  # modal stays open
        message = str(screen.query_one("#q-error", Static).render())
        assert "look-through tolerance" in message
        assert "between 0 and 100" in message


@pytest.mark.asyncio
async def test_questionnaire_accepts_the_full_range_ends(shell_env) -> None:
    app = _make_shell(shell_env)
    async with app.run_test(size=_SIZE) as pilot:
        screen = await _open_filled_questionnaire(app, pilot)
        await _exclude(screen, pilot, "energy")
        field = screen.query_one(_TOLERANCE_FIELD, Input)

        field.value = "100"
        assert screen.build_submission().answers.esg.look_through_tolerance == 1.0


@pytest.mark.asyncio
async def test_questionnaire_without_sectors_ignores_the_tolerance_field(
    shell_env,
) -> None:
    """Submissions with nothing excluded are identical to those before the field."""
    from fund.schemas.questionnaire import EsgAnswers

    app = _make_shell(shell_env)
    async with app.run_test(size=_SIZE) as pilot:
        screen = await _open_filled_questionnaire(app, pilot)
        await _exclude(screen, pilot, "energy")
        screen.query_one(_TOLERANCE_FIELD, Input).value = "150"  # now invalid
        screen.query_one("#q-esg", SelectionList).deselect("energy")
        await pilot.pause()

        answers = screen.build_submission().answers

    assert answers.esg == EsgAnswers(exclusions=())
    assert answers.unanswered == ()


@pytest.mark.asyncio
async def test_questionnaire_enter_in_the_tolerance_field_submits(shell_env) -> None:
    app = _make_shell(shell_env)
    async with app.run_test(size=_SIZE) as pilot:
        screen = await _open_filled_questionnaire(app, pilot)
        await _exclude(screen, pilot, "energy")
        field = screen.query_one(_TOLERANCE_FIELD, Input)
        field.value = "5"
        field.focus()
        await pilot.pause()

        await pilot.press("enter")
        await pilot.pause()

        assert not isinstance(app.screen, QuestionnaireScreen)


@pytest.mark.criterion("REQ-FUND-056")
@pytest.mark.asyncio
@pytest.mark.parametrize("size", [(80, 24), (120, 40)])
async def test_questionnaire_submit_and_error_stay_reachable_on_short_terminals(
    shell_env, size
) -> None:
    """Validates fund.tui.questionnaire.QuestionnaireScreen.compose: the form body
    scrolls, so Submit, Cancel and the inline error stay on screen and the sector
    list is scrolled into view when focused."""
    app = _make_shell(shell_env)
    async with app.run_test(size=size) as pilot:
        await pilot.pause()
        screen = QuestionnaireScreen(ask_capital=True)
        app.push_screen(screen)
        await pilot.pause()
        for selector in ("#q-submit", "#q-cancel", "#q-error"):
            assert app.screen.region.contains_region(
                screen.query_one(selector).region
            ), selector
        form = screen.query_one(".q-form")
        esg = screen.query_one("#q-esg")
        # Both sizes overflow, so the focus scroll is required at each, not optional.
        assert form.max_scroll_y > 0
        assert not screen.can_view_entire(esg)
        await _focus_and_settle(pilot, esg)
        assert form.scroll_y > 0
        assert screen.can_view_entire(esg)
        # An empty form fails on the first required choice; the message must be seen.
        await pilot.click("#q-submit")
        await pilot.pause()
        assert isinstance(app.screen, QuestionnaireScreen)
        assert "required" in str(screen.query_one("#q-error", Static).render())


@pytest.mark.criterion("REQ-FUND-056")
@pytest.mark.asyncio
@pytest.mark.parametrize("size", [(80, 24), (120, 40)])
async def test_questionnaire_actions_stay_reachable_with_the_tolerance_field_shown(
    shell_env, size
) -> None:
    """Validates fund.tui.questionnaire.QuestionnaireScreen.compose: the tolerance
    field revealed by an excluded sector is scrolled into view when focused, with
    Submit, Cancel and the inline error still on screen."""
    app = _make_shell(shell_env)
    async with app.run_test(size=size) as pilot:
        await pilot.pause()
        screen = QuestionnaireScreen(ask_capital=True)
        app.push_screen(screen)
        await pilot.pause()
        await _exclude(screen, pilot, "energy")
        for selector in ("#q-submit", "#q-cancel", "#q-error"):
            assert app.screen.region.contains_region(
                screen.query_one(selector).region
            ), selector
        form = screen.query_one(".q-form")
        field = screen.query_one(_TOLERANCE_FIELD, Input)
        assert field.display is True
        # The field sits below the sector list, so both sizes need the focus scroll.
        assert form.max_scroll_y > 0
        assert not screen.can_view_entire(field)
        await _focus_and_settle(pilot, field)
        assert form.scroll_y > 0
        assert screen.can_view_entire(field)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("selector", "value", "field"),
    [
        ("#q-base-currency", "eur", "base_currency"),
        ("#q-max-loss", "40", "max_1yr_loss_pct"),
    ],
)
async def test_questionnaire_pydantic_error_is_shown_inline_not_crashing(
    shell_env, selector, value, field
) -> None:
    """A contract violation shows as plain inline text, never parsed as markup."""
    from _profiler_fakes import make_answers

    app = _make_shell(shell_env)
    async with app.run_test(size=_SIZE) as pilot:
        await pilot.pause()
        screen = QuestionnaireScreen(ask_capital=True)
        app.push_screen(screen)
        await pilot.pause()
        _fill_questionnaire(screen, make_answers(), capital="100000")
        screen.query_one(selector, Input).value = value
        await pilot.click("#q-submit")
        await pilot.pause()
        assert app.is_running
        assert isinstance(app.screen, QuestionnaireScreen)
        message = str(screen.query_one("#q-error", Static).render())
        assert field in message
        assert "input_value" not in message  # the per-field summary, not the dump


@pytest.mark.asyncio
async def test_drive_actions_inert_off_posture_or_without_focus(shell_env) -> None:
    app = _make_shell(shell_env)  # fund-wide landing
    async with app.run_test(size=_SIZE) as pilot:
        await _open_posture(app, pilot)
        # Posture active but nothing focused → run/profile report a hint, no worker.
        app.action_run_portfolio()
        await pilot.pause()
        assert app.last_worker is None
        assert "focus a portfolio" in app.last_status
        # Off Posture → the drive launchpad is inert.
        app.query_one(ContentSwitcher).current = "view-decisions"
        await pilot.pause()
        app.action_new_portfolio()
        await pilot.pause()
        assert not isinstance(app.screen, QuestionnaireScreen)
        assert "open Posture" in app.last_status


@pytest.mark.asyncio
async def test_onboarding_cancel_is_a_noop(onboard_env) -> None:
    app = _make_shell(onboard_env)
    async with app.run_test(size=_SIZE) as pilot:
        await _open_posture(app, pilot)
        app.action_new_portfolio()
        await pilot.pause()
        assert isinstance(app.screen, QuestionnaireScreen)
        await pilot.press("escape")  # cancel the questionnaire
        await pilot.pause()
        assert app.last_worker is None
        assert "cancelled" in app.last_status
    with onboard_env.get_session() as session:
        # nothing created: no mandate, no runs.
        assert observe.list_portfolios(session) == []


@pytest.mark.criterion("REQ-FUND-049")
@pytest.mark.asyncio
async def test_onboarding_full_cycle_profile_run_approve(
    onboard_env, monkeypatch
) -> None:
    # The phase-gate path: a new portfolio is created, profiled, approved, run, and
    # the rebalance approved — entirely from the TUI, no CLI / docker exec.
    """Validates fund.tui.app.ShellApp."""
    from _profiler_fakes import (
        ScriptedProfilerModel,
        final_reply,
        make_answers,
        save_tool_call,
    )

    answers = make_answers()  # lands in the Balanced band, no suitability flags
    monkeypatch.setattr(tui_app.uuid, "uuid4", lambda: _PID_NEW)

    # Phase-1 model drives run_profiler to the save_profile gate.
    app = _make_shell(
        onboard_env,
        model_factory=lambda: ScriptedProfilerModel(
            structured_outcomes=[answers],
            chat_responses=[save_tool_call(str(_PID_NEW)), final_reply()],
        ),
    )
    async with app.run_test(size=_SIZE) as pilot:
        await _open_posture(app, pilot)

        # n → questionnaire → submit → profiler drive worker.
        app.action_new_portfolio()
        await pilot.pause()
        assert isinstance(app.screen, QuestionnaireScreen)
        _fill_questionnaire(app.screen, answers, capital="100000")
        app.screen._submit()
        await pilot.pause()
        assert app.last_worker is not None
        await app.last_worker.wait()
        await pilot.pause()
        assert "awaiting approval" in app.last_status

        # The new portfolio now carries a paused profiler gate.
        with onboard_env.get_session() as session:
            paused = AgentRunRepository(session).list_paused_runs(_PID_NEW)
            assert len(paused) == 1
            profiler_run_id = paused[0].id

        # Approve the profiler gate (resume model = just the closing turn).
        app._model_factory = lambda: ScriptedProfilerModel(
            chat_responses=[final_reply(), final_reply()]
        )
        decisions = await _open_decisions(app, pilot)
        decisions.select_run(profiler_run_id)
        await pilot.pause()
        app.action_decide_approve()
        await pilot.pause()
        await app.last_worker.wait()
        await pilot.pause()
        assert "approved" in app.last_status

        # u → drive one rebalance for the focused new portfolio to the gate.
        app._model_factory = lambda: ScriptedFundModel(
            universe=UNIVERSE, weights=onboard_env.expected
        )
        await _open_posture(app, pilot)
        app.focus_portfolio(_PID_NEW)
        await pilot.pause()
        app.action_run_portfolio(asof=ASOF)
        await pilot.pause()
        await app.last_worker.wait()
        await pilot.pause()
        assert "awaiting approval" in app.last_status

        with onboard_env.get_session() as session:
            paused = AgentRunRepository(session).list_paused_runs(_PID_NEW)
            assert len(paused) == 1
            fund_run_id = paused[0].id

        # Approve the rebalance gate (fund model is role-aware; a fresh one resumes).
        decisions = await _open_decisions(app, pilot)
        decisions.select_run(fund_run_id)
        await pilot.pause()
        await _approve_candidate(app, pilot, decisions)
        await app.last_worker.wait()
        await pilot.pause()
        assert "approved" in app.last_status

    with onboard_env.get_session() as session:
        run = AgentRunRepository(session).get_run(fund_run_id)
        assert run.status == "completed"
        # The optimizer's output under the profiler's own constraint set, not the
        # LLM's: the profile this portfolio was onboarded with (not the fixture's
        # growth profile behind ``onboard_env.expected``) drives the optimizer.
        from fund.agents.toolsets import _optimizer_constraints
        from fund.schemas import ConstraintSet
        from fund.tools.optimize import optimize_portfolio

        allocation = next(
            d
            for d in run.decisions
            if d.agent == "allocator" and d.step == "compute_candidates"
        )
        profile = ConstraintSet.model_validate(allocation.constraint_set)
        optimized = optimize_portfolio(
            session, ASOF, UNIVERSE, constraints=_optimizer_constraints(profile)
        )
        assert run.weights == optimized["data"]["weights"]
        actions = [row.action for row in HumanAuditLogRepository(session).list_recent()]
        assert "new_portfolio" in actions
        assert "profile" in actions
        assert "run" in actions
        assert actions.count("approve") == 2  # both gates approved through the path


# --- Audit view: fund-wide filterable timeline (agents ∪ humans) (T8) ---------


async def _open_audit(app, pilot) -> AuditView:
    """Switch the shell to the Audit view and paint its timeline."""
    await pilot.pause()
    app.query_one(ContentSwitcher).current = "view-audit"
    app._refresh()
    await pilot.pause()
    return app.query_one("#view-audit", AuditView)


def _seed_audit_rows(session) -> None:
    """Seed one agent decision + two human rows (an approve + a flagged override)."""
    repo = AgentRunRepository(session)
    run = repo.create_run(
        portfolio_id=_PID_A,
        asof=date(2026, 1, 2),
        seed=1,
        universe=[],
        optimizer_config={},
    )
    repo.append_decision(
        run.id,
        agent="allocator",
        step="optimize_portfolio",
        llm_response='{"weights": {"AAA": 1.0}}',
    )
    hlog = HumanAuditLogRepository(session)
    hlog.append(action="approve", portfolio_id=_PID_A, run_id=run.id, actor="human")
    hlog.append(
        action="guardrail_override",
        portfolio_id=_PID_B,
        actor="human",
        target="risk_band",
        prev_value="balanced",
        new_value="aggressive",
        source="mifid_profile",
        override_flag=True,
        suitability_flag=True,
        idempotency_key="idem-xyz",
    )


@pytest.mark.asyncio
async def test_audit_unions_agent_and_human_rows(shell_env) -> None:
    with shell_env.get_session() as session:
        _seed_audit_rows(session)
        session.commit()
    app = _make_shell(shell_env)
    async with app.run_test(size=_SIZE) as pilot:
        view = await _open_audit(app, pilot)
        # 1 agent decision + 2 human rows merge into one timeline.
        assert view.query_one("#audit-table", DataTable).row_count == 3


@pytest.mark.asyncio
async def test_audit_filters_compose(shell_env) -> None:
    with shell_env.get_session() as session:
        _seed_audit_rows(session)
        session.commit()
    app = _make_shell(shell_env)
    async with app.run_test(size=_SIZE) as pilot:
        view = await _open_audit(app, pilot)
        table = view.query_one("#audit-table", DataTable)
        view.cycle_kind()  # all → agent
        assert view.filter_kind == "agent"
        assert table.row_count == 1
        view.cycle_kind()  # agent → human
        assert view.filter_kind == "human"
        assert table.row_count == 2
        view.cycle_kind()  # human → all
        view.toggle_overrides()  # ⚑ only → the single flagged override row
        assert table.row_count == 1


@pytest.mark.asyncio
async def test_audit_portfolio_scope_filters_to_focus(shell_env) -> None:
    with shell_env.get_session() as session:
        _seed_audit_rows(session)
        session.commit()
    app = _make_shell(shell_env, portfolio_id=_PID_A)  # focus _PID_A
    async with app.run_test(size=_SIZE) as pilot:
        view = await _open_audit(app, pilot)
        table = view.query_one("#audit-table", DataTable)
        assert table.row_count == 3  # fund-wide
        view.toggle_portfolio_scope()  # scope to the focused _PID_A
        assert view.filter_portfolio is True
        # _PID_A owns the agent decision + the approve row; the override is _PID_B.
        assert table.row_count == 2
        filters = str(view.query_one("#audit-filters", Static).render())
        assert "this pf" in filters
        assert "none focused" not in filters


@pytest.mark.asyncio
async def test_audit_portfolio_scope_says_when_no_portfolio_is_focused(
    shell_env,
) -> None:
    # On the fund-wide landing there is no "this pf" to filter to, so every row stays
    # listed; the filter line must not claim a scope it is not applying.
    with shell_env.get_session() as session:
        _seed_audit_rows(session)
        session.commit()
    app = _make_shell(shell_env)  # fund-wide: nothing focused
    async with app.run_test(size=_SIZE) as pilot:
        view = await _open_audit(app, pilot)
        view.toggle_portfolio_scope()
        assert view.query_one("#audit-table", DataTable).row_count == 3
        filters = str(view.query_one("#audit-filters", Static).render())
        assert "this pf (none focused)" in filters


@pytest.mark.asyncio
async def test_audit_detail_shows_provenance_and_flags(shell_env) -> None:
    with shell_env.get_session() as session:
        _seed_audit_rows(session)
        session.commit()
    app = _make_shell(shell_env)
    async with app.run_test(size=_SIZE) as pilot:
        view = await _open_audit(app, pilot)
        view.cycle_kind()
        view.cycle_kind()  # → human
        view.toggle_overrides()  # isolate the flagged override row
        view.select_index(0)
        assert "⚑ override" in view.detail_text
        assert "aggressive" in view.detail_text  # new_value provenance
        assert "idem-xyz" in view.detail_text  # idempotency key
        assert "immutable" in view.detail_text


@pytest.mark.asyncio
async def test_audit_detail_stays_on_selected_record_when_new_rows_arrive(
    shell_env,
) -> None:
    # The timeline is newest-first and re-read on every poll tick, so a new decision
    # prepends a row. The pane must keep showing the record the adviser selected, not
    # whatever now sits at the same list position.
    with shell_env.get_session() as session:
        _seed_audit_rows(session)
        session.commit()
    app = _make_shell(shell_env)
    async with app.run_test(size=_SIZE) as pilot:
        view = await _open_audit(app, pilot)
        view.select_index(0)
        selected = view.detail_text
        assert selected != "(select a decision)"

        with shell_env.get_session() as session:
            session.add(
                HumanAuditLog(
                    action="freeze",
                    actor="human",
                    portfolio_id=_PID_B,
                    created_at=datetime(2099, 1, 1, tzinfo=UTC),
                )
            )
            session.commit()
        app._refresh()
        await pilot.pause()

        assert len(view._entries) == 4  # the new row really did arrive on top
        assert view.detail_text == selected


@pytest.mark.asyncio
async def test_audit_enter_selects_the_highlighted_record(shell_env) -> None:
    with shell_env.get_session() as session:
        _seed_audit_rows(session)
        session.commit()
    app = _make_shell(shell_env)
    async with app.run_test(size=_SIZE) as pilot:
        view = await _open_audit(app, pilot)
        table = view.query_one("#audit-table", DataTable)
        table.focus()
        table.move_cursor(row=1)
        await pilot.pause()
        await pilot.press("enter")
        await pilot.pause()

        from fund.tui.views import _audit_detail

        assert view.detail_text == _audit_detail(view._entries[1])


def _seed_many_audit_rows(session, count: int) -> None:
    """Seed ``count`` human audit rows, one minute apart, newest last."""
    base = datetime(2026, 1, 1, tzinfo=UTC)
    for i in range(count):
        session.add(
            HumanAuditLog(
                action="note",
                actor="human",
                portfolio_id=_PID_A,
                created_at=base + timedelta(minutes=i),
            )
        )


@pytest.mark.asyncio
async def test_audit_export_includes_rows_beyond_the_view_cap(
    shell_env, tmp_path
) -> None:
    # The view shows the newest 200 rows, but an export is the audit record: it must
    # not silently drop the older decisions.
    with shell_env.get_session() as session:
        _seed_many_audit_rows(session, 205)
        session.commit()
    app = _make_shell(shell_env)
    async with app.run_test(size=_SIZE) as pilot:
        view = await _open_audit(app, pilot)
        assert len(view._entries) == 200
        out = tmp_path / "audit.csv"
        view.export_csv(str(out))

    data_rows = out.read_text(encoding="utf-8").strip().splitlines()[1:]
    assert len(data_rows) == 205


@pytest.mark.asyncio
async def test_audit_table_keeps_cursor_and_scroll_across_repaints(shell_env) -> None:
    # The table is repainted on every poll tick; browsing down to older decisions must
    # not snap the highlight and the viewport back to the top.
    with shell_env.get_session() as session:
        _seed_many_audit_rows(session, 60)
        session.commit()
    app = _make_shell(shell_env)
    async with app.run_test(size=_SIZE) as pilot:
        view = await _open_audit(app, pilot)
        table = view.query_one("#audit-table", DataTable)
        table.focus()
        table.move_cursor(row=50)
        await pilot.pause()
        scrolled_to = table.scroll_y
        assert scrolled_to > 0

        app._poll()
        await pilot.pause()

        assert table.cursor_row == 50
        assert table.scroll_y == scrolled_to


@pytest.mark.asyncio
async def test_audit_enter_keeps_highlight_on_the_selected_row(shell_env) -> None:
    with shell_env.get_session() as session:
        _seed_many_audit_rows(session, 60)
        session.commit()
    app = _make_shell(shell_env)
    async with app.run_test(size=_SIZE) as pilot:
        view = await _open_audit(app, pilot)
        table = view.query_one("#audit-table", DataTable)
        table.focus()
        table.move_cursor(row=40)
        await pilot.pause()
        await pilot.press("enter")
        await pilot.pause()

        assert view.selected_entry_id == view._entries[40].entry_id
        assert table.cursor_row == 40  # highlight and detail agree after the repaint


@pytest.mark.asyncio
async def test_audit_view_flags_a_truncated_timeline(shell_env) -> None:
    with shell_env.get_session() as session:
        _seed_many_audit_rows(session, 201)
        session.commit()
    app = _make_shell(shell_env)
    async with app.run_test(size=_SIZE) as pilot:
        view = await _open_audit(app, pilot)
        filters = str(view.query_one("#audit-filters", Static).render())
        assert "200 rows" in filters
        assert "older omitted" in filters


@pytest.mark.asyncio
async def test_audit_view_does_not_flag_a_timeline_that_exactly_fits(
    shell_env,
) -> None:
    with shell_env.get_session() as session:
        _seed_many_audit_rows(session, 200)
        session.commit()
    app = _make_shell(shell_env)
    async with app.run_test(size=_SIZE) as pilot:
        view = await _open_audit(app, pilot)
        filters = str(view.query_one("#audit-filters", Static).render())
        assert "200 rows" in filters
        assert "older omitted" not in filters


@pytest.mark.asyncio
async def test_audit_export_fails_visibly_when_the_read_fails(
    shell_env, tmp_path, monkeypatch
) -> None:
    # A read error on the export must not produce a header-only file reported as
    # exported.
    with shell_env.get_session() as session:
        _seed_audit_rows(session)
        session.commit()
    monkeypatch.setenv("FUND_EXPORT_DIR", str(tmp_path))
    app = _make_shell(shell_env)
    async with app.run_test(size=_SIZE) as pilot:
        view = await _open_audit(app, pilot)

        def _boom(*args, **kwargs):
            raise RuntimeError("db hiccup")

        monkeypatch.setattr(observe, "audit_timeline", _boom)
        with pytest.raises(RuntimeError, match="db hiccup"):
            view.export_csv(str(tmp_path / "audit.csv"))
        assert not (tmp_path / "audit.csv").exists()

        app.action_export_audit()
        assert app.last_status.startswith("export failed")
        assert list(tmp_path.glob("audit-export-*.csv")) == []


@pytest.mark.asyncio
async def test_audit_export_writes_csv(shell_env, tmp_path) -> None:
    with shell_env.get_session() as session:
        _seed_audit_rows(session)
        session.commit()
    app = _make_shell(shell_env)
    async with app.run_test(size=_SIZE) as pilot:
        view = await _open_audit(app, pilot)
        out = tmp_path / "audit.csv"
        written = view.export_csv(str(out))
    assert written == str(out)
    text = out.read_text(encoding="utf-8")
    assert "when,kind,actor,action" in text  # header row
    assert "guardrail_override" in text
    assert "optimize_portfolio" in text  # the agent decision exported too
    assert text.strip().count("\n") >= 3  # header + 3 data rows


@pytest.mark.asyncio
async def test_audit_export_is_readable_by_its_owner_only(shell_env, tmp_path) -> None:
    import stat

    with shell_env.get_session() as session:
        _seed_audit_rows(session)
        session.commit()
    app = _make_shell(shell_env)
    async with app.run_test(size=_SIZE) as pilot:
        view = await _open_audit(app, pilot)
        out = tmp_path / "audit.csv"
        view.export_csv(str(out))

    assert stat.S_IMODE(out.stat().st_mode) == 0o600


def _seed_rearm_with_rationale(session) -> None:
    HumanAuditLogRepository(session).append(
        action="rearm",
        actor="human",
        target="fund",
        new_value={"state": "armed"},
        rationale="drawdown reviewed with the risk committee",
    )


@pytest.mark.asyncio
async def test_audit_detail_shows_rationale_and_target(shell_env) -> None:
    with shell_env.get_session() as session:
        _seed_rearm_with_rationale(session)
        session.commit()
    app = _make_shell(shell_env)
    async with app.run_test(size=_SIZE) as pilot:
        view = await _open_audit(app, pilot)
        view.select_index(0)
        assert "target: fund" in view.detail_text
        assert "drawdown reviewed with the risk committee" in view.detail_text


@pytest.mark.asyncio
async def test_audit_detail_renders_bracketed_rationale_verbatim(shell_env) -> None:
    """A rationale is free text: brackets are literal, never Textual markup.

    ``[/ops]`` is an unmatched closing tag that makes markup parsing raise, and
    ``[CRO approved]`` would be swallowed as a style tag; either corrupts or crashes
    the pane that is labelled an immutable audit record.
    """
    rationale = "closed per [/ops] review [CRO approved]"
    with shell_env.get_session() as session:
        HumanAuditLogRepository(session).append(
            action="rearm", actor="human", target="fund", rationale=rationale
        )
        session.commit()
    app = _make_shell(shell_env)
    async with app.run_test(size=_SIZE) as pilot:
        view = await _open_audit(app, pilot)
        view.select_index(0)
        await pilot.pause()
        rendered = view.query_one("#audit-detail", Static).visual.plain
    assert f"rationale: {rationale}" in rendered


@pytest.mark.asyncio
async def test_audit_export_includes_rationale_and_target(shell_env, tmp_path) -> None:
    import csv

    with shell_env.get_session() as session:
        _seed_rearm_with_rationale(session)
        session.commit()
    app = _make_shell(shell_env)
    async with app.run_test(size=_SIZE) as pilot:
        view = await _open_audit(app, pilot)
        out = tmp_path / "audit.csv"
        view.export_csv(str(out))
    with out.open(newline="", encoding="utf-8") as handle:
        (row,) = csv.DictReader(handle)
    assert row["target"] == "fund"
    assert row["rationale"] == "drawdown reviewed with the risk committee"


def test_audit_csv_cells_neutralise_formula_injection() -> None:
    """Agent-generated cells starting with a spreadsheet trigger are de-fanged."""
    from fund.tui.views import _audit_cell, _csv_safe

    assert (
        _csv_safe("=HYPERLINK('http://evil','x')") == "'=HYPERLINK('http://evil','x')"
    )
    assert _csv_safe("+1") == "'+1"
    assert _csv_safe("-2") == "'-2"
    assert _csv_safe("@cmd") == "'@cmd"
    assert _csv_safe("safe") == "safe"
    assert _csv_safe("") == ""
    # Scalars route through the same guard; a JSON object renders as {...} (safe).
    assert _audit_cell("=evil") == "'=evil"
    assert _audit_cell({"k": "=v"}) == '{"k": "=v"}'


@pytest.mark.asyncio
async def test_audit_repaint_keeps_cursor_and_scroll(shell_env) -> None:
    # A long timeline is browsed with the keyboard while the poll tick repaints it;
    # the highlight and the viewport must not snap back to the top every tick.
    with shell_env.get_session() as session:
        hlog = HumanAuditLogRepository(session)
        for _ in range(80):
            hlog.append(action="approve", portfolio_id=_PID_A, actor="human")
        session.commit()
    app = _make_shell(shell_env)
    async with app.run_test(size=_SIZE) as pilot:
        view = await _open_audit(app, pilot)
        table = view.query_one("#audit-table", DataTable)
        assert table.row_count == 80
        table.move_cursor(row=70)
        await pilot.pause()
        scrolled = table.scroll_y
        assert scrolled > 0

        view.refresh_view()  # what every poll tick does
        await pilot.pause()

        assert table.cursor_row == 70
        assert table.scroll_y == scrolled

        # A viewport scrolled away from the cursor (mouse wheel) is held too.
        table.scroll_to(y=5, animate=False)
        await pilot.pause()
        assert table.scroll_y == 5

        view.refresh_view()
        await pilot.pause()

        assert table.cursor_row == 70
        assert table.scroll_y == 5


@pytest.mark.asyncio
async def test_audit_filter_change_starts_the_new_timeline_at_the_top(
    shell_env,
) -> None:
    # The cursor is held across same-dataset polls only: a different filter is a
    # different timeline, so it must not inherit the old cursor row or scroll offset.
    with shell_env.get_session() as session:
        hlog = HumanAuditLogRepository(session)
        for _ in range(80):
            hlog.append(action="approve", portfolio_id=_PID_A, actor="human")
        for _ in range(5):
            hlog.append(
                action="guardrail_override",
                portfolio_id=_PID_A,
                actor="human",
                override_flag=True,
            )
        session.commit()
    app = _make_shell(shell_env, portfolio_id=_PID_A)
    async with app.run_test(size=_SIZE) as pilot:
        view = await _open_audit(app, pilot)
        table = view.query_one("#audit-table", DataTable)
        assert table.row_count == 85
        table.move_cursor(row=70)
        await pilot.pause()
        assert table.scroll_y > 0

        for toggle, rows in (
            (view.toggle_overrides, 5),
            (view.toggle_overrides, 85),
            (view.toggle_portfolio_scope, 85),
        ):
            table.move_cursor(row=min(70, table.row_count - 1))
            await pilot.pause()
            toggle()
            await pilot.pause()
            assert table.row_count == rows, toggle.__name__
            assert table.cursor_row == 0, toggle.__name__
            assert table.scroll_y == 0, toggle.__name__


# --- Deliberation replay view: transcript + step detail (T9) ------------------


async def _open_deliberation(app, pilot) -> DeliberationView:
    """Switch the shell to the Deliberation view and paint it."""
    await pilot.pause()
    app.query_one(ContentSwitcher).current = "view-deliberation"
    app._refresh()
    await pilot.pause()
    return app.query_one("#view-deliberation", DeliberationView)


def _seed_run_with_steps(session) -> uuid.UUID:
    """Seed one run for _PID_A with three ordered decisions; return its id."""
    repo = AgentRunRepository(session)
    run = repo.create_run(
        portfolio_id=_PID_A,
        asof=date(2026, 1, 2),
        seed=1,
        universe=[],
        optimizer_config={},
    )
    repo.append_decision(
        run.id,
        agent="allocator",
        step="optimize_portfolio",
        llm_response='{"weights": {"AAA": 1.0}}',
    )
    repo.append_decision(run.id, agent="risk", step="risk_check")
    repo.append_decision(run.id, agent="executor", step="place_orders")
    return run.id


@pytest.mark.asyncio
async def test_deliberation_renders_run_steps_in_order_and_detail(shell_env) -> None:
    with shell_env.get_session() as session:
        run_id = _seed_run_with_steps(session)
        session.commit()
    app = _make_shell(shell_env, portfolio_id=_PID_A)
    async with app.run_test(size=_SIZE) as pilot:
        view = await _open_deliberation(app, pilot)
        assert view.query_one("#delib-runs", DataTable).row_count == 1
        view.select_run(run_id)
        await pilot.pause()
        steps = view.query_one("#delib-steps", DataTable)
        assert steps.row_count == 3  # the three decisions, in order
        view.select_step(0)
        await pilot.pause()
        assert "allocator" in view.detail_text  # first step
        view.select_step(2)
        await pilot.pause()
        assert "executor" in view.detail_text  # last step


@pytest.mark.criterion("REQ-FUND-045")
@pytest.mark.asyncio
async def test_deliberation_shows_the_candidates_of_the_compute_candidates_step(
    tui_env,
) -> None:
    """Validates fund.tui._views.deliberation.DeliberationView: the replayed
    compute_candidates step reads out the run's four candidates in id order with
    their measures, read back from the recorded set."""
    with tui_env.get_session() as session:
        candidate_set = observe.candidate_set(session, tui_env.run_id)
    app = _make_shell(tui_env, portfolio_id=PORTFOLIO_ID)
    async with app.run_test(size=_SIZE) as pilot:
        view = await _open_deliberation(app, pilot)
        view.select_run(tui_env.run_id)
        await pilot.pause()
        position = next(
            index
            for index, entry in enumerate(view._entries)
            if entry.step == "compute_candidates"
        )
        view.select_step(position)
        await pilot.pause()
        detail = view.detail_text
    assert "candidates (listed by id; you choose)" in detail
    positions = [detail.index(f"  {cid} · ") for cid in CANDIDATE_IDS]
    assert positions == sorted(positions)
    for candidate in candidate_set.candidates:
        volatility = candidate.metrics.annualized_volatility
        assert f"{candidate.candidate_id} · {candidate.label} · ● feasible" in detail
        assert f"volatility {volatility:.2%}" in detail
    assert "frontier point" not in detail


@pytest.mark.criterion("REQ-FUND-046")
def test_a_replayed_choice_reads_the_constraint_set_of_its_candidate_set() -> None:
    """Validates fund.tui._mixins.drive._recorded_constraint_set: the adviser's
    choice records no constraint set, so its replay uses the one the candidate set it
    was chosen from recorded, and never one recorded after it. A run from before
    candidates existed keeps the replayed row's own constraint set, none for an
    adviser edit, as it read before candidates."""
    from fund.tui._mixins.drive import _recorded_constraint_set

    def decision(index: int, step: str, constraint_set=None) -> SimpleNamespace:
        return SimpleNamespace(
            decision_index=index,
            agent="allocator",
            step=step,
            constraint_set=constraint_set,
        )

    first, second = {"objective": "first"}, {"objective": "second"}
    decisions = [
        decision(0, "compute_candidates", first),
        decision(1, "optimize_portfolio"),
        decision(2, "compute_candidates", second),
        decision(3, "optimize_portfolio"),
    ]

    assert _recorded_constraint_set(decisions, 1) == first
    assert _recorded_constraint_set(decisions, 3) == second
    assert _recorded_constraint_set(decisions) == second
    assert _recorded_constraint_set(decisions[1:2], 1) is None

    # A proposal, then an adviser edit of it, which records no constraint set.
    pre_candidate = [
        decision(0, "optimize_portfolio", first),
        decision(1, "optimize_portfolio"),
    ]
    assert _recorded_constraint_set(pre_candidate, 0) == first
    assert _recorded_constraint_set(pre_candidate, 1) is None
    assert _recorded_constraint_set(pre_candidate) is None


@pytest.mark.asyncio
async def test_deliberation_row_selection_drives_steps_then_detail(shell_env) -> None:
    with shell_env.get_session() as session:
        _seed_run_with_steps(session)
        session.commit()
    app = _make_shell(shell_env, portfolio_id=_PID_A)
    async with app.run_test(size=_SIZE) as pilot:
        view = await _open_deliberation(app, pilot)
        runs_table = view.query_one("#delib-runs", DataTable)
        runs_table.focus()
        runs_table.move_cursor(row=0)
        await pilot.pause()
        await pilot.press("enter")
        await pilot.pause()
        assert view.selected_run_id is not None
        steps_table = view.query_one("#delib-steps", DataTable)
        assert steps_table.row_count == 3
        steps_table.focus()
        steps_table.move_cursor(row=0)
        await pilot.pause()
        await pilot.press("enter")
        await pilot.pause()
        assert view.selected_step == 0
        assert "allocator" in view.detail_text


@pytest.mark.asyncio
async def test_deliberation_repaint_keeps_run_and_step_cursors(shell_env) -> None:
    with shell_env.get_session() as session:
        _seed_run(session, _PID_A, seed=2)
        run_id = _seed_run_with_steps(session)
        session.commit()
    app = _make_shell(shell_env, portfolio_id=_PID_A)
    async with app.run_test(size=_SIZE) as pilot:
        view = await _open_deliberation(app, pilot)
        runs = view.query_one("#delib-runs", DataTable)
        assert runs.row_count == 2
        view.select_run(run_id)
        await pilot.pause()
        steps = view.query_one("#delib-steps", DataTable)
        assert steps.row_count == 3
        runs.move_cursor(row=1)
        steps.move_cursor(row=2)

        view.refresh_view()
        await pilot.pause()

        assert runs.cursor_row == 1
        assert steps.cursor_row == 2


@pytest.mark.asyncio
async def test_deliberation_other_run_starts_its_steps_at_the_top(shell_env) -> None:
    # Steps are keyed by position, so a freshly picked run's transcript would inherit
    # the previous run's cursor row unless the dataset change resets it.
    with shell_env.get_session() as session:
        first = _seed_run_with_steps(session)
        second = _seed_run_with_steps(session)
        session.commit()
    app = _make_shell(shell_env, portfolio_id=_PID_A)
    async with app.run_test(size=_SIZE) as pilot:
        view = await _open_deliberation(app, pilot)
        steps = view.query_one("#delib-steps", DataTable)
        view.select_run(first)
        await pilot.pause()
        steps.move_cursor(row=2)
        assert steps.cursor_row == 2

        view.refresh_view()  # a poll tick on the same run keeps the cursor
        await pilot.pause()
        assert steps.cursor_row == 2

        view.select_run(second)
        await pilot.pause()

        assert steps.row_count == 3
        assert steps.cursor_row == 0


@pytest.mark.asyncio
async def test_deliberation_other_portfolio_starts_its_runs_at_the_top(
    shell_env,
) -> None:
    with shell_env.get_session() as session:
        for seed in range(3):
            _seed_run(session, _PID_A, seed=seed)
            _seed_run(session, _PID_B, seed=seed)
        session.commit()
    app = _make_shell(shell_env, portfolio_id=_PID_A)
    async with app.run_test(size=_SIZE) as pilot:
        view = await _open_deliberation(app, pilot)
        runs = view.query_one("#delib-runs", DataTable)
        assert runs.row_count == 3
        runs.move_cursor(row=2)
        assert runs.cursor_row == 2

        app.focus_portfolio(_PID_B)
        await pilot.pause()

        assert runs.row_count == 3
        assert runs.cursor_row == 0


@pytest.mark.asyncio
async def test_deliberation_empty_without_focus(shell_env) -> None:
    app = _make_shell(shell_env)  # fund-wide landing, nothing focused
    async with app.run_test(size=_SIZE) as pilot:
        view = await _open_deliberation(app, pilot)
        assert view.query_one("#delib-runs", DataTable).row_count == 0
        assert "select a step" in view.detail_text


# --- Deliberation drill-down read-outs: build family (Phase 4 T1) -------------


def test_readout_build_renders_record_and_mock_labels() -> None:
    """The allocator build read-out shows recorded universe/objective/constraints and
    labels the aspirational sources (candidate universe, factors, views) as mock."""
    from fund.tui.readouts import render_readout

    payload = {
        "constraint_set": make_constraint_set().model_dump(mode="json"),
        "weights": {"AAA": 0.5, "BBB": 0.3, "CCC": 0.2},
    }
    text = render_readout("allocator", "optimize_portfolio", payload)
    assert text is not None
    assert "3 selected" in text  # post-filter universe size from the weights keys
    assert "AAA" in text
    assert "objective" in text  # constraints/objective carry real recorded values
    assert "bounds" in text
    assert "mock — no live source yet" in text  # factors/signals/views labelled


def test_readout_build_separates_requested_intent_from_applied_config() -> None:
    """The allocator ignores objective/risk measure/aversion/regularisation, so the
    read-out labels the client's request as not applied and shows what actually ran."""
    from fund.tui.readouts import render_readout

    constraint_set = make_constraint_set().model_dump(mode="json")
    constraint_set.update(objective="maximize_ratio", risk_measure="cvar", a_gamma=0.4)
    payload = {
        "constraint_set": constraint_set,
        "weights": {"AAA": 0.5, "BBB": 0.3, "CCC": 0.2},
        "optimizer_config": {
            "objective": "minimize_risk",
            "risk_measure": "variance",
            "risk_aversion": 1.0,
            "l1_coef": 0.0,
            "l2_coef": 0.0,
            "cardinality": None,
        },
    }
    text = render_readout("allocator", "optimize_portfolio", payload)
    assert text is not None
    lines = [line.strip() for line in text.splitlines()]
    applied = [line for line in lines if line.startswith("applied")]
    for token in ("maximize_ratio", "a_gamma", "regularisation"):
        flagged = [line for line in lines if token in line and line not in applied]
        assert flagged, token
        assert all(line.startswith("requested (not applied)") for line in flagged)
    assert any("minimize_risk" in line and "variance" in line for line in applied)


def test_readout_build_omits_applied_lines_without_a_recorded_config() -> None:
    """A decision that predates the recorded config shows no invented applied line."""
    from fund.tui.readouts import render_readout

    payload = {
        "constraint_set": make_constraint_set().model_dump(mode="json"),
        "weights": {"AAA": 1.0},
    }
    text = render_readout("allocator", "optimize_portfolio", payload)
    assert text is not None
    assert "applied ·" not in text


def test_readout_returns_none_for_unmapped_step() -> None:
    """A step with no read-out returns None so the caller keeps the JSON dump."""
    from fund.tui.readouts import render_readout

    assert render_readout("economist", "report", {"note": "macro"}) is None
    assert render_readout("executor", "place_orders", None) is None


@pytest.mark.asyncio
async def test_deliberation_allocator_step_shows_build_readout(shell_env) -> None:
    """Selecting the allocator step paints the build read-out into the detail mirror
    (universe + constraints + mock labels), replacing the raw JSON dump."""
    constraint_set = make_constraint_set().model_dump(mode="json")
    with shell_env.get_session() as session:
        repo = AgentRunRepository(session)
        run = repo.create_run(
            portfolio_id=_PID_A,
            asof=date(2026, 1, 2),
            seed=1,
            universe=[],
            optimizer_config={},
        )
        repo.append_decision(
            run.id,
            agent="allocator",
            step="optimize_portfolio",
            constraint_set=constraint_set,
            llm_response='{"weights": {"AAA": 0.6, "BBB": 0.4}}',
        )
        session.commit()
        run_id = run.id
    app = _make_shell(shell_env, portfolio_id=_PID_A)
    async with app.run_test(size=_SIZE) as pilot:
        view = await _open_deliberation(app, pilot)
        view.select_run(run_id)
        await pilot.pause()
        view.select_step(0)
        await pilot.pause()
        detail = view.detail_text
        assert "2 selected" in detail  # post-filter universe from the weights keys
        assert "AAA" in detail
        assert "objective" in detail  # recorded constraints rendered, not dumped
        assert "mock — no live source yet" in detail
        assert "{" not in detail  # the structured read-out replaced the JSON dump


def test_readout_results_weights_ranked_and_pending_markers() -> None:
    """The allocator results read-out ranks the recorded weights by size and marks the
    frontier/backtest as pending (computed live on expand in T6), not as mock."""
    from fund.tui.readouts import render_readout

    payload = {"weights": {"BBB": 0.3, "AAA": 0.7}}
    text = render_readout("allocator", "optimize_portfolio", payload)
    assert text is not None
    results = text[text.index("results") :]
    assert "weights" in results
    assert results.index("AAA") < results.index("BBB")  # ranked by weight, descending
    assert results.count("compute to view") == 2  # frontier + backtest pending markers


def test_readout_risk_pending_verdict_and_exposures() -> None:
    """The risk read-out shows a dot+label verdict (pending until recomputed in T6) and
    an exposures section — sector pending, factor mock — without scraping LLM prose."""
    from fund.tui.readouts import render_readout

    text = render_readout("risk", "risk_check", None)
    assert text is not None
    assert "verdict" in text
    assert "○ pending" in text  # dot plus label, never the glyph alone
    assert "sector exposures" in text
    assert "compute to view" in text  # sector verdict/exposures pending, computed in T6
    assert "mock — no live source yet" in text  # factor exposures labelled mock


@pytest.mark.asyncio
async def test_deliberation_readout_risk_step_verdict(shell_env) -> None:
    """Selecting the risk step paints the risk read-out: verdict + exposures."""
    with shell_env.get_session() as session:
        run_id = _seed_run_with_steps(session)
        session.commit()
    app = _make_shell(shell_env, portfolio_id=_PID_A)
    async with app.run_test(size=_SIZE) as pilot:
        view = await _open_deliberation(app, pilot)
        view.select_run(run_id)
        await pilot.pause()
        view.select_step(1)  # the risk step (allocator=0, risk=1, executor=2)
        await pilot.pause()
        detail = view.detail_text
        assert "verdict" in detail
        assert "○ pending" in detail
        assert "factor exposures" in detail


def test_readout_weights_tolerate_null_and_bool_values() -> None:
    """A null or boolean weight must not crash the sort nor render as a percentage."""
    from fund.tui.readouts import render_readout

    payload = {"weights": {"AAA": 0.6, "BBB": None, "CCC": True}}
    text = render_readout("allocator", "optimize_portfolio", payload)
    assert text is not None  # the sort tolerates None instead of raising TypeError
    results = text[text.index("results") :]
    assert "AAA · 60.0%" in results  # the genuine numeric weight
    assert "100.0%" not in results  # a JSON `true` is not a 100% weight
    assert "True" in results  # it renders raw, flagging the type anomaly
    assert results.index("AAA") < results.index("BBB")  # real weight ranks first


def test_readout_empty_weights_and_missing_constraints_degrade() -> None:
    """Empty weights and a missing constraint set degrade to labels, never a crash."""
    from fund.tui.readouts import render_readout

    text = render_readout("allocator", "optimize_portfolio", {"weights": {}})
    assert text is not None
    assert "0 selected" in text  # post-filter universe empty
    assert "weights · none recorded" in text
    assert "objective · unavailable (not recorded)" in text  # no constraint_set


def test_readout_truncates_long_universe_and_weights() -> None:
    """More than _MAX_NAMES holdings collapse the tail into a '… +k more' marker."""
    from fund.tui.readouts import render_readout

    weights = {f"T{i:02d}": round(1.0 - i * 0.01, 2) for i in range(10)}  # 10 > cap 8
    text = render_readout("allocator", "optimize_portfolio", {"weights": weights})
    assert text is not None
    assert text.count("… +2 more") == 2  # once in the universe block, once in weights


def test_readout_allocator_without_payload_returns_none() -> None:
    """The allocator read-out is gated on a non-empty payload; None/empty falls back."""
    from fund.tui.readouts import render_readout

    assert render_readout("allocator", "optimize_portfolio", None) is None
    assert render_readout("allocator", "optimize_portfolio", {}) is None


@pytest.mark.asyncio
async def test_deliberation_unmapped_step_with_payload_falls_back_to_json(
    shell_env,
) -> None:
    """An unmapped step that carries a payload still shows the raw JSON dump."""
    with shell_env.get_session() as session:
        repo = AgentRunRepository(session)
        run = repo.create_run(
            portfolio_id=_PID_A,
            asof=date(2026, 1, 2),
            seed=1,
            universe=[],
            optimizer_config={},
        )
        repo.append_decision(
            run.id, agent="economist", step="report", views={"note": "macro"}
        )
        session.commit()
        run_id = run.id
    app = _make_shell(shell_env, portfolio_id=_PID_A)
    async with app.run_test(size=_SIZE) as pilot:
        view = await _open_deliberation(app, pilot)
        view.select_run(run_id)
        await pilot.pause()
        view.select_step(0)
        await pilot.pause()
        detail = view.detail_text
        assert '"note"' in detail  # raw JSON dump, not a structured read-out
        assert "macro" in detail


# --- Deliberation drill-down recompute: expand → worker → render (Phase 4 T6) --


def _seed_allocator_run(session, optimizer_config=None) -> uuid.UUID:
    """Seed a run with a constraint-set-bearing allocator step; return its id."""
    repo = AgentRunRepository(session)
    run = repo.create_run(
        portfolio_id=_PID_A,
        asof=date(2026, 1, 2),
        seed=1,
        universe=[],
        optimizer_config=optimizer_config or {},
    )
    repo.append_decision(
        run.id,
        agent="allocator",
        step="optimize_portfolio",
        constraint_set=make_constraint_set().model_dump(mode="json"),
        llm_response='{"weights": {"AAA": 0.6, "BBB": 0.4}}',
    )
    repo.append_decision(run.id, agent="risk", step="risk_check")
    return run.id


@pytest.mark.asyncio
async def test_deliberation_expand_renders_recomputed_results(
    shell_env, monkeypatch
) -> None:
    """Pressing expand on the allocator step runs the worker and paints the real
    frontier + backtest numbers over the recompute, replacing the pending markers."""
    from fund import readouts_compute

    canned = readouts_compute.ResultsCompute(
        frontier=readouts_compute.FrontierPoint(
            mean=0.12, standard_deviation=0.2, sharpe_ratio=0.6, n_observations=40
        ),
        frontier_error=None,
        backtest=readouts_compute.BacktestResult(
            mean=0.1,
            standard_deviation=0.18,
            sharpe_ratio=0.55,
            max_drawdown=0.08,
            n_observations=30,
            n_folds=2,
            out_of_sample=True,
            window_start="2026-01-01",
            window_end="2026-02-01",
        ),
        backtest_error=None,
    )
    monkeypatch.setattr(readouts_compute, "compute_results", lambda *_a, **_k: canned)
    with shell_env.get_session() as session:
        run_id = _seed_allocator_run(session)
        session.commit()
    app = _make_shell(shell_env, portfolio_id=_PID_A)
    async with app.run_test(size=_SIZE) as pilot:
        view = await _open_deliberation(app, pilot)
        view.select_run(run_id)
        await pilot.pause()
        view.select_step(0)  # the allocator step
        await pilot.pause()
        assert "compute to view" in view.detail_text  # pending before expand
        app.action_expand_readout()
        await pilot.pause()
        worker = app.last_worker
        assert worker is not None
        await worker.wait()
        await pilot.pause()
        detail = view.detail_text
        assert "compute to view" not in detail  # markers replaced by live numbers
        assert "sharpe 0.60" in detail  # the frontier point
        assert "sharpe 0.55" in detail  # the backtest
        # Both figures are annual, and the adviser is told so.
        assert "sharpe 0.60 (annualised)" in detail
        assert "sharpe 0.55 (annualised)" in detail


@pytest.mark.asyncio
async def test_deliberation_expand_replays_with_the_runs_recorded_lookback(
    shell_env, monkeypatch
) -> None:
    """The recompute worker hands the run's recorded lookback to the replay, so the
    backtest trains on the window the risk agent used rather than a library default."""
    from fund import readouts_compute

    captured: dict[str, object] = {}

    def _capture(*_args, **kwargs):
        captured.update(kwargs)
        return readouts_compute.ResultsCompute(
            frontier=None, frontier_error="stub", backtest=None, backtest_error="stub"
        )

    monkeypatch.setattr(readouts_compute, "compute_results", _capture)
    with shell_env.get_session() as session:
        run_id = _seed_allocator_run(session, {"step": "fund", "lookback_days": 321})
        session.commit()
    app = _make_shell(shell_env, portfolio_id=_PID_A)
    async with app.run_test(size=_SIZE) as pilot:
        view = await _open_deliberation(app, pilot)
        view.select_run(run_id)
        await pilot.pause()
        view.select_step(0)
        await pilot.pause()
        app.action_expand_readout()
        await pilot.pause()
        worker = app.last_worker
        assert worker is not None
        await worker.wait()
        await pilot.pause()
    assert captured["lookback_days"] == 321


@pytest.mark.asyncio
async def test_deliberation_expand_renders_recomputed_risk_verdict(
    shell_env, monkeypatch
) -> None:
    """Expanding the risk step paints the live verdict (● breach from a max_weight
    violation) and the sector-exposure breakdown, replacing the pending placeholder."""
    from fund import readouts_compute

    canned = readouts_compute.RiskCompute(
        passed=False,
        violations=(
            {"type": "max_weight", "asset": "AAA", "value": 0.6, "limit": 0.4},
        ),
        sector_exposures=(("Tech", 0.8), ("Energy", 0.2)),
        error=None,
    )
    monkeypatch.setattr(readouts_compute, "compute_risk", lambda *_a, **_k: canned)
    with shell_env.get_session() as session:
        run_id = _seed_allocator_run(session)
        session.commit()
    app = _make_shell(shell_env, portfolio_id=_PID_A)
    async with app.run_test(size=_SIZE) as pilot:
        view = await _open_deliberation(app, pilot)
        view.select_run(run_id)
        await pilot.pause()
        view.select_step(1)  # the risk step
        await pilot.pause()
        assert "○ pending" in view.detail_text  # pending before expand
        app.action_expand_readout()
        await pilot.pause()
        worker = app.last_worker
        assert worker is not None
        await worker.wait()
        await pilot.pause()
        detail = view.detail_text
        assert "● breach" in detail  # live verdict tier, dot plus label
        assert "max_weight" in detail  # the driving violation
        assert "Tech" in detail  # sector-exposure breakdown


@pytest.mark.asyncio
async def test_deliberation_risk_expand_resolves_the_mandates_allowlist_on_the_worker(
    shell_env, monkeypatch
) -> None:
    """The read-out must show the same ``not_eligible`` verdict the gate persisted, so
    the worker resolves the current mandate's allowlist and hands it to the compute."""
    from fund import readouts_compute

    captured: dict[str, Any] = {}

    def _capture(*_args, **kwargs):
        captured.update(kwargs)
        return readouts_compute.RiskCompute(
            passed=True, violations=(), sector_exposures=None, error=None
        )

    monkeypatch.setattr(readouts_compute, "compute_risk", _capture)
    with shell_env.get_session() as session:
        run_id = _seed_allocator_run(session)
        MandateRepository(session).upsert(
            make_mandate(_PID_A).model_copy(update={"eligible_tickers": ("AAA",)})
        )
        session.commit()
    app = _make_shell(shell_env, portfolio_id=_PID_A)
    async with app.run_test(size=_SIZE) as pilot:
        view = await _open_deliberation(app, pilot)
        view.select_run(run_id)
        await pilot.pause()
        view.select_step(1)  # the risk step
        await pilot.pause()
        app.action_expand_readout()
        await pilot.pause()
        worker = app.last_worker
        assert worker is not None
        await worker.wait()
        await pilot.pause()
    assert captured["eligible"].barred == (("AAA", "no_instrument"),)


@pytest.mark.asyncio
async def test_deliberation_expand_replaces_recomputing_status_when_done(
    shell_env, monkeypatch
) -> None:
    """The ``recomputing read-out…`` status must not outlive the compute: left in
    place it reads as a hung computation long after the numbers painted in."""
    from fund import readouts_compute

    canned = readouts_compute.RiskCompute(
        passed=True, violations=(), sector_exposures=None, error=None
    )
    monkeypatch.setattr(readouts_compute, "compute_risk", lambda *_a, **_k: canned)
    with shell_env.get_session() as session:
        run_id = _seed_allocator_run(session)
        session.commit()
    app = _make_shell(shell_env, portfolio_id=_PID_A)
    async with app.run_test(size=_SIZE) as pilot:
        view = await _open_deliberation(app, pilot)
        view.select_run(run_id)
        await pilot.pause()
        view.select_step(1)  # the risk step
        await pilot.pause()
        app.action_expand_readout()
        assert "recomputing" in app.last_status
        worker = app.last_worker
        assert worker is not None
        await worker.wait()
        await pilot.pause()
        assert "recomputing" not in app.last_status
        assert "read-out ready" in app.last_status


@pytest.mark.asyncio
async def test_deliberation_expand_scopes_to_selected_allocator_step(
    shell_env, monkeypatch
) -> None:
    """In a re-optimized run (two allocator steps), expanding a step recomputes with
    THAT step's own weights and constraint set — so the frontier/backtest match the
    weights shown for it, never a different proposal's."""
    from fund import readouts_compute

    captured = {}

    def _capture(_session, _asof, _universe, constraint_set, weights, **_kwargs):
        captured["constraint_set"] = constraint_set
        captured["weights"] = dict(weights)
        return readouts_compute.ResultsCompute(
            frontier=None, frontier_error="stub", backtest=None, backtest_error="stub"
        )

    monkeypatch.setattr(readouts_compute, "compute_results", _capture)
    first_cs = make_constraint_set().model_dump(mode="json")
    first_cs["bounds"] = {"min_weights": 0.0, "max_weights": 0.5, "budget": 1.0}
    second_cs = make_constraint_set().model_dump(mode="json")
    second_cs["bounds"] = {"min_weights": 0.0, "max_weights": 0.3, "budget": 1.0}
    with shell_env.get_session() as session:
        repo = AgentRunRepository(session)
        run = repo.create_run(
            portfolio_id=_PID_A,
            asof=date(2026, 1, 2),
            seed=1,
            universe=[],
            optimizer_config={},
        )
        repo.append_decision(
            run.id,
            agent="allocator",
            step="optimize_portfolio",
            constraint_set=first_cs,
            llm_response='{"weights": {"AAA": 0.5, "BBB": 0.5}}',
        )
        repo.append_decision(
            run.id,
            agent="allocator",
            step="optimize_portfolio",
            constraint_set=second_cs,
            llm_response='{"weights": {"AAA": 0.7, "CCC": 0.3}}',
        )
        session.commit()
        run_id = run.id
    app = _make_shell(shell_env, portfolio_id=_PID_A)
    async with app.run_test(size=_SIZE) as pilot:
        view = await _open_deliberation(app, pilot)
        view.select_run(run_id)
        await pilot.pause()
        view.select_step(0)  # the FIRST (earlier) allocator proposal
        await pilot.pause()
        app.action_expand_readout()
        await pilot.pause()
        first_worker = app.last_worker
        assert first_worker is not None
        await first_worker.wait()
        await pilot.pause()
        assert captured["constraint_set"] == first_cs  # step 0's own bounds
        assert captured["weights"] == {"AAA": 0.5, "BBB": 0.5}  # step 0's own weights

        view.select_step(1)  # the SECOND (re-optimized) allocator proposal
        await pilot.pause()
        app.action_expand_readout()
        await pilot.pause()
        second_worker = app.last_worker
        assert second_worker is not None
        await second_worker.wait()
        await pilot.pause()
    assert captured["constraint_set"] == second_cs  # step 1's own bounds
    assert captured["weights"] == {"AAA": 0.7, "CCC": 0.3}  # step 1's own weights


@pytest.mark.asyncio
async def test_deliberation_expand_recomputes_in_the_mandate_base_currency(
    shell_env, monkeypatch
) -> None:
    """The replay converts prices to the portfolio mandate's base currency, as the
    agent's allocator tools did, so the drill-down matches the decided numbers."""
    from fund import readouts_compute

    captured = {}

    def _capture(
        _session,
        _asof,
        _universe,
        _constraint_set,
        _weights,
        base_currency=None,
        **_kwargs,
    ):
        captured["base_currency"] = base_currency
        return readouts_compute.ResultsCompute(
            frontier=None, frontier_error="stub", backtest=None, backtest_error="stub"
        )

    monkeypatch.setattr(readouts_compute, "compute_results", _capture)
    with shell_env.get_session() as session:
        MandateRepository(session).upsert(
            make_mandate(_PID_A).model_copy(update={"base_currency": "CHF"})
        )
        run_id = _seed_allocator_run(session)
        session.commit()
    app = _make_shell(shell_env, portfolio_id=_PID_A)
    async with app.run_test(size=_SIZE) as pilot:
        view = await _open_deliberation(app, pilot)
        view.select_run(run_id)
        await pilot.pause()
        view.select_step(0)
        await pilot.pause()
        app.action_expand_readout()
        await pilot.pause()
        worker = app.last_worker
        assert worker is not None
        await worker.wait()
        await pilot.pause()
    assert captured["base_currency"] == "CHF"


@pytest.mark.asyncio
async def test_deliberation_paint_readout_does_not_clobber_live_detail(
    shell_env,
) -> None:
    """A recompute landing after a live round has started must not overwrite the
    streamed detail with stale replay content (it is stored for when replay resumes)."""
    from fund import readouts_compute

    with shell_env.get_session() as session:
        run_id = _seed_allocator_run(session)
        session.commit()
    app = _make_shell(shell_env, portfolio_id=_PID_A)
    async with app.run_test(size=_SIZE) as pilot:
        view = await _open_deliberation(app, pilot)
        view.select_run(run_id)
        await pilot.pause()
        view.select_step(0)
        await pilot.pause()
        assert "compute to view" in view.detail_text  # pending replay render
        view.start_live(run_id, _PID_A)  # a live round begins while a recompute runs
        await pilot.pause()
        canned = readouts_compute.ResultsCompute(
            frontier=readouts_compute.FrontierPoint(0.1, 0.2, 0.5, 40),
            frontier_error=None,
            backtest=None,
            backtest_error="too short",
        )
        view.paint_readout(run_id, "allocator", 0, canned)
        await pilot.pause()
        assert "sharpe 0.50" not in view.detail_text  # live detail was not clobbered
        assert view._readout is not None  # stored for when replay resumes


@pytest.mark.asyncio
async def test_deliberation_recompute_ignores_allocator_message_with_same_index(
    shell_env,
) -> None:
    """An allocator *report message* shares the numbering space of decision indices.

    A recompute is keyed by the decision's ``decision_index``; a message row that
    happens to carry the same number must not inherit that proposal's frontier and
    backtest read-out.
    """
    from fund import readouts_compute
    from fund.observe import TranscriptEntry

    canned = readouts_compute.ResultsCompute(
        frontier=readouts_compute.FrontierPoint(0.1, 0.2, 0.5, 40),
        frontier_error=None,
        backtest=None,
        backtest_error="too short",
    )
    with shell_env.get_session() as session:
        run_id = _seed_allocator_run(session)
        session.commit()
    app = _make_shell(shell_env, portfolio_id=_PID_A)
    async with app.run_test(size=_SIZE) as pilot:
        view = await _open_deliberation(app, pilot)
        view.select_run(run_id)
        await pilot.pause()
        view.paint_readout(run_id, "allocator", 4, canned)
        message = TranscriptEntry(
            source="message",
            agent="allocator",
            step=None,
            index=4,
            text="allocator report",
            payload=None,
        )
        decision = TranscriptEntry(
            source="decision",
            agent="allocator",
            step="optimize_portfolio",
            index=4,
            text="",
            payload={"weights": {"AAA": 1.0}},
        )
        assert view._compute_for(message) is None
        assert view._compute_for(decision) is canned


def test_compute_risk_empty_weights_with_mapping_degrades_to_none(db_session) -> None:
    """An empty roll-up (mapping present, no usable weights) is None, not an empty
    tuple — so the renderer shows 'unavailable', never a bare header with no rows."""
    from fund.readouts_compute import compute_risk

    constraint_set = make_constraint_set().model_dump(mode="json")
    result = compute_risk({}, constraint_set, {"AAA": "Tech"}, session=db_session)
    assert result.sector_exposures is None


def test_readout_allocator_renders_compute_without_payload() -> None:
    """A recompute result still renders even when the allocator step carries no payload
    (optimizer returned an error), rather than silently discarding it."""
    from fund import readouts_compute
    from fund.tui.readouts import render_readout

    compute = readouts_compute.ResultsCompute(
        frontier=readouts_compute.FrontierPoint(
            mean=0.1, standard_deviation=0.2, sharpe_ratio=0.5, n_observations=40
        ),
        frontier_error=None,
        backtest=None,
        backtest_error="too short",
    )
    assert render_readout("allocator", "optimize_portfolio", None) is None  # no compute
    text = render_readout("allocator", "optimize_portfolio", None, compute)
    assert text is not None
    assert "sharpe 0.50" in text  # the frontier point surfaces
    assert "weights · none recorded" in text  # empty payload rendered, not crashed


def test_readout_frontier_labels_annualised_units_with_readable_precision() -> None:
    """Annualised mean and vol render as percentages, never rounded to 0.00."""
    from fund import readouts_compute
    from fund.tui.readouts import render_readout

    compute = readouts_compute.ResultsCompute(
        frontier=readouts_compute.FrontierPoint(
            mean=0.1008,
            standard_deviation=0.1111,
            sharpe_ratio=0.9,
            n_observations=500,
        ),
        frontier_error=None,
        backtest=readouts_compute.BacktestResult(
            mean=0.08,
            standard_deviation=0.12,
            sharpe_ratio=0.67,
            max_drawdown=0.08,
            n_observations=300,
            n_folds=0,
            out_of_sample=False,
            window_start="2024-01-01",
            window_end="2024-12-31",
        ),
        backtest_error=None,
    )
    text = render_readout("allocator", "optimize_portfolio", None, compute)
    assert text is not None
    assert "mean +10.08% · vol 11.11% · sharpe 0.90 (annualised)" in text
    assert "sharpe 0.67 (annualised)" in text


def test_readout_results_name_the_currency_the_figures_are_in() -> None:
    """A recorded base currency labels the frontier and backtest figures with it."""
    from fund import readouts_compute
    from fund.tui.readouts import render_readout

    def _compute(base_currency: str | None) -> readouts_compute.ResultsCompute:
        return readouts_compute.ResultsCompute(
            frontier=readouts_compute.FrontierPoint(
                mean=0.1, standard_deviation=0.11, sharpe_ratio=0.9, n_observations=500
            ),
            frontier_error=None,
            backtest=readouts_compute.BacktestResult(
                mean=0.08,
                standard_deviation=0.12,
                sharpe_ratio=0.67,
                max_drawdown=-0.08,
                n_observations=300,
                n_folds=0,
                out_of_sample=False,
                window_start="2024-01-01",
                window_end="2024-12-31",
            ),
            backtest_error=None,
            base_currency=base_currency,
        )

    labelled = render_readout("allocator", "optimize_portfolio", None, _compute("EUR"))
    assert labelled is not None
    assert "sharpe 0.90 (annualised · EUR)" in labelled
    assert "sharpe 0.67 (annualised · EUR)" in labelled

    unlabelled = render_readout("allocator", "optimize_portfolio", None, _compute(None))
    assert unlabelled is not None
    assert "sharpe 0.90 (annualised)" in unlabelled
    assert "EUR" not in unlabelled


def test_readout_risk_lists_limits_the_verdict_did_not_evaluate() -> None:
    """An ok verdict still names the limits no check covered, so ok is not read as
    "inside every limit"."""
    from fund import readouts_compute
    from fund.tui.readouts import render_readout

    compute = readouts_compute.RiskCompute(
        passed=True,
        violations=(),
        sector_exposures=None,
        error=None,
        unchecked_limits=("drawdown ceilings (nu1 10% · nu2 20% · nu3 30%)",),
    )
    text = render_readout("risk", "risk_check", None, compute)
    assert text is not None
    assert "● ok" in text
    assert "not evaluated · drawdown ceilings (nu1 10% · nu2 20% · nu3 30%)" in text


# --- Deliberation live mode: streamed timeline + follow/inspect (GP0-1) --------


def _scripted_stream(run_id: uuid.UUID) -> list[StreamEvent]:
    """Two live subagent steps, then the terminal paused-gate event, in order."""
    return [
        StreamEvent(
            kind="step",
            run_id=run_id,
            index=0,
            agent="economist",
            step="report",
            status=StepStatus.LIVE,
            text="macro read",
        ),
        StreamEvent(
            kind="step",
            run_id=run_id,
            index=1,
            agent="allocator",
            step="report",
            status=StepStatus.LIVE,
            text="proposed weights",
        ),
        StreamEvent(
            kind="paused",
            run_id=run_id,
            index=2,
            agent="orchestrator",
            step="place_orders",
            status=StepStatus.PENDING,
            text="awaiting the execution gate",
            payload={"action_requests": []},
        ),
    ]


@pytest.mark.asyncio
async def test_deliberation_live_renders_steps_and_flips_markers(shell_env) -> None:
    app = _make_shell(shell_env, portfolio_id=_PID_A)
    async with app.run_test(size=_SIZE) as pilot:
        view = await _open_deliberation(app, pilot)
        rid = uuid.uuid4()
        view.start_live(rid, _PID_A)
        assert view.live_portfolio_id == _PID_A  # pinned so a barge-in targets this run
        await pilot.pause()
        for event in _scripted_stream(rid):
            view.ingest_event(event)
            await pilot.pause()
        live = view.query_one("#delib-live", DataTable)
        assert live.display is True
        assert live.row_count == 3  # the two steps + the terminal gate row
        # Each new event flips the prior LIVE step ●→✓; the terminal row stays ·.
        assert live.get_cell_at(Coordinate(0, 0)) == StepStatus.DONE.marker
        assert live.get_cell_at(Coordinate(1, 0)) == StepStatus.DONE.marker
        assert live.get_cell_at(Coordinate(2, 0)) == "\u00b7 paused"
        assert "awaiting the execution gate" in view.live_text


@pytest.mark.asyncio
async def test_deliberation_detail_scrolls_when_the_report_overflows(shell_env) -> None:
    # A subagent report or a weights payload runs far past the pane height; the adviser
    # reviews it before approving, so the tail must be reachable, not clipped.
    app = _make_shell(shell_env, portfolio_id=_PID_A)
    async with app.run_test(size=_SIZE) as pilot:
        view = await _open_deliberation(app, pilot)
        rid = uuid.uuid4()
        view.start_live(rid, _PID_A)
        view.ingest_event(
            StreamEvent(
                kind="step",
                run_id=rid,
                index=0,
                agent="economist",
                step="report",
                status=StepStatus.LIVE,
                text="\n".join(f"finding {n}" for n in range(120)),
            )
        )
        await pilot.pause()
        detail = view.query_one("#delib-detail", Static)
        inside_view = []
        for widget in detail.ancestors_with_self:
            inside_view.append(widget)
            if widget is view:
                break
        scroller = next(
            (
                widget
                for widget in inside_view
                if widget.allow_vertical_scroll and widget.max_scroll_y > 0
            ),
            None,
        )
        assert scroller is not None, "no ancestor of the detail pane can scroll"
        scroller.scroll_end(animate=False)
        await pilot.pause()
        assert scroller.scroll_y == scroller.max_scroll_y > 0
        assert detail.region.width <= scroller.region.width  # wraps, no sideways spill


@pytest.mark.asyncio
async def test_deliberation_live_status_cells_pair_glyph_with_a_label(
    shell_env,
) -> None:
    """Status is dot + label under a named column, never a bare glyph."""
    app = _make_shell(shell_env, portfolio_id=_PID_A)
    async with app.run_test(size=_SIZE) as pilot:
        view = await _open_deliberation(app, pilot)
        rid = uuid.uuid4()
        view.start_live(rid, _PID_A)
        await pilot.pause()
        view.ingest_event(_scripted_stream(rid)[0])
        live = view.query_one("#delib-live", DataTable)
        assert live.get_cell_at(Coordinate(0, 0)) == "\u25cf live"
        view.ingest_event(_scripted_stream(rid)[1])
        await pilot.pause()
        assert live.get_cell_at(Coordinate(0, 0)) == "\u2713 done"
        headers = [str(column.label) for column in live.columns.values()]
        assert headers[0] == "status"


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", ["paused", "incomplete"])
async def test_deliberation_live_terminal_row_states_the_round_outcome(
    shell_env, kind: str
) -> None:
    """A paused gate and an incomplete round must not read the same in the table."""
    app = _make_shell(shell_env, portfolio_id=_PID_A)
    async with app.run_test(size=_SIZE) as pilot:
        view = await _open_deliberation(app, pilot)
        rid = uuid.uuid4()
        view.start_live(rid, _PID_A)
        await pilot.pause()
        view.ingest_event(
            StreamEvent(
                kind=kind,
                run_id=rid,
                index=0,
                agent="orchestrator",
                step="place_orders",
                status=StepStatus.PENDING,
                text="terminal",
            )
        )
        await pilot.pause()
        live = view.query_one("#delib-live", DataTable)
        assert live.get_cell_at(Coordinate(0, 0)) == f"\u00b7 {kind}"


@pytest.mark.asyncio
async def test_deliberation_live_follow_then_inspect_then_resume(shell_env) -> None:
    app = _make_shell(shell_env, portfolio_id=_PID_A)
    async with app.run_test(size=_SIZE) as pilot:
        view = await _open_deliberation(app, pilot)
        rid = uuid.uuid4()
        view.start_live(rid, _PID_A)
        for event in _scripted_stream(rid):
            view.ingest_event(event)
            await pilot.pause()
        assert view.following is True  # auto-follow by default
        live = view.query_one("#delib-live", DataTable)
        live.focus()
        live.move_cursor(row=1)  # inspect an earlier step → pause follow
        await pilot.pause()
        assert view.following is False
        view.action_follow_live()  # f → re-snap to the tail
        await pilot.pause()
        assert view.following is True


@pytest.mark.asyncio
async def test_deliberation_live_inspect_shows_the_highlighted_step(shell_env) -> None:
    app = _make_shell(shell_env, portfolio_id=_PID_A)
    async with app.run_test(size=_SIZE) as pilot:
        view = await _open_deliberation(app, pilot)
        rid = uuid.uuid4()
        view.start_live(rid, _PID_A)
        for event in _scripted_stream(rid):
            view.ingest_event(event)
            await pilot.pause()
        live = view.query_one("#delib-live", DataTable)
        live.focus()
        live.move_cursor(row=1)
        await pilot.pause()
        assert view.following is False
        assert "proposed weights" in view.live_text  # inspected step, not the newest
        detail = view.query_one("#delib-detail", Static)
        assert "proposed weights" in detail.visual.plain


@pytest.mark.asyncio
async def test_deliberation_live_new_event_keeps_the_inspected_detail(
    shell_env,
) -> None:
    app = _make_shell(shell_env, portfolio_id=_PID_A)
    async with app.run_test(size=_SIZE) as pilot:
        view = await _open_deliberation(app, pilot)
        rid = uuid.uuid4()
        view.start_live(rid, _PID_A)
        for event in _scripted_stream(rid):
            view.ingest_event(event)
            await pilot.pause()
        live = view.query_one("#delib-live", DataTable)
        live.focus()
        live.move_cursor(row=1)
        await pilot.pause()
        view.ingest_event(_step_event(rid, 5, "a later report"))
        await pilot.pause()
        assert live.row_count == 4
        assert view.following is False
        assert "proposed weights" in view.live_text  # not clobbered by the newest step
        view.action_follow_live()
        await pilot.pause()
        assert "a later report" in view.live_text  # follow resumes the newest step


@pytest.mark.asyncio
async def test_barge_in_label_names_the_held_step_while_inspecting(shell_env) -> None:
    """The overlay says where the stream is held (the newest step), not which earlier
    row the adviser happens to be reading when they press ``b``."""
    app = _make_shell(shell_env, portfolio_id=_PID_A)
    async with app.run_test(size=_SIZE) as pilot:
        view = await _open_deliberation(app, pilot)
        rid = uuid.uuid4()
        view.start_live(rid, _PID_A)
        for event in _scripted_stream(rid):
            view.ingest_event(event)
            await pilot.pause()
        live = view.query_one("#delib-live", DataTable)
        live.focus()
        live.move_cursor(row=0)  # inspect the first step
        await pilot.pause()
        assert view.following is False
        assert "economist" in view.live_text  # the detail pane shows the inspected row
        app.action_barge_in()
        await pilot.pause()
        screen = app.screen
        assert isinstance(screen, BargeInScreen)
        assert "place_orders" in screen._paused_at  # the newest step, held at the gate
        assert "economist" not in screen._paused_at


@pytest.mark.asyncio
async def test_deliberation_live_burst_of_events_keeps_following(shell_env) -> None:
    app = _make_shell(shell_env, portfolio_id=_PID_A)
    async with app.run_test(size=_SIZE) as pilot:
        view = await _open_deliberation(app, pilot)
        rid = uuid.uuid4()
        view.start_live(rid, _PID_A)
        for event in _scripted_stream(rid):  # no yield to the loop between events
            view.ingest_event(event)
        await pilot.pause()
        live = view.query_one("#delib-live", DataTable)
        assert live.row_count == 3
        assert view.following is True  # the cursor never left the tail
        assert live.cursor_row == 2


@pytest.mark.asyncio
async def test_deliberation_follow_key_in_replay_does_not_claim_a_live_round(
    shell_env,
) -> None:
    app = _make_shell(shell_env, portfolio_id=_PID_A)
    async with app.run_test(size=_SIZE) as pilot:
        view = await _open_deliberation(app, pilot)
        assert view.live_run_id is None  # replay: nothing is streaming
        subtitle = view.query_one("#delib-subtitle", Label)
        before = subtitle.visual.plain
        view.action_follow_live()  # `f` is bound whenever Deliberation has focus
        await pilot.pause()
        assert "LIVE" not in subtitle.visual.plain
        assert subtitle.visual.plain == before


@pytest.mark.asyncio
async def test_deliberation_live_ends_back_to_replay(shell_env) -> None:
    with shell_env.get_session() as session:
        _seed_run_with_steps(session)
        session.commit()
    app = _make_shell(shell_env, portfolio_id=_PID_A)
    async with app.run_test(size=_SIZE) as pilot:
        view = await _open_deliberation(app, pilot)
        rid = uuid.uuid4()
        view.start_live(rid, _PID_A)
        view.ingest_event(_scripted_stream(rid)[0])
        await pilot.pause()
        assert view.query_one("#delib-live", DataTable).display is True
        assert view.query_one("#delib-runs", DataTable).display is False
        view.end_live()
        await pilot.pause()
        assert view.live_run_id is None
        # Replay is restored: the run picker returns, the live table is hidden.
        assert view.query_one("#delib-live", DataTable).display is False
        assert view.query_one("#delib-runs", DataTable).display is True
        assert view.query_one("#delib-runs", DataTable).row_count == 1


@pytest.mark.asyncio
async def test_deliberation_live_drops_events_of_another_run(shell_env) -> None:
    """A superseded stream still draining its thread tags its events with its own
    run id and reuses the live run's step indexes; they must not enter the live
    timeline (a colliding row key aborts the stream that owns it)."""
    app = _make_shell(shell_env, portfolio_id=_PID_A)
    async with app.run_test(size=_SIZE) as pilot:
        view = await _open_deliberation(app, pilot)
        rid, stale = uuid.uuid4(), uuid.uuid4()
        view.start_live(rid, _PID_A)
        events = _scripted_stream(rid)
        view.ingest_event(events[0])
        for event in _scripted_stream(stale)[:2]:
            view.ingest_event(event)
        view.ingest_event(events[1])
        await pilot.pause()
        live = view.query_one("#delib-live", DataTable)
        assert live.row_count == 2
        assert live.get_cell_at(Coordinate(1, 2)) == "report"
        assert view.live_run_id == rid


_BRACKETED_TEXT = (
    "short [/ES] futures; top picks [NVDA] [MSFT]; see [Reuters](http://x.y)"
)


@pytest.mark.asyncio
async def test_deliberation_live_detail_shows_bracketed_agent_text_literally(
    shell_env,
) -> None:
    """Agent text with ``[/x]`` / ``[TICKER]`` is shown verbatim, not as markup."""
    app = _make_shell(shell_env, portfolio_id=_PID_A)
    async with app.run_test(size=_SIZE) as pilot:
        view = await _open_deliberation(app, pilot)
        rid = uuid.uuid4()
        view.start_live(rid, _PID_A)
        view.ingest_event(
            StreamEvent(
                kind="step",
                run_id=rid,
                index=0,
                agent="economist",
                step="report",
                status=StepStatus.LIVE,
                text=_BRACKETED_TEXT,
            )
        )
        await pilot.pause()
        detail = view.query_one("#delib-detail", Static)
        assert _BRACKETED_TEXT in detail.visual.plain


@pytest.mark.asyncio
async def test_deliberation_replay_detail_shows_bracketed_agent_text_literally(
    shell_env,
) -> None:
    """The replay detail pane renders a step's text verbatim, like the live pane."""
    app = _make_shell(shell_env, portfolio_id=_PID_A)
    async with app.run_test(size=_SIZE) as pilot:
        view = await _open_deliberation(app, pilot)
        view._entries = [
            SimpleNamespace(
                agent="economist",
                step="report",
                source="message",
                index=0,
                text=_BRACKETED_TEXT,
                payload=None,
            )
        ]
        view.selected_step = 0
        view._paint_detail()
        await pilot.pause()
        detail = view.query_one("#delib-detail", Static)
        assert _BRACKETED_TEXT in detail.visual.plain


def _step_event(run_id: uuid.UUID, index: int, text: str) -> StreamEvent:
    return StreamEvent(
        kind="step",
        run_id=run_id,
        index=index,
        agent="economist",
        step="report",
        status=StepStatus.LIVE,
        text=text,
    )


@pytest.mark.asyncio
async def test_deliberation_ingest_drops_events_from_a_superseded_run(
    shell_env,
) -> None:
    app = _make_shell(shell_env, portfolio_id=_PID_A)
    async with app.run_test(size=_SIZE) as pilot:
        view = await _open_deliberation(app, pilot)
        first, second = uuid.uuid4(), uuid.uuid4()
        view.start_live(first, _PID_A)
        view.ingest_event(_step_event(first, 0, "first run"))
        view.start_live(second, _PID_A)
        view.ingest_event(_step_event(second, 0, "second run"))
        # The superseded run's thread cannot be stopped; its late event reuses index 0.
        view.ingest_event(_step_event(first, 0, "late first-run event"))
        await pilot.pause()
        live = view.query_one("#delib-live", DataTable)
        assert view.live_run_id == second
        assert live.row_count == 1
        assert "second run" in view.live_text


@pytest.mark.asyncio
async def test_run_refuses_a_second_stream_while_one_is_in_flight(shell_env) -> None:
    app = _make_shell(shell_env, portfolio_id=_PID_A)
    launched: list[SimpleNamespace] = []

    def _fake_stream_worker(*_a, **_k):
        worker = SimpleNamespace(state=WorkerState.RUNNING)
        launched.append(worker)
        return worker

    app._stream_worker = _fake_stream_worker  # type: ignore[method-assign]
    # The fakes are not registered with Textual's worker manager, so stand in for its
    # liveness probe (the real one is covered by the "already in progress" tests).
    app._round_in_flight = lambda: any(  # type: ignore[method-assign]
        worker.state in (WorkerState.PENDING, WorkerState.RUNNING)
        for worker in launched
    )
    async with app.run_test(size=_SIZE) as pilot:
        await _open_deliberation(app, pilot)
        app.action_run_portfolio(asof=ASOF)
        app.action_run_portfolio(asof=ASOF)  # an impatient second `u`
        await pilot.pause()
        assert len(launched) == 1
        assert "already" in app.last_status
        launched[0].state = WorkerState.SUCCESS  # the round ended: `u` is live again
        app.action_run_portfolio(asof=ASOF)
        assert len(launched) == 2


@pytest.mark.asyncio
async def test_deliberation_live_detail_shows_bracketed_text_verbatim(
    shell_env,
) -> None:
    app = _make_shell(shell_env, portfolio_id=_PID_A)
    async with app.run_test(size=_SIZE) as pilot:
        view = await _open_deliberation(app, pilot)
        rid = uuid.uuid4()
        view.start_live(rid, _PID_A)
        detail = view.query_one("#delib-detail", Static)
        report = "Overweight [NVDA] and [AAPL]; flags [true]"
        view.ingest_event(_step_event(rid, 0, report))
        assert report in detail.visual.plain  # tickers must not be eaten as markup
        stray = "scraped text with [/INST] and [/quote] tokens"
        view.ingest_event(_step_event(rid, 1, stray))  # must not raise MarkupError
        assert stray in detail.visual.plain


@pytest.mark.asyncio
async def test_deliberation_replay_detail_shows_bracketed_text_verbatim(
    shell_env,
) -> None:
    app = _make_shell(shell_env, portfolio_id=_PID_A)
    async with app.run_test(size=_SIZE) as pilot:
        view = await _open_deliberation(app, pilot)
        report = "Report: hold [NVDA], see [/quote] and [link=http://x] [null]"
        entry = observe.TranscriptEntry(
            source="message",
            agent="economist",
            step=None,
            index=0,
            text=report,
            payload=None,
        )
        view._read = lambda: ([], [entry])  # type: ignore[method-assign]
        view.select_step(0)  # repainted on every poll tick, so it must never raise
        await pilot.pause()
        assert report in view.query_one("#delib-detail", Static).visual.plain


def test_deliberation_binds_follow_live() -> None:
    """``f`` is view-scoped to Deliberation (follow-live), not the global filter."""
    actions = {binding[1] for binding in DeliberationView.BINDINGS}
    assert "follow_live" in actions


@pytest.mark.asyncio
async def test_run_routes_stream_on_deliberation_blocking_on_posture(tui_env) -> None:
    app = _make_shell(tui_env, portfolio_id=PORTFOLIO_ID)
    calls: list[str] = []
    app._stream_worker = lambda *_a, **_k: calls.append("stream")  # type: ignore[method-assign]
    app._run_worker = lambda *_a, **_k: calls.append("run")  # type: ignore[method-assign]
    async with app.run_test(size=_SIZE) as pilot:
        await _open_posture(app, pilot)
        app.action_run_portfolio(asof=ASOF)
        await pilot.pause()
        assert calls[-1] == "run"  # Posture → blocking _run_worker (unchanged)
        app.query_one(ContentSwitcher).current = "view-deliberation"
        app._refresh()
        await pilot.pause()
        app.action_run_portfolio(asof=ASOF)
        await pilot.pause()
        assert calls[-1] == "stream"  # Deliberation → live _stream_worker


@pytest.mark.asyncio
async def test_run_key_leaves_the_decision_bar_for_the_run_to_resolve(tui_env) -> None:
    """``u`` passes no bar: no close is stored after today, so nothing could fill."""
    app = _make_shell(tui_env, portfolio_id=PORTFOLIO_ID)
    bars: list[object] = []
    app._run_worker = lambda _pid, asof: bars.append(asof)  # type: ignore[method-assign]
    async with app.run_test(size=_SIZE) as pilot:
        await _open_posture(app, pilot)
        app.action_run_portfolio()
        await pilot.pause()

    assert bars == [None]


def _pin_wall_clock_to_asof(monkeypatch) -> None:
    """Make the unparameterised resolver read the seeded panel as of ``ASOF + 1d``.

    The real ``default_decision_bar`` runs over the seeded prices (daily bars through
    ``ASOF + 9d``); bounding it at ``ASOF + 1d`` makes it answer ``ASOF`` -- a date
    that differs from ``dt.date.today()``, so a path that skipped the resolver and
    fell back to the wall clock cannot pass for it.
    """
    real = observe.default_decision_bar
    monkeypatch.setattr(
        observe,
        "default_decision_bar",
        lambda session: real(session, today=ASOF + timedelta(days=1)),
    )


def _spy_decision_bar(monkeypatch, name: str) -> list[date]:
    """Record the ``asof`` each call to ``fund.agents.graph.<name>`` receives."""
    from fund.agents import graph

    real = getattr(graph, name)
    seen: list[date] = []

    def spy(*args, **kwargs):
        seen.append(kwargs["asof"])
        return real(*args, **kwargs)

    monkeypatch.setattr(graph, name, spy)
    return seen


def _persist_mandate(env) -> None:
    with env.get_session() as session:
        MandateRepository(session).upsert(make_mandate())
        session.commit()


@pytest.mark.asyncio
async def test_deliberation_u_resolves_the_stream_bar_from_stored_prices(
    tui_env, monkeypatch
) -> None:
    """``u`` on Deliberation streams at the stored fillable bar, not today's date."""
    _persist_mandate(tui_env)
    _pin_wall_clock_to_asof(monkeypatch)
    seen = _spy_decision_bar(monkeypatch, "stream_fund")
    app = _make_shell(tui_env, portfolio_id=PORTFOLIO_ID)
    async with app.run_test(size=_SIZE) as pilot:
        app.query_one(ContentSwitcher).current = "view-deliberation"
        app._refresh()
        await pilot.pause()
        app.action_run_portfolio()
        await pilot.pause()
        worker = app.last_worker
        assert worker is not None
        assert worker.group == "stream"
        await worker.wait()
        await pilot.pause()

    assert seen == [ASOF]


@pytest.mark.asyncio
async def test_deliberation_explicit_bar_bypasses_the_resolver(
    tui_env, monkeypatch
) -> None:
    """A caller-supplied bar is streamed as given; the resolver is never consulted."""
    _persist_mandate(tui_env)
    consulted: list[object] = []

    def _resolver(session):
        consulted.append(session)
        return date(2031, 1, 2)

    monkeypatch.setattr(observe, "default_decision_bar", _resolver)
    seen = _spy_decision_bar(monkeypatch, "stream_fund")
    app = _make_shell(tui_env, portfolio_id=PORTFOLIO_ID)
    async with app.run_test(size=_SIZE) as pilot:
        app.query_one(ContentSwitcher).current = "view-deliberation"
        app._refresh()
        await pilot.pause()
        app.action_run_portfolio(asof=ASOF)
        await pilot.pause()
        assert app.last_worker is not None
        await app.last_worker.wait()
        await pilot.pause()

    assert seen == [ASOF]
    assert consulted == []


@pytest.mark.asyncio
async def test_posture_u_runs_at_the_stored_fillable_bar(tui_env, monkeypatch) -> None:
    """``u`` on Posture hands ``run_fund`` the resolved bar via the real worker."""
    _persist_mandate(tui_env)
    _pin_wall_clock_to_asof(monkeypatch)
    seen = _spy_decision_bar(monkeypatch, "run_fund")
    app = _make_shell(tui_env, portfolio_id=PORTFOLIO_ID)
    async with app.run_test(size=_SIZE) as pilot:
        await _open_posture(app, pilot)
        app.action_run_portfolio()
        await pilot.pause()
        worker = app.last_worker
        assert worker is not None
        assert worker.group == "drive"
        await worker.wait()
        await pilot.pause()
        assert "awaiting approval" in app.last_status

    assert seen == [ASOF]


@pytest.mark.asyncio
async def test_ask_run_runs_at_the_stored_fillable_bar(tui_env, monkeypatch) -> None:
    """A confirmed Ask 'run' reaches ``run_fund`` with the resolved bar, not today."""
    _persist_mandate(tui_env)
    _pin_wall_clock_to_asof(monkeypatch)
    seen = _spy_decision_bar(monkeypatch, "run_fund")
    app = _make_shell(tui_env, portfolio_id=PORTFOLIO_ID)
    async with app.run_test(size=_SIZE) as pilot:
        view = await _open_ask(app, pilot)
        view.submit_turn("run a rebalance")
        await pilot.pause()
        assert isinstance(app.screen, ConfirmScreen)
        await pilot.click("#confirm-yes")
        await pilot.pause()
        worker = app.last_worker
        assert worker is not None
        assert worker.group == "drive"
        await worker.wait()
        await pilot.pause()
        assert "awaiting approval" in app.last_status

    assert seen == [ASOF]


@pytest.mark.asyncio
async def test_deliberation_u_streams_live_round_to_gate(tui_env) -> None:
    # Persist a mandate so the stream worker's observe.get_mandate finds it.
    with tui_env.get_session() as session:
        MandateRepository(session).upsert(make_mandate())
        session.commit()
    app = _make_shell(tui_env, portfolio_id=PORTFOLIO_ID)
    async with app.run_test(size=_SIZE) as pilot:
        app.query_one(ContentSwitcher).current = "view-deliberation"
        app._refresh()
        await pilot.pause()
        app.action_run_portfolio(asof=ASOF)  # u from Deliberation → live stream
        await pilot.pause()
        worker = app.last_worker
        assert worker is not None
        assert worker.group == "stream"
        await worker.wait()
        await pilot.pause()
        view = app.query_one("#view-deliberation", DeliberationView)
        live = view.query_one("#delib-live", DataTable)
        # The scripted round streamed its steps, ending at the place_orders gate; the
        # paused timeline stays up (the adviser just watched it build).
        assert live.display is True
        assert live.row_count >= 1
        assert live.get_cell_at(Coordinate(live.row_count - 1, 2)) == "place_orders"
        streamed_run_id = view.live_run_id
        assert streamed_run_id is not None
    with tui_env.get_session() as session:
        run = AgentRunRepository(session).get_run(streamed_run_id)
        assert run.status == "paused"  # the run reached its HITL pause


@pytest.mark.criterion("REQ-FUND-049")
@pytest.mark.asyncio
async def test_deliberation_leaves_live_mode_once_the_gate_is_resolved(tui_env) -> None:
    """Validates fund.tui._views.deliberation.DeliberationView._leave_live."""
    with tui_env.get_session() as session:
        MandateRepository(session).upsert(make_mandate())
        session.commit()
    app = _make_shell(tui_env, portfolio_id=PORTFOLIO_ID)
    async with app.run_test(size=_SIZE) as pilot:
        view = await _open_deliberation(app, pilot)
        app.action_run_portfolio(asof=ASOF)
        await pilot.pause()
        await app.last_worker.wait()
        await pilot.pause()
        streamed = view.live_run_id
        assert streamed is not None  # the timeline stands at the gate

        decisions = await _open_decisions(app, pilot)
        decisions.select_run(streamed)
        await pilot.pause()
        await _approve_candidate(app, pilot, decisions)
        await app.last_worker.wait()
        await pilot.pause()

        view = await _open_deliberation(app, pilot)
        assert view.live_run_id is None  # the round is over: back to replay
        assert view.query_one("#delib-runs", DataTable).display is True
        assert view.query_one("#delib-steps", DataTable).display is True
        assert view.query_one("#delib-live", DataTable).display is False
        app.action_barge_in()  # nothing live to steer any more
        await pilot.pause()
        assert not isinstance(app.screen, BargeInScreen)


# --- Run launch is single-flight ---------------------------------------------


class _HeldRound:
    """A rebalance stand-in that records each launch and blocks until released."""

    def __init__(self) -> None:
        self.launches: list[str] = []
        self.release = threading.Event()

    def enter(self, label: str) -> None:
        self.launches.append(label)
        self.release.wait(timeout=10)

    async def until_launched(self, pilot, count: int = 1) -> None:
        for _ in range(200):
            if len(self.launches) >= count:
                return
            await pilot.pause(0.05)
        raise AssertionError(f"expected {count} launches, saw {self.launches}")


def _hold_rounds(monkeypatch) -> _HeldRound:
    """Replace the stream and the blocking-run entry points with held stand-ins."""
    held = _HeldRound()

    def fake_stream_fund(*_args, **_kwargs):
        held.enter("stream")
        return
        yield  # a generator that ends without a step

    def fake_apply_action(action, **_kwargs):
        held.enter(action)
        return SimpleNamespace(message="run done")

    monkeypatch.setattr("fund.agents.graph.stream_fund", fake_stream_fund)
    monkeypatch.setattr("fund.actions.apply_action", fake_apply_action)
    return held


def _seed_mandate(env) -> None:
    with env.get_session() as session:
        MandateRepository(session).upsert(make_mandate())
        session.commit()


@pytest.mark.asyncio
async def test_second_u_is_refused_while_a_stream_is_in_flight(
    tui_env, monkeypatch
) -> None:
    """The live timeline stays empty until the first agent reports, so ``u`` is easy
    to press twice; a second concurrent round would double the LLM spend and open a
    competing gate."""
    _seed_mandate(tui_env)
    held = _hold_rounds(monkeypatch)
    app = _make_shell(tui_env, portfolio_id=PORTFOLIO_ID)
    async with app.run_test(size=_SIZE) as pilot:
        app.query_one(ContentSwitcher).current = "view-deliberation"
        app._refresh()
        await pilot.pause()
        app.action_run_portfolio(asof=ASOF)
        await held.until_launched(pilot)
        first = app.last_worker

        app.action_run_portfolio(asof=ASOF)
        await pilot.pause(0.2)
        assert "already in progress" in app.last_status
        assert app.last_worker is first
        assert held.launches == ["stream"]

        held.release.set()
        await first.wait()
        await pilot.pause()

        app.action_run_portfolio(asof=ASOF)  # the guard clears once the round ends
        await app.last_worker.wait()
        assert held.launches == ["stream", "stream"]


@pytest.mark.asyncio
async def test_run_in_flight_from_posture_refuses_deliberation_and_ask_runs(
    tui_env, monkeypatch
) -> None:
    """The blocking and streamed runs sit in different worker groups, so only a
    shared guard stops one from starting while the other still runs."""
    _seed_mandate(tui_env)
    held = _hold_rounds(monkeypatch)
    app = _make_shell(tui_env, portfolio_id=PORTFOLIO_ID)
    async with app.run_test(size=_SIZE) as pilot:
        await _open_posture(app, pilot)
        app.action_run_portfolio(asof=ASOF)
        await held.until_launched(pilot)
        first = app.last_worker

        app.query_one(ContentSwitcher).current = "view-deliberation"
        app._refresh()
        await pilot.pause()
        app.action_run_portfolio(asof=ASOF)
        await pilot.pause(0.2)
        assert "already in progress" in app.last_status

        ask_view = SimpleNamespace(append_log=lambda *_a, **_k: None)
        ask_run = ResolvedAction("run", None, PORTFOLIO_ID, None)
        assert app._dispatch_ask_action(ask_view, ask_run) is None
        await pilot.pause(0.2)
        assert held.launches == ["run"]

        held.release.set()
        await first.wait()


@pytest.mark.asyncio
async def test_deliberation_u_stream_appends_a_run_audit_row(tui_env) -> None:
    """A streamed round leaves the same human ``run`` audit row a blocking one does."""
    with tui_env.get_session() as session:
        MandateRepository(session).upsert(make_mandate())
        session.commit()
    app = _make_shell(tui_env, portfolio_id=PORTFOLIO_ID)
    async with app.run_test(size=_SIZE) as pilot:
        view = await _open_deliberation(app, pilot)
        app.action_run_portfolio(asof=ASOF)
        await pilot.pause()
        worker = app.last_worker
        assert worker is not None
        await worker.wait()
        await pilot.pause()
        streamed_run_id = view.live_run_id
        assert streamed_run_id is not None
    with tui_env.get_session() as session:
        rows = HumanAuditLogRepository(session).list_recent(action="run")
        assert [(row.run_id, row.target, row.actor) for row in rows] == [
            (streamed_run_id, "rebalance", "human")
        ]
        assert rows[0].portfolio_id == PORTFOLIO_ID


def _held_stream(calls: list[uuid.UUID], release: threading.Event):
    """A ``stream_fund`` stand-in: one live step, then blocked until ``release``.

    Records every portfolio it is started for, so a test can count how many rounds
    the shell launched; the held step keeps the round in flight (no committed row yet).
    """

    def _stream(model, mandate, *, portfolio_id, asof, **_kwargs):
        calls.append(portfolio_id)
        run_id = uuid.uuid4()
        yield StreamEvent(
            kind="step",
            run_id=run_id,
            index=0,
            agent="economist",
            step="report",
            status=StepStatus.LIVE,
            text="macro read",
        )
        release.wait(timeout=10)
        yield StreamEvent(
            kind="incomplete",
            run_id=run_id,
            index=1,
            agent="orchestrator",
            step="place_orders",
            status=StepStatus.PENDING,
            text="pipeline ended before the gate",
        )

    return _stream


async def _wait_on_loop(predicate, *, timeout: float = 5.0) -> bool:
    """Poll ``predicate`` on the loop until it holds or ``timeout`` elapses."""
    deadline = asyncio.get_running_loop().time() + timeout
    while asyncio.get_running_loop().time() < deadline:
        if predicate():
            return True
        await asyncio.sleep(0.02)
    return predicate()


@pytest.mark.asyncio
async def test_run_refused_while_a_round_is_already_in_flight(
    tui_env, monkeypatch
) -> None:
    with tui_env.get_session() as session:
        MandateRepository(session).upsert(make_mandate())
        session.commit()
    calls: list[uuid.UUID] = []
    release = threading.Event()
    monkeypatch.setattr("fund.agents.graph.stream_fund", _held_stream(calls, release))
    app = _make_shell(tui_env, portfolio_id=PORTFOLIO_ID)
    blocking_runs: list[str] = []
    app._run_worker = lambda *_a, **_k: blocking_runs.append("run")  # type: ignore[method-assign]
    try:
        async with app.run_test(size=_SIZE) as pilot:
            app.query_one(ContentSwitcher).current = "view-deliberation"
            app._refresh()
            await pilot.pause()
            app.action_run_portfolio(asof=ASOF)  # first u: the round starts streaming
            assert await _wait_on_loop(lambda: len(calls) == 1)
            app.action_run_portfolio(asof=ASOF)  # impatient second u
            await pilot.pause(0.3)
            # One round only: a second thread would interleave into the same live
            # table and race the first for the run / gate rows.
            assert len(calls) == 1
            assert "already in progress" in app.last_status
            # The blocking Posture launchpad is refused too while a round streams.
            await _open_posture(app, pilot)
            app.action_run_portfolio(asof=ASOF)
            await pilot.pause()
            assert blocking_runs == []
            assert "already in progress" in app.last_status
            release.set()
            assert await _wait_on_loop(
                lambda: not any(w.group == "stream" for w in app.workers)
            )
    finally:
        release.set()


@pytest.mark.asyncio
async def test_ask_run_refused_while_a_round_is_already_in_flight(
    tui_env, monkeypatch
) -> None:
    with tui_env.get_session() as session:
        MandateRepository(session).upsert(make_mandate())
        session.commit()
    calls: list[uuid.UUID] = []
    release = threading.Event()
    monkeypatch.setattr("fund.agents.graph.stream_fund", _held_stream(calls, release))
    app = _make_shell(tui_env, portfolio_id=PORTFOLIO_ID)
    blocking_runs: list[str] = []
    app._run_worker = lambda *_a, **_k: blocking_runs.append("run")  # type: ignore[method-assign]
    try:
        async with app.run_test(size=_SIZE) as pilot:
            app.query_one(ContentSwitcher).current = "view-deliberation"
            app._refresh()
            await pilot.pause()
            app.action_run_portfolio(asof=ASOF)  # a round is streaming
            assert await _wait_on_loop(lambda: len(calls) == 1)
            view = await _open_ask(app, pilot)
            view.submit_turn("run a rebalance")
            await pilot.pause()
            assert isinstance(app.screen, ConfirmScreen)
            await pilot.click("#confirm-yes")
            await pilot.pause(0.3)
            # The Ask verb is a second entry point to the same round: it must not open
            # a second run / gate for the bar next to the one still streaming.
            assert blocking_runs == []
            assert len(calls) == 1
            assert app.last_worker is None  # nothing dispatched
            assert "already in progress" in app.last_status
            release.set()
            assert await _wait_on_loop(
                lambda: not any(w.group == "stream" for w in app.workers)
            )
    finally:
        release.set()


@pytest.mark.asyncio
async def test_freeze_mid_stream_leaves_no_approvable_gate(
    shell_env, monkeypatch
) -> None:
    """A freeze pressed while a round streams is not outrun by the gate it reaches.

    The freeze rejects committed paused gates only, and the in-flight round's run row
    is not one of them; without a re-check at the gate the round would commit a
    ``paused`` run the adviser can still approve on a frozen portfolio.
    """
    from fund.actions import apply_action

    with shell_env.get_session() as session:
        MandateRepository(session).upsert(make_mandate())
        session.commit()
    proceed = threading.Event()
    run_ids: list[uuid.UUID] = []

    def _stream(model, mandate, *, portfolio_id, asof, session, **_kwargs):
        repo = AgentRunRepository(session)
        run = repo.create_run(
            portfolio_id=portfolio_id,
            asof=asof,
            seed=1,
            universe=[],
            optimizer_config={},
        )
        # SQLite admits one writer, so a round holding its run row uncommitted would
        # queue the adviser's freeze until it timed out; Postgres lets both through.
        # A committed ``running`` row is no paused gate either, so the race holds.
        session.commit()
        run_ids.append(run.id)
        yield StreamEvent(
            kind="step",
            run_id=run.id,
            index=0,
            agent="economist",
            step="report",
            status=StepStatus.LIVE,
            text="macro read",
        )
        proceed.wait(timeout=10)
        repo.mark_paused(run.id)
        yield StreamEvent(
            kind="paused",
            run_id=run.id,
            index=1,
            agent="orchestrator",
            step="place_orders",
            status=StepStatus.PENDING,
            text="awaiting the execution gate",
            payload={"action_requests": []},
        )

    monkeypatch.setattr("fund.agents.graph.stream_fund", _stream)
    app = _make_shell(shell_env, portfolio_id=PORTFOLIO_ID)
    try:
        async with app.run_test(size=_SIZE) as pilot:
            view = await _open_deliberation(app, pilot)
            app.action_run_portfolio(asof=ASOF)
            assert await _wait_on_loop(lambda: view.live_run_id is not None)
            worker = app.last_worker
            assert worker is not None
            with shell_env.get_session() as session:  # the adviser presses `k`
                apply_action(
                    "freeze",
                    session=session,
                    scope="portfolio",
                    portfolio_id=PORTFOLIO_ID,
                    rationale="drawdown breach",
                )
                session.commit()
            proceed.set()
            await worker.wait()
            await pilot.pause()
            assert "frozen" in app.last_status
            assert view.live_run_id is None  # nothing left to follow at a halted gate
    finally:
        proceed.set()
    with shell_env.get_session() as session:
        repo = AgentRunRepository(session)
        assert repo.get_run(run_ids[0]).status == "rejected"
        assert repo.list_paused_runs(PORTFOLIO_ID) == []


@pytest.mark.asyncio
async def test_stream_ending_incomplete_reports_why_on_the_status_bar(
    tui_env, monkeypatch
) -> None:
    """A round that ends with no ticket drops to replay but says why it ended."""
    with tui_env.get_session() as session:
        MandateRepository(session).upsert(make_mandate())
        session.commit()
    reason = "delegation round cap reached before a ticket"

    def _stream(model, mandate, *, portfolio_id, asof, session, **_kwargs):
        repo = AgentRunRepository(session)
        run = repo.create_run(
            portfolio_id=portfolio_id,
            asof=asof,
            seed=1,
            universe=[],
            optimizer_config={},
        )
        repo.finalize_run(run.id, weights={}, status="incomplete")
        yield StreamEvent(
            kind="step",
            run_id=run.id,
            index=0,
            agent="economist",
            step="report",
            status=StepStatus.LIVE,
            text="macro read",
        )
        yield StreamEvent(
            kind="incomplete",
            run_id=run.id,
            index=1,
            agent="orchestrator",
            step="place_orders",
            status=StepStatus.PENDING,
            text=reason,
        )

    monkeypatch.setattr("fund.agents.graph.stream_fund", _stream)
    app = _make_shell(tui_env, portfolio_id=PORTFOLIO_ID)
    async with app.run_test(size=_SIZE) as pilot:
        view = await _open_deliberation(app, pilot)
        app.action_run_portfolio(asof=ASOF)
        await pilot.pause()
        worker = app.last_worker
        assert worker is not None
        await worker.wait()
        await pilot.pause()
        assert view.live_run_id is None  # nothing to act on: back to replay
        assert reason in app.last_status
        assert reason in str(app.query_one("#status-bar", Static).render())


@pytest.mark.asyncio
async def test_quit_with_barge_in_open_releases_the_stream_thread(
    shell_env, monkeypatch
) -> None:
    """Quitting while a barge-in holds the stream must not strand its worker thread.

    The overlay's resolve callback is what re-arms the stream, and it never runs when
    the app quits with the overlay open. A thread worker cannot be killed and executor
    threads are joined at exit, so a hold that only the overlay can release would leave
    the process alive after the UI is gone.
    """
    with shell_env.get_session() as session:
        MandateRepository(session).upsert(make_mandate())
        session.commit()
    resumed = threading.Event()
    proceed = threading.Event()
    stream_closed = threading.Event()

    def _stream(model, mandate, *, portfolio_id, asof, **_kwargs):
        run_id = uuid.uuid4()
        try:
            for index in range(3):
                if index == 1:
                    resumed.set()  # the worker cleared the first step boundary
                    proceed.wait(timeout=10)
                yield StreamEvent(
                    kind="step",
                    run_id=run_id,
                    index=index,
                    agent="economist",
                    step="report",
                    status=StepStatus.LIVE,
                    text=f"step {index}",
                )
        finally:
            stream_closed.set()

    monkeypatch.setattr("fund.agents.graph.stream_fund", _stream)
    app = _make_shell(shell_env, portfolio_id=PORTFOLIO_ID)
    try:
        async with app.run_test(size=_SIZE) as pilot:
            view = await _open_deliberation(app, pilot)
            app.action_run_portfolio(asof=ASOF)
            assert await _wait_on_loop(resumed.is_set)
            app.action_barge_in()  # hold the stream at its next step boundary
            await pilot.pause()
            assert isinstance(app.screen, BargeInScreen)
            proceed.set()
            live = view.query_one("#delib-live", DataTable)
            assert await _wait_on_loop(lambda: live.row_count == 2)
            await pilot.press("ctrl+q")  # a priority binding: fires under the overlay
            await pilot.pause()
        assert await asyncio.to_thread(stream_closed.wait, 5.0), (
            "the stream worker is still blocked after the app quit"
        )
    finally:
        proceed.set()
        app._stream_resume.set()  # never leave the blocked thread to hang pytest


@pytest.mark.criterion("REQ-FUND-049")
@pytest.mark.asyncio
async def test_deliberation_leaves_live_mode_once_the_gate_is_decided(tui_env) -> None:
    """Validates fund.tui._views.deliberation.DeliberationView._leave_live.

    A streamed round's timeline stands at its gate, then yields to replay.

    While the run still awaits approval the tail stays up (barge-in needs it); once the
    adviser approves, the view must not keep claiming LIVE for a finalised run.
    """
    with tui_env.get_session() as session:
        MandateRepository(session).upsert(make_mandate())
        session.commit()
    app = _make_shell(tui_env, portfolio_id=PORTFOLIO_ID)
    async with app.run_test(size=_SIZE) as pilot:
        view = await _open_deliberation(app, pilot)
        app.action_run_portfolio(asof=ASOF)
        await pilot.pause()
        await app.last_worker.wait()
        await pilot.pause()
        run_id = view.live_run_id
        assert run_id is not None
        app._refresh()  # a poll tick while the gate still stands keeps the tail
        assert view.live_run_id == run_id

        decisions = await _open_decisions(app, pilot)
        decisions.select_run(run_id)
        await pilot.pause()
        await _approve_candidate(app, pilot, decisions)
        await app.last_worker.wait()
        await pilot.pause()
        assert "approved" in app.last_status

        await _open_deliberation(app, pilot)  # the adviser returns to Deliberation
        assert view.live_run_id is None
        assert view.live_portfolio_id is None  # barge-in has no finalised run to target
        assert view.query_one("#delib-live", DataTable).display is False
        assert view.query_one("#delib-runs", DataTable).display is True
        assert view.selected_run_id == run_id  # the run just watched stays in view


@pytest.mark.asyncio
async def test_deliberation_drops_a_finished_tail_when_focus_moves_away(
    tui_env,
) -> None:
    with tui_env.get_session() as session:
        MandateRepository(session).upsert(make_mandate())
        session.commit()
    app = _make_shell(tui_env, portfolio_id=PORTFOLIO_ID)
    async with app.run_test(size=_SIZE) as pilot:
        view = await _open_deliberation(app, pilot)
        app.action_run_portfolio(asof=ASOF)
        await pilot.pause()
        await app.last_worker.wait()
        await pilot.pause()
        assert view.live_run_id is not None  # standing at the gate for PORTFOLIO_ID

        app.focus_portfolio(_PID_B)
        await pilot.pause()

        assert view.live_run_id is None  # another portfolio's tail must not linger
        assert view.selected_run_id is None  # and its run is not carried over


@pytest.mark.asyncio
async def test_deliberation_keeps_the_tail_while_its_run_is_still_in_flight(
    tui_env,
) -> None:
    app = _make_shell(tui_env, portfolio_id=PORTFOLIO_ID)
    async with app.run_test(size=_SIZE) as pilot:
        view = await _open_deliberation(app, pilot)
        with tui_env.get_session() as session:
            run = AgentRunRepository(session).create_run(
                portfolio_id=PORTFOLIO_ID,
                asof=ASOF,
                seed=1,
                universe=[],
                optimizer_config={},
            )
            session.commit()
            run_id = run.id
        assert app._streaming is False  # the window before the stream latches LIVE
        view.start_live(run_id, PORTFOLIO_ID)

        app._refresh()  # a poll tick lands while the run row reads as pending

        assert view.live_run_id == run_id


@pytest.mark.asyncio
async def test_barge_in_is_inert_once_the_live_run_was_decided_elsewhere(
    tui_env,
) -> None:
    with tui_env.get_session() as session:
        MandateRepository(session).upsert(make_mandate())
        session.commit()
    app = _make_shell(tui_env, portfolio_id=PORTFOLIO_ID)
    async with app.run_test(size=_SIZE) as pilot:
        view = await _open_deliberation(app, pilot)
        app.action_run_portfolio(asof=ASOF)
        await pilot.pause()
        await app.last_worker.wait()
        await pilot.pause()
        run_id = view.live_run_id
        assert run_id is not None
        with tui_env.get_session() as session:  # decided by another session
            AgentRunRepository(session).get_run(run_id).status = "completed"
            session.commit()

        app.action_barge_in()  # before any poll tick repainted the view
        await pilot.pause()

        assert not isinstance(app.screen, BargeInScreen)
        assert view.live_run_id is None
        assert "live Deliberation" in app.last_status


# --- Barge-in: PM directive overlay + `b` hotkey (T8) -------------------------


def test_import_bargein_is_light() -> None:
    code = (
        "import sys, fund.tui.barge_in; "
        "assert 'deepagents' not in sys.modules, 'deepagents leaked at import'; "
        "assert 'langgraph' not in sys.modules, 'langgraph leaked at import'; "
        "print('ok')"
    )
    result = subprocess.run(  # noqa: S603 — fixed argv, our own interpreter
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr
    assert "ok" in result.stdout


@pytest.mark.asyncio
async def test_bargein_screen_sends_directive_and_remember_flag(shell_env) -> None:
    app = _make_shell(shell_env)
    results: list[BargeInResult | None] = []
    async with app.run_test(size=_SIZE) as pilot:
        await pilot.pause()
        app.push_screen(BargeInScreen("economist · report · #0"), results.append)
        await pilot.pause()
        screen = app.screen
        assert isinstance(screen, BargeInScreen)
        screen.query_one("#bargein-text", Input).value = "Trim AAA before committing."
        screen.query_one("#bargein-remember", Checkbox).value = True
        screen._submit()
        await pilot.pause()
        assert results[-1] == BargeInResult(
            text="Trim AAA before committing.", remember=True
        )
        # An empty directive is a no-op: dismiss ``None`` (resume unchanged).
        app.push_screen(BargeInScreen("gate"), results.append)
        await pilot.pause()
        app.screen._submit()
        await pilot.pause()
        assert results[-1] is None


@pytest.mark.asyncio
async def test_barge_in_inert_without_a_live_round(tui_env) -> None:
    app = _make_shell(tui_env, portfolio_id=PORTFOLIO_ID)
    async with app.run_test(size=_SIZE) as pilot:
        await _open_posture(app, pilot)  # not Deliberation → inert
        app.action_barge_in()
        await pilot.pause()
        assert app.last_worker is None
        assert not isinstance(app.screen, BargeInScreen)
        assert "live Deliberation" in app.last_status
        # On Deliberation but with no live round → still inert (nothing to barge into).
        app.query_one(ContentSwitcher).current = "view-deliberation"
        app._refresh()
        await pilot.pause()
        app.action_barge_in()
        await pilot.pause()
        assert not isinstance(app.screen, BargeInScreen)


@pytest.mark.asyncio
async def test_barge_in_at_gate_responds_and_regates(tui_env) -> None:
    with tui_env.get_session() as session:
        MandateRepository(session).upsert(make_mandate())
        session.commit()
    app = _make_shell(
        tui_env,
        portfolio_id=PORTFOLIO_ID,
        model_factory=lambda: ScriptedFundModel(
            universe=UNIVERSE, weights=tui_env.expected, max_orders=2
        ),
    )
    async with app.run_test(size=_SIZE) as pilot:
        app.query_one(ContentSwitcher).current = "view-deliberation"
        app._refresh()
        await pilot.pause()
        app.action_run_portfolio(asof=ASOF)  # stream the round to the gate
        await pilot.pause()
        await app.last_worker.wait()
        await pilot.pause()
        view = app.query_one("#view-deliberation", DeliberationView)
        run_id = view.live_run_id
        assert run_id is not None
        assert app._stream_resume.is_set()  # not paused — it reached the gate

        app.action_barge_in()  # b
        await pilot.pause()
        screen = app.screen
        assert isinstance(screen, BargeInScreen)
        assert "place_orders" in screen._paused_at  # overlay shows where it paused
        assert (
            not app._stream_resume.is_set()
        )  # the live stream is held during barge-in
        screen.query_one("#bargein-text", Input).value = "Trim AAA before committing."
        screen._submit()
        await pilot.pause()
        assert app._stream_resume.is_set()  # resumed on resolve
        worker = app.last_worker
        assert worker is not None
        await worker.wait()
        await pilot.pause()
        assert "responded" in app.last_status
    with tui_env.get_session() as session:
        run = AgentRunRepository(session).get_run(run_id)
        assert run.status == "responded"  # alive, still awaiting approval
        rows = HumanAuditLogRepository(session).list_recent(action="respond")
        assert len(rows) == 1
        assert rows[0].run_id == run_id


def _stream_held_after_first_step(
    monkeypatch, run_id: uuid.UUID, *, reaches_gate: bool
) -> threading.Event:
    """Stand in for ``stream_fund``: one step, then block until the returned event."""
    release = threading.Event()
    events = _scripted_stream(run_id)

    def fake_stream_fund(*_args, **_kwargs):
        yield events[0]
        release.wait(timeout=10)
        yield from events[1:] if reaches_gate else events[1:2]

    monkeypatch.setattr("fund.agents.graph.stream_fund", fake_stream_fund)
    return release


def _record_actions(monkeypatch) -> list[dict[str, Any]]:
    calls: list[dict[str, Any]] = []

    def fake_apply_action(action, **kwargs):
        calls.append({"action": action, **kwargs})
        return SimpleNamespace(message=f"{action} done")

    monkeypatch.setattr("fund.actions.apply_action", fake_apply_action)
    return calls


async def _send_barge_in_mid_stream(app, pilot, run_id: uuid.UUID, directive: str):
    view = app.query_one("#view-deliberation", DeliberationView)
    for _ in range(200):
        if view.live_run_id == run_id:
            break
        await pilot.pause(0.05)
    assert view.live_run_id == run_id
    app.action_barge_in()
    await pilot.pause()
    screen = app.screen
    assert isinstance(screen, BargeInScreen)
    screen.query_one("#bargein-text", Input).value = directive
    screen._submit()
    await pilot.pause(0.3)


@pytest.mark.asyncio
async def test_barge_in_mid_stream_is_delivered_after_the_gate_commits(
    tui_env, monkeypatch
) -> None:
    """The run row is only flushed until the stream worker commits at the end of the
    round, so a ``respond`` dispatched mid-stream cannot see it (``no agent_run``) and
    the directive is lost; it has to wait for the committed gate."""
    _seed_mandate(tui_env)
    run_id = uuid.uuid4()
    release = _stream_held_after_first_step(monkeypatch, run_id, reaches_gate=True)
    calls = _record_actions(monkeypatch)
    app = _make_shell(tui_env, portfolio_id=PORTFOLIO_ID)
    async with app.run_test(size=_SIZE) as pilot:
        await _open_deliberation(app, pilot)
        app.action_run_portfolio(asof=ASOF)
        stream = app.last_worker
        try:
            await _send_barge_in_mid_stream(app, pilot, run_id, "Trim AAA.")
            assert calls == []
            assert "queued" in app.last_status
        finally:
            release.set()
        await stream.wait()
        await pilot.pause()
        await app.last_worker.wait()
        assert [c["action"] for c in calls] == ["respond"]
        assert calls[0]["run_id"] == run_id
        assert calls[0]["portfolio_id"] == PORTFOLIO_ID
        assert calls[0]["pm_directive"] == "Trim AAA."


@pytest.mark.asyncio
async def test_barge_in_queued_mid_stream_is_dropped_when_no_gate_is_reached(
    tui_env, monkeypatch
) -> None:
    _seed_mandate(tui_env)
    run_id = uuid.uuid4()
    release = _stream_held_after_first_step(monkeypatch, run_id, reaches_gate=False)
    calls = _record_actions(monkeypatch)
    app = _make_shell(tui_env, portfolio_id=PORTFOLIO_ID)
    async with app.run_test(size=_SIZE) as pilot:
        await _open_deliberation(app, pilot)
        app.action_run_portfolio(asof=ASOF)
        stream = app.last_worker
        try:
            await _send_barge_in_mid_stream(app, pilot, run_id, "Trim AAA.")
            assert calls == []
        finally:
            release.set()
        await stream.wait()
        await pilot.pause()
        assert calls == []
        assert "dropped" in app.last_status


@pytest.mark.asyncio
async def test_barge_in_queued_mid_stream_keeps_the_stream_failure_reason(
    tui_env, monkeypatch
) -> None:
    """A stream that dies drops the queued directive, but the one-line status must
    still say why the run failed, not only that the directive was dropped."""
    _seed_mandate(tui_env)
    run_id = uuid.uuid4()
    release = threading.Event()
    events = _scripted_stream(run_id)

    def failing_stream_fund(*_args, **_kwargs):
        yield events[0]
        release.wait(timeout=10)
        raise RuntimeError("provider exploded")

    monkeypatch.setattr("fund.agents.graph.stream_fund", failing_stream_fund)
    calls = _record_actions(monkeypatch)
    app = _make_shell(tui_env, portfolio_id=PORTFOLIO_ID)
    async with app.run_test(size=_SIZE) as pilot:
        await _open_deliberation(app, pilot)
        app.action_run_portfolio(asof=ASOF)
        stream = app.last_worker
        try:
            await _send_barge_in_mid_stream(app, pilot, run_id, "Trim AAA.")
        finally:
            release.set()
        await stream.wait()
        await pilot.pause()
        assert calls == []
        assert "provider exploded" in app.last_status
        assert "dropped" in app.last_status


@pytest.mark.asyncio
async def test_second_barge_in_mid_stream_says_it_replaces_the_queued_one(
    tui_env, monkeypatch
) -> None:
    """Only one directive can wait for the gate, so a second one replaces the first;
    the status says so and only the latest text is delivered."""
    _seed_mandate(tui_env)
    run_id = uuid.uuid4()
    release = _stream_held_after_first_step(monkeypatch, run_id, reaches_gate=True)
    calls = _record_actions(monkeypatch)
    app = _make_shell(tui_env, portfolio_id=PORTFOLIO_ID)
    async with app.run_test(size=_SIZE) as pilot:
        await _open_deliberation(app, pilot)
        app.action_run_portfolio(asof=ASOF)
        stream = app.last_worker
        try:
            await _send_barge_in_mid_stream(app, pilot, run_id, "Trim AAA.")
            assert "replac" not in app.last_status
            await _send_barge_in_mid_stream(app, pilot, run_id, "Keep 5% cash.")
            assert "replac" in app.last_status
        finally:
            release.set()
        await stream.wait()
        await pilot.pause()
        await app.last_worker.wait()
        assert [c["pm_directive"] for c in calls] == ["Keep 5% cash."]


# --- Decisions e/edit + s/steer (view-scoped bindings) (T9) -------------------


@pytest.mark.criterion("REQ-FUND-050")
@pytest.mark.asyncio
async def test_decisions_edit_commits_edited_weights(tui_env) -> None:
    """Validates fund.tui._mixins.decisions.DecisionsMixin.action_edit_decision."""
    app = _make_shell(tui_env)
    async with app.run_test(size=_SIZE) as pilot:
        view = await _open_decisions(app, pilot)
        view.select_run(tui_env.run_id)
        view.select_candidate(MEAN_RISK)
        await pilot.pause()
        app.action_edit_decision()
        await pilot.pause()
        screen = app.screen
        assert isinstance(screen, OrderEditScreen)
        screen.query_one("#edit-weights", Input).value = "AAA:0.5, BBB:0.5"
        screen._submit()
        await pilot.pause()
        worker = app.last_worker
        assert worker is not None
        await worker.wait()
        await pilot.pause()
        assert "edited" in app.last_status
    with tui_env.get_session() as session:
        run = AgentRunRepository(session).get_run(tui_env.run_id)
        assert run.status == "completed"
        assert run.weights == {
            "AAA": 0.5,
            "BBB": 0.5,
        }  # the human override, not the LLM
        rows = HumanAuditLogRepository(session).list_recent(action="edit")
        assert len(rows) == 1
        assert rows[0].override_flag is True


@pytest.mark.criterion("REQ-FUND-050")
@pytest.mark.asyncio
async def test_decisions_e_binding_is_edit_not_export(tui_env) -> None:
    """Validates fund.tui._mixins.decisions.DecisionsMixin.action_edit_decision."""
    app = _make_shell(tui_env)
    async with app.run_test(size=_SIZE) as pilot:
        view = await _open_decisions(app, pilot)
        view.select_run(tui_env.run_id)
        view.select_candidate(MEAN_RISK)
        await pilot.pause()
        table = view.query_one("#decisions-table", DataTable)
        table.focus()
        await pilot.pause()
        await pilot.press("e")  # view-scoped → edit, not the global Audit export
        await pilot.pause()
        assert isinstance(app.screen, OrderEditScreen)


@pytest.mark.asyncio
async def test_decisions_steer_responds_and_regates(tui_env) -> None:
    app = _make_shell(
        tui_env,
        model_factory=lambda: ScriptedFundModel(
            universe=UNIVERSE, weights=tui_env.expected, max_orders=2
        ),
    )
    async with app.run_test(size=_SIZE) as pilot:
        view = await _open_decisions(app, pilot)
        view.select_run(tui_env.run_id)
        await pilot.pause()
        app.action_steer_decision()
        await pilot.pause()
        screen = app.screen
        assert isinstance(screen, BargeInScreen)
        screen.query_one("#bargein-text", Input).value = "Trim AAA before committing."
        screen._submit()
        await pilot.pause()
        worker = app.last_worker
        assert worker is not None
        await worker.wait()
        await pilot.pause()
        assert "responded" in app.last_status
    with tui_env.get_session() as session:
        run = AgentRunRepository(session).get_run(tui_env.run_id)
        assert run.status == "responded"


@pytest.mark.asyncio
async def test_decisions_edit_steer_inert_without_selection(tui_env) -> None:
    app = _make_shell(tui_env)
    async with app.run_test(size=_SIZE) as pilot:
        await _open_decisions(app, pilot)  # nothing selected
        app.action_edit_decision()
        await pilot.pause()
        assert not isinstance(app.screen, OrderEditScreen)
        assert "select a paused gate" in app.last_status
        app.action_steer_decision()
        await pilot.pause()
        assert not isinstance(app.screen, BargeInScreen)


@pytest.mark.criterion("REQ-FUND-050")
@pytest.mark.asyncio
async def test_decisions_edit_error_shows_typed_brackets_verbatim(tui_env) -> None:
    # _parse_weights echoes the adviser's text via !r; a markup-parsing error line
    # rejects "[/x]" (MarkupError) and drops "[AAPL]", killing the weight editor.
    """Validates fund.tui._mixins.decisions.DecisionsMixin.action_edit_decision."""
    app = _make_shell(tui_env)
    async with app.run_test(size=_SIZE) as pilot:
        view = await _open_decisions(app, pilot)
        view.select_run(tui_env.run_id)
        view.select_candidate(MEAN_RISK)
        await pilot.pause()
        app.action_edit_decision()
        await pilot.pause()
        screen = app.screen
        assert isinstance(screen, OrderEditScreen)
        for typed in ("[/x]", "[AAPL]"):
            screen.query_one("#edit-weights", Input).value = typed
            screen._submit()
            await pilot.pause()
            assert isinstance(app.screen, OrderEditScreen)  # editor stays open
            shown = str(screen.query_one("#edit-error", Static).render())
            assert typed in shown


def test_parse_weights_rejects_garbage_and_parses_pairs() -> None:
    from fund.tui.app import _parse_weights

    assert _parse_weights("AAA:0.6, BBB:0.4") == {"AAA": 0.6, "BBB": 0.4}
    with pytest.raises(ValueError, match="ticker:weight"):
        _parse_weights("AAA 0.6")
    with pytest.raises(ValueError, match="weight"):
        _parse_weights("AAA:oops")


def test_parse_weights_resolves_tickers_against_the_proposed_tickers() -> None:
    from fund.tui.app import _parse_weights

    allowed = {"AAA", "BBB", "CCC"}
    # A lowercase entry resolves to the canonical ticker instead of a phantom name.
    assert _parse_weights("aaa:0.6, Bbb:0.4", allowed=allowed) == {
        "AAA": 0.6,
        "BBB": 0.4,
    }
    with pytest.raises(
        ValueError, match="unknown ticker 'ZZZ'; not among the proposed tickers"
    ):
        _parse_weights("AAA:0.8, ZZZ:0.2", allowed=allowed)
    # The same name twice would let the second weight silently replace the first.
    with pytest.raises(ValueError, match="duplicate ticker 'AAA'"):
        _parse_weights("AAA:0.5, aaa:0.5", allowed=allowed)


@pytest.mark.asyncio
async def test_order_edit_prefill_committed_unchanged_stays_within_budget(
    shell_env,
) -> None:
    # Thirds are the worst case for a rounded pre-fill: 3 x 0.3333 sums to 0.9999,
    # outside risk_check's 1e-6 budget tolerance.
    weights = {"AAA": 1 / 3, "BBB": 1 / 3, "CCC": 1 / 3}
    committed: list[dict[str, float] | None] = []
    app = _make_shell(shell_env)
    async with app.run_test(size=_SIZE) as pilot:
        app.push_screen(OrderEditScreen(weights), committed.append)
        await pilot.pause()
        app.screen._submit()
        await pilot.pause()
    assert committed and committed[0] is not None
    assert abs(sum(committed[0].values()) - 1.0) <= 1e-6


@pytest.mark.criterion("REQ-FUND-050")
@pytest.mark.asyncio
async def test_decisions_edit_prefills_the_picked_candidates_weights(tui_env) -> None:
    """Validates fund.tui._mixins.decisions.DecisionsMixin._proposed_weights: the
    editor starts from the picked candidate's audited weights at full precision,
    never from rounded figures the model typed, so an unchanged edit places exactly
    what was computed."""
    from fund.tui.app import _parse_weights

    with tui_env.get_session() as session:
        candidate_set = observe.candidate_set(session, tui_env.run_id)
        audited = dict(candidate_set.candidate(MEAN_RISK).weights)
    app = _make_shell(tui_env)
    async with app.run_test(size=_SIZE) as pilot:
        view = await _open_decisions(app, pilot)
        view.select_run(tui_env.run_id)
        view.select_candidate(MEAN_RISK)
        await pilot.pause()
        app.action_edit_decision()
        await pilot.pause()
        screen = app.screen
        assert isinstance(screen, OrderEditScreen)
        seeded = _parse_weights(screen.query_one("#edit-weights", Input).value)
    assert seeded.keys() == audited.keys()
    assert all(abs(seeded[k] - audited[k]) <= 1e-9 for k in audited)


@pytest.mark.criterion("REQ-FUND-050")
@pytest.mark.asyncio
async def test_decisions_edit_with_unknown_ticker_keeps_editor_open(tui_env) -> None:
    """Validates fund.tui._mixins.decisions.DecisionsMixin.action_edit_decision."""
    app = _make_shell(tui_env)
    async with app.run_test(size=_SIZE) as pilot:
        view = await _open_decisions(app, pilot)
        view.select_run(tui_env.run_id)
        view.select_candidate(MEAN_RISK)
        await pilot.pause()
        app.action_edit_decision()
        await pilot.pause()
        screen = app.screen
        assert isinstance(screen, OrderEditScreen)
        # Sums to 1 and is long-only, so risk_check alone would wave it through.
        screen.query_one("#edit-weights", Input).value = "AAA:0.5, BBB:0.3, ZZZ:0.2"
        screen._submit()
        await pilot.pause()
        assert app.screen is screen  # the editor stays open on the typo
        error = str(screen.query_one("#edit-error", Static).render())
        assert "ZZZ" in error
        assert "proposed tickers" in error
        assert app.last_worker is None  # nothing was dispatched
    with tui_env.get_session() as session:
        run = AgentRunRepository(session).get_run(tui_env.run_id)
        assert run.status == "paused"


# --- Remember persistence: barge-in/steer remember flag (T11) -----------------


@pytest.mark.asyncio
async def test_steer_remember_persists_directive_to_mandate(tui_env) -> None:
    with tui_env.get_session() as session:
        MandateRepository(session).upsert(make_mandate())
        session.commit()
    app = _make_shell(
        tui_env,
        portfolio_id=PORTFOLIO_ID,
        model_factory=lambda: ScriptedFundModel(
            universe=UNIVERSE, weights=tui_env.expected, max_orders=2
        ),
    )
    async with app.run_test(size=_SIZE) as pilot:
        view = await _open_decisions(app, pilot)
        view.select_run(tui_env.run_id)
        await pilot.pause()
        app.action_steer_decision()
        await pilot.pause()
        screen = app.screen
        assert isinstance(screen, BargeInScreen)
        screen.query_one("#bargein-text", Input).value = "Always keep 5% cash."
        screen.query_one("#bargein-remember", Checkbox).value = True  # remember
        screen._submit()
        await pilot.pause()
        await app.last_worker.wait()
        await pilot.pause()
        # It shows in the (focused) Mandate list, where it is removable (T10).
        mandate_view = await _open_mandate(app, pilot)
        assert "Always keep 5% cash." in mandate_view._directives
    with tui_env.get_session() as session:
        mandate = observe.get_mandate(session, PORTFOLIO_ID)
        assert "Always keep 5% cash." in mandate.remembered_directives
        run = AgentRunRepository(session).get_run(tui_env.run_id)
        assert run.status == "responded"  # the directive still steered this round


@pytest.mark.asyncio
async def test_steer_one_shot_directive_is_not_persisted(tui_env) -> None:
    with tui_env.get_session() as session:
        MandateRepository(session).upsert(make_mandate())
        session.commit()
    app = _make_shell(
        tui_env,
        portfolio_id=PORTFOLIO_ID,
        model_factory=lambda: ScriptedFundModel(
            universe=UNIVERSE, weights=tui_env.expected, max_orders=2
        ),
    )
    async with app.run_test(size=_SIZE) as pilot:
        view = await _open_decisions(app, pilot)
        view.select_run(tui_env.run_id)
        await pilot.pause()
        app.action_steer_decision()
        await pilot.pause()
        screen = app.screen
        screen.query_one("#bargein-text", Input).value = "Just this once."
        # remember left unchecked (one-shot)
        screen._submit()
        await pilot.pause()
        await app.last_worker.wait()
        await pilot.pause()
    with tui_env.get_session() as session:
        mandate = observe.get_mandate(session, PORTFOLIO_ID)
        assert mandate.remembered_directives == ()  # nothing persisted
        run = AgentRunRepository(session).get_run(tui_env.run_id)
        assert run.status == "responded"  # but the round was still steered


# --- Autonomy TUI: killswitch scope + re-arm + ARMED/FROZEN header (T12) ------


@pytest.mark.asyncio
async def test_killswitch_portfolio_scope_freezes(tui_env) -> None:
    from fund.audit.autonomy_repository import AutonomyRepository

    app = _make_shell(tui_env, portfolio_id=PORTFOLIO_ID)
    async with app.run_test(size=_SIZE) as pilot:
        view = await _open_decisions(app, pilot)
        view.select_run(tui_env.run_id)
        await pilot.pause()
        app.action_decide_killswitch()
        await pilot.pause()
        assert isinstance(app.screen, ScopePickScreen)
        await pilot.click("#scope-portfolio")
        await pilot.pause()
        worker = app.last_worker
        assert worker is not None
        await worker.wait()
        await pilot.pause()
        assert str(app.query_one("#hdr-mode", Static).render()) == "❄ FROZEN"
    with tui_env.get_session() as session:
        repo = AutonomyRepository(session)
        assert repo.portfolio_state(PORTFOLIO_ID).state == "frozen"
        # the live run in scope was rejected by the freeze (DB-level halt)
        assert AgentRunRepository(session).get_run(tui_env.run_id).status == "rejected"


@pytest.mark.asyncio
async def test_freezing_a_non_focused_portfolio_names_it_and_flags_the_header(
    tui_env,
) -> None:
    # The Decisions queue is cross-portfolio, so the gate's portfolio need not be the
    # header-focused one (here: fund-wide).
    app = _make_shell(tui_env)
    async with app.run_test(size=_SIZE) as pilot:
        view = await _open_decisions(app, pilot)
        view.select_run(tui_env.run_id)
        await pilot.pause()
        app.action_decide_killswitch()
        await pilot.pause()
        await pilot.click("#scope-portfolio")
        await pilot.pause()
        await app.last_worker.wait()
        await pilot.pause()

        mode = app.query_one("#hdr-mode", Static)
        assert str(PORTFOLIO_ID) in app.last_status  # says which portfolio froze
        assert str(mode.render()) == "● ARMED · ❄ 1 frozen"

        app.focus_portfolio(PORTFOLIO_ID)  # the frozen one: no longer "other"
        await pilot.pause()
        assert str(mode.render()) == "❄ FROZEN"

        app.focus_portfolio(_PID_B)  # a third, armed portfolio
        await pilot.pause()
        assert str(mode.render()) == "● ARMED · ❄ 1 other frozen"


@pytest.mark.asyncio
async def test_killswitch_fund_scope_freezes(tui_env) -> None:
    from fund.audit.autonomy_repository import AutonomyRepository

    app = _make_shell(tui_env, portfolio_id=PORTFOLIO_ID)
    async with app.run_test(size=_SIZE) as pilot:
        view = await _open_decisions(app, pilot)
        view.select_run(tui_env.run_id)
        await pilot.pause()
        app.action_decide_killswitch()
        await pilot.pause()
        await pilot.click("#scope-fund")
        await pilot.pause()
        await app.last_worker.wait()
        await pilot.pause()
        assert str(app.query_one("#hdr-mode", Static).render()) == "❄ FROZEN"
    with tui_env.get_session() as session:
        assert AutonomyRepository(session).fund_state().state == "frozen"


@pytest.mark.asyncio
async def test_rearm_portfolio_restores_armed_without_rationale(tui_env) -> None:
    from fund.audit.autonomy_repository import (
        AutonomyRepository,
        AutonomyScope,
        AutonomyState,
    )

    with tui_env.get_session() as session:
        AutonomyRepository(session).set_state(
            AutonomyScope.PORTFOLIO, PORTFOLIO_ID, AutonomyState.FROZEN, reason="test"
        )
        session.commit()
    app = _make_shell(tui_env, portfolio_id=PORTFOLIO_ID)
    async with app.run_test(size=_SIZE) as pilot:
        await _open_posture(app, pilot)
        assert str(app.query_one("#hdr-mode", Static).render()) == "❄ FROZEN"
        app.action_rearm()
        await pilot.pause()
        assert isinstance(app.screen, ScopePickScreen)
        await pilot.click("#scope-portfolio")
        await pilot.pause()
        assert isinstance(app.screen, ConfirmScreen)  # portfolio re-arm: plain confirm
        await pilot.click("#confirm-yes")
        await pilot.pause()
        await app.last_worker.wait()
        await pilot.pause()
        assert str(app.query_one("#hdr-mode", Static).render()) == "● ARMED"
    with tui_env.get_session() as session:
        state = AutonomyRepository(session).portfolio_state(PORTFOLIO_ID).state
        assert state == "armed"


@pytest.mark.asyncio
async def test_header_glyphs_show_unknown_not_armed_idle_on_read_error(
    shell_env,
) -> None:
    from fund.audit.autonomy_repository import (
        AutonomyRepository,
        AutonomyScope,
        AutonomyState,
    )

    with shell_env.get_session() as session:
        AutonomyRepository(session).set_state(
            AutonomyScope.FUND, None, AutonomyState.FROZEN, reason="test"
        )
        _seed_run(session, _PID_A, seed=1, status="paused")
        session.commit()
    app = _make_shell(shell_env, portfolio_id=_PID_A)
    async with app.run_test(size=_SIZE) as pilot:
        await pilot.pause()
        mode = app.query_one("#hdr-mode", Static)
        assert str(mode.render()) == "❄ FROZEN"
        assert "awaiting" in app._runstate

        @contextmanager
        def _failing_session():
            raise ConnectionError("pool timeout")
            yield  # pragma: no cover

        healthy = app._session_factory
        app._session_factory = _failing_session
        app._refresh_runstate()
        await pilot.pause()
        # A blind poll must not read as a permissive "armed"/"idle" on a frozen fund.
        assert "ARMED" not in str(mode.render())
        assert "unknown" in str(mode.render()).lower()
        assert "idle" not in app._runstate
        assert "unknown" in app._runstate.lower()

        app._session_factory = healthy
        app._refresh_runstate()
        await pilot.pause()
        assert str(mode.render()) == "❄ FROZEN"  # self-heals on the next good read
        assert "awaiting" in app._runstate


@pytest.mark.asyncio
async def test_rearm_fund_requires_rationale(tui_env) -> None:
    from fund.audit.autonomy_repository import (
        AutonomyRepository,
        AutonomyScope,
        AutonomyState,
    )

    with tui_env.get_session() as session:
        AutonomyRepository(session).set_state(
            AutonomyScope.FUND, None, AutonomyState.FROZEN, reason="test"
        )
        session.commit()
    app = _make_shell(tui_env, portfolio_id=PORTFOLIO_ID)
    async with app.run_test(size=_SIZE) as pilot:
        await _open_posture(app, pilot)
        app.action_rearm()
        await pilot.pause()
        await pilot.click("#scope-fund")
        await pilot.pause()
        screen = app.screen
        assert isinstance(screen, RationaleConfirmScreen)
        confirm = screen.query_one("#rationale-yes", Button)
        assert confirm.disabled is True  # gated until a rationale is typed
        screen.query_one("#rationale-text", Input).value = "Risk reviewed; resuming."
        await pilot.pause()
        assert confirm.disabled is False  # enabled once non-empty
        screen._submit()
        await pilot.pause()
        await app.last_worker.wait()
        await pilot.pause()
    with tui_env.get_session() as session:
        assert AutonomyRepository(session).fund_state().state == "armed"
        rows = HumanAuditLogRepository(session).list_recent(action="rearm")
        assert len(rows) == 1
        assert rows[0].rationale == "Risk reviewed; resuming."


@pytest.mark.asyncio
async def test_posture_strip_mirrors_fund_autonomy(tui_env) -> None:
    from fund.audit.autonomy_repository import (
        AutonomyRepository,
        AutonomyScope,
        AutonomyState,
    )

    with tui_env.get_session() as session:
        AutonomyRepository(session).set_state(
            AutonomyScope.FUND, None, AutonomyState.FROZEN, reason="test"
        )
        session.commit()
    app = _make_shell(tui_env, portfolio_id=PORTFOLIO_ID)
    async with app.run_test(size=_SIZE) as pilot:
        view = await _open_posture(app, pilot)
        assert "FROZEN" in str(view.query_one("#posture-strip", Static).render())


# --- Notification bus: poll-diff → persistent toasts + counters (T10) ---------


@pytest.mark.asyncio
async def test_notification_bus_toasts_new_gate_then_no_retoast(shell_env) -> None:
    from _fund_fakes import seed_paused_fund_run

    app = _make_shell(shell_env)  # empty fund: nothing awaiting yet
    async with app.run_test(size=_SIZE) as pilot:
        await pilot.pause()
        app._refresh()  # a tick with no gates
        await pilot.pause()
        assert app._awaiting_count == 0
        before = len(app.last_attention)

        # Inject a new paused gate between two ticks (cross-portfolio pending_hitl).
        seed_paused_fund_run(
            shell_env.get_session,
            shell_env.persistence.saver,
            shell_env.persistence.store,
        )
        app._refresh()  # the new gate appears → persistent toast + counter bump
        await pilot.pause()
        assert app._awaiting_count == 1
        assert len(app.last_attention) == before + 1
        assert str(app.query_one("#hdr-attention", Static).render()) == "⏸1 awaiting"

        # An already-seen gate must NOT re-toast on the following tick.
        app._refresh()
        await pilot.pause()
        assert app._awaiting_count == 1
        assert len(app.last_attention) == before + 1  # unchanged — no re-toast


@pytest.mark.asyncio
async def test_attention_toast_outlives_textuals_default_timeout(shell_env) -> None:
    # ``notify(timeout=None)`` means "the default" (5s), not "never": a gate raised
    # while the adviser is away would vanish and, being in the seen-set, never re-toast.
    from _fund_fakes import seed_paused_fund_run

    app = _make_shell(shell_env)
    async with app.run_test(size=_SIZE) as pilot:
        await pilot.pause()
        seed_paused_fund_run(
            shell_env.get_session,
            shell_env.persistence.saver,
            shell_env.persistence.store,
        )
        app._refresh()
        await pilot.pause()

        toasts = list(app._notifications)
        assert len(toasts) == 1
        assert toasts[0].timeout > app.NOTIFICATION_TIMEOUT
        assert toasts[0].time_left > 3600  # effectively until the adviser dismisses it


@pytest.mark.asyncio
async def test_notification_bus_toasts_drift_breach_once(shell_env) -> None:
    # A portfolio whose L1 drift breaches its mandate threshold raises a toast. With
    # no positions, drift = Σ target weights = 1.0 ≥ the 0.1 mandate threshold.
    with shell_env.get_session() as session:
        repo = AgentRunRepository(session)
        run = repo.create_run(
            portfolio_id=_PID_A,
            asof=date(2026, 1, 2),
            seed=1,
            universe=[],
            optimizer_config={},
        )
        repo.finalize_run(run.id, weights={"AAA": 1.0}, status="completed")
        MandateRepository(session).upsert(make_mandate(_PID_A))
        session.commit()

    app = _make_shell(shell_env, portfolio_id=_PID_A)
    async with app.run_test(size=_SIZE) as pilot:
        await pilot.pause()
        app._refresh()
        await pilot.pause()
        assert any("drift breach" in message for message in app.last_attention)
        # The same breach does not re-toast on the next tick.
        seen = len(app.last_attention)
        app._refresh()
        await pilot.pause()
        assert len(app.last_attention) == seen


@pytest.mark.asyncio
async def test_notification_bus_preserves_state_on_read_error(
    shell_env, monkeypatch
) -> None:
    """A transient read error leaves the seen-set and counter intact (no re-toast)."""
    from _fund_fakes import seed_paused_fund_run

    app = _make_shell(shell_env)
    async with app.run_test(size=_SIZE) as pilot:
        await pilot.pause()
        seed_paused_fund_run(
            shell_env.get_session,
            shell_env.persistence.saver,
            shell_env.persistence.store,
        )
        app._poll_attention()  # the gate is seen → persistent toast + counter = 1
        await pilot.pause()
        assert app._awaiting_count == 1
        seen = len(app.last_attention)

        # A read error on the next tick must neither clear the seen-set nor zero the
        # counter, so the still-pending gate is not re-toasted when the read recovers.
        def _boom(*_a, **_k):
            raise RuntimeError("transient DB hiccup")

        monkeypatch.setattr(observe, "pending_hitl", _boom)
        app._poll_attention()
        await pilot.pause()
        assert app._awaiting_count == 1  # preserved, not flickered to zero
        assert len(app.last_attention) == seen  # no re-toast
        assert str(app.query_one("#hdr-attention", Static).render()) == "⏸1 awaiting"

        monkeypatch.undo()
        app._poll_attention()  # recovery: gate already in the seen-set → still no toast
        await pilot.pause()
        assert app._awaiting_count == 1
        assert len(app.last_attention) == seen


def _seed_breaching_portfolio(env, pid) -> None:
    # No positions, so drift = sum of target weights = 1.0, over the 0.1 threshold.
    with env.get_session() as session:
        repo = AgentRunRepository(session)
        run = repo.create_run(
            portfolio_id=pid,
            asof=date(2026, 1, 2),
            seed=1,
            universe=[],
            optimizer_config={},
        )
        repo.finalize_run(run.id, weights={"AAA": 1.0}, status="completed")
        MandateRepository(session).upsert(make_mandate(pid))
        session.commit()


def _corrupt_mandate(env, pid) -> None:
    with env.get_session() as session:
        repo = MandateRepository(session)
        repo.upsert(make_mandate(pid))
        row = repo.get(pid)
        row.mandate = {**row.mandate, "capital": "not-a-number"}
        session.commit()


@pytest.mark.asyncio
async def test_unreadable_mandate_does_not_blind_the_gate_alerts(shell_env) -> None:
    from _fund_fakes import seed_paused_fund_run

    _corrupt_mandate(shell_env, _PID_B)
    app = _make_shell(shell_env)
    async with app.run_test(size=_SIZE) as pilot:
        await pilot.pause()
        seed_paused_fund_run(
            shell_env.get_session,
            shell_env.persistence.saver,
            shell_env.persistence.store,
        )
        app._poll_attention()
        await pilot.pause()

        assert app._awaiting_count == 1
        assert any("gate awaiting" in message for message in app.last_attention)
        assert str(app.query_one("#hdr-attention", Static).render()) == "⏸1 awaiting"


@pytest.mark.asyncio
async def test_unreadable_mandate_does_not_blind_other_portfolios_breaches(
    shell_env,
) -> None:
    _seed_breaching_portfolio(shell_env, _PID_A)
    _corrupt_mandate(shell_env, _PID_B)
    app = _make_shell(shell_env)
    async with app.run_test(size=_SIZE) as pilot:
        await pilot.pause()
        app._poll_attention()
        await pilot.pause()

        assert [m for m in app.last_attention if "drift breach" in m] == [
            f"◐ drift breach · {str(_PID_A)[:8]}"
        ]


@pytest.mark.asyncio
async def test_gate_read_failure_does_not_blind_the_breach_alerts(
    shell_env, monkeypatch
) -> None:
    _seed_breaching_portfolio(shell_env, _PID_A)

    def _boom(*_a, **_k):
        raise RuntimeError("gate read failed")

    monkeypatch.setattr(observe, "pending_hitl", _boom)
    app = _make_shell(shell_env)
    async with app.run_test(size=_SIZE) as pilot:
        await pilot.pause()
        app._poll_attention()
        await pilot.pause()

        assert any("drift breach" in message for message in app.last_attention)


@pytest.mark.asyncio
async def test_attention_feed_flags_itself_degraded_until_every_read_succeeds(
    shell_env,
) -> None:
    _corrupt_mandate(shell_env, _PID_B)
    app = _make_shell(shell_env)
    async with app.run_test(size=_SIZE) as pilot:
        await pilot.pause()
        feed = app.query_one("#hdr-feed", Static)
        app._poll_attention()
        await pilot.pause()
        assert feed.display
        assert "degraded" in str(feed.render())

        with shell_env.get_session() as session:
            MandateRepository(session).upsert(make_mandate(_PID_B))  # repaired
            session.commit()
        app._poll_attention()
        await pilot.pause()
        assert not feed.display


@pytest.mark.asyncio
async def test_unreadable_portfolio_keeps_its_alerted_breach_quiet(
    shell_env, monkeypatch
) -> None:
    _seed_breaching_portfolio(shell_env, _PID_A)
    app = _make_shell(shell_env)
    async with app.run_test(size=_SIZE) as pilot:
        await pilot.pause()
        app._poll_attention()
        await pilot.pause()
        alerted = len(app.last_attention)
        assert alerted == 1

        original = ShellApp._is_drift_breach

        def _flaky(self, session, portfolio_id):
            if portfolio_id == _PID_A:
                raise RuntimeError("drift read failed")
            return original(self, session, portfolio_id)

        monkeypatch.setattr(ShellApp, "_is_drift_breach", _flaky)
        app._poll_attention()  # A's state is unknown, not "cleared"
        monkeypatch.undo()
        app._poll_attention()  # recovery: the breach is still the one already alerted
        await pilot.pause()

        assert len(app.last_attention) == alerted


def _attention_warnings(caplog) -> list[logging.LogRecord]:
    return [
        r
        for r in caplog.records
        if r.name == "fund.tui.app" and r.levelno >= logging.WARNING
    ]


@pytest.mark.asyncio
async def test_unreadable_portfolio_is_logged_once_per_failure_episode(
    shell_env, caplog
) -> None:
    # The header only says "feed degraded"; the log is how an operator learns which
    # portfolio is failing. A persistent failure must not write a line every tick.
    with shell_env.get_session() as session:
        MandateRepository(session).upsert(make_mandate(_PID_B))
        session.commit()
    app = _make_shell(shell_env)
    async with app.run_test(size=_SIZE) as pilot:
        await pilot.pause()
        caplog.clear()

        _corrupt_mandate(shell_env, _PID_B)
        app._poll_attention()
        app._poll_attention()  # still failing: same episode, no second line
        await pilot.pause()

        records = _attention_warnings(caplog)
        assert len(records) == 1
        assert str(_PID_B) in records[0].getMessage()
        assert records[0].exc_info is not None  # the traceback says why it failed

        with shell_env.get_session() as session:
            MandateRepository(session).upsert(make_mandate(_PID_B))  # repaired
            session.commit()
        app._poll_attention()
        assert len(_attention_warnings(caplog)) == 1  # recovery is quiet

        _corrupt_mandate(shell_env, _PID_B)  # a recurrence is a new episode
        app._poll_attention()
        assert len(_attention_warnings(caplog)) == 2


@pytest.mark.asyncio
async def test_gate_and_roster_read_failures_are_logged(
    shell_env, monkeypatch, caplog
) -> None:
    app = _make_shell(shell_env)
    async with app.run_test(size=_SIZE) as pilot:
        await pilot.pause()
        caplog.clear()

        def _gate_boom(*_a, **_k):
            raise RuntimeError("gate read failed")

        def _roster_boom(*_a, **_k):
            raise RuntimeError("roster read failed")

        monkeypatch.setattr(observe, "pending_hitl", _gate_boom)
        monkeypatch.setattr(observe, "list_portfolios", _roster_boom)
        app._poll_attention()
        await pilot.pause()

        messages = [r.getMessage() for r in _attention_warnings(caplog)]
        assert len(messages) == 2
        assert any("gate" in m for m in messages)
        assert any("roster" in m for m in messages)


# --- Daily brief (Phase 07 T3) ----------------------------------------------


async def _open_brief(app, pilot) -> DailyBriefView:
    """Switch the shell to the Daily brief view and paint it."""
    await pilot.pause()
    app.query_one(ContentSwitcher).current = "view-brief"
    app._refresh()
    await pilot.pause()
    return app.query_one("#view-brief", DailyBriefView)


def _full_brief(
    pid,
    *,
    asof: date = date(2026, 10, 6),
    prev_day: date | None = date(2026, 10, 5),
    next_day: date | None = None,
    run_id: uuid.UUID = _BRIEF_RUN_ID,
):
    """A fully-populated DailyBrief fixture — every section carries real data."""
    from fund.attribution import AttributionResult
    from fund.performance import PerformanceSummary

    perf = PerformanceSummary(
        portfolio_id=pid,
        returns={"1D": 0.0042, "1M": 0.012, "YTD": 0.05, "1Y": 0.09, "max": 0.12},
        excess={"1D": 0.0011, "1M": None, "YTD": None, "1Y": None, "max": None},
        tracking_error=0.01,
        max_drawdown=-0.03,
        volatility=0.1,
        sharpe=1.2,
        beta=0.95,
    )
    attr = AttributionResult(
        total_return=0.0042,
        contributions={
            "equity": 0.0031,
            "credit": 0.0005,
            "usd": -0.0002,
            "rates": -0.0008,
        },
        residual=0.0016,
        factor_names=("equity", "credit", "usd", "rates"),
        insufficient_history=False,
    )
    return observe.DailyBrief(
        portfolio_id=pid,
        asof=asof,
        prev_day=prev_day,
        next_day=next_day,
        performance=perf,
        attribution=attr,
        market_events=({"as_of": "2026-10-06", "narrative": "CPI < expected"},),
        economist_read="risk-on; your tech tilt benefited from the soft CPI",
        economist_read_date=date(2026, 10, 3),  # carried forward (!= asof)
        deliberation_run_id=run_id,
        fund_events=(
            {
                "as_of": "2026-10-03",
                "allocation": {"AAA": 1.0},
                "narrative": "rebalance ✓",
            },
        ),
    )


def _empty_brief(pid):
    """A fully-degraded DailyBrief fixture — every section is missing data."""
    from fund.attribution import AttributionResult

    attr = AttributionResult(
        total_return=0.0,
        contributions={},
        residual=0.0,
        factor_names=(),
        insufficient_history=True,
    )
    return observe.DailyBrief(
        portfolio_id=pid,
        asof=date(2026, 10, 6),
        prev_day=None,
        next_day=None,
        performance=None,
        attribution=attr,
        market_events=(),
        economist_read=None,
        economist_read_date=None,
        deliberation_run_id=None,
        fund_events=(),
    )


@pytest.mark.asyncio
async def test_daily_brief_registers_in_sidebar_and_opens(shell_env) -> None:
    """The sidebar lists Daily brief; selecting it switches to the brief pane."""
    app = _make_shell(shell_env)
    async with app.run_test(size=_SIZE) as pilot:
        await pilot.pause()
        assert len(app.query(ListItem)) == len(_VIEW_KEYS)
        content = app.query_one(ContentSwitcher)
        content.current = "view-brief"
        app._refresh()
        await pilot.pause()
        view = app.query_one("#view-brief", DailyBriefView)
        assert view.view_title == "Daily brief"


@pytest.mark.asyncio
async def test_daily_brief_view_renders_five_sections(shell_env, monkeypatch) -> None:
    """Over an assembler fixture the brief paints all five sections."""
    brief = _full_brief(_PID_A)
    monkeypatch.setattr(observe, "daily_brief", lambda *a, **k: brief)

    app = _make_shell(shell_env, portfolio_id=_PID_A)
    async with app.run_test(size=_SIZE) as pilot:
        view = await _open_brief(app, pilot)
        text = view.detail_text
        assert view.brief is not None and view.brief.asof == date(2026, 10, 6)
        assert "TODAY" in text and "up" in text  # dot+label P&L direction
        assert "MACRO ATTRIBUTION" in text
        assert any(cell in text for cell in "▏▎▍▌▋▊▉█")  # a meter rendered
        assert "(-)" in text  # a negative contribution marked, not colour alone
        assert "WHAT HAPPENED" in text and "CPI < expected" in text
        assert "ECONOMIST READ" in text and "tech tilt" in text
        assert "(from 10-03)" in text  # carried-forward read is dated
        assert "FUND DID" in text and "rebalance" in text


@pytest.mark.asyncio
async def test_daily_brief_shows_bracketed_journal_and_read_text_literally(
    shell_env, monkeypatch
) -> None:
    """A ``[/ES]`` in the economist read or a journal row is neither lost nor fatal."""
    brief = dataclasses.replace(
        _full_brief(_PID_A),
        economist_read="short [/ES] futures; top picks [NVDA]",
        market_events=({"as_of": "2026-10-06", "narrative": "CPI [Reuters] < exp"},),
    )
    monkeypatch.setattr(observe, "daily_brief", lambda *a, **k: brief)

    app = _make_shell(shell_env, portfolio_id=_PID_A)
    async with app.run_test(size=_SIZE) as pilot:
        view = await _open_brief(app, pilot)
        rendered = view.query_one("#brief-detail", Static).visual.plain
        assert "short [/ES] futures; top picks [NVDA]" in rendered
        assert "CPI [Reuters] < exp" in rendered


@pytest.mark.asyncio
async def test_daily_brief_long_recap_scrolls_and_keeps_the_hint_on_screen(
    shell_env, monkeypatch
) -> None:
    """A recap taller than the pane scrolls by key, with the key hint still visible."""
    long_read = " ".join(f"economist sentence {i} on rates." for i in range(60))
    brief = dataclasses.replace(
        _full_brief(_PID_A),
        economist_read=long_read,
        market_events=tuple(
            {"as_of": "2026-10-06", "narrative": f"headline {i}"} for i in range(10)
        ),
    )
    monkeypatch.setattr(observe, "daily_brief", lambda *a, **k: brief)

    app = _make_shell(shell_env, portfolio_id=_PID_A)
    async with app.run_test(size=(100, 24)) as pilot:
        # Scroll animations advance on the animator's clock, which pilot.pause()
        # does not wait for: on a loaded runner the asserts below would sample a
        # mid-flight scroll_y (34.79 of 35) instead of the settled offset.
        app.animation_level = "none"
        view = await _open_brief(app, pilot)
        view.focus()
        await pilot.pause()
        hint = view.query_one("#brief-hint", Static)
        assert hint.region.bottom <= app.size.height  # not pushed below the fold
        pane = view.query_one("#brief-detail", Static).parent
        assert pane is not None and pane.max_scroll_y > 0
        await pilot.press("end")
        await pilot.pause()
        assert pane.scroll_y == pane.max_scroll_y  # the tail sections are reachable
        await pilot.press("home")
        await pilot.pause()
        assert pane.scroll_y == 0


def _brief_with_attribution_flag(*, insufficient_history: bool):
    """The full-brief fixture with its attribution's short-history flag set."""
    brief = _full_brief(_PID_A)
    return dataclasses.replace(
        brief,
        attribution=dataclasses.replace(
            brief.attribution, insufficient_history=insufficient_history
        ),
    )


@pytest.mark.asyncio
async def test_daily_brief_flags_low_confidence_attribution_on_short_history(
    shell_env, monkeypatch, tmp_path
) -> None:
    """A thin-history OLS fit is captioned, in the pane and in the export."""
    monkeypatch.setenv("FUND_EXPORT_DIR", str(tmp_path))
    brief = _brief_with_attribution_flag(insufficient_history=True)
    monkeypatch.setattr(observe, "daily_brief", lambda *a, **k: brief)

    app = _make_shell(shell_env, portfolio_id=_PID_A)
    async with app.run_test(size=_SIZE) as pilot:
        view = await _open_brief(app, pilot)
        assert "short history" in view.detail_text
        app.action_export_brief()
        await pilot.pause()
        content = (tmp_path / f"daily-brief-{_PID_A}-2026-10-06.md").read_text(
            encoding="utf-8"
        )
        assert "short history" in content


@pytest.mark.asyncio
async def test_daily_brief_has_no_caveat_when_history_suffices(
    shell_env, monkeypatch
) -> None:
    """A robust fit carries no low-confidence caption."""
    brief = _brief_with_attribution_flag(insufficient_history=False)
    monkeypatch.setattr(observe, "daily_brief", lambda *a, **k: brief)

    app = _make_shell(shell_env, portfolio_id=_PID_A)
    async with app.run_test(size=_SIZE) as pilot:
        view = await _open_brief(app, pilot)
        assert "short history" not in view.detail_text


@pytest.mark.asyncio
async def test_daily_brief_degrades_missing_sections(shell_env, monkeypatch) -> None:
    """Each missing section renders an explicit no-data line rather than crashing."""
    brief = _empty_brief(_PID_A)
    monkeypatch.setattr(observe, "daily_brief", lambda *a, **k: brief)

    app = _make_shell(shell_env, portfolio_id=_PID_A)
    async with app.run_test(size=_SIZE) as pilot:
        view = await _open_brief(app, pilot)
        assert view.detail_text.count("no data") >= 4


def _short_history_brief(pid):
    """A brief whose attribution is populated but flagged as a short-window OLS fit."""
    import dataclasses

    brief = _full_brief(pid)
    return dataclasses.replace(
        brief,
        attribution=dataclasses.replace(brief.attribution, insufficient_history=True),
    )


def test_daily_brief_flags_short_history_attribution_in_detail() -> None:
    """A populated but short-window fit carries a caveat, not a normal-looking read."""
    from fund.tui.views import _render_brief_detail

    flagged = _render_brief_detail(_short_history_brief(_PID_A))
    normal = _render_brief_detail(_full_brief(_PID_A))

    assert "short history" in flagged
    assert "short history" not in normal
    # The bars still render: the caveat qualifies the fit, it does not hide it.
    assert "equity" in flagged and "total" in flagged


def test_daily_brief_flags_short_history_attribution_in_markdown() -> None:
    """The exported markdown recap keeps the short-history caveat with the table."""
    from fund.tui.views import _render_brief_markdown

    flagged = _render_brief_markdown(_short_history_brief(_PID_A))
    normal = _render_brief_markdown(_full_brief(_PID_A))

    assert "short history" in flagged
    assert "short history" not in normal
    assert "| equity |" in flagged


def test_daily_brief_empty_attribution_shows_no_short_history_caveat() -> None:
    """A fully degraded estimate keeps its plain no-data line, with no extra caveat."""
    from fund.tui.views import _render_brief_detail

    assert "short history" not in _render_brief_detail(_empty_brief(_PID_A))


def _nav_grid(pid):
    """A three-day NAV grid keyed by the asof the assembler is asked for."""
    latest = _full_brief(
        pid, asof=date(2026, 10, 6), prev_day=date(2026, 10, 5), next_day=None
    )
    mid = _full_brief(
        pid,
        asof=date(2026, 10, 5),
        prev_day=date(2026, 10, 4),
        next_day=date(2026, 10, 6),
    )
    earliest = _full_brief(
        pid, asof=date(2026, 10, 4), prev_day=None, next_day=date(2026, 10, 5)
    )
    return {
        None: latest,
        date(2026, 10, 6): latest,
        date(2026, 10, 5): mid,
        date(2026, 10, 4): earliest,
    }


@pytest.mark.asyncio
async def test_daily_brief_nav_steps_the_grid(shell_env, monkeypatch) -> None:
    """←/→ step to the prev/next NAV-marked day; arrows no-op at the grid ends."""
    grid = _nav_grid(_PID_A)
    monkeypatch.setattr(observe, "daily_brief", lambda *a, asof=None: grid[asof])

    app = _make_shell(shell_env, portfolio_id=_PID_A)
    async with app.run_test(size=_SIZE) as pilot:
        view = await _open_brief(app, pilot)
        assert view.brief is not None and view.brief.asof == date(2026, 10, 6)

        view.action_prev_day()
        assert view.asof == date(2026, 10, 5)
        assert view.brief.asof == date(2026, 10, 5)

        view.action_prev_day()
        assert view.asof == date(2026, 10, 4)

        rc = view.render_count
        view.action_prev_day()  # earliest mark → prev is None → no-op, no re-render
        assert view.asof == date(2026, 10, 4)
        assert view.render_count == rc

        view.action_next_day()
        assert view.asof == date(2026, 10, 5)


@pytest.mark.asyncio
async def test_daily_brief_arrow_keys_navigate_days(shell_env, monkeypatch) -> None:
    """The ←/→ view bindings are wired to the day-step actions when focused."""
    grid = _nav_grid(_PID_A)
    monkeypatch.setattr(observe, "daily_brief", lambda *a, asof=None: grid[asof])

    app = _make_shell(shell_env, portfolio_id=_PID_A)
    async with app.run_test(size=_SIZE) as pilot:
        view = await _open_brief(app, pilot)
        view.focus()
        await pilot.pause()
        await pilot.press("left")
        await pilot.pause()
        assert view.asof == date(2026, 10, 5)


@pytest.mark.asyncio
async def test_daily_brief_posture_tile_opens_the_brief(shell_env, monkeypatch) -> None:
    """The Posture 'Daily brief' tile jumps to the brief, portfolio still focused."""
    with shell_env.get_session() as session:
        _seed_run(session, _PID_A, seed=1)  # a run so the posture detail renders
        session.commit()
    monkeypatch.setattr(observe, "daily_brief", lambda *a, **k: _full_brief(_PID_A))

    app = _make_shell(shell_env, portfolio_id=_PID_A)
    async with app.run_test(size=_SIZE) as pilot:
        view = await _open_posture(app, pilot)
        assert "Daily brief" in view.detail_text  # the tile affordance is present

        app.action_open_brief()
        await pilot.pause()
        assert app.query_one(ContentSwitcher).current == "view-brief"
        assert app._portfolio_id == _PID_A  # same portfolio stays focused


@pytest.mark.asyncio
async def test_daily_brief_enter_opens_deliberation(shell_env, monkeypatch) -> None:
    """↵ on the brief opens the day's deliberation and preselects its run."""
    with shell_env.get_session() as session:
        run = _seed_run(session, _PID_A, seed=1)
        session.commit()
        run_id = run.id
    monkeypatch.setattr(
        observe, "daily_brief", lambda *a, **k: _full_brief(_PID_A, run_id=run_id)
    )

    app = _make_shell(shell_env, portfolio_id=_PID_A)
    async with app.run_test(size=_SIZE) as pilot:
        await _open_brief(app, pilot)
        app.action_open_deliberation()
        await pilot.pause()
        assert app.query_one(ContentSwitcher).current == "view-deliberation"
        delib = app.query_one("#view-deliberation", DeliberationView)
        assert delib.selected_run_id == run_id


@pytest.mark.asyncio
async def test_daily_brief_enter_noop_when_never_run(shell_env, monkeypatch) -> None:
    """↵ is a no-op (stays on the brief) when the day resolves to no run."""
    monkeypatch.setattr(observe, "daily_brief", lambda *a, **k: _empty_brief(_PID_A))

    app = _make_shell(shell_env, portfolio_id=_PID_A)
    async with app.run_test(size=_SIZE) as pilot:
        await _open_brief(app, pilot)
        app.action_open_deliberation()
        await pilot.pause()
        assert app.query_one(ContentSwitcher).current == "view-brief"


@pytest.mark.asyncio
async def test_daily_brief_export_markdown(shell_env, monkeypatch, tmp_path) -> None:
    """e writes daily-brief-<pid>-<asof>.md to the export dir and reports the path."""
    monkeypatch.setenv("FUND_EXPORT_DIR", str(tmp_path))
    monkeypatch.setattr(observe, "daily_brief", lambda *a, **k: _full_brief(_PID_A))

    app = _make_shell(shell_env, portfolio_id=_PID_A)
    async with app.run_test(size=_SIZE) as pilot:
        await _open_brief(app, pilot)
        app.action_export_brief()
        await pilot.pause()
        expected = tmp_path / f"daily-brief-{_PID_A}-2026-10-06.md"
        assert expected.exists()
        assert str(expected) in app.last_status  # the full path, not a bare name
        content = expected.read_text(encoding="utf-8")
        assert content.startswith("# Daily brief")
        assert "## Macro attribution" in content
        # Re-export overwrites — idempotent.
        app.action_export_brief()
        await pilot.pause()
        assert len(list(tmp_path.glob("daily-brief-*.md"))) == 1


@pytest.mark.asyncio
async def test_daily_brief_export_off_pane(shell_env, monkeypatch, tmp_path) -> None:
    """e off the brief pane writes nothing and sets no export status."""
    monkeypatch.setenv("FUND_EXPORT_DIR", str(tmp_path))
    app = _make_shell(shell_env, portfolio_id=_PID_A)
    async with app.run_test(size=_SIZE) as pilot:
        await _open_posture(app, pilot)  # the brief is not the active pane
        app.action_export_brief()
        await pilot.pause()
        assert not list(tmp_path.glob("daily-brief-*.md"))
        assert "exported brief" not in app.last_status


@pytest.mark.asyncio
async def test_daily_brief_export_degraded_markdown(
    shell_env, monkeypatch, tmp_path
) -> None:
    """A degraded day exports markdown with explicit no-data sections, no crash."""
    monkeypatch.setenv("FUND_EXPORT_DIR", str(tmp_path))
    monkeypatch.setattr(observe, "daily_brief", lambda *a, **k: _empty_brief(_PID_A))

    app = _make_shell(shell_env, portfolio_id=_PID_A)
    async with app.run_test(size=_SIZE) as pilot:
        await _open_brief(app, pilot)
        app.action_export_brief()
        await pilot.pause()
        content = (tmp_path / f"daily-brief-{_PID_A}-2026-10-06.md").read_text(
            encoding="utf-8"
        )
        assert content.startswith("# Daily brief")
        assert content.count("_no data_") >= 3  # attribution + events + read empty


@pytest.mark.asyncio
async def test_daily_brief_export_reports_oserror(
    shell_env, monkeypatch, tmp_path
) -> None:
    """A write failure surfaces on the status line, never a crash."""
    monkeypatch.setenv("FUND_EXPORT_DIR", str(tmp_path))
    monkeypatch.setattr(observe, "daily_brief", lambda *a, **k: _full_brief(_PID_A))

    app = _make_shell(shell_env, portfolio_id=_PID_A)
    async with app.run_test(size=_SIZE) as pilot:
        view = await _open_brief(app, pilot)

        def _boom(_path):
            raise OSError("disk full")

        monkeypatch.setattr(view, "export_markdown", _boom)
        app.action_export_brief()
        await pilot.pause()
        assert "export failed" in app.last_status
        assert not list(tmp_path.glob("daily-brief-*.md"))


_MULTI_PARAGRAPH_READ = (
    "Risk-on into CPI; the tech tilt helped.\n"
    "\n"
    "# Outlook\n"
    "- equities up\n"
    "- duration short"
)


def _section(text: str, start: str, end: str) -> list[str]:
    """The lines strictly between the heading lines that begin ``start`` and ``end``."""
    lines = text.splitlines()
    first = next(i for i, line in enumerate(lines) if line.startswith(start))
    last = next(i for i, line in enumerate(lines) if line.startswith(end))
    return lines[first + 1 : last]


def test_daily_brief_markdown_quotes_every_line_of_a_multi_paragraph_read() -> None:
    """Each line of the economist read stays inside the blockquote, blanks included."""
    from fund.tui.views import _render_brief_markdown

    brief = dataclasses.replace(
        _full_brief(_PID_A), economist_read=_MULTI_PARAGRAPH_READ
    )
    quote = [
        line
        for line in _section(
            _render_brief_markdown(brief), "## Economist read", "## Fund did"
        )
        if line  # the single blank line that ends the section
    ]

    assert all(line.startswith(">") for line in quote)  # none escapes to a heading
    assert "> # Outlook" in quote and "> - equities up" in quote
    assert quote[-1] == "> (from 10-03)"  # the carried-forward date tags the whole read


def test_daily_brief_pane_indents_every_line_of_a_multi_paragraph_read() -> None:
    """The on-screen read is indented as a block, not just on its first line."""
    from fund.tui.views import _render_brief_detail

    brief = dataclasses.replace(
        _full_brief(_PID_A), economist_read=_MULTI_PARAGRAPH_READ
    )
    rows = [
        row
        for row in _section(_render_brief_detail(brief), "ECONOMIST READ", "FUND DID")
        if row
    ]

    assert all(row.startswith("  ") for row in rows)
    assert rows[0] == '  "Risk-on into CPI; the tech tilt helped.'
    assert rows[-1] == '  - duration short" (from 10-03)'


def test_daily_brief_status_tiers_carry_labels() -> None:
    """Every P&L tier is (dot, label) with a word, so direction never rides on colour.

    A theme-independent contrast guarantee: the label disambiguates the two ``●`` tiers,
    so the brief reads the same on light and dark terminals.
    """
    from fund.tui.views import _BRIEF_DOWN, _BRIEF_FLAT, _BRIEF_UP

    for dot, label in (_BRIEF_UP, _BRIEF_FLAT, _BRIEF_DOWN):
        assert dot and label
    assert _BRIEF_UP[0] == _BRIEF_DOWN[0]  # both ●
    assert _BRIEF_UP[1] != _BRIEF_DOWN[1]  # told apart by the label


def test_bar_meter_negative_marker_is_ascii() -> None:
    """The negative marker is ASCII ``(-)`` — a sign glyph, not colour alone."""
    from fund.tui.readouts import attribution_bar

    assert attribution_bar(-0.5, 1.0, width=8).endswith(" (-)")
    assert attribution_bar(0.5, 1.0, width=8).endswith("█")  # positive: no marker


@pytest.mark.asyncio
async def test_daily_brief_opens_focused_so_keys_work(shell_env, monkeypatch) -> None:
    """The Posture tile jump focuses the brief, so ← navigates with no focus()."""
    grid = _nav_grid(_PID_A)
    monkeypatch.setattr(observe, "daily_brief", lambda *a, asof=None: grid[asof])

    app = _make_shell(shell_env, portfolio_id=_PID_A)
    async with app.run_test(size=_SIZE) as pilot:
        await pilot.pause()
        app.action_open_brief()  # the Posture 'd' jump — no manual focus() here
        await pilot.pause()
        view = app.query_one("#view-brief", DailyBriefView)
        assert app.focused is view  # the jump leaves the brief focused
        await pilot.press("left")  # so its bindings are reachable
        await pilot.pause()
        assert view.asof == date(2026, 10, 5)


@pytest.mark.asyncio
async def test_daily_brief_sidebar_pick_focuses(shell_env, monkeypatch) -> None:
    """Picking 'Daily brief' in the sidebar focuses the brief pane."""
    monkeypatch.setattr(observe, "daily_brief", lambda *a, **k: _full_brief(_PID_A))

    app = _make_shell(shell_env, portfolio_id=_PID_A)
    async with app.run_test(size=_SIZE) as pilot:
        await pilot.pause()
        sidebar = app.query_one("#sidebar", ListView)
        sidebar.focus()
        sidebar.index = _VIEW_KEYS.index("brief")
        await pilot.pause()
        await pilot.press("enter")
        await pilot.pause()
        view = app.query_one("#view-brief", DailyBriefView)
        assert app.focused is view


@pytest.mark.asyncio
async def test_daily_brief_read_failure_is_reported_not_called_no_focus(
    shell_env, monkeypatch
) -> None:
    """A focused portfolio whose read raises says so, never "no portfolio focused"."""

    def boom(*_a, **_k):
        raise RuntimeError("checkpoint unreadable")

    monkeypatch.setattr(observe, "daily_brief", boom)

    app = _make_shell(shell_env, portfolio_id=_PID_A)
    async with app.run_test(size=_SIZE) as pilot:
        view = await _open_brief(app, pilot)
        assert "no portfolio focused" not in view.detail_text
        assert "brief unavailable" in view.detail_text
        assert "checkpoint unreadable" in view.detail_text


@pytest.mark.asyncio
async def test_daily_brief_keeps_day_navigation_through_a_failed_read(
    shell_env, monkeypatch
) -> None:
    """One failed tick keeps the last good brief, so the arrows still step days."""
    grid = _nav_grid(_PID_A)
    failing = {"on": False}

    def flaky(_session, _saver, _pid, asof=None):
        if failing["on"]:
            raise RuntimeError("transient OperationalError")
        return grid[asof]

    monkeypatch.setattr(observe, "daily_brief", flaky)

    app = _make_shell(shell_env, portfolio_id=_PID_A)
    async with app.run_test(size=_SIZE) as pilot:
        view = await _open_brief(app, pilot)
        assert view.brief is not None and view.brief.asof == date(2026, 10, 6)

        failing["on"] = True
        app._refresh()
        await pilot.pause()
        assert "brief unavailable: RuntimeError: transient OperationalError" in (
            view.detail_text
        )
        assert view.brief is not None  # the last good brief still anchors navigation

        failing["on"] = False
        view.action_prev_day()
        assert view.asof == date(2026, 10, 5)
        assert view.brief is not None and view.brief.asof == date(2026, 10, 5)
        assert "brief unavailable" not in view.detail_text


@pytest.mark.asyncio
async def test_daily_brief_poll_read_failure_is_painted_off_the_loop(
    shell_env, monkeypatch
) -> None:
    """The worker-thread poll surfaces a failed read in the pane too."""

    def boom(*_a, **_k):
        raise RuntimeError("fred factor load failed")

    monkeypatch.setattr(observe, "daily_brief", boom)

    app = _make_shell(shell_env, portfolio_id=_PID_A)
    async with app.run_test(size=_SIZE) as pilot:
        view = await _open_brief(app, pilot)
        view.detail_text = ""

        app._poll()
        await app.workers.wait_for_complete()
        await pilot.pause()

        assert "fred factor load failed" in view.detail_text
        assert "no portfolio focused" not in view.detail_text


def _two_portfolio_marks(monkeypatch) -> list[tuple[uuid.UUID, date | None]]:
    """Patch the assembler over two NAV grids; return the ``(pid, asof)`` asked for.

    ``_PID_A`` is marked 10-04..10-06 and ``_PID_B`` 10-05..10-07, so a day pinned
    for one portfolio can fall off the other's grid.
    """
    first = {_PID_A: date(2026, 10, 4), _PID_B: date(2026, 10, 5)}
    latest = {_PID_A: date(2026, 10, 6), _PID_B: date(2026, 10, 7)}
    asked: list[tuple[uuid.UUID, date | None]] = []

    def assemble(_session, _saver, pid, asof=None):
        asked.append((pid, asof))
        day = asof or latest[pid]
        return _full_brief(
            pid,
            asof=day,
            prev_day=day - timedelta(days=1) if day > first[pid] else None,
            next_day=day + timedelta(days=1) if day < latest[pid] else None,
        )

    monkeypatch.setattr(observe, "daily_brief", assemble)
    return asked


@pytest.mark.asyncio
async def test_daily_brief_opens_on_latest_day_after_a_portfolio_switch(
    shell_env, monkeypatch
) -> None:
    """A day stepped back to for one portfolio is not carried over to the next."""
    asked = _two_portfolio_marks(monkeypatch)

    app = _make_shell(shell_env, portfolio_id=_PID_A)
    async with app.run_test(size=_SIZE) as pilot:
        view = await _open_brief(app, pilot)
        view.action_prev_day()
        view.action_prev_day()
        assert view.asof == date(2026, 10, 4)  # before B's first mark

        app.focus_portfolio(_PID_B)
        await pilot.pause()

        assert asked[-1] == (_PID_B, None)  # B is read at its own latest day
        assert view.asof is None
        assert view.brief is not None and view.brief.portfolio_id == _PID_B
        assert "Daily brief · 2026-10-07" in view.detail_text


@pytest.mark.asyncio
async def test_daily_brief_reopened_on_another_portfolio_shows_its_latest_day(
    shell_env, monkeypatch
) -> None:
    """Switching portfolio on another pane, then opening the brief, resets the day."""
    asked = _two_portfolio_marks(monkeypatch)

    app = _make_shell(shell_env, portfolio_id=_PID_A)
    async with app.run_test(size=_SIZE) as pilot:
        view = await _open_brief(app, pilot)
        view.action_prev_day()
        assert view.asof == date(2026, 10, 5)

        app.query_one(ContentSwitcher).current = "view-posture"
        app.focus_portfolio(_PID_B)
        app.action_open_brief()  # the Posture 'd' jump
        await pilot.pause()

        assert asked[-1] == (_PID_B, None)
        assert view.asof is None
        assert "Daily brief · 2026-10-07" in view.detail_text


@pytest.mark.asyncio
async def test_daily_brief_escape_returns_focus_to_the_sidebar(
    shell_env, monkeypatch
) -> None:
    """The hint advertises ``esc``, so it must hand focus back to the sidebar."""
    monkeypatch.setattr(observe, "daily_brief", lambda *a, **k: _full_brief(_PID_A))

    app = _make_shell(shell_env, portfolio_id=_PID_A)
    async with app.run_test(size=_SIZE) as pilot:
        view = await _open_brief(app, pilot)
        view.focus()
        await pilot.pause()
        assert "esc" in str(view.query_one("#brief-hint", Static).render())
        await pilot.press("escape")
        await pilot.pause()
        assert app.focused is app.query_one("#sidebar", ListView)


# --- Performance view (Phase 08 T2/T3) --------------------------------------

_PERF_D1 = date(2026, 10, 2)
_PERF_D2 = date(2026, 10, 3)


def _seed_perf(session, pid, *, with_fx: bool = True) -> None:
    """Seed a two-day NAV series + a one-line USD paper book (EUR base) for ``pid``.

    ``with_fx=False`` omits the EUR→USD rates so marking the USD book raises
    ``FxCoverageError`` while the NAV-only summary still reads — the FX-gap case.
    """
    from portopt_db.models.market_data.yfinance_data import PriceHistory
    from portopt_db.models.orders.paper_order import PaperOrder
    from portopt_db.models.universe.universe import Exchange, Instrument
    from portopt_db.repositories.market_data.fx_rates_repository import (
        FxRatesRepository,
    )

    from fund.audit.nav_history_repository import NavHistoryRepository

    NavHistoryRepository(session).upsert_navs(
        [
            {
                "portfolio_id": pid,
                "date": _PERF_D1,
                "nav": Decimal("100000"),
                "benchmark": Decimal("200"),
            },
            {
                "portfolio_id": pid,
                "date": _PERF_D2,
                "nav": Decimal("101200"),
                "benchmark": Decimal("202"),
            },
        ]
    )
    ex = Exchange(name=f"EXP-{pid}")
    session.add(ex)
    session.flush()
    inst = Instrument(
        ticker="US1", short_name="US1", exchange=ex, yfinance_ticker="US1"
    )
    session.add(inst)
    session.flush()
    session.add_all(
        [
            PriceHistory(
                instrument_id=inst.id,
                date=_PERF_D1,
                close=Decimal("100"),
                price_unit="USD",
            ),
            PriceHistory(
                instrument_id=inst.id,
                date=_PERF_D2,
                close=Decimal("110"),
                price_unit="USD",
            ),
        ]
    )
    if with_fx:
        FxRatesRepository(session).upsert_rates(
            [
                {
                    "base_currency": "EUR",
                    "quote_currency": "USD",
                    "date": _PERF_D1,
                    "rate": 0.90,
                },
                {
                    "base_currency": "EUR",
                    "quote_currency": "USD",
                    "date": _PERF_D2,
                    "rate": 0.92,
                },
            ]
        )
    session.add(
        PaperOrder(
            portfolio_id=pid,
            asof=_PERF_D1,
            weights_hash="h1",
            weights={"US1": 1.0},
            fill_date=_PERF_D1,
            lines=[{"ticker": "US1", "notional": 9000.0, "fill_price": 100.0}],
            notional=9000.0,
            total_commission=0.0,
            total_slippage_cost=0.0,
        )
    )


async def _open_performance(app, pilot) -> PerformanceView:
    """Switch the shell to the Performance view and paint its strip + holdings."""
    await pilot.pause()
    app.query_one(ContentSwitcher).current = "view-performance"
    app._refresh()
    await pilot.pause()
    return app.query_one("#view-performance", PerformanceView)


@pytest.mark.asyncio
async def test_performance_registers_in_sidebar_and_opens(shell_env) -> None:
    """The sidebar lists Performance; selecting it switches to the performance pane."""
    app = _make_shell(shell_env)
    async with app.run_test(size=_SIZE) as pilot:
        await pilot.pause()
        assert len(app.query(ListItem)) == len(_VIEW_KEYS)
        content = app.query_one(ContentSwitcher)
        content.current = "view-performance"
        app._refresh()
        await pilot.pause()
        view = app.query_one("#view-performance", PerformanceView)
        assert view.view_title == "Performance"


@pytest.mark.asyncio
async def test_performance_strip_and_holdings_render(shell_env) -> None:
    """A marked portfolio paints a real metrics strip + a per-holding table row."""
    with shell_env.get_session() as session:
        _seed_perf(session, _PID_A)
        session.commit()

    app = _make_shell(shell_env, portfolio_id=_PID_A)
    async with app.run_test(size=_SIZE) as pilot:
        view = await _open_performance(app, pilot)
        assert view.summary is not None
        # nav 100000 -> 101200 is +1.20% over the window (not a fabricated figure).
        assert "+1.20%" in view.summary_text
        assert "RETURNS" in view.summary_text and "RISK" in view.summary_text
        # The one USD holding is marked into the holdings table.
        assert view.query_one("#perf-holdings", DataTable).row_count == 1


@pytest.mark.asyncio
async def test_performance_repaint_keeps_the_highlighted_holding(shell_env) -> None:
    from fund.performance import HoldingMark

    marks = [
        HoldingMark(
            ticker=ticker,
            shares=1.0,
            value=100.0,
            weight=0.25,
            return_1d=0.01,
            return_1m=0.02,
            return_1y=0.03,
            contribution=0.0025,
            unrealized_pnl=1.0,
        )
        for ticker in ("AAA", "BBB", "CCC", "DDD")
    ]
    app = _make_shell(shell_env, portfolio_id=_PID_A)
    async with app.run_test(size=_SIZE) as pilot:
        view = await _open_performance(app, pilot)
        table = view.query_one("#perf-holdings", DataTable)
        view._paint_holdings(marks)
        table.move_cursor(row=2)
        assert _cursor_key(table) == "CCC"

        view._paint_holdings(marks)
        await pilot.pause()

        assert _cursor_key(table) == "CCC"


@pytest.mark.asyncio
async def test_performance_other_portfolio_starts_its_holdings_at_the_top(
    shell_env,
) -> None:
    from fund.performance import HoldingMark

    marks = [
        HoldingMark(
            ticker=ticker,
            shares=1.0,
            value=100.0,
            weight=0.25,
            return_1d=0.01,
            return_1m=0.02,
            return_1y=0.03,
            contribution=0.0025,
            unrealized_pnl=1.0,
        )
        for ticker in ("AAA", "BBB", "CCC", "DDD")
    ]
    app = _make_shell(shell_env, portfolio_id=_PID_A)
    async with app.run_test(size=_SIZE) as pilot:
        view = await _open_performance(app, pilot)
        table = view.query_one("#perf-holdings", DataTable)
        view._paint_holdings(marks)
        table.move_cursor(row=2)
        assert _cursor_key(table) == "CCC"

        # Another book's holdings may share tickers; the cursor must not carry over.
        app._portfolio_id = _PID_B
        view._paint_holdings(marks)
        await pilot.pause()

        assert _cursor_key(table) == "AAA"


@pytest.mark.asyncio
async def test_performance_strip_shows_drawdown_as_a_loss(shell_env) -> None:
    """A 50% peak-to-trough fall reads ``max-dd -50.00%``, never a ``+`` gain."""
    from fund.audit.nav_history_repository import NavHistoryRepository

    navs = [100000, 200000, 150000, 100000]
    with shell_env.get_session() as session:
        NavHistoryRepository(session).upsert_navs(
            [
                {
                    "portfolio_id": _PID_A,
                    "date": date(2026, 10, 1 + i),
                    "nav": Decimal(nav),
                    "benchmark": None,
                }
                for i, nav in enumerate(navs)
            ]
        )
        session.commit()

    app = _make_shell(shell_env, portfolio_id=_PID_A)
    async with app.run_test(size=_SIZE) as pilot:
        view = await _open_performance(app, pilot)
        assert "max-dd -50.00%" in view.summary_text
        assert "max-dd +" not in view.summary_text


@pytest.mark.asyncio
async def test_performance_holding_drilldown(shell_env) -> None:
    """Selecting a holdings row opens its drill-down detail."""
    with shell_env.get_session() as session:
        _seed_perf(session, _PID_A)
        session.commit()

    app = _make_shell(shell_env, portfolio_id=_PID_A)
    async with app.run_test(size=_SIZE) as pilot:
        view = await _open_performance(app, pilot)
        table = view.query_one("#perf-holdings", DataTable)
        table.focus()
        table.move_cursor(row=0)
        await pilot.pause()
        await pilot.press("enter")
        await pilot.pause()
        assert view.selected_ticker == "US1"
        assert "US1" in view.detail_text
        assert "unrealized P&L" in view.detail_text


@pytest.mark.asyncio
async def test_performance_unmarked_degrades(shell_env) -> None:
    """A focused portfolio with no NAV/book shows — placeholders + no holdings rows."""
    with shell_env.get_session() as session:
        _seed_run(session, _PID_A, seed=1)  # in the fund, but unmarked
        session.commit()

    app = _make_shell(shell_env, portfolio_id=_PID_A)
    async with app.run_test(size=_SIZE) as pilot:
        view = await _open_performance(app, pilot)
        assert "—" in view.summary_text  # no fabricated return
        assert view.query_one("#perf-holdings", DataTable).row_count == 0


@pytest.mark.asyncio
async def test_performance_no_focus_shows_hint(shell_env) -> None:
    """Fund-wide (no focus) the Performance view invites a pick, never crashes."""
    app = _make_shell(shell_env)
    async with app.run_test(size=_SIZE) as pilot:
        view = await _open_performance(app, pilot)
        assert "no portfolio focused" in str(
            view.query_one("#perf-returns", Static).render()
        )


@pytest.mark.asyncio
async def test_performance_fx_gap_keeps_returns_strip(shell_env) -> None:
    """A holdings FX gap blanks only the table, never the NAV-based returns strip."""
    with shell_env.get_session() as session:
        _seed_perf(session, _PID_A, with_fx=False)  # USD book, no EUR→USD rates
        session.commit()

    app = _make_shell(shell_env, portfolio_id=_PID_A)
    async with app.run_test(size=_SIZE) as pilot:
        view = await _open_performance(app, pilot)
        # The FX-independent returns strip still reads the real +1.20% NAV move...
        assert view.summary is not None
        assert "+1.20%" in view.summary_text
        # ...while the holdings mark needs the missing FX rate, so it degrades to empty.
        assert view.query_one("#perf-holdings", DataTable).row_count == 0


def _record_threads(monkeypatch, name: str) -> list[threading.Thread]:
    """Wrap ``observe.<name>`` so each call records the thread that ran it."""
    original = getattr(observe, name)
    seen: list[threading.Thread] = []

    def wrapper(*args, **kwargs):
        seen.append(threading.current_thread())
        return original(*args, **kwargs)

    monkeypatch.setattr(observe, name, wrapper)
    return seen


@pytest.mark.asyncio
async def test_performance_poll_tick_reads_off_the_event_loop(
    shell_env, monkeypatch
) -> None:
    """The 2s poll loads price history on a worker thread, then paints the result."""
    with shell_env.get_session() as session:
        _seed_perf(session, _PID_A)
        session.commit()
    holdings_threads = _record_threads(monkeypatch, "holdings_summary")
    summary_threads = _record_threads(monkeypatch, "performance_summary")

    app = _make_shell(shell_env, portfolio_id=_PID_A)
    async with app.run_test(size=_SIZE) as pilot:
        view = await _open_performance(app, pilot)
        holdings_threads.clear()
        summary_threads.clear()
        view.summary = None
        view.summary_text = ""

        app._poll()
        await app.workers.wait_for_complete()
        await pilot.pause()

        assert holdings_threads and summary_threads
        main = threading.main_thread()
        assert all(t is not main for t in holdings_threads + summary_threads)
        assert view.summary is not None and "+1.20%" in view.summary_text
        assert view.query_one("#perf-holdings", DataTable).row_count == 1


@pytest.mark.asyncio
async def test_daily_brief_poll_tick_reads_off_the_event_loop(
    shell_env, monkeypatch
) -> None:
    """The brief's poll assembles the recap (incl. the regression) off the loop."""
    brief = _full_brief(_PID_A)
    threads: list[threading.Thread] = []

    def fake_daily_brief(*_args, **_kwargs):
        threads.append(threading.current_thread())
        return brief

    monkeypatch.setattr(observe, "daily_brief", fake_daily_brief)

    app = _make_shell(shell_env, portfolio_id=_PID_A)
    async with app.run_test(size=_SIZE) as pilot:
        view = await _open_brief(app, pilot)
        threads.clear()
        view.brief = None

        app._poll()
        await app.workers.wait_for_complete()
        await pilot.pause()

        assert threads and all(t is not threading.main_thread() for t in threads)
        assert view.brief is brief and "MACRO ATTRIBUTION" in view.detail_text


@pytest.mark.asyncio
async def test_daily_brief_poll_result_for_a_departed_day_is_dropped(
    shell_env, monkeypatch
) -> None:
    """A slow poll read never overwrites the day the adviser stepped to meanwhile."""
    grid = _nav_grid(_PID_A)
    release = threading.Event()

    def fake_daily_brief(_session, _saver, _pid, asof=None):
        if threading.current_thread() is not threading.main_thread():
            release.wait(timeout=10)  # an in-flight poll read, held mid-query
        return grid[asof]

    monkeypatch.setattr(observe, "daily_brief", fake_daily_brief)

    app = _make_shell(shell_env, portfolio_id=_PID_A)
    async with app.run_test(size=_SIZE) as pilot:
        view = await _open_brief(app, pilot)
        assert view.brief is not None and view.brief.asof == date(2026, 10, 6)

        app._poll()  # reads the latest day on a worker, parked on ``release``
        view.action_prev_day()  # the adviser steps back; repainted synchronously
        assert view.brief is not None and view.brief.asof == date(2026, 10, 5)
        release.set()
        await app.workers.wait_for_complete()
        await pilot.pause()

        assert view.asof == date(2026, 10, 5)
        assert view.brief.asof == date(2026, 10, 5)  # not clobbered by the stale read


@pytest.mark.asyncio
async def test_performance_risk_strip_shows_drawdown_as_loss_and_risk_unsigned(
    shell_env, monkeypatch
) -> None:
    """Drawdown reads as a loss (-x%); volatility and tracking error carry no sign.

    ``PerformanceSummary.max_drawdown`` is a non-negative magnitude, so a bare signed
    format would print a 6% drawdown as ``+6.00%`` — indistinguishable from a gain.
    """
    from fund.performance import PerformanceSummary

    def _summary(max_drawdown: float) -> PerformanceSummary:
        return PerformanceSummary(
            portfolio_id=_PID_A,
            returns={"1D": -0.01, "1M": None, "YTD": None, "1Y": None, "max": -0.06},
            excess={"1D": None, "1M": None, "YTD": None, "1Y": None, "max": None},
            tracking_error=0.02,
            max_drawdown=max_drawdown,
            volatility=0.4815,
            sharpe=-0.5,
            beta=1.1,
        )

    monkeypatch.setattr(
        observe, "performance_summary", lambda *_a, **_k: _summary(0.06)
    )
    app = _make_shell(shell_env, portfolio_id=_PID_A)
    async with app.run_test(size=_SIZE) as pilot:
        view = await _open_performance(app, pilot)
        assert "max-dd -6.00%" in view.summary_text
        assert "vol 48.15%" in view.summary_text
        assert "TE 2.00%" in view.summary_text
        assert "+" not in view.summary_text.split("RISK", 1)[1].split("EXCESS")[0]

        monkeypatch.setattr(
            observe, "performance_summary", lambda *_a, **_k: _summary(0.0)
        )
        app._refresh()
        await pilot.pause()
        assert "max-dd 0.00%" in view.summary_text


@pytest.mark.asyncio
async def test_performance_poll_repaint_keeps_holdings_cursor_and_scroll(
    shell_env, monkeypatch
) -> None:
    """A poll tick must not snap the holdings cursor/viewport back to the first row."""
    from fund.performance import HoldingMark

    book = [
        HoldingMark(
            ticker=f"T{i:02d}",
            shares=1.0,
            value=100.0 + i,
            weight=0.02,
            return_1d=0.001,
            return_1m=None,
            return_1y=None,
            contribution=0.00002,
            unrealized_pnl=1.0,
        )
        for i in range(60)
    ]
    monkeypatch.setattr(observe, "holdings_summary", lambda *_a, **_k: list(book))
    with shell_env.get_session() as session:
        _seed_perf(session, _PID_A)
        session.commit()

    app = _make_shell(shell_env, portfolio_id=_PID_A)
    async with app.run_test(size=_SIZE) as pilot:
        view = await _open_performance(app, pilot)
        table = view.query_one("#perf-holdings", DataTable)
        assert table.row_count == 60
        table.focus()
        # Overshoot and come back so the cursor sits mid-viewport. A cursor parked on
        # the viewport edge lands on the same offset after clear() + move_cursor()
        # alone, which would let a lost scroll restore go unnoticed.
        table.move_cursor(row=55)
        await pilot.pause()
        table.move_cursor(row=50)
        await pilot.pause()
        scroll_before = table.scroll_y
        assert scroll_before > 0  # row 50 sits below the fold
        assert scroll_before + table.size.height > 51  # ...and off the bottom edge

        app._refresh()  # what every poll tick does
        await pilot.pause()
        await pilot.pause()

        assert table.row_count == 60
        assert table.cursor_row == 50
        assert table.scroll_y == scroll_before
        await pilot.press("enter")
        await pilot.pause()
        assert view.selected_ticker == "T50"

        # A reordered book keeps the cursor on the same holding, in view.
        book.reverse()
        app._refresh()
        await pilot.pause()
        await pilot.pause()
        assert table.cursor_row == 9
        assert table.ordered_rows[table.cursor_row].key.value == "T50"
        assert table.scroll_y <= table.cursor_row <= table.scroll_y + table.size.height

        # A holding that left the book falls back to the nearest surviving row.
        del book[9]
        app._refresh()
        await pilot.pause()
        assert table.row_count == 59
        assert table.cursor_row == 9


# --- Posture NAV tile (Phase 08 T3) -----------------------------------------


@pytest.mark.asyncio
async def test_posture_detail_nav_tile_shows_real_nav(shell_env) -> None:
    """The Posture detail NAV tile shows a real period return, not the placeholder."""
    from fund.audit.nav_history_repository import NavHistoryRepository

    with shell_env.get_session() as session:
        _seed_run(session, _PID_A, seed=1)
        NavHistoryRepository(session).upsert_navs(
            [
                {
                    "portfolio_id": _PID_A,
                    "date": date(2026, 10, 2),
                    "nav": Decimal("100000"),
                    "benchmark": None,
                },
                {
                    "portfolio_id": _PID_A,
                    "date": date(2026, 10, 3),
                    "nav": Decimal("101200"),
                    "benchmark": None,
                },
            ]
        )
        session.commit()

    app = _make_shell(shell_env, portfolio_id=_PID_A)
    async with app.run_test(size=_SIZE) as pilot:
        view = await _open_posture(app, pilot)
        assert "NAV" in view.detail_text
        assert "+1.20%" in view.detail_text  # real max return (100000 -> 101200)


@pytest.mark.asyncio
async def test_posture_detail_nav_tile_degrades_when_unmarked(shell_env) -> None:
    """A run-but-unmarked portfolio shows a no-marks line, never a fabricated NAV."""
    with shell_env.get_session() as session:
        _seed_run(session, _PID_A, seed=1)
        session.commit()

    app = _make_shell(shell_env, portfolio_id=_PID_A)
    async with app.run_test(size=_SIZE) as pilot:
        view = await _open_posture(app, pilot)
        assert "no marks yet" in view.detail_text
        assert "ACTIVE RUN" in view.detail_text  # the rest of the detail still renders


# --- Ask view (Phase 08 T5) -------------------------------------------------


class _CannedAskModel(NoToolsChatModel):
    """A network-free chat model returning one fixed answer, for the Ask query path."""

    answer: str = "grounded: the fund looks healthy"

    @property
    def _llm_type(self) -> str:
        return "canned-ask"

    def _generate(self, messages, stop=None, run_manager=None, **_):
        """Return the canned answer regardless of the prompt (no network)."""
        from langchain_core.messages import AIMessage
        from langchain_core.outputs import ChatGeneration, ChatResult

        return ChatResult(
            generations=[ChatGeneration(message=AIMessage(content=self.answer))]
        )


def _pane_text(view, selector: str) -> str:
    """The text a Static pane currently shows, markup already resolved."""
    return str(view.query_one(selector, Static).render())


async def _open_ask(app, pilot) -> AskView:
    """Switch the shell to the Ask view and paint it."""
    await pilot.pause()
    app.query_one(ContentSwitcher).current = "view-ask"
    app._refresh()
    await pilot.pause()
    return app.query_one("#view-ask", AskView)


@pytest.mark.asyncio
async def test_ask_registers_in_sidebar_and_opens(shell_env) -> None:
    """The sidebar lists Ask; selecting it switches to the ask pane."""
    app = _make_shell(shell_env)
    async with app.run_test(size=_SIZE) as pilot:
        await pilot.pause()
        assert len(app.query(ListItem)) == len(_VIEW_KEYS)
        content = app.query_one(ContentSwitcher)
        content.current = "view-ask"
        app._refresh()
        await pilot.pause()
        view = app.query_one("#view-ask", AskView)
        assert view.view_title == "Ask"


@pytest.mark.asyncio
async def test_ask_sidebar_pick_focuses_the_input_so_typing_is_not_a_binding(
    shell_env, monkeypatch, tmp_path
) -> None:
    """Picking Ask in the sidebar lands focus on the input: keystrokes become text.

    A bare focused container would hand every printable key to the app bindings, so
    typing 'quarterly drift?' would hit ``q`` (quit) before anything reached the box.
    """
    app = _make_shell(shell_env, portfolio_id=_PID_A)
    async with app.run_test(size=_SIZE) as pilot:
        await pilot.pause()
        sidebar = app.query_one("#sidebar", ListView)
        sidebar.focus()
        sidebar.index = _VIEW_KEYS.index("ask")
        await pilot.pause()
        await pilot.press("enter")
        await pilot.pause()
        view = app.query_one("#view-ask", AskView)
        inp = view.query_one("#ask-input", Input)
        assert app.focused is inp
        await pilot.press("q", "u", "a", "r", "t", "e", "r")
        await pilot.pause()
        assert app.is_running
        assert inp.value == "quarter"

        # The view-scoped export is still one shift+tab away, from the log.
        monkeypatch.setenv("FUND_EXPORT_DIR", str(tmp_path))
        view.append_log("ask", "all good")
        await pilot.press("shift+tab")
        await pilot.press("e")
        await pilot.pause()
        assert len(list(tmp_path.glob("ask-*.md"))) == 1


@pytest.mark.asyncio
async def test_ask_query_returns_grounded_answer(shell_env) -> None:
    """A query turn goes to the Ask agent over the lazy model and logs its answer."""
    with shell_env.get_session() as session:
        _seed_run(session, _PID_A, seed=1)
        session.commit()

    app = _make_shell(
        shell_env, portfolio_id=_PID_A, model_factory=lambda: _CannedAskModel()
    )
    async with app.run_test(size=_SIZE) as pilot:
        view = await _open_ask(app, pilot)
        inp = view.query_one("#ask-input", Input)
        inp.focus()
        inp.value = "how are we doing?"
        await pilot.pause()
        await pilot.press("enter")
        await pilot.pause()
        worker = app.last_worker
        assert worker is not None
        await worker.wait()
        await pilot.pause()
        assert view.last_answer == "grounded: the fund looks healthy"
        assert "grounded" in str(view.query_one("#ask-log", Static).render())
        assert "how are we doing?" in str(view.query_one("#ask-log", Static).render())


class _GatedAskModel(NoToolsChatModel):
    """A chat model that can park inside ``invoke`` until released, then answer or fail.

    ``entered`` is set as soon as the call starts and ``finished`` once it is about to
    return, so a test can overlap two queries deterministically.
    """

    answer: str = ""
    fail: bool = False
    entered: threading.Event | None = None
    release: threading.Event | None = None
    finished: threading.Event | None = None

    @property
    def _llm_type(self) -> str:
        return "gated-ask"

    def _generate(self, messages, stop=None, run_manager=None, **_):
        """Wait for ``release`` (when gated), then answer or raise."""
        from langchain_core.messages import AIMessage
        from langchain_core.outputs import ChatGeneration, ChatResult

        if self.entered is not None:
            self.entered.set()
        if self.release is not None:
            assert self.release.wait(timeout=10)
        try:
            if self.fail:
                raise RuntimeError("model blew up")
            return ChatResult(
                generations=[ChatGeneration(message=AIMessage(content=self.answer))]
            )
        finally:
            if self.finished is not None:
                self.finished.set()


@pytest.mark.asyncio
@pytest.mark.parametrize("stale_fails", [False, True], ids=["answer", "error"])
async def test_ask_superseded_query_never_paints_its_stale_reply(
    shell_env, stale_fails
) -> None:
    """A newer question cancels the older one; its late reply must not reach the log.

    A cancelled thread worker keeps running, so without a guard its answer (or error
    note) lands under the newer question and reads as the reply to it. The turns of one
    scope share one agent thread, so the newer question starts only once the older
    turn has ended, and the older turn's reply is dropped.
    """
    entered, release, finished = (threading.Event() for _ in range(3))
    models = iter(
        [
            _GatedAskModel(
                answer="ANSWER-1 (slow)",
                fail=stale_fails,
                entered=entered,
                release=release,
                finished=finished,
            ),
            _GatedAskModel(answer="ANSWER-2 (fast)"),
        ]
    )
    app = _make_shell(
        shell_env, portfolio_id=_PID_A, model_factory=lambda: next(models)
    )
    async with app.run_test(size=_SIZE) as pilot:
        view = await _open_ask(app, pilot)
        view.submit_turn("how are we doing?")
        assert await asyncio.to_thread(entered.wait, 5)  # Q1 is parked in the model
        view.submit_turn("what about drift?")
        second = app.last_worker
        assert second is not None

        release.set()
        assert await asyncio.to_thread(finished.wait, 5)
        await second.wait()
        await asyncio.sleep(0.2)  # let a stale paint through if the guard is missing
        await pilot.pause()
        assert view.last_answer == "ANSWER-2 (fast)"
        status_after_answer = app.last_status

        log = _rendered(view.query_one("#ask-log", Static))
        assert "ANSWER-2 (fast)" in log
        assert "ANSWER-1" not in log
        assert "ask failed" not in log
        assert view.last_answer == "ANSWER-2 (fast)"
        assert app.last_status == status_after_answer


@pytest.mark.asyncio
async def test_ask_log_renders_bracketed_answer_verbatim(shell_env) -> None:
    """Bracketed tickers/values and a stray ``[/x]`` in an answer neither vanish nor
    crash the log; the screen shows exactly what the markdown export keeps."""
    app = _make_shell(shell_env)
    async with app.run_test(size=_SIZE) as pilot:
        view = await _open_ask(app, pilot)
        answer = "top holdings: [AAPL], [MSFT]; cash [5%]; stray [/INST] tag"
        view.set_answer(answer)
        await pilot.pause()
        shown = str(view.query_one("#ask-log", Static).render())
        assert shown == f"ask: {answer}"


@pytest.mark.asyncio
async def test_ask_log_shows_bracketed_answer_text_verbatim(shell_env) -> None:
    """Tickers in brackets and markdown links survive: the log never parses markup.

    Parsed as Textual markup, ``[AAPL]`` and ``[report]`` were silently deleted, so a
    grounded answer reached the adviser with its ticker names missing.
    """
    with shell_env.get_session() as session:
        _seed_run(session, _PID_A, seed=1)
        session.commit()

    answer = "We hold [AAPL], [MSFT] and [NVDA] (see [report](https://x.y/z))."
    app = _make_shell(
        shell_env,
        portfolio_id=_PID_A,
        model_factory=lambda: _CannedAskModel(answer=answer),
    )
    async with app.run_test(size=_SIZE) as pilot:
        view = await _open_ask(app, pilot)
        view.submit_turn("which names are we holding?")
        await pilot.pause()
        worker = app.last_worker
        assert worker is not None
        await worker.wait()
        await pilot.pause()
        assert answer in str(view.query_one("#ask-log", Static).render())


@pytest.mark.asyncio
async def test_ask_log_stray_closing_tag_in_answer_does_not_crash(shell_env) -> None:
    """A model answer holding ``[/INST]`` renders as text instead of ending the TUI."""
    with shell_env.get_session() as session:
        _seed_run(session, _PID_A, seed=1)
        session.commit()

    answer = "Closing tag leak: [/INST] done"
    app = _make_shell(
        shell_env,
        portfolio_id=_PID_A,
        model_factory=lambda: _CannedAskModel(answer=answer),
    )
    async with app.run_test(size=_SIZE) as pilot:
        view = await _open_ask(app, pilot)
        view.submit_turn("how are we doing?")
        await pilot.pause()
        worker = app.last_worker
        assert worker is not None
        await worker.wait()
        await pilot.pause()
        assert app.is_running
        assert answer in str(view.query_one("#ask-log", Static).render())


@pytest.mark.asyncio
async def test_ask_log_typed_closing_tag_turn_does_not_crash(shell_env) -> None:
    """An adviser turn like 'why is [/x] trimmed?' is logged verbatim, not parsed."""
    app = _make_shell(shell_env, portfolio_id=_PID_A)  # model_factory=lambda: None
    async with app.run_test(size=_SIZE) as pilot:
        view = await _open_ask(app, pilot)
        view.submit_turn("why is [/x] trimmed?")
        await pilot.pause()
        assert app.is_running
        log = str(view.query_one("#ask-log", Static).render())
        assert "why is [/x] trimmed?" in log


@pytest.mark.asyncio
async def test_status_bar_shows_bracketed_message_verbatim(shell_env) -> None:
    """Error text with brackets ('[Errno 111]', '[/]') reaches the status bar intact."""
    app = _make_shell(shell_env)
    async with app.run_test(size=_SIZE) as pilot:
        await pilot.pause()
        message = "ask failed: [Errno 111] connection refused [/]"
        app._set_status(message)
        await pilot.pause()
        assert app.last_status == message
        assert message in str(app.query_one("#status-bar", Static).render())


# --- Model and adviser text in the other free-text panes ----------------------

# Bracketed tokens a report can legitimately carry; parsed as Textual markup the
# first two vanish and the stray closing tag raises MarkupError.
_BRACKETED = "Verdict: [BLOCK] sector [Energy] 0.41 [/INST] done"


@pytest.mark.asyncio
async def test_deliberation_live_detail_shows_bracketed_report_verbatim(
    shell_env,
) -> None:
    """A streamed subagent report keeps its [BLOCK]/[Energy] tokens and cannot crash."""
    app = _make_shell(shell_env, portfolio_id=_PID_A)
    async with app.run_test(size=_SIZE) as pilot:
        view = await _open_deliberation(app, pilot)
        rid = uuid.uuid4()
        view.start_live(rid, _PID_A)
        view.ingest_event(
            StreamEvent(
                kind="step",
                run_id=rid,
                index=0,
                agent="risk",
                step="report",
                status=StepStatus.LIVE,
                text=_BRACKETED,
            )
        )
        await pilot.pause()
        assert app.is_running
        assert _BRACKETED in _pane_text(view, "#delib-detail")


@pytest.mark.asyncio
async def test_deliberation_replay_detail_shows_bracketed_report_verbatim(
    shell_env,
) -> None:
    """A replayed step's payload is shown as stored, brackets and all."""
    with shell_env.get_session() as session:
        repo = AgentRunRepository(session)
        run = repo.create_run(
            portfolio_id=_PID_A,
            asof=date(2026, 1, 2),
            seed=1,
            universe=[],
            optimizer_config={},
        )
        repo.append_decision(
            run.id,
            agent="executor",
            step="place_orders",
            hitl_decision={"feedback": _BRACKETED},
        )
        session.commit()
        run_id = run.id
    app = _make_shell(shell_env, portfolio_id=_PID_A)
    async with app.run_test(size=_SIZE) as pilot:
        view = await _open_deliberation(app, pilot)
        view.select_run(run_id)
        await pilot.pause()
        view.select_step(0)
        await pilot.pause()
        assert app.is_running
        assert _BRACKETED in view.detail_text
        assert _BRACKETED in _pane_text(view, "#delib-detail")


@pytest.mark.asyncio
async def test_daily_brief_detail_shows_bracketed_narrative_verbatim(
    shell_env, monkeypatch
) -> None:
    """Journal narratives and the economist read keep their bracketed tokens."""
    import dataclasses

    brief = dataclasses.replace(
        _full_brief(_PID_A),
        market_events=({"as_of": "2026-10-06", "narrative": _BRACKETED},),
        economist_read=_BRACKETED,
    )
    monkeypatch.setattr(observe, "daily_brief", lambda *a, **k: brief)
    app = _make_shell(shell_env, portfolio_id=_PID_A)
    async with app.run_test(size=_SIZE) as pilot:
        view = await _open_brief(app, pilot)
        assert app.is_running
        assert _BRACKETED in _pane_text(view, "#brief-detail")


@pytest.mark.asyncio
async def test_decisions_gate_shows_bracketed_why_verbatim(
    tui_env, monkeypatch
) -> None:
    """The gate's "why" is model prose and must reach the reviewer unparsed."""
    monkeypatch.setattr(
        observe,
        "interrupt_for",
        lambda saver, run: {
            "action_requests": [
                {"name": "place_orders", "description": _BRACKETED, "args": {}}
            ]
        },
    )
    app = _make_shell(tui_env)
    async with app.run_test(size=_SIZE) as pilot:
        view = await _open_decisions(app, pilot)
        view.select_run(tui_env.run_id)
        await pilot.pause()
        assert app.is_running
        assert _BRACKETED in _pane_text(view, "#decisions-gate")


@pytest.mark.asyncio
async def test_audit_detail_shows_bracketed_values_verbatim(shell_env) -> None:
    """Audit provenance carries agent/adviser strings; brackets must not be parsed."""
    with shell_env.get_session() as session:
        HumanAuditLogRepository(session).append(
            action="guardrail_override",
            portfolio_id=_PID_B,
            actor="human",
            target="risk_band",
            prev_value="balanced",
            new_value=_BRACKETED,
            source="mifid_profile",
        )
        session.commit()
    app = _make_shell(shell_env)
    async with app.run_test(size=_SIZE) as pilot:
        view = await _open_audit(app, pilot)
        view.select_index(0)
        await pilot.pause()
        assert app.is_running
        assert _BRACKETED in _pane_text(view, "#audit-detail")


@pytest.mark.asyncio
async def test_mandate_directive_rows_show_bracketed_text_verbatim(shell_env) -> None:
    """A remembered directive typed as 'avoid [Energy] [/x]' lists as typed."""
    with shell_env.get_session() as session:
        mandate = make_mandate().model_copy(
            update={"remembered_directives": (_BRACKETED,)}
        )
        MandateRepository(session).upsert(mandate)
        session.commit()
    app = _make_shell(shell_env, portfolio_id=PORTFOLIO_ID)
    async with app.run_test(size=_SIZE) as pilot:
        view = await _open_mandate(app, pilot)
        await pilot.pause()
        assert app.is_running
        rows = view.query_one("#mandate-directives", ListView).query(Label)
        assert [str(row.render()) for row in rows] == [_BRACKETED]


@pytest.mark.asyncio
async def test_ask_query_without_model_degrades_to_status(shell_env) -> None:
    """No model configured → a status line + log note, never a crash, no answer."""
    with shell_env.get_session() as session:
        _seed_run(session, _PID_A, seed=1)
        session.commit()

    app = _make_shell(shell_env, portfolio_id=_PID_A)  # model_factory=lambda: None
    async with app.run_test(size=_SIZE) as pilot:
        view = await _open_ask(app, pilot)
        view.submit_turn("how are we doing?")
        await pilot.pause()
        worker = app.last_worker
        assert worker is not None
        await worker.wait()
        await pilot.pause()
        assert view.last_answer == ""  # nothing fabricated
        assert "model" in app.last_status.lower()


# --- Ask action router (Phase 08 T6) ----------------------------------------


@pytest.mark.criterion("REQ-FUND-054")
@pytest.mark.asyncio
async def test_ask_action_unambiguous_approve_of_a_rebalance_gate_is_refused(
    tui_env,
) -> None:
    """Validates fund.tui._mixins.ask.AskMixin._confirm_ask_action: 'approve the
    gate' with one rebalance gate opens no confirm and points to Decisions, where the
    adviser chooses a candidate; nothing is written."""
    app = _make_shell(tui_env, portfolio_id=PORTFOLIO_ID)
    async with app.run_test(size=_SIZE) as pilot:
        view = await _open_ask(app, pilot)
        view.submit_turn("approve the gate")
        await pilot.pause()
        assert not isinstance(app.screen, ConfirmScreen)
        assert app.last_worker is None
        assert "Decisions" in app.last_status
        assert "Decisions" in _rendered(view.query_one("#ask-log", Static))
    with tui_env.get_session() as session:
        run = AgentRunRepository(session).get_run(tui_env.run_id)
        assert run.status == "paused"
        rows = HumanAuditLogRepository(session).list_recent(action="approve")
        assert rows == []


@pytest.mark.criterion("REQ-FUND-054")
@pytest.mark.asyncio
async def test_ask_approve_of_a_gate_ahead_of_the_order_gate_still_confirms(
    tui_env, monkeypatch
) -> None:
    """Validates fund.tui._mixins.ask.AskMixin._confirm_ask_action: Ask refuses only
    the rebalance gate; a gate the mandate adds ahead of it still goes behind its
    confirm and is approved without a candidate id."""
    import fund.actions as actions_mod

    seen: list[tuple[str, str | None]] = []

    def _apply(decision, **kwargs):
        seen.append((decision, kwargs.get("candidate_id")))
        return SimpleNamespace(message=f"{decision} done")

    run_id = _seed_mandate_gate(tui_env, _PID_A, "risk_check")
    monkeypatch.setattr(actions_mod, "apply_action", _apply)
    app = _make_shell(tui_env, portfolio_id=_PID_A)
    async with app.run_test(size=_SIZE) as pilot:
        view = await _open_ask(app, pilot)
        view.submit_turn("approve the gate")
        await pilot.pause()
        assert isinstance(app.screen, ConfirmScreen)
        prompt = app.screen._prompt
        app.screen.query_one("#confirm-yes", Button).press()
        await pilot.pause()
        await app.last_worker.wait()
    assert f"gate #{str(run_id)[:8]}" in prompt
    assert "risk_check" in prompt
    assert seen == [("approve", None)]


@pytest.mark.criterion("REQ-FUND-054")
@pytest.mark.asyncio
async def test_an_ask_approve_of_a_mandate_gate_whose_text_cannot_be_read_is_refused(
    tui_env, monkeypatch
) -> None:
    """Validates fund.tui._mixins.ask.AskMixin._ask_approve_confirm: a gate other
    than place_orders whose pending call reads fine but whose text cannot be read
    gets no confirm, like Decisions refuses a gate it could not render."""

    def unreadable(*_args, **_kwargs):
        raise RuntimeError("checkpointer pool timeout")

    _seed_mandate_gate(tui_env, _PID_A, "risk_check")
    monkeypatch.setattr(tui_app, "_gate_text", unreadable)
    app = _make_shell(tui_env, portfolio_id=_PID_A)
    async with app.run_test(size=_SIZE) as pilot:
        view = await _open_ask(app, pilot)
        view.submit_turn("approve the gate")
        await pilot.pause()
        assert not isinstance(app.screen, ConfirmScreen)
        assert app.last_worker is None
        assert "cannot approve: gate details unavailable" in app.last_status


@pytest.mark.criterion("REQ-FUND-054")
@pytest.mark.asyncio
async def test_an_ask_approve_of_a_gate_that_moves_while_it_is_read_is_refused(
    tui_env, monkeypatch
) -> None:
    """Validates fund.tui._mixins.ask.AskMixin._ask_approve_confirm: when the run's
    gate id differs between the first and the last read, no confirm is built from
    two gates."""
    _seed_mandate_gate(tui_env, _PID_A, "risk_check")
    app = _make_shell(tui_env, portfolio_id=_PID_A)
    gate_ids = iter(["the mandate gate", "the order gate"])
    monkeypatch.setattr(app, "_shown_gate_id", lambda _run_id: next(gate_ids))
    async with app.run_test(size=_SIZE) as pilot:
        view = await _open_ask(app, pilot)
        view.submit_turn("approve the gate")
        await pilot.pause()
        assert not isinstance(app.screen, ConfirmScreen)
        assert app.last_worker is None
        assert "cannot approve" in app.last_status


@pytest.mark.criterion("REQ-FUND-054")
@pytest.mark.asyncio
async def test_ask_action_cancel_is_a_noop(tui_env) -> None:
    """Validates fund.tui._mixins.ask.AskMixin._confirm_ask_action: cancelling the
    confirm (of a reject, since a rebalance approve opens none) fires no worker and
    leaves the gate paused."""
    app = _make_shell(tui_env, portfolio_id=PORTFOLIO_ID)
    async with app.run_test(size=_SIZE) as pilot:
        view = await _open_ask(app, pilot)
        view.submit_turn("reject the gate")
        await pilot.pause()
        assert isinstance(app.screen, ConfirmScreen)
        await pilot.press("escape")
        await pilot.pause()
        assert app.last_worker is None  # nothing dispatched
        assert "cancelled" in app.last_status
    with tui_env.get_session() as session:
        assert AgentRunRepository(session).get_run(tui_env.run_id).status == "paused"


@pytest.mark.asyncio
async def test_ask_action_reject_confirms_then_rejects(tui_env) -> None:
    """'reject the gate' confirms, then finalises the run rejected via apply_action."""
    app = _make_shell(tui_env, portfolio_id=PORTFOLIO_ID)
    async with app.run_test(size=_SIZE) as pilot:
        view = await _open_ask(app, pilot)
        view.submit_turn("reject the gate")
        await pilot.pause()
        assert isinstance(app.screen, ConfirmScreen)
        await pilot.click("#confirm-yes")
        await pilot.pause()
        worker = app.last_worker
        assert worker is not None
        await worker.wait()
        await pilot.pause()
        assert "rejected" in app.last_status
    with tui_env.get_session() as session:
        assert AgentRunRepository(session).get_run(tui_env.run_id).status == "rejected"


async def _type_ask_turn(view: AskView, pilot, turn: str) -> None:
    """Submit ``turn`` through the real Input, as an adviser would."""
    inp = view.query_one("#ask-input", Input)
    inp.focus()
    inp.value = turn
    await pilot.pause()
    await pilot.press("enter")
    await pilot.pause()


@pytest.mark.asyncio
async def test_ask_turn_failure_outside_the_gate_read_is_reported_not_fatal(
    tui_env, monkeypatch
) -> None:
    """An error raised while handling an Ask turn logs 'ask failed' instead of exiting.

    The gate reads have their own guard (``could not read gates``); this is the net
    under everything else the turn does on the UI thread, where an unguarded raise
    would take the whole TUI (and the conversation) down.
    """

    def _boom(*_a, **_k):
        raise RuntimeError("server closed the connection unexpectedly")

    monkeypatch.setattr(tui_app.ask, "classify", _boom)
    app = _make_shell(tui_env, portfolio_id=PORTFOLIO_ID)
    async with app.run_test(size=_SIZE) as pilot:
        view = await _open_ask(app, pilot)
        await _type_ask_turn(view, pilot, "approve the gate")
        assert app.is_running
        assert "ask failed" in app.last_status
        assert "server closed the connection" in app.last_status
        log = str(view.query_one("#ask-log", Static).render())
        assert "ask failed" in log
        assert not isinstance(app.screen, ConfirmScreen)  # nothing was confirmed
        assert app.last_worker is None


@pytest.mark.asyncio
async def test_ask_pending_followup_read_failure_is_reported_not_fatal(
    shell_env, monkeypatch
) -> None:
    """The disambiguation follow-up shares the guard: a read error never crashes."""
    app = _make_shell(shell_env)  # fund-wide: 'freeze it' is scope-ambiguous
    statuses: list[str] = []
    set_status = app._set_status
    monkeypatch.setattr(
        app, "_set_status", lambda text: (statuses.append(text), set_status(text))[1]
    )
    async with app.run_test(size=_SIZE) as pilot:
        view = await _open_ask(app, pilot)
        await _type_ask_turn(view, pilot, "freeze it")
        assert view.pending_action is not None

        def _boom(*_a, **_k):
            raise RuntimeError("checkpointer connection lost")

        monkeypatch.setattr(tui_app.ask, "resolve_pending", _boom)
        await _type_ask_turn(view, pilot, "the fund")
        assert app.is_running
        assert any(
            "could not read gates" in text and "checkpointer connection lost" in text
            for text in statuses
        )
        assert view.pending_action is None  # single-shot, never lingers


@pytest.mark.asyncio
async def test_ask_action_freeze_fund_confirms_then_freezes(shell_env) -> None:
    """'freeze the fund' confirms, then flips fund autonomy FROZEN via apply_action."""
    app = _make_shell(shell_env)
    async with app.run_test(size=_SIZE) as pilot:
        view = await _open_ask(app, pilot)
        view.submit_turn("freeze the fund")
        await pilot.pause()
        assert isinstance(app.screen, ConfirmScreen)
        await pilot.click("#confirm-yes")
        await pilot.pause()
        worker = app.last_worker
        assert worker is not None
        await worker.wait()
        await pilot.pause()
    with shell_env.get_session() as session:
        from fund.audit.autonomy_repository import AutonomyRepository, AutonomyState

        assert AutonomyRepository(session).fund_posture() == AutonomyState.FROZEN.value


@pytest.mark.parametrize(
    ("turn", "expected"),
    [
        ("freeze it", "FREEZE autonomy (halts runs) portfolio aaaa0001?"),
        ("re-arm it", "Re-arm autonomy portfolio aaaa0001?"),
        ("run a rebalance", "Run a paper rebalance for portfolio aaaa0001?"),
    ],
)
@pytest.mark.asyncio
async def test_ask_confirm_names_the_focused_portfolio_not_a_gate(
    shell_env, turn, expected
) -> None:
    """A focused freeze / re-arm / run names the portfolio in its confirm; only a
    resume verb (approve / reject / killswitch) talks about a gate."""
    app = _make_shell(shell_env, portfolio_id=_PID_A)
    async with app.run_test(size=_SIZE) as pilot:
        view = await _open_ask(app, pilot)
        view.submit_turn(turn)
        await pilot.pause()
        assert isinstance(app.screen, ConfirmScreen)
        prompt = str(app.screen.query_one(".confirm-prompt", Static).render())
        assert prompt == expected
        assert "gate" not in prompt


def test_ask_confirm_prompt_keys_the_target_on_the_verb() -> None:
    from fund.tui.ask import ResolvedAction

    run_id = uuid.UUID("dddd0004-0000-4000-8000-000000000004")
    # A resume verb names its gate and the gate's portfolio; a run verb never names a
    # gate, even if run_id is populated.
    assert (
        tui_app._ask_confirm_prompt(ResolvedAction("approve", run_id, _PID_A, None))
        == "Approve and execute gate #dddd0004 (portfolio aaaa0001)?"
    )
    assert (
        tui_app._ask_confirm_prompt(ResolvedAction("run", _PID_A, _PID_A, None))
        == "Run a paper rebalance for portfolio aaaa0001?"
    )


@pytest.mark.asyncio
async def test_ask_killswitch_the_fund_confirms_then_freezes_the_fund(
    tui_env,
) -> None:
    """'killswitch the fund' with a gate paused is a fund freeze, not a run reject."""
    app = _make_shell(tui_env, portfolio_id=PORTFOLIO_ID)
    async with app.run_test(size=_SIZE) as pilot:
        view = await _open_ask(app, pilot)
        view.submit_turn("killswitch the fund")
        await pilot.pause()
        assert isinstance(app.screen, ConfirmScreen)
        prompt = str(app.screen.query_one(".confirm-prompt", Static).render())
        assert "whole fund" in prompt and "gate" not in prompt
        await pilot.click("#confirm-yes")
        await pilot.pause()
        worker = app.last_worker
        assert worker is not None
        await worker.wait()
        await pilot.pause()
    with tui_env.get_session() as session:
        from fund.audit.autonomy_repository import AutonomyRepository, AutonomyState

        assert AutonomyRepository(session).fund_posture() == AutonomyState.FROZEN.value


@pytest.mark.criterion("REQ-FUND-054")
@pytest.mark.asyncio
async def test_ask_gate_confirm_names_the_gates_portfolio(tui_env) -> None:
    """Validates fund.tui._mixins.ask._ask_confirm_prompt: a gate confirm (a reject,
    since a rebalance approve opens none) names the gate's portfolio, so a fund-wide
    turn never acts on a gate of an unnamed portfolio."""
    app = _make_shell(tui_env)  # fund-wide, nothing focused
    async with app.run_test(size=_SIZE) as pilot:
        view = await _open_ask(app, pilot)
        view.submit_turn("reject the gate")
        await pilot.pause()
        assert isinstance(app.screen, ConfirmScreen)
        prompt = str(app.screen.query_one(".confirm-prompt", Static).render())
        assert f"gate #{str(tui_env.run_id)[:8]}" in prompt
        assert f"portfolio {str(PORTFOLIO_ID)[:8]}" in prompt
        await pilot.press("escape")
        await pilot.pause()


@pytest.mark.asyncio
async def test_ask_portfolio_scope_confirm_names_the_portfolio_not_a_gate(
    shell_env,
) -> None:
    """A focused 'freeze it' confirm spells out the portfolio — there is no gate."""
    with shell_env.get_session() as session:
        _seed_run(session, _PID_A, seed=1)
        session.commit()

    app = _make_shell(shell_env, portfolio_id=_PID_A)
    async with app.run_test(size=_SIZE) as pilot:
        view = await _open_ask(app, pilot)
        view.submit_turn("freeze it")
        await pilot.pause()
        assert isinstance(app.screen, ConfirmScreen)
        prompt = str(app.screen.query_one(".confirm-prompt", Static).render())
        assert "portfolio aaaa0001" in prompt
        assert "gate" not in prompt


# --- Ask disambiguation (Phase 08 T7) ---------------------------------------


def _seed_fake_gate(env, pid, *, thread_id, seed) -> uuid.UUID:
    """Seed a second pending-HITL gate (paused run + live interrupt); return its id."""
    from langchain_core.messages import HumanMessage
    from langgraph.checkpoint.base import empty_checkpoint
    from langgraph.types import Interrupt

    with env.get_session() as session:
        repo = AgentRunRepository(session)
        run = repo.create_run(
            portfolio_id=pid,
            asof=date(2026, 1, 3),
            seed=seed,
            universe=[],
            optimizer_config={},
            status="paused",
        )
        repo.set_thread_id(run.id, thread_id)
        session.commit()
        run_id = run.id
    cfg = {"configurable": {"thread_id": thread_id, "checkpoint_ns": ""}}
    checkpoint = empty_checkpoint()
    checkpoint["channel_values"]["messages"] = [HumanMessage(content="go")]
    checkpoint["channel_versions"]["messages"] = 1
    saved = env.saver.put(
        cfg, checkpoint, {"source": "loop", "step": 1}, {"messages": 1}
    )
    env.saver.put_writes(
        saved,
        [
            (
                "__interrupt__",
                Interrupt(value={"action_requests": [{"name": "place_orders"}]}),
            )
        ],
        "task-2",
    )
    return run_id


@pytest.mark.asyncio
async def test_ask_action_scope_ambiguous_asks_then_resolves(shell_env) -> None:
    """'freeze it' with no focus holds a pending action; 'the fund' resolves it."""
    app = _make_shell(shell_env)  # fund-wide, nothing focused
    async with app.run_test(size=_SIZE) as pilot:
        view = await _open_ask(app, pilot)
        view.submit_turn("freeze it")
        await pilot.pause()
        assert view.pending_action is not None  # carried across turns
        assert app.last_worker is None  # did NOT execute
        assert not isinstance(app.screen, ConfirmScreen)  # no confirm yet

        view.submit_turn("the fund")
        await pilot.pause()
        assert view.pending_action is None  # cleared on resolution
        assert isinstance(app.screen, ConfirmScreen)
        await pilot.click("#confirm-yes")
        await pilot.pause()
        await app.last_worker.wait()
    with shell_env.get_session() as session:
        from fund.audit.autonomy_repository import AutonomyRepository, AutonomyState

        assert AutonomyRepository(session).fund_posture() == AutonomyState.FROZEN.value


@pytest.mark.asyncio
async def test_ask_action_unrelated_turn_clears_pending(shell_env) -> None:
    """An unrelated next turn clears the pending action and is processed fresh."""
    app = _make_shell(shell_env)  # model_factory=lambda: None
    async with app.run_test(size=_SIZE) as pilot:
        view = await _open_ask(app, pilot)
        view.submit_turn("freeze it")
        await pilot.pause()
        assert view.pending_action is not None

        view.submit_turn("how are we doing?")  # a query, unrelated to the freeze
        await pilot.pause()
        assert view.pending_action is None  # cleared, never executed
        assert not isinstance(app.screen, ConfirmScreen)
        worker = app.last_worker  # routed fresh → a query worker (model is None)
        if worker is not None:
            await worker.wait()
        await pilot.pause()
        assert "model" in app.last_status.lower()


@pytest.mark.criterion("REQ-FUND-054")
@pytest.mark.asyncio
async def test_ask_action_two_gates_disambiguate_then_refuse_a_rebalance_approve(
    tui_env,
) -> None:
    """Validates fund.tui._mixins.ask.AskMixin._confirm_ask_action: two pending gates
    ask which; naming the rebalance gate opens no confirm and points to Decisions,
    leaving the gate open."""
    _seed_fake_gate(tui_env, PORTFOLIO_ID, thread_id="thread-gate2", seed=2)
    short = str(tui_env.run_id).split("-", 1)[0]

    app = _make_shell(tui_env, portfolio_id=PORTFOLIO_ID)
    async with app.run_test(size=_SIZE) as pilot:
        view = await _open_ask(app, pilot)
        view.submit_turn("approve the gate")
        await pilot.pause()
        assert view.pending_action is not None  # ambiguous: two gates
        assert app.last_worker is None
        assert not isinstance(app.screen, ConfirmScreen)

        view.submit_turn(f"#{short}")  # name the real gate
        await pilot.pause()
        assert view.pending_action is None
        assert not isinstance(app.screen, ConfirmScreen)
        assert app.last_worker is None
        assert "Decisions" in app.last_status
    with tui_env.get_session() as session:
        assert AgentRunRepository(session).get_run(tui_env.run_id).status == "paused"


@pytest.mark.asyncio
async def test_ask_pending_gate_answered_with_new_verb_runs_that_verb(tui_env) -> None:
    """'approve' asks which gate; answering 'reject #id' must reject it, not approve."""
    _seed_fake_gate(tui_env, PORTFOLIO_ID, thread_id="thread-gate2", seed=2)
    short = str(tui_env.run_id).split("-", 1)[0]

    app = _make_shell(tui_env, portfolio_id=PORTFOLIO_ID)
    async with app.run_test(size=_SIZE) as pilot:
        view = await _open_ask(app, pilot)
        view.submit_turn("approve the gate")
        await pilot.pause()
        assert view.pending_action is not None  # ambiguous: two gates

        view.submit_turn(f"reject #{short}")
        await pilot.pause()
        assert view.pending_action is None
        assert isinstance(app.screen, ConfirmScreen)
        assert "approve" not in app.screen._prompt.lower()
        await pilot.click("#confirm-yes")
        await pilot.pause()
        await app.last_worker.wait()
        await pilot.pause()
        assert "rejected" in app.last_status
    with tui_env.get_session() as session:
        assert AgentRunRepository(session).get_run(tui_env.run_id).status == "rejected"
        assert HumanAuditLogRepository(session).list_recent(action="approve") == []


def _fail_gate_read(*_args, **_kwargs):
    raise RuntimeError("transient db error")


@pytest.mark.asyncio
async def test_ask_action_survives_a_gate_read_error(tui_env, monkeypatch) -> None:
    """A read failure while resolving an action turn reports on the shell, never exits.

    The resolve runs on the event loop inside the ``Input.Submitted`` handler, so an
    escaped exception would tear the whole cockpit down mid-decision.
    """
    app = _make_shell(tui_env, portfolio_id=PORTFOLIO_ID)
    async with app.run_test(size=_SIZE) as pilot:
        view = await _open_ask(app, pilot)
        monkeypatch.setattr(observe, "pending_hitl", _fail_gate_read)
        view.submit_turn("approve the gate")
        await pilot.pause()
        assert app.is_running
        assert "could not read gates" in app.last_status
        assert "could not read gates" in _rendered(view.query_one("#ask-log", Static))
        assert not isinstance(app.screen, ConfirmScreen)
        assert app.last_worker is None  # nothing dispatched on an unread gate list


@pytest.mark.asyncio
async def test_ask_pending_follow_up_survives_a_gate_read_error(
    tui_env, monkeypatch
) -> None:
    """A read failure resolving a disambiguation follow-up reports, never exits."""
    _seed_fake_gate(tui_env, PORTFOLIO_ID, thread_id="thread-gate2", seed=2)
    short = str(tui_env.run_id).split("-", 1)[0]

    app = _make_shell(tui_env, portfolio_id=PORTFOLIO_ID)
    async with app.run_test(size=_SIZE) as pilot:
        view = await _open_ask(app, pilot)
        view.submit_turn("approve the gate")
        await pilot.pause()
        assert view.pending_action is not None  # ambiguous: two gates

        monkeypatch.setattr(observe, "pending_hitl", _fail_gate_read)
        view.submit_turn(f"approve #{short}")
        await pilot.pause()
        assert app.is_running
        assert view.pending_action is None  # a pending action stays single-shot
        assert "could not read gates" in _rendered(view.query_one("#ask-log", Static))
        assert not isinstance(app.screen, ConfirmScreen)


# --- Agent-originated text is data, never Textual markup ---------------------

# Bracketed key=value runs and a stray closing tag all raise ``MarkupError`` when a
# ``Static`` parses them as markup — realistic in finance prose from a model.
_BRACKETED = "drift [a=1, b=2] vs [ECB=hawkish, BoE=dovish] and a stray [/]"


def _rendered(widget) -> str:
    return str(widget.render())


@pytest.mark.asyncio
async def test_ask_answer_with_bracket_sequences_renders_literally(shell_env) -> None:
    """A model answer holding ``[k=v, k=v]`` reaches the log verbatim, not as markup."""
    app = _make_shell(
        shell_env,
        portfolio_id=_PID_A,
        model_factory=lambda: _CannedAskModel(answer=_BRACKETED),
    )
    async with app.run_test(size=_SIZE) as pilot:
        view = await _open_ask(app, pilot)
        view.submit_turn("how are we doing?")
        await pilot.pause()
        worker = app.last_worker
        assert worker is not None
        await worker.wait()
        await pilot.pause()
        assert view.last_answer == _BRACKETED
        assert _BRACKETED in _rendered(view.query_one("#ask-log", Static))
        # A later repaint re-renders every logged line, so it must stay healthy too.
        view.append_log("you", "and now?")
        assert _BRACKETED in _rendered(view.query_one("#ask-log", Static))


@pytest.mark.asyncio
async def test_deliberation_live_detail_renders_bracketed_text_literally(
    shell_env,
) -> None:
    app = _make_shell(shell_env, portfolio_id=_PID_A)
    async with app.run_test(size=_SIZE) as pilot:
        view = await _open_deliberation(app, pilot)
        rid = uuid.uuid4()
        view.start_live(rid, _PID_A)
        view.ingest_event(
            StreamEvent(
                kind="step",
                run_id=rid,
                index=0,
                agent="economist",
                step="report",
                status=StepStatus.LIVE,
                text=_BRACKETED,
            )
        )
        await pilot.pause()
        assert _BRACKETED in _rendered(view.query_one("#delib-detail", Static))


@pytest.mark.asyncio
async def test_deliberation_replay_detail_renders_bracketed_text_literally(
    shell_env,
) -> None:
    app = _make_shell(shell_env, portfolio_id=_PID_A)
    async with app.run_test(size=_SIZE) as pilot:
        view = await _open_deliberation(app, pilot)
        view._entries = [
            SimpleNamespace(
                agent="economist",
                step="report",
                source="message",
                index=0,
                text=_BRACKETED,
                payload=None,
            )
        ]
        view.selected_step = 0
        view._paint_detail()
        await pilot.pause()
        assert _BRACKETED in _rendered(view.query_one("#delib-detail", Static))


@pytest.mark.asyncio
async def test_decisions_gate_renders_bracketed_text_literally(tui_env) -> None:
    app = _make_shell(tui_env)
    async with app.run_test(size=_SIZE) as pilot:
        view = await _open_decisions(app, pilot)
        view._paint_gate(f"place_orders — {_BRACKETED}")
        await pilot.pause()
        assert _BRACKETED in _rendered(view.query_one("#decisions-gate", Static))


@pytest.mark.asyncio
async def test_audit_detail_renders_bracketed_text_literally(shell_env) -> None:
    app = _make_shell(shell_env)
    async with app.run_test(size=_SIZE) as pilot:
        view = await _open_audit(app, pilot)
        view._entries = [
            SimpleNamespace(
                entry_id="agent:1",
                kind="agent",
                actor="allocator",
                action="optimize_portfolio",
                portfolio_id=None,
                run_id=None,
                target=None,
                prev_value=None,
                new_value=_BRACKETED,
                source=None,
                idempotency_key=None,
                rationale=None,
                override_flag=False,
                suitability_flag=False,
            )
        ]
        view.selected_entry_id = "agent:1"
        view._paint_detail()
        await pilot.pause()
        assert _BRACKETED in _rendered(view.query_one("#audit-detail", Static))


@pytest.mark.asyncio
async def test_status_bar_renders_bracketed_error_text_literally(shell_env) -> None:
    """Exception text (pydantic's ``[type=..., input_value=...]``) is not markup."""
    app = _make_shell(shell_env)
    message = "invalid settings: [type=greater_than, input_value=-1, input_type=int]"
    async with app.run_test(size=_SIZE) as pilot:
        await pilot.pause()
        app._set_status(message)
        await pilot.pause()
        assert message in _rendered(app.query_one("#status-bar", Static))


@pytest.mark.criterion("REQ-FUND-050")
@pytest.mark.asyncio
async def test_weights_editor_error_renders_typed_brackets_literally(tui_env) -> None:
    """Validates fund.tui.screens.OrderEditScreen.

    A typo echoed back inline (``[/]``) must not be parsed as a closing tag."""
    app = _make_shell(tui_env)
    async with app.run_test(size=_SIZE) as pilot:
        view = await _open_decisions(app, pilot)
        view.select_run(tui_env.run_id)
        view.select_candidate(MEAN_RISK)
        await pilot.pause()
        app.action_edit_decision()
        await pilot.pause()
        screen = app.screen
        assert isinstance(screen, OrderEditScreen)
        screen.query_one("#edit-weights", Input).value = "[/]"
        screen._submit()
        await pilot.pause()
        assert isinstance(app.screen, OrderEditScreen)
        assert "bad entry '[/]'" in _rendered(screen.query_one("#edit-error", Static))


@pytest.mark.asyncio
async def test_questionnaire_validation_error_renders_literally(shell_env) -> None:
    """An out-of-range answer keeps the form open instead of killing the app, and its
    error text (pydantic's ``[type=...]`` trailer included, were it ever shown) is never
    parsed as markup."""
    from _profiler_fakes import make_answers

    app = _make_shell(shell_env)
    async with app.run_test(size=_SIZE) as pilot:
        await pilot.pause()
        screen = QuestionnaireScreen(ask_capital=True)
        app.push_screen(screen)
        await pilot.pause()
        _fill_questionnaire(screen, make_answers(), capital="100000")
        screen.query_one("#q-max-loss", Input).value = "150"
        screen.query_one("#q-submit", Button).press()
        await pilot.pause()
        assert app.is_running
        assert isinstance(app.screen, QuestionnaireScreen)
        error = _rendered(screen.query_one("#q-error", Static))
        assert error.startswith("invalid:")
        assert (
            "max_1yr_loss_pct" in error
        )  # names the field, without pydantic's trailer


@pytest.mark.asyncio
async def test_daily_brief_renders_bracketed_economist_read_literally(
    shell_env, monkeypatch
) -> None:
    import dataclasses

    brief = dataclasses.replace(_full_brief(_PID_A), economist_read=_BRACKETED)
    monkeypatch.setattr(observe, "daily_brief", lambda *a, **k: brief)
    app = _make_shell(shell_env, portfolio_id=_PID_A)
    async with app.run_test(size=_SIZE) as pilot:
        view = await _open_brief(app, pilot)
        assert _BRACKETED in _rendered(view.query_one("#brief-detail", Static))


@pytest.mark.asyncio
async def test_ask_pending_follow_up_with_another_verb_runs_that_verb(tui_env) -> None:
    """After 'approve' asks which gate, 'reject #id' is confirmed as a reject."""
    _seed_fake_gate(tui_env, PORTFOLIO_ID, thread_id="thread-gate2", seed=2)
    short = str(tui_env.run_id).split("-", 1)[0]

    app = _make_shell(tui_env, portfolio_id=PORTFOLIO_ID)
    async with app.run_test(size=_SIZE) as pilot:
        view = await _open_ask(app, pilot)
        view.submit_turn("approve the gate")
        await pilot.pause()
        assert view.pending_action is not None

        view.submit_turn(f"reject #{short}")
        await pilot.pause()
        assert isinstance(app.screen, ConfirmScreen)
        prompt = str(app.screen.query_one(".confirm-prompt", Static).render())
        assert "Reject" in prompt and "Approve" not in prompt
        await pilot.press("escape")
        await pilot.pause()
        assert app.last_worker is None  # nothing was dispatched


@pytest.mark.asyncio
async def test_ask_pending_negated_follow_up_never_confirms_the_excluded_gate(
    tui_env,
) -> None:
    """'approve the other one, not #id' after 'approve which?' asks again; it must not
    confirm an approve of the gate the adviser just excluded."""
    _seed_fake_gate(tui_env, PORTFOLIO_ID, thread_id="thread-gate2", seed=2)
    short = str(tui_env.run_id).split("-", 1)[0]

    app = _make_shell(tui_env, portfolio_id=PORTFOLIO_ID)
    async with app.run_test(size=_SIZE) as pilot:
        view = await _open_ask(app, pilot)
        view.submit_turn("approve the gate")
        await pilot.pause()
        assert view.pending_action is not None

        view.submit_turn(f"approve the other one, not #{short}")
        await pilot.pause()
        assert not isinstance(app.screen, ConfirmScreen)
        assert view.pending_action is not None  # asked which gate, outright
        assert app.last_worker is None  # nothing was dispatched


@pytest.mark.asyncio
async def test_ask_pending_scope_question_about_the_fund_is_not_a_freeze(
    shell_env,
) -> None:
    """A question mentioning 'fund' after 'freeze what?' never reaches a confirm."""
    app = _make_shell(shell_env)  # model_factory=lambda: None
    async with app.run_test(size=_SIZE) as pilot:
        view = await _open_ask(app, pilot)
        view.submit_turn("freeze it")
        await pilot.pause()
        assert view.pending_action is not None

        view.submit_turn("how is the fund doing?")
        await pilot.pause()
        assert view.pending_action is None
        assert not isinstance(app.screen, ConfirmScreen)
        worker = app.last_worker  # routed fresh as a query (model is None)
        if worker is not None:
            await worker.wait()


@pytest.mark.asyncio
async def test_ask_pending_scope_request_about_the_fund_is_not_a_freeze(
    shell_env,
) -> None:
    """A non-question request naming 'fund' after 'freeze what?' never confirms."""
    app = _make_shell(shell_env)  # model_factory=lambda: None
    async with app.run_test(size=_SIZE) as pilot:
        view = await _open_ask(app, pilot)
        view.submit_turn("freeze it")
        await pilot.pause()
        assert view.pending_action is not None

        view.submit_turn("give me the fund drawdown")
        await pilot.pause()
        assert view.pending_action is None
        assert not isinstance(app.screen, ConfirmScreen)
        worker = app.last_worker  # routed fresh as a query (model is None)
        if worker is not None:
            await worker.wait()


# --- Ask markdown export (Phase 08 T8) --------------------------------------


@pytest.mark.asyncio
async def test_ask_export_markdown(shell_env, monkeypatch, tmp_path) -> None:
    """e on the focused Ask view writes the conversation to ask-<pf>-<ts>.md."""
    monkeypatch.setenv("FUND_EXPORT_DIR", str(tmp_path))
    app = _make_shell(shell_env, portfolio_id=_PID_A)
    async with app.run_test(size=_SIZE) as pilot:
        view = await _open_ask(app, pilot)
        view.append_log("you", "how are we doing?")
        view.append_log("ask", "all good")
        view.focus()  # the view (not the input) holds the view-scoped e binding
        await pilot.pause()
        await pilot.press("e")
        await pilot.pause()
        files = list(tmp_path.glob("ask-*.md"))
        assert len(files) == 1
        content = files[0].read_text(encoding="utf-8")
        assert "how are we doing?" in content and "all good" in content
        assert "exported ask" in app.last_status


@pytest.mark.asyncio
async def test_ask_and_brief_exports_are_readable_by_their_owner_only(
    shell_env, monkeypatch, tmp_path
) -> None:
    import stat

    monkeypatch.setenv("FUND_EXPORT_DIR", str(tmp_path))
    monkeypatch.setattr(observe, "daily_brief", lambda *a, **k: _full_brief(_PID_A))
    app = _make_shell(shell_env, portfolio_id=_PID_A)
    async with app.run_test(size=_SIZE) as pilot:
        ask_view = await _open_ask(app, pilot)
        ask_view.append_log("you", "client capital 1,250,000")
        app.action_export_ask()
        await _open_brief(app, pilot)
        app.action_export_brief()
        await pilot.pause()

    exported = list(tmp_path.glob("ask-*.md")) + list(tmp_path.glob("daily-brief-*.md"))
    assert len(exported) == 2
    assert {stat.S_IMODE(path.stat().st_mode) for path in exported} == {0o600}


@pytest.mark.asyncio
async def test_ask_export_off_pane_is_noop(shell_env, monkeypatch, tmp_path) -> None:
    """e off the Ask pane writes no ask file and sets no ask-export status."""
    monkeypatch.setenv("FUND_EXPORT_DIR", str(tmp_path))
    app = _make_shell(shell_env, portfolio_id=_PID_A)
    async with app.run_test(size=_SIZE) as pilot:
        await _open_posture(app, pilot)  # Ask is not the active pane
        app.action_export_ask()
        await pilot.pause()
        assert not list(tmp_path.glob("ask-*.md"))
        assert "exported ask" not in app.last_status


@pytest.mark.asyncio
async def test_ask_export_reports_oserror(shell_env, monkeypatch, tmp_path) -> None:
    """A write failure surfaces on the status line, never crashing the App."""
    monkeypatch.setenv("FUND_EXPORT_DIR", str(tmp_path))
    app = _make_shell(shell_env, portfolio_id=_PID_A)
    async with app.run_test(size=_SIZE) as pilot:
        view = await _open_ask(app, pilot)
        view.append_log("you", "hi")

        def _boom(_path):
            raise OSError("disk full")

        monkeypatch.setattr(view, "export_markdown", _boom)
        app.action_export_ask()
        await pilot.pause()
        assert "export failed" in app.last_status


# --- Help overlay (Phase 08 T9) ---------------------------------------------


@pytest.mark.asyncio
@pytest.mark.criterion("REQ-ING-040")
async def test_help_overlay_opens_on_question_and_f1_and_closes(shell_env) -> None:
    """Validates ``fund.tui.screens.HelpScreen.compose``: ? and F1 both open the help
    overlay, which lists the keymap under the title ``optimizer — keymap``; escape
    closes it."""
    app = _make_shell(shell_env)
    async with app.run_test(size=_SIZE) as pilot:
        await pilot.pause()
        await pilot.press("question_mark")
        await pilot.pause()
        assert isinstance(app.screen, HelpScreen)
        body = str(app.screen.query_one("#help-body", Static).render())
        assert "approve" in body and "Ask" in body  # lists the keymap
        title = str(app.screen.query_one(".help-title", Static).render())
        assert title == "optimizer — keymap"  # the command the user typed, not fund-tui
        await pilot.press("escape")
        await pilot.pause()
        assert not isinstance(app.screen, HelpScreen)

        await pilot.press("f1")
        await pilot.pause()
        assert isinstance(app.screen, HelpScreen)


@pytest.mark.asyncio
async def test_help_f1_opens_even_with_ask_input_focused(shell_env) -> None:
    """F1 opens help even while the Ask input holds focus (a function key)."""
    app = _make_shell(shell_env)
    async with app.run_test(size=_SIZE) as pilot:
        view = await _open_ask(app, pilot)
        view.query_one("#ask-input", Input).focus()
        await pilot.pause()
        await pilot.press("f1")
        await pilot.pause()
        assert isinstance(app.screen, HelpScreen)


# --- theming + contrast (Phase 08 T10) --------------------------------------


def _wcag_contrast(fg, bg) -> float:
    """WCAG 2.x contrast ratio between two Textual Colors (1.0 = identical)."""

    def _relative_luminance(color) -> float:
        def _channel(value: int) -> float:
            srgb = value / 255.0
            return srgb / 12.92 if srgb <= 0.03928 else ((srgb + 0.055) / 1.055) ** 2.4

        red, green, blue = color.rgb
        return (
            0.2126 * _channel(red) + 0.7152 * _channel(green) + 0.0722 * _channel(blue)
        )

    hi, lo = sorted((_relative_luminance(fg), _relative_luminance(bg)), reverse=True)
    return (hi + 0.05) / (lo + 0.05)


def test_theme_status_tokens_are_dot_plus_label_never_colour_alone():
    """Every status token carries a glyph AND a word, so meaning never rides on colour.

    Covers the health roster, the daily-brief P&L, and the Performance view tokens —
    the ● / ◐ tiers that share a dot are disambiguated by their label.
    """
    from fund.tui.views import (
        _BRIEF_DOWN,
        _BRIEF_FLAT,
        _BRIEF_UP,
        _HEALTH_BREACH,
        _HEALTH_OK,
        _HEALTH_WARN,
        _PERF_DOWN,
        _PERF_FLAT,
        _PERF_UP,
    )

    tokens = [
        _HEALTH_OK,
        _HEALTH_WARN,
        _HEALTH_BREACH,
        _BRIEF_UP,
        _BRIEF_FLAT,
        _BRIEF_DOWN,
        _PERF_UP,
        _PERF_FLAT,
        _PERF_DOWN,
    ]
    for dot, label in tokens:
        assert dot in {"●", "◐"}  # a status glyph
        assert label and label.isalpha()  # a word carries the meaning, not colour


def test_contrast_destructive_colour_legible_on_light_and_dark():
    """The destructive/breach ($error) signal meets the WCAG UI floor on both themes.

    warning/success/accent sit lower on the light theme by design — meaning is carried
    by the dot + label — but the safety-critical destructive signal must stay legible by
    colour too, so it holds the 3:1 UI-contrast floor on both the light and dark themes.
    """
    from textual.app import App
    from textual.color import Color

    app = App()
    for theme_name in ("textual-dark", "textual-light"):
        palette = app.get_theme(theme_name).to_color_system().generate()
        surface = Color.parse(palette["surface"])
        error = Color.parse(palette["error"])
        assert _wcag_contrast(error, surface) >= 3.0, theme_name


_BRACKETED_RATIONALE = "per IC memo [/policy] approved [urgent] [type=int_parsing]"


@pytest.mark.asyncio
async def test_audit_detail_shows_bracketed_free_text_verbatim(shell_env) -> None:
    # Audit values carry adviser-typed text (a freeze rationale, a directive). Textual
    # parses a string as markup, so a stray closing tag crashed the repaint and a
    # style-looking tag was silently dropped from an "immutable" record.
    with shell_env.get_session() as session:
        HumanAuditLogRepository(session).append(
            action="freeze",
            portfolio_id=_PID_A,
            new_value={"state": "frozen", "reason": _BRACKETED_RATIONALE},
        )
        session.commit()
    app = _make_shell(shell_env)
    async with app.run_test(size=_SIZE) as pilot:
        view = await _open_audit(app, pilot)
        view.select_index(0)
        await pilot.pause()
        shown = view.query_one("#audit-detail", Static).visual.plain
        assert _BRACKETED_RATIONALE in shown


@pytest.mark.asyncio
async def test_audit_table_cells_render_bracketed_text_literally(shell_env) -> None:
    with shell_env.get_session() as session:
        HumanAuditLogRepository(session).append(
            action="note [/policy] [urgent]", portfolio_id=_PID_A
        )
        session.commit()
    app = _make_shell(shell_env)
    async with app.run_test(size=_SIZE) as pilot:
        view = await _open_audit(app, pilot)
        table = view.query_one("#audit-table", DataTable)
        cell = table.get_cell_at(Coordinate(0, 3))
        assert getattr(cell, "plain", cell) == "note [/policy] [urgent]"


@pytest.mark.criterion("REQ-FUND-047")
@pytest.mark.asyncio
async def test_decisions_gate_shows_bracketed_description_verbatim(shell_env) -> None:
    """Validates fund.tui._views.decisions.DecisionsView._paint_gate: a bracketed
    description is shown as typed, never parsed as markup."""
    app = _make_shell(shell_env)
    async with app.run_test(size=_SIZE) as pilot:
        view = await _open_decisions(app, pilot)
        run = SimpleNamespace(id=uuid.uuid4(), portfolio_id=_PID_A)
        gate = tui_views._format_decision_gate(
            {
                "action_requests": [
                    {"name": "place_orders", "description": _BRACKETED_RATIONALE}
                ]
            },
            run,
        )
        view._paint_gate(gate)
        await pilot.pause()
        shown = view.query_one("#decisions-gate", Static).visual.plain
        assert _BRACKETED_RATIONALE in shown


@pytest.mark.asyncio
async def test_mandate_directives_render_bracketed_text_literally(shell_env) -> None:
    # Remembered directives are adviser-typed; a stray closing tag raised MarkupError
    # from the poll-tick repaint of the directives list and killed the TUI.
    with shell_env.get_session() as session:
        mandate = make_mandate().model_copy(
            update={"remembered_directives": (_BRACKETED_RATIONALE,)}
        )
        MandateRepository(session).upsert(mandate)
        session.commit()
    app = _make_shell(shell_env, portfolio_id=PORTFOLIO_ID)
    async with app.run_test(size=_SIZE) as pilot:
        view = await _open_mandate(app, pilot)
        labels = view.query_one("#mandate-directives", ListView).query(Label)
        assert [label.visual.plain for label in labels] == [_BRACKETED_RATIONALE]


@pytest.mark.asyncio
async def test_deliberation_detail_shows_bracketed_free_text_verbatim(
    shell_env,
) -> None:
    # The step detail carries LLM narrative and raw payload dumps.
    app = _make_shell(shell_env, portfolio_id=_PID_A)
    async with app.run_test(size=_SIZE) as pilot:
        view = await _open_deliberation(app, pilot)
        view._paint_live_detail(
            StreamEvent(
                kind="step",
                run_id=uuid.uuid4(),
                index=0,
                agent="economist",
                step="report",
                status=StepStatus.LIVE,
                text=_BRACKETED_RATIONALE,
            )
        )
        await pilot.pause()
        shown = view.query_one("#delib-detail", Static).visual.plain
        assert _BRACKETED_RATIONALE in shown


@pytest.mark.asyncio
async def test_ask_log_shows_bracketed_turns_verbatim(shell_env) -> None:
    # The Ask log holds what the adviser typed and what the model answered.
    app = _make_shell(shell_env)
    async with app.run_test(size=_SIZE) as pilot:
        view = await _open_ask(app, pilot)
        view.append_log("you", "why [/policy]?")
        view.set_answer(_BRACKETED_RATIONALE)
        await pilot.pause()
        shown = view.query_one("#ask-log", Static).visual.plain
        assert "you: why [/policy]?" in shown
        assert f"ask: {_BRACKETED_RATIONALE}" in shown


@pytest.mark.asyncio
async def test_daily_brief_shows_bracketed_journal_text_verbatim(
    shell_env, monkeypatch
) -> None:
    # Journal narratives and the economist read are free text.
    brief = _full_brief(_PID_A)
    brief = dataclasses.replace(
        brief,
        market_events=({"as_of": "2026-10-06", "narrative": _BRACKETED_RATIONALE},),
    )
    monkeypatch.setattr(observe, "daily_brief", lambda *a, **k: brief)
    app = _make_shell(shell_env, portfolio_id=_PID_A)
    async with app.run_test(size=_SIZE) as pilot:
        view = await _open_brief(app, pilot)
        await pilot.pause()
        shown = view.query_one("#brief-detail", Static).visual.plain
        assert _BRACKETED_RATIONALE in shown


@pytest.mark.asyncio
async def test_status_bar_shows_a_validation_error_verbatim(shell_env) -> None:
    # A bad mandate edit surfaces pydantic's message, which embeds
    # "[type=greater_than, input_value=..., input_type=...]" — not valid markup.
    _seed_mandate_and_profile(shell_env)
    app = _make_shell(shell_env, portfolio_id=PORTFOLIO_ID)
    async with app.run_test(size=_SIZE) as pilot:
        view = await _open_mandate(app, pilot)
        view.query_one("#mandate-capital", Input).value = "-5"
        app.action_save_mandate()
        await pilot.pause()
        assert app.last_status.startswith("invalid settings:")
        assert "capital" in app.last_status
        shown = app.query_one("#status-bar", Static).visual.plain
        assert shown == app.last_status


@pytest.mark.asyncio
async def test_order_edit_error_echoes_typed_text_verbatim(shell_env) -> None:
    app = _make_shell(shell_env)
    async with app.run_test(size=_SIZE) as pilot:
        await pilot.pause()
        screen = OrderEditScreen({"AAA": 1.0})
        app.push_screen(screen)
        await pilot.pause()
        screen.query_one("#edit-weights", Input).value = "AAA[/x]"
        screen._submit()
        await pilot.pause()
        shown = screen.query_one("#edit-error", Static).visual.plain
        assert "AAA[/x]" in shown


@pytest.mark.asyncio
async def test_questionnaire_error_shows_validation_text_verbatim(
    shell_env, monkeypatch
) -> None:
    app = _make_shell(shell_env)
    async with app.run_test(size=_SIZE) as pilot:
        await pilot.pause()
        screen = QuestionnaireScreen(ask_capital=True)
        app.push_screen(screen)
        await pilot.pause()

        def _reject() -> None:
            raise ValueError(_BRACKETED_RATIONALE)

        monkeypatch.setattr(screen, "build_submission", _reject)
        screen._submit()
        await pilot.pause()
        shown = screen.query_one("#q-error", Static).visual.plain
        assert _BRACKETED_RATIONALE in shown


# --- Mandate editor survives the poll repaint (persisted-source repaint rules) ----
# ``app._refresh()`` is exactly what each poll tick runs, so calling it between an
# edit and the action that reads the widgets reproduces the timer firing mid-edit.


@pytest.mark.asyncio
async def test_mandate_poll_tick_keeps_unsaved_run_policy_edits(shell_env) -> None:
    _seed_mandate_and_profile(shell_env)
    app = _make_shell(shell_env, portfolio_id=PORTFOLIO_ID)
    async with app.run_test(size=_SIZE) as pilot:
        view = await _open_mandate(app, pilot)
        view.query_one("#mandate-capital", Input).value = "250000"
        view.query_one("#mandate-base-currency", Input).value = "USD"
        view.query_one("#mandate-drift", Input).value = "0.25"
        view.query_one("#mandate-benchmark", Input).value = "SPY"
        app._refresh()
        await pilot.pause()
        assert view.query_one("#mandate-capital", Input).value == "250000"
        assert view.query_one("#mandate-base-currency", Input).value == "USD"
        assert view.query_one("#mandate-drift", Input).value == "0.25"
        assert view.query_one("#mandate-benchmark", Input).value == "SPY"
        app.action_save_mandate()
        await pilot.pause()
        await app.last_worker.wait()
        await pilot.pause()
    with shell_env.get_session() as session:
        reloaded = observe.get_mandate(session, PORTFOLIO_ID)
        assert reloaded.capital == Decimal("250000")
        assert reloaded.base_currency == "USD"
        assert reloaded.drift_l1_threshold == 0.25
        assert reloaded.benchmark == "SPY"


@pytest.mark.asyncio
async def test_mandate_poll_tick_keeps_gate_and_band_edits(shell_env) -> None:
    # A band picked then a tick: the override must log the picked (out-of-band) band,
    # not the suitability band the Select would snap back to.
    _seed_mandate_and_profile(shell_env, band="balanced")
    app = _make_shell(shell_env, portfolio_id=PORTFOLIO_ID)
    async with app.run_test(size=_SIZE) as pilot:
        view = await _open_mandate(app, pilot)
        view.query_one("#mandate-band", Select).value = "aggressive"
        view.query_one("#gate-place-orders", Checkbox).value = False
        app._refresh()
        await pilot.pause()
        assert view.proposed_band() == "aggressive"
        assert view.query_one("#gate-place-orders", Checkbox).value is False
        app.action_override_guardrail()
        await pilot.pause()
        await app.last_worker.wait()
        await pilot.pause()
    with shell_env.get_session() as session:
        rows = HumanAuditLogRepository(session).list_recent(action="guardrail_override")
        assert len(rows) == 1
        assert rows[0].new_value == "aggressive"
        assert rows[0].override_flag is True
        assert rows[0].suitability_flag is True


@pytest.mark.asyncio
async def test_mandate_poll_tick_keeps_removed_directive_and_highlight(
    shell_env,
) -> None:
    with shell_env.get_session() as session:
        mandate = make_mandate().model_copy(
            update={"remembered_directives": ("a", "b", "c")}
        )
        MandateRepository(session).upsert(mandate)
        session.commit()
    app = _make_shell(shell_env, portfolio_id=PORTFOLIO_ID)
    async with app.run_test(size=_SIZE) as pilot:
        view = await _open_mandate(app, pilot)
        listview = view.query_one("#mandate-directives", ListView)
        listview.index = 2
        view.action_remove_directive()
        await pilot.pause()
        listview.index = 0
        await pilot.pause()
        app._refresh()
        await pilot.pause()
        assert view._directives == ["a", "b"]
        assert listview.index == 0  # the highlight is not reset by a tick


@pytest.mark.asyncio
async def test_mandate_repaints_when_persisted_mandate_changes(shell_env) -> None:
    # The guard must not freeze the editor: a change made elsewhere still shows up.
    _seed_mandate_and_profile(shell_env)
    app = _make_shell(shell_env, portfolio_id=PORTFOLIO_ID, config=_NO_BASELINE_GATES)
    async with app.run_test(size=_SIZE) as pilot:
        view = await _open_mandate(app, pilot)
        with shell_env.get_session() as session:
            changed = make_mandate().model_copy(
                update={
                    "capital": Decimal("500000"),
                    "drift_l1_threshold": 0.3,
                    "hitl_gates": (),
                    "remembered_directives": ("Keep 5% cash",),
                }
            )
            MandateRepository(session).upsert(changed)
            session.commit()
        app._refresh()
        await pilot.pause()
        assert view.query_one("#mandate-capital", Input).value == "500000"
        assert view.query_one("#mandate-drift", Input).value == "0.3"
        assert view.query_one("#gate-place-orders", Checkbox).value is False
        assert view._directives == ["Keep 5% cash"]


@pytest.mark.asyncio
async def test_mandate_repaints_when_focus_moves_to_another_portfolio(
    shell_env,
) -> None:
    # Two portfolios with identical persisted values: an unsaved edit on the first must
    # not leak into the second just because nothing "changed" in the data.
    with shell_env.get_session() as session:
        MandateRepository(session).upsert(make_mandate(_PID_A))
        MandateRepository(session).upsert(make_mandate(_PID_B))
        session.commit()
    app = _make_shell(shell_env, portfolio_id=_PID_A)
    async with app.run_test(size=_SIZE) as pilot:
        view = await _open_mandate(app, pilot)
        view.query_one("#mandate-capital", Input).value = "999"
        app.focus_portfolio(_PID_B)
        await pilot.pause()
        assert view.query_one("#mandate-capital", Input).value == "100000"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("stored", "place_orders_checked", "expected"),
    [
        (
            ("place_orders", "optimize_portfolio"),
            True,
            ("place_orders", "optimize_portfolio"),
        ),
        (("place_orders", "optimize_portfolio"), False, ("optimize_portfolio",)),
        (("optimize_portfolio",), False, ("optimize_portfolio",)),
        (("optimize_portfolio",), True, ("optimize_portfolio", "place_orders")),
    ],
)
async def test_mandate_gate_edit_preserves_gates_outside_the_editor(
    shell_env, stored, place_orders_checked, expected
) -> None:
    # Only ``place_orders`` is editable here; a CLI-configured extra gate must survive.
    with shell_env.get_session() as session:
        mandate = make_mandate().model_copy(update={"hitl_gates": stored})
        MandateRepository(session).upsert(mandate)
        session.commit()
    app = _make_shell(shell_env, portfolio_id=PORTFOLIO_ID, config=_NO_BASELINE_GATES)
    async with app.run_test(size=_SIZE) as pilot:
        view = await _open_mandate(app, pilot)
        view.query_one("#gate-place-orders", Checkbox).value = place_orders_checked
        assert view.proposed_mandate().hitl_gates == expected


@pytest.mark.asyncio
async def test_mandate_save_keeps_extra_gate_when_only_drift_changes(
    shell_env,
) -> None:
    with shell_env.get_session() as session:
        mandate = make_mandate().model_copy(
            update={"hitl_gates": ("place_orders", "optimize_portfolio")}
        )
        MandateRepository(session).upsert(mandate)
        session.commit()
    app = _make_shell(shell_env, portfolio_id=PORTFOLIO_ID)
    async with app.run_test(size=_SIZE) as pilot:
        view = await _open_mandate(app, pilot)
        view.query_one("#mandate-drift", Input).value = "0.2"
        app.action_save_mandate()
        await pilot.pause()
        await app.last_worker.wait()
        await pilot.pause()
    with shell_env.get_session() as session:
        reloaded = observe.get_mandate(session, PORTFOLIO_ID)
        assert reloaded.drift_l1_threshold == 0.2
        assert reloaded.hitl_gates == ("place_orders", "optimize_portfolio")


@pytest.mark.asyncio
async def test_mandate_directives_render_verbatim_not_as_markup(shell_env) -> None:
    # Free text typed by the adviser: ``[/s]`` is an unmatched closing tag (crashes a
    # markup-parsing Label) and ``[urgent]`` would be swallowed as a style tag.
    directives = ("Cap tech at 20% [/s]", "Trim AAA [urgent]", "Keep cash [5%]")
    with shell_env.get_session() as session:
        mandate = make_mandate().model_copy(
            update={"remembered_directives": directives}
        )
        MandateRepository(session).upsert(mandate)
        session.commit()
    app = _make_shell(shell_env, portfolio_id=PORTFOLIO_ID)
    async with app.run_test(size=_SIZE) as pilot:
        view = await _open_mandate(app, pilot)
        labels = view.query("#mandate-directives ListItem Label")
        assert [str(label.visual) for label in labels] == list(directives)


def _seed_nav(env, pid=PORTFOLIO_ID) -> None:
    """Persist one NAV point so the portfolio counts as already marked."""
    from fund.audit.nav_history_repository import NavHistoryRepository

    with env.get_session() as session:
        NavHistoryRepository(session).upsert_navs(
            [
                {
                    "portfolio_id": pid,
                    "date": date(2025, 1, 2),
                    "nav": Decimal("100000"),
                    "benchmark": None,
                }
            ]
        )
        session.commit()


@pytest.mark.asyncio
async def test_mandate_base_currency_is_locked_once_nav_history_exists(
    shell_env,
) -> None:
    # nav_history carries no currency column: re-basing a marked portfolio would leave
    # the old rows in the old currency next to a re-marked tail in the new one.
    _seed_mandate_and_profile(shell_env)
    _seed_nav(shell_env)
    app = _make_shell(shell_env, portfolio_id=PORTFOLIO_ID)
    async with app.run_test(size=_SIZE) as pilot:
        view = await _open_mandate(app, pilot)
        currency = view.query_one("#mandate-base-currency", Input)
        assert currency.disabled is True
        currency.value = "USD"
        with pytest.raises(ValueError, match="base currency"):
            view.proposed_mandate()
        app.action_save_mandate()
        await pilot.pause()
        assert app.last_worker is None
        assert "base currency" in app.last_status
    with shell_env.get_session() as session:
        assert observe.get_mandate(session, PORTFOLIO_ID).base_currency == "EUR"


@pytest.mark.asyncio
async def test_mandate_locked_base_currency_still_saves_other_edits(shell_env) -> None:
    _seed_mandate_and_profile(shell_env)
    _seed_nav(shell_env)
    app = _make_shell(shell_env, portfolio_id=PORTFOLIO_ID)
    async with app.run_test(size=_SIZE) as pilot:
        view = await _open_mandate(app, pilot)
        view.query_one("#mandate-drift", Input).value = "0.2"
        app.action_save_mandate()
        await pilot.pause()
        await app.last_worker.wait()
        await pilot.pause()
    with shell_env.get_session() as session:
        reloaded = observe.get_mandate(session, PORTFOLIO_ID)
        assert reloaded.drift_l1_threshold == 0.2
        assert reloaded.base_currency == "EUR"


@pytest.mark.asyncio
async def test_mandate_base_currency_is_editable_before_first_nav_mark(
    shell_env,
) -> None:
    _seed_mandate_and_profile(shell_env)
    app = _make_shell(shell_env, portfolio_id=PORTFOLIO_ID)
    async with app.run_test(size=_SIZE) as pilot:
        view = await _open_mandate(app, pilot)
        currency = view.query_one("#mandate-base-currency", Input)
        assert currency.disabled is False
        currency.value = "USD"
        assert view.proposed_mandate().base_currency == "USD"


@pytest.mark.asyncio
@pytest.mark.parametrize("ledger", ["position", "paper_order"])
async def test_mandate_base_currency_is_locked_by_positions_or_orders_too(
    shell_env, ledger
) -> None:
    # A portfolio can hold positions or paper orders before its first daily NAV mark;
    # re-basing it then would still mark that ledger in the wrong currency.
    from fund.audit.positions_repository import PositionRepository

    _seed_mandate_and_profile(shell_env)
    with shell_env.get_session() as session:
        if ledger == "position":
            PositionRepository(session).set_holdings(
                PORTFOLIO_ID, [{"ticker": "AAA", "weight": 1.0}], asof=date(2025, 1, 2)
            )
        else:
            session.add(
                PaperOrder(
                    portfolio_id=PORTFOLIO_ID,
                    asof=date(2025, 1, 2),
                    weights_hash="h1",
                    weights={"AAA": 1.0},
                    fill_date=date(2025, 1, 3),
                    lines=[],
                    notional=1000.0,
                    total_commission=0.0,
                    total_slippage_cost=0.0,
                )
            )
        session.commit()
    app = _make_shell(shell_env, portfolio_id=PORTFOLIO_ID)
    async with app.run_test(size=_SIZE) as pilot:
        view = await _open_mandate(app, pilot)
        currency = view.query_one("#mandate-base-currency", Input)
        assert currency.disabled is True
        currency.value = "USD"
        with pytest.raises(ValueError, match="base currency"):
            view.proposed_mandate()


@pytest.mark.asyncio
@pytest.mark.parametrize("typed", ["5", "10", "inf"])
async def test_mandate_rejects_a_drift_threshold_above_the_l1_bound(
    shell_env, typed
) -> None:
    # A percent-style entry ("5" for a 5% band) would save and then never breach.
    _seed_mandate_and_profile(shell_env)
    app = _make_shell(shell_env, portfolio_id=PORTFOLIO_ID)
    async with app.run_test(size=_SIZE) as pilot:
        view = await _open_mandate(app, pilot)
        view.query_one("#mandate-drift", Input).value = typed
        app.action_save_mandate()
        await pilot.pause()
        assert app.last_worker is None
        assert "invalid settings" in app.last_status
    with shell_env.get_session() as session:
        assert observe.get_mandate(session, PORTFOLIO_ID).drift_l1_threshold == 0.1


@pytest.mark.asyncio
async def test_mandate_drift_input_states_its_unit(shell_env) -> None:
    app = _make_shell(shell_env, portfolio_id=PORTFOLIO_ID)
    async with app.run_test(size=_SIZE) as pilot:
        view = await _open_mandate(app, pilot)
        placeholder = view.query_one("#mandate-drift", Input).placeholder
        assert "L1" in placeholder
        assert "0-2" in placeholder


def _store_raw_mandate(env, pid: uuid.UUID, **fields) -> None:
    """Persist a valid mandate for ``pid``, then overwrite JSON fields raw."""
    with env.get_session() as session:
        row = MandateRepository(session).upsert(make_mandate(pid))
        row.mandate = {**row.mandate, **fields}
        session.commit()


@pytest.mark.asyncio
async def test_posture_roster_keeps_other_portfolios_when_one_mandate_is_unreadable(
    shell_env,
) -> None:
    with shell_env.get_session() as session:
        _seed_run(session, _PID_A, seed=1, status="paused")
        _seed_run(session, _PID_B, seed=2)
        session.commit()
    _store_raw_mandate(shell_env, _PID_A)
    _store_raw_mandate(shell_env, _PID_B, capital="-1")  # cannot be repaired

    app = _make_shell(shell_env)
    async with app.run_test(size=_SIZE) as pilot:
        view = await _open_posture(app, pilot)
        assert view.query_one("#posture-roster", DataTable).row_count == 2
        labels = {row.portfolio_id: row.label for row in view._roster}
        assert labels[_PID_A] == "ok"
        assert labels[_PID_B] == "error"  # dot + label, never colour alone
        assert "2 pf" in str(view.query_one("#posture-strip", Static).render())


@pytest.mark.asyncio
async def test_posture_and_mandate_load_a_legacy_over_bound_drift_threshold(
    shell_env,
) -> None:
    # Saved before the schema capped the threshold at the L1 bound of 2.
    _seed_mandate_and_profile(shell_env)
    _store_raw_mandate(shell_env, PORTFOLIO_ID, drift_l1_threshold=5.0)

    app = _make_shell(shell_env, portfolio_id=PORTFOLIO_ID)
    async with app.run_test(size=_SIZE) as pilot:
        posture = await _open_posture(app, pilot)
        assert [row.label for row in posture._roster] == ["ok"]
        mandate = await _open_mandate(app, pilot)
        assert mandate.mandate is not None
        # Clamped to just under the open L1 bound: a trigger that can never fire.
        drift = float(mandate.query_one("#mandate-drift", Input).value)
        assert drift == pytest.approx(2.0)
        assert drift < 2.0


def _fail_get_mandate_for(monkeypatch, *pids) -> None:
    """Make ``observe.get_mandate`` raise for ``pids`` (all portfolios when empty)."""
    real = observe.get_mandate

    def flaky(session, portfolio_id):
        if not pids or portfolio_id in pids:
            raise RuntimeError("db hiccup [type=boom]")
        return real(session, portfolio_id)

    monkeypatch.setattr(observe, "get_mandate", flaky)


@pytest.mark.asyncio
async def test_mandate_read_failure_keeps_the_editor_and_reports_the_error(
    shell_env, monkeypatch
) -> None:
    _seed_mandate_and_profile(shell_env)
    app = _make_shell(shell_env, portfolio_id=PORTFOLIO_ID)
    async with app.run_test(size=_SIZE) as pilot:
        view = await _open_mandate(app, pilot)
        view.query_one("#mandate-capital", Input).value = "250000"
        _fail_get_mandate_for(monkeypatch)
        app._refresh()
        await pilot.pause()
        assert view.mandate is not None
        assert view.query_one("#mandate-capital", Input).value == "250000"
        assert view.query_one("#mandate-drift", Input).value == "0.1"
        triggers = str(view.query_one("#mandate-triggers", Static).render())
        assert "read failed" in triggers
        assert "no mandate" not in triggers


@pytest.mark.asyncio
async def test_mandate_unreadable_at_open_is_not_reported_as_missing(
    shell_env, monkeypatch
) -> None:
    _seed_mandate_and_profile(shell_env)
    _fail_get_mandate_for(monkeypatch)
    app = _make_shell(shell_env, portfolio_id=PORTFOLIO_ID)
    async with app.run_test(size=_SIZE) as pilot:
        view = await _open_mandate(app, pilot)
        triggers = str(view.query_one("#mandate-triggers", Static).render())
        assert "read failed" in triggers
        assert "no mandate" not in triggers
        app.action_save_mandate()
        await pilot.pause()
        assert app.last_worker is None
        assert "focus a portfolio with a mandate" not in app.last_status
        assert "unreadable" in app.last_status


@pytest.mark.asyncio
async def test_mandate_read_failure_after_switch_does_not_keep_the_old_portfolio(
    shell_env, monkeypatch
) -> None:
    # Saving the stale mandate would write portfolio A's policy onto portfolio B.
    with shell_env.get_session() as session:
        MandateRepository(session).upsert(make_mandate(_PID_A))
        MandateRepository(session).upsert(make_mandate(_PID_B))
        session.commit()
    app = _make_shell(shell_env, portfolio_id=_PID_A)
    async with app.run_test(size=_SIZE) as pilot:
        view = await _open_mandate(app, pilot)
        assert view.query_one("#mandate-capital", Input).value == "100000"
        _fail_get_mandate_for(monkeypatch, _PID_B)
        app.focus_portfolio(_PID_B)
        await pilot.pause()
        assert view.mandate is None
        assert view.query_one("#mandate-capital", Input).value == ""
        triggers = str(view.query_one("#mandate-triggers", Static).render())
        assert "read failed" in triggers


def _seed_gated_run(session, status: str = "paused") -> uuid.UUID:
    """Seed a run for _PID_A parked at ``status``; return its id."""
    repo = AgentRunRepository(session)
    run = repo.create_run(
        portfolio_id=_PID_A,
        asof=date(2026, 1, 2),
        seed=1,
        universe=[],
        optimizer_config={},
    )
    if status == "paused":
        repo.mark_paused(run.id)
    return run.id


async def _stream_to_gate(view, pilot, run_id: uuid.UUID) -> None:
    """Drive the scripted round into the live tail, ending at the paused gate."""
    view.start_live(run_id, _PID_A)
    for event in _scripted_stream(run_id):
        view.ingest_event(event)
        await pilot.pause()


@pytest.mark.asyncio
async def test_deliberation_live_ends_once_the_gated_run_is_resolved(
    shell_env,
) -> None:
    with shell_env.get_session() as session:
        run_id = _seed_gated_run(session)
        session.commit()
    app = _make_shell(shell_env, portfolio_id=_PID_A)
    async with app.run_test(size=_SIZE) as pilot:
        view = await _open_deliberation(app, pilot)
        await _stream_to_gate(view, pilot, run_id)
        app._refresh()
        await pilot.pause()
        assert view.live_run_id == run_id  # still at the gate: the tail stays up

        with shell_env.get_session() as session:  # the gate is approved elsewhere
            AgentRunRepository(session).finalize_run(
                run_id, weights={}, status="completed"
            )
            session.commit()
        app._refresh()
        await pilot.pause()

        assert view.live_run_id is None
        assert view.live_portfolio_id is None
        assert view.query_one("#delib-live", DataTable).display is False
        assert view.query_one("#delib-runs", DataTable).display is True
        assert view.query_one("#delib-runs", DataTable).row_count == 1
        view.select_run(run_id)  # replay is reachable again (the brief jump)
        assert view.selected_run_id == run_id


@pytest.mark.asyncio
async def test_deliberation_live_ends_when_focus_leaves_the_streamed_portfolio(
    shell_env,
) -> None:
    with shell_env.get_session() as session:
        run_id = _seed_gated_run(session)
        session.commit()
    app = _make_shell(shell_env, portfolio_id=_PID_A)
    async with app.run_test(size=_SIZE) as pilot:
        view = await _open_deliberation(app, pilot)
        await _stream_to_gate(view, pilot, run_id)
        app.focus_portfolio(_PID_B)
        await pilot.pause()
        assert view.live_run_id is None  # B must not show A's stale tail
        assert view.query_one("#delib-runs", DataTable).display is True


@pytest.mark.asyncio
async def test_deliberation_live_survives_focus_move_while_stream_in_flight(
    shell_env,
) -> None:
    with shell_env.get_session() as session:
        run_id = _seed_gated_run(session, status="pending")
        session.commit()
    app = _make_shell(shell_env, portfolio_id=_PID_A)
    async with app.run_test(size=_SIZE) as pilot:
        view = await _open_deliberation(app, pilot)
        view.start_live(run_id, _PID_A)
        app._streaming = True  # the stream worker is still feeding events
        app.focus_portfolio(_PID_B)
        await pilot.pause()
        assert view.live_run_id == run_id
        assert view.live_portfolio_id == _PID_A  # a barge-in still targets A


def _seed_extra_runs(session, count: int) -> list[uuid.UUID]:
    """Seed ``count`` bare runs for _PID_A, one day apart; return their ids."""
    repo = AgentRunRepository(session)
    return [
        repo.create_run(
            portfolio_id=_PID_A,
            asof=date(2026, 2, 1 + offset),
            seed=1,
            universe=[],
            optimizer_config={},
        ).id
        for offset in range(count)
    ]


@pytest.mark.asyncio
async def test_deliberation_poll_tick_keeps_run_and_step_cursors(shell_env) -> None:
    with shell_env.get_session() as session:
        _seed_extra_runs(session, 3)
        run_id = _seed_run_with_steps(session)
        session.commit()
    app = _make_shell(shell_env, portfolio_id=_PID_A)
    async with app.run_test(size=_SIZE) as pilot:
        view = await _open_deliberation(app, pilot)
        view.select_run(run_id)
        await pilot.pause()
        runs_table = view.query_one("#delib-runs", DataTable)
        steps_table = view.query_one("#delib-steps", DataTable)
        assert runs_table.row_count == 4
        assert steps_table.row_count == 3
        runs_table.move_cursor(row=2)
        steps_table.move_cursor(row=2)
        await pilot.pause()

        app._refresh()  # what the 2s poll timer does
        await pilot.pause()

        assert runs_table.cursor_row == 2  # Enter must still act on the same run
        assert steps_table.cursor_row == 2


def _seed_run_on_day(session, day: int, *, decisions: int = 0) -> uuid.UUID:
    """Seed a _PID_A run created on 2026-03-``day`` (so list order is deterministic)."""
    repo = AgentRunRepository(session)
    run = repo.create_run(
        portfolio_id=_PID_A,
        asof=date(2026, 3, day),
        seed=1,
        universe=[],
        optimizer_config={},
    )
    run.created_at = datetime(2026, 3, day, tzinfo=UTC)
    for _ in range(decisions):
        repo.append_decision(run.id, agent="risk", step="risk_check")
    session.flush()
    return run.id


@pytest.mark.asyncio
async def test_deliberation_switching_runs_resets_the_step_cursor(shell_env) -> None:
    with shell_env.get_session() as session:
        first = _seed_run_on_day(session, 1, decisions=5)
        second = _seed_run_on_day(session, 2, decisions=5)
        session.commit()
    app = _make_shell(shell_env, portfolio_id=_PID_A)
    async with app.run_test(size=_SIZE) as pilot:
        view = await _open_deliberation(app, pilot)
        view.select_run(first)
        await pilot.pause()
        steps = view.query_one("#delib-steps", DataTable)
        steps.move_cursor(row=3)
        await pilot.pause()
        view.select_run(second)  # step keys are positions: not comparable across runs
        await pilot.pause()
        assert steps.row_count == 5
        assert steps.cursor_row == 0


def _row_key_at(table: DataTable, row: int) -> str | None:
    return table.coordinate_to_cell_key(Coordinate(row, 0)).row_key.value


@pytest.mark.asyncio
async def test_deliberation_cursor_follows_its_run_when_a_newer_run_appears(
    shell_env,
) -> None:
    with shell_env.get_session() as session:
        for day in (1, 2, 3):
            _seed_run_on_day(session, day)
        session.commit()
    app = _make_shell(shell_env, portfolio_id=_PID_A)
    async with app.run_test(size=_SIZE) as pilot:
        view = await _open_deliberation(app, pilot)
        runs_table = view.query_one("#delib-runs", DataTable)
        runs_table.move_cursor(row=2)  # the oldest run
        await pilot.pause()
        highlighted = _row_key_at(runs_table, 2)

        with shell_env.get_session() as session:  # a newer run lands at the top
            _seed_run_on_day(session, 9)
            session.commit()
        app._refresh()
        await pilot.pause()

        assert runs_table.row_count == 4
        assert runs_table.cursor_row == 3
        assert _row_key_at(runs_table, runs_table.cursor_row) == highlighted


@pytest.mark.asyncio
async def test_deliberation_long_transcript_keeps_cursor_and_scroll_on_growth(
    shell_env,
) -> None:
    with shell_env.get_session() as session:
        run_id = _seed_run_on_day(session, 1, decisions=40)
        session.commit()
    app = _make_shell(shell_env, portfolio_id=_PID_A)
    async with app.run_test(size=_SIZE) as pilot:
        view = await _open_deliberation(app, pilot)
        view.select_run(run_id)
        await pilot.pause()
        steps = view.query_one("#delib-steps", DataTable)
        assert steps.row_count == 40
        steps.focus()
        steps.move_cursor(row=30)
        await pilot.pause()
        scrolled_to = steps.scroll_y
        assert scrolled_to > 0  # the transcript is taller than the pane

        with shell_env.get_session() as session:  # the run grows by one step
            AgentRunRepository(session).append_decision(
                run_id, agent="executor", step="place_orders"
            )
            session.commit()
        app._refresh()
        await pilot.pause()
        await pilot.pause()

        assert steps.row_count == 41
        assert steps.cursor_row == 30
        assert steps.scroll_y == scrolled_to


@pytest.mark.asyncio
async def test_deliberation_enter_on_a_step_leaves_the_cursor_on_that_step(
    shell_env,
) -> None:
    with shell_env.get_session() as session:
        run_id = _seed_run_on_day(session, 1, decisions=30)
        session.commit()
    app = _make_shell(shell_env, portfolio_id=_PID_A)
    async with app.run_test(size=_SIZE) as pilot:
        view = await _open_deliberation(app, pilot)
        view.select_run(run_id)
        await pilot.pause()
        steps = view.query_one("#delib-steps", DataTable)
        steps.focus()
        steps.move_cursor(row=12)
        await pilot.pause()
        await pilot.press("enter")
        await pilot.pause()
        assert view.selected_step == 12
        assert steps.cursor_row == 12  # a second Enter must not select step 0
        await pilot.press("enter")
        await pilot.pause()
        assert view.selected_step == 12


@pytest.mark.asyncio
async def test_deliberation_live_status_column_is_dot_plus_label(shell_env) -> None:
    """Status never travels as a bare glyph: the live column is headed ``status`` and
    each cell pairs the marker with a word, the gate row reading as paused."""
    app = _make_shell(shell_env, portfolio_id=_PID_A)
    async with app.run_test(size=_SIZE) as pilot:
        view = await _open_deliberation(app, pilot)
        rid = uuid.uuid4()
        view.start_live(rid, _PID_A)
        await pilot.pause()
        live = view.query_one("#delib-live", DataTable)
        assert next(iter(live.columns.values())).label.plain == "status"
        view.ingest_event(_scripted_stream(rid)[0])
        assert live.get_cell_at(Coordinate(0, 0)) == "● live"
        view.ingest_event(_scripted_stream(rid)[1])
        assert live.get_cell_at(Coordinate(0, 0)) == "✓ done"
        view.ingest_event(_scripted_stream(rid)[2])
        assert live.get_cell_at(Coordinate(2, 0)) == "· paused"


def _raise_once_read(message: str):
    """A stand-in observe read that always fails with ``RuntimeError(message)``."""

    def _boom(*_a, **_k):
        raise RuntimeError(message)

    return _boom


@pytest.mark.asyncio
async def test_deliberation_failed_poll_keeps_selection_and_says_why(
    shell_env, monkeypatch
) -> None:
    with shell_env.get_session() as session:
        run_id = _seed_run_with_steps(session)
        session.commit()
    app = _make_shell(shell_env, portfolio_id=_PID_A)
    async with app.run_test(size=_SIZE) as pilot:
        view = await _open_deliberation(app, pilot)
        view.select_run(run_id)
        await pilot.pause()
        view.select_step(1)
        await pilot.pause()
        assert "risk" in view.detail_text
        runs_table = view.query_one("#delib-runs", DataTable)
        steps_table = view.query_one("#delib-steps", DataTable)
        subtitle = view.query_one("#delib-subtitle", Label)

        real = observe.list_portfolio_runs
        monkeypatch.setattr(observe, "list_portfolio_runs", _raise_once_read("db blip"))
        app._refresh()  # one failed poll tick
        await pilot.pause()

        assert view.selected_run_id == run_id  # a hiccup is not "the run vanished"
        assert view.selected_step == 1
        assert runs_table.row_count == 1
        assert steps_table.row_count == 3
        assert "read failed" in subtitle.visual.plain
        assert "db blip" in subtitle.visual.plain

        monkeypatch.setattr(observe, "list_portfolio_runs", real)
        app._refresh()  # the next tick recovers with the selection intact
        await pilot.pause()
        assert "risk" in view.detail_text
        assert "read failed" not in subtitle.visual.plain


@pytest.mark.asyncio
async def test_deliberation_failed_transcript_read_keeps_the_run_list(
    shell_env, monkeypatch
) -> None:
    with shell_env.get_session() as session:
        run_id = _seed_run_with_steps(session)
        session.commit()
    app = _make_shell(shell_env, portfolio_id=_PID_A)
    async with app.run_test(size=_SIZE) as pilot:
        view = await _open_deliberation(app, pilot)
        view.select_run(run_id)
        await pilot.pause()
        monkeypatch.setattr(
            observe, "load_run_transcript", _raise_once_read("checkpoint gone")
        )
        app._refresh()
        await pilot.pause()
        assert view.query_one("#delib-runs", DataTable).row_count == 1
        assert view.selected_run_id == run_id
        assert (
            "checkpoint gone" in view.query_one("#delib-subtitle", Label).visual.plain
        )


@pytest.mark.asyncio
async def test_deliberation_failed_read_does_not_show_another_portfolios_runs(
    shell_env, monkeypatch
) -> None:
    with shell_env.get_session() as session:
        _seed_run_with_steps(session)
        session.commit()
    app = _make_shell(shell_env, portfolio_id=_PID_A)
    async with app.run_test(size=_SIZE) as pilot:
        view = await _open_deliberation(app, pilot)
        runs_table = view.query_one("#delib-runs", DataTable)
        assert runs_table.row_count == 1
        monkeypatch.setattr(observe, "list_portfolio_runs", _raise_once_read("down"))
        app.focus_portfolio(_PID_B)
        await pilot.pause()
        assert runs_table.row_count == 0  # A's rows must not linger under B


@pytest.mark.asyncio
async def test_performance_fx_gap_says_why_the_holdings_are_missing(shell_env) -> None:
    """An empty table from an FX gap must not read like a book with no holdings."""
    with shell_env.get_session() as session:
        _seed_perf(session, _PID_A, with_fx=False)
        session.commit()

    app = _make_shell(shell_env, portfolio_id=_PID_A)
    async with app.run_test(size=_SIZE) as pilot:
        view = await _open_performance(app, pilot)
        assert "holdings unavailable" in view.detail_text
        assert "FxCoverageError" in view.detail_text
        assert "(select a holding)" not in view.detail_text


@pytest.mark.asyncio
async def test_performance_failed_holdings_read_keeps_rows_and_selection(
    shell_env, monkeypatch
) -> None:
    with shell_env.get_session() as session:
        _seed_perf(session, _PID_A)
        session.commit()

    app = _make_shell(shell_env, portfolio_id=_PID_A)
    async with app.run_test(size=_SIZE) as pilot:
        view = await _open_performance(app, pilot)
        view.select_ticker("US1")
        table = view.query_one("#perf-holdings", DataTable)
        assert table.row_count == 1

        real = observe.holdings_summary
        monkeypatch.setattr(observe, "holdings_summary", _raise_once_read("db blip"))
        app._refresh()
        await pilot.pause()
        assert view.selected_ticker == "US1"  # a blip must not drop the drill-down
        assert table.row_count == 1
        assert "db blip" in view.detail_text
        assert "US1" in view.detail_text
        assert "+1.20%" in view.summary_text  # the FX-independent strip is untouched

        monkeypatch.setattr(observe, "holdings_summary", real)
        app._refresh()
        await pilot.pause()
        assert view.selected_ticker == "US1"
        assert "holdings unavailable" not in view.detail_text


@pytest.mark.asyncio
async def test_performance_failed_summary_read_states_the_reason(
    shell_env, monkeypatch
) -> None:
    with shell_env.get_session() as session:
        _seed_perf(session, _PID_A)
        session.commit()
    monkeypatch.setattr(observe, "performance_summary", _raise_once_read("nav blip"))

    app = _make_shell(shell_env, portfolio_id=_PID_A)
    async with app.run_test(size=_SIZE) as pilot:
        view = await _open_performance(app, pilot)
        strip = view.query_one("#perf-returns", Static).visual.plain
        assert "performance unavailable" in strip
        assert "nav blip" in strip


@pytest.mark.asyncio
async def test_performance_failed_read_does_not_show_another_portfolios_book(
    shell_env, monkeypatch
) -> None:
    with shell_env.get_session() as session:
        _seed_perf(session, _PID_A)
        session.commit()

    app = _make_shell(shell_env, portfolio_id=_PID_A)
    async with app.run_test(size=_SIZE) as pilot:
        view = await _open_performance(app, pilot)
        table = view.query_one("#perf-holdings", DataTable)
        assert table.row_count == 1
        monkeypatch.setattr(observe, "holdings_summary", _raise_once_read("down"))
        app.focus_portfolio(_PID_B)
        await pilot.pause()
        assert table.row_count == 0  # A's holdings must not linger under B


@pytest.mark.asyncio
async def test_mandate_save_with_invalid_edit_reports_status_without_crashing(
    shell_env,
) -> None:
    """A pydantic error on a bad edit lands in the status bar as plain text."""
    _seed_mandate_and_profile(shell_env)
    app = _make_shell(shell_env, portfolio_id=PORTFOLIO_ID)
    async with app.run_test(size=_SIZE) as pilot:
        view = await _open_mandate(app, pilot)
        view.query_one("#mandate-base-currency", Input).value = "usd"
        app.action_save_mandate()
        await pilot.pause()
        assert app.is_running
        assert app.last_worker is None
        assert app.last_status.startswith("invalid settings")
        assert "base_currency" in str(app.query_one("#status-bar", Static).render())


@pytest.mark.asyncio
async def test_order_edit_error_with_bracketed_input_is_plain_text(shell_env) -> None:
    """Echoing the adviser's typo must not be parsed as markup (it would crash)."""
    app = _make_shell(shell_env)
    async with app.run_test(size=_SIZE) as pilot:
        await pilot.pause()
        screen = OrderEditScreen({"AAA": 1.0})
        app.push_screen(screen)
        await pilot.pause()
        screen.query_one("#edit-weights", Input).value = "[/x]"
        screen._submit()
        await pilot.pause()
        assert app.is_running
        assert isinstance(app.screen, OrderEditScreen)
        assert "[/x]" in str(screen.query_one("#edit-error", Static).render())


class _FailingAskModel(NoToolsChatModel):
    """A chat model whose call raises a pydantic-style bracketed error message."""

    @property
    def _llm_type(self) -> str:
        return "failing-ask"

    def _generate(self, messages, stop=None, run_manager=None, **_):
        """Raise an error whose text looks like Textual markup (no network)."""
        raise ValueError(
            "1 validation error for Answer\n"
            "  Input should be <= 1 [type=less_than_equal, input_value=5.0, "
            "input_type=float]"
        )


@pytest.mark.asyncio
async def test_ask_model_error_with_bracketed_text_is_plain_text(shell_env) -> None:
    """A model error echoed into the log must not be parsed as markup."""
    with shell_env.get_session() as session:
        _seed_run(session, _PID_A, seed=1)
        session.commit()

    app = _make_shell(
        shell_env, portfolio_id=_PID_A, model_factory=lambda: _FailingAskModel()
    )
    async with app.run_test(size=_SIZE) as pilot:
        view = await _open_ask(app, pilot)
        view.submit_turn("how are we doing?")
        await pilot.pause()
        worker = app.last_worker
        assert worker is not None
        await worker.wait()
        await pilot.pause()
        assert app.is_running
        assert view.last_answer == ""
        log = str(view.query_one("#ask-log", Static).render())
        assert "ask failed" in log
        assert "[type=less_than_equal" in log


@pytest.mark.asyncio
async def test_ask_turn_and_answer_with_brackets_render_verbatim(shell_env) -> None:
    """Bracketed adviser input and model output are shown literally, not as markup."""
    with shell_env.get_session() as session:
        _seed_run(session, _PID_A, seed=1)
        session.commit()

    app = _make_shell(
        shell_env,
        portfolio_id=_PID_A,
        model_factory=lambda: _CannedAskModel(answer="see [/x] and [1] for detail"),
    )
    async with app.run_test(size=_SIZE) as pilot:
        view = await _open_ask(app, pilot)
        view.submit_turn("what is [/y]?")
        await pilot.pause()
        worker = app.last_worker
        assert worker is not None
        await worker.wait()
        await pilot.pause()
        assert app.is_running
        log = str(view.query_one("#ask-log", Static).render())
        assert "what is [/y]?" in log
        assert "see [/x] and [1] for detail" in log


@pytest.mark.asyncio
async def test_questionnaire_enter_in_a_text_field_submits(shell_env) -> None:
    """``↵`` in an Input submits, matching the order editor, for keyboard-only use."""
    from _profiler_fakes import make_answers

    results: list = []
    app = _make_shell(shell_env)
    async with app.run_test(size=_SIZE) as pilot:
        await pilot.pause()
        screen = QuestionnaireScreen(ask_capital=True)
        app.push_screen(screen, results.append)
        await pilot.pause()
        _fill_questionnaire(screen, make_answers(), capital="100000")
        screen.query_one("#q-buffer", Input).focus()
        await pilot.press("enter")
        await pilot.pause()
        assert not isinstance(app.screen, QuestionnaireScreen)
    assert len(results) == 1
    assert results[0].capital == Decimal("100000")


def test_live_risk_event_does_not_advertise_a_recompute_it_cannot_run() -> None:
    """Recompute is replay-only, so a live risk report must show its own text, not a
    'compute to view' verdict the adviser has no key to resolve."""
    from fund.tui.views import _stream_detail

    event = StreamEvent(
        kind="step",
        run_id=uuid.uuid4(),
        index=3,
        agent="risk",
        step="report",
        status=StepStatus.LIVE,
        text="all names inside the mandate bounds",
    )
    detail = _stream_detail(event)
    assert "all names inside the mandate bounds" in detail
    assert "compute to view" not in detail
    assert "pending" not in detail


def test_readout_risk_skips_pending_markers_where_recompute_is_unavailable() -> None:
    """A surface that cannot expand gets no read-out for a risk step (the caller keeps
    the raw text), but a recompute that is already in hand still renders."""
    from fund import readouts_compute
    from fund.tui.readouts import render_readout

    assert render_readout("risk", "report", None, expandable=False) is None
    compute = readouts_compute.RiskCompute(
        passed=True, violations=(), sector_exposures=None, error=None
    )
    text = render_readout("risk", "risk_check", None, compute, expandable=False)
    assert text is not None
    assert "● ok" in text


# -- fallback model: the human-driven drives retry on it like the scheduler ------


_FALLBACK_MODEL = object()


@pytest.mark.criterion("REQ-FUND-049")
@pytest.mark.asyncio
async def test_approve_hands_the_fallback_model_to_apply_action(
    tui_env, monkeypatch
) -> None:
    """Validates fund.tui._mixins.decisions.DecisionsMixin._action_worker: a
    confirmed approve hands the fallback model to apply_action."""
    import fund.actions as actions_mod

    seen: dict[str, object] = {}

    def _apply(_decision, **kwargs):
        seen.update(kwargs)
        return SimpleNamespace(message="approve done")

    monkeypatch.setattr(actions_mod, "apply_action", _apply)

    app = _make_shell(tui_env, fallback_factory=lambda: _FALLBACK_MODEL)
    async with app.run_test(size=_SIZE) as pilot:
        view = await _open_decisions(app, pilot)
        view.select_run(tui_env.run_id)
        await pilot.pause()
        await _approve_candidate(app, pilot, view)
        await app.last_worker.wait()

    assert seen["fallback"] is _FALLBACK_MODEL


@pytest.mark.asyncio
async def test_run_hands_the_fallback_model_to_apply_action(
    tui_env, monkeypatch
) -> None:
    import fund.actions as actions_mod

    _seed_mandate(tui_env)
    seen: dict[str, object] = {}

    def _apply(_action, **kwargs):
        seen.update(kwargs)
        return SimpleNamespace(message="run done")

    monkeypatch.setattr(actions_mod, "apply_action", _apply)

    app = _make_shell(
        tui_env,
        portfolio_id=PORTFOLIO_ID,
        fallback_factory=lambda: _FALLBACK_MODEL,
    )
    async with app.run_test(size=_SIZE) as pilot:
        await pilot.pause()
        worker = app._run_worker(PORTFOLIO_ID, ASOF)
        await worker.wait()

    assert seen["fallback"] is _FALLBACK_MODEL


@pytest.mark.asyncio
async def test_stream_hands_the_fallback_model_to_stream_fund(
    tui_env, monkeypatch
) -> None:
    _seed_mandate(tui_env)
    seen: dict[str, object] = {}

    def fake_stream_fund(*_args, **kwargs):
        seen.update(kwargs)
        return
        yield  # a generator that ends without a step

    monkeypatch.setattr("fund.agents.graph.stream_fund", fake_stream_fund)

    app = _make_shell(
        tui_env,
        portfolio_id=PORTFOLIO_ID,
        fallback_factory=lambda: _FALLBACK_MODEL,
    )
    async with app.run_test(size=_SIZE) as pilot:
        app.query_one(ContentSwitcher).current = "view-deliberation"
        app._refresh()
        await pilot.pause()
        app.action_run_portfolio(asof=ASOF)
        await pilot.pause()
        await app.last_worker.wait()

    assert seen["fallback"] is _FALLBACK_MODEL
