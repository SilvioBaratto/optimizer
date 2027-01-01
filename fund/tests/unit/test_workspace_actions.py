"""Every panel shows its function's actions as buttons under its title bar.

A chip is a real ``Button`` that runs the very action its key runs, through the app's
own ``check_action`` and action method, so each confirm and the selected-candidate rule
apply unchanged. The first group pins the chips to the bindings tables, the second the
press path (the panel is activated first, nothing is bypassed), the third the disabled
state while the database gate is shut, the fourth where the chips sit and that every one
is reachable by mouse at the narrowest panel width, and the last the help overlay. The
shell runs under Textual's headless pilot over an empty SQLite database, or one holding
a paused gate.
"""

from __future__ import annotations

import dataclasses
import math
from collections.abc import Awaitable, Callable
from typing import Any

import pytest
from _fund_fakes import MEAN_RISK
from _workspace_helpers import open_view
from portopt_db.models import PaperOrder
from portopt_db.resilience import BreakerConfig, DbCircuitBreaker
from sqlalchemy.exc import DisconnectionError
from test_tui import tui_env  # noqa: F401  (used by ``gate_env``)
from test_tui_workspace import _make_shell, shell_env  # noqa: F401  (``empty_env``)
from textual.actions import parse
from textual.app import App, ComposeResult
from textual.binding import Binding, BindingType
from textual.pilot import Pilot
from textual.widgets import Button, Static

from fund import observe
from fund.audit import AgentRunRepository, HumanAuditLogRepository
from fund.tui._mixins.dbgate import DB_WRITE_ACTIONS
from fund.tui._views.shell import ShellView
from fund.tui.app import ConfirmScreen, HelpScreen, ScopePickScreen, ShellApp
from fund.tui.charts import ChartView
from fund.tui.screens import _HELP_TEXT
from fund.tui.views import VIEW_SPECS, build_views
from fund.tui.workspace import (
    FUNCTIONS,
    ActionChip,
    Arrangement,
    LayoutSpec,
    Panel,
    get_function,
)
from fund.tui.workspace.chips import ChipBar, ChipButton

_SIZE = (120, 40)
_HELP_SIZE = (80, 24)
_FOUR = (160, 40)
_SIDE_BY_SIDE = (100, 30)
_NARROWEST_PANEL = 50
_HELP_CONTENT_WIDTH = 76
_VIEW_KEYS = tuple(key for key, _title in VIEW_SPECS)
_WITH_CHIPS = tuple(function.key for function in FUNCTIONS if function.actions)

# Bindings every panel shares: they carry no chip because they are not an action of one
# function. ``help`` is bound twice (``?`` and ``F1``).
_GLOBAL_ACTIONS = frozenset({"app.focus_command_bar", "app.help", "app.quit"})

# App-level bindings are listed once on ``ShellApp``; this says which functions they act
# on, since the table itself does not. ``run_portfolio`` launches a run from Posture and
# streams one from Deliberation.
_APP_LEVEL_CHIPS: dict[str, tuple[str, ...]] = {
    "posture": ("new_portfolio", "profile_portfolio", "run_portfolio"),
    "deliberation": ("run_portfolio", "barge_in"),
    "decisions": ("decide_approve", "decide_reject", "decide_killswitch", "rearm"),
    "mandate": ("save_mandate", "override_guardrail"),
    "audit": (
        "audit_cycle_actor",
        "audit_toggle_overrides",
        "audit_toggle_scope",
        "export_audit",
    ),
}

# View bindings that are not actions of the function: Escape on the Daily brief only
# hands the keyboard to the menu bar, which the mouse reaches directly.
_KEYBOARD_ONLY = frozenset({"focus_navigation"})

_KEY_HINTS = {
    "left": "←",
    "right": "→",
    "enter": "↵",
    "backspace": "⌫",
    "plus": "+",
    "minus": "-",
}

# RISK, PORT, LIST, CORR, VIEWS, OPT and FRONT grey these chips by what the screen
# holds, whatever the database does.
_CONTENT_CHIPS = frozenset(
    {
        "next_source",
        "leave_out",
        "put_back",
        "choose_list",
        "rename_list",
        "delete_list",
        "add_name",
        "add_linked",
        "remove_name",
        "open_group",
        "close_group",
        "add_view",
        "remove_view",
        "next_method",
        "next_start",
        "add_row",
        "edit_row",
        "remove_row",
        "restore_rows",
        "previous_point",
        "next_point",
        "choose_measure",
        "change_limits",
        "toggle_without_limits",
        "toggle_held_out",
        "toggle_by_estimate",
        "open_on_risk",
    }
)


@pytest.fixture
def empty_env(request):
    """The empty isolated SQLite and in-memory LangGraph handles of the shell tests."""
    return request.getfixturevalue("shell_env")


@pytest.fixture
def gate_env(request):
    """The seeded database with one paused rebalance gate."""
    return request.getfixturevalue("tui_env")


def _normalised(action: str, *, from_app: bool) -> str:
    """Spell an action the way a chip does: ``app.`` marks the app's own actions."""
    if action.startswith("app.") or not from_app:
        return action
    return f"app.{action}"


def _app_bindings() -> list[Binding]:
    return list(Binding.make_bindings(ShellApp.BINDINGS))


def _view_bindings(key: str) -> list[Binding]:
    views = {view.view_key: view for view in build_views()}
    view_class = type(views[key])
    lineage = view_class.__mro__[: view_class.__mro__.index(ShellView)]
    # A frame two views share declares the keys of both.
    own = [binding for each in lineage for binding in each.__dict__.get("BINDINGS", [])]
    return [
        binding
        for binding in Binding.make_bindings(own)
        if binding.show and binding.action not in _KEYBOARD_ONLY
    ]


def _chip_button(app: ShellApp, key: str, action: str) -> ChipButton:
    panel = app.query_one(f"#panel-{key}", Panel)
    return next(
        button for button in panel.query(ChipButton) if button.chip.action == action
    )


def _label(chip: ActionChip) -> str:
    return f"{chip.label}  {chip.key_hint}"


def _show(app: ShellApp, keys: tuple[str, ...]) -> None:
    arrangement = {
        1: Arrangement.ONE,
        2: Arrangement.SIDE_BY_SIDE,
        4: Arrangement.FOUR,
    }[len(keys)]
    app.workspace.apply(
        LayoutSpec("test", arrangement, keys, (True,) * len(keys), None)
    )


# --- the registry ---------------------------------------------------------------


def test_an_action_chip_is_immutable_and_a_function_defaults_to_none() -> None:
    chip = ActionChip("Approve", "app.decide_approve", "a")

    with pytest.raises(dataclasses.FrozenInstanceError):
        chip.label = "Other"  # type: ignore[misc]
    assert (chip.label, chip.action, chip.key_hint) == (
        "Approve",
        "app.decide_approve",
        "a",
    )
    assert get_function("performance").actions == ()


def test_chip_actions_match_the_bindings_table() -> None:
    app_actions = {_normalised(row.action, from_app=True) for row in _app_bindings()}
    assigned = {f"app.{name}" for names in _APP_LEVEL_CHIPS.values() for name in names}
    # Every app-level binding is either global or placed on a function.
    assert app_actions - _GLOBAL_ACTIONS == assigned

    for function in FUNCTIONS:
        view_actions = {
            _normalised(row.action, from_app=False)
            for row in _view_bindings(function.key)
        }
        app_level = {f"app.{name}" for name in _APP_LEVEL_CHIPS.get(function.key, ())}
        chips = [chip.action for chip in function.actions]
        assert len(chips) == len(set(chips)), function.key
        assert set(chips) == app_level | view_actions, function.key


def test_chip_key_hints_are_the_keys_of_the_bindings() -> None:
    keys = {_normalised(row.action, from_app=True): row.key for row in _app_bindings()}
    for function in FUNCTIONS:
        for row in _view_bindings(function.key):
            keys[_normalised(row.action, from_app=False)] = row.key

    for function in FUNCTIONS:
        for chip in function.actions:
            key = keys[chip.action]
            assert chip.key_hint == _KEY_HINTS.get(key, key), chip


def test_chip_labels_are_distinct_within_a_function() -> None:
    for function in FUNCTIONS:
        labels = [chip.label for chip in function.actions]
        assert len(labels) == len(set(labels)), function.key


# --- pressing a chip ------------------------------------------------------------


@pytest.mark.asyncio
async def test_clicking_a_chip_activates_its_panel_first(
    empty_env, monkeypatch
) -> None:
    app = _make_shell(empty_env)
    seen: list[str | None] = []
    async with app.run_test(size=_SIZE) as pilot:
        await pilot.pause()
        _show(app, ("decisions", "audit"))
        app.workspace.activate("decisions")
        await pilot.pause()
        await pilot.pause()
        monkeypatch.setattr(
            app,
            "action_audit_cycle_actor",
            lambda: seen.append(app.workspace.active_key),
        )

        await pilot.click(_chip_button(app, "audit", "app.audit_cycle_actor"))
        await pilot.pause()

        assert seen == ["audit"]
        assert app.workspace.active_key == "audit"


@pytest.mark.asyncio
async def test_a_chip_dialog_gives_the_keyboard_back_to_its_own_panel(
    empty_env,
) -> None:
    app = _make_shell(empty_env)
    async with app.run_test(size=_SIZE) as pilot:
        await pilot.pause()
        _show(app, ("decisions", "audit"))
        await pilot.pause()
        await pilot.pause()
        app.workspace.activate("audit")
        app.workspace.view("audit").focus_primary()
        await pilot.pause()

        await pilot.click(_chip_button(app, "decisions", "app.rearm"))
        await pilot.pause()
        assert isinstance(app.screen, ScopePickScreen)
        await pilot.press("escape")
        await pilot.pause()
        await pilot.pause()

        panel = app.query_one("#panel-decisions", Panel)
        assert app.workspace.active_key == "decisions"
        assert app.focused is not None
        assert panel in app.focused.ancestors_with_self


@pytest.mark.asyncio
async def test_a_chip_acts_on_its_own_panel_and_leaves_the_active_one_alone(
    empty_env,
) -> None:
    app = _make_shell(empty_env)
    async with app.run_test(size=_SIZE) as pilot:
        await pilot.pause()
        _show(app, ("decisions", "audit"))
        app.workspace.activate("decisions")
        await pilot.pause()
        await pilot.pause()
        audit = app.workspace.view("audit")

        await pilot.click(_chip_button(app, "audit", "app.audit_toggle_overrides"))
        await pilot.pause()

        assert audit.filter_overrides is True
        assert len(app.screen_stack) == 1
        assert app.last_worker is None


@pytest.mark.asyncio
async def test_a_chip_of_a_hidden_panel_never_acts_on_another_panel(gate_env) -> None:
    app = _make_shell(gate_env)
    async with app.run_test(size=_SIZE) as pilot:
        await open_view(app, "audit", pilot)
        decisions = app.workspace.view("decisions")
        decisions.select_run(gate_env.run_id)
        await pilot.pause()
        assert decisions.select_candidate(MEAN_RISK)
        hidden = app.query_one("#panel-decisions", Panel)
        assert not hidden.display
        chip = get_function("decisions").actions[0]

        hidden.post_message(Panel.ChipPressed(hidden, chip))
        await pilot.pause()
        await pilot.pause()

        assert app.workspace.active_key == "audit"
        assert not isinstance(app.screen, ConfirmScreen)
        assert app.last_worker is None
        assert app.last_status == ""


@pytest.mark.asyncio
async def test_a_view_scoped_chip_runs_in_its_own_view(empty_env) -> None:
    app = _make_shell(empty_env)
    async with app.run_test(size=_SIZE) as pilot:
        mandate = await open_view(app, "mandate", pilot)
        mandate._directives = ["first", "second"]
        mandate._refill_directives()
        await pilot.pause()
        mandate.query_one("#mandate-directives").index = 0

        await pilot.click(_chip_button(app, "mandate", "remove_directive"))
        await pilot.pause()

        assert mandate._directives == ["second"]


async def _outcome(env, function: str, trigger) -> tuple[Any, ...]:
    """Open ``function``, run ``trigger`` and describe what the shell shows after."""
    app = _make_shell(env)
    async with app.run_test(size=_SIZE) as pilot:
        view = await open_view(app, function, pilot)
        await trigger(app, pilot)
        await pilot.pause()
        await pilot.pause()
        audit = app.workspace.view("audit")
        return (
            type(app.screen).__name__,
            app.last_status,
            app.workspace.active_key,
            (audit.filter_kind, audit.filter_overrides, audit.filter_portfolio),
            getattr(view, "following", None),
            len(getattr(view, "_directives", ())),
        )


def _press(key: str) -> Callable[[ShellApp, Pilot], Awaitable[None]]:
    async def press(app: ShellApp, pilot: Pilot) -> None:
        await pilot.press(key)

    return press


def _click(function: str, action: str) -> Callable[[ShellApp, Pilot], Awaitable[None]]:
    async def click(app: ShellApp, pilot: Pilot) -> None:
        await pilot.click(_chip_button(app, function, action))

    return click


@pytest.mark.asyncio
async def test_approve_chip_without_a_selected_gate_shows_the_same_status_as_the_key(
    empty_env,
) -> None:
    from_key = await _outcome(empty_env, "decisions", _press("a"))
    from_chip = await _outcome(
        empty_env, "decisions", _click("decisions", "app.decide_approve")
    )

    assert from_chip == from_key
    assert from_chip[1] == "select a paused run first"


@pytest.mark.asyncio
async def test_approve_chip_without_a_selected_candidate_is_refused_like_the_key(
    gate_env,
) -> None:
    async def refused(trigger):
        app = _make_shell(gate_env)
        async with app.run_test(size=_SIZE) as pilot:
            view = await open_view(app, "decisions", pilot)
            view.select_run(gate_env.run_id)
            await pilot.pause()
            await trigger(app, pilot)
            await pilot.pause()
            return (app.last_status, type(app.screen).__name__, app.last_worker)

    from_key = await refused(_press("a"))
    from_chip = await refused(_click("decisions", "app.decide_approve"))

    assert from_chip == from_key
    assert "select a feasible candidate" in from_chip[0]
    assert from_chip[2] is None


@pytest.mark.asyncio
async def test_approve_chip_opens_the_confirm_for_the_selected_candidate_only(
    gate_env,
) -> None:
    chosen = "min_risk"
    with gate_env.get_session() as session:
        candidate = observe.candidate_set(session, gate_env.run_id).candidate(chosen)
    app = _make_shell(gate_env)
    async with app.run_test(size=_SIZE) as pilot:
        view = await open_view(app, "decisions", pilot)
        view.select_run(gate_env.run_id)
        await pilot.pause()
        assert view.select_candidate(chosen)

        await pilot.click(_chip_button(app, "decisions", "app.decide_approve"))
        await pilot.pause()

        assert isinstance(app.screen, ConfirmScreen)
        prompt = app.screen._prompt
        assert f"{chosen} · {candidate.label}" in prompt
        for ticker, weight in candidate.weights.items():
            assert f"{ticker}: {weight:.4f}" in prompt
        assert MEAN_RISK not in prompt
        assert app.last_worker is None

        await pilot.press("escape")
        await pilot.pause()

        assert "cancelled" in app.last_status
        assert app.last_worker is None
        assert app.workspace.active_key == "decisions"
    with gate_env.get_session() as session:
        assert AgentRunRepository(session).get_run(gate_env.run_id).status == "paused"
        assert session.query(PaperOrder).count() == 0
        assert HumanAuditLogRepository(session).list_recent() == []


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("action", "cancelled"),
    [
        ("app.decide_killswitch", "killswitch cancelled"),
        ("app.rearm", "re-arm cancelled"),
    ],
)
async def test_killswitch_and_rearm_chips_open_their_picker_and_cancel_changes_nothing(
    gate_env, action, cancelled
) -> None:
    app = _make_shell(gate_env)
    async with app.run_test(size=_SIZE) as pilot:
        view = await open_view(app, "decisions", pilot)
        view.select_run(gate_env.run_id)
        await pilot.pause()

        await pilot.click(_chip_button(app, "decisions", action))
        await pilot.pause()

        assert isinstance(app.screen, ScopePickScreen)
        await pilot.press("escape")
        await pilot.pause()

        assert app.last_status == cancelled
        assert app.last_worker is None
    with gate_env.get_session() as session:
        assert AgentRunRepository(session).get_run(gate_env.run_id).status == "paused"
        assert HumanAuditLogRepository(session).list_recent() == []


# Chips whose outcome needs no database write to show: a status hint, a dialog that
# opens, a filter that flips or a view that opens.
_KEY_AND_CHIP: tuple[tuple[str, str, str], ...] = (
    ("audit", "app.audit_cycle_actor", "t"),
    ("audit", "app.audit_toggle_overrides", "f"),
    ("audit", "app.audit_toggle_scope", "g"),
    ("posture", "app.open_brief", "d"),
    ("posture", "app.new_portfolio", "n"),
    ("posture", "app.profile_portfolio", "p"),
    ("posture", "app.run_portfolio", "u"),
    ("decisions", "app.decide_approve", "a"),
    ("decisions", "app.decide_reject", "r"),
    ("decisions", "app.decide_killswitch", "k"),
    ("decisions", "app.rearm", "K"),
    ("decisions", "app.edit_decision", "e"),
    ("decisions", "app.steer_decision", "s"),
    ("mandate", "app.save_mandate", "ctrl+s"),
    ("mandate", "app.override_guardrail", "o"),
    ("mandate", "remove_directive", "x"),
    ("deliberation", "app.barge_in", "b"),
    ("deliberation", "app.expand_readout", "x"),
    ("deliberation", "follow_live", "f"),
    ("data", "app.data_launch", "l"),
    ("data", "app.data_add_instrument", "d"),
    ("stack", "app.stack_status", "i"),
)


@pytest.mark.asyncio
@pytest.mark.parametrize(("function", "action", "key"), _KEY_AND_CHIP)
async def test_a_key_and_its_chip_give_the_same_outcome(
    empty_env, function, action, key
) -> None:
    assert action in {chip.action for chip in get_function(function).actions}

    from_key = await _outcome(empty_env, function, _press(key))
    from_chip = await _outcome(empty_env, function, _click(function, action))

    assert from_chip == from_key


# --- the database gate ----------------------------------------------------------


class _Clock:
    def __init__(self) -> None:
        self.now = 100.0

    def __call__(self) -> float:
        return self.now


def _open_breaker() -> tuple[DbCircuitBreaker, _Clock]:
    clock = _Clock()
    breaker = DbCircuitBreaker(
        BreakerConfig(failure_threshold=2, reset_timeout_s=30.0), clock=clock
    )
    return breaker, clock


def _trip(breaker: DbCircuitBreaker) -> None:
    for _ in range(2):
        breaker.record_failure(DisconnectionError("server closed the connection"))


@pytest.mark.asyncio
async def test_chips_are_disabled_while_the_database_gate_is_open(empty_env) -> None:
    breaker, clock = _open_breaker()
    app = _make_shell(empty_env)
    app.watch_db_breaker(breaker)
    async with app.run_test(size=_SIZE) as pilot:
        await pilot.pause()
        _trip(breaker)

        app._sync_db_gate()
        await pilot.pause()

        buttons = [
            button
            for button in app.query(ChipButton)
            if button.chip.action not in _CONTENT_CHIPS
        ]
        assert any(button.disabled for button in buttons)
        for button in buttons:
            name = parse(button.chip.action)[1]
            assert button.disabled is (name in DB_WRITE_ACTIONS), button.chip
            assert str(button.label) == _label(button.chip)
            if button.disabled:
                assert "database unavailable" in str(button.tooltip)
                assert "write actions are disabled" in str(button.tooltip)
            else:
                assert button.tooltip is None
        enabled = {button.chip.action for button in buttons if not button.disabled}
        assert {"app.export_audit", "app.open_brief"} <= enabled

        clock.now += 30.0
        breaker.record_success(breaker.before_call())
        app._sync_db_gate()
        await pilot.pause()

        assert not any(button.disabled for button in buttons)
        assert all(button.tooltip is None for button in buttons)


@pytest.mark.asyncio
async def test_a_disabled_chip_does_not_run_its_action(gate_env, monkeypatch) -> None:
    import fund.actions as actions_module

    sent: list[str] = []
    monkeypatch.setattr(
        actions_module, "apply_action", lambda action, **_kw: sent.append(action)
    )
    breaker, _clock = _open_breaker()
    app = _make_shell(gate_env)
    app.watch_db_breaker(breaker)
    async with app.run_test(size=_SIZE) as pilot:
        view = await open_view(app, "decisions", pilot)
        view.select_run(gate_env.run_id)
        await pilot.pause()
        assert view.select_candidate(MEAN_RISK)
        _trip(breaker)
        app._sync_db_gate()
        await pilot.pause()
        button = _chip_button(app, "decisions", "app.decide_approve")
        assert button.disabled

        await pilot.click(button)
        await pilot.pause()
        ran = await app.run_action("app.decide_approve")
        await pilot.pause()

        assert ran is False
        assert not isinstance(app.screen, ConfirmScreen)
        assert app.last_worker is None
        assert sent == []


# --- where the chips are and who can reach them ---------------------------------


@pytest.mark.asyncio
async def test_a_function_without_chips_shows_no_chip_row(empty_env) -> None:
    assert get_function("performance").actions == ()
    app = _make_shell(empty_env)
    async with app.run_test(size=_SIZE) as pilot:
        view = await open_view(app, "performance", pilot)
        panel = app.query_one("#panel-performance", Panel)
        titlebar = panel.query_one("#panel-titlebar")

        assert not panel.query(ChipBar)
        assert view.region.y == titlebar.region.bottom


@pytest.mark.asyncio
async def test_the_chip_row_sits_directly_under_the_title_bar(empty_env) -> None:
    app = _make_shell(empty_env)
    async with app.run_test(size=_SIZE) as pilot:
        view = await open_view(app, "decisions", pilot)
        panel = app.query_one("#panel-decisions", Panel)
        bar = panel.query_one(ChipBar)
        titlebar = panel.query_one("#panel-titlebar")
        buttons = list(bar.query(ChipButton))

        assert bar.region.y == titlebar.region.bottom
        assert view.region.y == bar.region.bottom
        assert [button.chip for button in buttons] == list(
            get_function("decisions").actions
        )
        assert str(buttons[0].label) == "Approve  a"


@pytest.mark.asyncio
async def test_chips_never_take_keyboard_focus(empty_env) -> None:
    app = _make_shell(empty_env)
    async with app.run_test(size=_SIZE) as pilot:
        await open_view(app, "decisions", pilot)
        assert not any(button.can_focus for button in app.query(ChipButton))
        for _ in range(25):
            await pilot.press("tab")
            assert not isinstance(app.focused, ChipButton)


def _assert_reachable(app: ShellApp, key: str) -> None:
    """Every chip of ``key`` is inside its panel and is what a click there would hit."""
    panel = app.query_one(f"#panel-{key}", Panel)
    assert panel.display, key
    buttons = list(panel.query(ChipButton))
    assert [button.chip for button in buttons] == list(get_function(key).actions), key
    seen: list[Any] = []
    for button in buttons:
        region = button.region
        assert button.display, (key, button.chip)
        assert region.width > 0 and region.height == 1, (key, button.chip)
        assert panel.region.contains_region(region), (key, button.chip)
        assert all(not region.overlaps(other) for other in seen), (key, button.chip)
        seen.append(region)
        hit, _ = app.screen.get_widget_at(region.x + region.width // 2, region.y)
        assert hit is button, (key, button.chip, hit)


@pytest.mark.asyncio
@pytest.mark.parametrize("key", _VIEW_KEYS)
async def test_every_chip_is_reachable_with_one_panel_at_80_by_24(
    empty_env, key
) -> None:
    app = _make_shell(empty_env)
    async with app.run_test(size=_HELP_SIZE) as pilot:
        await open_view(app, key, pilot)
        await pilot.pause()
        if get_function(key).actions:
            _assert_reachable(app, key)
        else:
            assert not app.query_one(f"#panel-{key}", Panel).query(ChipBar)


_FOUR_PANELS = (
    ("posture", "deliberation", "decisions", "mandate"),
    ("audit", "performance", "ask", "brief"),
    ("data", "stack", "posture", "decisions"),
)


@pytest.mark.asyncio
@pytest.mark.parametrize("keys", _FOUR_PANELS)
async def test_every_chip_is_reachable_with_four_panels_at_160_by_40(
    empty_env, keys
) -> None:
    app = _make_shell(empty_env)
    async with app.run_test(size=_FOUR) as pilot:
        await pilot.pause()
        _show(app, keys)
        await pilot.pause()
        await pilot.pause()

        assert app.workspace.visible_keys() == keys
        for key in keys:
            if get_function(key).actions:
                _assert_reachable(app, key)


_PAIRS = (
    ("posture", "deliberation"),
    ("decisions", "mandate"),
    ("audit", "performance"),
    ("ask", "brief"),
    ("data", "stack"),
)


@pytest.mark.asyncio
@pytest.mark.parametrize("keys", _PAIRS)
async def test_every_chip_is_reachable_side_by_side_at_100_columns(
    empty_env, keys
) -> None:
    app = _make_shell(empty_env)
    async with app.run_test(size=_SIDE_BY_SIDE) as pilot:
        await pilot.pause()
        _show(app, keys)
        await pilot.pause()
        await pilot.pause()

        assert app.workspace.visible_keys() == keys
        for key in keys:
            panel = app.query_one(f"#panel-{key}", Panel)
            assert panel.region.width <= _NARROWEST_PANEL
            if get_function(key).actions:
                _assert_reachable(app, key)


class _BarApp(App[None]):
    """Hosts one chip bar, so its wrapping can be read at any width."""

    def __init__(self, chips: tuple[ActionChip, ...]) -> None:
        super().__init__()
        self._chips = chips

    def compose(self) -> ComposeResult:
        yield ChipBar(self._chips)


@pytest.mark.asyncio
@pytest.mark.parametrize("width", [80, 50, 40, 30])
@pytest.mark.parametrize("key", _WITH_CHIPS)
async def test_the_chip_bar_wraps_so_that_every_chip_stays_visible(key, width) -> None:
    chips = get_function(key).actions
    app = _BarApp(chips)
    async with app.run_test(size=(width, 14)) as pilot:
        await pilot.pause()
        await pilot.pause()
        bar = app.query_one(ChipBar)
        buttons = list(bar.query(ChipButton))

        assert [button.chip for button in buttons] == list(chips)
        cell = max(len(_label(chip)) for chip in chips) + 2
        columns = max(1, (width + 1) // (cell + 1))
        assert bar.region.width == width
        assert bar.region.height == math.ceil(len(chips) / columns)
        seen: list[Any] = []
        for button in buttons:
            region = button.region
            assert bar.region.contains_region(region), button.chip
            assert region.height == 1
            assert all(not region.overlaps(other) for other in seen)
            seen.append(region)
            hit, _ = app.screen.get_widget_at(region.x + region.width // 2, region.y)
            assert hit is button


@pytest.mark.asyncio
async def test_a_chip_bar_keeps_one_row_and_whole_labels_when_it_has_room() -> None:
    chips = get_function("decisions").actions
    app = _BarApp(chips)
    async with app.run_test(size=(120, 6)) as pilot:
        await pilot.pause()
        await pilot.pause()
        bar = app.query_one(ChipBar)

        assert bar.region.height == 1
        for button in bar.query(ChipButton):
            assert button.region.width >= len(_label(button.chip)) + 2


# --- the help overlay -----------------------------------------------------------


@pytest.mark.asyncio
async def test_help_overlay_mentions_the_mouse_and_the_command_bar(empty_env) -> None:
    app = _make_shell(empty_env)
    async with app.run_test(size=_HELP_SIZE) as pilot:
        await pilot.pause()
        await pilot.press("question_mark")
        await pilot.pause()
        assert isinstance(app.screen, HelpScreen)
        body = str(app.screen.query_one("#help-body", Static).render())
        dialog = app.screen.query_one(".help-dialog")
        close = app.screen.query_one("#help-close", Button)

        assert "mouse" in body.lower()
        assert "command bar" in body
        assert "menu bar" in body
        assert "button" in body
        # Nothing is cut off: the whole overlay, Close button included, is on screen.
        assert dialog.region.y >= 0 and dialog.region.bottom <= _HELP_SIZE[1]
        assert dialog.region.x >= 0 and dialog.region.right <= _HELP_SIZE[0]
        assert dialog.virtual_size.height <= dialog.size.height
        assert dialog.region.contains_region(close.region)


def test_every_line_of_the_help_fits_the_dialog_without_wrapping() -> None:
    assert max(len(line) for line in _HELP_TEXT.splitlines()) <= _HELP_CONTENT_WIDTH


def test_the_help_lists_the_mouse_and_key_controls_of_the_charts() -> None:
    """The overlay names the pointer and key controls ``ChartView`` answers to.

    The words are pinned together with the bindings they describe, so renaming a chart
    key without the help, or the reverse, fails here instead of misleading a user.
    """
    for words in (
        "CHARTS wheel zooms at the pointer, drag pans, click pins the crosshair",
        "←/→ move it, +/- zoom, 0 resets; range buttons, GP style buttons",
        "the NAV chart takes the CHARTS keys",
    ):
        assert words in _HELP_TEXT

    keys = {key for binding in ChartView.BINDINGS for key in _binding_keys(binding)}
    assert {"left", "right", "plus", "minus", "0"} <= keys


def _binding_keys(binding: BindingType) -> list[str]:
    assert isinstance(binding, Binding)
    return binding.key.split(",")
