"""``fund.tui.workspace``: the panel and the grid host that replace ``ContentSwitcher``.

The workspace composes every view once and only shows or hides it, so a view keeps its
state and its ``view-<key>`` id however the panels are rearranged. The host app here
uses stub views so no database, session or poll loop is involved.
"""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any

import pytest
from textual.app import App, ComposeResult
from textual.pilot import Pilot
from textual.widgets import Button, Input

from fund.tui._views.sec import SecView
from fund.tui._views.shell import ShellView
from fund.tui.workspace import (
    LEGACY_KEYS,
    SLOT_COUNT,
    Arrangement,
    LayoutSpec,
    Panel,
    TickerAware,
    Workspace,
)
from fund.tui.workspace.layout import TICKER_CHARS

_SIZE = (200, 50)
_KEYS = ("posture", "deliberation", "decisions", "mandate")


class _StubView(ShellView):
    """A view with one focusable control, enough to drive focus-follows-active."""

    def compose(self) -> ComposeResult:
        yield Input(id=f"input-{self.view_key}")


class _ButtonView(ShellView):
    """A view with one button, to prove a press inside a view still reaches the app."""

    def compose(self) -> ComposeResult:
        yield Button("go", id=f"go-{self.view_key}")


class _TickerStub(ShellView):
    """A view that records every ticker the workspace hands it."""

    def __init__(self, view_key: str, view_title: str, **kwargs: Any) -> None:
        super().__init__(view_key, view_title, **kwargs)
        self.tickers: list[str | None] = []

    def set_ticker(self, symbol: str | None) -> None:
        self.tickers.append(symbol)


class _Host(App[None]):
    view_class: type[ShellView] = _StubView

    def __init__(self, keys: Iterable[str] = _KEYS, initial: str | None = None) -> None:
        super().__init__()
        self._keys = tuple(keys)
        self._initial = initial or self._keys[0]
        self.changes = 0
        self.activations: list[str] = []
        self.pressed: list[str | None] = []

    def compose(self) -> ComposeResult:
        views = [
            self.view_class(key, key.title(), id=f"view-{key}", classes="stub")
            for key in self._keys
        ]
        yield Workspace(views, initial=self._initial, id="content")

    def on_button_pressed(self, event: Button.Pressed) -> None:
        self.pressed.append(event.button.id)

    def on_workspace_changed(self, _message: Workspace.Changed) -> None:
        self.changes += 1

    def on_panel_activated(self, message: Panel.Activated) -> None:
        self.activations.append(message.panel.key)

    @property
    def workspace(self) -> Workspace:
        return self.query_one("#content", Workspace)


def _is_hidden(workspace: Workspace, key: str) -> bool:
    return workspace.query_one(f"#panel-{key}", Panel).display is False


def _fit(workspace: Workspace, arrangement: Arrangement) -> Arrangement:
    return workspace.set_arrangement(arrangement, width=_SIZE[0], height=_SIZE[1])


@pytest.mark.asyncio
async def test_show_makes_one_panel_visible_and_hides_the_rest() -> None:
    app = _Host(keys=("a", "b", "c"))
    async with app.run_test(size=_SIZE) as pilot:
        workspace = app.workspace
        workspace.show("b")
        await pilot.pause()

        assert workspace.visible_keys() == ("b",)
        assert _is_hidden(workspace, "a")
        assert _is_hidden(workspace, "c")
        assert workspace.view("b").display is True
        assert workspace.query_one("#panel-b", Panel).view is workspace.view("b")
        assert workspace.view("b").id == "view-b"


@pytest.mark.asyncio
async def test_four_arrangement_places_slots_in_a_two_by_two_grid() -> None:
    app = _Host(keys=LEGACY_KEYS, initial="posture")
    async with app.run_test(size=_SIZE) as pilot:
        workspace = app.workspace
        effective = _fit(workspace, Arrangement.FOUR)
        # Keys that were not filled in are shown out of registry order, so the slot
        # order, not the order the panels were composed in, decides the geometry.
        workspace.show("brief", slot=1)
        workspace.show("ask", slot=2)
        workspace.show("audit", slot=3)
        await pilot.pause()

        assert effective is Arrangement.FOUR
        assert workspace.visible_keys() == ("posture", "brief", "ask", "audit")
        top_left, top_right, bottom_left, bottom_right = (
            workspace.query_one(f"#panel-{key}", Panel).region
            for key in workspace.visible_keys()
        )
        assert top_left.x < top_right.x
        assert top_left.y == top_right.y
        assert bottom_left.x == top_left.x
        assert bottom_left.y > top_left.y
        assert bottom_right.x == top_right.x
        assert bottom_right.y == bottom_left.y
        assert all(
            region.width > 0 and region.height > 0
            for region in (top_left, top_right, bottom_left, bottom_right)
        )


@pytest.mark.asyncio
async def test_side_by_side_and_stacked_split_the_area() -> None:
    app = _Host()
    async with app.run_test(size=_SIZE) as pilot:
        workspace = app.workspace
        _fit(workspace, Arrangement.SIDE_BY_SIDE)
        await pilot.pause()
        left, right = (
            workspace.query_one(f"#panel-{key}", Panel).region
            for key in workspace.visible_keys()
        )
        assert left.x < right.x
        assert left.y == right.y

        _fit(workspace, Arrangement.STACKED)
        await pilot.pause()
        top, bottom = (
            workspace.query_one(f"#panel-{key}", Panel).region
            for key in workspace.visible_keys()
        )
        assert top.y < bottom.y
        assert top.x == bottom.x


@pytest.mark.asyncio
async def test_hidden_panels_keep_their_view_state() -> None:
    app = _Host(keys=("a", "b"))
    async with app.run_test(size=_SIZE) as pilot:
        workspace = app.workspace
        original = workspace.view("a")
        original.remembered = "typed text"  # type: ignore[attr-defined]

        workspace.show("b")
        await pilot.pause()
        workspace.show("a")
        await pilot.pause()

        assert workspace.view("a") is original
        assert original.remembered == "typed text"  # type: ignore[attr-defined]
        assert original.id == "view-a"
        assert original.is_attached


@pytest.mark.asyncio
async def test_closing_the_last_visible_panel_is_refused() -> None:
    app = _Host(keys=("a", "b"))
    async with app.run_test(size=_SIZE) as pilot:
        workspace = app.workspace
        await pilot.pause()

        assert workspace.hide("a") is False
        assert workspace.visible_keys() == ("a",)
        assert workspace.hide("b") is False


@pytest.mark.asyncio
async def test_hide_removes_a_panel_when_another_remains() -> None:
    app = _Host()
    async with app.run_test(size=_SIZE) as pilot:
        workspace = app.workspace
        _fit(workspace, Arrangement.SIDE_BY_SIDE)
        await pilot.pause()
        before = workspace.visible_keys()
        assert len(before) == 2

        assert workspace.hide(before[1]) is True
        await pilot.pause()

        assert workspace.visible_keys() == (before[0],)
        assert _is_hidden(workspace, before[1])


@pytest.mark.asyncio
async def test_active_key_follows_focus_and_click() -> None:
    app = _Host()
    async with app.run_test(size=_SIZE) as pilot:
        workspace = app.workspace
        _fit(workspace, Arrangement.SIDE_BY_SIDE)
        await pilot.pause()
        assert workspace.visible_keys() == ("posture", "deliberation")
        assert workspace.active_key == "posture"

        app.query_one("#input-deliberation", Input).focus()
        await pilot.pause()
        assert workspace.active_key == "deliberation"

        app.query_one("#input-posture", Input).focus()
        await pilot.pause()
        assert workspace.active_key == "posture"

        await pilot.click("#panel-deliberation #panel-title")
        await pilot.pause()
        assert workspace.active_key == "deliberation"
        assert app.activations[-1] == "deliberation"


@pytest.mark.asyncio
async def test_title_bar_buttons_never_take_focus() -> None:
    app = _Host()
    async with app.run_test(size=_SIZE) as pilot:
        workspace = app.workspace
        await pilot.pause()
        app.query_one("#input-posture", Input).focus()
        await pilot.pause()

        buttons = list(workspace.query("#panel-titlebar Button"))
        assert {button.id for button in buttons} == {"panel-link", "panel-close"}
        assert all(button.can_focus is False for button in buttons)

        await pilot.click("#panel-posture #panel-link")
        await pilot.pause()
        assert app.focused is app.query_one("#input-posture", Input)


@pytest.mark.asyncio
async def test_show_of_a_visible_function_activates_its_panel() -> None:
    app = _Host()
    async with app.run_test(size=_SIZE) as pilot:
        workspace = app.workspace
        _fit(workspace, Arrangement.SIDE_BY_SIDE)
        workspace.show("deliberation", slot=1)
        await pilot.pause()
        workspace.activate("posture")
        changes_before = app.changes

        panel = workspace.show("deliberation")
        await pilot.pause()

        assert panel is workspace.query_one("#panel-deliberation", Panel)
        assert workspace.visible_keys() == ("posture", "deliberation")
        assert workspace.active_key == "deliberation"
        assert app.changes == changes_before


@pytest.mark.asyncio
async def test_show_takes_the_active_slot_and_hides_the_previous_panel() -> None:
    app = _Host()
    async with app.run_test(size=_SIZE) as pilot:
        workspace = app.workspace
        _fit(workspace, Arrangement.SIDE_BY_SIDE)
        await pilot.pause()
        first, second = workspace.visible_keys()
        workspace.activate(second)

        workspace.show("mandate")
        await pilot.pause()

        assert workspace.visible_keys() == (first, "mandate")
        assert _is_hidden(workspace, second)
        assert workspace.active_key == "mandate"


@pytest.mark.asyncio
async def test_show_of_a_remembered_hidden_function_swaps_slots() -> None:
    app = _Host(keys=LEGACY_KEYS, initial="posture")
    async with app.run_test(size=_SIZE) as pilot:
        workspace = app.workspace
        _fit(workspace, Arrangement.FOUR)
        await pilot.pause()
        four = workspace.visible_keys()
        _fit(workspace, Arrangement.ONE)
        await pilot.pause()

        workspace.show(four[2])
        _fit(workspace, Arrangement.FOUR)
        await pilot.pause()

        assert workspace.visible_keys() == (four[2], four[1], four[0], four[3])


@pytest.mark.asyncio
async def test_show_and_activate_reject_unknown_and_hidden_keys() -> None:
    app = _Host(keys=("a", "b"))
    async with app.run_test(size=_SIZE) as pilot:
        workspace = app.workspace
        await pilot.pause()

        with pytest.raises(ValueError, match="nope"):
            workspace.show("nope")
        with pytest.raises(ValueError, match="nope"):
            workspace.view("nope")
        with pytest.raises(ValueError, match="nope"):
            workspace.activate("nope")
        with pytest.raises(ValueError, match="'b'"):
            workspace.activate("b")
        with pytest.raises(ValueError, match="slot"):
            workspace.show("b", slot=1)


@pytest.mark.asyncio
async def test_widening_fills_missing_slots_with_unused_legacy_keys() -> None:
    app = _Host(keys=LEGACY_KEYS, initial="ask")
    async with app.run_test(size=_SIZE) as pilot:
        workspace = app.workspace
        _fit(workspace, Arrangement.FOUR)
        await pilot.pause()

        assert workspace.visible_keys() == (
            "ask",
            "posture",
            "deliberation",
            "decisions",
        )


@pytest.mark.asyncio
async def test_narrowing_keeps_the_hidden_slots_for_widening() -> None:
    app = _Host(keys=LEGACY_KEYS, initial="posture")
    async with app.run_test(size=_SIZE) as pilot:
        workspace = app.workspace
        _fit(workspace, Arrangement.FOUR)
        workspace.show("audit", slot=3)
        await pilot.pause()
        full = workspace.visible_keys()

        effective = workspace.set_arrangement(Arrangement.FOUR, width=100, height=30)
        await pilot.pause()
        assert effective in (Arrangement.SIDE_BY_SIDE, Arrangement.STACKED)
        assert workspace.visible_keys() == full[: SLOT_COUNT[effective]]
        assert workspace.snapshot().arrangement is Arrangement.FOUR
        assert len(workspace.snapshot().slots) == SLOT_COUNT[Arrangement.FOUR]

        _fit(workspace, Arrangement.FOUR)
        await pilot.pause()
        assert workspace.visible_keys() == full


@pytest.mark.asyncio
async def test_snapshot_and_apply_round_trip() -> None:
    app = _Host(keys=LEGACY_KEYS, initial="posture")
    async with app.run_test(size=_SIZE) as pilot:
        workspace = app.workspace
        _fit(workspace, Arrangement.SIDE_BY_SIDE)
        workspace.show("audit", slot=1)
        await pilot.pause()
        keys = workspace.visible_keys()
        snapshot = workspace.snapshot()

        workspace.apply(snapshot)
        await pilot.pause()

        assert workspace.visible_keys() == keys
        assert workspace.snapshot() == snapshot
        assert snapshot.arrangement is Arrangement.SIDE_BY_SIDE
        assert snapshot.slots == keys
        assert snapshot.linked == (True, True)
        assert snapshot.ticker is None
        assert snapshot.name == "last"
        assert workspace.snapshot("risk desk").name == "risk desk"


@pytest.mark.asyncio
async def test_apply_restores_a_stored_layout_and_link_flags() -> None:
    app = _Host(keys=LEGACY_KEYS, initial="posture")
    async with app.run_test(size=_SIZE) as pilot:
        workspace = app.workspace
        layout = LayoutSpec(
            "risk desk",
            Arrangement.FOUR,
            ("ask", "audit", "brief", "performance"),
            (True, False, True, False),
            None,
        )

        workspace.apply(layout)
        await pilot.pause()

        assert workspace.visible_keys() == layout.slots
        assert workspace.snapshot().linked == layout.linked
        assert workspace.query_one("#panel-audit", Panel).linked is False


@pytest.mark.asyncio
async def test_apply_rejects_a_key_the_workspace_does_not_host() -> None:
    app = _Host(keys=("a", "b"))
    async with app.run_test(size=_SIZE) as pilot:
        workspace = app.workspace
        await pilot.pause()
        unhosted = LayoutSpec("x", Arrangement.ONE, ("zzz",), (True,), None)

        with pytest.raises(ValueError, match="zzz"):
            workspace.apply(unhosted)
        assert workspace.visible_keys() == ("a",)


@pytest.mark.asyncio
async def test_link_toggle_flips_the_flag_and_posts_changed() -> None:
    app = _Host()
    async with app.run_test(size=_SIZE) as pilot:
        workspace = app.workspace
        await pilot.pause()
        panel = workspace.query_one("#panel-posture", Panel)
        changes_before = app.changes
        assert panel.linked is True

        await pilot.click("#panel-posture #panel-link")
        await pilot.pause()

        assert panel.linked is False
        assert workspace.snapshot().linked == (False,)
        assert app.changes == changes_before + 1


@pytest.mark.asyncio
async def test_close_button_hides_a_panel_and_refuses_the_last_one() -> None:
    app = _Host()
    async with app.run_test(size=_SIZE) as pilot:
        workspace = app.workspace
        _fit(workspace, Arrangement.SIDE_BY_SIDE)
        await pilot.pause()
        first, second = workspace.visible_keys()

        await pilot.click(f"#panel-{second} #panel-close")
        await pilot.pause()
        assert workspace.visible_keys() == (first,)

        await pilot.click(f"#panel-{first} #panel-close")
        await pilot.pause()
        assert workspace.visible_keys() == (first,)


@pytest.mark.asyncio
async def test_changed_is_posted_for_visible_set_and_arrangement_changes_only() -> None:
    app = _Host()
    async with app.run_test(size=_SIZE) as pilot:
        workspace = app.workspace
        await pilot.pause()
        baseline = app.changes

        workspace.show("mandate")
        await pilot.pause()
        assert app.changes == baseline + 1

        _fit(workspace, Arrangement.SIDE_BY_SIDE)
        await pilot.pause()
        assert app.changes == baseline + 2

        _fit(workspace, Arrangement.SIDE_BY_SIDE)
        await pilot.pause()
        assert app.changes == baseline + 2


@pytest.mark.asyncio
async def test_refit_applies_the_remembered_request_to_a_new_size() -> None:
    app = _Host(keys=LEGACY_KEYS, initial="posture")
    async with app.run_test(size=_SIZE) as pilot:
        workspace = app.workspace
        _fit(workspace, Arrangement.FOUR)
        await pilot.pause()
        full = workspace.visible_keys()

        assert workspace.refit(120, 50) is Arrangement.SIDE_BY_SIDE
        assert workspace.visible_keys() == full[:2]
        assert workspace.refit(90, 50) is Arrangement.STACKED
        assert workspace.visible_keys() == full[:2]
        assert workspace.refit(60, 20) is Arrangement.ONE
        assert workspace.visible_keys() == full[:1]
        assert workspace.snapshot().arrangement is Arrangement.FOUR

        assert workspace.refit(*_SIZE) is Arrangement.FOUR
        await pilot.pause()
        assert workspace.visible_keys() == full


@pytest.mark.asyncio
async def test_refit_to_an_unchanged_fit_posts_nothing() -> None:
    app = _Host()
    async with app.run_test(size=_SIZE) as pilot:
        workspace = app.workspace
        _fit(workspace, Arrangement.SIDE_BY_SIDE)
        await pilot.pause()
        baseline = app.changes

        assert workspace.refit(150, 40) is Arrangement.SIDE_BY_SIDE
        await pilot.pause()

        assert app.changes == baseline


@pytest.mark.asyncio
async def test_a_button_inside_a_view_still_reaches_the_app() -> None:
    class _ButtonHost(_Host):
        view_class = _ButtonView

    app = _ButtonHost()
    async with app.run_test(size=_SIZE) as pilot:
        await pilot.pause()

        await pilot.click("#go-posture")
        await pilot.pause()
        assert app.pressed == ["go-posture"]

        # The panel's own title-bar buttons are consumed by the panel.
        await pilot.click("#panel-posture #panel-link")
        await pilot.pause()
        assert app.pressed == ["go-posture"]


# --- the linked ticker ---------------------------------------------------------


class _TickerHost(_Host):
    view_class = _TickerStub


class _MixedHost(_Host):
    """One view that follows the ticker and one that has never heard of it."""

    def compose(self) -> ComposeResult:
        plain = _StubView("posture", "Posture", id="view-posture")
        follower = _TickerStub("deliberation", "Deliberation", id="view-deliberation")
        yield Workspace([plain, follower], initial="posture", id="content")


def _ticker_view(workspace: Workspace, key: str) -> _TickerStub:
    view = workspace.view(key)
    assert isinstance(view, _TickerStub)
    return view


async def _click_link(pilot: Pilot[None], key: str) -> None:
    await pilot.click(f"#panel-{key} #panel-link")
    # A button ignores a click until its press effect has worn off.
    await pilot.pause(0.3)


@pytest.mark.asyncio
async def test_set_ticker_reaches_linked_panels_only() -> None:
    app = _TickerHost()
    async with app.run_test(size=_SIZE) as pilot:
        workspace = app.workspace
        _fit(workspace, Arrangement.SIDE_BY_SIDE)
        await pilot.pause()
        workspace.query_one("#panel-deliberation", Panel).linked = False

        workspace.set_ticker("aapl")
        await pilot.pause()

        assert workspace.ticker == "AAPL"
        assert _ticker_view(workspace, "posture").tickers == ["AAPL"]
        assert _ticker_view(workspace, "deliberation").tickers == []


@pytest.mark.asyncio
async def test_set_ticker_also_reaches_a_linked_panel_that_is_hidden() -> None:
    app = _TickerHost()
    async with app.run_test(size=_SIZE) as pilot:
        workspace = app.workspace
        await pilot.pause()
        assert workspace.visible_keys() == ("posture",)

        workspace.set_ticker("msft")
        workspace.show("mandate")
        await pilot.pause()

        assert _ticker_view(workspace, "mandate").tickers == ["MSFT"]


@pytest.mark.asyncio
async def test_unlinking_a_panel_stops_updates() -> None:
    app = _TickerHost()
    async with app.run_test(size=_SIZE) as pilot:
        workspace = app.workspace
        await pilot.pause()
        follower = _ticker_view(workspace, "posture")
        workspace.set_ticker("aapl")

        await _click_link(pilot, "posture")
        workspace.set_ticker("msft")
        workspace.set_ticker(None)

        assert follower.tickers == ["AAPL"]
        assert workspace.ticker is None


@pytest.mark.asyncio
async def test_relinking_a_panel_brings_its_view_to_the_workspace_ticker() -> None:
    app = _TickerHost()
    async with app.run_test(size=_SIZE) as pilot:
        workspace = app.workspace
        await pilot.pause()
        follower = _ticker_view(workspace, "posture")
        await _click_link(pilot, "posture")
        workspace.set_ticker("msft")
        assert follower.tickers == []

        await _click_link(pilot, "posture")

        assert follower.tickers == ["MSFT"]


@pytest.mark.asyncio
async def test_ticker_is_cleaned_and_clipped() -> None:
    app = _TickerHost()
    async with app.run_test(size=_SIZE) as pilot:
        workspace = app.workspace
        await pilot.pause()
        follower = _ticker_view(workspace, "posture")
        cases: tuple[tuple[str | None, str | None], ...] = (
            ("aapl", "AAPL"),
            ("  brk \t b\n", "BRK B"),
            ("aa\x07pl\x1b", "AAPL"),
            ("x" * (TICKER_CHARS + 16), "X" * TICKER_CHARS),
            # Upper-casing can lengthen a string, so the bound is applied after it.
            ("ß" * TICKER_CHARS, "SS" * (TICKER_CHARS // 2)),
            ("   ", None),
            ("\x07\n", None),
            ("", None),
            (None, None),
        )

        for raw, expected in cases:
            workspace.set_ticker(raw)
            assert workspace.ticker == expected, raw
        await pilot.pause()

        assert follower.tickers[0] == "AAPL"
        assert follower.tickers[-1] is None
        assert all(
            symbol is None or len(symbol) <= TICKER_CHARS for symbol in follower.tickers
        )


@pytest.mark.asyncio
async def test_views_without_set_ticker_are_skipped_silently() -> None:
    app = _MixedHost()
    async with app.run_test(size=_SIZE) as pilot:
        workspace = app.workspace
        _fit(workspace, Arrangement.SIDE_BY_SIDE)
        await pilot.pause()
        assert not isinstance(workspace.view("posture"), TickerAware)
        assert isinstance(workspace.view("deliberation"), TickerAware)

        workspace.set_ticker("aapl")
        await pilot.pause()

        assert _ticker_view(workspace, "deliberation").tickers == ["AAPL"]
        assert workspace.ticker == "AAPL"


@pytest.mark.asyncio
async def test_ticker_is_part_of_the_snapshot() -> None:
    app = _TickerHost()
    async with app.run_test(size=_SIZE) as pilot:
        workspace = app.workspace
        _fit(workspace, Arrangement.SIDE_BY_SIDE)
        await pilot.pause()
        assert workspace.snapshot().ticker is None

        workspace.set_ticker("aapl")
        snapshot = workspace.snapshot()
        assert snapshot.ticker == "AAPL"

        workspace.set_ticker(None)
        assert workspace.snapshot().ticker is None
        workspace.apply(snapshot)
        await pilot.pause()

        assert workspace.ticker == "AAPL"
        assert workspace.snapshot() == snapshot
        assert _ticker_view(workspace, "deliberation").tickers == ["AAPL", None, "AAPL"]


@pytest.mark.asyncio
async def test_apply_hands_the_ticker_to_linked_panels_only() -> None:
    app = _TickerHost(keys=LEGACY_KEYS, initial="posture")
    async with app.run_test(size=_SIZE) as pilot:
        workspace = app.workspace
        await pilot.pause()
        layout = LayoutSpec(
            "two",
            Arrangement.SIDE_BY_SIDE,
            ("ask", "audit"),
            (True, False),
            "nvda",
        )

        workspace.apply(layout)
        await pilot.pause()

        assert workspace.ticker == "NVDA"
        assert _ticker_view(workspace, "ask").tickers == ["NVDA"]
        assert _ticker_view(workspace, "audit").tickers == []
        assert workspace.snapshot().ticker == "NVDA"


@pytest.mark.asyncio
async def test_set_ticker_posts_changed_only_for_a_new_symbol() -> None:
    app = _TickerHost()
    async with app.run_test(size=_SIZE) as pilot:
        workspace = app.workspace
        await pilot.pause()
        baseline = app.changes

        workspace.set_ticker("aapl")
        await pilot.pause()
        assert app.changes == baseline + 1

        workspace.set_ticker(" AAPL ")
        await pilot.pause()
        assert app.changes == baseline + 1

        workspace.set_ticker(None)
        await pilot.pause()
        assert app.changes == baseline + 2


# --- the SEC hub opens a function ----------------------------------------------

_HUB_KEYS = ("sec", "des", "fa", "anr", "gp")


class _HubStub(_TickerStub):
    """A hub that posts the message ``SecView`` posts when a row is chosen."""

    def choose(self, key: str, hub: str | None = None) -> None:
        self.post_message(SecView.Selected(key, hub or self.view_key))


class _HubHost(_Host):
    def __init__(self) -> None:
        super().__init__(keys=_HUB_KEYS, initial="sec")

    def compose(self) -> ComposeResult:
        views = [
            (_HubStub if key == "sec" else _TickerStub)(
                key, key.title(), id=f"view-{key}"
            )
            for key in self._keys
        ]
        yield Workspace(views, initial="sec", id="content")


def _hub(workspace: Workspace) -> _HubStub:
    view = workspace.view("sec")
    assert isinstance(view, _HubStub)
    return view


def _arrange(
    workspace: Workspace, arrangement: Arrangement, slots: tuple[str, ...]
) -> None:
    workspace.apply(
        LayoutSpec(
            name="hub",
            arrangement=arrangement,
            slots=slots,
            linked=(True,) * len(slots),
            ticker=None,
        )
    )


@pytest.mark.asyncio
async def test_with_one_panel_the_chosen_function_replaces_the_hub() -> None:
    app = _HubHost()
    async with app.run_test(size=_SIZE) as pilot:
        workspace = app.workspace
        await pilot.pause()

        _hub(workspace).choose("fa")
        await pilot.pause()

        assert workspace.visible_keys() == ("fa",)
        assert workspace.active_key == "fa"
        assert _is_hidden(workspace, "sec")
        assert workspace.view("sec") is _hub(workspace)


@pytest.mark.asyncio
async def test_with_two_panels_the_function_takes_the_slot_after_the_hub() -> None:
    app = _HubHost()
    async with app.run_test(size=_SIZE) as pilot:
        workspace = app.workspace
        _arrange(workspace, Arrangement.SIDE_BY_SIDE, ("sec", "des"))
        await pilot.pause()

        _hub(workspace).choose("anr")
        await pilot.pause()

        assert workspace.visible_keys() == ("sec", "anr")
        assert workspace.active_key == "anr"
        assert _is_hidden(workspace, "des")


@pytest.mark.asyncio
async def test_a_hub_in_the_last_slot_opens_into_the_first() -> None:
    app = _HubHost()
    async with app.run_test(size=_SIZE) as pilot:
        workspace = app.workspace
        _arrange(workspace, Arrangement.SIDE_BY_SIDE, ("des", "sec"))
        await pilot.pause()

        _hub(workspace).choose("anr")
        await pilot.pause()

        assert workspace.visible_keys() == ("anr", "sec")


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("slots", "shown"),
    [
        (("sec", "des", "fa", "anr"), ("sec", "gp", "fa", "anr")),
        (("des", "sec", "fa", "anr"), ("des", "sec", "gp", "anr")),
        (("des", "fa", "sec", "anr"), ("des", "fa", "sec", "gp")),
        (("des", "fa", "anr", "sec"), ("gp", "fa", "anr", "sec")),
    ],
)
async def test_with_four_panels_the_function_takes_the_slot_after_the_hub_wrapping(
    slots: tuple[str, ...], shown: tuple[str, ...]
) -> None:
    app = _HubHost()
    async with app.run_test(size=_SIZE) as pilot:
        workspace = app.workspace
        _arrange(workspace, Arrangement.FOUR, slots)
        await pilot.pause()

        _hub(workspace).choose("gp")
        await pilot.pause()

        assert workspace.visible_keys() == shown
        assert workspace.active_key == "gp"


@pytest.mark.asyncio
async def test_a_function_that_is_already_open_is_activated_and_nothing_moves() -> None:
    app = _HubHost()
    async with app.run_test(size=_SIZE) as pilot:
        workspace = app.workspace
        _arrange(workspace, Arrangement.FOUR, ("sec", "des", "fa", "anr"))
        await pilot.pause()
        changes = app.changes

        _hub(workspace).choose("anr")
        await pilot.pause()

        assert workspace.visible_keys() == ("sec", "des", "fa", "anr")
        assert workspace.active_key == "anr"
        assert app.changes == changes


@pytest.mark.asyncio
async def test_a_function_remembered_in_a_hidden_slot_is_not_opened_twice() -> None:
    app = _HubHost()
    async with app.run_test(size=_SIZE) as pilot:
        workspace = app.workspace
        _arrange(workspace, Arrangement.FOUR, ("sec", "des", "fa", "anr"))
        workspace.hide("fa")
        await pilot.pause()
        assert workspace.visible_keys() == ("sec", "des")

        _hub(workspace).choose("fa")
        await pilot.pause()

        assert workspace.visible_keys() == ("sec", "fa")
        assert _is_hidden(workspace, "des")
        assert len({panel.key for panel in workspace.panels()}) == len(_HUB_KEYS)


@pytest.mark.asyncio
async def test_the_chosen_function_already_follows_the_workspace_ticker() -> None:
    app = _HubHost()
    async with app.run_test(size=_SIZE) as pilot:
        workspace = app.workspace
        await pilot.pause()
        workspace.set_ticker("aapl")

        _hub(workspace).choose("fa")
        await pilot.pause()

        assert workspace.visible_keys() == ("fa",)
        assert _ticker_view(workspace, "fa").tickers == ["AAPL"]


@pytest.mark.asyncio
async def test_a_hub_that_is_gone_opens_the_function_in_the_active_slot() -> None:
    app = _HubHost()
    async with app.run_test(size=_SIZE) as pilot:
        workspace = app.workspace
        _arrange(workspace, Arrangement.SIDE_BY_SIDE, ("sec", "des"))
        await pilot.pause()
        workspace.activate("des")

        _hub(workspace).choose("anr", hub="gone")
        await pilot.pause()

        assert workspace.visible_keys() == ("sec", "anr")
