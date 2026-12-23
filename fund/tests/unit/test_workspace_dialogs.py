"""The layout dialogs and the Layout menu's Save and Open entries.

The two dialogs run first on a bare host app, then inside the real shell over an empty
SQLite database and a recording LangGraph store. A saved layout is a user-interface
preference: it is read and written on the layout thread, never on the event loop, and
the outcome reaches the status line from there. The dialogs show names as plain text,
cleaned the way the store cleans them.
"""

from __future__ import annotations

import asyncio
import threading
import time
from collections.abc import Callable
from typing import Any

import pytest
from langgraph.store.memory import InMemoryStore
from test_tui import _screen_lines
from test_tui_workspace import (
    _env_with_store,
    _flush_layout_io,
    _layouts,
    _show,
    shell_env,  # noqa: F401  (used by ``dialog_env``)
)
from test_workspace_menubar import _open, _pick_row, _shell
from textual.app import App
from textual.pilot import Pilot
from textual.screen import ModalScreen
from textual.widgets import Button, Input, OptionList, Static

from fund.tui._mixins.workspace import LAYOUT_OPTIONS
from fund.tui.screens import ConfirmScreen
from fund.tui.workspace import Arrangement, LayoutChoice, LayoutSpec
from fund.tui.workspace.dialogs import NameLayoutScreen, OpenLayoutScreen
from fund.tui.workspace.layout import NAME_CHARS, clean_label
from fund.tui.workspace.store import MAX_NAMED_LAYOUTS

_SIZE = (120, 40)
_WAIT_SECONDS = 10.0
_NAMESPACE = ("workspace", "layout")
_SAVE_ROW = len(LAYOUT_OPTIONS)
_OPEN_ROW = len(LAYOUT_OPTIONS) + 1
_SIDE_BY_SIDE = LayoutSpec(
    "mine", Arrangement.SIDE_BY_SIDE, ("audit", "ask"), (True, False), "AAPL"
)


@pytest.fixture
def dialog_env(request):
    """The shell's isolated SQLite and in-memory LangGraph handles."""
    return request.getfixturevalue("shell_env")


class _RecordingStore:
    """A LangGraph store that notes each layout call's thread; it can fail or stall."""

    def __init__(
        self, *, fail_puts: bool = False, hold_puts: threading.Event | None = None
    ) -> None:
        self.inner = InMemoryStore()
        self.fail_puts = fail_puts
        self.hold_puts = hold_puts
        self.calls: list[tuple[str, int]] = []

    def _note(self, namespace: tuple[str, ...], call: str) -> bool:
        if namespace != _NAMESPACE:
            return False
        self.calls.append((call, threading.get_ident()))
        return True

    def put(self, namespace: tuple[str, ...], key: str, value: Any, *args, **kwargs):
        if self._note(namespace, "put"):
            if self.hold_puts is not None:
                assert self.hold_puts.wait(_WAIT_SECONDS)
            if self.fail_puts:
                raise RuntimeError("store down")
        return self.inner.put(namespace, key, value, *args, **kwargs)

    def get(self, namespace: tuple[str, ...], *args, **kwargs):
        self._note(namespace, "get")
        return self.inner.get(namespace, *args, **kwargs)

    def search(self, namespace: tuple[str, ...], *args, **kwargs):
        self._note(namespace, "search")
        return self.inner.search(namespace, *args, **kwargs)

    def delete(self, namespace: tuple[str, ...], *args, **kwargs):
        self._note(namespace, "delete")
        return self.inner.delete(namespace, *args, **kwargs)

    def __getattr__(self, name: str):
        return getattr(self.inner, name)


class _Host(App[None]):
    """A bare app that shows one screen and keeps what it dismisses with."""

    def __init__(self, screen: ModalScreen[Any]) -> None:
        super().__init__()
        self._shown = screen
        self.results: list[Any] = []

    def on_mount(self) -> None:
        self.push_screen(self._shown, self.results.append)


async def _until(pilot: Pilot, condition: Callable[[], bool]) -> None:
    end = time.monotonic() + _WAIT_SECONDS
    while not condition():
        assert time.monotonic() < end, "timed out waiting for the condition"
        await pilot.pause(0.02)


async def _click(pilot: Pilot, app: App[Any], selector: str) -> None:
    """Click ``selector`` once the front screen has laid it out.

    A dialog is in place before it is drawn, and a click sent in between lands nowhere.
    """
    await _until(
        pilot, lambda: any(node.region.area for node in app.screen.query(selector))
    )
    await pilot.click(selector)


def _seed(store: Any, *names: str) -> None:
    layouts = _layouts(store)
    for name in names:
        assert layouts.save_named(
            LayoutSpec(name, Arrangement.ONE, ("posture",), (True,), None)
        )


async def _start_save(pilot: Pilot, app) -> None:
    await _open(pilot, "Layout")
    await _pick_row(pilot, _SAVE_ROW)
    await _until(pilot, lambda: isinstance(app.screen, NameLayoutScreen))


async def _start_open(pilot: Pilot, app) -> None:
    await _open(pilot, "Layout")
    await _pick_row(pilot, _OPEN_ROW)
    await _until(pilot, lambda: isinstance(app.screen, OpenLayoutScreen))


async def _save_as(pilot: Pilot, app, name: str) -> None:
    await _start_save(pilot, app)
    app.screen.query_one("#layout-name", Input).value = name
    await pilot.press("enter")
    await pilot.pause()


# --- the name dialog -----------------------------------------------------------


@pytest.mark.asyncio
async def test_the_name_dialog_takes_focus_and_enter_saves() -> None:
    host = _Host(NameLayoutScreen())
    async with host.run_test(size=_SIZE) as pilot:
        await pilot.pause()
        field = host.screen.query_one("#layout-name", Input)

        assert host.focused is field
        assert field.max_length == NAME_CHARS
        await pilot.press(*"my layout", "enter")
        await pilot.pause()

        assert host.results == ["my layout"]


@pytest.mark.asyncio
async def test_the_save_button_dismisses_the_cleaned_and_clipped_name() -> None:
    host = _Host(NameLayoutScreen())
    raw = "  a\x1b[31m\tb  " + "c" * 80
    async with host.run_test(size=_SIZE) as pilot:
        await pilot.pause()
        host.screen.query_one("#layout-name", Input).value = raw
        await _click(pilot, host, "#layout-save")
        await pilot.pause()

        (name,) = host.results
        assert name == clean_label(raw, NAME_CHARS)
        assert len(name) <= NAME_CHARS
        assert "\x1b" not in name
        assert name.startswith("a[31m b")


@pytest.mark.asyncio
@pytest.mark.parametrize("raw", ["", "   ", "\t \x07 "])
async def test_an_empty_name_is_refused_inline(raw) -> None:
    host = _Host(NameLayoutScreen())
    async with host.run_test(size=_SIZE) as pilot:
        await pilot.pause()
        error = host.screen.query_one("#layout-name-error", Static)
        assert not str(error.render()).strip()

        host.screen.query_one("#layout-name", Input).value = raw
        await pilot.press("enter")
        await pilot.pause()

        assert isinstance(host.screen, NameLayoutScreen)
        assert host.results == []
        assert "name" in str(error.render())

        await pilot.press(*"ok")
        await pilot.pause()
        assert not str(error.render()).strip()
        await pilot.press("enter")
        await pilot.pause()
        assert host.results == ["ok"]


@pytest.mark.asyncio
@pytest.mark.parametrize("how", ["button", "escape"])
async def test_cancelling_the_name_dialog_dismisses_nothing(how) -> None:
    host = _Host(NameLayoutScreen())
    async with host.run_test(size=_SIZE) as pilot:
        await pilot.pause()
        await pilot.press(*"abc")
        if how == "button":
            await _click(pilot, host, "#layout-cancel")
        else:
            await pilot.press("escape")
        await pilot.pause()

        assert host.results == [None]


# --- the open dialog -----------------------------------------------------------


@pytest.mark.asyncio
async def test_the_open_dialog_offers_only_close_without_saved_layouts() -> None:
    host = _Host(OpenLayoutScreen([]))
    async with host.run_test(size=_SIZE) as pilot:
        await pilot.pause()

        assert "no saved layouts" in str(
            host.screen.query_one("#layout-none", Static).render()
        )
        assert [str(button.label) for button in host.screen.query(Button)] == ["Close"]
        assert not host.screen.query(OptionList)
        await _click(pilot, host, "#layout-close")
        await pilot.pause()

        assert host.results == [None]


@pytest.mark.asyncio
async def test_the_open_dialog_lists_names_and_enter_opens_the_highlighted_one() -> (
    None
):
    host = _Host(OpenLayoutScreen(["alpha", "beta"]))
    async with host.run_test(size=_SIZE) as pilot:
        await pilot.pause()
        options = host.screen.query_one(OptionList)

        assert [str(option.prompt) for option in options.options] == ["alpha", "beta"]
        assert [str(button.label) for button in host.screen.query(Button)] == [
            "Open",
            "Delete",
            "Close",
        ]
        await pilot.press("down", "enter")
        await pilot.pause()

        assert host.results == [(LayoutChoice.OPEN, "beta")]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("button", "outcome"),
    [
        ("#layout-open", (LayoutChoice.OPEN, "alpha")),
        ("#layout-delete", (LayoutChoice.DELETE, "alpha")),
        ("#layout-close", None),
    ],
)
async def test_the_open_dialog_buttons_name_the_highlighted_layout(
    button, outcome
) -> None:
    host = _Host(OpenLayoutScreen(["alpha", "beta"]))
    async with host.run_test(size=_SIZE) as pilot:
        await pilot.pause()
        await _click(pilot, host, button)
        await pilot.pause()

        assert host.results == [outcome]


@pytest.mark.asyncio
async def test_the_open_dialog_escape_dismisses_nothing() -> None:
    host = _Host(OpenLayoutScreen(["alpha"]))
    async with host.run_test(size=_SIZE) as pilot:
        await pilot.pause()
        await pilot.press("escape")
        await pilot.pause()

        assert host.results == [None]


@pytest.mark.asyncio
async def test_names_with_control_characters_and_markup_show_literally() -> None:
    hostile = "a\x1b[31m [bold]x[/bold]\x07"
    host = _Host(OpenLayoutScreen([hostile, "\x07\x1b", "ok"]))
    async with host.run_test(size=_SIZE) as pilot:
        await pilot.pause()
        options = host.screen.query_one(OptionList)

        shown = [str(option.prompt) for option in options.options]
        assert shown == ["a[31m [bold]x[/bold]", "ok"]
        assert any("a[31m [bold]x[/bold]" in line for line in _screen_lines(host))
        await pilot.press("enter")
        await pilot.pause()
        assert host.results == [(LayoutChoice.OPEN, "a[31m [bold]x[/bold]")]


# --- saving from the menu ------------------------------------------------------


@pytest.mark.asyncio
async def test_save_and_open_a_named_layout_round_trip(dialog_env) -> None:
    app = _shell(dialog_env)
    async with app.run_test(size=_SIZE) as pilot:
        await pilot.pause()
        _show(app, ("audit", "ask"))
        await pilot.pause()
        saved = app.workspace.snapshot()

        await _save_as(pilot, app, "mine")
        await _until(pilot, lambda: app.last_status == 'layout "mine" saved')
        assert not isinstance(app.screen, NameLayoutScreen)

        _show(app, ("posture",))
        await pilot.pause()
        assert app.workspace.visible_keys() == ("posture",)

        await _start_open(pilot, app)
        options = app.screen.query_one(OptionList)
        assert [str(option.prompt) for option in options.options] == ["mine"]
        await pilot.press("enter")
        await _until(pilot, lambda: app.workspace.visible_keys() == ("audit", "ask"))
        await pilot.pause()

        reopened = app.workspace.snapshot()
        assert (reopened.arrangement, reopened.slots, reopened.linked) == (
            saved.arrangement,
            saved.slots,
            saved.linked,
        )
        assert app.workspace.active_key == "audit"
        assert app.workspace.view("audit").display


@pytest.mark.asyncio
async def test_a_layout_opened_by_name_is_saved_as_the_last_one(dialog_env) -> None:
    store = _RecordingStore()
    _seed(store.inner, "mine")
    _layouts(store.inner).save_named(_SIDE_BY_SIDE)
    app = _shell(_env_with_store(dialog_env, store))
    async with app.run_test(size=_SIZE) as pilot:
        await pilot.pause()
        await _flush_layout_io(app)

        await _start_open(pilot, app)
        await pilot.press("enter")
        await _until(pilot, lambda: app.workspace.visible_keys() == ("audit", "ask"))
        await pilot.pause()
        await _flush_layout_io(app)

        assert _layouts(store.inner).load_last() is not None
        assert _layouts(store.inner).load_last().slots == ("audit", "ask")


@pytest.mark.asyncio
async def test_a_blank_name_in_the_menu_dialog_stays_open_and_saves_nothing(
    dialog_env,
) -> None:
    app = _shell(dialog_env)
    async with app.run_test(size=_SIZE) as pilot:
        await pilot.pause()

        await _start_save(pilot, app)
        await pilot.press("space", "enter")
        await pilot.pause()

        assert isinstance(app.screen, NameLayoutScreen)
        assert app.last_status == ""
        await _flush_layout_io(app)
        assert _layouts(dialog_env.persistence.store).names() == []


@pytest.mark.asyncio
async def test_cancelling_the_save_changes_nothing(dialog_env) -> None:
    app = _shell(dialog_env)
    async with app.run_test(size=_SIZE) as pilot:
        await pilot.pause()
        before = app.workspace.snapshot()

        await _start_save(pilot, app)
        await pilot.press(*"mine")
        await _click(pilot, app, "#layout-cancel")
        await pilot.pause()
        await _flush_layout_io(app)

        assert not isinstance(app.screen, NameLayoutScreen)
        assert app.last_status == ""
        assert app.workspace.snapshot() == before
        assert _layouts(dialog_env.persistence.store).names() == []


@pytest.mark.asyncio
async def test_a_name_with_control_characters_is_stored_cleaned(dialog_env) -> None:
    app = _shell(dialog_env)
    async with app.run_test(size=_SIZE) as pilot:
        await pilot.pause()

        await _save_as(pilot, app, "a\x1b[31m  [bold]b")
        await _until(pilot, lambda: bool(app.last_status))
        await _flush_layout_io(app)

        assert _layouts(dialog_env.persistence.store).names() == ["a[31m [bold]b"]
        assert app.last_status == 'layout "a[31m [bold]b" saved'


@pytest.mark.asyncio
async def test_the_limit_of_named_layouts_refuses_one_more(dialog_env) -> None:
    store = _RecordingStore()
    _seed(store.inner, *(f"layout-{number:02d}" for number in range(MAX_NAMED_LAYOUTS)))
    app = _shell(_env_with_store(dialog_env, store))
    async with app.run_test(size=_SIZE) as pilot:
        await pilot.pause()

        await _save_as(pilot, app, "one-too-many")
        await _until(pilot, lambda: bool(app.last_status))

        assert app.last_status == (
            f"layout not saved: {MAX_NAMED_LAYOUTS} named layouts is the limit"
        )
        assert "one-too-many" not in _layouts(store.inner).names()
        assert len(_layouts(store.inner).names()) == MAX_NAMED_LAYOUTS


@pytest.mark.asyncio
async def test_a_name_already_kept_is_replaced_at_the_limit(dialog_env) -> None:
    store = _RecordingStore()
    _seed(store.inner, *(f"layout-{number:02d}" for number in range(MAX_NAMED_LAYOUTS)))
    app = _shell(_env_with_store(dialog_env, store))
    async with app.run_test(size=_SIZE) as pilot:
        await pilot.pause()
        _show(app, ("audit", "ask"))
        await pilot.pause()

        await _save_as(pilot, app, "layout-03")
        await _until(pilot, lambda: bool(app.last_status))

        assert app.last_status == 'layout "layout-03" saved'
        kept = _layouts(store.inner).load_named("layout-03")
        assert kept is not None
        assert kept.slots == ("audit", "ask")


@pytest.mark.asyncio
async def test_a_store_that_raises_shows_the_status_and_no_traceback(
    dialog_env,
) -> None:
    store = _RecordingStore(fail_puts=True)
    app = _shell(_env_with_store(dialog_env, store))
    async with app.run_test(size=_SIZE) as pilot:
        await pilot.pause()

        await _save_as(pilot, app, "mine")
        await _until(pilot, lambda: bool(app.last_status))

        assert app.last_status == "layout not saved"
        assert "store down" not in app.last_status
        assert not isinstance(app.screen, NameLayoutScreen)
        assert app.workspace.visible_keys() == ("posture",)


@pytest.mark.asyncio
async def test_the_store_is_only_called_from_the_layout_thread(dialog_env) -> None:
    store = _RecordingStore()
    _seed(store.inner, "kept")
    store.calls.clear()
    app = _shell(_env_with_store(dialog_env, store))
    loop_thread = threading.get_ident()
    async with app.run_test(size=_SIZE) as pilot:
        await pilot.pause()
        layout_thread = await asyncio.to_thread(
            app._layout_io.submit(threading.get_ident).result, _WAIT_SECONDS
        )

        await _save_as(pilot, app, "mine")
        await _until(pilot, lambda: app.last_status == 'layout "mine" saved')
        await _start_open(pilot, app)
        await pilot.press("enter")
        await pilot.pause()
        await _flush_layout_io(app)

        called = {name for name, _thread in store.calls}
        assert {"put", "search", "get"} <= called
        assert {thread for _name, thread in store.calls} == {layout_thread}
        assert loop_thread != layout_thread


@pytest.mark.asyncio
async def test_a_stalled_store_does_not_block_the_loop(dialog_env) -> None:
    gate = threading.Event()
    store = _RecordingStore(hold_puts=gate)
    app = _shell(_env_with_store(dialog_env, store))
    try:
        async with app.run_test(size=_SIZE) as pilot:
            await pilot.pause()
            await _start_save(pilot, app)
            app.screen.query_one("#layout-name", Input).value = "mine"
            await pilot.press("enter")
            await pilot.pause()

            # The write is held in the store, yet the loop already answers.
            assert not isinstance(app.screen, NameLayoutScreen)
            assert app.last_status == ""
            await _open(pilot, "Layout")
            assert app.query_one("#menu-popup", OptionList).display
            await pilot.press("escape")

            gate.set()
            await _until(pilot, lambda: app.last_status == 'layout "mine" saved')
    finally:
        gate.set()


@pytest.mark.asyncio
@pytest.mark.parametrize("entry", [_SAVE_ROW, _OPEN_ROW])
async def test_without_a_store_the_menu_says_layouts_are_not_available(
    dialog_env, entry
) -> None:
    app = _shell(_env_with_store(dialog_env, None))
    async with app.run_test(size=_SIZE) as pilot:
        await pilot.pause()

        await _open(pilot, "Layout")
        await _pick_row(pilot, entry)

        assert app.last_status == "layouts are not available here"
        assert len(app.screen_stack) == 1


# --- opening and deleting from the menu ----------------------------------------


@pytest.mark.asyncio
async def test_opening_with_no_saved_layouts_says_so(dialog_env) -> None:
    app = _shell(dialog_env)
    async with app.run_test(size=_SIZE) as pilot:
        await pilot.pause()

        await _start_open(pilot, app)

        assert "no saved layouts" in str(
            app.screen.query_one("#layout-none", Static).render()
        )
        assert [str(button.label) for button in app.screen.query(Button)] == ["Close"]
        await _click(pilot, app, "#layout-close")
        await pilot.pause()
        assert len(app.screen_stack) == 1
        assert app.last_status == ""


@pytest.mark.asyncio
async def test_a_layout_that_vanished_before_opening_says_it_was_not_opened(
    dialog_env,
) -> None:
    store = _RecordingStore()
    _seed(store.inner, "mine")
    app = _shell(_env_with_store(dialog_env, store))
    async with app.run_test(size=_SIZE) as pilot:
        await pilot.pause()

        await _start_open(pilot, app)
        _layouts(store.inner).delete_named("mine")
        await pilot.press("enter")
        await _until(pilot, lambda: bool(app.last_status))

        assert app.last_status == "layout not opened"
        assert app.workspace.visible_keys() == ("posture",)


@pytest.mark.asyncio
async def test_a_layout_the_workspace_refuses_says_it_was_not_opened(
    dialog_env, monkeypatch
) -> None:
    store = _RecordingStore()
    _seed(store.inner, "mine")
    app = _shell(_env_with_store(dialog_env, store))

    def refuse(self, layout) -> None:
        raise ValueError("not hosted")

    async with app.run_test(size=_SIZE) as pilot:
        await pilot.pause()
        monkeypatch.setattr(type(app.workspace), "apply", refuse)

        await _start_open(pilot, app)
        await pilot.press("enter")
        await _until(pilot, lambda: bool(app.last_status))

        assert app.last_status == "layout not opened"


@pytest.mark.asyncio
async def test_delete_asks_first_and_cancel_keeps_the_layout(dialog_env) -> None:
    store = _RecordingStore()
    _seed(store.inner, "mine")
    app = _shell(_env_with_store(dialog_env, store))
    async with app.run_test(size=_SIZE) as pilot:
        await pilot.pause()

        await _start_open(pilot, app)
        await _click(pilot, app, "#layout-delete")
        await _until(pilot, lambda: isinstance(app.screen, ConfirmScreen))

        prompt = app.screen.query_one(".confirm-prompt", Static)
        assert str(prompt.render()) == 'Delete layout "mine"? It cannot be restored.'
        await _click(pilot, app, "#confirm-no")
        await pilot.pause()
        await _flush_layout_io(app)

        assert len(app.screen_stack) == 1
        assert app.last_status == ""
        assert _layouts(store.inner).names() == ["mine"]


@pytest.mark.asyncio
async def test_a_confirmed_delete_removes_the_layout_and_says_so(dialog_env) -> None:
    store = _RecordingStore()
    _seed(store.inner, "mine", "other")
    app = _shell(_env_with_store(dialog_env, store))
    async with app.run_test(size=_SIZE) as pilot:
        await pilot.pause()

        await _start_open(pilot, app)
        await _click(pilot, app, "#layout-delete")
        await _until(pilot, lambda: isinstance(app.screen, ConfirmScreen))
        await _click(pilot, app, "#confirm-yes")
        await _until(pilot, lambda: app.last_status == 'layout "mine" deleted')
        await _flush_layout_io(app)

        assert _layouts(store.inner).names() == ["other"]


@pytest.mark.asyncio
async def test_a_choice_that_is_neither_open_nor_delete_does_nothing(
    dialog_env,
) -> None:
    store = _RecordingStore()
    _seed(store.inner, "mine")
    app = _shell(_env_with_store(dialog_env, store))
    async with app.run_test(size=_SIZE) as pilot:
        await pilot.pause()

        app._after_open_dialog(("remove", "mine"))
        await pilot.pause()
        await _flush_layout_io(app)

        assert len(app.screen_stack) == 1
        assert app.last_status == ""
        assert _layouts(store.inner).names() == ["mine"]


@pytest.mark.asyncio
async def test_a_delete_the_store_refuses_says_so(dialog_env) -> None:
    store = _RecordingStore()
    _seed(store.inner, "mine")
    app = _shell(_env_with_store(dialog_env, store))

    def refuse(*args: Any, **kwargs: Any) -> None:
        raise RuntimeError("store down")

    async with app.run_test(size=_SIZE) as pilot:
        await pilot.pause()

        await _start_open(pilot, app)
        store.delete = refuse  # type: ignore[method-assign]
        await _click(pilot, app, "#layout-delete")
        await _until(pilot, lambda: isinstance(app.screen, ConfirmScreen))
        await _click(pilot, app, "#confirm-yes")
        await _until(pilot, lambda: bool(app.last_status))

        assert app.last_status == "layout not deleted"
