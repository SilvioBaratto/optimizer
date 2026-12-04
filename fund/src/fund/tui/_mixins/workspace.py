"""The shell's workspace: layout selector, menu bar, ticker label, command bar, memory.

The workspace layout is a user-interface preference, so it is kept in the LangGraph
store as the Ask history is: every read and write runs on the one ``_layout_io``
thread, never on the event loop, and passes through no ``fund.actions`` path or audit
row. That holds for the named layouts of the menu bar's Layout menu as much as for the
last layout: the event loop submits the work and moves on, and the outcome comes back to
it from the layout thread. The command bar and the menu bar only change what is on
screen (the open panel, the arrangement, the workspace ticker); the command bar also
reads the instrument universe. Neither writes anything or records an audit row.
"""

from __future__ import annotations

import logging
from contextlib import suppress
from dataclasses import replace
from functools import partial
from typing import TYPE_CHECKING, TypeVar

from textual.css.query import NoMatches
from textual.message import Message
from textual.widget import Widget
from textual.widgets import Select, Static

from fund.tui._mixins.host import ShellHost
from fund.tui.screens import ConfirmScreen
from fund.tui.workspace import (
    LEGACY_KEYS,
    Arrangement,
    CommandBar,
    MenuBar,
    NameLayoutScreen,
    OpenLayoutScreen,
    Workspace,
    clean_label,
)
from fund.tui.workspace.layout import NAME_CHARS
from fund.tui.workspace.store import MAX_NAMED_LAYOUTS

if TYPE_CHECKING:
    from collections.abc import Callable
    from contextlib import AbstractContextManager

    from portopt_db.ports import InstrumentHit
    from rich.console import RenderableType
    from sqlalchemy.orm import Session
    from textual import events
    from textual.geometry import Size

    from fund.tui.workspace import FunctionSpec, LayoutSpec, LayoutStore
    from fund.tui.workspace.commandbar import InstrumentSearch

logger = logging.getLogger(__name__)

_Outcome = TypeVar("_Outcome")

# The host reopens the terminal right after the cockpit exits, so a store that stalls
# must not hold the user at a frozen screen: the save is given up after this long.
_LAYOUT_FLUSH_SECONDS = 2.0

# Status lines of the Layout menu. A failed store is never described here: the user
# gets the outcome, and the log keeps the cause.
_LAYOUTS_UNAVAILABLE = "layouts are not available here"
_NOT_SAVED = "layout not saved"
_NOT_OPENED = "layout not opened"
_NOT_DELETED = "layout not deleted"
_LAYOUT_LIMIT = f"{_NOT_SAVED}: {MAX_NAMED_LAYOUTS} named layouts is the limit"

# Labels the header selector offers, in the order they are listed.
LAYOUT_OPTIONS: tuple[tuple[str, Arrangement], ...] = (
    ("One panel", Arrangement.ONE),
    ("Two side by side", Arrangement.SIDE_BY_SIDE),
    ("Two stacked", Arrangement.STACKED),
    ("Four panels", Arrangement.FOUR),
)


def layout_selector() -> Select[Arrangement]:
    """Build the header selector that picks the workspace arrangement.

    Returns:
        A ``Select`` with id ``hdr-layout`` offering :data:`LAYOUT_OPTIONS`, one panel
        selected and no blank choice.
    """
    return Select(
        LAYOUT_OPTIONS,
        id="hdr-layout",
        classes="hdr-picker",
        allow_blank=False,
        value=Arrangement.ONE,
    )


def ticker_text(symbol: str | None) -> str:
    """Return the header text for the workspace ticker.

    Args:
        symbol: The workspace ticker, or ``None`` when it has none.

    Returns:
        ``ticker: <SYMBOL>``, or ``ticker: -`` for none. The words carry the meaning, so
        an unset ticker is never shown only by an empty or dimmed label.
    """
    return f"ticker: {symbol or '-'}"


def ticker_indicator() -> Static:
    """Build the header label that shows the workspace ticker.

    Returns:
        A ``Static`` with id ``hdr-ticker`` reading ``ticker: -``. Markup is off because
        the ticker is text the user or a stored layout supplied, and ``[`` in it must
        not be read as a tag.
    """
    return Static(ticker_text(None), id="hdr-ticker", markup=False)


def default_instrument_search(
    session_factory: Callable[[], AbstractContextManager[Session]],
) -> InstrumentSearch:
    """Build the instrument search the command bar uses when none is injected.

    Args:
        session_factory: Opens the short read session each search runs in.

    Returns:
        A function ``search(query, limit)`` that opens its own session, so it is safe
        on a worker thread, and returns at most ``limit`` matching instruments. The
        repository reader is imported by the first search, which keeps
        ``import fund.tui.app`` free of that stack.
    """

    def search(query: str, limit: int) -> list[InstrumentHit]:
        from fund.readers import instrument_search_reader

        with session_factory() as session:
            hits = instrument_search_reader(session).search_instruments(
                query, limit=limit
            )
            # A read never commits: the plain hits outlive the transaction.
            session.rollback()
        return hits

    return search


def _inside_command_bar(widget: Widget) -> bool:
    return any(isinstance(node, CommandBar) for node in widget.ancestors_with_self)


def _can_take_focus(widget: Widget) -> bool:
    """Whether ``widget`` is mounted, shown with every ancestor, and focusable."""
    shown = all(
        node.display for node in widget.ancestors_with_self if isinstance(node, Widget)
    )
    return widget.is_attached and shown and widget.focusable


def _save_named_layout(store: LayoutStore, layout: LayoutSpec) -> str:
    """Keep ``layout`` under its name and say how it went (runs on the layout thread).

    The store answers only yes or no, so a refusal is told apart as the limit when the
    store holds the most it keeps and does not hold this name yet.
    """
    name = clean_label(layout.name, NAME_CHARS)
    if store.save_named(layout):
        return f'layout "{name}" saved'
    kept = store.names()
    if name not in kept and len(kept) >= MAX_NAMED_LAYOUTS:
        return _LAYOUT_LIMIT
    return _NOT_SAVED


def _delete_named_layout(store: LayoutStore, name: str) -> str:
    """Forget the layout kept under ``name`` and say how it went (layout thread)."""
    return f'layout "{name}" deleted' if store.delete_named(name) else _NOT_DELETED


class _LayoutDelivery(Message):
    """What the layout thread hands to the event loop, to be run there.

    Textual names the handler of this class ``on__layout_delivery``.
    """

    def __init__(self, deliver: Callable[[], None]) -> None:
        super().__init__()
        self.deliver = deliver


class WorkspaceMixin(ShellHost):
    """Which panels the workspace shows: the layout selector, ticker label and refit.

    The selector shows the arrangement the user asked for, not the one the terminal
    size forced, so a narrow terminal never overwrites the request that a wider one
    restores. Mixed into :class:`~fund.tui.app.ShellApp`.
    """

    def on_select_changed(self, event: Select.Changed) -> None:
        """Request the arrangement picked in the header layout selector.

        Textual calls this beside ``ShellApp.on_select_changed``, which answers only
        the portfolio picker; each ignores the other's ``Select``. A pick that
        reveals panels repaints them at once instead of leaving them stale until the
        next tick.
        """
        if event.select.id != "hdr-layout" or not isinstance(event.value, Arrangement):
            return
        # Textual posts a change for the initial value at mount; once the selector has
        # since followed a restored layout, that message is stale and must not undo it.
        if event.value is not event.select.value:
            return
        self._request_arrangement(event.value)

    def on_menu_bar_layout_chosen(self, message: MenuBar.LayoutChosen) -> None:
        """Request the arrangement chosen in the menu bar's Layout menu.

        It takes the path the header selector takes, then moves the selector to the
        request, so the two always show the same arrangement.
        """
        self._request_arrangement(message.arrangement)

    def _request_arrangement(self, arrangement: Arrangement) -> None:
        workspace = self.workspace
        shown_before = workspace.visible_keys()
        workspace.set_arrangement(
            arrangement, width=self.size.width, height=self.size.height
        )
        self._follow_layout_in_selector()
        self._repaint_if_reshaped(shown_before)

    def action_focus_command_bar(self) -> None:
        """Give the keyboard to the command bar (bound to ``/``).

        A focused ``Input`` takes a printable key before any binding runs, so the slash
        is typed as text in the bar's own box, the Ask box and every form field; only
        elsewhere does it open the bar. App bindings do not reach past a modal screen,
        so the bar cannot be opened while a dialog is up.
        """
        with suppress(NoMatches):
            self.query_one(CommandBar).focus_input()

    def focus_navigation(self) -> None:
        """Give the keyboard to the menu bar's first title.

        A view calls this through the shell protocol when it holds the keyboard and has
        to give it back, as the Daily brief does on ``Escape``. ``Enter`` then opens the
        title's list and ``Tab`` moves along the titles.
        """
        with suppress(NoMatches):
            self.query_one(MenuBar).focus_first_title()

    def on_descendant_blur(self, event: events.DescendantBlur) -> None:
        """Remember the last widget outside the command bar that lost focus.

        Focus can enter the bar by key, click or tab, and none of them says where it
        came from, so the widget it left is noted as it leaves.
        """
        if not _inside_command_bar(event.widget):
            self._focus_before_bar = event.widget

    def on_command_bar_function_chosen(
        self, message: CommandBar.FunctionChosen
    ) -> None:
        """Open the chosen function in the active panel and move focus into it."""
        self._open_function(message.spec, "command bar")

    def on_menu_bar_function_chosen(self, message: MenuBar.FunctionChosen) -> None:
        """Open the function chosen in the menu bar in the active panel."""
        self._open_function(message.spec, "menu bar")

    def _open_function(self, spec: FunctionSpec, source: str) -> None:
        """Show ``spec`` in the active panel and move focus into it.

        Args:
            spec: The function chosen.
            source: Which bar chose it, for the log when the workspace does not host it.
        """
        key = spec.key
        try:
            self.workspace.show(key)
        except ValueError:
            logger.warning("the %s chose a function not hosted: %s", source, key)
            self._set_status("that function is not available")
            return
        self._refresh()
        self.workspace.view(key).focus_primary()

    def on_command_bar_instrument_chosen(
        self, message: CommandBar.InstrumentChosen
    ) -> None:
        """Point the workspace at the chosen instrument and give focus back."""
        self.workspace.set_ticker(message.hit.ticker)
        self._restore_focus()

    def on_command_bar_dismissed(self, message: CommandBar.Dismissed) -> None:
        """Give focus back to what had it before the command bar."""
        self._restore_focus()

    def on_command_bar_notice(self, message: CommandBar.Notice) -> None:
        """Show the command bar's message on the status line."""
        self._set_status(message.text)

    def _restore_focus(self) -> None:
        """Focus the widget the command bar took focus from, else the active panel."""
        previous = self._focus_before_bar
        if previous is not None and _can_take_focus(previous):
            previous.focus()
            return
        key = self.workspace.active_key
        if key is not None:
            self.workspace.view(key).focus_primary()

    def on_mouse_down(self, event: events.MouseDown) -> None:
        """Close an open menu for a click that landed outside it.

        A click on a widget that takes focus already closes the menu by moving focus;
        this covers one on a label or an empty area, which moves nothing.
        """
        with suppress(NoMatches):
            self.query_one(MenuBar).close_for_click(event.widget)

    def refit_menu_bar(self, width: int) -> None:
        """Fold the menu bar's groups into one button, or unfold them, for a width.

        Looked up on the base screen, so a resize behind a dialog is not missed.

        Args:
            width: The new terminal width in columns.
        """
        stack = self.screen_stack
        if stack:
            with suppress(NoMatches):
                stack[0].query_one(MenuBar).fit_width(width)

    def on_menu_bar_save_layout_requested(
        self, message: MenuBar.SaveLayoutRequested
    ) -> None:
        """Ask for a name, then keep the layout on screen under it.

        The layout is read now, not when the name is confirmed: the dialog is modal, so
        it is the one the user asked to keep.
        """
        if self._layout_store is None:
            self._set_status(_LAYOUTS_UNAVAILABLE)
            return
        shown = self.workspace.snapshot()
        self.push_screen(NameLayoutScreen(), partial(self._keep_layout_as, shown))

    def _keep_layout_as(self, shown: LayoutSpec, name: str | None) -> None:
        store = self._layout_store
        if name is None or store is None:
            return
        self._on_layout_thread(
            partial(_save_named_layout, store, replace(shown, name=name)),
            self._set_status,
        )

    def on_menu_bar_open_layout_requested(
        self, message: MenuBar.OpenLayoutRequested
    ) -> None:
        """List the kept layouts, read off the event loop, in the open dialog."""
        store = self._layout_store
        if store is None:
            self._set_status(_LAYOUTS_UNAVAILABLE)
            return
        self._on_layout_thread(store.names, self._offer_layouts)

    def _offer_layouts(self, names: list[str]) -> None:
        self.push_screen(OpenLayoutScreen(names), self._after_open_dialog)

    def _after_open_dialog(self, choice: tuple[str, str] | None) -> None:
        """Open the layout the dialog named, or ask before deleting it."""
        store = self._layout_store
        if choice is None or store is None:
            return
        action, name = choice
        if action == "open":
            self._on_layout_thread(partial(store.load_named, name), self._open_layout)
            return
        prompt = f'Delete layout "{name}"? It cannot be restored.'
        self.push_screen(ConfirmScreen(prompt), partial(self._delete_layout, name))

    def _open_layout(self, layout: LayoutSpec | None) -> None:
        """Show a layout read from the store, or say it could not be opened.

        The workspace announces the change, so the layout is also saved as the last one
        by the handler every change goes through.
        """
        if layout is None:
            self._set_status(_NOT_OPENED)
            return
        try:
            self.workspace.apply(layout)
        except ValueError:
            logger.warning("a named workspace layout names a function not hosted")
            self._set_status(_NOT_OPENED)
            return
        self._follow_layout_in_selector()
        self._refresh()
        # The widget that had focus may be in a panel the new layout hides.
        key = self.workspace.active_key
        if key is not None:
            self.workspace.view(key).focus_primary()

    def _delete_layout(self, name: str, confirmed: bool | None) -> None:
        store = self._layout_store
        if not confirmed or store is None:
            return
        self._on_layout_thread(
            partial(_delete_named_layout, store, name), self._set_status
        )

    def _on_layout_thread(
        self, work: Callable[[], _Outcome], deliver: Callable[[_Outcome], None]
    ) -> None:
        """Run ``work`` on the layout thread and hand its result to ``deliver``.

        The event loop submits and returns: it never waits on the thread, because the
        thread may be stalled in the store, and the exit is the only place allowed to
        wait on it (:meth:`_save_layout_now`, with a bound). The result is posted from
        the layout thread and handled on the event loop.
        """

        def run() -> None:
            self._deliver_to_loop(deliver, work())

        with suppress(RuntimeError):  # the executor is shut down while quitting
            self._layout_io.submit(run)

    def _deliver_to_loop(
        self, deliver: Callable[[_Outcome], None], outcome: _Outcome
    ) -> None:
        """Hand ``outcome`` to ``deliver`` on the event loop, without waiting for it.

        Meant for the layout thread. Nothing is delivered, and nothing raised, once the
        app is gone.

        Args:
            deliver: Runs on the event loop with ``outcome``.
            outcome: What the layout thread produced.
        """
        # Never `call_from_thread` here: it waits for the loop, and the exit makes the
        # loop wait for this thread, so each would wait for the other until the bound.
        with suppress(RuntimeError):  # the app may be gone by now
            self.post_message(_LayoutDelivery(partial(deliver, outcome)))

    def on__layout_delivery(self, message: _LayoutDelivery) -> None:
        """Run what the layout thread handed over, now that the loop has reached it."""
        message.deliver()

    def refit_workspace(self, size: Size) -> None:
        """Fit the workspace's requested arrangement to a new terminal size.

        A no-op before the workspace is mounted, which a resize can precede.

        Args:
            size: The new terminal size in columns and rows.
        """
        try:
            workspace = self.workspace
        except NoMatches:
            return
        shown_before = workspace.visible_keys()
        workspace.refit(size.width, size.height)
        self._repaint_if_reshaped(shown_before)

    def on_workspace_changed(self, message: Workspace.Changed) -> None:
        """Keep the header in step with the workspace after it changed, and save it.

        Closing a panel of four narrows the request itself, so the layout selector has
        to follow. The echo of that assignment is not a pick: it is prevented, and the
        layout handler would ignore it anyway as it asks for what is already
        requested. The ticker label shows the workspace ticker. The layout now on screen
        is queued for the layout thread, and a view that is not one of the ten the host
        can reopen on is not remembered as the last one shown.
        """
        self._follow_layout_in_selector()
        self._follow_ticker_in_label()
        self._note_legacy_view()
        self._save_layout_soon()

    def exit(
        self,
        result: None = None,
        return_code: int = 0,
        message: RenderableType | None = None,
    ) -> None:
        """Exit the app after the layout is stored, as every exit the app takes does.

        The quit key, the host handoff and any other ``exit()`` pass through here while
        the workspace is still on screen, so the layout is read from it. This is the
        place the saved layout is made safe from the pool that ``launch`` closes the
        moment ``run`` returns.

        Args:
            result: Passed on to :meth:`textual.app.App.exit`.
            return_code: Passed on to :meth:`textual.app.App.exit`.
            message: Passed on to :meth:`textual.app.App.exit`.
        """
        self._save_layout_now()
        super().exit(result, return_code, message)

    def on_unmount(self) -> None:
        """Stop accepting layout work; what is queued still finishes in its thread.

        An exit that did not pass through :meth:`exit` (a crash) still waits, within the
        same bound, for the writes already queued.
        """
        self._save_layout_now()
        self._layout_io.shutdown(wait=False)

    def _start_layout_restore(self) -> None:
        """Read the saved layout off the event loop; the default shows meanwhile."""
        store = self._layout_store
        if store is None:
            return
        shown = self.workspace.snapshot()
        self._layout_seen = shown
        self._restore_baseline = shown
        with suppress(RuntimeError):  # the executor is shut down while quitting
            self._layout_io.submit(self._load_saved_layout, store)

    def _load_saved_layout(self, store: LayoutStore) -> None:
        """Read the last layout (layout thread), then hand it to the event loop."""
        self._deliver_to_loop(self._restore_layout, store.load_last())

    def _restore_layout(self, saved: LayoutSpec | None) -> None:
        """Show the layout that was read, unless there is none or the user has moved on.

        A panel the user opened while the store was being read stays: the saved layout
        is older than that choice. ``initial_view`` only decides which function is
        active: one already on screen is activated, any other takes the active panel's
        slot, as :meth:`~fund.tui.workspace.Workspace.show` does. With no preference the
        first panel is the active one.

        Args:
            saved: The layout read from the store, or ``None`` when none could be read.
        """
        baseline, self._restore_baseline = self._restore_baseline, None
        try:
            workspace = self.workspace
        except NoMatches:
            return
        if saved is None or workspace.snapshot() != baseline:
            return
        try:
            workspace.apply(saved)
        except ValueError:
            logger.warning("the saved workspace layout names a function not hosted")
            return
        # The selector's own mount-time message may still be queued; it is stale only
        # once the selector shows the restored arrangement, so follow it now rather than
        # when the change posted by `apply` is handled.
        self._follow_layout_in_selector()
        # What the store already holds: the change this posts must not write it back.
        self._layout_seen = workspace.snapshot()
        workspace.show(self._initial_view or saved.slots[0])
        self._note_legacy_view()
        self.call_after_refresh(self._paint_landing)

    def _save_layout_soon(self) -> None:
        """Queue the layout on screen for the layout thread, unless it is stored."""
        store = self._layout_store
        if store is None:
            return
        try:
            layout = self.workspace.snapshot()
        except NoMatches:
            return
        if layout == self._layout_seen:
            return
        self._layout_seen = layout
        with suppress(RuntimeError):  # the executor is shut down while quitting
            self._layout_io.submit(store.save_last, layout)

    def _save_layout_now(self) -> None:
        """Store the layout on screen and wait for the writes, before the cockpit exits.

        A layout the layout thread has not been given yet is queued, then the call waits
        until every queued write has run, so the store ends with the layout the user is
        looking at and the caller may close the store. The wait is bounded by
        :data:`_LAYOUT_FLUSH_SECONDS`; a store that fails or stalls is logged and
        skipped, never raised, because the exit must go ahead. It does this once: the
        handoff and the exit it ends in both call it, and a stalled store must cost one
        wait, not two. While the saved layout is still being read and nothing has been
        queued since startup, the default on screen is not written over it and nothing
        is waited for. A user who changed the layout and came back to the default has
        writes queued, and those are waited for. With the workspace already gone (the
        app is unmounting) there is nothing new to queue and only the writes already
        queued are waited for.
        """
        store = self._layout_store
        if store is None or self._layout_flushed:
            return
        self._layout_flushed = True
        layout = self._layout_on_screen()
        if self._is_untouched_default(layout):
            return
        try:
            if layout is not None and layout != self._layout_seen:
                self._layout_seen = layout
                self._layout_io.submit(store.save_last, layout)
            self._layout_io.submit(lambda: None).result(_LAYOUT_FLUSH_SECONDS)
        except Exception as error:
            logger.warning(
                "workspace layout not saved before exit (%s)", type(error).__name__
            )

    def _is_untouched_default(self, layout: LayoutSpec | None) -> bool:
        """Whether ``layout`` is the startup default and no write was queued since."""
        baseline = self._restore_baseline
        # Identity, not equality: after default -> other -> default the layout seen is
        # equal to the default again, yet both writes are queued and must be waited for.
        return (
            baseline is not None
            and layout == baseline
            and self._layout_seen is baseline
        )

    def _layout_on_screen(self) -> LayoutSpec | None:
        """The layout the workspace shows, or ``None`` once the workspace is gone."""
        try:
            return self.workspace.snapshot()
        except NoMatches:
            return None

    def _note_legacy_view(self) -> None:
        """Remember the active function when it is one of the ten legacy views.

        The handoff names a legacy view key, so while a later function is active the
        last legacy view shown stands in for it.
        """
        try:
            key = self.workspace.active_key
        except NoMatches:
            return
        if key in LEGACY_KEYS:
            self._last_legacy_view = key

    def _follow_layout_in_selector(self) -> None:
        try:
            select = self.query_one("#hdr-layout", Select)
            requested = self.workspace.snapshot().arrangement
        except NoMatches:
            return
        if select.value is not requested:
            with select.prevent(Select.Changed):
                select.value = requested

    def _follow_ticker_in_label(self) -> None:
        try:
            label = self.query_one("#hdr-ticker", Static)
            symbol = self.workspace.ticker
        except NoMatches:
            return
        label.update(ticker_text(symbol))

    def _repaint_if_reshaped(self, shown_before: tuple[str, ...]) -> None:
        """Repaint every visible view when the set of visible panels changed."""
        if self.workspace.visible_keys() != shown_before:
            self._refresh()
