"""The shell's workspace: header layout selector, ticker label, size refit and memory.

The workspace layout is a user-interface preference, so it is kept in the LangGraph
store as the Ask history is: every read and write runs on the one ``_layout_io``
thread, never on the event loop, and passes through no ``fund.actions`` path or audit
row.
"""

from __future__ import annotations

import logging
from contextlib import suppress
from typing import TYPE_CHECKING

from textual.css.query import NoMatches
from textual.widgets import Select, Static

from fund.tui._mixins.host import ShellHost
from fund.tui.workspace import LEGACY_KEYS, Arrangement, Workspace

if TYPE_CHECKING:
    from rich.console import RenderableType
    from textual.geometry import Size

    from fund.tui.workspace import LayoutSpec, LayoutStore

logger = logging.getLogger(__name__)

# The host reopens the terminal right after the cockpit exits, so a store that stalls
# must not hold the user at a frozen screen: the save is given up after this long.
_LAYOUT_FLUSH_SECONDS = 2.0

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
        workspace = self.workspace
        shown_before = workspace.visible_keys()
        workspace.set_arrangement(
            event.value, width=self.size.width, height=self.size.height
        )
        self._repaint_if_reshaped(shown_before)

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
        saved = store.load_last()
        with suppress(RuntimeError):  # the app may be gone by now
            self.call_from_thread(self._restore_layout, saved)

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
        wait, not two. While the saved layout is still being read and the user has
        changed nothing, the default on screen is not written over it. With the
        workspace already gone (the app is unmounting) there is nothing new to queue and
        only the writes already queued are waited for.
        """
        store = self._layout_store
        if store is None or self._layout_flushed:
            return
        self._layout_flushed = True
        layout = self._layout_on_screen()
        if layout is not None and layout == self._restore_baseline:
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
