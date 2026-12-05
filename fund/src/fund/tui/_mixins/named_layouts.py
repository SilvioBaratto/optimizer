"""The Layout menu's named layouts: keep the panels on screen, open one, delete one.

A named layout is a user-interface preference, kept in the LangGraph store beside the
last layout. Every read and write runs on the layout thread that
:class:`~fund.tui._mixins.workspace.WorkspaceMixin` owns, reached through
``_on_layout_thread``, and the outcome comes back to the event loop from there. None of
it passes through a ``fund.actions`` path or records an audit row.
"""

from __future__ import annotations

import logging
from dataclasses import replace
from functools import partial
from typing import TYPE_CHECKING

from fund.tui._mixins.host import ShellHost
from fund.tui.screens import ConfirmScreen
from fund.tui.workspace import (
    LayoutChoice,
    NameLayoutScreen,
    OpenLayoutScreen,
    clean_label,
)
from fund.tui.workspace.layout import NAME_CHARS
from fund.tui.workspace.store import MAX_NAMED_LAYOUTS

if TYPE_CHECKING:
    from fund.tui.workspace import LayoutSpec, LayoutStore, MenuBar

logger = logging.getLogger(__name__)

# Status lines of the Layout menu. A failed store is never described here: the user
# gets the outcome, and the log keeps the cause.
_LAYOUTS_UNAVAILABLE = "layouts are not available here"
_NOT_SAVED = "layout not saved"
_NOT_OPENED = "layout not opened"
_NOT_DELETED = "layout not deleted"
_LAYOUT_LIMIT = f"{_NOT_SAVED}: {MAX_NAMED_LAYOUTS} named layouts is the limit"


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


class NamedLayoutsMixin(ShellHost):
    """Keeps, opens and deletes the named layouts the menu bar's Layout menu offers.

    It answers the menu bar's Save layout and Open layout requests and runs each flow
    through its dialog, the confirmation of a delete and the layout store. Reading and
    writing the store is left to the layout thread of
    :class:`~fund.tui._mixins.workspace.WorkspaceMixin`. Mixed into
    :class:`~fund.tui.app.ShellApp`.
    """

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

    def _after_open_dialog(self, choice: tuple[LayoutChoice, str] | None) -> None:
        """Open the layout the dialog named, or ask before deleting it.

        Each choice is matched by name, so one that is neither does nothing instead of
        reaching the delete prompt.
        """
        store = self._layout_store
        if choice is None or store is None:
            return
        action, name = choice
        if action is LayoutChoice.OPEN:
            self._on_layout_thread(partial(store.load_named, name), self._open_layout)
        elif action is LayoutChoice.DELETE:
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
