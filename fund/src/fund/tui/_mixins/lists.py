"""The saved lists and the choice the list screens share.

Both live on the app, so two panels side by side describe the same thing. The lists are
read from the store on the thread that keeps the layout, never on the event loop, and
never on a poll tick. The choice is never saved.
"""

from __future__ import annotations

from functools import partial
from typing import TYPE_CHECKING, Any

from fund.tui._mixins.host import ShellHost
from fund.tui._views.lab_model import LabSelection, SavedLists
from fund.tui._views.lab_view import LabView
from fund.tui.list_store import ListStore

if TYPE_CHECKING:
    import uuid


class ListsMixin(ShellHost):
    """Mixed into :class:`~fund.tui.app.ShellApp`.

    Attributes:
        lab_selection: What the list screens work on. A screen changes it with
            :meth:`choose_lab`.
        instrument_lists: The saved lists as last read, or ``None`` before the first
            read has arrived.
        last_list: The list picked last in this session, or ``None``.
    """

    lab_selection = LabSelection()
    instrument_lists: SavedLists | None = None
    last_list: str | None = None
    _lists_requested = False

    def want_instrument_lists(self) -> None:
        """Read the saved lists unless they were already asked for."""
        if not self._lists_requested:
            self.read_instrument_lists()

    def read_instrument_lists(self) -> None:
        """Read the saved lists again; the screens follow when they arrive."""
        self._lists_requested = True
        store = getattr(self._persistence, "store", None)
        self._on_layout_thread(partial(_read_lists, store), self._hold_lists)

    def choose_lab(self, selection: LabSelection) -> None:
        """Replace the shared choice and let every visible list screen follow it.

        Args:
            selection: The new choice; the current one changes nothing.
        """
        if selection == self.lab_selection:
            return
        self.lab_selection = selection
        if selection.source is not None and selection.source.list_name is not None:
            self.last_list = selection.source.list_name
        self._follow_lab()

    def _hold_lists(self, saved: SavedLists) -> None:
        if not self.is_running:
            return
        self.instrument_lists = saved
        self._follow_lab()

    def _follow_lab(self) -> None:
        for view in self._visible_views():
            if isinstance(view, LabView):
                view.update_analysis()

    def _set_portfolio(self, portfolio_id: uuid.UUID | None) -> None:
        """Focus ``portfolio_id``; its holdings are not the previous one's choice."""
        if portfolio_id != self._portfolio_id:
            self.lab_selection = self.lab_selection.for_new_portfolio()
        super()._set_portfolio(portfolio_id)


def _read_lists(store: Any) -> SavedLists:
    """Read every list; no store and a failed read both mean nothing is kept."""
    lists = None if store is None else ListStore(store).load_all()
    if lists is None:
        return SavedLists(readable=False)
    return SavedLists(lists)
