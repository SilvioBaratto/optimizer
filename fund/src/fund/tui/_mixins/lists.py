"""The saved lists and the choice the list screens share.

Both live on the app, so two panels side by side describe the same thing. The lists are
read from and written to the store on the thread that keeps the layout, never on the
event loop, and never on a poll tick. A change is not a ``fund.actions`` action and is
not audited. The choice is never saved.
"""

from __future__ import annotations

from functools import partial
from types import MappingProxyType
from typing import TYPE_CHECKING

from fund.tui import list_changes
from fund.tui._mixins.host import ShellHost
from fund.tui._views.lab_model import LabSelection, SavedLists
from fund.tui._views.lab_view import LabView
from fund.tui.workspace.layout import NAME_CHARS, clean_label

if TYPE_CHECKING:
    import uuid
    from collections.abc import Callable, Mapping

    from fund.analysis_types import AnalysisSource
    from fund.lab_types import LabSource, View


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
    # Views typed on holdings or a candidate, by portfolio and source. They are
    # never written: a list's views are the only ones kept.
    _unsaved_views: Mapping[
        tuple[uuid.UUID | None, AnalysisSource | None], tuple[View, ...]
    ] = MappingProxyType({})

    def want_instrument_lists(self) -> None:
        """Read the saved lists unless they were already asked for."""
        if not self._lists_requested:
            self.read_instrument_lists()

    def read_instrument_lists(self) -> None:
        """Read the saved lists again; the screens follow when they arrive."""
        self._lists_requested = True
        store = getattr(self._persistence, "store", None)
        self._on_layout_thread(
            partial(list_changes.read_lists, store), self._hold_lists
        )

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

    def create_list(self, name: str) -> None:
        """Save an empty list and show it once it is saved.

        Args:
            name: What the user typed; a taken name is refused with a notification.
        """
        name = clean_label(name, NAME_CHARS)
        self._change_lists(
            partial(list_changes.create, name=name), partial(self._show_list, name)
        )

    def rename_list(self, old: str, new: str) -> None:
        """Rename the list on screen; the choice moves to the new name.

        Args:
            old: The list on screen.
            new: What the user typed; a taken name is refused with a notification.
        """
        new = clean_label(new, NAME_CHARS)
        self.choose_lab(self.lab_selection.pinning(old))
        self._change_lists(
            partial(list_changes.rename, old=old, new=new),
            partial(self._follow_rename, old, new),
        )

    def delete_list(self, name: str) -> None:
        """Delete the list on screen; the screens then ask for another to be picked.

        Args:
            name: The list on screen. The caller has asked the user first.
        """
        self.choose_lab(self.lab_selection.pinning(name))
        self._change_lists(partial(list_changes.delete, name=name))

    def add_to_list(self, name: str, ticker: str) -> None:
        """Put an instrument on the list on screen.

        Args:
            name: The list on screen.
            ticker: The instrument's Yahoo symbol.
        """
        self.choose_lab(self.lab_selection.pinning(name))
        self._change_lists(partial(list_changes.add, name=name, ticker=ticker))

    def remove_from_list(self, name: str, ticker: str) -> None:
        """Take an instrument off the list on screen.

        Args:
            name: The list on screen.
            ticker: The instrument to take off.
        """
        self.choose_lab(self.lab_selection.pinning(name))
        self._change_lists(partial(list_changes.remove, name=name, ticker=ticker))

    def views_of(self, source: LabSource) -> tuple[View, ...]:
        """Return the views typed on a source of the list screens.

        Args:
            source: A saved list, or the header portfolio's holdings or candidate.

        Returns:
            The views, in the order they were added.
        """
        if source.list_name is None:
            key = (self._portfolio_id, source.analysis)
            return self._unsaved_views.get(key, ())
        lists = self.instrument_lists
        return () if lists is None else lists.views_of(source.list_name)

    def add_view(self, source: LabSource, view: View) -> None:
        """Keep a view with its source; a list's views are saved with it.

        Args:
            source: What the view was typed on.
            view: The view; one the source already has is said to be there.
        """
        if source.list_name is not None:
            name = source.list_name
            self._change_lists(partial(list_changes.add_view, name=name, view=view))
        elif view in self.views_of(source):
            self.say_refusal(list_changes.VIEW_ALREADY_THERE)
        else:
            self._hold_views(source, (*self.views_of(source), view))

    def remove_view(self, source: LabSource, view: View) -> None:
        """Take a view off its source.

        Args:
            source: What the view was typed on.
            view: The view.
        """
        if source.list_name is not None:
            name = source.list_name
            self._change_lists(partial(list_changes.remove_view, name=name, view=view))
        else:
            others = tuple(each for each in self.views_of(source) if each != view)
            self._hold_views(source, others)

    def say_refusal(self, refusal: list_changes.Refusal) -> None:
        """Tell the user why a list was not changed.

        Args:
            refusal: What to say. A list name in it is never read as markup.
        """
        self.notify(refusal.sentence, severity=refusal.severity, markup=False)

    def _change_lists(
        self, change: list_changes.Change, saved_it: Callable[[], None] | None = None
    ) -> None:
        self._lists_requested = True
        store = getattr(self._persistence, "store", None)
        self._on_layout_thread(
            partial(list_changes.apply_change, store, change),
            partial(self._after_change, saved_it),
        )

    def _after_change(
        self,
        saved_it: Callable[[], None] | None,
        outcome: list_changes.ChangeOutcome,
    ) -> None:
        if not self.is_running:
            return
        self.instrument_lists = outcome.saved
        if outcome.refusal is not None:
            self.say_refusal(outcome.refusal)
        elif saved_it is not None:
            saved_it()
        self._follow_lab()

    def _hold_views(self, source: LabSource, views: tuple[View, ...]) -> None:
        key = (self._portfolio_id, source.analysis)
        self._unsaved_views = {**self._unsaved_views, key: views}
        self._follow_lab()

    def _show_list(self, name: str) -> None:
        self.choose_lab(self.lab_selection.with_list(name))

    def _follow_rename(self, old: str, new: str) -> None:
        if self.last_list == old:
            self.last_list = new
        self.choose_lab(self.lab_selection.following_rename(old, new))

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
