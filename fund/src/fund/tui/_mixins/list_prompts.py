"""What the user is asked before a saved list is changed.

LIST's editing keys land here: a dialog collects a name, an instrument or a
confirmation, and the change is then made by
:class:`~fund.tui._mixins.lists.ListsMixin`.
"""

from __future__ import annotations

from functools import partial

from fund.lab_types import MAX_LIST_NAMES
from fund.tui._mixins.lists import ListsMixin
from fund.tui.list_changes import full_list
from fund.tui.list_edit_dialogs import AddNameScreen, NameListScreen
from fund.tui.screens import ConfirmScreen


class ListPromptsMixin(ListsMixin):
    """The dialogs before a change to a saved list. Mixed into ``ShellApp``."""

    def ask_new_list(self) -> None:
        """Ask for the name of a new list, then save it."""
        self.push_screen(NameListScreen("Name the new list"), self._new_list_named)

    def ask_rename_list(self, name: str) -> None:
        """Ask for the new name of the list on screen, then rename it.

        Args:
            name: The list on screen.
        """
        self.push_screen(
            NameListScreen("Rename the list", name), partial(self._renamed, name)
        )

    def ask_delete_list(self, name: str) -> None:
        """Delete the list on screen once the user confirms it.

        Args:
            name: The list on screen.
        """
        prompt = (
            f'Delete list "{name}" and the views kept with it? It cannot be restored.'
        )
        self.push_screen(ConfirmScreen(prompt), partial(self._delete_answered, name))

    def ask_add_name(self, name: str) -> None:
        """Search for an instrument and add it to the list on screen.

        A full list is said to be full and nothing is searched for.

        Args:
            name: The list on screen.
        """
        lists = self.instrument_lists
        held = () if lists is None else lists.tickers_of(name) or ()
        if len(held) >= MAX_LIST_NAMES:
            self.say_refusal(full_list(name))
            return
        self.push_screen(
            AddNameScreen(self._instrument_search, name),
            partial(self._instrument_found, name),
        )

    def _new_list_named(self, name: str | None) -> None:
        if name is not None:
            self.create_list(name)

    def _renamed(self, old: str, new: str | None) -> None:
        if new is not None:
            self.rename_list(old, new)

    def _delete_answered(self, name: str, confirmed: bool | None) -> None:
        if confirmed:
            self.delete_list(name)

    def _instrument_found(self, name: str, ticker: str | None) -> None:
        if ticker is not None:
            self.add_to_list(name, ticker)
