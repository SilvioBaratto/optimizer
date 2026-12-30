"""The keys that change a saved list, on a list screen.

``c`` makes a list whatever is shown. The other keys work on the saved list on screen,
so with the holdings or a candidate as the source the rows are read-only and those keys,
and their chips, do nothing. The view only says which list and which row: the app asks
the user and writes.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, ClassVar, Protocol, cast

from textual.binding import Binding

from fund.tui._views.lab_view import LabView

if TYPE_CHECKING:
    from textual.binding import BindingType

    from fund.tui._views.lab_reads import LabRead
    from fund.tui.workspace import Workspace

__all__ = ["ListEditingShell", "ListEditingView"]

_NEEDS_A_LIST = frozenset(
    {"rename_list", "delete_list", "add_name", "add_linked", "remove_name"}
)


class ListEditingShell(Protocol):
    """What the editing keys need of the app."""

    @property
    def workspace(self) -> Workspace:
        """The workspace, whose ticker is the linked instrument."""
        ...

    def ask_new_list(self) -> None:
        """Ask for a name and save a new list."""
        ...

    def ask_rename_list(self, name: str) -> None:
        """Ask for a new name of a list."""
        ...

    def ask_delete_list(self, name: str) -> None:
        """Delete a list once confirmed."""
        ...

    def ask_add_name(self, name: str) -> None:
        """Search for an instrument to add to a list."""
        ...

    def add_to_list(self, name: str, ticker: str) -> None:
        """Put an instrument on a list."""
        ...

    def remove_from_list(self, name: str, ticker: str) -> None:
        """Take an instrument off a list."""
        ...


class ListEditingView(LabView):
    """A list screen whose keys change the saved list it shows.

    ``c`` new list, ``m`` rename, ``d`` delete (after a confirmation), ``plus`` add an
    instrument found by name or ticker, ``i`` add the instrument linked in the cockpit
    and ``minus`` take the row under the cursor off the list. A screen supplies
    :meth:`cursor_ticker`.
    """

    BINDINGS: ClassVar[list[BindingType]] = [
        Binding("c", "new_list", "New list"),
        Binding("m", "rename_list", "Rename"),
        Binding("d", "delete_list", "Delete"),
        Binding("plus", "add_name", "Add"),
        Binding("i", "add_linked", "Add selected"),
        Binding("minus", "remove_name", "Remove"),
    ]

    def cursor_ticker(self) -> str | None:
        """Return the instrument of the row under the cursor, ``None`` without one.

        Raises:
            NotImplementedError: A screen must supply it.
        """
        raise NotImplementedError

    def action_new_list(self) -> None:
        """Ask for the name of a new list."""
        self._editor.ask_new_list()

    def action_rename_list(self) -> None:
        """Ask for the new name of the list on screen."""
        name = self._shown_list()
        if name is not None:
            self._editor.ask_rename_list(name)

    def action_delete_list(self) -> None:
        """Ask whether to delete the list on screen."""
        name = self._shown_list()
        if name is not None:
            self._editor.ask_delete_list(name)

    def action_add_name(self) -> None:
        """Search for an instrument to add to the list on screen."""
        name = self._shown_list()
        if name is not None:
            self._editor.ask_add_name(name)

    def action_add_linked(self) -> None:
        """Add the instrument linked in the cockpit to the list on screen."""
        name, ticker = self._shown_list(), self._editor.workspace.ticker
        if name is not None and ticker is not None:
            self._editor.add_to_list(name, ticker)

    def action_remove_name(self) -> None:
        """Take the row under the cursor off the list on screen."""
        name, ticker = self._shown_list(), self.cursor_ticker()
        if name is not None and ticker is not None:
            self._editor.remove_from_list(name, ticker)

    def check_action(self, action: str, parameters: tuple[object, ...]) -> bool:
        """Say whether a key would do anything now, which greys out its chip."""
        if action not in _NEEDS_A_LIST:
            return super().check_action(action, parameters)
        if self._shown_list() is None:
            return False
        if action == "add_linked":
            return self._editor.workspace.ticker is not None
        return action != "remove_name" or self.cursor_ticker() is not None

    @property
    def _editor(self) -> ListEditingShell:
        return cast("ListEditingShell", self.app)

    def _shown_list(self) -> str | None:
        """The saved list on screen; ``None`` when the rows are not a list's."""
        lists = self._lab.instrument_lists
        if lists is None:
            return None
        held = cast("LabRead | None", self._held())
        # While the list is read again, the pick still says which one it is.
        shown = self.selection().source if held is None else held.source
        name = None if shown is None else shown.list_name
        return name if name in lists.names else None
