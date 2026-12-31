"""The keys that change the optimiser rows, on OPT.

``c`` adds a row, ``m`` or ``enter`` changes the one under the cursor, ``d`` removes it
after a confirmation and ``h`` puts the fund's four back. The source's own line is not a
row, so it can be neither changed nor removed. Every change goes through the app's
``change_rows``, which writes the rows record and nothing else.
"""

from __future__ import annotations

from dataclasses import replace
from functools import partial
from typing import TYPE_CHECKING, ClassVar, Protocol, cast

from textual.binding import Binding

from fund.opt_types import (
    LABEL_CHARS,
    MAX_ROWS,
    OptRow,
    restore_starting,
    starting_rows,
)
from fund.tui._views.anr_actions import one_line
from fund.tui._views.lab_view import LabView
from fund.tui._views.opt_dialogs import ChooseOptimiserScreen, RowFormScreen
from fund.tui._views.opt_form_model import OPTIMISER_NAMES, FormSource
from fund.tui.screens import ConfirmScreen

if TYPE_CHECKING:
    from collections.abc import Callable

    from textual.binding import BindingType

    from fund.opt_types import Optimiser
    from fund.tui.row_store import SavedRows

__all__ = ["RowEditingShell", "RowEditingView"]

_ROW_ACTIONS = frozenset({"add_row", "edit_row", "remove_row", "restore_rows"})
_NEEDS_A_ROW = frozenset({"edit_row", "remove_row"})
_FULL = f"At most {MAX_ROWS} rows: remove one to add another."
_NOT_ALL_FIT = (
    f"Not all of the fund's four fit in {MAX_ROWS} rows: "
    "remove a row and press h again."
)


class RowEditingShell(Protocol):
    """What the editing keys need of the app."""

    saved_rows: SavedRows | None

    def change_rows(self, change: Callable[[SavedRows], SavedRows]) -> None:
        """Change the stored rows."""
        ...


class RowEditingView(LabView):
    """A screen of optimiser rows whose keys change them.

    A screen supplies :meth:`form_source` and :meth:`row_under_cursor`.
    """

    BINDINGS: ClassVar[list[BindingType]] = [
        Binding("enter", "edit_row", "Edit", show=False),
        Binding("c", "add_row", "Add row"),
        Binding("m", "edit_row", "Edit"),
        Binding("d", "remove_row", "Remove"),
        Binding("h", "restore_rows", "The fund's four"),
    ]

    def form_source(self) -> FormSource | None:
        """Return what a row is typed against; ``None`` before the source is read.

        Raises:
            NotImplementedError: A screen must supply it.
        """
        raise NotImplementedError

    def row_under_cursor(self) -> tuple[int, OptRow] | None:
        """Return the place among the rows, and the row, of the line under the cursor.

        ``None`` when there is no line or it is not a row.

        Raises:
            NotImplementedError: A screen must supply it.
        """
        raise NotImplementedError

    def action_add_row(self) -> None:
        """Ask which optimiser, then for the new row's settings."""
        rows = self._changeable()
        if rows is None:
            return
        if len(rows) >= MAX_ROWS:
            self.app.notify(_FULL, severity="warning")
            return
        self.app.push_screen(ChooseOptimiserScreen(), self._type_new_row)

    def action_edit_row(self) -> None:
        """Ask for the new settings of the row under the cursor."""
        found = self.row_under_cursor()
        if self._changeable() is None or found is None:
            return
        place, row = found
        title = f"Row {place + 1} · {OPTIMISER_NAMES[row.optimiser]}"
        self._open_form(row, place, title, partial(self._keep, place, row))

    def action_remove_row(self) -> None:
        """Ask whether to remove the row under the cursor."""
        found = self.row_under_cursor()
        if self._changeable() is None or found is None:
            return
        place, row = found
        label = one_line(row.label, LABEL_CHARS)
        prompt = f"Remove row {place + 1}, {label}? Its settings are lost."
        self.app.push_screen(ConfirmScreen(prompt), partial(self._remove, place, row))

    def action_restore_rows(self) -> None:
        """Put back each of the fund's four rows that was removed or changed."""
        rows = self._changeable()
        if rows is None:
            return
        restored = restore_starting(rows)
        if any(row not in restored for row in starting_rows()):
            self.app.notify(_NOT_ALL_FIT, severity="warning")
        if restored != rows:
            self._editor.change_rows(_restored)

    def check_action(self, action: str, parameters: tuple[object, ...]) -> bool:
        """Say whether a key would do anything now, which greys out its chip."""
        if action not in _ROW_ACTIONS:
            return super().check_action(action, parameters)
        if self._changeable() is None or self.form_source() is None:
            return False
        return action not in _NEEDS_A_ROW or self.row_under_cursor() is not None

    def after_repaint(self) -> None:
        """Have the footer ask again which keys act."""
        # Textual composes it only when the focus moves, which is before the rows and
        # the source have been read.
        self.refresh_bindings()

    @property
    def _editor(self) -> RowEditingShell:
        return cast("RowEditingShell", self.app)

    def _changeable(self) -> tuple[OptRow, ...] | None:
        """Return the rows held; ``None`` when they cannot be changed."""
        saved = self._editor.saved_rows
        return None if saved is None or not saved.readable else saved.rows

    def _type_new_row(self, optimiser: Optimiser | None) -> None:
        if optimiser is None:
            return
        title = f"New row · {OPTIMISER_NAMES[optimiser]}"
        self._open_form(OptRow(optimiser, ""), None, title, self._append)

    def _open_form(
        self,
        row: OptRow,
        place: int | None,
        title: str,
        done: Callable[[OptRow | None], None],
    ) -> None:
        source, rows = self.form_source(), self._changeable()
        if source is None or rows is None:
            return
        others = [
            (str(number + 1), other)
            for number, other in enumerate(rows)
            if number != place
        ]
        self.app.push_screen(RowFormScreen(row, source, others, title=title), done)

    def _append(self, row: OptRow | None) -> None:
        if row is not None:
            self._editor.change_rows(partial(_appended, row))

    def _keep(self, place: int, old: OptRow, new: OptRow | None) -> None:
        if new is not None and new != old:
            self._editor.change_rows(partial(_replaced, place, old, (new,)))

    def _remove(self, place: int, row: OptRow, confirmed: bool | None) -> None:
        if confirmed:
            self._editor.change_rows(partial(_replaced, place, row, ()))


def _appended(row: OptRow, saved: SavedRows) -> SavedRows:
    return replace(saved, rows=(*saved.rows, row))


def _replaced(
    place: int, old: OptRow, new: tuple[OptRow, ...], saved: SavedRows
) -> SavedRows:
    """Put ``new`` where ``old`` is; raise when ``old`` is no longer among the rows."""
    rows = saved.rows
    # Two rows can be alike, so the place decides while it still holds the row.
    at = place if rows[place : place + 1] == (old,) else rows.index(old)
    return replace(saved, rows=(*rows[:at], *new, *rows[at + 1 :]))


def _restored(saved: SavedRows) -> SavedRows:
    return replace(saved, rows=restore_starting(saved.rows))
