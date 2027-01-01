"""The optimiser rows and their results, which the screens that compute rows share.

Both live on the app, so two panels side by side show the same rows and a row is
computed once. The rows are read from and written to the store on the thread that keeps
the layout, never on the event loop, and never on a poll tick. A change is not a
``fund.actions`` action and is not audited. Results are never saved.
"""

from __future__ import annotations

from functools import cached_property, partial
from typing import TYPE_CHECKING

from fund.tui import row_store
from fund.tui._mixins.host import ShellHost

if TYPE_CHECKING:
    from collections.abc import Callable, Hashable

    from fund.opt_types import RowResult


class OptimiseMixin(ShellHost):
    """Mixed into :class:`~fund.tui.app.ShellApp`.

    Attributes:
        saved_rows: The rows as last read, or ``None`` before the first read has
            arrived. Its ``readable`` is ``False`` when they cannot be changed.
        rows_store_failed: Whether that is because the store cannot be reached,
            rather than because its record cannot be read.
    """

    saved_rows: row_store.SavedRows | None = None
    rows_store_failed: bool = False
    _rows_requested = False

    @cached_property
    def row_results(self) -> dict[Hashable, RowResult]:
        """What has been computed, by all it was computed from; a screen adds to it."""
        return {}

    def want_rows(self) -> None:
        """Read the rows unless they were already asked for."""
        if not self._rows_requested:
            self.read_rows()

    def read_rows(self) -> None:
        """Read the rows again; the screens follow when they arrive."""
        self._rows_requested = True
        store = getattr(self._persistence, "store", None)
        self._on_layout_thread(
            partial(row_store.read_saved_rows, store), self._hold_rows
        )

    def change_rows(
        self, change: Callable[[row_store.SavedRows], row_store.SavedRows]
    ) -> None:
        """Change the stored rows; the screens follow, and a refusal is notified.

        Args:
            change: Gives the rows wanted from the rows stored. It runs off the event
                loop, so it must not touch a widget.
        """
        self._rows_requested = True
        store = getattr(self._persistence, "store", None)
        self._on_layout_thread(
            partial(row_store.apply_row_change, store, change), self._after_row_change
        )

    def forget_results(self) -> None:
        """Drop everything computed, so that each row is computed again."""
        self.row_results.clear()

    def _after_row_change(self, outcome: row_store.RowsOutcome) -> None:
        self._hold_rows(outcome.saved)
        if outcome.refusal is not None and self.is_running:
            self.notify(outcome.refusal, severity="warning", markup=False)

    def _hold_rows(self, saved: row_store.SavedRows | None) -> None:
        if not self.is_running:
            return
        self.rows_store_failed = saved is None
        self.saved_rows = row_store.UNREADABLE_ROWS if saved is None else saved
        self._follow_lab()
