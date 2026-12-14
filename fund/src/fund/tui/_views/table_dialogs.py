"""The two dialogs of the TABLE grid: the filter to add, and the columns to show.

Both only collect a choice and dismiss with it; the grid decides what to do with it, and
the reader decides whether the table can answer a filter. Every column name drawn here
is text from the database's catalog and is shown literally, never parsed as markup.

At module scope this imports Textual, Rich, ``fund.text_safety`` and the pure table
modules, so ``import fund.tui.app`` stays light.
"""

from __future__ import annotations

from collections.abc import Callable, Collection, Sequence
from typing import Any, ClassVar

from portopt_db.table_browser import ColumnFilter, FilterOp
from rich.text import Text
from textual.app import ComposeResult
from textual.binding import BindingType
from textual.containers import Horizontal, Vertical, VerticalScroll
from textual.content import Content
from textual.screen import ModalScreen
from textual.widgets import Button, Checkbox, Input, Select, Static

from fund.text_safety import strip_control
from fund.tui._views.table_model import FilterOffer
from fund.tui._views.table_text import OP_WORDS

__all__ = ["ColumnChooserScreen", "FilterScreen"]

_COLUMN_ID = "table-filter-column"
_OPERATOR_ID = "table-filter-op"
_VALUE_ID = "table-filter-value"
_REASON_ID = "table-filter-reason"
_FILTER_APPLY_ID = "table-filter-apply"
_FILTER_CANCEL_ID = "table-filter-cancel"
_LIST_ID = "table-columns-list"
_ERROR_ID = "table-columns-error"
_CHOOSER_APPLY_ID = "table-columns-apply"
_CHOOSER_CANCEL_ID = "table-columns-cancel"

# Far more than any key, date or name a filter compares with; the bound only keeps a
# pasted file out of a bound parameter.
_VALUE_MAX_CHARS = 200
_NO_OPERATOR = "none offered"
_NONE_CHOSEN = "Keep at least one column."
# A table can have dozens of columns; past this the list scrolls, so that the buttons
# stay on a 24-row terminal.
_LIST_ROWS = 10

# A screen's own CSS is scoped under its class, so ``align`` must name the two screens:
# a bare ``ModalScreen`` selector matches nothing and the dialog opens in the corner.
# The title's gap is a margin, since padding in a one-row widget leaves no row to draw.
_DIALOG_CSS = f"""
FilterScreen, ColumnChooserScreen {{ align: center middle; }}
.table-dialog {{
    width: 60; max-width: 100%; height: auto; max-height: 100%; padding: 1 2;
    border: thick $accent; background: $surface;
}}
.table-dialog-title {{ height: 1; text-style: bold; margin-bottom: 1; }}
.table-dialog Select, .table-dialog Input {{ margin-bottom: 1; }}
.table-dialog-note {{ height: auto; color: $text-muted; }}
.table-dialog-error {{ height: auto; color: $error; }}
.table-dialog-actions {{ height: auto; align-horizontal: center; padding-top: 1; }}
.table-dialog-actions Button {{ margin: 0 1; }}
#{_LIST_ID} {{ height: auto; max-height: {_LIST_ROWS}; }}
"""


def _operator_options(ops: Sequence[FilterOp]) -> list[tuple[str, FilterOp | None]]:
    """The operator select's rows: the offered operators, or one row that says none."""
    return [(OP_WORDS[op], op) for op in ops] or [(_NO_OPERATOR, None)]


def _box_id(index: int) -> str:
    return f"table-column-{index}"


def _column_select(columns: Sequence[str]) -> Select[str]:
    # ``Text`` options: a column name is drawn as it is, not parsed as markup.
    return Select[str](
        [(Text(name), name) for name in columns],
        value=columns[0],
        allow_blank=False,
        compact=True,
        id=_COLUMN_ID,
    )


class FilterScreen(ModalScreen[ColumnFilter | None]):
    """A modal that builds one filter: a column, an operator and a value.

    The operators listed are those the table offers for the picked column. A column the
    table does not offer stays in the list, but picking it shows why and leaves Apply
    off. ``Is empty`` needs no value, so the value field is hidden for it. Apply, or
    ``Enter`` in the value field, dismisses the filter with the value exactly as typed;
    Cancel and ``Escape`` dismiss ``None``.

    Args:
        columns: The columns that may be picked, in table order; at least one.
        offer: Says what a column may be filtered with, as
            :meth:`~fund.tui._views.table_model.GridState.filter_offer` does.

    Raises:
        ValueError: If there is no column to pick.
    """

    DEFAULT_CSS = _DIALOG_CSS

    AUTO_FOCUS: ClassVar[str | None] = f"#{_COLUMN_ID}"

    BINDINGS: ClassVar[list[BindingType]] = [("escape", "cancel", "Cancel")]

    def __init__(
        self, columns: Sequence[str], offer: Callable[[str], FilterOffer]
    ) -> None:
        if not columns:
            raise ValueError("a filter needs at least one column to pick")
        super().__init__()
        self._columns = tuple(columns)
        self._offer = offer
        self._offered = offer(self._columns[0])

    def compose(self) -> ComposeResult:
        """Yield the three controls, the reason a column is off, and Apply | Cancel."""
        with Vertical(classes="table-dialog"):
            yield Static("Filter rows", classes="table-dialog-title", markup=False)
            yield _column_select(self._columns)
            yield Select[FilterOp | None](
                _operator_options(self._offered.ops),
                allow_blank=False,
                compact=True,
                disabled=not self._offered.ops,
                id=_OPERATOR_ID,
            )
            yield Input(
                placeholder="value",
                max_length=_VALUE_MAX_CHARS,
                compact=True,
                id=_VALUE_ID,
            )
            yield Static(
                strip_control(self._offered.reason or ""),
                classes="table-dialog-note",
                id=_REASON_ID,
                markup=False,
            )
            with Horizontal(classes="table-dialog-actions"):
                yield Button("Apply", variant="primary", id=_FILTER_APPLY_ID)
                yield Button("Cancel", id=_FILTER_CANCEL_ID)

    def on_mount(self) -> None:
        """Turn Apply off when the first column is not offered."""
        self._sync_controls()

    def on_select_changed(self, event: Select.Changed) -> None:
        """Re-list the operators on a new column; hide the value for ``Is empty``."""
        event.stop()
        if event.select.id == _COLUMN_ID and isinstance(event.value, str):
            self._show_column(event.value)
        self._sync_controls()

    def on_input_submitted(self, event: Input.Submitted) -> None:
        """``Enter`` in the value field applies the filter."""
        event.stop()
        self._apply()

    def on_button_pressed(self, event: Button.Pressed) -> None:
        """Apply returns the filter; any other button cancels."""
        event.stop()
        if event.button.id == _FILTER_APPLY_ID:
            self._apply()
        else:
            self.dismiss(None)

    def action_cancel(self) -> None:
        """``Escape`` dismisses the dialog as a cancel."""
        self.dismiss(None)

    def _show_column(self, column: str) -> None:
        self._offered = self._offer(column)
        operators = self.query_one(f"#{_OPERATOR_ID}", Select)
        operators.set_options(_operator_options(self._offered.ops))
        reason = strip_control(self._offered.reason or "")
        self.query_one(f"#{_REASON_ID}", Static).update(reason)

    def _chosen_operator(self) -> FilterOp | None:
        value: Any = self.query_one(f"#{_OPERATOR_ID}", Select).value
        return value if isinstance(value, FilterOp) else None

    def _sync_controls(self) -> None:
        offered = bool(self._offered.ops)
        self.query_one(f"#{_OPERATOR_ID}", Select).disabled = not offered
        self.query_one(f"#{_FILTER_APPLY_ID}", Button).disabled = not offered
        needs_value = self._chosen_operator() is not FilterOp.IS_NULL
        self.query_one(f"#{_VALUE_ID}", Input).display = offered and needs_value

    def _apply(self) -> None:
        operator = self._chosen_operator()
        column = self.query_one(f"#{_COLUMN_ID}", Select).value
        if operator is None or not isinstance(column, str):
            return
        value = (
            None
            if operator is FilterOp.IS_NULL
            else self.query_one(f"#{_VALUE_ID}", Input).value
        )
        self.dismiss(ColumnFilter(column, operator, value))


class ColumnChooserScreen(ModalScreen[tuple[str, ...] | None]):
    """A modal with a checkbox per column, to choose which columns the grid shows.

    Apply dismisses the checked columns in table order; at least one must stay checked,
    and the dialog says so and stays open otherwise. Cancel and ``Escape`` dismiss
    ``None``. A long list scrolls inside the dialog, so the buttons stay in view.

    Args:
        columns: The columns that may be chosen, in table order; at least one.
        chosen: The columns checked when the dialog opens.

    Raises:
        ValueError: If there is no column to choose.
    """

    DEFAULT_CSS = _DIALOG_CSS

    BINDINGS: ClassVar[list[BindingType]] = [("escape", "cancel", "Cancel")]

    def __init__(self, columns: Sequence[str], chosen: Collection[str]) -> None:
        if not columns:
            raise ValueError("a chooser needs at least one column to choose from")
        super().__init__()
        self._columns = tuple(columns)
        self._chosen = frozenset(chosen)

    def compose(self) -> ComposeResult:
        """Yield the checkboxes, the note for an empty choice, and Apply | Cancel."""
        with Vertical(classes="table-dialog"):
            yield Static("Columns to show", classes="table-dialog-title", markup=False)
            with VerticalScroll(id=_LIST_ID):
                for index, name in enumerate(self._columns):
                    yield Checkbox(
                        Content(strip_control(name)),
                        value=name in self._chosen,
                        compact=True,
                        id=_box_id(index),
                    )
            yield Static("", classes="table-dialog-error", id=_ERROR_ID, markup=False)
            with Horizontal(classes="table-dialog-actions"):
                yield Button("Apply", variant="primary", id=_CHOOSER_APPLY_ID)
                yield Button("Cancel", id=_CHOOSER_CANCEL_ID)

    def on_checkbox_changed(self, event: Checkbox.Changed) -> None:
        """Take the note off the screen as soon as the choice changes."""
        event.stop()
        self.query_one(f"#{_ERROR_ID}", Static).update("")

    def on_button_pressed(self, event: Button.Pressed) -> None:
        """Apply returns the checked columns; any other button cancels."""
        event.stop()
        if event.button.id != _CHOOSER_APPLY_ID:
            self.dismiss(None)
            return
        checked = self._checked()
        if checked:
            self.dismiss(checked)
        else:
            self.query_one(f"#{_ERROR_ID}", Static).update(_NONE_CHOSEN)

    def action_cancel(self) -> None:
        """``Escape`` dismisses the dialog as a cancel."""
        self.dismiss(None)

    def _checked(self) -> tuple[str, ...]:
        # By id: the hygiene guard reads a ``.query(`` call as an ORM one.
        return tuple(
            name
            for index, name in enumerate(self._columns)
            if self.query_one(f"#{_box_id(index)}", Checkbox).value
        )
