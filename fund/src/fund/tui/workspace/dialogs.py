"""The two dialogs of the Layout menu: name a layout to keep, and pick a kept one.

Both only collect a choice and dismiss with it; the shell keeps and reads nothing here.
Every name shown or returned is cleaned the way the layout store cleans it (control
characters removed, whitespace collapsed, cut to
:data:`~fund.tui.workspace.layout.NAME_CHARS`) and drawn as plain text, never markup.

Textual and the layout grammar only, so the package stays free of ``deepagents``,
``langgraph``, ``optimizer`` and ``skfolio`` (guard:
``test_import_workspace_is_light``).
"""

from __future__ import annotations

from enum import Enum
from typing import TYPE_CHECKING, ClassVar

from rich.text import Text
from textual.containers import Horizontal, Vertical
from textual.screen import ModalScreen
from textual.widgets import Button, Input, OptionList, Static
from textual.widgets.option_list import Option

from fund.tui.workspace.layout import NAME_CHARS, clean_label

if TYPE_CHECKING:
    from collections.abc import Sequence

    from textual.app import ComposeResult
    from textual.binding import BindingType

__all__ = ["LayoutChoice", "NameLayoutScreen", "OpenLayoutScreen"]

_NAME_REQUIRED = "⚠ a layout needs a name"
_NONE_SAVED = "no saved layouts"

_DIALOG_CSS = """
ModalScreen { align: center middle; }
.layout-dialog {
    width: 50; height: auto; max-height: 90%; padding: 1 2;
    border: thick $accent; background: $surface;
}
.layout-prompt { height: auto; padding-bottom: 1; }
.layout-error { height: auto; color: $error; }
.layout-list { height: auto; max-height: 12; }
.layout-actions { height: auto; align-horizontal: center; padding-top: 1; }
.layout-actions Button { margin: 0 1; }
"""


class NameLayoutScreen(ModalScreen[str | None]):
    """A modal asking for the name to keep the layout on screen under.

    The name field has focus when the dialog opens and ``Enter`` saves. A name that is
    empty once cleaned is refused where it was typed and the dialog stays open. Save
    dismisses the cleaned name; Cancel and ``Escape`` dismiss ``None``.
    """

    DEFAULT_CSS = _DIALOG_CSS

    AUTO_FOCUS: ClassVar[str | None] = "#layout-name"

    BINDINGS: ClassVar[list[BindingType]] = [("escape", "cancel", "Cancel")]

    def compose(self) -> ComposeResult:
        """Yield the prompt, the name field, its error line and Save | Cancel."""
        with Vertical(classes="layout-dialog"):
            yield Static("Name this layout", classes="layout-prompt", markup=False)
            yield Input(
                id="layout-name",
                placeholder="layout name",
                max_length=NAME_CHARS,
                compact=True,
            )
            yield Static("", id="layout-name-error", classes="layout-error")
            with Horizontal(classes="layout-actions"):
                yield Button("Save", variant="primary", id="layout-save")
                yield Button("Cancel", id="layout-cancel")

    def on_input_changed(self, event: Input.Changed) -> None:
        """Take the refusal off the screen as soon as the user types again."""
        self.query_one("#layout-name-error", Static).update("")

    def on_input_submitted(self, event: Input.Submitted) -> None:
        """``Enter`` in the field saves."""
        self._save()

    def on_button_pressed(self, event: Button.Pressed) -> None:
        """Save keeps the name; any other button cancels."""
        if event.button.id == "layout-save":
            self._save()
        else:
            self.dismiss(None)

    def action_cancel(self) -> None:
        """``Escape`` dismisses the dialog as a cancel."""
        self.dismiss(None)

    def _save(self) -> None:
        name = clean_label(self.query_one("#layout-name", Input).value, NAME_CHARS)
        if name:
            self.dismiss(name)
        else:
            self.query_one("#layout-name-error", Static).update(_NAME_REQUIRED)


class LayoutChoice(str, Enum):
    """What the open dialog was asked to do with the layout the user named."""

    OPEN = "open"
    DELETE = "delete"


class OpenLayoutScreen(ModalScreen[tuple[LayoutChoice, str] | None]):
    """A modal listing the kept layouts, to open one or delete one.

    ``Enter`` or Open dismisses ``(LayoutChoice.OPEN, name)`` for the highlighted
    layout, Delete dismisses ``(LayoutChoice.DELETE, name)`` and leaves the confirmation
    to the caller; Close and ``Escape`` dismiss ``None``. With nothing kept the dialog
    says so and offers only Close.

    Args:
        names: The names of the kept layouts. They are cleaned, and one that is empty
            once cleaned is not listed.
    """

    DEFAULT_CSS = _DIALOG_CSS

    BINDINGS: ClassVar[list[BindingType]] = [("escape", "cancel", "Cancel")]

    def __init__(self, names: Sequence[str]) -> None:
        super().__init__()
        cleaned = (clean_label(name, NAME_CHARS) for name in names)
        self._names = [name for name in cleaned if name]

    def compose(self) -> ComposeResult:
        """Yield the layouts (or the note that there are none) and the action row."""
        with Vertical(classes="layout-dialog"):
            yield Static("Open a saved layout", classes="layout-prompt", markup=False)
            if self._names:
                yield OptionList(
                    *(Option(Text(name)) for name in self._names),
                    id="layout-list",
                    classes="layout-list",
                    markup=False,
                )
            else:
                yield Static(_NONE_SAVED, id="layout-none", markup=False)
            with Horizontal(classes="layout-actions"):
                if self._names:
                    yield Button("Open", variant="primary", id="layout-open")
                    yield Button("Delete", variant="error", id="layout-delete")
                yield Button("Close", id="layout-close")

    def on_mount(self) -> None:
        """Put the keyboard on the list, or on Close when there is no list."""
        if not self._names:
            self.query_one("#layout-close", Button).focus()
            return
        layouts = self.query_one("#layout-list", OptionList)
        layouts.highlighted = 0
        layouts.focus()

    def on_option_list_option_selected(self, event: OptionList.OptionSelected) -> None:
        """``Enter`` or a click on a layout opens it."""
        event.stop()
        self.dismiss((LayoutChoice.OPEN, self._names[event.option_index]))

    def on_button_pressed(self, event: Button.Pressed) -> None:
        """Open and Delete name the highlighted layout; Close cancels."""
        if event.button.id == "layout-open":
            self._dismiss_with(LayoutChoice.OPEN)
        elif event.button.id == "layout-delete":
            self._dismiss_with(LayoutChoice.DELETE)
        else:
            self.dismiss(None)

    def action_cancel(self) -> None:
        """``Escape`` dismisses the dialog as a cancel."""
        self.dismiss(None)

    def _dismiss_with(self, choice: LayoutChoice) -> None:
        index = self.query_one("#layout-list", OptionList).highlighted
        if index is not None:
            self.dismiss((choice, self._names[index]))
