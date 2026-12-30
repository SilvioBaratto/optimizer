"""The dialogs of the screens that work on saved lists.

A dialog only collects a choice and dismisses with it; it reads and keeps nothing. Every
name shown is stripped of control characters and drawn as plain text, never markup.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, ClassVar

from rich.text import Text
from textual.containers import Vertical
from textual.screen import ModalScreen
from textual.widgets import Button, OptionList, Static
from textual.widgets.option_list import Option

from fund.text_safety import strip_control

if TYPE_CHECKING:
    from collections.abc import Sequence

    from textual.app import ComposeResult
    from textual.binding import BindingType

__all__ = ["ChooseListScreen"]


class ChooseListScreen(ModalScreen[str | None]):
    """A modal listing the saved lists, to pick the one the screens work on.

    ``Enter`` or a click on a list dismisses its name; Cancel and ``Escape`` dismiss
    ``None``.

    Args:
        names: The names of the saved lists, at least one.
    """

    DEFAULT_CSS = """
    ChooseListScreen { align: center middle; }
    .list-dialog {
        width: 50; height: auto; max-height: 90%; padding: 1 2;
        border: thick $accent; background: $surface;
    }
    .list-prompt { height: auto; padding-bottom: 1; }
    .list-choices { height: auto; max-height: 12; }
    .list-dialog Button { margin-top: 1; }
    """

    BINDINGS: ClassVar[list[BindingType]] = [("escape", "cancel", "Cancel")]

    def __init__(self, names: Sequence[str]) -> None:
        super().__init__()
        self._names = tuple(names)

    def compose(self) -> ComposeResult:
        """Yield the prompt, the lists and Cancel."""
        with Vertical(classes="list-dialog"):
            yield Static("Pick a list", classes="list-prompt", markup=False)
            yield OptionList(
                *(Option(Text(strip_control(name))) for name in self._names),
                classes="list-choices",
                markup=False,
            )
            yield Button("Cancel")

    def on_mount(self) -> None:
        """Put the keyboard on the first list."""
        choices = self.query_one(OptionList)
        choices.highlighted = 0
        choices.focus()

    def on_option_list_option_selected(self, event: OptionList.OptionSelected) -> None:
        """Dismiss with the list that was chosen."""
        event.stop()
        self.dismiss(self._names[event.option_index])

    def on_button_pressed(self, event: Button.Pressed) -> None:
        """Cancel."""
        self.dismiss(None)

    def action_cancel(self) -> None:
        """``Escape`` dismisses the dialog as a cancel."""
        self.dismiss(None)
