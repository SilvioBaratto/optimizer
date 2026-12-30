"""The dialogs that edit a saved list: name one, and find an instrument to add.

A dialog only collects a choice and dismisses with it; it keeps and writes nothing. The
search runs on a worker thread after a short pause in typing, so the event loop never
queries, and an answer for words no longer in the field is dropped. What the user types
and what the search returns are cleaned of control characters and drawn as plain text,
never markup.

It lives outside ``fund.tui._views`` because it draws a hit as the command bar does, and
the views are imported while that package is still loading.
"""

from __future__ import annotations

import logging
from contextlib import suppress
from functools import partial
from typing import TYPE_CHECKING, ClassVar

from textual import work
from textual.binding import Binding
from textual.containers import Horizontal, Vertical
from textual.screen import ModalScreen
from textual.widgets import Button, Input, OptionList, Static
from textual.widgets.option_list import Option

from fund.tui.workspace.command import COMMAND_CHARS
from fund.tui.workspace.commandbar import (
    SEARCH_DEBOUNCE_SECONDS,
    hit_prompt,
    linked_symbol,
)
from fund.tui.workspace.layout import NAME_CHARS, clean_label

if TYPE_CHECKING:
    from collections.abc import Callable

    from portopt_db.ports import InstrumentHit
    from textual.app import ComposeResult
    from textual.binding import BindingType
    from textual.timer import Timer

    from fund.tui.workspace.commandbar import InstrumentSearch

__all__ = ["AddNameScreen", "NameListScreen"]

logger = logging.getLogger(__name__)

_HIT_LIMIT = 8
_SEARCH_GROUP = "list-name-search"

_NAME_REQUIRED = "⚠ a list needs a name"
_SEARCHING = "searching…"
_NO_MATCH = "nothing matched"
_SEARCH_FAILED = "instrument search failed"

_DIALOG_CSS = """
.list-edit-dialog {
    width: 72; max-width: 100%; height: auto; max-height: 100%; padding: 1 2;
    border: thick $accent; background: $surface;
}
.list-edit-prompt { height: auto; padding-bottom: 1; }
.list-edit-status { height: auto; color: $text-muted; }
.list-edit-actions { height: auto; align-horizontal: center; padding-top: 1; }
.list-edit-actions Button { margin: 0 1; }
"""


class NameListScreen(ModalScreen[str | None]):
    """A modal asking for the name of a list.

    ``Enter`` or Save dismisses the cleaned name; a name that is empty once cleaned is
    refused where it was typed. Cancel and ``Escape`` dismiss ``None``.

    Args:
        prompt: What the name is for.
        name: The name the field starts with, selected so that typing replaces it.
    """

    DEFAULT_CSS = "NameListScreen { align: center middle; }" + _DIALOG_CSS

    AUTO_FOCUS: ClassVar[str | None] = "#list-name"

    BINDINGS: ClassVar[list[BindingType]] = [("escape", "cancel", "Cancel")]

    def __init__(self, prompt: str, name: str = "") -> None:
        super().__init__()
        self._prompt = prompt
        self._name = name

    def compose(self) -> ComposeResult:
        """Yield the prompt, the name field, its error line and Save | Cancel."""
        with Vertical(classes="list-edit-dialog"):
            yield Static(self._prompt, classes="list-edit-prompt", markup=False)
            yield Input(
                self._name,
                id="list-name",
                placeholder="list name",
                max_length=NAME_CHARS,
                compact=True,
            )
            yield Static("", id="list-name-error", markup=False)
            with Horizontal(classes="list-edit-actions"):
                yield Button("Save", variant="primary", id="list-save")
                yield Button("Cancel", id="list-cancel")

    def on_input_changed(self, event: Input.Changed) -> None:
        """Take the refusal off the screen as soon as the user types again."""
        self.query_one("#list-name-error", Static).update("")

    def on_input_submitted(self, event: Input.Submitted) -> None:
        """``Enter`` in the field saves."""
        self._save()

    def on_button_pressed(self, event: Button.Pressed) -> None:
        """Save keeps the name; any other button cancels."""
        if event.button.id == "list-save":
            self._save()
        else:
            self.dismiss(None)

    def action_cancel(self) -> None:
        """``Escape`` dismisses the dialog as a cancel."""
        self.dismiss(None)

    def _save(self) -> None:
        name = clean_label(self.query_one("#list-name", Input).value, NAME_CHARS)
        if name:
            self.dismiss(name)
        else:
            self.query_one("#list-name-error", Static).update(_NAME_REQUIRED)


class AddNameScreen(ModalScreen[str | None]):
    """A modal that searches instruments by name or ticker, as the command bar does.

    ``Enter``, or a click on a hit, dismisses its Yahoo symbol. ``up`` and ``down``
    move between the hits. Cancel and ``Escape`` dismiss ``None``.

    Args:
        search: Called as ``search(query, limit)`` on a worker thread. It may raise:
            the dialog then says the search failed and stays usable.
        list_name: The list the instrument will be added to.
    """

    DEFAULT_CSS = (
        "AddNameScreen { align: center middle; }"
        + _DIALOG_CSS
        + "#add-hits { height: auto; max-height: 8; }"
    )

    AUTO_FOCUS: ClassVar[str | None] = "#add-query"

    BINDINGS: ClassVar[list[BindingType]] = [
        Binding("escape", "cancel", "Cancel"),
        Binding("down", "highlight_next", show=False),
        Binding("up", "highlight_previous", show=False),
    ]

    def __init__(self, search: InstrumentSearch, list_name: str) -> None:
        super().__init__()
        self._search = search
        self._list_name = list_name
        self._symbols: list[str] = []
        # Raised by every change of the words; an answer is applied only to its own.
        self._sequence = 0
        self._debounce: Timer | None = None

    def compose(self) -> ComposeResult:
        """Yield the prompt, the field, the hits, the status line and Cancel."""
        with Vertical(classes="list-edit-dialog"):
            yield Static(
                f'Add to "{self._list_name}"', classes="list-edit-prompt", markup=False
            )
            yield Input(
                id="add-query",
                placeholder="name or ticker",
                max_length=COMMAND_CHARS,
                compact=True,
            )
            yield OptionList(id="add-hits", markup=False)
            yield Static("", id="add-status", classes="list-edit-status", markup=False)
            with Horizontal(classes="list-edit-actions"):
                yield Button("Cancel", id="list-cancel")

    def on_input_changed(self, event: Input.Changed) -> None:
        """Forget the old hits and schedule a search for the new words."""
        self._sequence += 1
        if self._debounce is not None:
            self._debounce.stop()
        self._show_hits([])
        query = clean_label(event.value, COMMAND_CHARS)
        self._say(_SEARCHING if query else "")
        if query:
            self._debounce = self.set_timer(
                SEARCH_DEBOUNCE_SECONDS,
                partial(self._run_search, self._sequence, query),
            )

    def on_input_submitted(self, event: Input.Submitted) -> None:
        """``Enter`` chooses the highlighted hit; without one it does nothing."""
        highlighted = self.query_one(OptionList).highlighted
        if highlighted is not None:
            self.dismiss(self._symbols[highlighted])

    def on_option_list_option_selected(self, event: OptionList.OptionSelected) -> None:
        """A click on a hit chooses it."""
        event.stop()
        self.dismiss(self._symbols[event.option_index])

    def on_button_pressed(self, event: Button.Pressed) -> None:
        """Cancel."""
        self.dismiss(None)

    def action_cancel(self) -> None:
        """``Escape`` dismisses the dialog as a cancel."""
        self.dismiss(None)

    def action_highlight_next(self) -> None:
        """Move the highlight down one hit."""
        self.query_one(OptionList).action_cursor_down()

    def action_highlight_previous(self) -> None:
        """Move the highlight up one hit."""
        self.query_one(OptionList).action_cursor_up()

    @work(thread=True, group=_SEARCH_GROUP, exclusive=True)
    def _run_search(self, sequence: int, query: str) -> None:
        # Only the class is logged: a database error can carry connection details.
        try:
            hits = self._search(query, _HIT_LIMIT)
        except Exception as error:
            logger.warning("instrument search failed (%s)", type(error).__name__)
            self._deliver(self._search_failed, sequence)
            return
        self._deliver(self._apply_hits, sequence, hits)

    def _deliver(self, callback: Callable[..., None], *args: object) -> None:
        # The loop is gone once the app has exited while a query was still running.
        with suppress(RuntimeError):
            self.app.call_from_thread(callback, *args)

    def _apply_hits(self, sequence: int, hits: list[InstrumentHit]) -> None:
        if not self._still_asked(sequence):
            return
        self._show_hits([hit for hit in hits[:_HIT_LIMIT] if linked_symbol(hit)])
        self._say("" if self._symbols else _NO_MATCH)

    def _search_failed(self, sequence: int) -> None:
        if self._still_asked(sequence):
            self._say(_SEARCH_FAILED)

    def _still_asked(self, sequence: int) -> bool:
        # A dialog that was dismissed has no widgets left to paint.
        return self.is_attached and sequence == self._sequence

    def _show_hits(self, hits: list[InstrumentHit]) -> None:
        self._symbols = [linked_symbol(hit) for hit in hits]
        options = self.query_one(OptionList)
        options.clear_options()
        options.add_options([Option(hit_prompt(hit)) for hit in hits])
        options.highlighted = 0 if hits else None

    def _say(self, sentence: str) -> None:
        self.query_one("#add-status", Static).update(sentence)
