"""The command bar: one line that opens a function, points at an instrument, or both.

The user types ``decisions``, ``NVDA`` or ``NVDA decisions`` and picks from a list that
shows the matching functions first, then the matching instruments. Function suggestions
come from the registry and appear on every keystroke. Instruments come from a search the
shell injects; it runs on a worker thread after a short pause in typing, so the event
loop never queries, and an answer that arrives after the text has changed is dropped.

The bar only reports a choice (:class:`CommandBar.FunctionChosen`,
:class:`CommandBar.InstrumentChosen`); the shell decides what that changes. It reads and
writes nothing itself. Everything it shows from the store is untrusted: control
characters are removed, each field is cut, and the text is drawn as plain text, never as
markup.

Textual and the workspace grammar only; the instrument type is imported for the checker
alone, so the package stays free of ``deepagents``, ``langgraph``, ``optimizer`` and
``skfolio`` (guard: ``test_import_workspace_is_light``).
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from contextlib import suppress
from dataclasses import dataclass
from functools import partial
from typing import TYPE_CHECKING, ClassVar

from rich.text import Text
from textual import work
from textual.app import ComposeResult
from textual.binding import Binding
from textual.containers import Vertical
from textual.message import Message
from textual.timer import Timer
from textual.widgets import Input, OptionList
from textual.widgets.option_list import Option

from fund.tui.workspace.command import COMMAND_CHARS, parse_command, suggest_functions
from fund.tui.workspace.layout import TICKER_CHARS, clean_label
from fund.tui.workspace.registry import FunctionSpec

if TYPE_CHECKING:
    from portopt_db.ports import InstrumentHit
    from textual import events
    from textual.binding import BindingType

    InstrumentSearch = Callable[[str, int], list[InstrumentHit]]

__all__ = ["SEARCH_DEBOUNCE_SECONDS", "CommandBar", "hit_prompt", "linked_symbol"]

logger = logging.getLogger(__name__)

# Long enough that a burst of keystrokes costs one query, short enough to feel live.
SEARCH_DEBOUNCE_SECONDS = 0.15
_HIT_LIMIT = 8
_SEARCH_GROUP = "command-bar-search"

_NAME_CHARS = 60
_EXCHANGE_CHARS = 24
_GROUP_CHARS = 24
_TYPE_CHARS = 16
_FIELD_GAP = "  "

_PLACEHOLDER = "Command: function, instrument or both (/)"
_NO_MATCH = "nothing matched"
_STILL_SEARCHING = "still searching"
_SEARCH_FAILED = "instrument search failed"


@dataclass(frozen=True)
class _Choice:
    """One selectable row: a function, an instrument, or a function on an instrument."""

    function: FunctionSpec | None = None
    hit: InstrumentHit | None = None

    def prompt(self) -> Text:
        """Draw the row as plain text, so nothing in it is read as markup."""
        if self.function is not None and self.hit is not None:
            return _combined_prompt(self.function, self.hit)
        if self.function is not None:
            return _function_prompt(self.function)
        if self.hit is not None:
            return hit_prompt(self.hit)
        return Text()


class _Suggestions(OptionList, can_focus=False):
    """The suggestion list. It never takes focus, so the input keeps the keyboard."""


def _function_prompt(function: FunctionSpec) -> Text:
    title = clean_label(function.title, _NAME_CHARS)
    group = clean_label(function.group, _GROUP_CHARS)
    return Text.assemble(
        (clean_label(function.code, _NAME_CHARS), "bold"),
        _FIELD_GAP,
        title,
        _FIELD_GAP,
        (f"({group})", "dim"),
    )


def linked_symbol(hit: InstrumentHit) -> str:
    """Return the symbol that stands for ``hit`` once it is chosen, cleaned.

    The Yahoo symbol, because the charts and the market reads key on it and the
    exchange-native ticker alone does not tell the listings of one ticker apart. A row
    with no Yahoo symbol, or none left after cleaning, gives its ticker.

    Args:
        hit: One listing a search found.

    Returns:
        The symbol, empty only when both are empty once cleaned.
    """
    return clean_label(hit.yfinance_ticker, TICKER_CHARS) or clean_label(
        hit.ticker, TICKER_CHARS
    )


def hit_prompt(hit: InstrumentHit) -> Text:
    """Draw one found listing as a row of plain text.

    Args:
        hit: One listing a search found; nothing in it is read as markup.

    Returns:
        The ticker, the Yahoo symbol when it differs, the name, exchange and type.
    """
    ticker = clean_label(hit.ticker, TICKER_CHARS)
    text = Text(ticker, style="bold")
    yahoo_symbol = clean_label(hit.yfinance_ticker, TICKER_CHARS)
    if yahoo_symbol and yahoo_symbol != ticker:
        text.append(_FIELD_GAP)
        text.append(yahoo_symbol, style="dim")
    details = (
        (hit.name, _NAME_CHARS),
        (hit.exchange, _EXCHANGE_CHARS),
        (hit.instrument_type, _TYPE_CHARS),
    )
    for value, limit in details:
        cleaned = clean_label(value, limit)
        if cleaned:
            text.append(f"{_FIELD_GAP}{cleaned}")
    return text


def _combined_prompt(function: FunctionSpec, hit: InstrumentHit) -> Text:
    return Text.assemble(
        "Open ",
        (clean_label(function.title, _NAME_CHARS), "bold"),
        " on ",
        (linked_symbol(hit), "bold"),
    )


def _suggested_functions(text: str) -> tuple[FunctionSpec, ...]:
    """The functions the text could mean, falling back to its last word.

    ``NVDA dec`` names no function as a whole, but its last word is the start of one.
    """
    found = suggest_functions(text)
    words = clean_label(text, COMMAND_CHARS).split()
    if not found and len(words) > 1:
        return suggest_functions(words[-1])
    return found


class CommandBar(Vertical):
    """A one-row input over a list of function and instrument suggestions.

    The list floats over the workspace instead of pushing it down, so the panels do
    not jump while the user types. It is hidden while there is nothing to pick or the
    input does not have focus. ``Enter`` or a click chooses; ``Up`` and ``Down`` move
    the highlight; ``Escape`` clears the text and gives focus back.
    """

    DEFAULT_CSS = """
    CommandBar {
        height: 1;
    }
    CommandBar > Input {
        width: 1fr;
    }
    CommandBar > #cmd-suggestions {
        display: none;
        width: 1fr;
        max-height: 12;
        overlay: screen;
        constrain: none inside;
    }
    """

    BINDINGS: ClassVar[list[BindingType]] = [
        Binding("escape", "clear_bar", "Clear"),
        Binding("down", "highlight_next", show=False),
        Binding("up", "highlight_previous", show=False),
    ]

    class FunctionChosen(Message):
        """The user chose a function to open.

        Attributes:
            spec: The function chosen.
        """

        def __init__(self, spec: FunctionSpec) -> None:
            super().__init__()
            self.spec = spec

    class InstrumentChosen(Message):
        """The user chose an instrument to point the workspace at.

        A choice of a function on an instrument posts this before
        :class:`FunctionChosen`, so the panel opens already pointed at it.

        Attributes:
            hit: The instrument chosen, as the search returned it.
        """

        def __init__(self, hit: InstrumentHit) -> None:
            super().__init__()
            self.hit = hit

        @property
        def symbol(self) -> str:
            """The cleaned symbol to link: the Yahoo symbol, else the ticker."""
            return linked_symbol(self.hit)

    class Dismissed(Message):
        """The user cleared the bar with ``Escape`` and focus should go back."""

    class Notice(Message):
        """The bar has something to tell the user, for the status line.

        Attributes:
            text: A short plain sentence with no technical detail.
        """

        def __init__(self, text: str) -> None:
            super().__init__()
            self.text = text

    def __init__(self, search: InstrumentSearch, *, id: str | None = None) -> None:
        """Build the bar around an instrument search.

        Args:
            search: Called as ``search(query, limit)`` on a worker thread; returns at
                most ``limit`` instruments matching ``query``. It may raise: the bar
                then reports a failed search and stays usable.
            id: DOM id of the bar.
        """
        super().__init__(id=id)
        self._search = search
        self._input = Input(
            id="cmd-input",
            placeholder=_PLACEHOLDER,
            max_length=COMMAND_CHARS,
            select_on_focus=False,
            compact=True,
        )
        self._list = _Suggestions(id="cmd-suggestions", markup=False)
        self._choices: list[_Choice] = []
        self._hits: list[InstrumentHit] = []
        # Raised by every change of the text; an answer is applied only to the text it
        # was asked for.
        self._sequence = 0
        self._searching = False
        self._debounce: Timer | None = None

    def compose(self) -> ComposeResult:
        """Yield the input and the suggestion list."""
        yield self._input
        yield self._list

    def focus_input(self) -> None:
        """Give the keyboard to the input, keeping any text already typed."""
        self._input.focus()

    def on_input_changed(self, event: Input.Changed) -> None:
        """Show the matching functions at once and schedule the instrument search."""
        event.stop()
        self._invalidate_search()
        self._rebuild(event.value)
        query = parse_command(event.value).query
        if query:
            self._searching = True
            self._debounce = self.set_timer(
                SEARCH_DEBOUNCE_SECONDS,
                partial(self._run_search, self._sequence, query),
            )

    def on_input_submitted(self, event: Input.Submitted) -> None:
        """Choose the highlighted row, or say why there is none."""
        event.stop()
        index = self._list.highlighted
        if index is None:
            self.post_message(
                self.Notice(_STILL_SEARCHING if self._searching else _NO_MATCH)
            )
            return
        self._choose(self._choices[index])

    def on_option_list_option_selected(self, event: OptionList.OptionSelected) -> None:
        """Choose the row that was clicked."""
        event.stop()
        self._choose(self._choices[event.option_index])

    def on_descendant_focus(self, event: events.DescendantFocus) -> None:
        """Show the list again once the input has the keyboard."""
        self._sync_visibility()

    def on_descendant_blur(self, event: events.DescendantBlur) -> None:
        """Hide the list while the keyboard is elsewhere; the text stays."""
        self._sync_visibility()

    def action_clear_bar(self) -> None:
        """Clear the text, hide the list and ask the shell to return focus."""
        self._reset()
        self.post_message(self.Dismissed())

    def action_highlight_next(self) -> None:
        """Move the highlight down one row."""
        self._list.action_cursor_down()

    def action_highlight_previous(self) -> None:
        """Move the highlight up one row."""
        self._list.action_cursor_up()

    @work(thread=True, group=_SEARCH_GROUP, exclusive=True)
    def _run_search(self, sequence: int, query: str) -> None:
        """Query the store off the event loop and hand the answer back to it.

        Only the exception class is logged: the message of a database error can carry
        connection details, and the user sees a fixed sentence.
        """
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
        if sequence != self._sequence:
            return
        self._searching = False
        self._hits = [
            hit for hit in hits[:_HIT_LIMIT] if clean_label(hit.ticker, TICKER_CHARS)
        ]
        self._rebuild(self._input.value)

    def _search_failed(self, sequence: int) -> None:
        if sequence != self._sequence:
            return
        self._searching = False
        self.post_message(self.Notice(_SEARCH_FAILED))

    def _invalidate_search(self) -> None:
        """Forget the instruments and make every answer still on its way stale."""
        self._sequence += 1
        self._hits = []
        self._searching = False
        if self._debounce is not None:
            self._debounce.stop()
            self._debounce = None
        self.workers.cancel_group(self, _SEARCH_GROUP)

    def _reset(self) -> None:
        self._invalidate_search()
        with self._input.prevent(Input.Changed):
            self._input.value = ""
        self._rebuild("")

    def _choose(self, choice: _Choice) -> None:
        self._reset()
        if choice.hit is not None:
            self.post_message(self.InstrumentChosen(choice.hit))
        if choice.function is not None:
            self.post_message(self.FunctionChosen(choice.function))

    def _rebuild(self, text: str) -> None:
        """Rebuild the rows: the combined one, then functions, then instruments."""
        parsed = parse_command(text)
        choices: list[_Choice] = []
        if parsed.function is not None and self._hits:
            choices.append(_Choice(parsed.function, self._hits[0]))
        choices.extend(_Choice(function=found) for found in _suggested_functions(text))
        choices.extend(_Choice(hit=hit) for hit in self._hits)
        self._choices = choices
        self._list.clear_options()
        self._list.add_options([Option(choice.prompt()) for choice in choices])
        self._list.highlighted = 0 if choices else None
        self._sync_visibility()

    def _sync_visibility(self) -> None:
        self._list.display = bool(self._choices) and self._input.has_focus
