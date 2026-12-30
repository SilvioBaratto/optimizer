"""The action chips of a panel: buttons that name an action and nothing more.

A chip stands for one binding of the panel's function. It holds no logic of its own:
pressing it makes the panel ask the app to run the action by name, so the app's checks
and confirms apply exactly as they do for the key. Only Textual and the registry are
imported, which keeps ``fund.tui.workspace`` free of ``deepagents``, ``langgraph``,
``optimizer`` and ``skfolio``.
"""

from __future__ import annotations

import math
from collections.abc import Callable

from textual import events
from textual.app import ComposeResult
from textual.content import Content
from textual.widget import Widget
from textual.widgets import Button

from fund.tui.workspace.registry import ActionChip

# Two spaces keep the key readable as a separate word inside one button.
_HINT_SEPARATOR = "  "
# The button's own left and right padding, and the gap between neighbours.
_BUTTON_PADDING = 2
_GAP = 1


def chip_text(chip: ActionChip) -> str:
    """Return what a chip's button says: the label, then the key that does the same.

    Args:
        chip: The chip to describe.

    Returns:
        The label and the key hint, such as ``Approve  a``.
    """
    return f"{chip.label}{_HINT_SEPARATOR}{chip.key_hint}"


def wrap_shape(count: int, cell_width: int, available: int) -> tuple[int, int]:
    """Choose how many columns and rows ``count`` equal cells take in ``available``.

    Args:
        count: How many cells there are; at least one.
        cell_width: The narrowest a cell may be, gap excluded.
        available: The columns the grid may use.

    Returns:
        ``(columns, rows)``. The rows are the fewest that fit, and the columns are then
        spread evenly over them: six cells that fit four to a row sit three and three.
    """
    fitting = max(1, (available + _GAP) // (cell_width + _GAP))
    rows = math.ceil(count / fitting)
    return math.ceil(count / rows), rows


class ChipButton(Button):
    """A compact button that stands for one :class:`~fund.tui.workspace.ActionChip`.

    It refuses focus, as the title-bar buttons do: a click must not pull the keyboard
    out of the view the user is working in, and the Tab order stays what it was.

    Attributes:
        chip: The chip this button stands for.
    """

    def __init__(self, chip: ActionChip) -> None:
        """Build the button for ``chip``."""
        super().__init__(chip_text(chip), compact=True)
        self.chip = chip
        self.can_focus = False
        # A button's own line padding takes two columns the bar's cell width does not
        # count, and the key would wrap out of sight. The stylesheet refuses a zero.
        self.styles.line_pad = 0


class ChipBar(Widget):
    """The chips of one function, wrapped onto as many lines as the width needs.

    A line of buttons wider than the panel would hide the rest, and a side-by-side
    panel at 100 columns is only 50 wide. Wrapping keeps every chip on screen and
    reachable by mouse at any width, with no scrolling, and costs a line only where the
    row does not fit.
    """

    DEFAULT_CSS = """
    ChipBar {
        layout: grid;
        grid-size: 1;
        grid-columns: 1fr;
        grid-rows: 1;
        grid-gutter: 0 1;
        width: 100%;
        height: 1;
    }
    ChipBar > ChipButton {
        width: 100%;
        min-width: 0;
        height: 1;
        padding: 0 1;
    }
    """

    def __init__(self, chips: tuple[ActionChip, ...]) -> None:
        """Build one button per chip.

        Args:
            chips: The chips to show, in order; at least one.
        """
        super().__init__(id="panel-chips")
        self._buttons = tuple(ChipButton(chip) for chip in chips)
        self._cell_width = max(len(chip_text(chip)) for chip in chips) + _BUTTON_PADDING

    @property
    def buttons(self) -> tuple[ChipButton, ...]:
        """The buttons, in the order of the chips."""
        return self._buttons

    def compose(self) -> ComposeResult:
        """Yield the buttons."""
        yield from self._buttons

    def on_resize(self, event: events.Resize) -> None:
        """Wrap the buttons to the new width and take as many lines as that needs."""
        if event.size.width < 1:
            return
        columns, rows = wrap_shape(
            len(self._buttons), self._cell_width, event.size.width
        )
        if self.styles.grid_size_columns != columns:
            self.styles.grid_size_columns = columns
        if self.styles.height is None or self.styles.height.value != rows:
            self.styles.height = rows

    def sync(self, allowed: Callable[[ActionChip], bool], reason: str) -> None:
        """Grey out the chips whose action is not available, and say why.

        The label stays as it is: a disabled chip is told apart by its tooltip as well
        as its colour.

        Args:
            allowed: Whether the app would run the chip's action now.
            reason: The tooltip of a chip that is not allowed.
        """
        # Content, not a string: the reason can carry an exception's brackets, which
        # the tooltip would otherwise parse as markup.
        explanation = Content(reason)
        for button in self._buttons:
            usable = allowed(button.chip)
            button.disabled = not usable
            button.tooltip = None if usable else explanation
