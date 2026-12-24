"""The theme chips of the TOP screen: one click target for each theme, and ``All``.

The chips are spans of one text laid out to the panel's width, so a chip is never split
over two lines and ten themes cost one widget. A click posts
:class:`ThemeChips.Chosen`; the chosen chip carries a mark, never colour alone.

At module scope this imports Textual, Rich, the stdlib and the screen's pure model.
"""

from __future__ import annotations

from typing import Any

from rich.style import Style
from rich.text import Text
from textual.message import Message
from textual.widgets import Static

from fund.tui._views.top_model import THEMES

__all__ = ["ThemeChips"]

_CHOSEN_MARK = "● "
_NO_MARK = "  "
_GAP = " "
_PICK_ACTION = "pick"
_CHIP_STYLE = Style(underline=True)
_CHOSEN_STYLE = Style(underline=True, bold=True)


class ThemeChips(Static):
    """The line of themes the headlines can be narrowed to."""

    class Chosen(Message):
        """The user clicked a chip.

        Attributes:
            theme: The stored theme name, ``None`` for every article.
        """

        def __init__(self, theme: str | None) -> None:
            super().__init__()
            self.theme = theme

    def __init__(self, **kwargs: Any) -> None:
        """Build an empty line.

        Args:
            **kwargs: Passed to the widget, such as ``id``.
        """
        super().__init__("", markup=False, **kwargs)

    def show(self, chosen: str | None, width: int) -> None:
        """Draw the chips with the chosen one marked.

        Args:
            chosen: The theme the screen is narrowed to, ``None`` for all.
            width: The width of a line; a chip that does not fit starts the next one.
        """
        line = Text()
        used = 0
        for position, choice in enumerate(THEMES):
            picked = choice.theme == chosen
            chip = f"{_CHOSEN_MARK if picked else _NO_MARK}{choice.chip}"
            if used and used + len(_GAP) + len(chip) > width:
                line.append("\n")
                used = 0
            elif used:
                line.append(_GAP)
                used += len(_GAP)
            style = _CHOSEN_STYLE if picked else _CHIP_STYLE
            click = Style(meta={"@click": f"{_PICK_ACTION}({position})"})
            line.append(chip, style=style + click)
            used += len(chip)
        self.update(line)

    def action_pick(self, position: int) -> None:
        """Tell the screen which chip was clicked.

        Args:
            position: The zero-based chip. One that is not on the line is ignored.
        """
        if 0 <= position < len(THEMES):
            self.post_message(self.Chosen(THEMES[position].theme))
