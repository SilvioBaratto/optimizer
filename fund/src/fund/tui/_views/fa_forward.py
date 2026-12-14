"""The body of the FA forward modes: one block of lines for each stored table.

:class:`ForwardBody` is a scrolling column of ``Static`` widgets. The Estimates mode
fills five of them (the earnings and revenue consensus, growth, EPS trend and revisions)
and the Surprises mode two (the history and the earnings dates); the lines come from
:mod:`fund.tui._views.fa_forward_model`, which keeps every one inside the panel. The
body takes no focus: the screen that owns it keeps the keyboard and forwards the scroll
keys.

Every block is drawn with Rich markup interpretation off, so text that came from the
database stays literal. At module scope this imports only Textual and the stdlib, so
``import fund.tui.app`` stays light.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from textual.containers import VerticalScroll
from textual.widgets import Static

if TYPE_CHECKING:
    from collections.abc import Sequence

    from textual.app import ComposeResult

__all__ = ["BLOCK_COUNT", "ForwardBody"]

# The Estimates mode is the one with most blocks: earnings, revenue, growth, EPS trend
# and revisions.
BLOCK_COUNT = 5
_BLOCK_PREFIX = "fa-block-"


class ForwardBody(VerticalScroll):
    """The blocks of the Estimates or Surprises mode, scrolling under a pinned header.

    Attributes:
        block_texts: The text of each block shown, a headless-test hook.
    """

    DEFAULT_CSS = """
    ForwardBody { height: 1fr; display: none; }
    ForwardBody Static { height: auto; margin-bottom: 1; }
    """

    def __init__(self, **kwargs: Any) -> None:
        """Build a body of empty blocks that is hidden until a mode shows it.

        Args:
            **kwargs: Passed to the widget, such as ``id``.
        """
        super().__init__(can_focus=False, **kwargs)
        self.block_texts: tuple[str, ...] = ()
        self._blocks = [
            Static("", id=f"{_BLOCK_PREFIX}{index}", markup=False)
            for index in range(BLOCK_COUNT)
        ]

    def compose(self) -> ComposeResult:
        """Yield the empty blocks."""
        yield from self._blocks

    def show(self, blocks: Sequence[Sequence[str]], *, restart: bool = False) -> None:
        """Draw the blocks of a mode; the blocks it does not use are hidden.

        Args:
            blocks: The lines of each block, in the order they are drawn.
            restart: Whether to scroll back to the top, as a new mode or symbol does;
                a reload of the same blocks stays where the reader was.

        Raises:
            ValueError: More than :data:`BLOCK_COUNT` blocks.
        """
        if len(blocks) > BLOCK_COUNT:
            raise ValueError(f"a forward mode has at most {BLOCK_COUNT} blocks")
        self.block_texts = tuple("\n".join(lines) for lines in blocks)
        for index, widget in enumerate(self._blocks):
            used = index < len(self.block_texts)
            widget.update(self.block_texts[index] if used else "")
            widget.display = used
        if restart:
            self.scroll_home(animate=False)
