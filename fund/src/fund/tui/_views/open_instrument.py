"""The message a screen posts when the user picks an instrument listed on it.

A screen that lists other instruments, such as a fund's holdings or the lines of a
ticket, never reaches the workspace itself: it posts :class:`OpenInstrument` and the
workspace links the symbol and shows its description.

This module imports only Textual.
"""

from __future__ import annotations

from textual.message import Message

__all__ = ["OpenInstrument"]


class OpenInstrument(Message):
    """The user chose an instrument listed on a screen.

    Attributes:
        symbol: The Yahoo symbol of the chosen instrument.
        source: The function key of the screen that posted it, so the workspace can
            place the description beside it.
    """

    def __init__(self, symbol: str, source: str) -> None:
        """Ask for the instrument ``symbol`` to be opened.

        Args:
            symbol: The Yahoo symbol to link. The screen posts only a symbol that a
                listing in the universe carries.
            source: The function key of the posting screen.
        """
        super().__init__()
        self.symbol = symbol
        self.source = source
