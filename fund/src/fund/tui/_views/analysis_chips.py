"""The source and window chips of the RISK and PORT screens.

The chips are spans of one text laid out to the panel's width, so a chip is never split
over two lines and a narrow panel wraps them. The chosen chip carries a mark and a
source that cannot be analysed carries another and takes no click, so neither rests on
colour.

At module scope this imports Textual, Rich and the stdlib-only analysis types.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, NamedTuple

from rich.style import Style
from rich.text import Text
from textual.message import Message
from textual.widgets import Static

from fund.analysis_types import AnalysisSource, SourceOption, Window

__all__ = ["AnalysisChips"]

_CHOSEN_MARK = "● "
_GREYED_MARK = "⊘ "
_NO_MARK = "  "
_GAP = " "
# Wider than the gap between two chips, so the windows read as a group of their own.
_GROUP_GAP = "    "
_CHIP_STYLE = Style(underline=True)
_CHOSEN_STYLE = Style(underline=True, bold=True)
_GREYED_STYLE = Style(dim=True)


class _Piece(NamedTuple):
    """Text that is never split over two lines, and the gap before it."""

    text: Text
    lead: str


def _chip(label: str, chosen: bool, click: str) -> Text:
    mark, style = (_CHOSEN_MARK, _CHOSEN_STYLE) if chosen else (_NO_MARK, _CHIP_STYLE)
    return Text(f"{mark}{label}", style=style + Style(meta={"@click": click}))


def _source_piece(position: int, option: SourceOption, chosen: bool) -> _Piece:
    if not option.available:
        return _Piece(Text(f"{_GREYED_MARK}{option.label}", _GREYED_STYLE), _GAP)
    return _Piece(_chip(option.label, chosen, f"pick_source({position})"), _GAP)


def _window_piece(chosen: Window) -> _Piece:
    """The windows together, so a narrow panel moves them to a line of their own."""
    chips = (
        _chip(window.value.upper(), window is chosen, f"pick_window({position})")
        for position, window in enumerate(Window)
    )
    return _Piece(Text(_GAP).join(chips), _GROUP_GAP)


def _wrapped(pieces: Sequence[_Piece], width: int) -> Text:
    """Join the pieces, starting a new line before one that would not fit."""
    line = Text()
    used = 0
    for piece in pieces:
        if used and used + len(piece.lead) + len(piece.text) > width:
            line.append("\n")
            used = 0
        elif used:
            line.append(piece.lead)
            used += len(piece.lead)
        line.append_text(piece.text)
        used += len(piece.text)
    return line


class AnalysisChips(Static):
    """One line, or more, of the sources and the windows to choose from."""

    class SourcePicked(Message):
        """The user clicked a source that can be analysed.

        Attributes:
            source: The source.
        """

        def __init__(self, source: AnalysisSource) -> None:
            super().__init__()
            self.source = source

    class WindowPicked(Message):
        """The user clicked a window.

        Attributes:
            window: The window.
        """

        def __init__(self, window: Window) -> None:
            super().__init__()
            self.window = window

    def __init__(self, **kwargs: Any) -> None:
        """Build an empty line.

        Args:
            **kwargs: Passed to the widget, such as ``id``.
        """
        super().__init__("", markup=False, **kwargs)
        self._options: Sequence[SourceOption] = ()

    def show(
        self,
        options: Sequence[SourceOption],
        chosen: AnalysisSource | None,
        window: Window,
        width: int,
    ) -> None:
        """Draw the chips, or hide the line when there is no source to draw.

        Args:
            options: The sources of the portfolio, in the order to draw them.
            chosen: The source analysed, or ``None``.
            window: The window the history reaches back over.
            width: The width of a line.
        """
        self._options = options
        self.display = bool(options)
        sources = (
            _source_piece(position, option, option.source is chosen)
            for position, option in enumerate(options)
        )
        self.update(_wrapped((*sources, _window_piece(window)), width))

    def action_pick_source(self, position: int) -> None:
        """Tell the screen which source was clicked.

        Args:
            position: The zero-based chip. One that is not on the line is ignored.
        """
        if 0 <= position < len(self._options):
            self.post_message(self.SourcePicked(self._options[position].source))

    def action_pick_window(self, position: int) -> None:
        """Tell the screen which window was clicked.

        Args:
            position: The zero-based window. One that is not on the line is ignored.
        """
        windows = list(Window)
        if 0 <= position < len(windows):
            self.post_message(self.WindowPicked(windows[position]))
