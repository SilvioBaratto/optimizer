"""The chips of the RISK and PORT screens and of the list screens.

The chips are spans of one text laid out to the panel's width, so a chip is never split
over two lines and a narrow panel wraps them. The chosen chip carries a mark and a
source that cannot be analysed carries another and takes no click, so neither rests on
colour. :class:`LabChips` adds the chip of a saved list after the other sources,
:class:`MethodChips` switches the methods of EST on and off and :class:`ViewChips`
picks how VIEWS applies the views.

At module scope this imports Textual, Rich, the stdlib-only analysis and list types and
the text safety helpers.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, NamedTuple

from rich.style import Style
from rich.text import Text
from textual.message import Message
from textual.widgets import Static

from fund.analysis_types import AnalysisSource, SourceOption, Window
from fund.lab_types import ViewMethod, ViewStart
from fund.text_safety import strip_control

__all__ = [
    "AnalysisChips",
    "LabChips",
    "ListChip",
    "MethodChip",
    "MethodChips",
    "ViewChips",
]

_CHOSEN_MARK = "● "
_GREYED_MARK = "⊘ "
_NO_MARK = "  "
_GAP = " "
# Wider than the gap between two chips, so the windows read as a group of their own.
_GROUP_GAP = "    "
_CHIP_STYLE = Style(underline=True)
_CHOSEN_STYLE = Style(underline=True, bold=True)
_GREYED_STYLE = Style(dim=True)
_VIEW_METHOD_LABELS = (
    (ViewMethod.ENTROPY_POOLING, "Entropy pooling"),
    (ViewMethod.BLACK_LITTERMAN, "Black-Litterman"),
)
_VIEW_START_LABELS = (
    (ViewStart.CANDIDATES, "candidates' estimates"),
    (ViewStart.EQUILIBRIUM, "equilibrium"),
)
_START_ONLY = "(Black-Litterman only)"
_NOT_BLENDABLE = '⊘ Black-Litterman takes only return views that say "is"'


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


class ListChip(NamedTuple):
    """What the chip of the saved lists says.

    Attributes:
        name: The list it stands for, or ``None`` when the user has to pick one.
        chosen: Whether that list is the source shown.
        saved: Whether there is a list to pick at all.
    """

    name: str | None
    chosen: bool
    saved: bool


def _list_piece(chip: ListChip) -> _Piece:
    if not chip.saved:
        return _Piece(Text(f"{_GREYED_MARK}List: none saved", _GREYED_STYLE), _GAP)
    name = "choose" if chip.name is None else strip_control(chip.name)
    return _Piece(_chip(f"List: {name} ▾", chip.chosen, "pick_list"), _GAP)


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
        extra = self._extra_pieces()
        self.display = bool(options or extra)
        sources = (
            _source_piece(position, option, option.source is chosen)
            for position, option in enumerate(options)
        )
        self.update(_wrapped((*sources, *extra, _window_piece(window)), width))

    def _extra_pieces(self) -> tuple[_Piece, ...]:
        """The chips a subclass puts after the sources."""
        return ()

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


class LabChips(AnalysisChips):
    """The chips with one more after the sources, for a saved list."""

    class ListPicked(Message):
        """The user clicked the chip of the saved lists."""

    def __init__(self, **kwargs: Any) -> None:
        """Build an empty line without a list chip.

        Args:
            **kwargs: Passed to the widget, such as ``id``.
        """
        super().__init__(**kwargs)
        self._list_chip: ListChip | None = None

    def offer_list(self, chip: ListChip) -> None:
        """Set the list chip that the next :meth:`show` draws.

        Args:
            chip: What it says.
        """
        self._list_chip = chip

    def _extra_pieces(self) -> tuple[_Piece, ...]:
        return () if self._list_chip is None else (_list_piece(self._list_chip),)

    def action_pick_list(self) -> None:
        """Tell the screen that the list chip was clicked."""
        self.post_message(self.ListPicked())


class MethodChip(NamedTuple):
    """What the chip of one estimation method says.

    Attributes:
        method: The method's value.
        label: Its name, with its mark.
        chosen: Whether it is switched on.
        greyed: Whether it cannot be switched on.
    """

    method: str
    label: str
    chosen: bool
    greyed: bool = False


def _method_pieces(
    title: str, chips: Sequence[MethodChip], action: str
) -> tuple[_Piece, ...]:
    pieces = (
        _Piece(Text(f"{_GREYED_MARK}{chip.label}", _GREYED_STYLE), _GAP)
        if chip.greyed
        else _Piece(_chip(chip.label, chip.chosen, f"{action}({position})"), _GAP)
        for position, chip in enumerate(chips)
    )
    return (_Piece(Text(title), ""), *pieces)


class MethodChips(Static):
    """A row of chips for the return methods and one for the risk methods."""

    class Toggled(Message):
        """The user clicked a method that can be switched.

        Attributes:
            method: The method's value.
            risk: Whether it is a risk method.
        """

        def __init__(self, method: str, *, risk: bool) -> None:
            super().__init__()
            self.method = method
            self.risk = risk

    def __init__(self, **kwargs: Any) -> None:
        """Build empty rows.

        Args:
            **kwargs: Passed to the widget, such as ``id``.
        """
        super().__init__("", markup=False, **kwargs)
        self._returns: Sequence[MethodChip] = ()
        self._risks: Sequence[MethodChip] = ()

    def show(
        self,
        returns: Sequence[MethodChip],
        risks: Sequence[MethodChip],
        *,
        legend: str,
        notes: Sequence[str],
        width: int,
    ) -> None:
        """Draw the two rows and what goes with them.

        Args:
            returns: The return methods, in the order to draw them.
            risks: The risk methods, on the same terms.
            legend: What the marks of the labels mean, after the last chip; may be
                empty.
            notes: One line each, under the chips.
            width: The width of a line.
        """
        self._returns, self._risks = returns, risks
        marked = (_Piece(Text(legend), _GROUP_GAP),) if legend else ()
        rows = (
            _wrapped(_method_pieces("Return:", returns, "toggle_return"), width),
            _wrapped(
                (*_method_pieces("Risk:  ", risks, "toggle_risk"), *marked), width
            ),
        )
        self.update(Text("\n").join((*rows, *(Text(note) for note in notes))))

    def action_toggle_return(self, position: int) -> None:
        """Tell the screen which return method was clicked.

        Args:
            position: The zero-based chip. One that is not on the row is ignored.
        """
        self._toggle(self._returns, position, risk=False)

    def action_toggle_risk(self, position: int) -> None:
        """Tell the screen which risk method was clicked.

        Args:
            position: The zero-based chip. One that is not on the row is ignored.
        """
        self._toggle(self._risks, position, risk=True)

    def _toggle(
        self, chips: Sequence[MethodChip], position: int, *, risk: bool
    ) -> None:
        if 0 <= position < len(chips):
            self.post_message(self.Toggled(chips[position].method, risk=risk))


class ViewChips(Static):
    """A row for how typed views are applied and one for what Black-Litterman uses."""

    class MethodPicked(Message):
        """The user clicked a method that can be chosen.

        Attributes:
            method: The method.
        """

        def __init__(self, method: ViewMethod) -> None:
            super().__init__()
            self.method = method

    class StartPicked(Message):
        """The user clicked a starting point that can be chosen.

        Attributes:
            start: The starting point.
        """

        def __init__(self, start: ViewStart) -> None:
            super().__init__()
            self.start = start

    def __init__(self, **kwargs: Any) -> None:
        """Build empty rows.

        Args:
            **kwargs: Passed to the widget, such as ``id``.
        """
        super().__init__("", markup=False, **kwargs)

    def show(
        self,
        method: ViewMethod,
        start: ViewStart,
        *,
        blendable: bool,
        width: int,
    ) -> None:
        """Draw the two rows, with why a method cannot be chosen.

        Args:
            method: The method in force.
            start: Black-Litterman's starting point, greyed under entropy pooling.
            blendable: Whether every view applied is one Black-Litterman takes.
            width: The width of a line.
        """
        blending = method is ViewMethod.BLACK_LITTERMAN
        methods = tuple(
            MethodChip(
                each.value,
                label,
                each is method,
                not (blendable or each is method or each is ViewMethod.ENTROPY_POOLING),
            )
            for each, label in _VIEW_METHOD_LABELS
        )
        starts = tuple(
            MethodChip(each.value, label, blending and each is start, not blending)
            for each, label in _VIEW_START_LABELS
        )
        only = () if blending else (_Piece(Text(_START_ONLY), _GAP),)
        rows = [
            _wrapped(_method_pieces("Method:    ", methods, "pick_method"), width),
            _wrapped(
                (*_method_pieces("Start from:", starts, "pick_start"), *only), width
            ),
        ]
        # Once chosen, the refusal below the header names the views it cannot take.
        if not (blendable or blending):
            rows.append(Text(_NOT_BLENDABLE))
        self.update(Text("\n").join(rows))

    def action_pick_method(self, position: int) -> None:
        """Tell the screen which method was clicked.

        Args:
            position: The zero-based chip. One that is not on the row is ignored.
        """
        if 0 <= position < len(_VIEW_METHOD_LABELS):
            self.post_message(self.MethodPicked(_VIEW_METHOD_LABELS[position][0]))

    def action_pick_start(self, position: int) -> None:
        """Tell the screen which starting point was clicked.

        Args:
            position: The zero-based chip. One that is not on the row is ignored.
        """
        if 0 <= position < len(_VIEW_START_LABELS):
            self.post_message(self.StartPicked(_VIEW_START_LABELS[position][0]))
