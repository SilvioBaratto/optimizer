"""The buttons of a chart view: the range row and the toggle row.

A button's label goes through :class:`~textual.content.Content`, so brackets in a label
that came from outside are text and never markup. The state a button is in shows as a
glyph in the label (and a CSS class for the range), never as colour alone.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, replace

from textual.app import ComposeResult
from textual.containers import Horizontal, Vertical
from textual.content import Content
from textual.widgets import Button

from fund.tui.charts.controller import RangeKey
from fund.tui.charts.frame import clean_text

__all__ = [
    "ChartButton",
    "ChartButtons",
    "RangeButton",
    "ToggleButton",
    "ToggleSpec",
]

_ON_MARK = "●"
_OFF_MARK = "○"
# As wide as a marked label, so the row does not shift when the active range changes.
_NO_MARK = " "
_LABEL_LIMIT = 24
_ACTIVE_RANGE_CLASS = "range-active"


@dataclass(frozen=True)
class ToggleSpec:
    """One toggle button of a chart.

    Attributes:
        key: Identifies the toggle in ``ChartView.ToggleChanged``. When it equals a
            series label the view hides or shows that series itself.
        label: Text on the button; shown literally, never read as markup.
        on: Whether the toggle starts on. A toggle that is off hides the series whose
            label is its key.
    """

    key: str
    label: str
    on: bool


def _range_label(key: RangeKey, active: bool) -> str:
    return f"{_ON_MARK if active else _NO_MARK} {key.value}"


def _toggle_label(toggle: ToggleSpec) -> str:
    mark = _ON_MARK if toggle.on else _OFF_MARK
    return f"{mark} {clean_text(toggle.label, _LABEL_LIMIT)}"


class ChartButton(Button, can_focus=False):
    """A one-row button that leaves the keyboard on the chart."""

    def __init__(self, label: str, *, id: str | None = None, classes: str = "") -> None:
        super().__init__(
            Content(label),
            id=id,
            classes=f"chart-button {classes}".strip(),
            compact=True,
        )
        # Button drops every click that lands while its press flash runs, which would
        # swallow a quick second click on the same range.
        self.active_effect_duration = 0


class RangeButton(ChartButton):
    """The button of one range; ``range_key`` says which."""

    def __init__(self, key: RangeKey, active: bool) -> None:
        super().__init__(
            _range_label(key, active),
            id=f"range-{key.value}",
            classes=_ACTIVE_RANGE_CLASS if active else "",
        )
        self.range_key = key

    def mark(self, active: bool) -> None:
        """Show whether this is the range on screen."""
        self.label = Content(_range_label(self.range_key, active))
        self.set_class(active, _ACTIVE_RANGE_CLASS)


class ToggleButton(ChartButton):
    """A button that switches one thing on or off; ``toggle`` holds its state."""

    def __init__(self, toggle: ToggleSpec) -> None:
        super().__init__(_toggle_label(toggle), classes="chart-toggle")
        self.toggle = toggle

    def flip(self) -> None:
        """Switch to the other state and show it."""
        self.toggle = replace(self.toggle, on=not self.toggle.on)
        self.label = Content(_toggle_label(self.toggle))


class ChartButtons(Vertical):
    """The button rows docked over the top of a chart view.

    The range row is always there; the toggle row takes a row only while toggles are
    set.
    """

    DEFAULT_CSS = """
    ChartButtons {
        dock: top;
        width: 100%;
        height: auto;
    }
    ChartButtons .chart-row {
        width: 100%;
        height: 1;
    }
    ChartButtons .chart-button {
        width: auto;
        min-width: 0;
        height: 1;
        margin: 0 1 0 0;
        padding: 0;
    }
    ChartButtons .range-active {
        text-style: bold underline;
    }
    """

    def __init__(self) -> None:
        """Start with the whole range marked and no toggles."""
        super().__init__()
        self._ranges = tuple(RangeButton(key, key is RangeKey.MAX) for key in RangeKey)
        self._marked: RangeKey | None = RangeKey.MAX
        self._toggles: tuple[ToggleButton, ...] = ()
        self._toggle_row = Horizontal(classes="chart-row")
        self._toggle_row.display = False

    @property
    def toggles(self) -> tuple[ToggleButton, ...]:
        """The toggle buttons, in order."""
        return self._toggles

    @property
    def row_count(self) -> int:
        """How many rows the buttons take."""
        return 2 if self._toggles else 1

    def compose(self) -> ComposeResult:
        """Yield the range row and the toggle row."""
        yield Horizontal(*self._ranges, classes="chart-row")
        yield self._toggle_row

    def offer_date_ranges(self, offered: bool) -> None:
        """Show or hide the ranges measured in days; ``MAX`` is always there."""
        for button in self._ranges:
            button.display = offered or button.range_key is RangeKey.MAX

    def mark_range(self, key: RangeKey | None) -> None:
        """Mark the button of the range on screen; ``None`` marks none."""
        if key is self._marked:
            return
        self._marked = key
        for button in self._ranges:
            button.mark(button.range_key is key)

    def set_toggles(self, toggles: Sequence[ToggleSpec]) -> None:
        """Replace the toggle buttons; no toggles hides the row."""
        self._toggles = tuple(ToggleButton(toggle) for toggle in toggles)
        if self._toggle_row.is_attached:
            self._toggle_row.remove_children()
            if self._toggles:
                self._toggle_row.mount(*self._toggles)
        else:
            self._toggle_row = Horizontal(*self._toggles, classes="chart-row")
        self._toggle_row.display = bool(self._toggles)
