"""The ``Chart`` and ``Export CSV`` buttons of the TABLE grid's toolbar.

:class:`ToolButtons` holds the two buttons and keeps them honest about what the grid can
do right now. ``Chart`` stays clickable while the table cannot be charted, dimmed, so a
click can say why in the status line; Textual does not deliver a click to a disabled
button, which would leave the reason in a tooltip nobody reads. ``Export CSV`` is off
while an export runs, so two exports never write the same file.

At module scope this imports Textual, Rich, the pure table modules and
``fund.text_safety``, so ``import fund.tui.app`` stays light.
"""

from __future__ import annotations

from rich.text import Text
from textual.widgets import Button

from fund.text_safety import strip_control
from fund.tui._views.table_chart_model import chart_blockers
from fund.tui._views.table_model import GridState
from fund.tui._views.table_widgets import toolbar_button

__all__ = ["CHART_ID", "EXPORT_ID", "OFF_CLASS", "ToolButtons"]

CHART_ID = "table-chart"
EXPORT_ID = "table-export"
OFF_CLASS = "table-tool-off"
_BLOCKER_SEPARATOR = "; "
_EXPORT_TIP = "Write the rows of this view to a CSV file"
_CHART_TIP = "Chart one column of this table against its date"


class ToolButtons:
    """The two toolbar buttons, and what the grid's state says they may do.

    Attributes:
        chart: The ``Chart`` button.
        export: The ``Export CSV`` button.
        blockers: Why the table cannot be charted now, one sentence each; empty when it
            can, and while no table is described.
    """

    def __init__(self) -> None:
        """Build both buttons, off until a table is described."""
        self.chart: Button = toolbar_button("Chart", CHART_ID)
        self.export: Button = toolbar_button("Export CSV", EXPORT_ID)
        self.blockers: tuple[str, ...] = ()
        self._state: GridState | None = None
        self._busy = False
        self._refresh()

    @property
    def why_not(self) -> str:
        """The reasons the table cannot be charted, as one line; empty when it can."""
        return _BLOCKER_SEPARATOR.join(self.blockers)

    def sync(self, state: GridState | None) -> None:
        """Follow the grid's state: its table, and the filters in force.

        Args:
            state: What the grid shows, or ``None`` while no table is described.
        """
        self._state = state
        self._refresh()

    def set_busy(self, busy: bool) -> None:
        """Turn ``Export CSV`` off while an export runs, and on again after.

        Args:
            busy: Whether an export is running.
        """
        self._busy = busy
        self._refresh()

    def _refresh(self) -> None:
        state = self._state
        self.blockers = (
            () if state is None else chart_blockers(state.detail, state.filters)
        )
        self.chart.disabled = state is None
        self.chart.set_class(bool(self.blockers), OFF_CLASS)
        # ``Text`` keeps a column name from being read as markup.
        reason = strip_control(self.why_not)
        self.chart.tooltip = Text(reason) if reason else _CHART_TIP
        self.export.disabled = state is None or self._busy
        self.export.tooltip = _EXPORT_TIP
