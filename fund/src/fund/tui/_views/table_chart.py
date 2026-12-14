"""The chart screen of the TABLE function: one numeric column against the date.

:class:`ChartPane` takes the grid's place in its panel while a chart is shown. It reads
the newest rows of the picked column on a worker, draws them in a
:class:`~fund.tui.charts.ChartView` under a heading that names the column (the engine
prints a chart's title only in its readout), and has a ``Back to grid`` button and a
picker of the table's numeric columns, which reads again when it changes.

A read that is refused or fails, or finds nothing to draw, leaves the grid on screen
with the reason on its status line; one that does so while the chart is already shown
puts the reason in the chart's place. An answer that arrives after another read started,
or after the table was closed, is dropped.

At module scope this imports Textual, Rich, the chart engine, the stdlib, the
standard-library-only ``portopt_db`` port and the agent-stack-free ``fund.observe``, so
``import fund.tui.app`` stays light.
"""

from __future__ import annotations

from collections.abc import Callable
from contextlib import suppress
from dataclasses import dataclass
from functools import partial
from typing import Any

from portopt_db.table_browser import (
    ColumnFilter,
    PageRequest,
    TableDetail,
    TablePage,
    TableRef,
)
from rich.text import Text
from textual.app import ComposeResult
from textual.containers import Horizontal, Vertical
from textual.widgets import Button, Select, Static

from fund import observe
from fund.text_safety import strip_control
from fund.tui._views.table_chart_model import (
    ChartPoints,
    chart_columns,
    chart_points,
    chart_request,
)
from fund.tui._views.table_failures import FailureLog
from fund.tui._views.table_model import GridState
from fund.tui._views.table_reads import ReadCounter, SessionScope
from fund.tui._views.table_widgets import toolbar_button
from fund.tui.charts import ChartView, column_spec

__all__ = ["BACK_ID", "CHART_GROUP", "COLUMN_ID", "ChartPane"]

CHART_GROUP = "table-chart"
BACK_ID = "table-chart-back"
COLUMN_ID = "table-chart-column"
_BAR_ID = "table-chart-bar"
_HEADING_ID = "table-chart-heading"
_VIEW_ID = "table-chart-view"
_BACK_LABEL = "← Back to grid"
# The picker cannot be built with no option, so it holds this until a table opens.
_PLACEHOLDER = ("—", "")
_READING = "Reading the chart of {label}…"
_FAILED = "Could not read the chart of {label} ({kind}). Press Chart to try again."
_NOT_READ = "The chart could not be read."
_NO_VALUES = "no values to chart"
_CUT_NOTE = "newest {rows:,} rows"


@dataclass(frozen=True)
class _ChartRead:
    """One read of the rows behind a chart.

    Attributes:
        request: The number of the request that started the read.
        ref: The table read.
        label: ``schema.table.column``, which the chart is headed with.
        rows: How many rows the read asked for at most, for the cut note.
        page: The page, served or refused; ``None`` when the read failed.
        exc: What the read raised, else ``None``.
    """

    request: int
    ref: TableRef
    label: str
    rows: int
    page: TablePage | None = None
    exc: BaseException | None = None


def _outcome(result: _ChartRead) -> tuple[ChartPoints | None, str]:
    """Take what a read found: the points to draw, or the sentence that says why not."""
    if result.exc is not None:
        kind = type(result.exc).__name__
        return None, _FAILED.format(label=result.label, kind=kind)
    page = result.page
    if page is None:
        return None, _NOT_READ
    if page.refusal is not None:
        return None, strip_control(page.detail) or _NOT_READ
    points = chart_points(page)
    return (points, "") if points.dates else (None, _NO_VALUES)


class ChartPane(Vertical):
    """A chart of one column of the table open in the grid, in the grid's place.

    Attributes:
        is_open: Whether the chart is on screen; the grid is hidden meanwhile.
        heading_text: The line above the chart: ``schema.table.column``, with a note
            when the read stopped at its row limit.
    """

    DEFAULT_CSS = f"""
    ChartPane {{ height: 1fr; display: none; }}
    ChartPane #{_BAR_ID} {{ height: 1; }}
    ChartPane #{_BAR_ID} Button {{ width: auto; min-width: 0; margin-right: 1; }}
    ChartPane #{COLUMN_ID} {{ width: 1fr; min-width: 12; }}
    ChartPane #{_HEADING_ID} {{
        height: 1; text-style: bold; text-wrap: nowrap; text-overflow: ellipsis;
    }}
    """

    def __init__(
        self,
        counter: ReadCounter,
        session_scope: SessionScope,
        notify: Callable[[str], None],
        shown: Callable[[bool], None],
        **kwargs: Any,
    ) -> None:
        """Build a pane that shows nothing until ``open`` is called.

        Args:
            counter: The counter the host shares with its other reads, so a read the
                user has moved on from is dropped.
            session_scope: Opens a short-lived, read-only database session as a
                context manager; called on a worker thread.
            notify: Shows a line on the host's status line.
            shown: Called with ``True`` when the chart appears and ``False`` when it is
                closed, so the host can swap its own screen.
            **kwargs: Passed to the widget, such as ``id``.
        """
        super().__init__(**kwargs)
        self.is_open = False
        self.heading_text = ""
        self._counter = counter
        self._session_scope = session_scope
        self._notify = notify
        self._shown = shown
        self._detail: TableDetail | None = None
        self._filters: tuple[ColumnFilter, ...] = ()
        # Kept after a close, so a table charted again opens on the column last picked.
        self._ref: TableRef | None = None
        self._column: str | None = None
        self._failures = FailureLog("chart read")

    def compose(self) -> ComposeResult:
        """Yield the back button and the column picker, the heading and the chart."""
        with Horizontal(id=_BAR_ID):
            yield toolbar_button(_BACK_LABEL, BACK_ID)
            yield Select[str](
                [(Text(_PLACEHOLDER[0]), _PLACEHOLDER[1])],
                allow_blank=False,
                compact=True,
                id=COLUMN_ID,
            )
        yield Static("", id=_HEADING_ID, markup=False)
        yield ChartView(id=_VIEW_ID)

    @property
    def chart_view(self) -> ChartView:
        """The widget that draws the chart."""
        return self.query_one(f"#{_VIEW_ID}", ChartView)

    def open(self, state: GridState) -> None:
        """Read the first numeric column of the table the state describes and chart it.

        The pane appears only once the read has found something to draw; until then
        the host's own screen stays. The filters in force when this is called are the
        chart's, and a column picked earlier stays picked while the table has it.

        Args:
            state: What the grid shows of the table; the caller has checked that it
                can be charted.
        """
        columns = chart_columns(state.detail)
        if not columns:
            return
        ref = state.detail.info.ref
        if ref != self._ref:
            self._ref, self._column = ref, None
        self._detail, self._filters = state.detail, state.filters
        column = self._column if self._column in columns else columns[0]
        picker = self.query_one(f"#{COLUMN_ID}", Select)
        # The picker announces every change it is given, which would read twice.
        with picker.prevent(Select.Changed):
            picker.set_options([(Text(name), name) for name in columns])
            picker.value = column
        self._start(column)

    def close(self) -> None:
        """Hide the chart, forget the table and drop an answer still on its way."""
        self._counter.start()
        self._detail = None
        if self.is_open:
            self.is_open = False
            self._shown(False)

    def on_button_pressed(self, event: Button.Pressed) -> None:
        """Return to the grid when ``Back to grid`` is pressed."""
        if event.button.id == BACK_ID:
            event.stop()
            self.close()

    def on_select_changed(self, event: Select.Changed) -> None:
        """Read the column that was picked."""
        event.stop()
        column = event.value
        # A change the pane made itself, or the placeholder, is not a choice.
        if self._detail is None or not isinstance(column, str):
            return
        if column and column != self._column:
            self._start(column)

    def _start(self, column: str) -> None:
        detail = self._detail
        if detail is None:
            return
        self._column = column
        label = strip_control(f"{detail.info.ref.qualified}.{column}")
        request = chart_request(detail, self._filters, column)
        number = self._counter.start()
        self._notify(_READING.format(label=label))
        self.run_worker(
            partial(self._read, number, detail, label, request),
            thread=True,
            group=CHART_GROUP,
            exclusive=True,
        )

    def _read(
        self, number: int, detail: TableDetail, label: str, request: PageRequest
    ) -> None:
        """Read the rows on a worker and hand them to the loop.

        A failure is returned, not raised, so the pane can say what happened.
        """
        ref, rows = detail.info.ref, request.limit
        try:
            with self._session_scope() as session:
                page = observe.table_page(session, detail, request)
            result = _ChartRead(number, ref, label, rows, page)
        except Exception as exc:  # any read failure becomes a message, never a crash
            result = _ChartRead(number, ref, label, rows, exc=exc)
        # The loop is gone once the app has exited while a read was still running.
        with suppress(RuntimeError):
            self.app.call_from_thread(self._apply, result)

    def _apply(self, result: _ChartRead) -> None:
        """Show a finished read, unless another read started or the table closed.

        A failed read is logged even then: it happened whoever is still looking.
        """
        if result.exc is not None:
            self._failures.record(result.ref, result.exc)
        if not self._counter.is_current(result.request):
            return
        points, problem = _outcome(result)
        if points is None:
            self._explain(result.label, problem)
            return
        self._failures.clear()
        self._draw(result, points)

    def _explain(self, label: str, problem: str) -> None:
        """Say why there is no chart: on the host's line, and in the chart if shown."""
        self._notify(problem)
        if self.is_open:
            self._set_heading(label)
            self.chart_view.set_spec(None, message=problem)

    def _draw(self, result: _ChartRead, points: ChartPoints) -> None:
        spec = column_spec(
            points.dates, points.values, label=result.label, asof=points.dates[-1]
        )
        note = _CUT_NOTE.format(rows=result.rows) if points.cut else ""
        self._set_heading(f"{result.label}  {note}".strip())
        self.chart_view.set_spec(spec)
        if not self.is_open:
            self.is_open = True
            self._shown(True)

    def _set_heading(self, text: str) -> None:
        self.heading_text = text
        self.query_one(f"#{_HEADING_ID}", Static).update(text)
