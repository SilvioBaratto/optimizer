"""The chart under a Macro board: one series' stored history, read on a worker.

``SeriesChartPane`` is opened on one row of a board with the words of its chart and the
read of its history. It draws the chart of the row chosen last and no other: choosing
another row drops the chart on screen at once, and an answer that comes back after that,
after a newer read or after the pane closed is dropped. Reading the same row again keeps
the chart, and the window the user zoomed to, until the answer replaces it; a failed
read then says that what is shown is the last one.

At module scope this imports Textual, the chart engine, the stdlib and the shell's
session helper, so ``import fund.tui.app`` stays light.
"""

from __future__ import annotations

from contextlib import suppress
from dataclasses import dataclass
from functools import partial
from typing import TYPE_CHECKING, Any

from textual.containers import Vertical
from textual.widgets import Static

from fund.tui._views.shell import _short_session
from fund.tui._views.table_failures import FailureLog
from fund.tui._views.table_reads import ReadCounter
from fund.tui.charts import ChartView, column_spec
from fund.tui.charts.controller import RangeKey
from fund.tui.charts.model import DEFAULT_DECIMALS

if TYPE_CHECKING:
    from collections.abc import Callable

    from portopt_db.macro_views import SeriesPoint
    from sqlalchemy.orm import Session
    from textual.app import ComposeResult

    from fund.tui._views.board_model import BoardRow, ChartLabels
    from fund.tui._views.shell import ShellView
    from fund.tui._views.table_reads import SessionScope

__all__ = ["HistoryAnswer", "SeriesChartPane"]

_GROUP = "series-history"
_TITLE_ID = "series-chart-title"
_VIEW_ID = "series-chart-view"
_READING = "reading {name}…"
_UNREAD = "could not read {name}; press r to try again"
_NOT_REFRESHED = "could not refresh"
_NOTHING_STORED = "no observations stored for {name}"


@dataclass(frozen=True)
class HistoryAnswer:
    """What the read of one row's history brought back to the event loop.

    Attributes:
        request: The number the read was started under.
        key: The row it was started for.
        outcome: The observations, oldest first, or what the read raised.
    """

    request: int
    key: str
    outcome: tuple[SeriesPoint, ...] | Exception


class SeriesChartPane(Vertical):
    """A titled chart of the history of one chosen row, hidden until one is chosen.

    Attributes:
        key: The row the pane is open on, or ``None`` while it is closed.
    """

    DEFAULT_CSS = f"""
    SeriesChartPane #{_TITLE_ID} {{ height: auto; text-style: bold; }}
    """

    def __init__(self, host: ShellView, **kwargs: Any) -> None:
        """Build a closed pane.

        Args:
            host: The view whose session the reads use.
            **kwargs: Passed to the widget, such as ``id``.
        """
        super().__init__(**kwargs)
        self.key: str | None = None
        self._host = host
        self._labels: ChartLabels | None = None
        # The row whose history the chart draws; another row's is never shown.
        self._drawn: str | None = None
        self._refresh_failed = False
        self._reads = ReadCounter()
        self._failures = FailureLog("history read", "series")

    def compose(self) -> ComposeResult:
        """Yield the title and the chart."""
        yield Static("", id=_TITLE_ID, markup=False)
        yield ChartView(id=_VIEW_ID)

    def open(self, row: BoardRow, read: Callable[[Session], Any]) -> None:
        """Show the chart of a row and read its history.

        Args:
            row: The row chosen, or the open one to read again; one without a chart is
                ignored.
            read: Returns the row's observations, oldest first; called on a worker
                thread with a short session.
        """
        if row.chart is None:
            return
        if row.key != self.key:
            self.key, self._drawn = row.key, None
            self._refresh_failed = False
            self._chart.set_spec(None, message=_READING.format(name=row.chart.name))
        self._label(row.chart)
        self.display = True
        request = self._reads.start()
        self.run_worker(
            partial(
                self._read, request, row.key, self._host.shell._session_factory, read
            ),
            thread=True,
            group=_GROUP,
            exclusive=True,
        )

    def follow(self, rows: tuple[BoardRow, ...]) -> None:
        """Keep the pane true to rows read again: retitle it, or close it.

        Args:
            rows: The board's rows now. The pane closes when its row is not among them.
        """
        if self.key is None:
            return
        for row in rows:
            if row.key == self.key and row.chart is not None:
                self._label(row.chart)
                return
        self.close()

    def close(self) -> None:
        """Hide the pane and drop its chart and any read still out."""
        self.key = self._drawn = None
        self._labels = None
        self._reads.start()
        self.display = False
        self._chart.set_spec(None)

    @property
    def _chart(self) -> ChartView:
        return self.query_one(f"#{_VIEW_ID}", ChartView)

    def _label(self, labels: ChartLabels) -> None:
        self._labels = labels
        heading = labels.heading
        # The board read again retitles the chart, which must not lose the failure.
        if self._refresh_failed:
            heading = f"{heading}  {_NOT_REFRESHED}"
        self.query_one(f"#{_TITLE_ID}", Static).update(heading)

    def _read(
        self,
        request: int,
        key: str,
        session_factory: SessionScope,
        read: Callable[[Session], Any],
    ) -> None:
        """Read on a worker and hand the answer to the loop; a failure is returned."""
        try:
            with _short_session(session_factory) as session:
                outcome = read(session)
        except Exception as exc:  # a failed read becomes a sentence, never a crash
            outcome = exc
        # The loop is gone once the app has exited while a read was still running.
        with suppress(RuntimeError):
            self.app.call_from_thread(self._apply, HistoryAnswer(request, key, outcome))

    def _apply(self, answer: HistoryAnswer) -> None:
        # Logged even when the answer is dropped: it failed, whoever is still looking.
        if isinstance(answer.outcome, Exception):
            self._failures.record(answer.key, answer.outcome)
        labels = self._labels
        if labels is None or not self._reads.is_current(answer.request):
            return
        if isinstance(answer.outcome, Exception):
            self._failed(labels)
            return
        self._failures.clear()
        self._refresh_failed = False
        self._label(labels)
        self._draw(labels, answer.outcome)

    def _failed(self, labels: ChartLabels) -> None:
        # With a chart of this row on screen the chart stays and the heading says so.
        self._refresh_failed = self._drawn == self.key
        if self._refresh_failed:
            self._label(labels)
            return
        self._chart.set_spec(None, message=_UNREAD.format(name=labels.name))

    def _draw(self, labels: ChartLabels, points: tuple[SeriesPoint, ...]) -> None:
        if not points:
            self._drawn = None
            message = _NOTHING_STORED.format(name=labels.name)
            self._chart.set_spec(None, message=message)
            return
        self._chart.set_spec(
            column_spec(
                [point.date for point in points],
                [point.value for point in points],
                label=labels.label,
                unit=labels.unit,
                asof=points[-1].date,
                decimals=DEFAULT_DECIMALS
                if labels.decimals is None
                else labels.decimals,
                draw_flat=True,
            )
        )
        # A row just chosen opens on five years; a reload keeps the user's window.
        if self._drawn != self.key:
            self._chart.show_range(RangeKey.Y5)
        self._drawn = self.key
