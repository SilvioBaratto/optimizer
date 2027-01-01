"""OPT: optimiser rows fitted on a source's stored prices, set side by side.

It takes the source, window and left-out names of the list screens. Its worker reads
once, then computes one thing at a time: what the data allows, the source's own weights,
and each row in turn, so the rows fill in as they finish. A result is kept on the app by
everything it was computed from, so only what a change touched is computed again. The
rows are changed by the keys of :mod:`fund.tui._views.opt_editing`; nothing else is
written, and the screen ranks nothing. ``v`` shows a row's weights on RISK, as a copy
that is never saved.

At module scope this imports Textual, the stdlib and pure modules only; the computation
is imported inside the worker's function, so ``import fund.tui.app`` stays light.
"""

from __future__ import annotations

from functools import partial
from typing import TYPE_CHECKING, Any, ClassVar, NamedTuple, Protocol, cast

from textual.binding import Binding
from textual.containers import VerticalScroll
from textual.widgets import Static

from fund.analysis_types import MIN_SHARED_DAYS, OptCopy
from fund.opt_rules import profile_values
from fund.opt_types import RowResult
from fund.tui._views.analysis_reads import answering
from fund.tui._views.instrument_detail import DetailIdentity, DetailStatus
from fund.tui._views.lab_view import LabShell
from fund.tui._views.opt_editing import RowEditingView
from fund.tui._views.opt_form_model import FormSource
from fund.tui._views.opt_model import (
    NOW_LABEL,
    NOW_NUMBER,
    Frame,
    Line,
    Shown,
    detail_lines,
    header_note,
    held_out_heading,
    opt_table,
    rows_sentence,
    uses_views,
)
from fund.tui._views.opt_reads import make_opt_read
from fund.tui._views.pick_list import PickList
from fund.tui._views.shell import _short_session
from fund.tui._views.sourced_view import FIGURES_ID, LEAVE_OUT_BINDINGS
from fund.tui._views.stored_text import CURSOR_WIDTH, layout_width, with_cursor

if TYPE_CHECKING:
    import datetime as dt
    from collections.abc import Callable, Hashable, Mapping, Sequence

    from textual.app import ComposeResult
    from textual.binding import BindingType
    from textual.widget import Widget

    from fund.analysis_types import Period, Window
    from fund.lab_optimise import OptInputs
    from fund.lab_types import LabBook, LabSource, View
    from fund.opt_rules import RowContext
    from fund.opt_types import OptBook, OptRow
    from fund.tui._views.instrument_detail import DetailAnswer, DetailOutcome
    from fund.tui._views.lab_reads import LabRead
    from fund.tui._views.opt_reads import OptRead
    from fund.tui.row_store import SavedRows

__all__ = [
    "OPEN_ON_RISK_BINDING",
    "FrameKey",
    "LineKey",
    "OptShell",
    "OptimiseView",
    "copy_of",
    "form_source_of",
    "frame_of",
]

# Declared by the screens whose weights RISK can show: OPT and FRONT.
OPEN_ON_RISK_BINDING = Binding("v", "open_on_risk", "Open on RISK")

_GROUPS_ID = "opt-groups"
_TABLE_ID = "opt-table"
_ROWS_ID = "opt-rows"
_DETAIL_ID = "opt-detail"
# The kind of read in an identity; the portfolio is its symbol.
_READ = "opt"
_UNCOMPUTED_ROW = "The figures could not be computed."
# The least the table and, under it, the detail keep on a short screen.
_MIN_TABLE_LINES = 4
_MIN_DETAIL_LINES = 4


class FrameKey(NamedTuple):
    """Everything that decides what the data lets the rows do."""

    portfolio: str
    source: LabSource
    stamp: Hashable
    window: Window
    dropped: frozenset[str]


class LineKey(NamedTuple):
    """Everything one line's result is computed from.

    ``row`` is ``None`` for the source's own weights, and ``views`` is empty for a row
    that does not use them, so typing a view recomputes only the rows that do.
    """

    portfolio: str
    source: LabSource
    stamp: Hashable
    window: Window
    dropped: frozenset[str]
    row: OptRow | None
    views: tuple[View, ...]


class _Wanted(NamedTuple):
    number: str
    label: str
    key: LineKey


class OptShell(LabShell, Protocol):
    """What the screen needs of the app, beyond what the list screens read."""

    saved_rows: SavedRows | None
    rows_store_failed: bool

    @property
    def row_results(self) -> dict[Hashable, RowResult]:
        """What has been computed, by all it was computed from."""
        ...

    def want_rows(self) -> None:
        """Read the rows unless they were already asked for."""
        ...

    def read_rows(self) -> None:
        """Read the rows again."""
        ...

    def forget_results(self) -> None:
        """Drop everything computed."""
        ...

    def views_of(self, source: LabSource) -> tuple[View, ...]:
        """Return the views typed on a source."""
        ...

    def open_copy(self, copy: OptCopy) -> None:
        """Show an optimiser result on RISK."""
        ...


class OptimiseView(RowEditingView):
    """A table of optimiser rows, fitted and held-out figures side by side.

    ``↑`` and ``↓``, or a click, choose the row whose settings and weights are shown
    under the table; ``PgUp``, ``PgDn``, ``Home`` and ``End`` scroll them. ``c``,
    ``m``, ``d`` and ``h`` change the rows; ``v`` shows the row's weights on RISK.
    ``x`` and ``X`` leave names out and put them back, ``r`` reads and computes
    everything again. The other keys are those of the list screens.
    """

    BODY_SCROLL_ID: ClassVar[str | None] = _DETAIL_ID

    BINDINGS: ClassVar[list[BindingType]] = [
        *LEAVE_OUT_BINDINGS,
        Binding("up", "cursor_up", "Row up", show=False),
        Binding("down", "cursor_down", "Row down", show=False),
        OPEN_ON_RISK_BINDING,
    ]

    DEFAULT_CSS = f"""
    OptimiseView #{_GROUPS_ID} {{ height: auto; text-style: bold; }}
    OptimiseView #{_DETAIL_ID} {{ height: 1fr; }}
    """

    def __init__(self, view_key: str, view_title: str, **kwargs: Any) -> None:
        super().__init__(view_key, view_title, **kwargs)
        self._frames: dict[FrameKey, Frame] = {}
        self._cursor = 0

    def compose_body(self) -> ComposeResult:
        """Yield the table and, under it, the detail of one row, which scrolls."""
        yield Static("", id=_GROUPS_ID, markup=False)
        yield PickList(_ROWS_ID, id=_TABLE_ID)
        with VerticalScroll(id=_DETAIL_ID, can_focus=False):
            yield Static("", id=FIGURES_ID, markup=False)

    # --- the read -------------------------------------------------------------------

    def book_read(
        self, request: int, identity: DetailIdentity
    ) -> Callable[[], DetailAnswer]:
        """Build the read of the source and of what its rows are fitted on.

        Args:
            request: The number to stamp on the answer.
            identity: What :meth:`book_identity` returned.

        Returns:
            A function that never raises; its answer's outcome is an ``OptRead`` or
            the exception.
        """
        return make_opt_read(
            request,
            identity,
            partial(_short_session, self._shell._session_factory),
            portfolio_id=self._shell._portfolio_id,
            today=self._today(),
        )

    # --- what is computed, one thing at a time --------------------------------------

    def figures_task(self) -> tuple[DetailIdentity, Any] | None:
        """Say what to compute next; ``None`` when nothing shown lacks a result."""
        key, held = self._frame_key(), self._opt_read()
        if key is None or held is None:
            return None
        frame = self._frames.get(key)
        if frame is None:
            pending = [DetailIdentity(key.portfolio, _READ, key)]
        else:
            done = self._opt.row_results
            pending = [
                DetailIdentity(key.portfolio, _READ, wanted.key)
                for wanted in self._wanted(key, frame)
                if wanted.key not in done
            ]
        if not pending:
            return None
        # A row already running is not started again for one listed before it.
        running = self._figures.requested
        chosen = next((each for each in pending if each == running), pending[0])
        return chosen, held.opt

    def compute(
        self, request: int, identity: DetailIdentity, book: OptBook
    ) -> Callable[[], DetailAnswer]:
        """Build one step of the computation.

        Args:
            request: The number to stamp on the answer.
            identity: What :meth:`figures_task` returned.
            book: What the rows are fitted on.

        Returns:
            A function that never raises; its answer's outcome is the data's frame,
            one line's result, or the exception.
        """
        key = cast("FrameKey | LineKey", identity.detail_key)
        return answering(request, identity, partial(_step, book, key))

    def take_figures(self, identity: DetailIdentity, outcome: DetailOutcome) -> None:
        """Keep one step's answer; a row that failed keeps why as its result."""
        key = identity.detail_key
        if outcome.status is DetailStatus.PAINT:
            if isinstance(key, LineKey):
                self._opt.row_results[key] = outcome.value
            else:
                self._frames[cast("FrameKey", key)] = outcome.value
            # The channel never asks again for what it last asked, and a Reload may
            # have forgotten what was just answered.
            self._figures.reset()
        elif isinstance(key, LineKey):
            # Left without a result, this line would hold back every one after it.
            self._opt.row_results[key] = _failed(key.row)
            self._failure = ""

    def figures_now(self) -> Shown | None:
        """Return the lines of the choice now made, computed or not yet."""
        key = self._frame_key()
        frame = None if key is None else self._frames.get(key)
        if key is None or frame is None:
            return None
        done = self._opt.row_results
        lines = tuple(
            Line(wanted.number, wanted.label, wanted.key.row, done.get(wanted.key))
            for wanted in self._wanted(key, frame)
        )
        return Shown(frame, lines)

    def figure_options(self) -> dict[str, Any]:
        """Return the rows and the views, whose change repaints and computes."""
        held = self._opt_read()
        source = None if held is None else held.source
        return {
            "rows": self._opt.saved_rows,
            "unreached": self._opt.rows_store_failed,
            "views": () if source is None else self._opt.views_of(source),
        }

    # --- words and painting ---------------------------------------------------------

    def header_lines(self, read: OptRead, analysis: Shown) -> Sequence[str]:
        """Say which history the rows cover, and among how many names they choose."""
        lines = super().header_lines(read, analysis)
        opt = read.opt
        note = header_note(analysis.frame, None if opt is None else opt.universe_size)
        return (*lines, note) if note else lines

    def notes_line(self, read: LabRead) -> str:
        """Say what the list screens say, and that a profile cannot be read."""
        opt = cast("OptRead", read).opt
        profile = None if opt is None else opt.profile_note
        parts = (super().notes_line(read), profile)
        return " ".join(part for part in parts if part)

    def figures_sentence(self, book: LabBook, analysis: Shown) -> str:
        """Say why the history gives no figures, or why there are no rows."""
        shared = super().figures_sentence(book, analysis)
        saved = self._opt.saved_rows
        return shared or rows_sentence(saved, self._opt.rows_store_failed)

    def can_draw(self, analysis: Shown) -> bool:
        """Draw the table once it has a line."""
        return bool(analysis.lines)

    def draw_body(self, analysis: Shown, book: LabBook) -> None:
        """Draw the table and the detail of the row under the cursor."""
        width = layout_width(self.size.width)
        frame, lines = analysis
        # Another source can have fewer lines than the cursor's place.
        self._cursor = min(self._cursor, len(lines) - 1)
        table = opt_table(
            lines, width - CURSOR_WIDTH, held_out_heading(frame.days, frame.periods)
        )
        groups = self.query_one(f"#{_GROUPS_ID}", Static)
        groups.update(" " * CURSOR_WIDTH + table.groups)
        marked = with_cursor((table.heading, *table.rows), self._cursor)
        self.query_one(PickList).show("\n".join(marked), self._cursor)
        detail = self.query_one(f"#{FIGURES_ID}", Static)
        detail.update("\n".join(self._detail(frame, lines[self._cursor], width)))
        self.call_after_refresh(self._fit_table, len(table.rows))

    # --- keys and clicks ------------------------------------------------------------

    def action_cursor_up(self) -> None:
        """Show the row above."""
        self._move(self._cursor - 1)

    def action_cursor_down(self) -> None:
        """Show the row below."""
        self._move(self._cursor + 1)

    def on_pick_list_clicked(self, message: PickList.Clicked) -> None:
        """Show the row that was clicked."""
        message.stop()
        self._move(message.row)

    def form_source(self) -> FormSource | None:
        """Return what a row is typed against; ``None`` before the source is read."""
        held, shown = self._opt_read(), self.figures_now()
        if held is None or shown is None or held.source is None or held.opt is None:
            return None
        context = shown.frame.context(self._opt.views_of(held.source))
        return form_source_of(held.opt, context)

    def row_under_cursor(self) -> tuple[int, OptRow] | None:
        """Return the place among the rows, and the row, under the cursor."""
        line = self._line_under_cursor()
        if line is None or line.row is None:
            return None
        return int(line.number) - 1, line.row

    def action_open_on_risk(self) -> None:
        """Show the weights of the row under the cursor on RISK."""
        copy = self._copy_under_cursor()
        if copy is not None:
            self._opt.open_copy(copy)

    def check_action(self, action: str, parameters: tuple[object, ...]) -> bool:
        """Say whether a key would do anything now, which greys out its chip."""
        if action == OPEN_ON_RISK_BINDING.action:
            return self._copy_under_cursor() is not None
        return super().check_action(action, parameters)

    def action_reload(self) -> None:
        """Forget every result, then read the rows, the lists and the source again."""
        self._opt.forget_results()
        self._frames.clear()
        self._figures.reset()
        self._opt.read_rows()
        super().action_reload()

    def update_analysis(self) -> None:
        """Ask for the rows when first shown, then read and compute."""
        if self.app.is_running and self.display:
            self._opt.want_rows()
        super().update_analysis()

    # --- what is held ---------------------------------------------------------------

    @property
    def _opt(self) -> OptShell:
        return cast("OptShell", self.app)

    def _opt_read(self) -> OptRead | None:
        return cast("OptRead | None", self._held())

    def _line_under_cursor(self) -> Line | None:
        shown = self.figures_now()
        if shown is None or not shown.lines:
            return None
        return shown.lines[min(self._cursor, len(shown.lines) - 1)]

    def _copy_under_cursor(self) -> OptCopy | None:
        """Copy the row under the cursor; the source's own weights were not fitted."""
        shown, held = self.figures_now(), self._opt_read()
        line = self._line_under_cursor()
        if shown is None or held is None or line is None or line.row is None:
            return None
        weights = None if line.result is None else line.result.weights
        if weights is None:
            return None
        dropped = self.dropped_names()
        return copy_of(
            held, shown.period, dropped, weights=weights, label=line.row.label
        )

    def _frame_key(self) -> FrameKey | None:
        held, identity = self._opt_read(), self.book_identity()
        if held is None or identity is None or held.source is None or held.opt is None:
            return None
        window = self.selection().window
        return FrameKey(
            identity.symbol, held.source, held.stamp, window, self.dropped_names()
        )

    def _wanted(self, key: FrameKey, frame: Frame) -> list[_Wanted]:
        """List the lines the table shows, each with what its result is kept by."""
        if frame.days < MIN_SHARED_DAYS:
            return []
        lines = []
        if frame.has_weights:
            lines.append(_Wanted(NOW_NUMBER, NOW_LABEL, LineKey(*key, None, ())))
        saved, views = self._opt.saved_rows, self._opt.views_of(key.source)
        for number, row in enumerate(() if saved is None else saved.rows, start=1):
            used = views if uses_views(row) else ()
            line_key = LineKey(*key, row, used)
            lines.append(_Wanted(str(number), row.label, line_key))
        return lines

    def _detail(self, frame: Frame, line: Line, width: int) -> tuple[str, ...]:
        held = cast("OptRead", self._held())
        opt = cast("OptBook", held.opt)
        views = self._opt.views_of(cast("LabSource", held.source))
        used = views if line.row is not None and uses_views(line.row) else ()
        return detail_lines(
            line,
            profile=profile_values(opt.constraint_set),
            context=frame.context(used),
            barred=opt.barred,
            width=width,
        )

    def _move(self, row: int) -> None:
        shown = self.figures_now()
        if shown is None or not 0 <= row < len(shown.lines):
            return
        self._cursor = row
        self.query_one(f"#{_DETAIL_ID}", VerticalScroll).scroll_home(animate=False)
        self.redraw()

    def _fit_table(self, rows: int) -> None:
        """Give the table a line for each row while the detail keeps a few under it."""
        table = self.query_one(PickList)
        body = cast("Widget", table.parent)
        # The line naming the column groups sits above the table.
        room = body.size.height - 1 - _MIN_DETAIL_LINES
        table.styles.height = max(_MIN_TABLE_LINES, min(rows + 1, room))
        table.call_after_refresh(table.reveal, self._cursor)


def _step(book: OptBook, key: FrameKey | LineKey) -> Frame | RowResult:
    """Compute, on a worker, the data's frame or one line's result."""
    from fund import lab_opt_figures, lab_optimise

    views = key.views if isinstance(key, LineKey) else ()
    inputs, period = lab_optimise.opt_inputs(
        book, window=key.window, dropped=key.dropped, views=views
    )
    if not isinstance(key, LineKey):
        return frame_of(book, inputs, period)
    if key.row is None:
        weights = inputs.current or {}
        return lab_opt_figures.now_result(weights, inputs, barred=book.barred)
    return lab_opt_figures.row_result(key.row, inputs, barred=book.barred)


def form_source_of(opt: OptBook, context: RowContext) -> FormSource:
    """Return what a row or the frontier's limits are typed against.

    Args:
        opt: What was read about the source.
        context: What decides which settings act.

    Returns:
        The form's source.
    """
    sectors = sorted({each for split in opt.sector_split.values() for each in split})
    return FormSource(
        context=context,
        profile=profile_values(opt.constraint_set),
        tickers=tuple(opt.book.tickers),
        sectors=tuple(sectors),
    )


def copy_of(
    read: OptRead,
    period: Period,
    dropped: frozenset[str],
    *,
    weights: Mapping[str, float],
    label: str,
) -> OptCopy:
    """Copy weights with the names and period they were fitted on, for RISK and PORT.

    Args:
        read: The read the weights were computed from; it has a book.
        period: The span of the returns they were fitted on, which has both ends.
        dropped: Names left out of the fit.
        weights: Weight of each name.
        label: What RISK and PORT call them.

    Returns:
        The copy.
    """
    prices = cast("LabBook", read.book).prices
    return OptCopy(
        weights=dict(weights),
        tickers=tuple(str(name) for name in prices.columns if name not in dropped),
        start=cast("dt.date", period.start),
        end=cast("dt.date", period.end),
        label=label,
    )


def frame_of(book: OptBook, inputs: OptInputs, period: Period) -> Frame:
    """Say what a source's data lets the rows and curves do.

    Args:
        book: What was read about the source.
        inputs: The returns it is fitted on.
        period: The span of those returns.

    Returns:
        The frame.
    """
    covered = inputs.benchmark is not None
    return Frame(
        period=period,
        days=period.days,
        names=inputs.returns.shape[1],
        periods=inputs.periods,
        has_weights=inputs.current is not None,
        has_benchmark=covered,
        benchmark_uncovered=book.benchmark_prices is not None and not covered,
    )


def _failed(row: OptRow | None) -> RowResult:
    return RowResult(
        row=row,
        weights=None,
        fitted=None,
        held_out=None,
        max_drawdown=None,
        cvar_95=None,
        largest=None,
        names=0,
        effective_names=None,
        breaches=(),
        reason=_UNCOMPUTED_ROW,
        notes=(),
    )
