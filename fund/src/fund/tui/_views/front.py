"""FRONT: the efficient frontier of a source's names, under limits and without them.

It takes the source, window and left-out names of the list screens and the saved rows of
OPT. Its worker reads once, then computes one thing at a time: the single points, then
each curve with the main one first, then where each row sits. Every result is kept by
everything it was computed from, so a change computes again only what it touched. The
one thing written is the risk measure and the limits, saved beside the rows. ``v`` shows
the point under the cursor on RISK, as a copy that is never saved.

At module scope this imports Textual, the stdlib and pure modules only; the computation
is imported inside the worker's function, so ``import fund.tui.app`` stays light.
"""

from __future__ import annotations

import math
from dataclasses import replace
from functools import partial
from typing import TYPE_CHECKING, Any, ClassVar, NamedTuple, Protocol, cast

from rich.text import Text
from textual.binding import Binding
from textual.containers import VerticalScroll
from textual.widgets import Static

from fund.analysis_types import MIN_SHARED_DAYS
from fund.opt_rules import profile_values
from fund.opt_types import Curve, CurveKind, FrontierChoice, frontier_row
from fund.tui._views.analysis_reads import answering
from fund.tui._views.anr_model import layout_width
from fund.tui._views.front_model import (
    FRONT_LIMITS,
    MEASURES,
    Addition,
    CurveLine,
    Dots,
    Figure,
    RowLine,
    RowPoint,
    Shown,
    above_line,
    additions_on,
    axis_labels,
    chart_parts,
    curve_kinds,
    curve_refusal,
    legend_entries,
    limits_of,
    list_lines,
    main_points,
    marks_line,
    most_names_applies,
    point_at,
    point_label,
    point_lines,
    settings_lines,
    status_lines,
    store_sentence,
    walked,
)
from fund.tui._views.instrument_detail import DetailIdentity, DetailStatus
from fund.tui._views.lab_view import LabView
from fund.tui._views.opt import (
    OPEN_ON_RISK_BINDING,
    FrameKey,
    LineKey,
    OptShell,
    copy_of,
    form_source_of,
    frame_of,
)
from fund.tui._views.opt_dialogs import ChooseScreen, RowFormScreen
from fund.tui._views.opt_editing import RowEditingShell
from fund.tui._views.opt_model import (
    MEASURE_WORDS,
    header_note,
    rows_sentence,
    uses_views,
)
from fund.tui._views.opt_reads import make_opt_read
from fund.tui._views.shell import _short_session
from fund.tui._views.sourced_view import FIGURES_ID, LEAVE_OUT_BINDINGS
from fund.tui._views.stored_text import wrap_text
from fund.tui._views.table_widgets import set_line
from fund.tui.charts import ChartView, style_for
from fund.tui.charts.builders import frontier_spec

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping, Sequence

    from textual.app import ComposeResult
    from textual.binding import BindingType

    from fund.analysis_types import OptCopy
    from fund.lab_optimise import OptInputs
    from fund.lab_types import LabBook
    from fund.opt_types import OptBook, OptRow, RowResult, SettingValue
    from fund.tui._views.front_model import LegendEntry
    from fund.tui._views.instrument_detail import DetailAnswer, DetailOutcome
    from fund.tui._views.lab_reads import LabRead
    from fund.tui._views.opt_form_model import FormSource
    from fund.tui._views.opt_model import Frame
    from fund.tui._views.opt_reads import OptRead

__all__ = ["FrontierShell", "FrontierView", "LimitsScreen"]

_SCROLL_ID = "front-scroll"
_SETTINGS_ID = "front-settings"
_STAND_IN_ID = "front-stand-in"
_CHART_ID = "front-chart"
_LEGEND_ID = "front-legend"
# The kind of read in an identity; the portfolio is its symbol.
_READ = "front"
_CHART_SHARE = 0.5
_CHART_MIN_ROWS = 8
# Under this the chart has no room for its axes beside a curve.
_CHART_MIN_COLUMNS = 30
_TOO_NARROW = "A wider panel draws the chart; the list below has every row."
_NOTHING_YET = "computing…"
_UNCOMPUTED_CURVE = "This curve could not be computed."
_LIMITS_TITLE = "Limits of the frontier"
_LEGEND_GAP = "   "
_LEGEND_DOT = "●"
# Kept results cover many switches of measure and limits, then the oldest goes.
_MOST_KEPT = 128
_POINT_STEPS: dict[str, int] = {"previous_point": -1, "next_point": 1}
_SAVED_CHOICES = frozenset({"choose_measure", "change_limits"})
_TOGGLES = frozenset({"toggle_without_limits", "toggle_held_out", "toggle_by_estimate"})


class _DotsKey(NamedTuple):
    frame: FrameKey
    measure: str


class _CurveKey(NamedTuple):
    frame: FrameKey
    kind: CurveKind
    choice: FrontierChoice


class _RowKey(NamedTuple):
    line: LineKey
    measure: str


_Key = _DotsKey | _CurveKey | _RowKey


class _Planned(NamedTuple):
    kind: CurveKind
    key: _CurveKey
    refusal: str | None


class FrontierShell(OptShell, RowEditingShell, Protocol):
    """What the screen needs of the app: the rows, their results and their changes."""


class LimitsScreen(RowFormScreen):
    """The row form narrowed to the limits of the frontier.

    It dismisses the typed row, whose limits
    :func:`~fund.tui._views.front_model.limits_of` reads.
    """

    HAS_LABEL = False
    SETTINGS = FRONT_LIMITS


class FrontierView(LabView):
    """A chart of efficient frontiers with every row of OPT placed on it.

    ``←`` and ``→``, or a click on the chart, walk the main curve; the weights of the
    point are listed under the chart, and ``↑``, ``↓`` and the page keys scroll; ``v``
    shows them on RISK. ``z`` picks the risk measure and ``c`` the limits, both saved
    beside the rows. ``j``, ``h`` and ``m`` draw the curve without limits, the held-out
    curve and a curve for each estimate. ``x`` and ``X`` leave names out and put them
    back, ``r`` reads and computes everything again. The other keys are those of the
    list screens.
    """

    BODY_SCROLL_ID: ClassVar[str | None] = _SCROLL_ID

    BINDINGS: ClassVar[list[BindingType]] = [
        *LEAVE_OUT_BINDINGS,
        Binding("left", "previous_point", "Previous point"),
        Binding("right", "next_point", "Next point"),
        Binding("z", "choose_measure", "Risk measure"),
        Binding("c", "change_limits", "Limits"),
        Binding("j", "toggle_without_limits", "Without limits"),
        Binding("h", "toggle_held_out", "Held out"),
        Binding("m", "toggle_by_estimate", "By estimate"),
        OPEN_ON_RISK_BINDING,
    ]

    DEFAULT_CSS = f"""
    FrontierView #{_SCROLL_ID} {{ height: 1fr; }}
    FrontierView #{_SETTINGS_ID} {{ height: auto; text-style: bold; }}
    FrontierView #{_STAND_IN_ID} {{ height: auto; }}
    FrontierView #{_LEGEND_ID} {{ height: auto; }}
    FrontierView #{FIGURES_ID} {{ height: auto; }}
    """

    def __init__(self, view_key: str, view_title: str, **kwargs: Any) -> None:
        super().__init__(view_key, view_title, **kwargs)
        self._frames: dict[FrameKey, Frame] = {}
        self._done: dict[_Key, Any] = {}
        self._toggled: dict[Addition, bool] = {}
        self._cursor = 0

    def compose_body(self) -> ComposeResult:
        """Yield the settings, the chart, its legend and the figures, which scroll."""
        with VerticalScroll(id=_SCROLL_ID, can_focus=False):
            yield Static("", id=_SETTINGS_ID, markup=False)
            yield Static("", id=_STAND_IN_ID, markup=False)
            yield ChartView(id=_CHART_ID, host_selects=True)
            yield Static("", id=_LEGEND_ID, markup=False)
            yield Static("", id=FIGURES_ID, markup=False)

    # --- the read -------------------------------------------------------------------

    def book_read(
        self, request: int, identity: DetailIdentity
    ) -> Callable[[], DetailAnswer]:
        """Build the read of the source and of what its curves are fitted on.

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
        key, held, choice = self._frame_key(), self._opt_read(), self._choice()
        if key is None or held is None or choice is None:
            return None
        pending = [
            DetailIdentity(key.portfolio, _READ, each)
            for each in self._pending(key, choice)
        ]
        if not pending:
            return None
        # What is already running is not started again for one listed before it.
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
            book: What the curves are fitted on.

        Returns:
            A function that never raises; its answer's outcome is the single points,
            one curve, one row's place or the exception.
        """
        key = cast("_Key", identity.detail_key)
        kept = None
        if isinstance(key, _RowKey):
            kept = self._front.row_results.get(key.line)
        return answering(request, identity, partial(_step, book, key, kept))

    def take_figures(self, identity: DetailIdentity, outcome: DetailOutcome) -> None:
        """Keep one step's answer; a curve or row that failed is not tried again."""
        key = cast("_Key", identity.detail_key)
        if outcome.status is DetailStatus.PAINT:
            self._keep(key, outcome.value)
        elif isinstance(key, _DotsKey):
            # Nothing can be drawn without them, so the sentence stays until Reload.
            return
        else:
            self._keep(key, self._failed(key))
            self._failure = ""
        # The channel never asks again for what it last asked, and a Reload may have
        # forgotten what was just answered.
        self._figures.reset()

    def figures_now(self) -> Shown | None:
        """Return what is to be drawn of the choice now made, computed or not yet."""
        key, choice = self._frame_key(), self._choice()
        frame = None if key is None else self._frames.get(key)
        if key is None or choice is None or frame is None:
            return None
        dots = self._done.get(_DotsKey(key, choice.risk_measure))
        curves = tuple(
            CurveLine(planned.kind, self._curve_held(planned))
            for planned in self._planned(key, choice, frame)
        )
        rows = tuple(
            RowLine(number, row.label, self._done.get(row_key))
            for number, row, row_key in self._rows(key, choice.risk_measure)
        )
        names, now = ((), None) if dots is None else (dots.names, dots.now)
        return Shown(frame, curves, names, now, rows)

    def figure_options(self) -> dict[str, Any]:
        """Return the rows, views and switches, whose change repaints and computes."""
        held = self._opt_read()
        source = None if held is None else held.source
        return {
            "rows": self._front.saved_rows,
            "unreached": self._front.rows_store_failed,
            "views": () if source is None else self._front.views_of(source),
            "toggled": tuple(sorted(self._toggled.items())),
        }

    # --- words and painting ---------------------------------------------------------

    def header_lines(self, read: OptRead, analysis: Shown) -> Sequence[str]:
        """Say which history the curves cover, and among how many names they choose."""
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
        """Say why the history gives no figures, or what the saved rows cannot do."""
        saved = self._front.saved_rows
        readable = saved is None or saved.readable
        shared = super().figures_sentence(book, analysis)
        return shared or store_sentence(readable, self._front.rows_store_failed)

    def working_sentence(self, book: LabBook) -> str:
        """Say whether the rows are still read or the figures worked out."""
        if self._front.saved_rows is None:
            return rows_sentence(None, False)
        return super().working_sentence(book)

    def can_draw(self, analysis: Shown) -> bool:
        """Draw once the history is long enough to measure anything on."""
        return analysis.frame.days >= MIN_SHARED_DAYS

    def draw_body(self, analysis: Shown, book: LabBook) -> None:
        """Draw the settings, the chart, the legend and the figures."""
        width = layout_width(self.size.width)
        choice = cast("FrontierChoice", self._choice())
        # A curve still computed must not send the cursor back to its first point.
        if count := len(main_points(analysis)):
            self._cursor = walked(self._cursor, 0, count)
        context = analysis.frame.context(())
        said = settings_lines(choice, self._profile(), context, width)
        self._write(_SETTINGS_ID, said)
        self._draw_chart(analysis, choice.risk_measure)
        legend = self.query_one(f"#{_LEGEND_ID}", Static)
        legend.update(_legend(legend_entries(analysis), width))
        self._write(FIGURES_ID, self._figure_lines(analysis, choice, width))

    def after_repaint(self) -> None:
        """Have the footer ask again which keys act."""
        # Textual composes it only when the focus moves, which is before the rows and
        # the source have been read.
        self.refresh_bindings()

    # --- keys and clicks ------------------------------------------------------------

    def action_previous_point(self) -> None:
        """Show the point before on the main curve."""
        self._step_point(-1)

    def action_next_point(self) -> None:
        """Show the point after on the main curve."""
        self._step_point(1)

    def on_chart_view_clicked(self, message: ChartView.Clicked) -> None:
        """Show the point of the main curve nearest in risk to the click."""
        message.stop()
        shown = self.figures_now()
        points = () if shown is None else main_points(shown)
        if points:
            self._cursor = point_at(points, message.x)
            self.redraw()

    def action_choose_measure(self) -> None:
        """Ask for the risk measure of the frontier, which is then saved."""
        choice = self._choice()
        if choice is None or not self._editable():
            return
        choices = [(MEASURE_WORDS[each], each) for each in MEASURES]
        screen = ChooseScreen("Which risk measure?", choices, choice.risk_measure)
        self.app.push_screen(screen, self._save_measure)

    def action_change_limits(self) -> None:
        """Ask for the limits of the frontier, which are then saved."""
        source, choice = self.form_source(), self._choice()
        if source is None or choice is None or not self._editable():
            return
        row = frontier_row(choice, source.profile)
        screen = LimitsScreen(row, source, title=_LIMITS_TITLE)
        self.app.push_screen(screen, self._save_limits)

    def action_toggle_without_limits(self) -> None:
        """Draw the curve without limits, or take it off."""
        self._toggle(Addition.WITHOUT_LIMITS)

    def action_toggle_held_out(self) -> None:
        """Draw the held-out curve, or take it off."""
        self._toggle(Addition.HELD_OUT)

    def action_toggle_by_estimate(self) -> None:
        """Draw a curve for each estimate, or take them off."""
        self._toggle(Addition.BY_ESTIMATE)

    def action_open_on_risk(self) -> None:
        """Show the weights of the point under the cursor on RISK."""
        copy = self._copy_under_cursor()
        if copy is not None:
            self._front.open_copy(copy)

    def form_source(self) -> FormSource | None:
        """Return what the limits are typed against; ``None`` before the read."""
        held, shown = self._opt_read(), self.figures_now()
        if held is None or shown is None or held.opt is None:
            return None
        return form_source_of(held.opt, shown.frame.context(()))

    def action_reload(self) -> None:
        """Forget every result, then read the rows, the lists and the source again."""
        self._front.forget_results()
        self._done.clear()
        self._frames.clear()
        self._figures.reset()
        self._front.read_rows()
        super().action_reload()

    def update_analysis(self) -> None:
        """Ask for the rows when first shown, then read and compute."""
        if self.app.is_running and self.display:
            self._front.want_rows()
        super().update_analysis()

    def check_action(self, action: str, parameters: tuple[object, ...]) -> bool:
        """Say whether a key would do anything now, which greys out its chip."""
        if action in _POINT_STEPS:
            return self._can_step(_POINT_STEPS[action])
        if action in _SAVED_CHOICES:
            return self._editable() and self.form_source() is not None
        if action in _TOGGLES:
            return self.figures_now() is not None
        if action == OPEN_ON_RISK_BINDING.action:
            return self._copy_under_cursor() is not None
        return super().check_action(action, parameters)

    # --- what is held ---------------------------------------------------------------

    @property
    def _front(self) -> FrontierShell:
        return cast("FrontierShell", self.app)

    def _opt_read(self) -> OptRead | None:
        return cast("OptRead | None", self._held())

    def _choice(self) -> FrontierChoice | None:
        """Return the saved measure and limits; ``None`` before they are read."""
        saved = self._front.saved_rows
        return None if saved is None else saved.frontier

    def _profile(self) -> Mapping[str, SettingValue]:
        held = self._opt_read()
        if held is None or held.opt is None:
            return {}
        return profile_values(held.opt.constraint_set)

    def _editable(self) -> bool:
        saved = self._front.saved_rows
        return saved is not None and saved.readable

    def _copy_under_cursor(self) -> OptCopy | None:
        """Copy the point of the main curve under the cursor, once it has one."""
        shown, held, choice = self.figures_now(), self._opt_read(), self._choice()
        points = () if shown is None else main_points(shown)
        if shown is None or held is None or choice is None or not points:
            return None
        at = walked(self._cursor, 0, len(points))
        return copy_of(
            held,
            shown.period,
            self.dropped_names(),
            weights=points[at].weights,
            label=point_label(at + 1, choice.risk_measure),
        )

    def _frame_key(self) -> FrameKey | None:
        held, identity = self._opt_read(), self.book_identity()
        if held is None or identity is None or held.source is None or held.opt is None:
            return None
        window = self.selection().window
        return FrameKey(
            identity.symbol, held.source, held.stamp, window, self.dropped_names()
        )

    def _planned(
        self, key: FrameKey, choice: FrontierChoice, frame: Frame
    ) -> list[_Planned]:
        """List the curves asked for, the main one first, with why one is greyed."""
        most = self._most_names(choice, frame)
        planned = []
        for kind in curve_kinds(additions_on(self._toggled, most)):
            # Without limits, a change of limits must not compute the curve again.
            without = kind is CurveKind.WITHOUT_LIMITS
            used = FrontierChoice(choice.risk_measure) if without else choice
            refusal = curve_refusal(kind, choice.risk_measure, frame.names, most)
            planned.append(_Planned(kind, _CurveKey(key, kind, used), refusal))
        return planned

    def _most_names(self, choice: FrontierChoice, frame: Frame) -> bool:
        return most_names_applies(choice, self._profile(), frame.context(()))

    def _rows(self, key: FrameKey, measure: str) -> list[tuple[str, OptRow, _RowKey]]:
        """List the saved rows, each with what its place is kept by."""
        saved = self._front.saved_rows
        views = self._front.views_of(key.source)
        rows = () if saved is None else saved.rows
        return [
            (
                str(number),
                row,
                _RowKey(LineKey(*key, row, views if uses_views(row) else ()), measure),
            )
            for number, row in enumerate(rows, start=1)
        ]

    def _pending(self, key: FrameKey, choice: FrontierChoice) -> list[_Key]:
        """List what is shown and not computed, in the order to compute it."""
        dots = _DotsKey(key, choice.risk_measure)
        if dots not in self._done:
            return [dots]
        frame = self._frames[key]
        if frame.days < MIN_SHARED_DAYS:
            return []
        curves: list[_Key] = [
            planned.key
            for planned in self._planned(key, choice, frame)
            if planned.refusal is None and planned.key not in self._done
        ]
        rows = self._rows(key, choice.risk_measure)
        return curves + [each for _, _, each in rows if self._unplaced(each)]

    def _unplaced(self, key: _RowKey) -> bool:
        """Say whether a row has no place, or one of a result since replaced."""
        placed = self._done.get(key)
        kept = self._front.row_results.get(key.line)
        return placed is None or placed.result is not kept

    def _curve_held(self, planned: _Planned) -> Curve | None:
        if planned.refusal is not None:
            return Curve(planned.kind, (), planned.refusal)
        return self._done.get(planned.key)

    def _keep(self, key: _Key, value: Any) -> None:
        if isinstance(key, _DotsKey):
            self._frames[key.frame] = value.frame
        elif isinstance(key, _RowKey) and value.result is not None:
            # OPT shows the same rows, so what is computed here is not computed there.
            self._front.row_results.setdefault(key.line, value.result)
        self._done[key] = value
        if len(self._done) > _MOST_KEPT:
            del self._done[next(iter(self._done))]

    def _failed(self, key: _CurveKey | _RowKey) -> Curve | RowPoint:
        if isinstance(key, _CurveKey):
            return Curve(key.kind, (), _UNCOMPUTED_CURVE)
        # Nothing is written to the app's results: OPT may yet compute the row.
        return RowPoint(self._front.row_results.get(key.line), None)

    # --- painting and keys ----------------------------------------------------------

    def _write(self, widget_id: str, lines: Sequence[str]) -> None:
        self.query_one(f"#{widget_id}", Static).update("\n".join(lines))

    def _draw_chart(self, shown: Shown, measure: str) -> None:
        narrow = self.size.width < _CHART_MIN_COLUMNS
        stand_in = self.query_one(f"#{_STAND_IN_ID}", Static)
        set_line(stand_in, _TOO_NARROW if narrow else "")
        chart = self.query_one(f"#{_CHART_ID}", ChartView)
        chart.display = not narrow
        if narrow:
            return
        rows = round(self.size.height * _CHART_SHARE)
        chart.styles.height = max(_CHART_MIN_ROWS, rows)
        parts = chart_parts(shown, self._cursor)
        if not parts.curves and not parts.marks:
            chart.set_spec(None, message=_NOTHING_YET)
            return
        across, up = axis_labels(measure)
        spec = frontier_spec(
            parts.curves, parts.marks, parts.selected, x_label=across, y_label=up
        )
        chart.set_spec(spec)

    def _figure_lines(
        self, shown: Shown, choice: FrontierChoice, width: int
    ) -> tuple[str, ...]:
        held = cast("OptRead", self._held())
        barred = cast("OptBook", held.opt).barred
        measure = choice.risk_measure
        return (
            *point_lines(shown, self._cursor, measure, barred, width),
            *_wrapped(above_line(shown), width),
            *status_lines(shown, width),
            "",
            *list_lines(shown, measure, width),
            *_wrapped(marks_line(shown), width),
        )

    def _point_count(self) -> int:
        shown = self.figures_now()
        return 0 if shown is None else len(main_points(shown))

    def _can_step(self, step: int) -> bool:
        count = self._point_count()
        at = walked(self._cursor, 0, count)
        return walked(at, step, count) != at

    def _step_point(self, step: int) -> None:
        if count := self._point_count():
            self._cursor = walked(walked(self._cursor, 0, count), step, count)
            self.redraw()

    def _toggle(self, addition: Addition) -> None:
        key, choice = self._frame_key(), self._choice()
        frame = None if key is None else self._frames.get(key)
        if frame is None or choice is None:
            return
        on = additions_on(self._toggled, self._most_names(choice, frame))
        self._toggled[addition] = addition not in on
        self.update_analysis()

    def _save_measure(self, measure: str | None) -> None:
        if measure is not None:
            self._save(risk_measure=measure)

    def _save_limits(self, row: OptRow | None) -> None:
        if row is not None:
            self._save(limits=limits_of(row))

    def _save(self, **changed: Any) -> None:
        self._front.change_rows(
            lambda saved: replace(saved, frontier=replace(saved.frontier, **changed))
        )


def _wrapped(text: str, width: int) -> tuple[str, ...]:
    return wrap_text(text, width) if text else ()


def _legend(entries: Sequence[LegendEntry], width: int) -> Text:
    """Lay the legend out, breaking between curves only."""
    legend, used = Text(), 0
    for entry in entries:
        size = len(f"{entry.letter} {_LEGEND_DOT} {entry.words}")
        if used and used + len(_LEGEND_GAP) + size > width:
            legend.append("\n")
            used = 0
        elif used:
            legend.append(_LEGEND_GAP)
            used += len(_LEGEND_GAP)
        legend.append(f"{entry.letter} ")
        legend.append(_LEGEND_DOT, style=style_for(entry.style))
        legend.append(f" {entry.words}")
        used += size
    return legend


def _step(book: OptBook, key: _Key, kept: RowResult | None) -> Any:
    """Compute, on a worker, the single points, one curve or one row's place."""
    from fund import lab_frontier, lab_opt_figures, lab_optimise

    at = key.line if isinstance(key, _RowKey) else key.frame
    views = key.line.views if isinstance(key, _RowKey) else ()
    inputs, period = lab_optimise.opt_inputs(
        book, window=at.window, dropped=at.dropped, views=views
    )
    if isinstance(key, _CurveKey):
        return lab_frontier.curve(key.kind, inputs, key.choice)
    figure = partial(_figure, key.measure, inputs)
    if isinstance(key, _DotsKey):
        frame = frame_of(book, inputs, period)
        if period.days < MIN_SHARED_DAYS:
            return Dots(frame, (), None)
        names = (figure({str(name): 1.0}) for name in inputs.returns.columns)
        drawn = tuple(each for each in names if each is not None)
        return Dots(frame, drawn, figure(inputs.current or {}))
    result = kept
    if result is None:
        row = cast("OptRow", key.line.row)
        result = lab_opt_figures.row_result(row, inputs, barred=book.barred)
    return RowPoint(result, figure(result.weights or {}))


def _figure(
    measure: str, inputs: OptInputs, weights: Mapping[str, float]
) -> Figure | None:
    """Place weights on the chart; ``None`` when nothing is held or measurable."""
    from fund import lab_frontier

    held = {name: weight for name, weight in weights.items() if weight > 0.0}
    if not held:
        return None
    gained, risk = lab_frontier.history_point(
        inputs.returns, held, measure, inputs.periods
    )
    if not (math.isfinite(risk) and math.isfinite(gained)):
        return None
    return Figure(risk, gained)
