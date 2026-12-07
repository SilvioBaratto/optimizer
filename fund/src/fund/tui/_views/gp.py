"""The GP view: a price chart of one listing, drawn from its stored daily bars.

``GpView`` follows the workspace ticker, which is the listing's Yahoo symbol. A poll
tick reads the bars of that symbol, and those of the focused portfolio's benchmark, on a
worker through ``fund.observe``; the pure builders in ``fund.tui.charts.builders`` turn
them into a spec and a :class:`~fund.tui.charts.ChartView` draws it. Switching the
style, the scale or the comparison rebuilds the spec from the bars already read, without
a new read; only the ``MAX`` range, a new ticker or a new portfolio reads again. A new
ticker opens on the ``1Y`` range although five years are read, so the longer ranges need
no second read.

At module scope this imports Textual, the chart engine, the stdlib and the
agent-stack-free ``fund.observe``, so ``import fund.tui.app`` stays light.
"""

from __future__ import annotations

import time
import uuid
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, ClassVar

from textual import events
from textual.app import ComposeResult
from textual.css.query import NoMatches
from textual.widgets import Static

from fund import observe
from fund.tui._views.shell import ShellView, _short_session
from fund.tui.charts import ChartView, ToggleSpec
from fund.tui.charts.builders import BarData, PriceStyle, price_spec
from fund.tui.charts.controller import RangeKey
from fund.tui.charts.frame import clean_text

if TYPE_CHECKING:
    from collections.abc import Callable
    from contextlib import AbstractContextManager

    from sqlalchemy.orm import Session

    from fund.observe import PriceSeries
    from fund.tui.charts.model import ChartSpec

__all__ = ["DEFAULT_YEARS", "OPENING_RANGE", "REFRESH_SECONDS", "GpView"]

# The bars change once a day, so a chart that stays open reads again only now and then.
REFRESH_SECONDS = 300.0
# "5Y" is the longest button short of MAX, so one read of five years serves them all.
DEFAULT_YEARS = 5
# A year of daily bars fills a chart without crowding it; the five years read stay a
# button away.
OPENING_RANGE = RangeKey.Y1

_CHART_ID = "gp-chart"
_NAME_CHARS = 60
_SYMBOL_CHARS = 32
_UNIT_CHARS = 12
_MIN_BARS = 2
_ADJUSTED_NOTE = "split and dividend adjusted"
# For a header that would otherwise run past the width of the view.
_ADJUSTED_SHORT = "split+div adjusted"
_LINK_MESSAGE = "no instrument linked: link an instrument in the command bar (press /)"

# The keys carry a prefix so that none can equal the label of a series, which the chart
# widget would read as a request to hide that series.
_STYLE_KEYS: dict[str, PriceStyle] = {
    "style:candles": PriceStyle.CANDLES,
    "style:line": PriceStyle.LINE,
    "style:area": PriceStyle.AREA,
}
_STYLE_LABELS: dict[PriceStyle, str] = {
    PriceStyle.CANDLES: "Candles",
    PriceStyle.LINE: "Line",
    PriceStyle.AREA: "Area",
}
_LOG_KEY = "scale:log"
_COMPARE_KEY = "compare:benchmark"

# A module attribute so a test can move the clock without touching time.monotonic.
_clock = time.monotonic


@dataclass(frozen=True)
class _GpRead:
    """One read of GP: the bars of a symbol and of the benchmark of a portfolio.

    Attributes:
        symbol: The symbol the read was started for.
        portfolio_id: The focused portfolio when the read started, or ``None``.
        years: How many years back the read opened its window, or ``None`` for all bars.
        series: The symbol's bars; ``None`` when the read failed.
        benchmark_symbol: The mandate's benchmark symbol, or ``None`` for none.
        benchmark: The benchmark's bars; ``None`` when there is no benchmark, when it is
            the symbol itself, or when the read failed.
        exc: What the read raised, else ``None``.
    """

    symbol: str
    portfolio_id: uuid.UUID | None
    years: int | None
    series: PriceSeries | None = None
    benchmark_symbol: str | None = None
    benchmark: PriceSeries | None = None
    exc: BaseException | None = None


def _read_gp(
    session_factory: Callable[[], AbstractContextManager[Session]],
    symbol: str,
    portfolio_id: uuid.UUID | None,
    years: int | None,
) -> _GpRead:
    """Read the bars of ``symbol`` and of the benchmark of ``portfolio_id``.

    Runs on a worker thread, so it takes the session factory rather than reaching for
    the app. A failure is returned, not raised, so the poll loop stays alive and the
    view can say what happened.
    """
    benchmark_symbol: str | None = None
    benchmark: PriceSeries | None = None
    try:
        with _short_session(session_factory) as session:
            series = observe.price_series(session, symbol, years=years)
            if portfolio_id is not None:
                benchmark_symbol = observe.benchmark_symbol(session, portfolio_id)
            # Comparing an instrument with itself would draw two identical lines.
            if benchmark_symbol is not None and benchmark_symbol != symbol:
                benchmark = observe.price_series(session, benchmark_symbol, years=years)
    except Exception as exc:  # any read failure becomes a message, never a crash
        return _GpRead(symbol, portfolio_id, years, exc=exc)
    return _GpRead(symbol, portfolio_id, years, series, benchmark_symbol, benchmark)


def _plain(text: str | None, limit: int) -> str:
    return clean_text(text or "", limit)


def _bar_data(series: PriceSeries) -> BarData:
    return BarData(
        series.symbol,
        series.price_unit,
        series.asof,
        series.dates,
        series.open,
        series.high,
        series.low,
        series.close,
        series.volume,
    )


def _no_bars_message(series: PriceSeries, symbol: str, years: int | None) -> str:
    delisted = series.status is observe.PriceStatus.DELISTED
    status = "is delisted and has" if delisted else "has"
    window = "" if years is None else f" in the last {years} years"
    hint = "" if years is None else "; MAX reads all stored bars"
    return f"{symbol} {status} no stored daily bars{window}{hint}"


def _no_chart_message(series: PriceSeries, years: int | None) -> str | None:
    """The sentence that stands in for the chart, or ``None`` when there is a chart.

    The status alone cannot decide: a delisted listing may have bars or none, so the
    dates are what is tested.
    """
    symbol = _plain(series.symbol, _SYMBOL_CHARS)
    if series.status is observe.PriceStatus.NO_INSTRUMENT:
        return f"no instrument in the universe has the symbol {symbol}"
    if not series.dates:
        return _no_bars_message(series, symbol, years)
    if len(series.dates) < _MIN_BARS:
        return f"not enough history to draw a chart: {symbol} has only one stored bar"
    return None


def _benchmark_problem(benchmark: PriceSeries | None) -> str | None:
    """Why a benchmark cannot be compared, in words, or ``None`` when it can."""
    if benchmark is None:
        return "is this instrument itself"
    if benchmark.status is observe.PriceStatus.NO_INSTRUMENT:
        return "is not in the universe"
    if not benchmark.dates:
        return "has no stored daily bars"
    if len(benchmark.dates) < _MIN_BARS:
        return "has too little history"
    return None


def _join_header(
    series: PriceSeries, compared: PriceSeries | None, adjustment: str
) -> str:
    symbol = _plain(series.symbol, _SYMBOL_CHARS)
    name = _plain(series.name, _NAME_CHARS)
    parts = [f"{name} ({symbol})" if name else symbol]
    unit = _plain(series.price_unit, _UNIT_CHARS)
    # A compared chart counts index points, so a unit would name a scale it lacks.
    if unit and compared is None:
        parts.append(unit)
    if series.asof is not None:
        parts.append(f"as of {series.asof.isoformat()}")
    parts.append(adjustment)
    if series.status is observe.PriceStatus.DELISTED:
        parts.append("delisted")
    if compared is not None:
        parts.append(f"vs {_plain(compared.symbol, _SYMBOL_CHARS)}, rebased to 100")
    return " · ".join(parts)


def _header_text(series: PriceSeries, compared: PriceSeries | None, width: int) -> str:
    """The header line: name and symbol, unit, newest bar, adjustment, status.

    The name and the symbol come first so the listing is named even when the view cuts
    the line. The adjustment note is worded short when the full line would not fit.

    Args:
        series: The listing drawn.
        compared: The benchmark drawn against it, or ``None``. A compared chart is
            rebased to 100, so the header leaves out the price unit.
        width: Columns the line may take; zero or less means no limit is known yet.
    """
    text = _join_header(series, compared, _ADJUSTED_NOTE)
    if width <= 0 or len(text) <= width:
        return text
    return _join_header(series, compared, _ADJUSTED_SHORT)


class GpView(ShellView):
    """The price chart of the workspace ticker: candles, line or area over volume.

    The view is hidden while another function is shown and keeps its choices (style,
    scale, comparison) and the bars it read. It is polled only while visible, and
    reads when it has no bars for the current symbol, portfolio and window, when a
    read has failed, or when the last one is older than :data:`REFRESH_SECONDS`. A
    read that is answered after the symbol, the portfolio or the window changed is
    dropped.

    Attributes:
        symbol: The linked Yahoo symbol exactly as the workspace handed it, or ``None``.
        price_style: How the price pane draws the bars.
        log_scale: Whether the price pane uses a logarithmic scale.
        vs_benchmark: Whether the user asked to compare with the portfolio's
            benchmark. It has an effect only while a usable benchmark exists.
        header_text: Mirror of the header line, a headless-test hook.
        note_text: Mirror of the note line, a headless-test hook.
    """

    primary_focus: ClassVar[str | None] = f"#{_CHART_ID}"

    # The header is one line whatever the width: a wrapped second line would cost the
    # plot a row, and the ellipsis shows that the line was cut.
    DEFAULT_CSS = """
    GpView .gp-header {
        height: auto; color: $accent; text-wrap: nowrap; text-overflow: ellipsis;
    }
    GpView .gp-note { height: auto; color: $warning; }
    """

    def __init__(self, view_key: str, view_title: str, **kwargs: Any) -> None:
        super().__init__(view_key, view_title, **kwargs)
        self.symbol: str | None = None
        self.price_style = PriceStyle.CANDLES
        self.log_scale = False
        self.vs_benchmark = False
        self.header_text = ""
        self.note_text = ""
        self._years: int | None = DEFAULT_YEARS
        self._data: _GpRead | None = None
        self._failure: str | None = None
        self._read_at = 0.0
        self._dirty = True
        self._drawn = False
        self._toggles_shown: tuple[ToggleSpec, ...] | None = ()
        # Set by a MAX request: the full extent only exists once the read is answered.
        self._show_all_on_arrival = False
        # Cleared once a symbol's first chart is drawn; a refresh or a toggle after that
        # must not move a window the user chose.
        self._open_on_default_range = True

    def compose(self) -> ComposeResult:
        """Yield the header line, the note line and the chart."""
        yield Static("", id="gp-header", classes="gp-header", markup=False)
        yield Static("", id="gp-note", classes="gp-note", markup=False)
        yield ChartView(id=_CHART_ID)

    @property
    def shown_symbol(self) -> str | None:
        """The symbol whose bars the chart holds, or ``None`` before they are read."""
        return None if self._data is None else self._data.symbol

    def set_ticker(self, symbol: str | None) -> None:
        """Point the chart at a listing, or at none.

        The symbol is kept as handed over: the lookup is exact and case-sensitive, so it
        is never changed. The bars are read on the next poll tick and the chart
        repaints when they arrive.

        Args:
            symbol: The Yahoo symbol of the listing, or ``None`` for none.
        """
        cleaned = symbol or None
        if cleaned == self.symbol:
            return
        self.symbol = cleaned
        self._data = None
        self._failure = None
        self._show_all_on_arrival = False
        self._open_on_default_range = True
        self._dirty = True

    def on_resize(self, event: events.Resize) -> None:
        """Word the header again for the new width."""
        if self._data is not None:
            self._show_texts(self._drawn)

    def refresh_view(self) -> None:
        """Repaint the chart when something it shows changed since the last paint."""
        self.render_count += 1
        self._paint_if_dirty()

    def poll_task(self) -> tuple[Callable[[], Any], Callable[[Any], None]] | None:
        """Read the bars off the event loop when there is something to read.

        Returns:
            The ``(read, apply)`` pair, or ``None`` when no symbol is linked or the bars
            on hand are current, which leaves the cheap :meth:`refresh_view` path.
        """
        self._paint_if_dirty()
        symbol = self.symbol
        if symbol is None or not self._needs_read():
            return None
        portfolio_id, years = self.shell._portfolio_id, self._years
        session_factory = self.shell._session_factory

        def read() -> _GpRead:
            return _read_gp(session_factory, symbol, portfolio_id, years)

        return read, self._apply

    def on_chart_view_toggle_changed(self, event: ChartView.ToggleChanged) -> None:
        """Rebuild the chart from the bars on hand after a toggle was pressed."""
        event.stop()
        if event.key in _STYLE_KEYS:
            self.price_style = _STYLE_KEYS[event.key]
            # The three styles are one choice: the buttons are rebuilt so that pressing
            # the one that is on does not leave all three off.
            self._toggles_shown = None
        elif event.key == _LOG_KEY:
            self.log_scale = event.on
            self._toggles_shown = self._toggle_specs()
        elif event.key == _COMPARE_KEY:
            self.vs_benchmark = event.on
            self._toggles_shown = self._toggle_specs()
        self._dirty = True
        self._paint_if_dirty()

    def on_chart_view_range_chosen(self, event: ChartView.RangeChosen) -> None:
        """Ask for every stored bar on ``MAX``; the other ranges read nothing."""
        event.stop()
        if event.key is not RangeKey.MAX:
            self._show_all_on_arrival = False
        elif self.symbol is not None and self._years is not None:
            self._years = None
            self._show_all_on_arrival = True

    def _chart(self) -> ChartView | None:
        try:
            return self.query_one(f"#{_CHART_ID}", ChartView)
        except NoMatches:
            return None

    def _needs_read(self) -> bool:
        data = self._data
        if data is None or self._failure is not None:
            return True
        if (data.portfolio_id, data.years) != (self.shell._portfolio_id, self._years):
            return True
        return _clock() - self._read_at > REFRESH_SECONDS

    def _apply(self, result: _GpRead) -> None:
        """Take a finished read, unless the symbol, portfolio or window moved on."""
        if (result.symbol, result.portfolio_id, result.years) != (
            self.symbol,
            self.shell._portfolio_id,
            self._years,
        ):
            return
        self.render_count += 1
        failure = self._failure_text(result.exc)
        changed = failure != self._failure
        self._failure = failure
        if result.exc is None:
            changed = changed or result != self._data
            self._data = result
            self._read_at = _clock()
        self._dirty = self._dirty or changed
        self._paint_if_dirty()
        self._show_whole_history(result)

    def _failure_text(self, exc: BaseException | None) -> str | None:
        if exc is None:
            self._read_recovered("prices")
            return None
        self._read_failed("prices", exc)
        # The type alone: the message of a database error can carry connection details.
        return type(exc).__name__

    def _show_whole_history(self, result: _GpRead) -> None:
        if not self._show_all_on_arrival or result.exc is not None:
            return
        self._show_all_on_arrival = False
        chart = self._chart()
        if chart is not None:
            chart.action_reset_view()

    def _paint_if_dirty(self) -> None:
        if not self._dirty:
            return
        chart = self._chart()
        if chart is None:
            return
        self._dirty = False
        spec, message = self._spec_or_message()
        chart.set_spec(spec, message=message)
        self._drawn = spec is not None
        if self._drawn and self._open_on_default_range:
            self._open_on_default_range = False
            chart.show_range(OPENING_RANGE)
        self._show_toggles(chart, self._drawn)
        self._show_texts(self._drawn)

    def _spec_or_message(self) -> tuple[ChartSpec | None, str]:
        data = self._data
        if self.symbol is None:
            return None, _LINK_MESSAGE
        symbol = _plain(self.symbol, _SYMBOL_CHARS)
        if data is None or data.series is None:
            if self._failure is not None:
                return None, f"could not read the prices of {symbol} ({self._failure})"
            return None, f"reading the stored prices of {symbol}"
        message = _no_chart_message(data.series, data.years)
        if message is not None:
            return None, message
        return self._build_spec(data.series, self._compared(data)), ""

    def _compared(self, data: _GpRead) -> PriceSeries | None:
        """The benchmark to draw against the instrument, or ``None`` for no overlay."""
        usable = _benchmark_problem(data.benchmark) is None
        return data.benchmark if self.vs_benchmark and usable else None

    def _build_spec(
        self, series: PriceSeries, benchmark: PriceSeries | None
    ) -> ChartSpec:
        return price_spec(
            _bar_data(series),
            style=self.price_style,
            log=self.log_scale,
            benchmark=None if benchmark is None else _bar_data(benchmark),
            vs_benchmark=benchmark is not None,
        )

    def _toggle_specs(self) -> tuple[ToggleSpec, ...]:
        toggles = [
            ToggleSpec(key, _STYLE_LABELS[style], style is self.price_style)
            for key, style in _STYLE_KEYS.items()
        ]
        toggles.append(ToggleSpec(_LOG_KEY, "Log", self.log_scale))
        data = self._data
        if data is not None and _benchmark_problem(data.benchmark) is None:
            toggles.append(ToggleSpec(_COMPARE_KEY, "vs benchmark", self.vs_benchmark))
        return tuple(toggles)

    def _show_toggles(self, chart: ChartView, drawn: bool) -> None:
        wanted = self._toggle_specs() if drawn else ()
        if wanted != self._toggles_shown:
            chart.set_toggles(wanted)
            self._toggles_shown = wanted

    def _show_texts(self, drawn: bool) -> None:
        data = self._data
        if not drawn or data is None or data.series is None:
            header = _plain(self.symbol, _SYMBOL_CHARS)
            note = ""
        else:
            header = _header_text(data.series, self._compared(data), self.size.width)
            note = self._note(data)
        self.header_text, self.note_text = header, note
        self._set_line("#gp-header", header)
        self._set_line("#gp-note", note)

    def _note(self, data: _GpRead) -> str:
        parts: list[str] = []
        if data.benchmark_symbol is not None:
            problem = _benchmark_problem(data.benchmark)
            if problem is not None:
                name = _plain(data.benchmark_symbol, _SYMBOL_CHARS)
                parts.append(f"no benchmark comparison: {name} {problem}")
        if self._failure is not None:
            parts.append(
                f"could not refresh the prices ({self._failure}); showing the last read"
            )
        return "; ".join(parts)

    def _set_line(self, selector: str, text: str) -> None:
        line = self.query_one(selector, Static)
        line.update(text)
        line.display = bool(text)
