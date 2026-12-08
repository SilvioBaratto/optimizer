"""The ``GP`` function: a price chart of one listing, drawn from its stored daily bars.

``GpView`` follows the workspace ticker. It reads the bars of that Yahoo symbol, and the
benchmark of the focused portfolio, through ``fund.observe`` on a worker, and hands a
spec built by the pure builders to a ``ChartView``. The shell runs under Textual's
headless pilot over a SQLite file holding three listings with about 300 daily bars of a
random walk and a mandate whose benchmark is one of them. A poll tick is driven by
hand, so a test decides when a read starts and when it is answered.
"""

from __future__ import annotations

import datetime as dt
import threading
import time
from collections.abc import Callable
from contextlib import contextmanager
from types import SimpleNamespace
from typing import Any

import pytest
from _fund_fakes import PORTFOLIO_ID, make_mandate, threaded_sqlite_engine
from _gp_helpers import add_listing, random_walk_bars
from _workspace_helpers import open_view
from langgraph.checkpoint.memory import MemorySaver
from langgraph.store.memory import InMemoryStore
from portopt_db.ports import InstrumentHit
from sqlalchemy.orm import sessionmaker
from test_tui_workspace import _written, exports  # noqa: F401  (used by ``exports_env``)
from textual.pilot import Pilot
from textual.widgets import Button, Static

from fund import observe
from fund.audit import MandateRepository
from fund.tui import handoff
from fund.tui._views import gp as gp_module
from fund.tui._views.gp import GpView
from fund.tui.app import ShellApp
from fund.tui.charts import ChartView, SeriesKind, YScale
from fund.tui.charts.builders import PriceStyle
from fund.tui.charts.buttons import ToggleButton
from fund.tui.charts.scales import rebase_pane
from fund.tui.workspace import FUNCTIONS, Arrangement, LayoutSpec, LayoutStore

_SIZE = (120, 40)
_WAIT_SECONDS = 10.0
_TODAY = dt.date.today()
_BARS = 300
_LONG_HISTORY_BARS = 1700
_SYMBOL = "ABC.L"
_OTHER = "DEF.L"
_LONG = "OLD.L"
_BENCHMARK = "^FTSE"
_WIDE_NAMED = "LNG.L"
_WIDE_NAME = "Abc Holdings International Group plc"
_HOSTILE_NAME = "Evil [red]x[/] \x1b[31mred\x1b[0m plc"


@pytest.fixture
def gp_env(tmp_path):
    """A SQLite file with four listings, their bars and a mandate benchmarked on one."""
    engine = threaded_sqlite_engine(tmp_path / "gp.db")
    session_local = sessionmaker(bind=engine, autoflush=False, expire_on_commit=False)

    @contextmanager
    def get_session():
        """Yield a session on the shared engine, closed on exit."""
        session = session_local()
        try:
            yield session
        finally:
            session.close()

    with get_session() as session:
        add_listing(
            session,
            _SYMBOL,
            name="Abc plc",
            bars=random_walk_bars(_BARS, end=_TODAY, seed=1),
        )
        add_listing(
            session,
            _OTHER,
            name="Def plc",
            bars=random_walk_bars(_BARS, end=_TODAY, seed=2, start_price=50.0),
        )
        add_listing(
            session,
            _LONG,
            name="Old plc",
            bars=random_walk_bars(_LONG_HISTORY_BARS, end=_TODAY, seed=4),
        )
        add_listing(
            session,
            _BENCHMARK,
            name="FTSE 100",
            unit="GBP",
            bars=random_walk_bars(
                _BARS, end=_TODAY, seed=3, start_price=7000.0, daily_volatility=0.009
            ),
        )
        MandateRepository(session).upsert(
            make_mandate().model_copy(update={"benchmark": _BENCHMARK})
        )
        session.commit()
    yield SimpleNamespace(
        get_session=get_session,
        persistence=SimpleNamespace(
            saver=MemorySaver(), store=InMemoryStore(), pool=None
        ),
    )
    engine.dispose()


@pytest.fixture
def exports_env(request):
    """The export directory of a cockpit launched the way ``optimizer`` launches it."""
    return request.getfixturevalue("exports")


class _ReadLog:
    """Notes every ``observe.price_series`` call as ``(symbol, years)``."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch) -> None:
        self.calls: list[tuple[str, int | None]] = []
        real = observe.price_series

        def spy(session: Any, symbol: str, **kwargs: Any) -> Any:
            self.calls.append((symbol, kwargs.get("years", 5)))
            return real(session, symbol, **kwargs)

        monkeypatch.setattr(observe, "price_series", spy)

    def symbols(self) -> list[str]:
        return [symbol for symbol, _years in self.calls]


def _shell(
    env: Any,
    portfolio_id: Any = PORTFOLIO_ID,
    *,
    instrument_search: Callable[[str, int], list[InstrumentHit]] | None = None,
) -> ShellApp:
    return ShellApp(
        portfolio_id,
        session_factory=env.get_session,
        persistence=env.persistence,
        model_factory=lambda: None,
        poll_interval=30.0,
        instrument_search=instrument_search,
    )


def _seed(env: Any, symbol: str, **kwargs: Any) -> None:
    with env.get_session() as session:
        add_listing(session, symbol, **kwargs)
        session.commit()


def _screen_lines(app: ShellApp) -> list[str]:
    return [strip.text for strip in app.screen._compositor.render_strips()]


def _chart(app: ShellApp) -> ChartView:
    return app.query_one("#gp-chart", ChartView)


def _toggle_buttons(app: ShellApp) -> list[ToggleButton]:
    # A type selector matches by class name, so Textual's own ToggleButton family (the
    # Checkbox of another view) would be found too; the isinstance test drops it.
    return [b for b in _chart(app).query(ToggleButton) if isinstance(b, ToggleButton)]


def _toggle_labels(app: ShellApp) -> list[str]:
    return [button.label.plain for button in _toggle_buttons(app)]


async def _until(pilot: Pilot, condition: Callable[[], bool]) -> None:
    end = time.monotonic() + _WAIT_SECONDS
    while not condition():
        assert time.monotonic() < end, "timed out waiting for the condition"
        await pilot.pause(0.02)


async def _settle(app: ShellApp, pilot: Pilot) -> None:
    """Let queued messages run, then paint the chart as the redraw timer would."""
    await pilot.pause()
    _chart(app).flush()
    await pilot.pause()


async def _open_gp(app: ShellApp, pilot: Pilot, symbol: str | None = _SYMBOL) -> GpView:
    """Show GP and point the workspace at ``symbol``, as the command bar does."""
    view = await open_view(app, "gp", pilot)
    assert isinstance(view, GpView)
    if symbol is not None:
        app.workspace.set_ticker(symbol)
    await pilot.pause()
    return view


async def _load(app: ShellApp, pilot: Pilot) -> None:
    """Run one poll tick and wait for its off-loop read and the paint that follows."""
    app._poll()
    await app.workers.wait_for_complete()
    await _settle(app, pilot)


async def _press_toggle(app: ShellApp, pilot: Pilot, label: str) -> None:
    button = next(b for b in _toggle_buttons(app) if b.label.plain.endswith(label))
    button.press()
    await _settle(app, pilot)
    await _settle(app, pilot)


async def _press_range(app: ShellApp, pilot: Pilot, key: str) -> None:
    app.query_one(f"#range-{key}", Button).press()
    await _settle(app, pilot)


def _active_ranges(app: ShellApp) -> list[str]:
    """The keys of the range buttons that show the active mark."""
    buttons = _chart(app).query(".chart-button")
    return [
        str(button.id).removeprefix("range-")
        for button in buttons
        if isinstance(button, Button)
        and str(button.id).startswith("range-")
        and button.label.plain.startswith("●")
    ]


def _window_days(app: ShellApp) -> float:
    window = _chart(app).controller.window
    return window.x1 - window.x0


# --- what GP draws ----------------------------------------------------------------


@pytest.mark.asyncio
async def test_gp_draws_candles_and_volume_for_the_linked_symbol(gp_env) -> None:
    app = _shell(gp_env)
    async with app.run_test(size=_SIZE) as pilot:
        view = await _open_gp(app, pilot)
        await _load(app, pilot)

        chart = _chart(app)
        price, volume = chart.controller.spec.panes
        assert [(s.kind, s.label) for s in price.series] == [
            (SeriesKind.CANDLE, _SYMBOL)
        ]
        assert [s.kind for s in volume.series] == [SeriesKind.BAR]
        assert len(price.series[0].ohlc) == _BARS
        assert price.unit == "GBp"
        geometry = chart.plot_geometry
        assert geometry is not None
        assert len(geometry.panes) == 2
        assert view.shown_symbol == _SYMBOL
        assert any(_SYMBOL in row for row in _screen_lines(app))


@pytest.mark.asyncio
async def test_gp_without_a_ticker_says_to_link_one(gp_env) -> None:
    app = _shell(gp_env)
    async with app.run_test(size=_SIZE) as pilot:
        view = await _open_gp(app, pilot, None)
        await _settle(app, pilot)

        assert view.shown_symbol is None
        assert _chart(app).controller.spec.panes == ()
        assert any(
            "link an instrument in the command bar" in row for row in _screen_lines(app)
        )
        assert _toggle_labels(app) == []


@pytest.mark.asyncio
async def test_gp_for_an_unknown_symbol_says_no_instrument(gp_env) -> None:
    app = _shell(gp_env)
    async with app.run_test(size=_SIZE) as pilot:
        await _open_gp(app, pilot, "NOPE.L")
        await _load(app, pilot)

        assert _chart(app).controller.spec.panes == ()
        assert any(
            "no instrument" in row and "NOPE.L" in row for row in _screen_lines(app)
        )


@pytest.mark.asyncio
async def test_gp_for_a_listing_without_bars_says_so_and_offers_max(gp_env) -> None:
    _seed(gp_env, "EMPTY.L", name="Empty plc", bars=[])
    app = _shell(gp_env)
    async with app.run_test(size=_SIZE) as pilot:
        await _open_gp(app, pilot, "EMPTY.L")
        await _load(app, pilot)

        rows = _screen_lines(app)
        assert any("no stored daily bars" in row for row in rows)
        assert any("MAX" in row and "all stored bars" in row for row in rows)


@pytest.mark.asyncio
async def test_gp_with_fewer_than_two_bars_says_there_is_not_enough_history(
    gp_env,
) -> None:
    _seed(
        gp_env,
        "ONE.L",
        name="One plc",
        bars=random_walk_bars(1, end=_TODAY, seed=5),
    )
    app = _shell(gp_env)
    async with app.run_test(size=_SIZE) as pilot:
        await _open_gp(app, pilot, "ONE.L")
        await _load(app, pilot)

        assert _chart(app).controller.spec.panes == ()
        assert any(
            "not enough history to draw a chart" in row for row in _screen_lines(app)
        )


@pytest.mark.asyncio
async def test_a_delisted_listing_with_bars_draws_and_the_header_says_delisted(
    gp_env,
) -> None:
    _seed(
        gp_env,
        "GONE.L",
        name="Gone plc",
        bars=random_walk_bars(120, end=_TODAY, seed=6),
        delisted_at=_TODAY,
    )
    app = _shell(gp_env)
    async with app.run_test(size=_SIZE) as pilot:
        view = await _open_gp(app, pilot, "GONE.L")
        await _load(app, pilot)

        assert len(_chart(app).controller.spec.panes) == 2
        assert "delisted" in view.header_text


@pytest.mark.asyncio
async def test_a_delisted_listing_without_bars_in_the_window_says_so(gp_env) -> None:
    _seed(gp_env, "ANCIENT.L", name="Ancient plc", bars=[], delisted_at=_TODAY)
    app = _shell(gp_env)
    async with app.run_test(size=_SIZE) as pilot:
        await _open_gp(app, pilot, "ANCIENT.L")
        await _load(app, pilot)

        assert _chart(app).controller.spec.panes == ()
        assert any(
            "delisted" in row and "no stored daily bars" in row
            for row in _screen_lines(app)
        )


@pytest.mark.asyncio
async def test_gp_reads_the_symbol_exactly_as_it_was_linked(
    gp_env, monkeypatch
) -> None:
    log = _ReadLog(monkeypatch)
    app = _shell(gp_env, None)
    async with app.run_test(size=_SIZE) as pilot:
        view = await open_view(app, "gp", pilot)
        assert isinstance(view, GpView)
        view.set_ticker("abc.l")
        await _load(app, pilot)

        assert log.symbols() == ["abc.l"]


@pytest.mark.asyncio
async def test_gp_works_with_no_portfolio_focused(gp_env, monkeypatch) -> None:
    log = _ReadLog(monkeypatch)
    app = _shell(gp_env, None)
    async with app.run_test(size=_SIZE) as pilot:
        await _open_gp(app, pilot)
        await _load(app, pilot)

        assert len(_chart(app).controller.spec.panes) == 2
        assert log.symbols() == [_SYMBOL]
        assert not any(label.endswith("vs benchmark") for label in _toggle_labels(app))


# --- reads ------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_a_ticker_change_during_a_read_drops_the_stale_answer(
    gp_env, monkeypatch
) -> None:
    started, gate = threading.Event(), threading.Event()
    real = observe.price_series

    def gated(session: Any, symbol: str, **kwargs: Any) -> Any:
        if symbol == _SYMBOL:
            started.set()
            assert gate.wait(_WAIT_SECONDS)
        return real(session, symbol, **kwargs)

    monkeypatch.setattr(observe, "price_series", gated)
    app = _shell(gp_env)
    async with app.run_test(size=_SIZE) as pilot:
        view = await _open_gp(app, pilot)
        app._poll()
        await _until(pilot, started.is_set)
        app.workspace.set_ticker(_OTHER)
        gate.set()
        await app.workers.wait_for_complete()
        await _settle(app, pilot)

        assert view.shown_symbol is None

        await _load(app, pilot)

        assert view.shown_symbol == _OTHER
        assert _chart(app).controller.spec.title == _OTHER


@pytest.mark.asyncio
async def test_a_portfolio_change_during_a_read_drops_the_stale_answer(
    gp_env, monkeypatch
) -> None:
    started, gate = threading.Event(), threading.Event()
    real = observe.price_series

    def gated(session: Any, symbol: str, **kwargs: Any) -> Any:
        started.set()
        assert gate.wait(_WAIT_SECONDS)
        return real(session, symbol, **kwargs)

    monkeypatch.setattr(observe, "price_series", gated)
    app = _shell(gp_env)
    async with app.run_test(size=_SIZE) as pilot:
        view = await _open_gp(app, pilot)
        app._poll()
        await _until(pilot, started.is_set)
        app._portfolio_id = None
        gate.set()
        await app.workers.wait_for_complete()
        await _settle(app, pilot)

        assert view.shown_symbol is None


@pytest.mark.asyncio
async def test_gp_reads_once_and_not_again_while_nothing_changed(
    gp_env, monkeypatch
) -> None:
    log = _ReadLog(monkeypatch)
    app = _shell(gp_env)
    async with app.run_test(size=_SIZE) as pilot:
        await _open_gp(app, pilot)
        await _load(app, pilot)
        assert log.symbols() == [_SYMBOL, _BENCHMARK]

        await _load(app, pilot)
        await _load(app, pilot)

        assert log.symbols() == [_SYMBOL, _BENCHMARK]


@pytest.mark.asyncio
async def test_gp_reads_again_after_the_refresh_interval(gp_env, monkeypatch) -> None:
    log = _ReadLog(monkeypatch)
    now = [1_000.0]
    monkeypatch.setattr(gp_module, "_clock", lambda: now[0])
    app = _shell(gp_env)
    async with app.run_test(size=_SIZE) as pilot:
        await _open_gp(app, pilot)
        await _load(app, pilot)

        now[0] += gp_module.REFRESH_SECONDS - 1
        await _load(app, pilot)
        assert len(log.calls) == 2

        now[0] += 2
        await _load(app, pilot)
        assert len(log.calls) == 4
        assert len(_chart(app).controller.spec.panes) == 2


@pytest.mark.asyncio
async def test_a_failed_read_says_so_and_the_next_tick_reads_again(
    gp_env, monkeypatch
) -> None:
    real = observe.price_series
    failing = [True]

    def flaky(session: Any, symbol: str, **kwargs: Any) -> Any:
        if failing[0]:
            raise RuntimeError("database [red]gone[/] \x1b[31m")
        return real(session, symbol, **kwargs)

    monkeypatch.setattr(observe, "price_series", flaky)
    app = _shell(gp_env)
    async with app.run_test(size=_SIZE) as pilot:
        view = await _open_gp(app, pilot)
        await _load(app, pilot)

        rows = _screen_lines(app)
        assert any("could not read the prices" in row for row in rows)
        assert not any("\x1b" in row or "gone" in row for row in rows)
        assert view.shown_symbol is None

        failing[0] = False
        await _load(app, pilot)

        assert len(_chart(app).controller.spec.panes) == 2


# --- the header and hostile text ----------------------------------------------------


@pytest.mark.asyncio
async def test_gp_header_shows_unit_asof_and_cleaned_name(gp_env) -> None:
    bars = random_walk_bars(90, end=_TODAY, seed=7)
    _seed(gp_env, "EVL.L", name=_HOSTILE_NAME, bars=bars, unit="GBp")
    app = _shell(gp_env)
    async with app.run_test(size=_SIZE) as pilot:
        view = await _open_gp(app, pilot, "EVL.L")
        await _load(app, pilot)

        header = view.header_text
        assert "\x1b" not in header
        assert "[red]x[/]" in header
        assert "EVL.L" in header
        assert "GBp" in header
        assert "split and dividend adjusted" in header
        assert f"as of {bars[-1].day.isoformat()}" in header
        rows = _screen_lines(app)
        assert any("[red]x[/]" in row for row in rows)
        assert not any("\x1b" in row for row in rows)
        assert app.query_one("#gp-header", Static).display


@pytest.mark.asyncio
async def test_a_hostile_linked_symbol_is_shown_as_plain_text(gp_env) -> None:
    app = _shell(gp_env)
    async with app.run_test(size=_SIZE) as pilot:
        view = await open_view(app, "gp", pilot)
        assert isinstance(view, GpView)
        view.set_ticker("[bold]X[/]\x1b[2J")
        await _load(app, pilot)

        rows = _screen_lines(app)
        assert any("[bold]X[/]" in row for row in rows)
        assert not any("\x1b" in row for row in rows)


@pytest.mark.asyncio
@pytest.mark.parametrize("width", [60, 80])
@pytest.mark.parametrize("compare", [False, True])
async def test_the_header_stays_on_one_line_and_names_the_listing_first(
    gp_env, width, compare
) -> None:
    _seed(
        gp_env,
        _WIDE_NAMED,
        name=_WIDE_NAME,
        bars=random_walk_bars(_BARS, end=_TODAY, seed=8),
    )
    app = _shell(gp_env)
    async with app.run_test(size=(width, 30)) as pilot:
        view = await _open_gp(app, pilot, _WIDE_NAMED)
        await _load(app, pilot)
        if compare:
            await _press_toggle(app, pilot, "vs benchmark")

        header = app.query_one("#gp-header", Static)
        rows = _screen_lines(app)
        line = next(i for i, row in enumerate(rows) if f"({_WIDE_NAMED})" in row)
        assert header.size.height == 1
        assert view.header_text.startswith(f"{_WIDE_NAME} ({_WIDE_NAMED})")
        assert "1M" in rows[line + 1]


@pytest.mark.asyncio
async def test_a_header_too_long_for_the_width_uses_the_short_adjustment_wording(
    gp_env,
) -> None:
    _seed(
        gp_env,
        _WIDE_NAMED,
        name="Abc Holdings plc",
        bars=random_walk_bars(_BARS, end=_TODAY, seed=8),
    )
    app = _shell(gp_env)
    async with app.run_test(size=(80, 30)) as pilot:
        view = await _open_gp(app, pilot, _WIDE_NAMED)
        await _load(app, pilot)

        narrow = view.header_text
        assert "split+div adjusted" in narrow
        assert "split and dividend adjusted" not in narrow
        assert len(narrow) <= app.query_one("#gp-header", Static).size.width

        await pilot.resize_terminal(140, 30)
        await _settle(app, pilot)

        assert "split and dividend adjusted" in view.header_text
        assert "split+div adjusted" not in view.header_text


@pytest.mark.asyncio
async def test_the_compare_header_drops_the_unit_and_the_axis_shows_index_numbers(
    gp_env,
) -> None:
    app = _shell(gp_env)
    async with app.run_test(size=_SIZE) as pilot:
        view = await _open_gp(app, pilot)
        await _load(app, pilot)
        assert "GBp" in view.header_text

        await _press_toggle(app, pilot, "vs benchmark")

        header = view.header_text
        assert "GBp" not in header
        assert "split and dividend adjusted" in header
        assert f"vs {_BENCHMARK}, rebased to 100" in header
        assert not any("GBp" in row for row in _screen_lines(app))

        await _press_toggle(app, pilot, "vs benchmark")

        assert "GBp" in view.header_text
        assert any("GBp" in row for row in _screen_lines(app))


# --- ranges -----------------------------------------------------------------------


@pytest.mark.asyncio
async def test_gp_max_range_requests_all_bars(gp_env, monkeypatch) -> None:
    log = _ReadLog(monkeypatch)
    app = _shell(gp_env)
    async with app.run_test(size=_SIZE) as pilot:
        await _open_gp(app, pilot, _LONG)
        await _load(app, pilot)
        five_years = len(_chart(app).controller.spec.panes[0].series[0].ohlc)
        assert five_years < _LONG_HISTORY_BARS
        assert {years for symbol, years in log.calls if symbol == _LONG} == {5}

        await _press_range(app, pilot, "MAX")
        await _load(app, pilot)

        assert (_LONG, None) in log.calls
        chart = _chart(app)
        assert len(chart.controller.spec.panes[0].series[0].ohlc) == _LONG_HISTORY_BARS
        first = chart.controller.spec.panes[0].series[0].x[0]
        assert chart.controller.window.x0 == first


@pytest.mark.asyncio
async def test_the_other_ranges_only_change_the_window(gp_env, monkeypatch) -> None:
    log = _ReadLog(monkeypatch)
    app = _shell(gp_env)
    async with app.run_test(size=_SIZE) as pilot:
        await _open_gp(app, pilot)
        await _load(app, pilot)
        reads = len(log.calls)
        opening = _chart(app).controller.window

        await _press_range(app, pilot, "3M")
        await _load(app, pilot)

        window = _chart(app).controller.window
        assert window.x1 - window.x0 <= 92
        assert window.x1 - window.x0 < opening.x1 - opening.x0
        assert len(log.calls) == reads

        await _press_range(app, pilot, "5Y")
        await _load(app, pilot)

        assert _window_days(app) > opening.x1 - opening.x0
        assert len(log.calls) == reads


@pytest.mark.asyncio
async def test_opening_gp_shows_one_year_and_marks_the_one_year_button(
    gp_env, monkeypatch
) -> None:
    log = _ReadLog(monkeypatch)
    app = _shell(gp_env)
    async with app.run_test(size=_SIZE) as pilot:
        await _open_gp(app, pilot, _LONG)
        await _load(app, pilot)

        assert _active_ranges(app) == ["1Y"]
        assert _window_days(app) == pytest.approx(365)
        assert {years for _symbol, years in log.calls} == {5}
        window = _chart(app).controller.window
        last = _chart(app).controller.spec.panes[0].series[0].x[-1]
        assert window.x1 == last


@pytest.mark.asyncio
async def test_a_new_symbol_opens_on_one_year_again(gp_env) -> None:
    app = _shell(gp_env)
    async with app.run_test(size=_SIZE) as pilot:
        await _open_gp(app, pilot, _LONG)
        await _load(app, pilot)
        await _press_range(app, pilot, "3M")
        assert _active_ranges(app) == ["3M"]

        app.workspace.set_ticker(_OTHER)
        await _load(app, pilot)

        assert _active_ranges(app) == ["1Y"]
        assert _window_days(app) == pytest.approx(365)


@pytest.mark.asyncio
async def test_a_refresh_read_keeps_the_range_the_user_chose(
    gp_env, monkeypatch
) -> None:
    app = _shell(gp_env)
    async with app.run_test(size=_SIZE) as pilot:
        await _open_gp(app, pilot)
        await _load(app, pilot)
        await _press_range(app, pilot, "3M")
        window = _chart(app).controller.window

        monkeypatch.setattr(gp_module, "_clock", lambda: time.monotonic() + 10_000.0)
        await _load(app, pilot)

        assert _active_ranges(app) == ["3M"]
        assert _chart(app).controller.window == window


@pytest.mark.asyncio
async def test_max_reads_every_bar_ends_with_max_marked_and_shows_everything(
    gp_env, monkeypatch
) -> None:
    log = _ReadLog(monkeypatch)
    app = _shell(gp_env)
    async with app.run_test(size=_SIZE) as pilot:
        await _open_gp(app, pilot, _LONG)
        await _load(app, pilot)
        assert _active_ranges(app) == ["1Y"]

        await _press_range(app, pilot, "MAX")
        await _load(app, pilot)

        assert (_LONG, None) in log.calls
        assert _active_ranges(app) == ["MAX"]
        chart = _chart(app)
        series = chart.controller.spec.panes[0].series[0]
        assert len(series.ohlc) == _LONG_HISTORY_BARS
        assert (chart.controller.window.x0, chart.controller.window.x1) == (
            series.x[0],
            series.x[-1],
        )


@pytest.mark.asyncio
async def test_the_toggles_keep_the_range_and_the_window(gp_env, monkeypatch) -> None:
    log = _ReadLog(monkeypatch)
    app = _shell(gp_env)
    async with app.run_test(size=_SIZE) as pilot:
        await _open_gp(app, pilot)
        await _load(app, pilot)
        reads = len(log.calls)
        for chosen in ("1Y", "3M"):
            await _press_range(app, pilot, chosen)
            window = _chart(app).controller.window

            for label in ("Line", "Log", "vs benchmark", "vs benchmark", "Candles"):
                await _press_toggle(app, pilot, label)

                assert _active_ranges(app) == [chosen]
                assert _chart(app).controller.window == window
        assert len(log.calls) == reads


# --- toggles ----------------------------------------------------------------------


@pytest.mark.asyncio
async def test_the_toggles_offer_three_styles_log_and_the_benchmark(gp_env) -> None:
    app = _shell(gp_env)
    async with app.run_test(size=_SIZE) as pilot:
        await _open_gp(app, pilot)
        await _load(app, pilot)

        assert _toggle_labels(app) == [
            "● Candles",
            "○ Line",
            "○ Area",
            "○ Log",
            "○ vs benchmark",
        ]


@pytest.mark.asyncio
async def test_the_style_toggles_rebuild_the_spec_without_a_new_read(
    gp_env, monkeypatch
) -> None:
    log = _ReadLog(monkeypatch)
    app = _shell(gp_env)
    async with app.run_test(size=_SIZE) as pilot:
        view = await _open_gp(app, pilot)
        await _load(app, pilot)
        reads = len(log.calls)

        await _press_toggle(app, pilot, "Line")
        assert view.price_style is PriceStyle.LINE
        assert _chart(app).controller.spec.panes[0].series[0].kind is SeriesKind.LINE
        assert _toggle_labels(app)[:3] == ["○ Candles", "● Line", "○ Area"]

        await _press_toggle(app, pilot, "Area")
        assert _chart(app).controller.spec.panes[0].series[0].kind is SeriesKind.AREA
        assert _toggle_labels(app)[:3] == ["○ Candles", "○ Line", "● Area"]

        # Pressing the style that is already on leaves it on.
        await _press_toggle(app, pilot, "Area")
        assert _toggle_labels(app)[:3] == ["○ Candles", "○ Line", "● Area"]

        await _press_toggle(app, pilot, "Candles")
        assert _chart(app).controller.spec.panes[0].series[0].kind is SeriesKind.CANDLE
        assert len(log.calls) == reads


@pytest.mark.asyncio
async def test_the_log_toggle_sets_the_price_pane_scale(gp_env) -> None:
    app = _shell(gp_env)
    async with app.run_test(size=_SIZE) as pilot:
        view = await _open_gp(app, pilot)
        await _load(app, pilot)
        assert _chart(app).controller.spec.panes[0].scale is YScale.LINEAR

        await _press_toggle(app, pilot, "Log")

        assert view.log_scale is True
        assert _chart(app).controller.spec.panes[0].scale is YScale.LOG
        assert "● Log" in _toggle_labels(app)

        await _press_toggle(app, pilot, "Log")

        assert _chart(app).controller.spec.panes[0].scale is YScale.LINEAR


@pytest.mark.asyncio
async def test_gp_vs_benchmark_toggle_rebases_both_lines(gp_env) -> None:
    app = _shell(gp_env)
    async with app.run_test(size=_SIZE) as pilot:
        view = await _open_gp(app, pilot)
        await _load(app, pilot)
        before = _chart(app).controller.spec.panes[0]
        assert [s.label for s in before.series] == [_SYMBOL]
        assert before.rebase is False

        await _press_toggle(app, pilot, "vs benchmark")

        chart = _chart(app)
        price = chart.controller.spec.panes[0]
        assert view.vs_benchmark is True
        assert price.rebase is True
        assert [(s.kind, s.label) for s in price.series] == [
            (SeriesKind.LINE, _SYMBOL),
            (SeriesKind.LINE, _BENCHMARK),
        ]
        window = chart.controller.window
        shown = rebase_pane(price, window)
        for series in shown.series:
            first_visible = next(
                y
                for x, y in zip(series.x, series.y, strict=True)
                if x >= window.x0 and y is not None
            )
            assert first_visible == pytest.approx(100.0)
        assert _BENCHMARK in view.header_text
        assert "rebased to 100" in view.header_text
        assert "local currency, no FX adjustment" in chart.controller.spec.notes

        await _press_toggle(app, pilot, "vs benchmark")

        assert _chart(app).controller.spec.panes[0].rebase is False


@pytest.mark.asyncio
async def test_a_benchmark_with_no_instrument_means_no_overlay_and_says_why(
    gp_env,
) -> None:
    with gp_env.get_session() as session:
        MandateRepository(session).upsert(
            make_mandate().model_copy(update={"benchmark": "GONE.INDEX"})
        )
        session.commit()
    app = _shell(gp_env)
    async with app.run_test(size=_SIZE) as pilot:
        view = await _open_gp(app, pilot)
        await _load(app, pilot)

        assert len(_chart(app).controller.spec.panes) == 2
        assert _toggle_labels(app) == [
            "● Candles",
            "○ Line",
            "○ Area",
            "○ Log",
        ]
        assert "GONE.INDEX" in view.note_text
        assert "no benchmark comparison" in view.note_text


@pytest.mark.asyncio
async def test_a_portfolio_without_a_benchmark_has_no_comparison_toggle(
    gp_env,
) -> None:
    with gp_env.get_session() as session:
        MandateRepository(session).upsert(make_mandate())
        session.commit()
    app = _shell(gp_env)
    async with app.run_test(size=_SIZE) as pilot:
        view = await _open_gp(app, pilot)
        await _load(app, pilot)

        assert not any(label.endswith("vs benchmark") for label in _toggle_labels(app))
        assert view.note_text == ""
        assert not app.query_one("#gp-note", Static).display


# --- the panel --------------------------------------------------------------------


@pytest.mark.asyncio
async def test_hidden_gp_panel_keeps_its_state(gp_env, monkeypatch) -> None:
    log = _ReadLog(monkeypatch)
    app = _shell(gp_env)
    async with app.run_test(size=_SIZE) as pilot:
        view = await _open_gp(app, pilot)
        await _load(app, pilot)
        await _press_toggle(app, pilot, "Log")
        await _press_toggle(app, pilot, "Line")
        reads = len(log.calls)

        app.workspace.show("posture")
        await pilot.pause()
        assert not view.display
        app.workspace.set_ticker(_OTHER)
        await _load(app, pilot)

        assert len(log.calls) == reads
        assert (view.log_scale, view.price_style) == (True, PriceStyle.LINE)

        app.workspace.show("gp")
        await pilot.pause()
        await _load(app, pilot)

        assert view.display
        assert view.shown_symbol == _OTHER
        price = _chart(app).controller.spec.panes[0]
        assert price.scale is YScale.LOG
        assert price.series[0].kind is SeriesKind.LINE
        assert _toggle_labels(app)[1] == "● Line"


@pytest.mark.asyncio
@pytest.mark.parametrize(("opened", "named"), [("audit", "audit"), (None, "posture")])
async def test_handoff_still_names_a_legacy_view_while_gp_is_active(
    gp_env, exports_env, opened, named
) -> None:
    app = _shell(gp_env)
    async with app.run_test(size=_SIZE) as pilot:
        await pilot.pause()
        if opened is not None:
            await open_view(app, opened, pilot)
        await _open_gp(app, pilot, None)
        assert app.workspace.active_key == "gp"

        app._request_host_action("stack.status")
        await pilot.pause()

    assert _written(exports_env)["view"] == named
    assert app.return_code == handoff.HANDOFF_EXIT_STATUS


# --- the command bar and the saved layout -------------------------------------------


@pytest.mark.asyncio
async def test_typing_gp_then_a_symbol_opens_gp_on_that_listing(gp_env) -> None:
    hit = InstrumentHit("ABC", "Abc plc", "LSE", "EQUITY", _SYMBOL)
    queries: list[str] = []

    def search(query: str, limit: int) -> list[InstrumentHit]:
        queries.append(query)
        return [hit] if query.casefold() == "abc" else []

    app = _shell(gp_env, instrument_search=search)
    async with app.run_test(size=_SIZE) as pilot:
        await pilot.pause()
        await pilot.press("slash")
        await pilot.press(*"gp abc")
        await _until(pilot, lambda: bool(queries))
        await pilot.pause()
        await pilot.press("enter")
        await pilot.pause()

        view = app.workspace.view("gp")
        assert isinstance(view, GpView)
        assert app.workspace.active_key == "gp"
        assert app.workspace.ticker == _SYMBOL
        assert view.symbol == _SYMBOL

        await _load(app, pilot)

        assert view.shown_symbol == _SYMBOL
        assert _chart(app).controller.spec.title == _SYMBOL


@pytest.mark.asyncio
async def test_the_shell_restores_a_stored_layout_naming_gp(gp_env) -> None:
    layouts = LayoutStore(
        gp_env.persistence.store, frozenset(function.key for function in FUNCTIONS)
    )
    layouts.save_last(LayoutSpec("prices", Arrangement.ONE, ("gp",), (True,), _SYMBOL))
    app = _shell(gp_env)
    async with app.run_test(size=_SIZE) as pilot:
        await _until(pilot, lambda: app.workspace.visible_keys() == ("gp",))
        await pilot.pause()

        assert app.workspace.ticker == _SYMBOL
        view = app.workspace.view("gp")
        assert isinstance(view, GpView)
        assert view.symbol == _SYMBOL

        await _load(app, pilot)

        assert view.shown_symbol == _SYMBOL
