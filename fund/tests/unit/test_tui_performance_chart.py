"""The NAV and drawdown chart of the Performance view.

``PerformanceView`` reads the NAV series on the worker that already reads the metrics
and the book, hands a spec built by ``nav_spec`` to a ``ChartView`` and keeps the chart
off screen when it would not fit. The shell runs under Textual's headless pilot over a
SQLite file. The terminal is sized so that the view itself has the number of rows a test
names: the view is the terminal less the header, the navigation row, the menu bar, the
panel title and the footer, and every test asserts the height it got.
"""

from __future__ import annotations

import datetime as dt
import uuid
from contextlib import contextmanager
from types import SimpleNamespace
from typing import Any

import pytest
from _fund_fakes import make_mandate, threaded_sqlite_engine
from _workspace_helpers import open_view
from langgraph.checkpoint.memory import MemorySaver
from langgraph.store.memory import InMemoryStore
from sqlalchemy.orm import sessionmaker
from test_tui import _seed_perf
from textual.widgets import DataTable, Static

from fund import observe
from fund.audit import MandateRepository
from fund.audit.nav_history_repository import NavHistoryRepository
from fund.tui._views.performance import PerformanceView
from fund.tui.app import ShellApp
from fund.tui.charts import ChartView, SeriesKind, style_for

# Letter-bearing: an all-digit hex id is stored as REAL by the SQLite test engine.
_PID = uuid.UUID("aaaa0016-0000-4000-8000-000000000016")
_LAST_DAY = dt.date(2026, 12, 4)
_WIDTH = 120
# The rows the shell keeps for itself around the view; each test checks the height the
# view ended up with, so a change to the chrome fails loudly instead of testing a
# different size.
_CHROME_ROWS = 6
_CHART_MIN_ROWS = 24


@pytest.fixture
def perf_env(tmp_path):
    """An empty SQLite file and in-memory LangGraph handles for the shell."""
    engine = threaded_sqlite_engine(tmp_path / "perf.db")
    session_local = sessionmaker(bind=engine, autoflush=False, expire_on_commit=False)

    @contextmanager
    def get_session():
        """Yield a session on the shared engine, closed on exit."""
        session = session_local()
        try:
            yield session
        finally:
            session.close()

    yield SimpleNamespace(
        get_session=get_session,
        persistence=SimpleNamespace(
            saver=MemorySaver(), store=InMemoryStore(), pool=None
        ),
    )
    engine.dispose()


def _shell(env: Any) -> ShellApp:
    return ShellApp(
        _PID,
        session_factory=env.get_session,
        persistence=env.persistence,
        model_factory=lambda: None,
        poll_interval=30.0,
    )


def _size_for(view_rows: int) -> tuple[int, int]:
    return _WIDTH, view_rows + _CHROME_ROWS


def _walk(count: int) -> list[float]:
    """``count`` NAV values that climb with a dip every fifth day."""
    return [
        100_000.0 + 300.0 * i - (700.0 if i % 5 == 4 else 0.0) for i in range(count)
    ]


def _seed_navs(
    env: Any,
    navs: list[float],
    *,
    benchmark: bool = True,
    base_currency: str | None = None,
) -> None:
    """Store one NAV mark per entry on consecutive days ending ``_LAST_DAY``."""
    rows = [
        {
            "portfolio_id": _PID,
            "date": _LAST_DAY - dt.timedelta(days=len(navs) - 1 - i),
            "nav": nav,
            "benchmark": 200.0 + 0.5 * i if benchmark else None,
        }
        for i, nav in enumerate(navs)
    ]
    with env.get_session() as session:
        NavHistoryRepository(session).upsert_navs(rows)
        if base_currency is not None:
            MandateRepository(session).upsert(
                make_mandate(_PID).model_copy(update={"base_currency": base_currency})
            )
        session.commit()


def _chart(app: ShellApp) -> ChartView:
    return app.query_one("#perf-chart", ChartView)


def _line(app: ShellApp) -> Static:
    return app.query_one("#perf-chart-line", Static)


def _line_text(app: ShellApp) -> str:
    return _line(app).visual.plain


def _legend(app: ShellApp) -> Static:
    return app.query_one("#perf-chart-legend", Static)


def _screen_text(app: ShellApp) -> str:
    return "\n".join(strip.text for strip in app.screen._compositor.render_strips())


def _legend_dot_colors(app: ShellApp) -> list[Any]:
    """The colour of each dot painted on the legend's screen row, left to right."""
    for strip in app.screen._compositor.render_strips():
        if "NAV" in strip.text and "rebased" in strip.text:
            return [
                segment.style.color
                for segment in strip
                if segment.text == "●" and segment.style is not None
            ]
    raise AssertionError("the legend is not on screen")


async def _open_performance(app: ShellApp, pilot: Any, rows: int) -> PerformanceView:
    """Show Performance, check it got ``rows`` rows and paint the chart."""
    view = await open_view(app, "performance", pilot)
    assert isinstance(view, PerformanceView)
    assert view.size.height == rows
    _chart(app).flush()
    await pilot.pause()
    return view


@pytest.mark.asyncio
async def test_performance_shows_the_chart_at_30_rows(perf_env) -> None:
    _seed_navs(perf_env, _walk(40))
    app = _shell(perf_env)
    async with app.run_test(size=_size_for(30)) as pilot:
        await _open_performance(app, pilot, 30)

        chart = _chart(app)
        assert chart.display
        nav_pane, drawdown_pane = chart.controller.spec.panes
        assert [s.label for s in nav_pane.series] == ["NAV", "Benchmark"]
        assert all(s.kind is SeriesKind.LINE for s in nav_pane.series)
        assert len(nav_pane.series[0].x) == 40
        assert [s.label for s in drawdown_pane.series] == ["Drawdown"]
        assert chart.plot_geometry is not None
        assert not _line(app).display


@pytest.mark.asyncio
@pytest.mark.parametrize("rows", [14, 20, 23])
async def test_performance_hides_the_chart_below_24_rows_and_shows_one_line(
    perf_env, rows
) -> None:
    _seed_navs(perf_env, [100_000.0, 100_500.0, 101_200.0])
    app = _shell(perf_env)
    async with app.run_test(size=_size_for(rows)) as pilot:
        view = await _open_performance(app, pilot, rows)

        assert not _chart(app).display
        assert _line(app).display
        text = _line_text(app)
        assert "NAV 101,200.00 EUR" in text
        assert "● up +1.20%" in text
        assert "since 2026-12-02" in text
        assert "as of 2026-12-04" in text
        # The strip and the table keep their rows.
        assert view.summary is not None
        assert "RETURNS" in view.summary_text


@pytest.mark.asyncio
async def test_the_chart_appears_at_exactly_24_rows(perf_env) -> None:
    _seed_navs(perf_env, _walk(40))
    app = _shell(perf_env)
    async with app.run_test(size=_size_for(_CHART_MIN_ROWS)) as pilot:
        await _open_performance(app, pilot, _CHART_MIN_ROWS)

        assert _chart(app).display
        assert not _line(app).display


@pytest.mark.asyncio
async def test_the_chart_follows_the_panel_when_it_is_resized(perf_env) -> None:
    _seed_navs(perf_env, _walk(40))
    app = _shell(perf_env)
    async with app.run_test(size=_size_for(30)) as pilot:
        await _open_performance(app, pilot, 30)
        assert _chart(app).display

        assert _legend(app).display

        await pilot.resize_terminal(*_size_for(20))
        await pilot.pause()
        assert not _chart(app).display
        assert not _legend(app).display
        assert "NAV " in _line_text(app)

        await pilot.resize_terminal(*_size_for(30))
        await pilot.pause()
        assert _chart(app).display
        assert _legend(app).display
        assert not _line(app).display


@pytest.mark.asyncio
async def test_the_legend_names_the_lines_without_hovering(perf_env) -> None:
    _seed_navs(perf_env, _walk(40))
    app = _shell(perf_env)
    async with app.run_test(size=_size_for(30)) as pilot:
        view = await _open_performance(app, pilot, 30)

        assert _legend(app).display
        assert view.legend_text == "● NAV  ● Benchmark · rebased to 100"
        assert view.legend_text in _screen_text(app)
        # Each dot has the colour of the line it names, and the word beside it keeps
        # the colour from being the only cue.
        assert _legend_dot_colors(app) == [
            style_for("price").color,
            style_for("benchmark").color,
        ]


@pytest.mark.asyncio
async def test_the_legend_lists_only_the_nav_when_there_is_no_benchmark(
    perf_env,
) -> None:
    _seed_navs(perf_env, _walk(40), benchmark=False)
    app = _shell(perf_env)
    async with app.run_test(size=_size_for(30)) as pilot:
        view = await _open_performance(app, pilot, 30)

        assert _legend(app).display
        assert view.legend_text == "● NAV · rebased to 100"
        assert _legend_dot_colors(app) == [style_for("price").color]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("navs", "rows"),
    [
        (_walk(40), 20),
        ([100_000.0], 30),
        ([], 30),
    ],
    ids=["too-short-a-view", "one-nav-point", "no-nav-points"],
)
async def test_the_legend_is_absent_when_the_chart_is_hidden(
    perf_env, navs, rows
) -> None:
    _seed_navs(perf_env, navs)
    app = _shell(perf_env)
    async with app.run_test(size=_size_for(rows)) as pilot:
        await _open_performance(app, pilot, rows)

        assert not _chart(app).display
        assert not _legend(app).display
        assert "Benchmark" not in _screen_text(app)


@pytest.mark.asyncio
async def test_two_nav_points_are_enough_to_draw(perf_env) -> None:
    _seed_navs(perf_env, [100_000.0, 100_400.0])
    app = _shell(perf_env)
    async with app.run_test(size=_size_for(30)) as pilot:
        await _open_performance(app, pilot, 30)

        assert _chart(app).display
        assert not _line(app).display


@pytest.mark.asyncio
async def test_one_nav_point_says_how_many_exist(perf_env) -> None:
    _seed_navs(perf_env, [100_000.0])
    app = _shell(perf_env)
    async with app.run_test(size=_size_for(30)) as pilot:
        await _open_performance(app, pilot, 30)

        assert not _chart(app).display
        assert _line_text(app) == "1 NAV point so far; the daily mark adds one a day"


@pytest.mark.asyncio
async def test_zero_nav_points_says_so(perf_env) -> None:
    app = _shell(perf_env)
    async with app.run_test(size=_size_for(30)) as pilot:
        await _open_performance(app, pilot, 30)

        assert not _chart(app).display
        assert _line_text(app) == "0 NAV points so far; the daily mark adds one a day"


@pytest.mark.asyncio
@pytest.mark.parametrize("rows", [24, 30, 42])
async def test_chart_height_is_about_40_percent_but_at_least_8_rows(
    perf_env, rows
) -> None:
    _seed_navs(perf_env, _walk(40))
    app = _shell(perf_env)
    async with app.run_test(size=_size_for(rows)) as pilot:
        await _open_performance(app, pilot, rows)

        chart = _chart(app)
        assert chart.size.height >= 8
        assert abs(chart.size.height - 0.4 * rows) <= 1
        assert chart.styles.min_height is not None
        assert chart.styles.min_height.value == 8


@pytest.mark.asyncio
async def test_chart_failure_keeps_the_strip_and_table_working(
    perf_env, monkeypatch
) -> None:
    with perf_env.get_session() as session:
        _seed_perf(session, _PID)
        session.commit()

    def failing_read(*_args: Any, **_kwargs: Any) -> Any:
        raise RuntimeError("password=hunter2 host=db.internal")

    monkeypatch.setattr(observe, "nav_series", failing_read)
    app = _shell(perf_env)
    async with app.run_test(size=_size_for(30)) as pilot:
        view = await _open_performance(app, pilot, 30)

        assert not _chart(app).display
        assert _line(app).display
        assert _line_text(app) == "NAV chart unavailable (RuntimeError)"
        assert "hunter2" not in _screen_text(app)
        assert view.summary is not None
        assert "+1.20%" in view.summary_text
        assert view.query_one("#perf-holdings", DataTable).row_count == 1


@pytest.mark.asyncio
async def test_a_failed_refresh_keeps_the_last_chart_and_says_why(
    perf_env, monkeypatch
) -> None:
    _seed_navs(perf_env, _walk(40))
    app = _shell(perf_env)
    async with app.run_test(size=_size_for(30)) as pilot:
        view = await _open_performance(app, pilot, 30)
        assert _chart(app).display

        def failing_read(*_args: Any, **_kwargs: Any) -> Any:
            raise RuntimeError("connection lost")

        monkeypatch.setattr(observe, "nav_series", failing_read)
        view.refresh_view()
        await pilot.pause()

        assert _chart(app).display
        assert len(_chart(app).controller.spec.panes[0].series[0].x) == 40
        assert _line(app).display
        assert _line_text(app) == (
            "NAV chart: could not refresh (RuntimeError); showing the last read"
        )


@pytest.mark.asyncio
async def test_the_chart_readout_shows_the_nav_in_base_currency(perf_env) -> None:
    navs = _walk(40)
    _seed_navs(perf_env, navs, base_currency="CHF")
    app = _shell(perf_env)
    async with app.run_test(size=_size_for(30)) as pilot:
        await _open_performance(app, pilot, 30)
        chart = _chart(app)

        chart.action_step_cursor(-1)
        chart.flush()
        await pilot.pause()

        readout = chart.render_line(chart.size.height - 1).text
        day = dt.date.fromisoformat(readout.split(" · ")[0])
        first_day = _LAST_DAY - dt.timedelta(days=len(navs) - 1)
        # The pane is rebased to 100, so a money figure here is the raw NAV.
        assert f"NAV {navs[(day - first_day).days]:.2f}CHF" in readout
        assert any(glyph in readout for glyph in "▲▼■")


@pytest.mark.asyncio
async def test_a_hostile_currency_code_is_drawn_as_plain_text(
    perf_env, monkeypatch
) -> None:
    hostile = observe.NavSeries(
        dates=(_LAST_DAY - dt.timedelta(days=1), _LAST_DAY),
        nav=(100_000.0, 101_000.0),
        benchmark=(None, None),
        base_currency="[red]X[/]\x1b[31m",
        asof=_LAST_DAY,
    )
    monkeypatch.setattr(observe, "nav_series", lambda *_a, **_k: hostile)
    app = _shell(perf_env)
    async with app.run_test(size=_size_for(20)) as pilot:
        await _open_performance(app, pilot, 20)

        text = _line_text(app)
        assert "[red]X[/]" in text
        assert "\x1b" not in text
