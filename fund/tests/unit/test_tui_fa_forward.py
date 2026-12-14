"""The FA forward modes and the line-item chart: Estimates, Surprises and ``g``.

The shell runs under Textual's headless pilot with the in-memory readers of
``FakeInstrumentWorld``, and a poll tick is driven by hand so a test decides when the
read starts and when its answer is painted. What each figure is spelled as is decided
by ``fa_forward_model`` and which row a chart draws by ``fa_chart_model`` (their own
tests); here the question is that the right lines reach the screen at 80x24 and at the
full size, that each forward mode starts one read of its own and no statement read,
that the chips grey a mode with nothing stored, and that ``g`` opens, refuses and
closes the chart.
"""

from __future__ import annotations

import dataclasses
import datetime as dt
from decimal import Decimal

import pytest
from _instrument_fakes import (
    FakeInstrumentWorld,
    make_estimates,
    make_forward_row,
    make_profile,
    make_surprises,
)
from _workspace_helpers import scrolled_until
from portopt_db.instrument_views import (
    EarningsDateRow,
    EpsRevisionRow,
    EpsTrendRow,
    GrowthRow,
    StatementKind,
    StatementRow,
    SurpriseRow,
)
from test_tui import _screen_lines
from test_tui_fa import (
    _ANNUAL,
    _COMPACT,
    _DELISTED_ON,
    _choose,
    _grid,
    _labels,
    _load,
    _open,
    _show,
    _stock,
    _table,
)
from test_tui_workspace import _make_shell, shell_env  # noqa: F401  (``fa_env``)
from textual.widgets import Button, Static

from fund.tui._views.fa import FaView
from fund.tui._views.fa_chart import LineItemChart
from fund.tui._views.fa_chart_model import NEEDS_TWO_VALUES, NO_LINE_ITEM, TOO_SMALL
from fund.tui._views.fa_model import FaMode
from fund.tui._views.instrument_text import delisted_banner, no_data
from fund.tui.app import ShellApp
from fund.tui.charts import ChartView

_COLUMNS = 80
_NOW = dt.datetime(2026, 12, 12, 11, 0, tzinfo=dt.timezone.utc)
_TODAY = dt.date(2026, 12, 12)
_PERIODS = ("0q", "+1q", "0y", "+1y")
_BODY = "#fa-forward"
_CHART = "#fa-chart"
_CHART_VIEW = "#fa-chart-view"
_STATUS = "#fa-status"
_HEADER = "#fa-header"
_ROOMY = (188, 48)
_NO_ESTIMATES = no_data("estimates", "BBB")
_NO_SURPRISES = no_data("earnings surprises", "BBB")


def _estimates():
    return make_estimates(
        earnings=tuple(make_forward_row(period) for period in _PERIODS),
        revenue=tuple(
            make_forward_row(period, average=Decimal("114500000000"))
            for period in _PERIODS
        ),
        growth=(
            GrowthRow("+5y", Decimal("0.123"), None),
            GrowthRow("-5y", Decimal("0.25"), None),
            GrowthRow("LTG", None, Decimal("0.08")),
        ),
        eps_trend=tuple(
            EpsTrendRow(
                period,
                Decimal("2.5"),
                Decimal("2.4"),
                Decimal("2.3"),
                Decimal("2.2"),
                Decimal("2.1"),
                "USD",
            )
            for period in _PERIODS
        ),
        revisions=tuple(EpsRevisionRow(period, 3, 5, 1, 2) for period in _PERIODS),
    )


def _surprises():
    history = tuple(
        SurpriseRow(
            dt.date(2026 - number // 4, 12 - 3 * (number % 4), 28),
            Decimal("1.5"),
            Decimal("1.6"),
            Decimal("0.1"),
            Decimal("4.5"),
        )
        for number in range(12)
    )
    dates = (
        EarningsDateRow(_TODAY, Decimal("1.7"), None, None),
        EarningsDateRow(
            dt.date(2026, 9, 28), Decimal("1.5"), Decimal("1.6"), Decimal("6.67")
        ),
    )
    return make_surprises(history=history, dates=dates)


def _charted_income():
    """An income table whose rows hold five, one and eight values to chart."""
    return dataclasses.replace(
        _table(StatementKind.INCOME, _ANNUAL),
        rows=(
            StatementRow(
                "Total Revenue", (*map(Decimal, (5, 4, 3, 2, 1)), *[None] * 3)
            ),
            StatementRow("Net Income", (Decimal(7), *[None] * 7)),
            StatementRow("Zzz Unlisted Line", tuple(map(Decimal, range(8, 0, -1)))),
        ),
    )


@pytest.fixture(autouse=True)
def _pinned_clock(monkeypatch: pytest.MonkeyPatch) -> None:
    """Fix the time the age of a table is measured against."""
    monkeypatch.setattr(FaView, "_now", lambda self: _NOW)


@pytest.fixture
def fa_env(request):
    """The shell's isolated SQLite and in-memory LangGraph handles."""
    return request.getfixturevalue("shell_env")


@pytest.fixture
def world(monkeypatch: pytest.MonkeyPatch) -> FakeInstrumentWorld:
    """A stock with everything stored, one with nothing forward, a delisted, a fund."""
    world = FakeInstrumentWorld()
    world.install(monkeypatch)
    _stock(world, "AAA")
    _stock(world, "BBB")
    _stock(world, "OLD", delisted_at=_DELISTED_ON)
    fund = world.add_instrument("ETF1", name="Index ETF")
    world.profiles[fund.id] = make_profile(
        name="Index ETF", symbol="ETF1", instrument_type="ETF"
    )
    for symbol in ("AAA", "OLD"):
        world.estimates[world.instruments[symbol].id] = _estimates()
        world.surprises[world.instruments[symbol].id] = _surprises()
    listing = world.instruments["AAA"]
    world.statement_tables[(listing.id, StatementKind.INCOME, _ANNUAL)] = (
        _charted_income()
    )
    return world


def _body(view: FaView):
    return view.query_one(_BODY)


def _chart(view: FaView) -> LineItemChart:
    return view.query_one(_CHART, LineItemChart)


def _status_text(view: FaView) -> str:
    return str(view.query_one(_STATUS, Static).render())


def _screen(app: ShellApp) -> str:
    return "\n".join(_screen_lines(app))


async def _select(view: FaView, pilot, label: str) -> None:
    """Put the grid's cursor on the row whose label starts with ``label``."""
    index = next(at for at, text in enumerate(_labels(view)) if text.startswith(label))
    _grid(view).move_cursor(row=index)
    await pilot.pause()


# --- Estimates ----------------------------------------------------------------------


@pytest.mark.asyncio
async def test_estimates_paint_a_header_and_the_five_blocks_in_place_of_the_grid(
    fa_env, world
) -> None:
    app = _make_shell(fa_env)
    async with app.run_test(size=_ROOMY) as pilot:
        view = await _show(app, pilot, "AAA")
        await _choose(app, pilot, "5")

        screen = _screen(app)
        assert view.state.mode is FaMode.ESTIMATES
        assert "FA AAA  Estimates  USD  fetched 4 h" in screen
        for text in (
            "Earnings per share (USD)",
            "current quarter",
            "next year",
            "Revenue (USD)",
            "114.5B",
            "Growth",
            "next 5 years (+5y)",
            "EPS trend (USD per share)",
            "Revisions (analysts",
        ):
            assert text in screen
        assert _body(view).display
        assert not _grid(view).display


@pytest.mark.asyncio
async def test_a_forward_mode_reads_its_own_view_and_no_statement(
    fa_env, world
) -> None:
    app = _make_shell(fa_env)
    async with app.run_test(size=_ROOMY) as pilot:
        view = await _open(app, pilot)
        # The mode comes first: a symbol is read as soon as it is linked, so linking it
        # on the statement mode would read a statement before the choice was made.
        await pilot.press("5")
        app.workspace.set_ticker("AAA")
        await _load(app, pilot)

        assert world.calls.count("estimates") == 1
        assert world.calls.count("surprises") == 0
        assert world.calls.count("statement_table") == 0
        assert world.calls.count("statement_summaries") == 1

        await _choose(app, pilot, "6")

        assert world.calls.count("estimates") == 1
        assert world.calls.count("surprises") == 1
        assert world.calls.count("statement_table") == 0

        await _load(app, pilot)
        await _load(app, pilot)
        assert world.calls.count("surprises") == 1

        view.action_reload()
        await _load(app, pilot)
        assert world.calls.count("surprises") == 2


@pytest.mark.asyncio
async def test_estimates_older_than_ten_days_are_flagged_stale_with_their_age(
    fa_env, world, monkeypatch
) -> None:
    later = dt.datetime(2026, 12, 23, 7, 0, tzinfo=dt.timezone.utc)
    monkeypatch.setattr(FaView, "_now", lambda self: later)
    app = _make_shell(fa_env)
    async with app.run_test(size=_ROOMY) as pilot:
        await _show(app, pilot, "AAA")
        await _choose(app, pilot, "5")

        assert "FA AAA  Estimates  USD  stale, fetched 11.0 d" in _screen(app)

        await _choose(app, pilot, "6")

        assert "FA AAA  Surprises  stale, fetched 11.0 d" in _screen(app)


@pytest.mark.asyncio
async def test_a_listing_with_no_estimates_says_so_and_greys_the_chip(
    fa_env, world
) -> None:
    app = _make_shell(fa_env)
    async with app.run_test(size=_ROOMY) as pilot:
        view = await _show(app, pilot, "BBB")
        assert not view.query_one("#fa-mode-estimates", Button).disabled

        await _choose(app, pilot, "5")

        assert _NO_ESTIMATES in _screen(app)
        assert not _grid(view).display
        assert not _body(view).display
        assert view.query_one("#fa-mode-estimates", Button).disabled
        assert not view.query_one("#fa-mode-surprises", Button).disabled
        assert "no estimates stored" in _status_text(view)


@pytest.mark.asyncio
async def test_a_listing_with_no_surprises_says_so_and_greys_the_chip(
    fa_env, world
) -> None:
    app = _make_shell(fa_env)
    async with app.run_test(size=_ROOMY) as pilot:
        view = await _show(app, pilot, "BBB")

        await _choose(app, pilot, "6")

        assert _NO_SURPRISES in _screen(app)
        assert view.query_one("#fa-mode-surprises", Button).disabled
        assert "no earnings surprises stored" in _status_text(view)

        await pilot.press("5")
        await _load(app, pilot)

        assert view.state.mode is FaMode.ESTIMATES


@pytest.mark.asyncio
async def test_a_greyed_forward_chip_cannot_be_chosen_again_for_that_listing(
    fa_env, world
) -> None:
    app = _make_shell(fa_env)
    async with app.run_test(size=_ROOMY) as pilot:
        view = await _show(app, pilot, "BBB")
        await _choose(app, pilot, "5")
        await _choose(app, pilot, "1")
        reads = world.calls.count("estimates")

        await _choose(app, pilot, "5")

        assert view.state.mode is FaMode.INCOME
        assert world.calls.count("estimates") == reads


@pytest.mark.asyncio
async def test_the_greyed_forward_chips_follow_the_listing_and_a_reload(
    fa_env, world
) -> None:
    app = _make_shell(fa_env)
    async with app.run_test(size=_ROOMY) as pilot:
        view = await _show(app, pilot, "BBB")
        await _choose(app, pilot, "5")
        assert view.query_one("#fa-mode-estimates", Button).disabled

        app.workspace.set_ticker("AAA")
        await _load(app, pilot)

        assert not view.query_one("#fa-mode-estimates", Button).disabled
        assert "FA AAA  Estimates" in _screen(app)

        app.workspace.set_ticker("BBB")
        await _load(app, pilot)
        assert view.query_one("#fa-mode-estimates", Button).disabled

        world.estimates[world.instruments["BBB"].id] = _estimates()
        view.action_reload()
        await _load(app, pilot)

        assert not view.query_one("#fa-mode-estimates", Button).disabled
        assert "FA BBB  Estimates" in _screen(app)


@pytest.mark.asyncio
@pytest.mark.parametrize("key", ["5", "6"])
async def test_a_fund_gets_the_same_sentence_in_a_forward_mode(
    fa_env, world, key
) -> None:
    app = _make_shell(fa_env)
    async with app.run_test(size=_ROOMY) as pilot:
        view = await _open(app, pilot)
        app.workspace.set_ticker("ETF1")
        await pilot.pause()
        await _choose(app, pilot, key)

        noun = "estimates" if key == "5" else "earnings surprises"
        assert no_data(noun, "ETF1") in _screen(app)
        assert not _body(view).display


@pytest.mark.asyncio
async def test_a_delisted_listing_shows_the_banner_and_the_estimates_it_has(
    fa_env, world
) -> None:
    app = _make_shell(fa_env)
    async with app.run_test(size=_ROOMY) as pilot:
        view = await _show(app, pilot, "OLD")
        await _choose(app, pilot, "5")

        assert view.banner_text == delisted_banner("OLD", _DELISTED_ON)
        assert "FA OLD  Estimates  USD" in _screen(app)
        assert "Earnings per share (USD)" in _screen(app)


@pytest.mark.asyncio
async def test_markup_and_an_escape_in_a_currency_are_drawn_literally(
    fa_env, world
) -> None:
    odd = tuple(make_forward_row(period, currency="[b]\x1b[2J") for period in _PERIODS)
    listing = world.instruments["AAA"]
    world.estimates[listing.id] = dataclasses.replace(_estimates(), earnings=odd)
    app = _make_shell(fa_env)
    async with app.run_test(size=_ROOMY) as pilot:
        await _show(app, pilot, "AAA")
        await _choose(app, pilot, "5")

        rows = _screen_lines(app)
        assert any("Earnings per share ([b][2J)" in row for row in rows)
        assert not any("\x1b" in row for row in rows)


@pytest.mark.asyncio
async def test_a_listing_with_no_currency_says_so_in_the_titles(fa_env, world) -> None:
    listing = world.instruments["AAA"]
    world.quote_currencies[listing.id] = None
    bare = tuple(make_forward_row(period, currency=None) for period in _PERIODS)
    world.estimates[listing.id] = dataclasses.replace(
        _estimates(), earnings=bare, revenue=bare, eps_trend=()
    )
    app = _make_shell(fa_env)
    async with app.run_test(size=_ROOMY) as pilot:
        await _show(app, pilot, "AAA")
        await _choose(app, pilot, "5")

        screen = _screen(app)
        assert "Earnings per share (currency not stored)" in screen
        assert "FA AAA  Estimates  currency not stored  fetched 4 h" in screen


# --- Surprises ----------------------------------------------------------------------


@pytest.mark.asyncio
async def test_surprises_paint_the_history_and_the_dates_with_upcoming_marked(
    fa_env, world
) -> None:
    app = _make_shell(fa_env)
    async with app.run_test(size=_ROOMY) as pilot:
        view = await _show(app, pilot, "AAA")
        await _choose(app, pilot, "6")

        screen = _screen(app)
        assert "FA AAA  Surprises  fetched 4 h" in screen
        assert "Earnings surprises (currency not stored)" in screen
        assert "Earnings dates (currency not stored)" in screen
        assert "4.5%" in screen
        assert "450" not in screen
        upcoming = next(row for row in _screen_lines(app) if "upcoming" in row)
        assert "2026-12-12" in upcoming
        assert _body(view).display
        assert not _grid(view).display


@pytest.mark.asyncio
async def test_switching_between_the_forward_modes_replaces_the_blocks(
    fa_env, world
) -> None:
    app = _make_shell(fa_env)
    async with app.run_test(size=_ROOMY) as pilot:
        view = await _show(app, pilot, "AAA")
        await _choose(app, pilot, "5")
        await _choose(app, pilot, "6")

        screen = _screen(app)
        assert "Earnings surprises" in screen
        assert "Earnings per share" not in screen
        assert "Revisions" not in screen

        await _choose(app, pilot, "1")

        assert _grid(view).display
        assert not _body(view).display
        assert "Total Revenue" in _labels(view)


# --- the 80x24 terminal -------------------------------------------------------------


@pytest.mark.asyncio
@pytest.mark.parametrize("key", ["5", "6"])
async def test_at_80_by_24_no_row_is_wider_than_the_terminal_and_the_body_scrolls(
    fa_env, world, key
) -> None:
    app = _make_shell(fa_env)
    async with app.run_test(size=_COMPACT) as pilot:
        view = await _show(app, pilot, "AAA")
        await _choose(app, pilot, key)

        assert max(len(row) for row in _screen_lines(app)) <= _COLUMNS
        body = _body(view)
        assert body.max_scroll_y > 0
        assert body.max_scroll_x == 0

        await pilot.press("end")
        await scrolled_until(pilot, body, lambda: body.scroll_y == body.max_scroll_y)
        assert max(len(row) for row in _screen_lines(app)) <= _COLUMNS

        await pilot.press("home")
        await scrolled_until(pilot, body, lambda: body.scroll_y == 0)


@pytest.mark.asyncio
async def test_the_arrow_keys_scroll_the_forward_body_and_the_grid_again_after_it(
    fa_env, world
) -> None:
    app = _make_shell(fa_env)
    async with app.run_test(size=_COMPACT) as pilot:
        view = await _show(app, pilot, "AAA")
        await _choose(app, pilot, "5")
        body = _body(view)

        await pilot.press("pagedown")
        await scrolled_until(pilot, body, lambda: body.scroll_y > 0)
        assert _grid(view).cursor_row == 0

        await _choose(app, pilot, "1")
        await pilot.press("down")
        await pilot.pause()

        assert _grid(view).cursor_row == 1


@pytest.mark.asyncio
async def test_a_new_symbol_starts_the_forward_body_at_the_top(fa_env, world) -> None:
    app = _make_shell(fa_env)
    async with app.run_test(size=_COMPACT) as pilot:
        view = await _show(app, pilot, "AAA")
        await _choose(app, pilot, "5")
        body = _body(view)
        await pilot.press("end")
        await scrolled_until(pilot, body, lambda: body.scroll_y == body.max_scroll_y)

        app.workspace.set_ticker("OLD")
        await _load(app, pilot)

        await scrolled_until(pilot, body, lambda: body.scroll_y == 0)
        assert "FA OLD  Estimates" in _screen(app)


# --- the chart ----------------------------------------------------------------------


@pytest.mark.asyncio
async def test_g_charts_the_selected_line_item_across_the_loaded_periods(
    fa_env, world
) -> None:
    app = _make_shell(fa_env)
    async with app.run_test(size=_ROOMY) as pilot:
        view = await _show(app, pilot, "AAA")
        await _select(view, pilot, "Total Revenue")

        await pilot.press("g")
        await pilot.pause()

        chart = _chart(view)
        assert chart.is_open
        assert chart.heading_text.startswith("Total Revenue")
        spec = view.query_one(_CHART_VIEW, ChartView).controller.spec
        series = spec.panes[0].series[0]
        assert series.label == "Total Revenue"
        assert series.y == (1.0, 2.0, 3.0, 4.0, 5.0)
        assert spec.panes[0].unit == "USD"
        assert _grid(view).display
        assert _grid(view).size.height >= 8


@pytest.mark.asyncio
async def test_g_refuses_a_line_item_with_a_single_value_and_says_why(
    fa_env, world
) -> None:
    app = _make_shell(fa_env)
    async with app.run_test(size=_ROOMY) as pilot:
        view = await _show(app, pilot, "AAA")
        await _select(view, pilot, "Net Income")

        await pilot.press("g")
        await pilot.pause()

        assert not _chart(view).is_open
        assert NEEDS_TWO_VALUES in _screen(app)


@pytest.mark.asyncio
async def test_g_on_the_heading_row_asks_for_a_line_item(fa_env, world) -> None:
    app = _make_shell(fa_env)
    async with app.run_test(size=_ROOMY) as pilot:
        view = await _show(app, pilot, "AAA")
        await _select(view, pilot, "Other")

        await pilot.press("g")
        await pilot.pause()

        assert not _chart(view).is_open
        assert NO_LINE_ITEM in _screen(app)


@pytest.mark.asyncio
async def test_a_line_the_catalogue_does_not_list_is_charted_without_a_currency(
    fa_env, world
) -> None:
    app = _make_shell(fa_env)
    async with app.run_test(size=_ROOMY) as pilot:
        view = await _show(app, pilot, "AAA")
        await _select(view, pilot, "Zzz Unlisted")

        await pilot.press("g")
        await pilot.pause()

        spec = view.query_one(_CHART_VIEW, ChartView).controller.spec
        assert _chart(view).is_open
        assert spec.panes[0].unit == ""
        assert spec.panes[0].series[0].label == "Zzz Unlisted Line"


@pytest.mark.asyncio
async def test_a_panel_under_twenty_four_rows_says_it_is_too_small(
    fa_env, world
) -> None:
    app = _make_shell(fa_env)
    async with app.run_test(size=_COMPACT) as pilot:
        view = await _show(app, pilot, "AAA")
        await _select(view, pilot, "Total Revenue")
        assert view.size.height < 24

        await pilot.press("g")
        await pilot.pause()

        assert not _chart(view).is_open
        assert TOO_SMALL in _screen(app)


@pytest.mark.asyncio
async def test_escape_closes_the_chart_and_the_sentence(fa_env, world) -> None:
    app = _make_shell(fa_env)
    async with app.run_test(size=_ROOMY) as pilot:
        view = await _show(app, pilot, "AAA")
        await _select(view, pilot, "Total Revenue")
        await pilot.press("g")
        await pilot.pause()
        assert _chart(view).is_open

        await pilot.press("escape")
        await pilot.pause()

        assert not _chart(view).is_open
        assert not view.query_one("#fa-chart-pane").display

        await _select(view, pilot, "Net Income")
        await pilot.press("g")
        await pilot.pause()
        assert NEEDS_TWO_VALUES in _screen(app)

        await pilot.press("escape")
        await pilot.pause()

        assert NEEDS_TWO_VALUES not in _screen(app)


@pytest.mark.asyncio
async def test_escape_is_left_to_the_shell_while_nothing_is_open(fa_env, world) -> None:
    app = _make_shell(fa_env)
    async with app.run_test(size=_ROOMY) as pilot:
        view = await _show(app, pilot, "AAA")

        assert view.check_action("close_chart", ()) is False

        await _select(view, pilot, "Total Revenue")
        await pilot.press("g")
        await pilot.pause()

        assert view.check_action("close_chart", ()) is True


@pytest.mark.asyncio
@pytest.mark.parametrize("change", ["2", "4", "m", "5", "6"])
async def test_a_mode_or_period_change_closes_the_chart(fa_env, world, change) -> None:
    app = _make_shell(fa_env)
    async with app.run_test(size=_ROOMY) as pilot:
        view = await _show(app, pilot, "AAA")
        await _select(view, pilot, "Total Revenue")
        await pilot.press("g")
        await pilot.pause()
        assert _chart(view).is_open

        await _choose(app, pilot, change)

        assert not _chart(view).is_open


@pytest.mark.asyncio
async def test_a_new_symbol_closes_the_chart(fa_env, world) -> None:
    app = _make_shell(fa_env)
    async with app.run_test(size=_ROOMY) as pilot:
        view = await _show(app, pilot, "AAA")
        await _select(view, pilot, "Total Revenue")
        await pilot.press("g")
        await pilot.pause()

        app.workspace.set_ticker("BBB")
        await pilot.pause()

        assert not _chart(view).is_open


@pytest.mark.asyncio
async def test_a_reload_closes_the_chart_because_its_rows_may_have_changed(
    fa_env, world
) -> None:
    app = _make_shell(fa_env)
    async with app.run_test(size=_ROOMY) as pilot:
        view = await _show(app, pilot, "AAA")
        await _select(view, pilot, "Total Revenue")
        await pilot.press("g")
        await pilot.pause()

        view.action_reload()
        await _load(app, pilot)

        assert not _chart(view).is_open


@pytest.mark.asyncio
@pytest.mark.parametrize("key", ["5", "6"])
async def test_g_does_nothing_in_a_forward_mode(fa_env, world, key) -> None:
    app = _make_shell(fa_env)
    async with app.run_test(size=_ROOMY) as pilot:
        view = await _show(app, pilot, "AAA")
        await _choose(app, pilot, key)

        await pilot.press("g")
        await pilot.pause()

        assert not _chart(view).is_open
        for sentence in (NEEDS_TWO_VALUES, NO_LINE_ITEM, TOO_SMALL):
            assert sentence not in _screen(app)


@pytest.mark.asyncio
async def test_g_is_the_screens_while_it_has_focus_and_not_the_audit_toggle(
    fa_env, world, monkeypatch
) -> None:
    reached: list[str] = []
    monkeypatch.setattr(
        ShellApp, "action_audit_toggle_scope", lambda self: reached.append("audit")
    )
    app = _make_shell(fa_env)
    async with app.run_test(size=_ROOMY) as pilot:
        view = await _show(app, pilot, "AAA")
        view.focus()
        await _select(view, pilot, "Total Revenue")

        await pilot.press("g")
        await pilot.pause()

        assert app.focused is view
        assert reached == []
        assert _chart(view).is_open


@pytest.mark.asyncio
async def test_a_chart_that_loses_its_room_gives_way_to_the_sentence(
    fa_env, world
) -> None:
    app = _make_shell(fa_env)
    async with app.run_test(size=_ROOMY) as pilot:
        view = await _show(app, pilot, "AAA")
        await _select(view, pilot, "Total Revenue")
        await pilot.press("g")
        await pilot.pause()
        assert _chart(view).is_open

        await pilot.resize_terminal(*_COMPACT)
        await pilot.pause()
        await pilot.pause()

        assert not _chart(view).is_open
        assert TOO_SMALL in _screen(app)
