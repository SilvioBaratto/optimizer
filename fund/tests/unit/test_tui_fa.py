"""The FA screen: a listing's stored statements and valuation drawn in a grid.

The shell runs under Textual's headless pilot with the in-memory readers of
``FakeInstrumentWorld``, and a poll tick is driven by hand so a test decides when the
read starts and when its answer is painted. What each figure is spelled as and how many
periods fit a width is decided by the pure modules (``test_fa_model.py``); here the
question is that the right cells reach the screen, at 80x24 as well as at the full size,
that the mode and period chips work and stay on screen whatever a read says, and that a
mode left behind never paints.
"""

from __future__ import annotations

import contextlib
import dataclasses
import datetime as dt
import threading
import time
from collections.abc import Callable
from decimal import Decimal

import pytest
from _instrument_fakes import (
    FakeInstrumentWorld,
    make_profile,
    make_statement_summary,
    make_statement_table,
)
from _workspace_helpers import open_view
from portopt_db.instrument_views import PeriodKind, StatementKind, StatementRow
from rich.text import Text
from sqlalchemy.exc import OperationalError
from test_tui import _screen_lines
from test_tui_workspace import _make_shell, shell_env  # noqa: F401  (``fa_env``)
from textual.binding import Binding, BindingType
from textual.pilot import Pilot
from textual.widgets import Button

from fund import observe
from fund.tui import views as tui_views
from fund.tui._views.fa import FaView
from fund.tui._views.fa_grid import StatementGrid
from fund.tui._views.fa_model import FaMode
from fund.tui._views.instrument_text import (
    delisted_banner,
    fund_has_no_statements,
    no_data,
)
from fund.tui.app import ShellApp

_FULL = (188, 48)
_COMPACT = (80, 24)
_COLUMNS = 80
_WAIT_SECONDS = 10.0
_DELISTED_ON = dt.date(2026, 6, 30)
_NOW = dt.datetime(2026, 12, 12, 11, 0, tzinfo=dt.timezone.utc)
_ELEVEN_DAYS_LATER = dt.datetime(2026, 12, 23, 7, 0, tzinfo=dt.timezone.utc)
_CURRENT = dt.date(2026, 12, 12)
_ANNUAL = PeriodKind.ANNUAL
_QUARTERLY = PeriodKind.QUARTERLY
_POINT = PeriodKind.POINT_IN_TIME
_GRID = "#fa-grid"
_HEADER = "#fa-header"
_ANNUAL_PERIODS = tuple(dt.date(2026 - number, 9, 27) for number in range(8))
_QUARTER_PERIODS = tuple(
    dt.date(2026, 9, 30) - dt.timedelta(days=91 * number) for number in range(12)
)
_VALUATION_PERIODS = (
    _CURRENT,
    dt.date(2026, 9, 30),
    dt.date(2026, 6, 30),
    dt.date(2026, 3, 31),
    dt.date(2025, 12, 31),
)
_CHIPS = ("Income", "Balance", "Cash flow", "Valuation", "Estimates", "Surprises")
_MODE_KEYS = {
    FaMode.INCOME: "1",
    FaMode.BALANCE: "2",
    FaMode.CASH_FLOW: "3",
    FaMode.VALUATION: "4",
    FaMode.ESTIMATES: "5",
    FaMode.SURPRISES: "6",
}
_STATEMENT_ROWS = {
    StatementKind.INCOME: (
        ("Total Revenue", Decimal("114500000000")),
        ("Diluted EPS", Decimal("6.425")),
        ("Tax Rate For Calcs", Decimal("0.21")),
        ("Zzz Unlisted Line", Decimal("1234567.5")),
        ("Net Income", None),
    ),
    StatementKind.BALANCE: (("Total Assets", Decimal("352000000000")),),
    StatementKind.CASH_FLOW: (("Operating Cash Flow", Decimal("110500000000")),),
    StatementKind.VALUATION: (
        ("Market Cap", Decimal("3000000000000")),
        ("Trailing P/E", Decimal("31.525")),
    ),
}


def _table(kind: StatementKind, period_kind: PeriodKind, **overrides):
    periods = {
        _ANNUAL: _ANNUAL_PERIODS,
        _QUARTERLY: _QUARTER_PERIODS,
        _POINT: _VALUATION_PERIODS,
    }[period_kind]
    rows = tuple(
        StatementRow(label, tuple(value for _ in periods))
        for label, value in _STATEMENT_ROWS[kind]
    )
    fields = {
        "kind": kind,
        "period_kind": period_kind,
        "periods": periods,
        "rows": rows,
        "current_date": _CURRENT if kind is StatementKind.VALUATION else None,
        **overrides,
    }
    return make_statement_table(**fields)


def _groups(*, quarterly: bool, cash_flow: bool):
    """The statement groups a stock stores, as ``(kind, period kind)`` pairs."""
    pairs = [(StatementKind.VALUATION, _POINT)]
    for kind in (StatementKind.INCOME, StatementKind.BALANCE, StatementKind.CASH_FLOW):
        if kind is StatementKind.CASH_FLOW and not cash_flow:
            continue
        pairs.append((kind, _ANNUAL))
        if quarterly:
            pairs.append((kind, _QUARTERLY))
    return pairs


def _stock(
    world: FakeInstrumentWorld,
    symbol: str,
    *,
    quarterly: bool = True,
    cash_flow: bool = True,
    delisted_at: dt.date | None = None,
) -> None:
    """Add a stock that stores the groups asked for."""
    listing = world.add_instrument(
        symbol, name=f"{symbol} Inc", delisted_at=delisted_at
    )
    world.profiles[listing.id] = make_profile(
        name=f"{symbol} Corp", symbol=symbol, instrument_type="STOCK"
    )
    pairs = _groups(quarterly=quarterly, cash_flow=cash_flow)
    world.statement_summaries[listing.id] = [
        make_statement_summary(kind=kind, period_kind=period_kind)
        for kind, period_kind in pairs
    ]
    for kind, period_kind in pairs:
        world.statement_tables[(listing.id, kind, period_kind)] = _table(
            kind, period_kind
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
    """Stocks that store everything, only annual data or no cash flow, and a fund."""
    world = FakeInstrumentWorld()
    world.install(monkeypatch)
    _stock(world, "AAA")
    _stock(world, "BBB")
    _stock(world, "ANN", quarterly=False)
    _stock(world, "NOCF", cash_flow=False)
    _stock(world, "OLD", delisted_at=_DELISTED_ON)
    fund = world.add_instrument("ETF1", name="Index ETF")
    world.profiles[fund.id] = make_profile(
        name="Index ETF", symbol="ETF1", instrument_type="ETF"
    )
    empty = world.add_instrument("EMPTY", name="Empty Inc")
    world.profiles[empty.id] = make_profile(
        name="Empty Corp", symbol="EMPTY", instrument_type="STOCK"
    )
    return world


async def _until(pilot: Pilot, condition: Callable[[], bool]) -> None:
    end = time.monotonic() + _WAIT_SECONDS
    while not condition():
        assert time.monotonic() < end, "timed out waiting for the condition"
        await pilot.pause(0.02)


async def _load(app: ShellApp, pilot: Pilot) -> None:
    """Run one poll tick and wait for its off-loop read and the paint that follows."""
    app._poll()
    await app.workers.wait_for_complete()
    await pilot.pause()


async def _open(app: ShellApp, pilot: Pilot) -> FaView:
    view = await open_view(app, "fa", pilot)
    assert isinstance(view, FaView)
    return view


async def _show(app: ShellApp, pilot: Pilot, symbol: str) -> FaView:
    """Open FA, link ``symbol`` as the command bar does and draw its read."""
    view = await _open(app, pilot)
    app.workspace.set_ticker(symbol)
    await pilot.pause()
    await _load(app, pilot)
    return view


async def _choose(app: ShellApp, pilot: Pilot, key: str) -> None:
    """Press a key of the screen and draw the read it asks for."""
    await pilot.press(key)
    await _load(app, pilot)


def _grid(view: FaView) -> StatementGrid:
    return view.query_one(_GRID, StatementGrid)


def _cells(view: FaView) -> list[list[str]]:
    """Every row of the grid as the text of its cells, whatever the viewport shows."""
    grid = _grid(view)
    return [
        [cell.plain if isinstance(cell, Text) else str(cell) for cell in row]
        for row in (grid.get_row_at(index) for index in range(grid.row_count))
    ]


def _labels(view: FaView) -> list[str]:
    return [row[0] for row in _cells(view)]


def _record_painted_kinds(
    monkeypatch: pytest.MonkeyPatch,
) -> list[StatementKind | None]:
    """Note the kind of every table the grid is handed, ``None`` for a sentence."""
    painted: list[StatementKind | None] = []
    show = StatementGrid.show

    def noting(self, table, *args, **kwargs):
        painted.append(None if table is None else table.kind)
        return show(self, table, *args, **kwargs)

    monkeypatch.setattr(StatementGrid, "show", noting)
    return painted


def _row_of(view: FaView, label: str) -> list[str]:
    return next(row for row in _cells(view) if row[0].startswith(label))


def _screen_row(app: ShellApp, text: str) -> str:
    return next(row for row in _screen_lines(app) if text in row)


async def _until_drawn(pilot: Pilot, app: ShellApp, text: str) -> None:
    """Wait for ``text`` on screen: the data behind it changes before it is drawn."""
    await _until(pilot, lambda: any(text in row for row in _screen_lines(app)))


def _database_error() -> OperationalError:
    return OperationalError("SELECT 1", {}, Exception("boom"))


# --- the registry ------------------------------------------------------------------


def test_the_fa_key_builds_an_fa_view() -> None:
    assert tui_views._VIEW_CLASSES["fa"] is FaView


# --- what an income statement shows --------------------------------------------------


@pytest.mark.asyncio
async def test_an_annual_income_statement_is_drawn_under_its_header(
    fa_env, world
) -> None:
    app = _make_shell(fa_env)
    async with app.run_test(size=_FULL) as pilot:
        view = await _show(app, pilot, "AAA")

        assert (
            "FA AAA  Income  annual  USD  latest 2026-09-27  fetched 4 h"
            in _screen_row(app, "FA AAA")
        )
        assert view.query_one(_HEADER).display
        assert _grid(view).display
        screen = "\n".join(_screen_lines(app))
        for period in _ANNUAL_PERIODS:
            assert period.isoformat() in screen


@pytest.mark.asyncio
async def test_each_figure_is_spelled_for_its_unit_and_the_unknown_ones_come_last(
    fa_env, world
) -> None:
    app = _make_shell(fa_env)
    async with app.run_test(size=_FULL) as pilot:
        view = await _show(app, pilot, "AAA")

        assert _row_of(view, "Total Revenue")[1] == "114.5B USD"
        assert _row_of(view, "Diluted EPS")[1].strip() == "6.43 USD"
        tax = _row_of(view, "Tax Rate For Calcs")
        assert tax[1].strip() == "21.0%"
        assert "USD" not in tax[1]
        labels = [row[0] for row in _cells(view)]
        assert labels.index("Total Revenue") < labels.index("Diluted EPS")
        assert labels[-1] == "Zzz Unlisted Line"
        unknown_row = _screen_row(app, "Zzz Unlisted Line")
        assert "1234567.5" in unknown_row
        assert "unit not known" in unknown_row


@pytest.mark.asyncio
async def test_a_missing_value_prints_a_dash_and_never_none(fa_env, world) -> None:
    app = _make_shell(fa_env)
    async with app.run_test(size=_FULL) as pilot:
        view = await _show(app, pilot, "AAA")

        cells = _row_of(view, "Net Income")[1:]
        assert {cell for cell in cells if cell.strip()} == {"-"}
        assert not any("None" in row for row in _screen_lines(app))
        assert "-" in _screen_row(app, "Net Income")


@pytest.mark.asyncio
async def test_a_stale_table_shows_the_flag_and_its_age(
    fa_env, world, monkeypatch
) -> None:
    monkeypatch.setattr(FaView, "_now", lambda self: _ELEVEN_DAYS_LATER)
    app = _make_shell(fa_env)
    async with app.run_test(size=_FULL) as pilot:
        await _show(app, pilot, "AAA")

        header = _screen_row(app, "FA AAA")
        assert "stale" in header
        assert "11.0 d" in header


@pytest.mark.asyncio
async def test_a_table_with_no_currency_says_so_in_the_header(fa_env, world) -> None:
    listing = world.instruments["AAA"]
    table = _table(StatementKind.INCOME, _ANNUAL, currency=None)
    world.statement_tables[(listing.id, StatementKind.INCOME, _ANNUAL)] = table
    app = _make_shell(fa_env)
    async with app.run_test(size=_FULL) as pilot:
        view = await _show(app, pilot, "AAA")

        assert "currency not stored" in _screen_row(app, "FA AAA")
        assert _row_of(view, "Total Revenue")[1].strip() == "114.5B"


# --- the other modes -----------------------------------------------------------------


@pytest.mark.asyncio
async def test_the_valuation_names_the_current_panel_first_then_the_quarter_ends(
    fa_env, world
) -> None:
    app = _make_shell(fa_env)
    async with app.run_test(size=_FULL) as pilot:
        view = await _show(app, pilot, "AAA")
        await _choose(app, pilot, "4")

        assert view.state.mode is FaMode.VALUATION
        heading = _screen_row(app, "Current 2026-12-12")
        assert heading.index("Current 2026-12-12") < heading.index("2026-09-30")
        assert heading.index("2026-09-30") < heading.index("2026-06-30")
        assert "FA AAA  Valuation  point in time  USD" in _screen_row(app, "FA AAA")
        assert _row_of(view, "Market Cap")[1].strip() == "3.0T USD"
        assert _row_of(view, "Trailing P/E")[1].strip() == "31.53"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("mode", "label"),
    [
        (FaMode.BALANCE, "Total Assets"),
        (FaMode.CASH_FLOW, "Operating Cash Flow"),
    ],
)
async def test_each_statement_mode_draws_its_own_statement(
    fa_env, world, mode, label
) -> None:
    app = _make_shell(fa_env)
    async with app.run_test(size=_FULL) as pilot:
        view = await _show(app, pilot, "AAA")
        await _choose(app, pilot, _MODE_KEYS[mode])

        assert label in [row[0] for row in _cells(view)]
        assert not any(row[0] == "Total Revenue" for row in _cells(view))


@pytest.mark.asyncio
async def test_the_period_chips_switch_between_annual_and_quarterly(
    fa_env, world
) -> None:
    app = _make_shell(fa_env)
    async with app.run_test(size=_FULL) as pilot:
        view = await _show(app, pilot, "AAA")

        await _choose(app, pilot, "m")

        await _until_drawn(pilot, app, "FA AAA  Income  quarterly")
        assert len(_cells(view)[0]) - 1 > 8
        assert _QUARTER_PERIODS[0].isoformat() in "\n".join(_screen_lines(app))

        await _choose(app, pilot, "y")

        await _until_drawn(pilot, app, "FA AAA  Income  annual")


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("mode", "noun"),
    [(FaMode.ESTIMATES, "estimates"), (FaMode.SURPRISES, "earnings surprises")],
)
async def test_the_forward_modes_start_no_statement_read_and_no_longer_say_loading(
    fa_env, world, mode, noun
) -> None:
    app = _make_shell(fa_env)
    async with app.run_test(size=_FULL) as pilot:
        view = await _open(app, pilot)
        # The mode comes first: a symbol is read as soon as it is linked, so linking it
        # on the statement mode would read a statement before the choice was made.
        await pilot.press(_MODE_KEYS[mode])
        app.workspace.set_ticker("AAA")
        await _load(app, pilot)

        assert view.state.mode is mode
        assert any(no_data(noun, "AAA") in row for row in _screen_lines(app))
        assert not any("loading" in row for row in _screen_lines(app))
        assert not _grid(view).display
        assert world.calls.count("statement_table") == 0


@pytest.mark.asyncio
async def test_a_mode_key_is_a_hidden_binding_of_the_screen(fa_env, world) -> None:
    app = _make_shell(fa_env)
    async with app.run_test(size=_FULL) as pilot:
        view = await _show(app, pilot, "AAA")

        for mode, key in _MODE_KEYS.items():
            await pilot.press(key)
            await pilot.pause()
            assert view.state.mode is mode


@pytest.mark.asyncio
async def test_the_chips_are_buttons_that_select_their_mode(fa_env, world) -> None:
    app = _make_shell(fa_env)
    async with app.run_test(size=_FULL) as pilot:
        view = await _show(app, pilot, "AAA")

        view.query_one("#fa-mode-balance", Button).press()
        await pilot.pause()
        await _load(app, pilot)

        assert view.state.mode is FaMode.BALANCE
        assert "Total Assets" in [row[0] for row in _cells(view)]


# --- funds and listings with nothing to show --------------------------------------


@pytest.mark.asyncio
@pytest.mark.parametrize("key", ["1", "2", "3", "4"])
async def test_a_fund_says_it_has_no_statements_in_every_statement_mode(
    fa_env, world, key
) -> None:
    app = _make_shell(fa_env)
    async with app.run_test(size=_FULL) as pilot:
        view = await _open(app, pilot)
        app.workspace.set_ticker("ETF1")
        await pilot.pause()
        await _choose(app, pilot, key)

        assert any(fund_has_no_statements("ETF1") in row for row in _screen_lines(app))
        assert not _grid(view).display
        assert not any("loading" in row for row in _screen_lines(app))


@pytest.mark.asyncio
async def test_a_stock_with_no_statement_says_none_is_stored(fa_env, world) -> None:
    app = _make_shell(fa_env)
    async with app.run_test(size=_FULL) as pilot:
        view = await _show(app, pilot, "EMPTY")

        rows = _screen_lines(app)
        assert any(no_data("statements", "EMPTY") in row for row in rows)
        assert not any(fund_has_no_statements("EMPTY") in row for row in rows)
        assert not _grid(view).display


@pytest.mark.asyncio
async def test_a_group_the_listing_does_not_store_says_which_one(fa_env, world) -> None:
    app = _make_shell(fa_env)
    async with app.run_test(size=_FULL) as pilot:
        view = await _show(app, pilot, "ANN")
        view.state.select_period(_QUARTERLY)
        await _load(app, pilot)

        assert any(
            no_data("quarterly income statement", "ANN") in row
            for row in _screen_lines(app)
        )
        assert not _grid(view).display


@pytest.mark.asyncio
async def test_a_delisted_listing_shows_the_banner_and_the_statements_it_has(
    fa_env, world
) -> None:
    app = _make_shell(fa_env)
    async with app.run_test(size=_FULL) as pilot:
        view = await _show(app, pilot, "OLD")

        banner = delisted_banner("OLD", _DELISTED_ON)
        assert view.banner_text == banner
        rows = _screen_lines(app)
        banner_at = next(at for at, row in enumerate(rows) if banner in row)
        header_at = next(at for at, row in enumerate(rows) if "FA OLD" in row)
        assert banner_at < header_at
        assert "Total Revenue" in [row[0] for row in _cells(view)]


# --- what a listing cannot show is greyed -----------------------------------------


@pytest.mark.asyncio
async def test_a_stock_with_only_annual_data_greys_the_quarterly_chip_with_its_reason(
    fa_env, world
) -> None:
    app = _make_shell(fa_env)
    async with app.run_test(size=_FULL) as pilot:
        view = await _show(app, pilot, "ANN")

        assert view.query_one("#fa-period-quarterly", Button).disabled
        assert not view.query_one("#fa-period-annual", Button).disabled
        assert any(
            "Quarterly: none stored for Income" in row for row in _screen_lines(app)
        )

        await pilot.press("m")
        await _load(app, pilot)

        assert view.state.period is _ANNUAL
        assert world.calls.count("statement_table") == 1


@pytest.mark.asyncio
async def test_a_stock_with_no_cash_flow_greys_the_cash_flow_chip_with_its_reason(
    fa_env, world
) -> None:
    app = _make_shell(fa_env)
    async with app.run_test(size=_FULL) as pilot:
        view = await _show(app, pilot, "NOCF")

        assert view.query_one("#fa-mode-cash_flow", Button).disabled
        assert not view.query_one("#fa-mode-balance", Button).disabled
        assert any(
            "Cash flow: none stored (annual)" in row for row in _screen_lines(app)
        )

        await pilot.press("3")
        await _load(app, pilot)

        assert view.state.mode is FaMode.INCOME


@pytest.mark.asyncio
async def test_the_greyed_chips_follow_the_listing_on_screen(fa_env, world) -> None:
    app = _make_shell(fa_env)
    async with app.run_test(size=_FULL) as pilot:
        view = await _show(app, pilot, "ANN")
        assert view.query_one("#fa-period-quarterly", Button).disabled

        app.workspace.set_ticker("AAA")
        await _load(app, pilot)

        assert not view.query_one("#fa-period-quarterly", Button).disabled
        assert not any("none stored" in row for row in _screen_lines(app))


@pytest.mark.asyncio
async def test_the_period_chips_are_greyed_in_a_mode_with_no_period(
    fa_env, world
) -> None:
    app = _make_shell(fa_env)
    async with app.run_test(size=_FULL) as pilot:
        view = await _show(app, pilot, "AAA")
        await _choose(app, pilot, "4")

        assert view.query_one("#fa-period-annual", Button).disabled
        assert view.query_one("#fa-period-quarterly", Button).disabled
        assert any("statements only" in row for row in _screen_lines(app))

        await _choose(app, pilot, "m")

        assert view.state.mode is FaMode.VALUATION
        assert app.is_running
        assert world.calls.count("statement_table") == 2


@pytest.mark.asyncio
async def test_the_chosen_chip_is_marked_beyond_its_colour(fa_env, world) -> None:
    app = _make_shell(fa_env)
    async with app.run_test(size=_FULL) as pilot:
        view = await _show(app, pilot, "AAA")

        income = view.query_one("#fa-mode-income", Button)
        balance = view.query_one("#fa-mode-balance", Button)
        assert "●" in str(income.label)
        assert "●" not in str(balance.label)

        await _choose(app, pilot, "2")

        assert "●" in str(balance.label)
        assert "●" not in str(income.label)


@pytest.mark.asyncio
@pytest.mark.parametrize("size", [_COMPACT, _FULL])
async def test_every_chip_reads_in_full_whichever_mode_is_chosen(
    fa_env, world, size
) -> None:
    app = _make_shell(fa_env)
    async with app.run_test(size=size) as pilot:
        await _show(app, pilot, "AAA")

        for key in "123456":
            await _choose(app, pilot, key)

            chip_row = next(row for row in _screen_lines(app) if "Income" in row)
            for chip in _CHIPS:
                assert chip in chip_row


# --- the keys of the screen and the keys of the shell --------------------------------


def _keys_of(bindings: list[BindingType]) -> set[str]:
    return {
        binding.key if isinstance(binding, Binding) else binding[0]
        for binding in bindings
    }


def test_the_screen_binds_none_of_the_keys_the_shell_owns() -> None:
    shell_keys = _keys_of(ShellApp.BINDINGS)

    assert {"a", "q", "r", "k", "slash"} <= shell_keys
    # ``g`` is the shell's Audit scope toggle, a silent no-op off the Audit panel, and
    # the chart key here: a view's own binding wins while it has focus, as the table
    # browser's ``g`` relies on.
    assert not _keys_of(FaView.BINDINGS) & shell_keys - {"g"}
    assert {"y", "m", "g"} <= _keys_of(FaView.BINDINGS)
    assert not set("123456") & shell_keys


@pytest.mark.asyncio
async def test_approve_and_quit_reach_the_shell_while_the_screen_has_focus(
    fa_env, world, monkeypatch
) -> None:
    reached: list[str] = []

    async def quit_noted(self) -> None:
        reached.append("quit")

    monkeypatch.setattr(
        ShellApp, "action_decide_approve", lambda self: reached.append("approve")
    )
    monkeypatch.setattr(ShellApp, "action_quit", quit_noted)
    app = _make_shell(fa_env)
    async with app.run_test(size=_FULL) as pilot:
        view = await _show(app, pilot, "AAA")
        view.focus()
        await pilot.pause()
        assert app.focused is view

        await pilot.press("a")
        await pilot.press("q")

        assert reached == ["approve", "quit"]
        assert view.state.period is _ANNUAL


@pytest.mark.asyncio
async def test_y_and_m_choose_the_period_and_the_digits_the_mode(fa_env, world) -> None:
    app = _make_shell(fa_env)
    async with app.run_test(size=_FULL) as pilot:
        view = await _show(app, pilot, "AAA")

        await pilot.press("m")
        assert view.state.period is _QUARTERLY
        await pilot.press("y")
        assert view.state.period is _ANNUAL
        for mode, key in _MODE_KEYS.items():
            await pilot.press(key)
            assert view.state.mode is mode
        await app.workers.wait_for_complete()


# --- a choice is read at once ---------------------------------------------------------


@pytest.mark.asyncio
async def test_choosing_a_mode_reads_it_at_once_without_a_poll_tick(
    fa_env, world
) -> None:
    app = _make_shell(fa_env)
    async with app.run_test(size=_FULL) as pilot:
        view = await _show(app, pilot, "AAA")

        await pilot.press("2")
        await _until(pilot, lambda: "Total Assets" in _labels(view))

        assert "Total Revenue" not in _labels(view)
        assert world.calls.count("statement_table") == 2


@pytest.mark.asyncio
async def test_choosing_a_period_reads_it_at_once_without_a_poll_tick(
    fa_env, world
) -> None:
    app = _make_shell(fa_env)
    async with app.run_test(size=_FULL) as pilot:
        view = await _show(app, pilot, "AAA")

        await pilot.press("m")
        await _until(
            pilot, lambda: "FA AAA  Income  quarterly" in "\n".join(_screen_lines(app))
        )

        assert len(_cells(view)[0]) - 1 > 8
        assert world.calls.count("statement_table") == 2


@pytest.mark.asyncio
async def test_two_quick_choices_end_on_the_last_one(fa_env, world) -> None:
    app = _make_shell(fa_env)
    async with app.run_test(size=_FULL) as pilot:
        view = await _show(app, pilot, "AAA")

        await pilot.press("2")
        await pilot.press("3")
        await _until(pilot, lambda: "Operating Cash Flow" in _labels(view))

        assert view.state.mode is FaMode.CASH_FLOW
        assert "Total Assets" not in _labels(view)
        await _until_drawn(pilot, app, "FA AAA  Cash flow")
        assert world.calls.count("statement_table") <= 3


# --- the chips stay usable ----------------------------------------------------------


@pytest.mark.asyncio
async def test_the_chips_stay_on_screen_while_no_symbol_is_linked(
    fa_env, world
) -> None:
    app = _make_shell(fa_env)
    async with app.run_test(size=_FULL) as pilot:
        await _open(app, pilot)
        await _load(app, pilot)

        screen = "\n".join(_screen_lines(app))
        for chip in (*_CHIPS, "Annual", "Quarterly"):
            assert chip in screen


@pytest.mark.asyncio
async def test_the_chips_stay_on_screen_and_usable_when_the_read_fails(
    fa_env, world
) -> None:
    world.errors["instrument_for"] = _database_error()
    app = _make_shell(fa_env)
    async with app.run_test(size=_FULL) as pilot:
        view = await _show(app, pilot, "AAA")

        assert "could not read AAA" in view.message_text
        screen = "\n".join(_screen_lines(app))
        for chip in _CHIPS:
            assert chip in screen

        del world.errors["instrument_for"]
        await _choose(app, pilot, "2")

        assert view.state.mode is FaMode.BALANCE
        assert "Total Assets" in [row[0] for row in _cells(view)]


@pytest.mark.asyncio
async def test_the_chips_stay_on_screen_for_an_unknown_symbol(fa_env, world) -> None:
    app = _make_shell(fa_env)
    async with app.run_test(size=_FULL) as pilot:
        await _show(app, pilot, "ZZZ")

        screen = "\n".join(_screen_lines(app))
        assert "no listing carries this symbol" in screen
        for chip in _CHIPS:
            assert chip in screen


@pytest.mark.asyncio
async def test_the_keys_work_across_mode_switches_and_the_arrows_move_the_grid(
    fa_env, world
) -> None:
    app = _make_shell(fa_env)
    async with app.run_test(size=_FULL) as pilot:
        view = await _show(app, pilot, "AAA")
        await _choose(app, pilot, "2")
        await _choose(app, pilot, "3")

        assert view.state.mode is FaMode.CASH_FLOW
        assert "Operating Cash Flow" in [row[0] for row in _cells(view)]

        await _choose(app, pilot, "1")
        await pilot.press("down")
        await pilot.pause()

        assert _grid(view).cursor_row == 1


# --- a mode left behind ---------------------------------------------------------------


@pytest.mark.asyncio
async def test_two_quick_mode_switches_drop_the_answer_of_the_first_read(
    fa_env, world, monkeypatch
) -> None:
    started, release = threading.Event(), threading.Event()
    first_read = []
    original = world.record

    def gated(method: str) -> None:
        original(method)
        if method == "statement_table" and not first_read:
            first_read.append(method)
            started.set()
            assert release.wait(_WAIT_SECONDS)

    painted = _record_painted_kinds(monkeypatch)
    monkeypatch.setattr(world, "record", gated)
    app = _make_shell(fa_env)
    async with app.run_test(size=_FULL) as pilot:
        view = await _open(app, pilot)
        app.workspace.set_ticker("AAA")
        await pilot.pause()
        app._poll()
        await _until(pilot, started.is_set)
        await pilot.press("2")
        await pilot.press("3")
        release.set()
        await _until(pilot, lambda: "Operating Cash Flow" in _labels(view))

        assert view.state.mode is FaMode.CASH_FLOW
        assert not any(row[0] == "Total Revenue" for row in _cells(view))
        assert StatementKind.INCOME not in painted
        assert StatementKind.BALANCE not in painted
        assert world.calls.count("statement_table") == 2


@pytest.mark.asyncio
async def test_a_choice_made_while_a_read_is_out_is_read_when_that_one_returns(
    fa_env, world, monkeypatch
) -> None:
    started, release = threading.Event(), threading.Event()
    held = []
    original = world.record
    app = _make_shell(fa_env)
    async with app.run_test(size=_FULL) as pilot:
        view = await _show(app, pilot, "AAA")

        def gated(method: str) -> None:
            original(method)
            if method == "statement_table" and not held:
                held.append(method)
                started.set()
                assert release.wait(_WAIT_SECONDS)

        monkeypatch.setattr(world, "record", gated)
        await pilot.press("2")
        await _until(pilot, started.is_set)
        await pilot.press("3")
        release.set()
        await _until(pilot, lambda: "Operating Cash Flow" in _labels(view))

        assert "Total Assets" not in _labels(view)
        assert world.calls.count("statement_table") == 3


@pytest.mark.asyncio
async def test_a_read_uses_the_choice_it_was_dispatched_for(
    fa_env, world, monkeypatch
) -> None:
    started, release = threading.Event(), threading.Event()
    statements_read: list[tuple[StatementKind, PeriodKind]] = []
    read_statement = observe.instrument_statement

    def spy(session, symbol, kind, period_kind):
        statements_read.append((kind, period_kind))
        return read_statement(session, symbol, kind, period_kind)

    monkeypatch.setattr(observe, "instrument_statement", spy)
    app = _make_shell(fa_env)
    async with app.run_test(size=_FULL) as pilot:
        view = await _show(app, pilot, "AAA")
        statements_read.clear()
        real_factory = app._session_factory

        @contextlib.contextmanager
        def held_factory():
            started.set()
            assert release.wait(_WAIT_SECONDS)
            with real_factory() as session:
                yield session

        monkeypatch.setattr(app, "_session_factory", held_factory)
        await pilot.press("2")
        await _until(pilot, started.is_set)
        view.state.select_mode(FaMode.CASH_FLOW)
        release.set()
        await _until(pilot, lambda: "Operating Cash Flow" in _labels(view))

        assert statements_read[0] == (StatementKind.BALANCE, _ANNUAL)
        assert statements_read[-1] == (StatementKind.CASH_FLOW, _ANNUAL)


# --- text that came from the database -------------------------------------------------


@pytest.mark.asyncio
async def test_markup_and_an_escape_in_a_line_item_are_drawn_literally(
    fa_env, world
) -> None:
    listing = world.instruments["AAA"]
    table = _table(StatementKind.INCOME, _ANNUAL)
    odd = StatementRow("[red]Odd[/] \x1b[2Jline", (Decimal(1),) * 8)
    world.statement_tables[(listing.id, StatementKind.INCOME, _ANNUAL)] = (
        dataclasses.replace(table, rows=(*table.rows, odd))
    )
    app = _make_shell(fa_env)
    async with app.run_test(size=_FULL) as pilot:
        await _show(app, pilot, "AAA")

        rows = _screen_lines(app)
        assert any("[red]Odd[/] [2Jline" in row for row in rows)
        assert not any("\x1b" in row for row in rows)


# --- the 80x24 terminal --------------------------------------------------------------


@pytest.mark.asyncio
async def test_at_80_by_24_the_grid_never_scrolls_sideways_and_shows_four_periods(
    fa_env, world
) -> None:
    app = _make_shell(fa_env)
    async with app.run_test(size=_COMPACT) as pilot:
        view = await _show(app, pilot, "AAA")
        grid = _grid(view)

        assert grid.max_scroll_x == 0
        rows = _screen_lines(app)
        assert max(len(row) for row in rows) <= _COLUMNS
        shown = [
            period
            for period in _ANNUAL_PERIODS
            if any(period.isoformat() in row for row in rows)
        ]
        assert shown == list(_ANNUAL_PERIODS[:4])
        assert len(_cells(view)[0]) == 1 + 4
        assert any("Total Revenue" in row for row in rows)
        assert any("114.5B USD" in row for row in rows)


@pytest.mark.asyncio
async def test_at_80_by_24_the_header_says_four_of_eight_periods_are_shown(
    fa_env, world
) -> None:
    app = _make_shell(fa_env)
    async with app.run_test(size=_COMPACT) as pilot:
        await _show(app, pilot, "AAA")

        # The longer header wraps at a space, so the age lands whole on a second row.
        rows = _screen_lines(app)
        first = next(at for at, row in enumerate(rows) if "FA AAA" in row)
        assert rows[first].strip() == (
            "FA AAA  Income  annual  USD  latest 2026-09-27  showing 4 of 8 periods"
        )
        assert rows[first + 1].strip() == "fetched 4 h"


@pytest.mark.asyncio
async def test_a_quarterly_table_names_how_many_of_its_periods_fit(
    fa_env, world
) -> None:
    app = _make_shell(fa_env)
    async with app.run_test(size=_COMPACT) as pilot:
        view = await _show(app, pilot, "AAA")
        await _choose(app, pilot, "m")

        shown = len(_cells(view)[0]) - 1
        assert f"showing {shown} of 12 periods" in "\n".join(_screen_lines(app))


@pytest.mark.asyncio
async def test_at_188_by_48_the_header_adds_no_periods_note_when_all_are_shown(
    fa_env, world
) -> None:
    app = _make_shell(fa_env)
    async with app.run_test(size=_FULL) as pilot:
        await _show(app, pilot, "AAA")

        assert "showing" not in _screen_row(app, "FA AAA")


@pytest.mark.asyncio
async def test_the_valuation_header_adds_nothing_while_every_panel_fits(
    fa_env, world
) -> None:
    app = _make_shell(fa_env)
    async with app.run_test(size=_COMPACT) as pilot:
        view = await _show(app, pilot, "AAA")
        await _choose(app, pilot, "4")

        assert len(_cells(view)[0]) - 1 == len(_VALUATION_PERIODS)
        assert "showing" not in _screen_row(app, "FA AAA")


@pytest.mark.asyncio
async def test_resizing_the_panel_updates_the_periods_note(fa_env, world) -> None:
    app = _make_shell(fa_env)
    async with app.run_test(size=_COMPACT) as pilot:
        await _show(app, pilot, "AAA")
        assert "showing 4 of 8 periods" in _screen_row(app, "FA AAA")

        await pilot.resize_terminal(*_FULL)
        await pilot.pause()

        assert "showing" not in _screen_row(app, "FA AAA")


@pytest.mark.asyncio
async def test_at_80_by_24_the_valuation_and_a_quarterly_table_fit_too(
    fa_env, world
) -> None:
    app = _make_shell(fa_env)
    async with app.run_test(size=_COMPACT) as pilot:
        view = await _show(app, pilot, "AAA")
        for key in ("4", "1", "m", "2", "3"):
            await _choose(app, pilot, key)
            assert _grid(view).max_scroll_x == 0
            assert max(len(row) for row in _screen_lines(app)) <= _COLUMNS

        await _choose(app, pilot, "4")

        assert any("Current 2026-12-12" in row for row in _screen_lines(app))


@pytest.mark.asyncio
async def test_at_80_by_24_the_unlisted_rows_sit_under_a_heading_that_says_so(
    fa_env, world
) -> None:
    app = _make_shell(fa_env)
    async with app.run_test(size=_COMPACT) as pilot:
        view = await _show(app, pilot, "AAA")

        labels = [row[0] for row in _cells(view)]
        assert labels[-2:] == ["Other (unit not known)", "Zzz Unlisted Line"]
        assert len(_cells(view)[0]) == 1 + 4


@pytest.mark.asyncio
async def test_a_wider_terminal_shows_more_periods_than_a_narrow_one(
    fa_env, world
) -> None:
    app = _make_shell(fa_env)
    async with app.run_test(size=(120, 40)) as pilot:
        view = await _show(app, pilot, "AAA")

        assert 4 < len(_cells(view)[0]) - 1 <= 8


@pytest.mark.asyncio
async def test_the_arrow_keys_move_through_a_grid_taller_than_the_panel(
    fa_env, world
) -> None:
    app = _make_shell(fa_env)
    async with app.run_test(size=_COMPACT) as pilot:
        view = await _show(app, pilot, "AAA")
        grid = _grid(view)

        await pilot.press("down", "down")
        await pilot.pause()

        assert grid.cursor_row == 2
        await pilot.press("end")
        await pilot.pause()
        assert grid.cursor_row == grid.row_count - 1
        await pilot.press("home")
        await pilot.pause()
        assert grid.cursor_row == 0


# --- a second symbol ---------------------------------------------------------------


@pytest.mark.asyncio
async def test_a_second_symbol_replaces_the_first_and_starts_at_the_top(
    fa_env, world
) -> None:
    app = _make_shell(fa_env)
    async with app.run_test(size=_COMPACT) as pilot:
        view = await _show(app, pilot, "AAA")
        _grid(view).move_cursor(row=3)
        await pilot.pause()

        app.workspace.set_ticker("BBB")
        await _load(app, pilot)

        assert any("FA BBB" in row for row in _screen_lines(app))
        assert not any("FA AAA" in row for row in _screen_lines(app))
        assert _grid(view).cursor_row == 0


@pytest.mark.asyncio
async def test_a_reload_keeps_the_row_the_reader_was_on(fa_env, world) -> None:
    app = _make_shell(fa_env)
    async with app.run_test(size=_COMPACT) as pilot:
        view = await _show(app, pilot, "AAA")
        _grid(view).move_cursor(row=3)
        await pilot.pause()

        view.action_reload()
        await _load(app, pilot)

        assert _grid(view).cursor_row == 3


# --- what it reads -----------------------------------------------------------------


@pytest.mark.asyncio
async def test_a_statement_is_read_once_for_a_mode_and_again_only_on_reload(
    fa_env, world
) -> None:
    app = _make_shell(fa_env)
    async with app.run_test(size=_FULL) as pilot:
        view = await _show(app, pilot, "AAA")
        await _load(app, pilot)
        await _load(app, pilot)

        assert world.calls.count("statement_table") == 1
        assert world.calls.count("statement_summaries") == 1

        view.action_reload()
        await _load(app, pilot)

        assert world.calls.count("statement_table") == 2
