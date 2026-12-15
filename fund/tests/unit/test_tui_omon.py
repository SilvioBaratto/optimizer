"""The OMON screen: a listing's stored options snapshot drawn as a strike ladder.

The shell runs under Textual's headless pilot with the in-memory readers of
``FakeStoredWorld``, and a poll tick is driven by hand so a test decides when a read
starts and when its answer is painted. What each figure is spelled as is decided by the
pure model (``test_omon_model.py``); here the question is that the right lines reach the
screen, at 80x24 as well as at the full size, that the first paint reads one thing and
every other expiry one read, that the ladder stays while the next expiry loads, and that
an answer for an expiry the user has left is dropped.
"""

from __future__ import annotations

import datetime as dt
import threading
from decimal import Decimal

import pytest
from _stored_fakes import (
    NEAR_EXPIRY,
    OPTIONS_AS_OF,
    FakeStoredWorld,
    make_option_contract,
    make_options,
    make_options_expiry,
)
from _workspace_helpers import open_view, scrolled_until
from portopt_db.stored_views import (
    OPTIONS_EXPIRY_LIMIT,
    ExpiryCount,
    OptionContract,
    OptionsExpiryView,
)
from test_tui import _screen_lines
from test_tui_workspace import _make_shell, shell_env  # noqa: F401  (``omon_env``)
from textual.containers import VerticalScroll
from textual.pilot import Pilot
from textual.widgets import Button

from fund import observe
from fund.tui import views as tui_views
from fund.tui._views.instrument_text import delisted_banner, no_data
from fund.tui._views.omon import OmonView
from fund.tui._views.omon_model import (
    EXPIRY_CHIPS,
    SIDE_HEADINGS,
    ladder,
    options_header,
)
from fund.tui._views.stored_text import LINE_WIDTH, layout_width
from fund.tui.app import ShellApp

_FULL = (188, 48)
_COMPACT = (80, 24)
_COLUMNS = 80
_DELISTED_ON = dt.date(2026, 6, 30)
_NOW = dt.datetime(2026, 12, 12, 11, 0, tzinfo=dt.timezone.utc)
_ELEVEN_DAYS_OLD = OPTIONS_AS_OF - dt.timedelta(days=10)
_EXPIRY_COUNT = 24
_SHORT_LIST = 3
_STORED_CONTRACTS = 3026
_MANY_STRIKES = 60
_STRIKE_STEP = 5
_PREVIOUS = "#omon-previous"
_NEXT = "#omon-next"
_STATUS = "#omon-status"
_NOTE = "#instrument-detail-note"
_THE_EXPIRY_SENTENCE = "could not read the contracts of this expiry; press Reload (r)"
_HIGH_IV = Decimal("13.875")


@pytest.fixture(autouse=True)
def _pinned_clock(monkeypatch: pytest.MonkeyPatch) -> None:
    """Fix the time the age of the snapshot is measured against."""
    monkeypatch.setattr(OmonView, "_now", lambda self: _NOW)


@pytest.fixture
def omon_env(request):
    """The shell's isolated SQLite and in-memory LangGraph handles."""
    return request.getfixturevalue("shell_env")


def _expiry_day(index: int) -> dt.date:
    return NEAR_EXPIRY + dt.timedelta(days=7 * index)


def _base_strike(index: int) -> int:
    """The lowest strike of expiry ``index``: 100, 200, so each expiry reads apart."""
    return (index + 1) * 100


def _contracts(index: int) -> tuple[OptionContract, ...]:
    base = _base_strike(index)
    return tuple(
        make_option_contract(
            strike=Decimal(strike),
            option_type=side,
            contract_symbol=f"{side}{strike}",
        )
        for strike in (base, base + _STRIKE_STEP)
        for side in ("call", "put")
    )


def _expiry_view(index: int, **overrides) -> OptionsExpiryView:
    fields = {"expiry": _expiry_day(index), "contracts": _contracts(index)}
    return make_options_expiry(**{**fields, **overrides})


def _add_options(
    world: FakeStoredWorld,
    symbol: str,
    count: int = _EXPIRY_COUNT,
    as_of: dt.date = OPTIONS_AS_OF,
    **overrides,
) -> None:
    """Store ``count`` expiries for ``symbol``; the first rides with the snapshot."""
    listing = world.instruments[symbol]
    counts = tuple(ExpiryCount(_expiry_day(index), 4) for index in range(count))
    world.options[listing.id] = make_options(
        as_of=as_of,
        expiries=counts,
        first=_expiry_view(0, as_of=as_of),
        **overrides,
    )
    for index in range(count):
        world.option_expiries[(listing.id, as_of, _expiry_day(index))] = _expiry_view(
            index, as_of=as_of
        )


@pytest.fixture
def world(monkeypatch: pytest.MonkeyPatch) -> FakeStoredWorld:
    """Stocks with 24, 3 and 1 expiries, a pence listing and the odd cases."""
    world = FakeStoredWorld()
    world.install(monkeypatch)
    for symbol in ("AAA", "BBB"):
        world.add_instrument(symbol, name=f"{symbol} Inc")
    _add_options(world, "AAA")
    _add_options(world, "BBB", count=_SHORT_LIST)
    world.add_instrument("ONE", name="One Inc")
    _add_options(world, "ONE", count=1)
    world.add_instrument("VOD.L", name="Vodafone", currency="GBp")
    _add_options(world, "VOD.L", count=_SHORT_LIST)
    world.add_instrument("OLDSNAP", name="Old Snapshot Inc")
    _add_options(world, "OLDSNAP", count=_SHORT_LIST, as_of=_ELEVEN_DAYS_OLD)
    world.add_instrument("EMPTY", name="Empty Inc")
    world.add_instrument("OLD", name="Old Inc", delisted_at=_DELISTED_ON)
    _add_options(world, "OLD", count=_SHORT_LIST)
    return world


def _replace_first(world: FakeStoredWorld, symbol: str, contracts) -> None:
    """Give ``symbol`` a first expiry made of ``contracts``."""
    listing = world.instruments[symbol]
    first = _expiry_view(0, contracts=tuple(contracts))
    world.options[listing.id] = make_options(
        expiries=(ExpiryCount(NEAR_EXPIRY, len(first.contracts)),), first=first
    )


async def _load(app: ShellApp, pilot: Pilot) -> None:
    """Run one poll tick and wait for its off-loop read and the paint that follows."""
    app._poll()
    await app.workers.wait_for_complete()
    await pilot.pause()


async def _show(app: ShellApp, pilot: Pilot, symbol: str) -> OmonView:
    """Open OMON, link ``symbol`` as the command bar does and draw its read."""
    view = await open_view(app, "omon", pilot)
    assert isinstance(view, OmonView)
    app.workspace.set_ticker(symbol)
    await pilot.pause()
    await _load(app, pilot)
    return view


async def _step(app: ShellApp, pilot: Pilot, key: str) -> None:
    """Press a key and drive the detail read it asks for."""
    await pilot.press(key)
    await pilot.pause()
    await _load(app, pilot)
    await _load(app, pilot)


def _has(app: ShellApp, text: str) -> bool:
    return any(text in row for row in _screen_lines(app))


def _row_with(app: ShellApp, text: str) -> str:
    return next(row for row in _screen_lines(app) if text in row)


def _band(app: ShellApp) -> list[str]:
    """The words of the ladder's side-label line, the one that starts with ``calls``."""
    return next(
        row.split() for row in _screen_lines(app) if row.split()[:1] == ["calls"]
    )


def _gate_expiry(monkeypatch: pytest.MonkeyPatch, index: int):
    """Make the read of one expiry wait until the test lets it go."""
    started, gate = threading.Event(), threading.Event()
    real = observe.options_expiry
    target = _expiry_day(index)

    def gated(session, symbol, as_of, expiry):
        if expiry == target:
            started.set()
            assert gate.wait(timeout=10)
        return real(session, symbol, as_of, expiry)

    monkeypatch.setattr(observe, "options_expiry", gated)
    return started, gate


async def _until(pilot: Pilot, reached) -> None:
    for _ in range(100):
        if reached():
            return
        await pilot.pause(0.05)
    pytest.fail("the condition was not reached")


# --- the registry ----------------------------------------------------------------


def test_the_omon_key_builds_an_omon_view() -> None:
    assert tui_views._VIEW_CLASSES["omon"] is OmonView


# --- the first paint -----------------------------------------------------------------


@pytest.mark.asyncio
async def test_the_first_paint_shows_the_header_the_chips_and_the_nearest_ladder(
    omon_env, world
) -> None:
    app = _make_shell(omon_env)
    async with app.run_test(size=_FULL) as pilot:
        view = await _show(app, pilot, "AAA")

        header = options_header("AAA", "AAA Inc", OPTIONS_AS_OF, _NOW)
        assert header == "OMON AAA  AAA Inc  snapshot 2026-12-11  age 1.5 d"
        assert _has(app, header)
        assert _band(app) == ["calls", "USD", "puts"]
        assert _has(app, "● 1 2026-12-18")
        assert _has(app, "  2 2026-12-25")
        assert _has(app, "expiry 2026-12-18 (1 of 24)  +16 more")
        assert _has(app, "100.00")
        assert _has(app, "105.00")
        assert not _has(app, "200.00")
        assert view.query_one("#omon-main").display


@pytest.mark.asyncio
async def test_the_first_paint_reads_the_snapshot_and_no_expiry(
    omon_env, world
) -> None:
    app = _make_shell(omon_env)
    async with app.run_test(size=_FULL) as pilot:
        await _show(app, pilot, "AAA")
        await _load(app, pilot)
        await _load(app, pilot)

        assert world.calls.count("options") == 1
        assert "expiry" not in world.calls


@pytest.mark.asyncio
async def test_the_ladder_pairs_calls_and_puts_and_the_summary_adds_them(
    omon_env, world
) -> None:
    app = _make_shell(omon_env)
    async with app.run_test(size=_FULL) as pilot:
        await _show(app, pilot, "AAA")

        assert _has(app, "expiry 2026-12-18  4 contracts")
        assert _has(app, "put/call")
        row = _row_with(app, "105.00").split()
        strike_at = row.index("105.00")
        assert row[:2] == ["2.50", "2.60"]
        assert row[strike_at + 1 : strike_at + 3] == ["2.50", "2.60"]
        assert row.count("4,500") == 2


@pytest.mark.asyncio
async def test_a_missing_bid_and_volume_print_a_dash_on_screen(omon_env, world) -> None:
    world.add_instrument("NULLS", name="Nulls Inc")
    _replace_first(
        world,
        "NULLS",
        (make_option_contract(bid=None, volume=None, strike=Decimal("100")),),
    )
    app = _make_shell(omon_env)
    async with app.run_test(size=_FULL) as pilot:
        await _show(app, pilot, "NULLS")

        assert _row_with(app, "100.00").split()[:4] == ["-", "2.60", "-", "4,500"]


@pytest.mark.asyncio
async def test_a_strike_with_one_side_only_leaves_the_other_side_blank(
    omon_env, world
) -> None:
    world.add_instrument("HALF", name="Half Inc")
    _replace_first(
        world,
        "HALF",
        (
            make_option_contract(strike=Decimal("100"), option_type="call"),
            make_option_contract(strike=Decimal("100"), option_type="put"),
            make_option_contract(strike=Decimal("105"), option_type="call"),
            make_option_contract(strike=Decimal("110"), option_type="put"),
        ),
    )
    app = _make_shell(omon_env)
    async with app.run_test(size=_FULL) as pilot:
        await _show(app, pilot, "HALF")

        assert _row_with(app, "105.00").rstrip().endswith("105.00")
        assert _row_with(app, "110.00").strip().startswith("110.00")


@pytest.mark.asyncio
async def test_a_put_to_call_ratio_over_no_call_volume_prints_a_dash(
    omon_env, world
) -> None:
    world.add_instrument("QUIET", name="Quiet Inc")
    _replace_first(
        world,
        "QUIET",
        (
            make_option_contract(option_type="call", volume=0),
            make_option_contract(option_type="put", volume=5),
        ),
    )
    app = _make_shell(omon_env)
    async with app.run_test(size=_FULL) as pilot:
        await _show(app, pilot, "QUIET")

        assert _row_with(app, "volume").split() == ["volume", "0", "5", "-"]
        assert _row_with(app, "open interest").split()[-1] == "1.00"


@pytest.mark.asyncio
async def test_a_high_implied_volatility_prints_as_a_percent_of_the_fraction(
    omon_env, world
) -> None:
    world.add_instrument("VOL", name="Vol Inc")
    _replace_first(
        world,
        "VOL",
        (make_option_contract(strike=Decimal("100"), implied_volatility=_HIGH_IV),),
    )
    app = _make_shell(omon_env)
    async with app.run_test(size=_FULL) as pilot:
        await _show(app, pilot, "VOL")

        assert "1387.5%" in _row_with(app, "100.00").split()


@pytest.mark.asyncio
async def test_a_capped_expiry_says_how_many_contracts_it_holds_of_those_stored(
    omon_env, world
) -> None:
    world.add_instrument("BIG", name="Big Inc")
    listing = world.instruments["BIG"]
    contracts = tuple(
        make_option_contract(
            strike=Decimal(strike), option_type="call", contract_symbol=f"C{strike}"
        )
        for strike in range(1, OPTIONS_EXPIRY_LIMIT + 1)
    )
    world.options[listing.id] = make_options(
        expiries=(ExpiryCount(NEAR_EXPIRY, _STORED_CONTRACTS),),
        first=_expiry_view(0, contracts=contracts),
    )
    app = _make_shell(omon_env)
    async with app.run_test(size=_FULL) as pilot:
        await _show(app, pilot, "BIG")

        assert _has(app, "1,000 of 3,026 contracts")


# --- moving through the expiries -----------------------------------------------------


@pytest.mark.asyncio
async def test_n_reads_the_next_expiry_and_swaps_the_ladder(omon_env, world) -> None:
    app = _make_shell(omon_env)
    async with app.run_test(size=_FULL) as pilot:
        await _show(app, pilot, "AAA")

        await _step(app, pilot, "n")

        assert world.calls.count("expiry") == 1
        assert _has(app, "expiry 2026-12-25 (2 of 24)  +16 more")
        assert _has(app, "● 2 2026-12-25")
        assert _has(app, "200.00")
        assert not _has(app, "100.00")
        assert _has(app, "expiry 2026-12-25  4 contracts")
        assert not _has(app, "showing")


@pytest.mark.asyncio
async def test_moving_through_the_expiries_reads_one_expiry_for_each_step(
    omon_env, world
) -> None:
    app = _make_shell(omon_env)
    async with app.run_test(size=_FULL) as pilot:
        await _show(app, pilot, "AAA")

        for _ in range(5):
            await _step(app, pilot, "n")

        assert world.calls.count("expiry") == 5
        assert world.calls.count("options") == 1
        assert _has(app, "600.00")
        assert _has(app, "(6 of 24)")


@pytest.mark.asyncio
async def test_the_last_and_first_expiry_stop_the_pager_keys(omon_env, world) -> None:
    app = _make_shell(omon_env)
    async with app.run_test(size=_FULL) as pilot:
        await _show(app, pilot, "BBB")

        await _step(app, pilot, "p")
        assert world.calls.count("expiry") == 0

        for _ in range(_SHORT_LIST + 2):
            await _step(app, pilot, "n")

        assert world.calls.count("expiry") == _SHORT_LIST - 1
        assert _has(app, "(3 of 3)")
        assert _has(app, "300.00")


@pytest.mark.asyncio
async def test_p_goes_back_and_reads_the_expiry_it_left(omon_env, world) -> None:
    app = _make_shell(omon_env)
    async with app.run_test(size=_FULL) as pilot:
        await _show(app, pilot, "AAA")
        await _step(app, pilot, "n")

        await _step(app, pilot, "p")

        assert _has(app, "100.00")
        assert not _has(app, "200.00")
        assert _has(app, "(1 of 24)")
        assert world.calls.count("expiry") == 2

        await _step(app, pilot, "n")

        assert _has(app, "200.00")
        assert world.calls.count("expiry") == 3


@pytest.mark.asyncio
async def test_the_ladder_stays_on_screen_while_the_next_expiry_loads(
    omon_env, world, monkeypatch
) -> None:
    started, gate = _gate_expiry(monkeypatch, 1)
    app = _make_shell(omon_env)
    async with app.run_test(size=_FULL) as pilot:
        await _show(app, pilot, "AAA")
        await pilot.press("n")
        await _until(pilot, started.is_set)

        assert _has(app, "100.00")
        assert _has(app, "expiry 2026-12-25 (2 of 24)  showing 2026-12-18  +16 more")
        assert _has(app, "expiry 2026-12-18  4 contracts")
        assert not _has(app, "200.00")

        gate.set()
        await app.workers.wait_for_complete()
        await pilot.pause()

        assert _has(app, "200.00")
        assert not _has(app, "showing")


@pytest.mark.asyncio
async def test_an_answer_for_an_expiry_left_behind_is_dropped(
    omon_env, world, monkeypatch
) -> None:
    started, gate = _gate_expiry(monkeypatch, 1)
    app = _make_shell(omon_env)
    async with app.run_test(size=_FULL) as pilot:
        await _show(app, pilot, "AAA")
        await pilot.press("n")
        await _until(pilot, started.is_set)

        await pilot.press("n")
        await pilot.pause()
        gate.set()
        await app.workers.wait_for_complete()
        await pilot.pause()
        await _load(app, pilot)
        await _load(app, pilot)

        assert not _has(app, "200.00")
        assert _has(app, "300.00")
        assert _has(app, "(3 of 24)")
        assert world.calls.count("expiry") == 2


@pytest.mark.asyncio
async def test_going_back_to_the_drawn_expiry_while_another_loads_drops_the_answer(
    omon_env, world, monkeypatch
) -> None:
    started, gate = _gate_expiry(monkeypatch, 1)
    app = _make_shell(omon_env)
    async with app.run_test(size=_FULL) as pilot:
        await _show(app, pilot, "AAA")
        await pilot.press("n")
        await _until(pilot, started.is_set)

        await pilot.press("p")
        await pilot.pause()
        gate.set()
        await app.workers.wait_for_complete()
        await pilot.pause()
        await _load(app, pilot)

        assert _has(app, "100.00")
        assert not _has(app, "200.00")
        assert _has(app, "(1 of 24)")
        assert not _has(app, "showing")
        assert world.calls.count("expiry") == 1


@pytest.mark.asyncio
async def test_a_chip_key_and_a_click_on_a_chip_pick_that_expiry(
    omon_env, world
) -> None:
    app = _make_shell(omon_env)
    async with app.run_test(size=_FULL) as pilot:
        await _show(app, pilot, "AAA")

        await _step(app, pilot, "3")
        assert _has(app, "300.00")
        assert _has(app, "● 3 2027-01-01")

        await pilot.click("#omon-chip-5")
        await pilot.pause()
        await _load(app, pilot)
        await _load(app, pilot)

        assert _has(app, "600.00")
        assert _has(app, "(6 of 24)")


@pytest.mark.asyncio
async def test_a_chip_key_for_an_expiry_the_listing_does_not_have_does_nothing(
    omon_env, world
) -> None:
    app = _make_shell(omon_env)
    async with app.run_test(size=_FULL) as pilot:
        await _show(app, pilot, "BBB")

        await _step(app, pilot, "8")

        assert world.calls.count("expiry") == 0
        assert _has(app, "(1 of 3)")


@pytest.mark.asyncio
async def test_the_previous_and_next_buttons_move_through_the_expiries(
    omon_env, world
) -> None:
    app = _make_shell(omon_env)
    async with app.run_test(size=_FULL) as pilot:
        view = await _show(app, pilot, "BBB")
        assert view.query_one(_PREVIOUS, Button).disabled

        await pilot.click(_NEXT)
        await pilot.pause()
        await _load(app, pilot)
        await _load(app, pilot)

        assert _has(app, "200.00")
        assert not view.query_one(_PREVIOUS, Button).disabled
        assert not view.query_one(_NEXT, Button).disabled


@pytest.mark.asyncio
async def test_a_failed_expiry_read_keeps_the_ladder_and_says_so_without_the_cause(
    omon_env, world
) -> None:
    world.errors["expiry"] = RuntimeError("connect to db.internal:5432 refused")
    app = _make_shell(omon_env)
    async with app.run_test(size=_FULL) as pilot:
        view = await _show(app, pilot, "AAA")

        await _step(app, pilot, "n")

        assert view.detail_note_text == _THE_EXPIRY_SENTENCE
        assert _has(app, _THE_EXPIRY_SENTENCE)
        assert not _has(app, "5432")
        assert _has(app, "OMON AAA")
        assert _has(app, "100.00")
        assert not _has(app, "200.00")
        assert _has(app, "(2 of 24)  showing 2026-12-18")

        del world.errors["expiry"]
        view.action_reload()
        await _load(app, pilot)

        assert view.detail_note_text == ""
        assert not _has(app, _THE_EXPIRY_SENTENCE)
        assert _has(app, "(1 of 24)")


@pytest.mark.asyncio
async def test_an_expiry_the_database_no_longer_holds_says_it_has_no_contracts(
    omon_env, world
) -> None:
    listing = world.instruments["AAA"]
    del world.option_expiries[(listing.id, OPTIONS_AS_OF, _expiry_day(1))]
    app = _make_shell(omon_env)
    async with app.run_test(size=_FULL) as pilot:
        await _show(app, pilot, "AAA")

        await _step(app, pilot, "n")

        assert _has(app, "no contracts stored for this expiry")
        assert _has(app, "(2 of 24)")
        assert not _has(app, "100.00")


@pytest.mark.asyncio
async def test_a_new_symbol_and_a_reload_return_to_the_nearest_expiry(
    omon_env, world
) -> None:
    app = _make_shell(omon_env)
    async with app.run_test(size=_FULL) as pilot:
        view = await _show(app, pilot, "AAA")
        await _step(app, pilot, "n")
        await _step(app, pilot, "n")
        assert _has(app, "(3 of 24)")

        view.action_reload()
        await _load(app, pilot)

        assert _has(app, "(1 of 24)")
        assert _has(app, "100.00")

        await _step(app, pilot, "n")
        app.workspace.set_ticker("BBB")
        await pilot.pause()
        await _load(app, pilot)

        assert _has(app, "OMON BBB")
        assert _has(app, "(1 of 3)")
        assert not _has(app, "OMON AAA")


@pytest.mark.asyncio
async def test_a_snapshot_with_a_single_expiry_has_one_chip_and_no_pager_to_use(
    omon_env, world
) -> None:
    app = _make_shell(omon_env)
    async with app.run_test(size=_FULL) as pilot:
        view = await _show(app, pilot, "ONE")

        assert _has(app, "● 1 2026-12-18")
        assert not _has(app, "2 2026-12-25")
        assert _has(app, "expiry 2026-12-18 (1 of 1)")
        assert not _has(app, "more")
        assert view.query_one(_PREVIOUS, Button).disabled
        assert view.query_one(_NEXT, Button).disabled

        await _step(app, pilot, "n")

        assert world.calls.count("expiry") == 0
        assert _has(app, "100.00")


@pytest.mark.asyncio
async def test_the_first_eight_expiries_get_a_chip_and_the_rest_are_counted(
    omon_env, world
) -> None:
    app = _make_shell(omon_env)
    async with app.run_test(size=_FULL) as pilot:
        view = await _show(app, pilot, "AAA")

        shown = [
            button for button in view.query("#omon-chips Button") if button.display
        ]
        assert len(shown) == EXPIRY_CHIPS
        assert _has(app, "8 2027-02-05")
        assert not _has(app, "9 2027-02-12")
        assert _has(app, "+16 more")


# --- a listing that has little or nothing stored ------------------------------------


@pytest.mark.asyncio
async def test_a_listing_with_no_options_says_none_are_stored(omon_env, world) -> None:
    app = _make_shell(omon_env)
    async with app.run_test(size=_FULL) as pilot:
        view = await _show(app, pilot, "EMPTY")

        assert _has(app, no_data("options", "EMPTY"))
        assert _has(app, "EMPTY: no options stored")
        assert not _has(app, "OMON EMPTY")
        assert not view.query_one("#omon-main").display
        assert "expiry" not in world.calls


@pytest.mark.asyncio
async def test_a_delisted_listing_shows_the_banner_above_the_options_it_has(
    omon_env, world
) -> None:
    app = _make_shell(omon_env)
    async with app.run_test(size=_FULL) as pilot:
        view = await _show(app, pilot, "OLD")

        banner = delisted_banner("OLD", _DELISTED_ON)
        assert view.banner_text == banner
        rows = _screen_lines(app)
        banner_at = next(at for at, row in enumerate(rows) if banner in row)
        header_at = next(at for at, row in enumerate(rows) if "OMON OLD" in row)
        assert banner_at < header_at
        assert any("100.00" in row for row in rows)


@pytest.mark.asyncio
async def test_a_delisted_listing_without_options_shows_banner_and_sentence(
    omon_env, world
) -> None:
    world.add_instrument("GONE", name="Gone Inc", delisted_at=_DELISTED_ON)
    app = _make_shell(omon_env)
    async with app.run_test(size=_FULL) as pilot:
        view = await _show(app, pilot, "GONE")

        assert view.banner_text == delisted_banner("GONE", _DELISTED_ON)
        assert _has(app, "GONE: no options stored")


@pytest.mark.asyncio
async def test_a_failed_read_says_so_without_the_cause_and_reload_recovers(
    omon_env, world
) -> None:
    world.errors["options"] = RuntimeError("connect to db.internal:5432 refused")
    app = _make_shell(omon_env)
    async with app.run_test(size=_FULL) as pilot:
        view = await _show(app, pilot, "AAA")

        assert _has(app, "could not read AAA")
        assert not _has(app, "5432")
        assert not _has(app, "OMON AAA")

        del world.errors["options"]
        view.action_reload()
        await _load(app, pilot)

        assert _has(app, "OMON AAA")
        assert not _has(app, "could not read")


# --- the age of the snapshot and the unit of the prices ------------------------------


@pytest.mark.asyncio
async def test_a_snapshot_eleven_days_old_shows_the_stale_flag(omon_env, world) -> None:
    app = _make_shell(omon_env)
    async with app.run_test(size=_FULL) as pilot:
        await _show(app, pilot, "OLDSNAP")

        assert _has(
            app, "OLDSNAP  Old Snapshot Inc  snapshot 2026-12-01  stale, age 11.5"
        )


@pytest.mark.asyncio
async def test_a_snapshot_from_this_week_shows_no_stale_flag(omon_env, world) -> None:
    app = _make_shell(omon_env)
    async with app.run_test(size=_FULL) as pilot:
        await _show(app, pilot, "AAA")

        assert _has(app, "snapshot 2026-12-11  age 1.5 d")
        assert not _has(app, "stale")


@pytest.mark.asyncio
async def test_a_listing_quoted_in_pence_says_pence_over_the_strike_column(
    omon_env, world
) -> None:
    app = _make_shell(omon_env)
    async with app.run_test(size=_FULL) as pilot:
        await _show(app, pilot, "VOD.L")

        assert _has(app, "OMON VOD.L  Vodafone  snapshot")
        assert _band(app) == ["calls", "pence", "puts"]
        assert not _has(app, "GBp")


@pytest.mark.asyncio
async def test_a_listing_with_no_stored_currency_says_so_over_the_strike_column(
    omon_env, world
) -> None:
    world.add_instrument("NOCUR", name="No Currency Inc", currency=None)
    _add_options(world, "NOCUR", count=_SHORT_LIST)
    app = _make_shell(omon_env)
    async with app.run_test(size=_COMPACT) as pilot:
        await _show(app, pilot, "NOCUR")

        assert _band(app) == ["calls", "no", "currency", "puts"]
        assert max(len(row) for row in _screen_lines(app)) <= _COLUMNS


@pytest.mark.asyncio
async def test_markup_in_a_name_and_a_currency_is_drawn_literally(
    omon_env, world
) -> None:
    world.add_instrument("EVIL", name="[red]Evil[/] [link=x]y", currency="[/b]")
    _add_options(world, "EVIL", count=_SHORT_LIST)
    app = _make_shell(omon_env)
    async with app.run_test(size=_FULL) as pilot:
        await _show(app, pilot, "EVIL")

        assert _has(app, "OMON EVIL  [red]Evil[/] [link=x]y")
        assert _band(app) == ["calls", "[/b]", "puts"]
        assert _has(app, "● 1 2026-12-18")


# --- the 80x24 terminal --------------------------------------------------------------


@pytest.mark.asyncio
async def test_at_80_by_24_every_line_fits_and_the_first_columns_are_not_clipped(
    omon_env, world
) -> None:
    app = _make_shell(omon_env)
    async with app.run_test(size=_COMPACT) as pilot:
        view = await _show(app, pilot, "AAA")

        assert layout_width(view.size.width) == LINE_WIDTH
        rows = _screen_lines(app)
        assert max(len(row) for row in rows) <= _COLUMNS
        shown = ladder(_contracts(0), LINE_WIDTH).columns
        headings = [row.split() for row in rows if "strike" in row]
        assert headings == [[*shown, "strike", *shown]]
        assert 2 <= len(shown) < len(SIDE_HEADINGS)
        assert _row_with(app, "105.00").split()[:2] == ["2.50", "2.60"]
        assert _has(app, "OMON AAA  AAA Inc  snapshot 2026-12-11  age 1.5 d")


@pytest.mark.asyncio
async def test_at_80_by_24_the_chips_the_pager_and_the_key_hints_are_on_screen(
    omon_env, world
) -> None:
    app = _make_shell(omon_env)
    async with app.run_test(size=_COMPACT) as pilot:
        await _show(app, pilot, "AAA")

        for position in range(EXPIRY_CHIPS):
            day = _expiry_day(position).isoformat()
            assert _has(app, f"{position + 1} {day}")
        assert _has(app, "Previous")
        assert _has(app, "Next")
        assert _has(app, "expiry 2026-12-18 (1 of 24)  +16 more")
        assert _has(app, "put/call")


@pytest.mark.asyncio
async def test_at_80_by_24_a_long_ladder_scrolls_under_a_pinned_heading(
    omon_env, world
) -> None:
    world.add_instrument("LONG", name="Long Inc")
    strikes = range(100, 100 + _MANY_STRIKES * _STRIKE_STEP, _STRIKE_STEP)
    _replace_first(
        world,
        "LONG",
        tuple(
            make_option_contract(strike=Decimal(strike), contract_symbol=f"C{strike}")
            for strike in strikes
        ),
    )
    last = f"{strikes[-1]}.00"
    app = _make_shell(omon_env)
    async with app.run_test(size=_COMPACT) as pilot:
        view = await _show(app, pilot, "LONG")
        assert not _has(app, last)

        scroll = view.query_one(f"#{OmonView.BODY_SCROLL_ID}", VerticalScroll)
        view.action_scroll_body("scroll_end")
        await scrolled_until(
            pilot, scroll, lambda: scroll.scroll_y == scroll.max_scroll_y
        )

        assert _has(app, last)
        assert _has(app, "strike")
        assert _has(app, "OMON LONG")


@pytest.mark.asyncio
async def test_at_188_by_48_the_full_set_of_columns_and_one_row_of_chips_show(
    omon_env, world
) -> None:
    app = _make_shell(omon_env)
    async with app.run_test(size=_FULL) as pilot:
        view = await _show(app, pilot, "AAA")

        assert layout_width(view.size.width) > LINE_WIDTH
        headings = [row.split() for row in _screen_lines(app) if "strike" in row]
        assert headings == [[*SIDE_HEADINGS, "strike", *SIDE_HEADINGS]]
        chip_row = _row_with(app, "● 1 2026-12-18")
        assert "8 2027-02-05" in chip_row
        assert _has(app, "calls")
        assert _has(app, "puts")


@pytest.mark.asyncio
async def test_a_wider_panel_lays_the_ladder_out_again_with_more_columns(
    omon_env, world
) -> None:
    app = _make_shell(omon_env)
    async with app.run_test(size=_COMPACT) as pilot:
        await _show(app, pilot, "AAA")
        narrow = _row_with(app, "strike").split()

        await pilot.resize_terminal(*_FULL)
        await pilot.pause()
        await pilot.pause()

        wide = _row_with(app, "strike").split()
        assert len(wide) > len(narrow)


# --- reads and a hidden panel ---------------------------------------------------------


@pytest.mark.asyncio
async def test_the_snapshot_is_read_once_for_a_symbol_and_again_only_on_reload(
    omon_env, world
) -> None:
    app = _make_shell(omon_env)
    async with app.run_test(size=_FULL) as pilot:
        view = await _show(app, pilot, "AAA")
        await _load(app, pilot)
        await _load(app, pilot)

        assert world.calls.count("options") == 1

        view.action_reload()
        await _load(app, pilot)

        assert world.calls.count("options") == 2


@pytest.mark.asyncio
async def test_a_hidden_panel_reads_nothing_and_reads_once_when_shown(
    omon_env, world
) -> None:
    app = _make_shell(omon_env)
    async with app.run_test(size=_FULL) as pilot:
        view = await open_view(app, "omon", pilot)
        app.workspace.show("posture")
        await pilot.pause()
        assert not view.display

        app.workspace.set_ticker("AAA")
        await _load(app, pilot)
        assert "options" not in world.calls

        app.workspace.show("omon")
        await pilot.pause()
        await _load(app, pilot)
        await _load(app, pilot)

        assert world.calls.count("options") == 1
        assert "expiry" not in world.calls
        assert _has(app, "OMON AAA")


@pytest.mark.asyncio
async def test_an_expiry_is_read_by_the_snapshot_date_and_its_own_date(
    omon_env, world, monkeypatch
) -> None:
    seen: list[tuple[dt.date, dt.date]] = []
    real = observe.options_expiry

    def recording(session, symbol, as_of, expiry):
        seen.append((as_of, expiry))
        return real(session, symbol, as_of, expiry)

    monkeypatch.setattr(observe, "options_expiry", recording)
    app = _make_shell(omon_env)
    async with app.run_test(size=_FULL) as pilot:
        await _show(app, pilot, "VOD.L")

        await _step(app, pilot, "n")

        assert seen == [(OPTIONS_AS_OF, _expiry_day(1))]
