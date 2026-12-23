"""The MIX screen: an ETF's asset, sector, valuation and bond mix.

The shell runs under Textual's headless pilot with the in-memory readers of
``FakeEtfWorld``. A read starts as soon as a listing is linked, so the tests wait for
what they check. What each section says is decided by the pure model
(``test_mix_model.py``); here the question is that the sections reach the screen, that
an empty one takes no room and that the body scrolls on a small terminal.
"""

from __future__ import annotations

import datetime as dt

import pytest
from _etf_fakes import FakeEtfWorld, make_mix
from _workspace_helpers import open_view, scrolled_until, waited_until
from portopt_db.etf_views import MixView, WeightRow, WeightSection
from test_tui import _screen_lines
from test_tui_workspace import _make_shell, shell_env  # noqa: F401  (``mix_env``)
from textual.containers import VerticalScroll
from textual.pilot import Pilot

from fund.tui import views as tui_views
from fund.tui._views.mix import ExposureView
from fund.tui.app import ShellApp

_FULL = (188, 48)
_COMPACT = (80, 24)
_NOW = dt.datetime(2026, 12, 12, 12, 0, tzinfo=dt.timezone.utc)
_DAY = dt.date(2026, 12, 11)
_SCROLL = "#mix-scroll"
# Far more rows than a 24-row terminal holds, so the body has to scroll.
_MANY = tuple(WeightRow(f"sector_{number}", 0.05) for number in range(20))


@pytest.fixture(autouse=True)
def _pinned_clock(monkeypatch: pytest.MonkeyPatch) -> None:
    """Fix the time the age of the parts is measured against."""
    monkeypatch.setattr(ExposureView, "_now", lambda self: _NOW)


@pytest.fixture
def mix_env(request):
    """The shell's isolated SQLite and in-memory LangGraph handles."""
    return request.getfixturevalue("shell_env")


def _fund(
    world: FakeEtfWorld,
    symbol: str,
    mix: MixView | None,
    delisted_at: dt.date | None = None,
) -> None:
    listing = world.add_instrument(
        symbol, name=f"{symbol} Fund", delisted_at=delisted_at
    )
    world.kinds[listing.id] = "ETF"
    if mix is not None:
        world.mixes[listing.id] = mix


@pytest.fixture
def world(monkeypatch: pytest.MonkeyPatch) -> FakeEtfWorld:
    """Funds with a full, a long, a bondless, an all-zero and no mix, and a share."""
    world = FakeEtfWorld()
    world.install(monkeypatch)
    zeros = WeightSection((WeightRow("stock", 0.0),), _DAY)
    _fund(world, "AAA", make_mix())
    _fund(world, "LONG", make_mix(sectors=WeightSection(_MANY, _DAY)))
    _fund(world, "BONDLESS", make_mix(bonds=None, ratings=None))
    _fund(world, "ZERO", MixView(zeros, None, None, None, None))
    _fund(world, "EMPTY", None)
    world.add_instrument("BBB", name="Bravo Inc")
    return world


def _has(app: ShellApp, text: str) -> bool:
    return any(text in row for row in _screen_lines(app))


async def _drawn(pilot: Pilot, view: ExposureView, symbol: str) -> None:
    await waited_until(
        pilot, lambda: view.shown_symbol == symbol, f"MIX to draw {symbol}"
    )


async def _show(app: ShellApp, pilot: Pilot, symbol: str) -> ExposureView:
    """Open MIX, link ``symbol`` as the command bar does and wait for its read."""
    view = await open_view(app, "mix", pilot)
    assert isinstance(view, ExposureView)
    app.workspace.set_ticker(symbol)
    await _drawn(pilot, view, symbol)
    return view


def test_the_mix_key_builds_an_exposure_view() -> None:
    assert tui_views._VIEW_CLASSES["mix"] is ExposureView


@pytest.mark.asyncio
async def test_an_etf_mix_is_drawn(mix_env, world) -> None:
    app = _make_shell(mix_env)
    async with app.run_test(size=_FULL) as pilot:
        await _show(app, pilot, "AAA")

        for expected in (
            "MIX AAA  AAA Fund",
            "Assets as of 2026-12-11 age 1.5 d",
            "99.0%",
            "Technology",
            "█",
            "Price to earnings",
            "25.10",
            "6.10 years",
            "Bond ratings as of",
            "60.0%",
        ):
            assert _has(app, expected), expected


@pytest.mark.asyncio
async def test_a_share_says_it_is_not_an_etf(mix_env, world) -> None:
    app = _make_shell(mix_env)
    async with app.run_test(size=_COMPACT) as pilot:
        await _show(app, pilot, "BBB")

        assert _has(app, "BBB is not an ETF; MIX shows exposure data.")
        assert not _has(app, "MIX BBB")
        assert "mix" not in world.calls


@pytest.mark.asyncio
async def test_a_share_after_an_etf_keeps_the_mix(mix_env, world) -> None:
    app = _make_shell(mix_env)
    async with app.run_test(size=_COMPACT) as pilot:
        view = await _show(app, pilot, "AAA")

        app.workspace.set_ticker("BBB")
        await _drawn(pilot, view, "BBB")

        assert _has(app, "linked: BBB is not an ETF")
        assert _has(app, "MIX AAA  AAA Fund")
        assert _has(app, "Technology")


@pytest.mark.asyncio
async def test_a_kept_delisted_etf_still_says_it_is_delisted(mix_env, world) -> None:
    _fund(world, "OLD", make_mix(), delisted_at=dt.date(2026, 6, 30))
    app = _make_shell(mix_env)
    async with app.run_test(size=_COMPACT) as pilot:
        view = await _show(app, pilot, "OLD")
        assert _has(app, "OLD: delisted on 2026-06-30")

        app.workspace.set_ticker("BBB")
        await _drawn(pilot, view, "BBB")

        assert _has(app, "linked: BBB is not an ETF")
        assert _has(app, "OLD: delisted on 2026-06-30; showing what was last stored")


@pytest.mark.asyncio
async def test_a_delisted_share_is_not_said_to_show_stored_data(mix_env, world) -> None:
    world.add_instrument("GONE", name="Gone Inc", delisted_at=dt.date(2026, 6, 30))
    app = _make_shell(mix_env)
    async with app.run_test(size=_COMPACT) as pilot:
        await _show(app, pilot, "GONE")

        assert _has(app, "GONE is not an ETF; MIX shows exposure data.")
        assert not _has(app, "delisted")


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("symbol", "sentence"),
    [
        ("ZERO", "no exposure figures for ZERO"),
        ("EMPTY", "no exposure data stored for EMPTY"),
    ],
)
async def test_a_fund_with_nothing_to_show_says_so(
    mix_env, world, symbol: str, sentence: str
) -> None:
    app = _make_shell(mix_env)
    async with app.run_test(size=_COMPACT) as pilot:
        await _show(app, pilot, symbol)

        assert _has(app, sentence)
        assert not _has(app, f"MIX {symbol}")


@pytest.mark.asyncio
async def test_a_fund_without_bonds_shows_no_bond_section(mix_env, world) -> None:
    app = _make_shell(mix_env)
    async with app.run_test(size=_FULL) as pilot:
        await _show(app, pilot, "BONDLESS")

        assert _has(app, "Valuation as of")
        assert not _has(app, "Bonds as of")
        assert not _has(app, "Bond ratings")


@pytest.mark.asyncio
async def test_the_body_scrolls_at_80_by_24(mix_env, world) -> None:
    app = _make_shell(mix_env)
    async with app.run_test(size=_COMPACT) as pilot:
        view = await _show(app, pilot, "LONG")
        scroll = view.query_one(_SCROLL, VerticalScroll)
        assert not _has(app, "Bond ratings")

        await pilot.press("end")
        await scrolled_until(
            pilot, scroll, lambda: 0 < scroll.scroll_y == scroll.max_scroll_y
        )

        assert _has(app, "Bond ratings")
        assert _has(app, "MIX LONG")
