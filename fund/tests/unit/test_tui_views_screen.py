"""VIEWS: typed views and what they do to each name's return and risk.

The shell runs under Textual's headless pilot over an SQLite database holding built
price histories and an in-memory LangGraph store holding the lists, so the screen and
its form are driven through the real reads and the real computation. Both run on worker
threads, so the tests wait for what they check.
"""

from __future__ import annotations

import threading
from typing import Any

import pytest
from _corr_helpers import BANKS, SECTORS, _series, seeded
from _list_helpers import (
    COMPACT,
    FULL,
    PID,
    chips,
    hold,
    message,
    shell,
    shows,
)
from _workspace_helpers import open_view, waited_until
from portopt_db.models.market_data.yfinance_data import TickerProfile
from test_observe_analysis import _listing
from test_tui_workspace import shell_env  # noqa: F401  (``views_env``)
from textual.binding import Binding
from textual.pilot import Pilot
from textual.widgets import Checkbox, Input, Select, Static

from fund import lab_views_book
from fund.lab_types import InstrumentList, Relation, Subject, View, ViewKind
from fund.tui._views.views_dialogs import AddViewScreen
from fund.tui._views.views_screen import TypedViewsView
from fund.tui.app import ShellApp
from fund.tui.list_store import ListStore
from fund.tui.workspace import Accepts, functions_by_group, get_function

_THREE = ("BNK1", "BNK2", "TEC1")
_SECTOR_NAMES = ("Financial Services", "Technology", "Utilities")


@pytest.fixture
def views_env(request) -> Any:
    """Listings with a stored sector, and two portfolios with a mandate."""
    env = seeded(request.getfixturevalue("shell_env"))
    _add_sectors(env)
    return env


def _add_sectors(env: Any) -> None:
    from fund.readers import price_reader

    with env.get_session() as session:
        catalog = price_reader(session)
        for sector, names in zip(_SECTOR_NAMES, SECTORS, strict=True):
            for ticker in names:
                instrument = catalog.instrument_for(ticker)
                session.add(TickerProfile(instrument_id=instrument.id, sector=sector))
        session.commit()


def _save(env: Any, name: str, *tickers: str, views: tuple[View, ...] = ()) -> None:
    kept = InstrumentList(name, tickers, views)
    assert ListStore(env.persistence.store).save(kept)


def _kept(env: Any, name: str) -> tuple[View, ...]:
    kept = ListStore(env.persistence.store).load(name)
    assert kept is not None
    return kept.views


def _return_view(name: str, value: float) -> View:
    return View(ViewKind.RETURN, Subject(name), Relation.IS, value)


_VOLATILITY_VIEW = View(ViewKind.VOLATILITY, Subject("BNK1"), Relation.IS, 0.2)


def _shown(view: TypedViewsView, selector: str) -> str:
    widget = view.query_one(selector)
    if not widget.display:
        return ""
    return str(widget.query_one(Static).render())


def _listed(view: TypedViewsView) -> str:
    """The typed views on screen."""
    return _shown(view, "#views-list")


def _method_chips(view: TypedViewsView) -> str:
    """The method and start chips, with why one is greyed."""
    return str(view.query_one("#views-chips", Static).render())


def _figures(view: TypedViewsView) -> str:
    """The days line, the table and the notes, or nothing while the body is hidden."""
    if not view.body_shown:
        return ""
    return str(view.query_one("#analysis-figures", Static).render())


def _row(view: TypedViewsView, ticker: str) -> list[str]:
    """The words of the table's row of ``ticker``."""
    found = (row for row in _figures(view).splitlines() if row.startswith(f"{ticker} "))
    return next(found, "").split()


def _heading(view: TypedViewsView) -> list[str]:
    """The words of the table's heading."""
    found = (row for row in _figures(view).splitlines() if row.startswith("A year"))
    return next(found, "").split()


async def _drawn(app: ShellApp, pilot: Pilot, ticker: str) -> TypedViewsView:
    """Open VIEWS and wait until the table names ``ticker``."""
    view = await open_view(app, "views", pilot)
    assert isinstance(view, TypedViewsView)
    await shows(pilot, lambda: _figures(view), ticker)
    return view


async def _form(app: ShellApp, pilot: Pilot) -> AddViewScreen:
    """Press ``c`` and wait until the form is laid out."""

    def laid_out() -> bool:
        screen = app.screen
        if not isinstance(screen, AddViewScreen):
            return False
        found = screen.query("#view-add")
        return bool(found) and found.first().region.height > 0

    await pilot.press("c")
    await waited_until(pilot, laid_out, "the form")
    assert isinstance(app.screen, AddViewScreen)
    return app.screen


def _offered(form: AddViewScreen, selector: str) -> list[str]:
    """The labels a select of the form offers."""
    select = form.query_one(selector, Select)
    return [str(label) for label, _ in select._options]


async def _choose(pilot: Pilot, form: AddViewScreen, selector: str, value: Any) -> None:
    select = form.query_one(selector, Select)

    def offered() -> bool:
        return any(value == each for _, each in select._options)

    await waited_until(pilot, offered, f"{value!r} in {selector}")
    select.value = value
    await pilot.pause()


async def _type_view(
    app: ShellApp,
    pilot: Pilot,
    typed: str,
    *,
    kind: ViewKind = ViewKind.RETURN,
    subject: str = "BNK1",
    other: str | None = None,
) -> None:
    """Fill the form and press ``Enter`` in the value field."""
    form = await _form(app, pilot)
    await _choose(pilot, form, "#view-kind", kind)
    await _choose(pilot, form, "#view-subject", Subject(subject))
    if other is not None:
        await _choose(pilot, form, "#view-other", Subject(other))
    field = form.query_one("#view-value", Input)
    field.value = typed
    field.focus()
    await pilot.press("enter")
    await waited_until(pilot, lambda: app.screen is not form, "the form to close")


# --- the menu and the keys ------------------------------------------------------


@pytest.mark.asyncio
async def test_views_is_in_the_analytics_menu(views_env) -> None:
    analytics = functions_by_group()["Analytics"]
    assert [spec.code for spec in analytics] == [
        "RISK",
        "PORT",
        "LIST",
        "CORR",
        "EST",
        "VIEWS",
        "OPT",
        "FRONT",
    ]
    spec = get_function("views")
    assert (spec.title, spec.accepts, spec.singleton) == ("Views", Accepts.NONE, True)
    hints = [chip.key_hint for chip in spec.actions]
    assert hints == ["s", "w", "l", "x", "X", "r", "c", "d", "m", "z"]

    app = shell(views_env)
    async with app.run_test(size=FULL) as pilot:
        assert isinstance(await open_view(app, "views", pilot), TypedViewsView)


def test_no_views_key_is_an_app_key() -> None:
    app_keys = {
        binding[0] if isinstance(binding, tuple) else binding.key
        for binding in ShellApp.BINDINGS
    }
    keys = {
        key
        for klass in TypedViewsView.__mro__
        for binding in vars(klass).get("BINDINGS", ())
        if isinstance(binding, Binding)
        for key in binding.key.split(",")
    }

    assert {"c", "d", "m", "z", "x", "X", "l", "s", "w"} <= keys
    assert keys & app_keys == {"r"}


# --- what it shows --------------------------------------------------------------


@pytest.mark.asyncio
async def test_a_list_opens_with_no_view_and_the_figures_before(views_env) -> None:
    _save(views_env, "mix", *_THREE)

    app = shell(views_env)
    async with app.run_test(size=FULL) as pilot:
        view = await _drawn(app, pilot, "TEC1")

        assert "● List: mix" in chips(view)
        assert "No views yet: press c" in _listed(view)
        assert _heading(view) == ["A", "year", "Return", "Volatility"]
        assert len(_row(view, "BNK1")) == 3
        assert "● Entropy pooling" in _method_chips(view)
        assert "  Black-Litterman" in _method_chips(view)
        assert "Entropy pooling re-weights the days" in _figures(view)


@pytest.mark.asyncio
async def test_a_view_typed_in_the_form_is_applied(views_env) -> None:
    _save(views_env, "mix", *_THREE)

    app = shell(views_env)
    async with app.run_test(size=FULL) as pilot:
        view = await _drawn(app, pilot, "TEC1")
        await _type_view(app, pilot, "8")
        await shows(pilot, lambda: " ".join(_heading(view)), "after")

        assert "BNK1 return is 8% a year" in _listed(view)
        assert "after 8.0%" in _listed(view)
        assert _row(view, "BNK1")[2] == "8.0%"
        assert _kept(views_env, "mix") == (_return_view("BNK1", 0.08),)
        assert "saved with the list" in _listed(view)


@pytest.mark.asyncio
async def test_days_that_still_count_are_shown(views_env) -> None:
    _save(views_env, "mix", *_THREE, views=(_return_view("BNK1", 0.5),))

    app = shell(views_env)
    async with app.run_test(size=FULL) as pilot:
        view = await _drawn(app, pilot, "Days that still count")

        line = _figures(view).splitlines()[0]
        counted, total = line.removeprefix("Days that still count: ").split(" of ")
        assert total == "199"
        assert 0 < int(counted) < 199


@pytest.mark.asyncio
async def test_tickers_with_dots_and_hyphens_take_their_own_view(views_env) -> None:
    with views_env.get_session() as session:
        closes = _series()
        _listing(session, "1321.T", closes["BNK1"])
        _listing(session, "BRK-B", closes["TEC1"])
        session.commit()
    _save(views_env, "odd", "1321.T", "BRK-B", "UTL1")

    app = shell(views_env)
    async with app.run_test(size=FULL) as pilot:
        view = await _drawn(app, pilot, "BRK-B")
        await _type_view(app, pilot, "8", subject="BRK-B")
        await shows(pilot, lambda: _listed(view), "after 8.0%")

        assert _row(view, "BRK-B")[2] == "8.0%"
        assert _row(view, "1321.T")[2] != "8.0%"


@pytest.mark.asyncio
async def test_holdings_have_a_portfolio_row(views_env) -> None:
    hold(views_env, "BNK1")

    app = shell(views_env, PID)
    async with app.run_test(size=FULL) as pilot:
        view = await _drawn(app, pilot, "Portfolio")

        assert "BNK1" in _figures(view)
        assert "not saved" in _listed(view)


# --- the form -------------------------------------------------------------------


@pytest.mark.asyncio
async def test_the_form_offers_what_each_kind_allows(views_env) -> None:
    _save(views_env, "mix", *_THREE)

    app = shell(views_env)
    async with app.run_test(size=COMPACT) as pilot:
        await _drawn(app, pilot, "TEC1")
        form = await _form(app, pilot)

        assert "Financial Services (sector, 2 names)" in _offered(form, "#view-subject")
        await _choose(pilot, form, "#view-kind", ViewKind.VOLATILITY)
        await waited_until(
            pilot,
            lambda: _offered(form, "#view-subject") == list(_THREE),
            "names only",
        )
        assert not form.query_one("#view-other-row").display

        await _choose(pilot, form, "#view-kind", ViewKind.SHORTFALL)
        await waited_until(
            pilot,
            lambda: _offered(form, "#view-relation") == ["is"],
            "one relation",
        )


@pytest.mark.asyncio
async def test_a_comparison_in_the_form_takes_no_multiple(views_env) -> None:
    _save(views_env, "mix", *_THREE)

    app = shell(views_env)
    async with app.run_test(size=COMPACT) as pilot:
        await _drawn(app, pilot, "TEC1")
        form = await _form(app, pilot)
        multiple = form.query_one("#view-multiple", Checkbox)
        assert not multiple.disabled

        await _choose(pilot, form, "#view-other", Subject("TEC1"))
        await waited_until(pilot, lambda: multiple.disabled, "no multiple")
        assert not multiple.value


@pytest.mark.asyncio
async def test_the_form_refuses_a_figure_it_cannot_read(views_env) -> None:
    _save(views_env, "mix", *_THREE)

    app = shell(views_env)
    async with app.run_test(size=COMPACT) as pilot:
        await _drawn(app, pilot, "TEC1")
        form = await _form(app, pilot)
        form.query_one("#view-value", Input).focus()
        await pilot.press("e", "enter")

        error = form.query_one("#view-error", Static)
        await shows(pilot, lambda: str(error.render()), "Type a number")
        assert app.screen is form
        await pilot.press("backspace")
        await waited_until(pilot, lambda: not str(error.render()), "no error")
        await pilot.press("escape")
        await waited_until(pilot, lambda: app.screen is not form, "the form to close")
        assert _kept(views_env, "mix") == ()


# --- methods and refusals -------------------------------------------------------


@pytest.mark.asyncio
async def test_black_litterman_is_greyed_with_its_reason(views_env) -> None:
    _save(views_env, "mix", *_THREE, views=(_VOLATILITY_VIEW,))

    app = shell(views_env)
    async with app.run_test(size=FULL) as pilot:
        view = await _drawn(app, pilot, "TEC1")

        assert "⊘ Black-Litterman" in _method_chips(view)
        assert 'takes only return views that say "is"' in _method_chips(view)
        assert not view.check_action("next_method", ())
        await pilot.press("m")
        await pilot.pause()
        assert "● Entropy pooling" in _method_chips(view)


@pytest.mark.asyncio
async def test_start_is_greyed_under_entropy_pooling(views_env) -> None:
    _save(views_env, "mix", *_THREE)

    app = shell(views_env)
    async with app.run_test(size=FULL) as pilot:
        view = await _drawn(app, pilot, "TEC1")

        assert "⊘ candidates' estimates" in _method_chips(view)
        assert "⊘ equilibrium" in _method_chips(view)
        assert "(Black-Litterman only)" in _method_chips(view)
        assert not view.check_action("next_start", ())

        await pilot.press("m")
        await shows(pilot, lambda: _figures(view), "its own uncertainty")
        assert "● Black-Litterman" in _method_chips(view)
        assert "● candidates' estimates" in _method_chips(view)

        await pilot.press("z")
        await shows(pilot, lambda: _figures(view), "equilibrium return")
        assert "● equilibrium" in _method_chips(view)


@pytest.mark.asyncio
async def test_black_litterman_names_a_view_it_cannot_take(views_env) -> None:
    _save(views_env, "mix", *_THREE)

    app = shell(views_env)
    async with app.run_test(size=FULL) as pilot:
        view = await _drawn(app, pilot, "TEC1")
        await pilot.press("m")
        await shows(pilot, lambda: _figures(view), "its own uncertainty")
        await _type_view(app, pilot, "20", kind=ViewKind.VOLATILITY)
        await shows(pilot, lambda: message(view), "not view 1")

        assert "after" not in _heading(view)
        assert view.check_action("next_method", ())


@pytest.mark.asyncio
async def test_unmet_views_are_named_and_no_after_is_shown(views_env) -> None:
    views = (_return_view("BNK1", 0.08), _return_view("BNK1", 0.2))
    _save(views_env, "mix", *_THREE, views=views)

    app = shell(views_env)
    async with app.run_test(size=FULL) as pilot:
        view = await _drawn(app, pilot, "TEC1")

        assert message(view) == "Views 1 and 2 cannot hold together with this history."
        assert _heading(view) == ["A", "year", "Return", "Volatility"]
        assert "after" not in _listed(view)
        assert _listed(view).count("cannot hold") == 2


@pytest.mark.asyncio
async def test_a_view_on_a_name_that_is_gone_is_greyed_with_why(views_env) -> None:
    views = (_return_view("UTL1", 0.08),)
    _save(views_env, "mix", *_THREE, views=views)

    app = shell(views_env)
    async with app.run_test(size=FULL) as pilot:
        view = await _drawn(app, pilot, "TEC1")

        assert "not applied: UTL1 is not in the source" in _listed(view)
        assert _heading(view) == ["A", "year", "Return", "Volatility"]


# --- removing, saving and keeping -----------------------------------------------


@pytest.mark.asyncio
async def test_d_removes_the_view_under_the_cursor(views_env) -> None:
    views = (_return_view("BNK1", 0.08), _return_view("TEC1", 0.1))
    _save(views_env, "mix", *_THREE, views=views)

    app = shell(views_env)
    async with app.run_test(size=FULL) as pilot:
        view = await _drawn(app, pilot, "TEC1")
        await pilot.press("down", "d")
        await waited_until(
            pilot, lambda: "TEC1 return is" not in _listed(view), "the view gone"
        )

        assert "BNK1 return is 8% a year" in _listed(view)
        assert _kept(views_env, "mix") == views[:1]


@pytest.mark.asyncio
async def test_a_click_chooses_the_view_to_remove(views_env) -> None:
    views = (_return_view("BNK1", 0.08), _return_view("TEC1", 0.1))
    _save(views_env, "mix", *_THREE, views=views)

    app = shell(views_env)
    async with app.run_test(size=FULL) as pilot:
        view = await _drawn(app, pilot, "TEC1")
        lines = _listed(view).splitlines()
        at = next(n for n, line in enumerate(lines) if "TEC1 return" in line)
        await pilot.click(view.query_one("#views-list").query_one(Static), (4, at))
        await shows(pilot, lambda: _listed(view), "▸ 2")
        await pilot.press("d")
        await waited_until(
            pilot, lambda: "TEC1 return is" not in _listed(view), "the view gone"
        )

        assert _kept(views_env, "mix") == views[:1]


@pytest.mark.asyncio
async def test_list_views_return_after_a_restart(views_env) -> None:
    _save(views_env, "mix", *_THREE)

    app = shell(views_env)
    async with app.run_test(size=FULL) as pilot:
        view = await _drawn(app, pilot, "TEC1")
        await _type_view(app, pilot, "8")
        await shows(pilot, lambda: _listed(view), "after 8.0%")

    again = shell(views_env)
    async with again.run_test(size=FULL) as pilot:
        view = await _drawn(again, pilot, "TEC1")

        assert "BNK1 return is 8% a year" in _listed(view)
        assert _row(view, "BNK1")[2] == "8.0%"


@pytest.mark.asyncio
async def test_holding_views_do_not(views_env) -> None:
    hold(views_env, "BNK1")
    _save(views_env, "mix", *_THREE)

    app = shell(views_env, PID)
    async with app.run_test(size=FULL) as pilot:
        view = await _drawn(app, pilot, "Portfolio")
        await _type_view(app, pilot, "8")
        await shows(pilot, lambda: _listed(view), "after 8.0%")
        # Another source and back: the view is still there while the cockpit runs.
        await pilot.press("s")
        await shows(pilot, lambda: _figures(view), "TEC1")
        assert "No views yet" in _listed(view)
        await pilot.press("s")
        await shows(pilot, lambda: _listed(view), "BNK1 return is 8% a year")

    again = shell(views_env, PID)
    async with again.run_test(size=FULL) as pilot:
        view = await _drawn(again, pilot, "Portfolio")

        assert "No views yet" in _listed(view)
        assert _kept(views_env, "mix") == ()


@pytest.mark.asyncio
async def test_a_view_typed_twice_is_said_to_be_there(views_env) -> None:
    _save(views_env, "mix", *_THREE, views=(_return_view("BNK1", 0.08),))

    app = shell(views_env)
    async with app.run_test(size=FULL) as pilot:
        await _drawn(app, pilot, "TEC1")
        await _type_view(app, pilot, "8")
        await waited_until(
            pilot,
            lambda: any("already" in n.message for n in app._notifications),
            "the refusal",
        )

        assert _kept(views_env, "mix") == (_return_view("BNK1", 0.08),)


@pytest.mark.asyncio
async def test_a_view_that_cannot_be_saved_is_said(views_env, monkeypatch) -> None:
    _save(views_env, "mix", *_THREE)

    def refuse(*args: Any, **kwargs: Any) -> None:
        raise ConnectionError("store down")

    app = shell(views_env)
    async with app.run_test(size=FULL) as pilot:
        view = await _drawn(app, pilot, "TEC1")
        monkeypatch.setattr(type(views_env.persistence.store), "put", refuse)
        await _type_view(app, pilot, "8")
        await waited_until(
            pilot,
            lambda: any("not saved" in n.message for n in app._notifications),
            "the refusal",
        )

        assert "No views yet" in _listed(view)


# --- when it computes -----------------------------------------------------------


@pytest.mark.asyncio
async def test_nothing_is_computed_again_on_a_poll_tick(views_env, monkeypatch) -> None:
    _save(views_env, "mix", *_THREE, views=(_return_view("BNK1", 0.08),))
    computed: list[int] = []
    real = lab_views_book.book_views

    def counted(*args: Any, **kwargs: Any):
        computed.append(1)
        return real(*args, **kwargs)

    monkeypatch.setattr(lab_views_book, "book_views", counted)

    app = shell(views_env)
    async with app.run_test(size=FULL) as pilot:
        view = await _drawn(app, pilot, "TEC1")
        before = len(computed)
        for _ in range(3):
            view.refresh_view()
            await pilot.pause()

        assert before >= 1
        assert len(computed) == before


@pytest.mark.asyncio
async def test_the_screen_says_what_it_is_doing(views_env, monkeypatch) -> None:
    _save(views_env, "mix", *_THREE, views=(_return_view("BNK1", 0.08),))
    release = threading.Event()
    real = lab_views_book.book_views

    def held(*args: Any, **kwargs: Any):
        release.wait(timeout=30)
        return real(*args, **kwargs)

    monkeypatch.setattr(lab_views_book, "book_views", held)

    app = shell(views_env)
    async with app.run_test(size=FULL) as pilot:
        view = await open_view(app, "views", pilot)
        assert isinstance(view, TypedViewsView)
        try:
            await shows(pilot, lambda: message(view), "applying 1 view to 3 names")

            assert "BNK1 return is 8% a year" in _listed(view)
            assert not view.body_shown
            assert view.check_action("add_view", ())
        finally:
            release.set()
        await shows(pilot, lambda: _figures(view), "TEC1")


@pytest.mark.asyncio
async def test_a_source_with_too_few_days_offers_no_view(views_env) -> None:
    _save(views_env, "young", "YNG", "BNK1")

    app = shell(views_env)
    async with app.run_test(size=FULL) as pilot:
        view = await open_view(app, "views", pilot)
        assert isinstance(view, TypedViewsView)
        await shows(pilot, lambda: message(view), "fewer than 20 shared days")

        assert not view.check_action("add_view", ())
        assert not view.check_action("remove_view", ())
        await pilot.press("x")
        await shows(pilot, lambda: _figures(view), "BNK1")
        assert view.check_action("add_view", ())


@pytest.mark.asyncio
async def test_a_sector_view_typed_in_the_form_is_applied(views_env) -> None:
    _save(views_env, "banks", *BANKS)

    app = shell(views_env)
    async with app.run_test(size=FULL) as pilot:
        view = await _drawn(app, pilot, "BNK4")
        form = await _form(app, pilot)
        sector = Subject("Financial Services", is_sector=True)
        await _choose(pilot, form, "#view-subject", sector)
        field = form.query_one("#view-value", Input)
        field.value = "8"
        field.focus()
        await pilot.press("enter")
        await shows(pilot, lambda: _listed(view), "after 8.0%")

        assert "Financial Services (sector) return is 8% a year" in _listed(view)
        assert _kept(views_env, "banks") == (
            View(ViewKind.RETURN, sector, Relation.IS, 0.08),
        )
