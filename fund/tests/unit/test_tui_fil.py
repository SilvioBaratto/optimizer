"""The FIL screen: a listing's stored SEC filings drawn as form chips and a paged table.

The shell runs under Textual's headless pilot with the in-memory readers of
``FakeStoredWorld``, and a poll tick is driven by hand so a test decides when the read
starts and when its answer is painted. What each figure is spelled as is decided by the
pure model (``test_fil_model.py``); here the question is that the right lines reach the
screen, at 80x24 as well as at the full size, drawn as literal text, that the chips, the
keys and the clicks choose a form, a page and a row, and that the sentences of the
shared base sit around them.
"""

from __future__ import annotations

import datetime as dt

import pytest
from _stored_fakes import FakeStoredWorld, make_empty_filings, make_filings
from _workspace_helpers import open_view, scrolled_until
from portopt_db.stored_views import FILINGS_LIMIT, Filing, FormCount
from test_tui import _screen_lines
from test_tui_workspace import _make_shell, shell_env  # noqa: F401  (``fil_env``)
from textual.containers import VerticalScroll
from textual.pilot import Pilot
from textual.widgets import Button

from fund.tui import views as tui_views
from fund.tui._views.fil import FilView
from fund.tui._views.fil_model import FilState, build_filings_page, filings_header
from fund.tui._views.instrument_text import delisted_banner, no_data
from fund.tui._views.stored_text import LINE_WIDTH, layout_width
from fund.tui.app import ShellApp

_FULL = (188, 48)
_COMPACT = (80, 24)
_COLUMNS = 80
_DELISTED_ON = dt.date(2026, 6, 30)
_NOW = dt.datetime(2026, 12, 12, 11, 0, tzinfo=dt.timezone.utc)
_FIVE_DAYS_LATER = dt.datetime(2026, 12, 17, 7, 0, tzinfo=dt.timezone.utc)
_ELEVEN_DAYS_LATER = dt.datetime(2026, 12, 23, 7, 0, tzinfo=dt.timezone.utc)
_DAY = dt.date(2026, 12, 11)
_FORMS = ("10-K", "8-K", "10-Q", "4", "DEF 14A", "S-3", "424B2", "SC 13G")
_TOTAL = 1_095
_NEXT = "#fil-next"
_PREVIOUS = "#fil-previous"
_PAGER = "#fil-pager"
_URL = "#fil-url"
_BUTTON_LIT_SECONDS = 0.3
_ROWS_BELOW_THE_FIRST_SCREEN = 12
# Each would raise or attach an action if a chip label were read as markup; the last
# carries a control character the label must drop.
_HOSTILE_FORMS = ("[/b]", "[@click=quit]x", "[red]x", "8\x07-K")
_FIRST_HOSTILE_COUNT = 2


@pytest.fixture(autouse=True)
def _pinned_clock(monkeypatch: pytest.MonkeyPatch) -> None:
    """Fix the time the age of the filings is measured against."""
    monkeypatch.setattr(FilView, "_now", lambda self: _NOW)


@pytest.fixture
def fil_env(request):
    """The shell's isolated SQLite and in-memory LangGraph handles."""
    return request.getfixturevalue("shell_env")


def _rows(label: str, count: int) -> tuple[Filing, ...]:
    return tuple(
        Filing(
            _DAY - dt.timedelta(days=number),
            _FORMS[number % len(_FORMS)],
            f"{label} filing {number}",
            f"https://example.com/{label}/{number}",
        )
        for number in range(count)
    )


def _filings(label: str, count: int = 60, total: int | None = None, **overrides):
    """Filings whose titles say which listing and which row they are."""
    rows = _rows(label, count)
    counts: dict[str, int] = {}
    for row in rows:
        counts[row.form_type] = counts.get(row.form_type, 0) + 1
    forms = tuple(
        FormCount(form, number)
        for form, number in sorted(counts.items(), key=lambda pair: -pair[1])
    )
    fields = {
        "filings": rows,
        "total": count if total is None else total,
        "forms": forms,
        **overrides,
    }
    return make_filings(**fields)


@pytest.fixture
def world(monkeypatch: pytest.MonkeyPatch) -> FakeStoredWorld:
    """Two stocks, a capped listing, a short one, an empty one and a delisted one."""
    world = FakeStoredWorld()
    world.install(monkeypatch)
    for symbol in ("AAA", "BBB"):
        listing = world.add_instrument(symbol, name=f"{symbol} Inc")
        world.filings[listing.id] = _filings(symbol)
    big = world.add_instrument("BIG", name="Big Inc")
    world.filings[big.id] = _filings("BIG", FILINGS_LIMIT, total=_TOTAL)
    short = world.add_instrument("SHORT", name="Short Inc")
    world.filings[short.id] = _filings("SHORT", 3)
    world.add_instrument("EMPTY", name="Empty Inc")
    old = world.add_instrument("OLD", name="Old Inc", delisted_at=_DELISTED_ON)
    world.filings[old.id] = _filings("OLD", 5)
    return world


def _store(world: FakeStoredWorld, symbol: str, view) -> None:
    world.filings[world.instruments[symbol].id] = view


async def _load(app: ShellApp, pilot: Pilot) -> None:
    """Run one poll tick and wait for its off-loop read and the paint that follows."""
    app._poll()
    await app.workers.wait_for_complete()
    await pilot.pause()


async def _show(app: ShellApp, pilot: Pilot, symbol: str) -> FilView:
    """Open FIL, link ``symbol`` as the command bar does and draw its read."""
    view = await open_view(app, "fil", pilot)
    assert isinstance(view, FilView)
    app.workspace.set_ticker(symbol)
    await pilot.pause()
    await _load(app, pilot)
    return view


def _row_with(app: ShellApp, text: str) -> str:
    return next(row for row in _screen_lines(app) if text in row)


def _has(app: ShellApp, text: str) -> bool:
    return any(text in row for row in _screen_lines(app))


def _cursor_rows(app: ShellApp) -> list[str]:
    # The panel's own title carries a ▸ too, but never one followed by a space.
    return [row for row in _screen_lines(app) if "▸ " in row]


def _url_text(view: FilView) -> str:
    return str(view.query_one(_URL).render())


def _chips(view: FilView) -> list[Button]:
    return list(view.query("#fil-chips Button").results(Button))


async def _click_text(pilot: Pilot, app: ShellApp, text: str) -> None:
    rows = _screen_lines(app)
    at = next(number for number, row in enumerate(rows) if text in row)
    await pilot.click(offset=(rows[at].index(text) + 1, at))
    await pilot.pause()


# --- the registry ----------------------------------------------------------------


def test_the_fil_key_builds_a_fil_view() -> None:
    assert tui_views._VIEW_CLASSES["fil"] is FilView


# --- what a listing with filings shows -----------------------------------------------


@pytest.mark.asyncio
async def test_a_stock_is_drawn_under_its_header_with_the_newest_filing_first(
    fil_env, world
) -> None:
    app = _make_shell(fil_env)
    async with app.run_test(size=_FULL) as pilot:
        await _show(app, pilot, "AAA")

        assert _has(app, "FIL AAA  AAA Inc  updated 2026-12-12  age 4 h")
        first = _row_with(app, "AAA filing 0 ")
        assert first.split()[1:3] == ["2026-12-11", "10-K"]
        assert _has(app, "AAA filing 24")
        assert not _has(app, "AAA filing 25 ")
        assert _has(app, "showing 1-25 of 60")


@pytest.mark.asyncio
async def test_the_table_is_exactly_what_the_model_makes_of_the_filings(
    fil_env, world
) -> None:
    app = _make_shell(fil_env)
    async with app.run_test(size=_FULL) as pilot:
        view = await _show(app, pilot, "AAA")

        listing = world.instruments["AAA"]
        stored = world.filings[listing.id]
        width = layout_width(view.size.width)
        page = build_filings_page(stored, FilState(), width)
        rows = _screen_lines(app)
        header = filings_header("AAA", stored, _NOW, listing.name, width)
        for line in (header, page.title, page.status, *page.table.splitlines()):
            assert any(line.rstrip() in row for row in rows), line


@pytest.mark.asyncio
async def test_filings_are_fresh_until_ten_days_and_stale_after(
    fil_env, world, monkeypatch
) -> None:
    app = _make_shell(fil_env)
    async with app.run_test(size=_FULL) as pilot:
        await _show(app, pilot, "AAA")
        assert "stale" not in _row_with(app, "FIL AAA")

        monkeypatch.setattr(FilView, "_now", lambda self: _FIVE_DAYS_LATER)
        app.workspace.view("fil").action_reload()
        await _load(app, pilot)
        header = _row_with(app, "FIL AAA")
        assert "stale" not in header
        assert "5.0 d" in header

        monkeypatch.setattr(FilView, "_now", lambda self: _ELEVEN_DAYS_LATER)
        app.workspace.view("fil").action_reload()
        await _load(app, pilot)
        header = _row_with(app, "FIL AAA")
        assert "stale, age 11.0 d" in header


# --- the chips -----------------------------------------------------------------------


@pytest.mark.asyncio
async def test_the_chips_are_all_and_the_six_most_frequent_forms_with_their_counts(
    fil_env, world
) -> None:
    app = _make_shell(fil_env)
    async with app.run_test(size=_FULL) as pilot:
        await _show(app, pilot, "AAA")

        row = _row_with(app, "1 All (60)")
        chips = (
            "2 10-K (8)",
            "3 8-K (8)",
            "4 10-Q (8)",
            "5 Form 4 (8)",
            "6 DEF 14A (7)",
        )
        for chip in chips:
            assert chip in row
        assert "7 S-3 (7)" in row
        assert "424B2" not in row
        assert row.index("1 All") < row.index("2 10-K") < row.index("7 S-3")


@pytest.mark.asyncio
async def test_a_listing_with_three_filings_shows_only_the_chips_it_has(
    fil_env, world
) -> None:
    app = _make_shell(fil_env)
    async with app.run_test(size=_FULL) as pilot:
        view = await _show(app, pilot, "SHORT")

        shown = [
            button.id
            for button in view.query("#fil-chips Button").results(Button)
            if button.display
        ]
        assert shown == ["fil-chip-0", "fil-chip-1", "fil-chip-2", "fil-chip-3"]
        assert _has(app, "1 All (3)")


@pytest.mark.asyncio
async def test_a_chip_key_limits_the_table_to_one_form_and_the_all_chip_clears_it(
    fil_env, world
) -> None:
    app = _make_shell(fil_env)
    async with app.run_test(size=_FULL) as pilot:
        await _show(app, pilot, "AAA")

        await pilot.press("3")
        await pilot.pause()

        assert _has(app, "showing 1-8 of 8 (8-K)")
        assert _has(app, "● 3 8-K (8)")
        assert _has(app, "AAA filing 1 ")
        assert not _has(app, "AAA filing 0 ")
        filings = [row for row in _screen_lines(app) if "AAA filing" in row]
        assert len(filings) == 8
        assert not any("10-K" in row for row in filings)

        await pilot.press("1")
        await pilot.pause()

        assert _has(app, "showing 1-25 of 60")
        assert _has(app, "AAA filing 0 ")


@pytest.mark.asyncio
async def test_a_click_on_a_chip_limits_the_table_like_its_key(fil_env, world) -> None:
    app = _make_shell(fil_env)
    async with app.run_test(size=_FULL) as pilot:
        await _show(app, pilot, "AAA")

        await pilot.click("#fil-chip-2")
        await pilot.pause()

        assert _has(app, "showing 1-8 of 8 (8-K)")
        assert _has(app, "● 3 8-K (8)")


@pytest.mark.asyncio
async def test_a_key_with_no_chip_changes_nothing(fil_env, world) -> None:
    app = _make_shell(fil_env)
    async with app.run_test(size=_FULL) as pilot:
        await _show(app, pilot, "SHORT")

        await pilot.press("7")
        await pilot.pause()

        assert "(" not in _row_with(app, "showing 1-3 of 3")
        assert _row_with(app, "1 All (3)").count("●") == 1


@pytest.mark.asyncio
async def test_a_filter_over_a_capped_load_says_it_applies_to_the_loaded_rows(
    fil_env, world
) -> None:
    app = _make_shell(fil_env)
    async with app.run_test(size=_FULL) as pilot:
        await _show(app, pilot, "BIG")

        assert _has(app, "showing 1-25 (first 200 of 1,095)")
        assert _has(app, "1 All (1,095)")

        await pilot.press("2")
        await pilot.pause()

        assert _has(app, "showing 1-25 of 25 (10-K, newest 200 of 1,095 loaded)")


@pytest.mark.asyncio
async def test_a_form_with_no_loaded_row_says_so_and_keeps_its_chip(
    fil_env, world
) -> None:
    rows = _rows("AAA", 5)
    forms = (FormCount("10-K", 3), FormCount("DEF 14A", 2), FormCount("S-3", 1))
    _store(world, "AAA", make_filings(filings=rows[:2], total=6, forms=forms))
    app = _make_shell(fil_env)
    async with app.run_test(size=_FULL) as pilot:
        view = await _show(app, pilot, "AAA")

        await pilot.press("3")
        await pilot.pause()

        assert _has(app, "no DEF 14A filing among the 2 loaded")
        assert _has(app, "● 3 DEF 14A (2)")
        assert _cursor_rows(app) == []
        assert _url_text(view) == ""


# --- the pages -----------------------------------------------------------------------


@pytest.mark.asyncio
async def test_n_and_p_turn_the_pages_and_stop_at_both_ends(fil_env, world) -> None:
    app = _make_shell(fil_env)
    async with app.run_test(size=_FULL) as pilot:
        view = await _show(app, pilot, "AAA")
        previous = view.query_one(_PREVIOUS, Button)
        following = view.query_one(_NEXT, Button)
        assert previous.disabled
        assert not following.disabled

        await pilot.press("p")
        await pilot.pause()
        assert _has(app, "showing 1-25 of 60")

        await pilot.press("n")
        await pilot.pause()
        assert _has(app, "showing 26-50 of 60")
        assert _has(app, "AAA filing 25 ")
        assert not _has(app, "AAA filing 0 ")
        assert not previous.disabled

        await pilot.press("n")
        await pilot.press("n")
        await pilot.pause()
        assert _has(app, "showing 51-60 of 60")
        assert following.disabled
        assert not _has(app, "AAA filing 60 ")


@pytest.mark.asyncio
async def test_the_next_and_previous_buttons_turn_the_pages(fil_env, world) -> None:
    app = _make_shell(fil_env)
    async with app.run_test(size=_FULL) as pilot:
        await _show(app, pilot, "AAA")

        await pilot.click(_NEXT)
        await pilot.pause(_BUTTON_LIT_SECONDS)
        assert _has(app, "showing 26-50 of 60")

        await pilot.click(_PREVIOUS)
        await pilot.pause(_BUTTON_LIT_SECONDS)
        assert _has(app, "showing 1-25 of 60")


@pytest.mark.asyncio
async def test_turning_the_page_puts_the_cursor_on_its_first_row(
    fil_env, world
) -> None:
    app = _make_shell(fil_env)
    async with app.run_test(size=_FULL) as pilot:
        view = await _show(app, pilot, "AAA")
        await pilot.press("down", "down")
        await pilot.press("n")
        await pilot.pause()

        assert "AAA filing 25 " in _cursor_rows(app)[0]
        assert _url_text(view).endswith("/AAA/25")


@pytest.mark.asyncio
async def test_a_short_list_has_no_pager(fil_env, world) -> None:
    app = _make_shell(fil_env)
    async with app.run_test(size=_FULL) as pilot:
        view = await _show(app, pilot, "SHORT")

        assert _has(app, "showing 1-3 of 3")
        await pilot.press("n")
        await pilot.pause()
        assert _has(app, "SHORT filing 0 ")
        assert view.query_one(_NEXT, Button).disabled


@pytest.mark.asyncio
async def test_a_new_symbol_and_a_reload_return_to_the_first_page_and_all_forms(
    fil_env, world
) -> None:
    app = _make_shell(fil_env)
    async with app.run_test(size=_FULL) as pilot:
        view = await _show(app, pilot, "AAA")
        await pilot.press("3")
        await pilot.press("down")
        await pilot.pause()
        assert _has(app, "(8-K)")

        view.action_reload()
        await _load(app, pilot)
        assert _has(app, "showing 1-25 of 60")
        assert not _has(app, "(8-K)")
        assert "AAA filing 0 " in _cursor_rows(app)[0]

        await pilot.press("n")
        await pilot.pause()
        app.workspace.set_ticker("BBB")
        await _load(app, pilot)

        assert _has(app, "showing 1-25 of 60")
        assert _has(app, "BBB filing 0 ")
        assert not _has(app, "AAA filing")


# --- the cursor and the link ---------------------------------------------------------


@pytest.mark.asyncio
async def test_the_first_row_is_selected_and_its_link_is_shown_as_text(
    fil_env, world
) -> None:
    app = _make_shell(fil_env)
    async with app.run_test(size=_FULL) as pilot:
        view = await _show(app, pilot, "AAA")

        cursor = _cursor_rows(app)
        assert len(cursor) == 1
        assert "AAA filing 0 " in cursor[0]
        assert _url_text(view) == "link  https://example.com/AAA/0"
        assert _has(app, "link  https://example.com/AAA/0")


@pytest.mark.asyncio
async def test_the_arrow_keys_move_the_cursor_and_the_link_follows_it(
    fil_env, world
) -> None:
    app = _make_shell(fil_env)
    async with app.run_test(size=_FULL) as pilot:
        view = await _show(app, pilot, "AAA")

        await pilot.press("down", "down")
        await pilot.pause()
        assert "AAA filing 2 " in _cursor_rows(app)[0]
        assert _url_text(view).endswith("/AAA/2")

        await pilot.press("up")
        await pilot.pause()
        assert "AAA filing 1 " in _cursor_rows(app)[0]
        assert _url_text(view).endswith("/AAA/1")

        await pilot.press("up", "up", "up")
        await pilot.pause()
        assert "AAA filing 0 " in _cursor_rows(app)[0]


@pytest.mark.asyncio
async def test_the_cursor_stops_at_the_last_row_of_the_page(fil_env, world) -> None:
    app = _make_shell(fil_env)
    async with app.run_test(size=_FULL) as pilot:
        view = await _show(app, pilot, "SHORT")

        for _ in range(5):
            await pilot.press("down")
        await pilot.pause()

        assert "SHORT filing 2 " in _cursor_rows(app)[0]
        assert _url_text(view).endswith("/SHORT/2")


@pytest.mark.asyncio
async def test_a_click_on_a_row_selects_it(fil_env, world) -> None:
    app = _make_shell(fil_env)
    async with app.run_test(size=_FULL) as pilot:
        view = await _show(app, pilot, "AAA")

        await _click_text(pilot, app, "AAA filing 4 ")

        assert "AAA filing 4 " in _cursor_rows(app)[0]
        assert _url_text(view).endswith("/AAA/4")


@pytest.mark.asyncio
async def test_a_click_on_the_link_text_opens_nothing_and_links_nothing(
    fil_env, world
) -> None:
    app = _make_shell(fil_env)
    async with app.run_test(size=_FULL) as pilot:
        await _show(app, pilot, "AAA")

        await _click_text(pilot, app, "https://example.com/AAA/0")

        assert app.workspace.ticker == "AAA"
        assert "AAA filing 0 " in _cursor_rows(app)[0]


@pytest.mark.asyncio
async def test_a_filing_with_no_link_says_so(fil_env, world) -> None:
    rows = (Filing(_DAY, "8-K", "No link here", None),)
    _store(world, "AAA", make_filings(filings=rows, total=1, forms=()))
    app = _make_shell(fil_env)
    async with app.run_test(size=_FULL) as pilot:
        view = await _show(app, pilot, "AAA")

        assert _url_text(view) == "no link stored for this filing"


@pytest.mark.asyncio
async def test_a_long_link_wraps_inside_the_panel_and_loses_nothing(
    fil_env, world
) -> None:
    url = "https://www.sec.gov/Archives/edgar/data/320193/" + "0" * 150 + "/10k.htm"
    rows = (Filing(_DAY, "10-K", "Annual report", url),)
    _store(world, "AAA", make_filings(filings=rows, total=1, forms=()))
    app = _make_shell(fil_env)
    async with app.run_test(size=_COMPACT) as pilot:
        view = await _show(app, pilot, "AAA")

        lines = _url_text(view).splitlines()
        assert len(lines) > 1
        assert max(len(line) for line in lines) <= LINE_WIDTH
        assert "".join(lines).replace("link  ", "", 1) == url
        assert max(len(row) for row in _screen_lines(app)) <= _COLUMNS


# --- text that came from the database ------------------------------------------------


@pytest.mark.asyncio
async def test_markup_in_a_title_a_form_and_a_link_is_drawn_literally(
    fil_env, world
) -> None:
    hostile = (
        Filing(_DAY, "[b]10-K[/b]", "[red]Annual[/] [link=x]report", "[i]http://x[/i]"),
    )
    _store(world, "AAA", make_filings(filings=hostile, total=1, forms=()))
    app = _make_shell(fil_env)
    async with app.run_test(size=_FULL) as pilot:
        view = await _show(app, pilot, "AAA")

        row = _row_with(app, "[red]Annual[/]")
        assert "[b]10-K[/b]" in row
        assert "[link=x]report" in row
        assert _url_text(view) == "link  [i]http://x[/i]"


@pytest.mark.asyncio
async def test_a_stored_form_type_is_drawn_on_its_chip_as_literal_text(
    fil_env, world
) -> None:
    forms = tuple(
        FormCount(form, count)
        for count, form in enumerate(_HOSTILE_FORMS, start=_FIRST_HOSTILE_COUNT)
    )
    _store(world, "AAA", make_filings(forms=forms))
    app = _make_shell(fil_env)
    async with app.run_test(size=_FULL) as pilot:
        view = await _show(app, pilot, "AAA")

        shown = [chip for chip in _chips(view) if chip.display]
        assert [str(chip.label) for chip in shown[1:]] == [
            "  2 [/b] (2)",
            "  3 [@click=quit]x (3)",
            "  4 [red]x (4)",
            "  5 8-K (5)",
        ]
        assert not any(chip.label.spans for chip in shown)
        assert _has(app, "[/b] (2)")

        await pilot.click("#fil-chip-2")
        await pilot.pause()

        assert app.is_running
        assert _has(app, "● 3 [@click=quit]x (3)")


@pytest.mark.asyncio
async def test_a_terminal_escape_in_a_stored_field_never_reaches_the_screen(
    fil_env, world
) -> None:
    hostile = (
        Filing(_DAY, "8\x07-K", "Evil\x1b[2J\nTitle\x9b", "http://x/\x1b]0;pwn"),
    )
    _store(world, "AAA", make_filings(filings=hostile, total=1, forms=()))
    app = _make_shell(fil_env)
    async with app.run_test(size=_FULL) as pilot:
        await _show(app, pilot, "AAA")

        rows = _screen_lines(app)
        assert not any(mark in row for row in rows for mark in "\x1b\x9b\x07")
        assert any("Evil[2J Title" in row for row in rows)


@pytest.mark.asyncio
async def test_a_missing_date_prints_a_dash(fil_env, world) -> None:
    rows = (Filing(None, "8-K", "Undated", "https://example.com/u"),)
    _store(world, "AAA", make_filings(filings=rows, total=1, forms=()))
    app = _make_shell(fil_env)
    async with app.run_test(size=_FULL) as pilot:
        await _show(app, pilot, "AAA")

        row = _row_with(app, "Undated")
        assert row.split()[1:4] == ["-", "8-K", "Undated"]
        assert "None" not in row


# --- a listing that has little or nothing stored -------------------------------------


@pytest.mark.asyncio
async def test_a_listing_with_no_filings_says_none_are_stored(fil_env, world) -> None:
    app = _make_shell(fil_env)
    async with app.run_test(size=_FULL) as pilot:
        view = await _show(app, pilot, "EMPTY")

        assert _has(app, no_data("SEC filings", "EMPTY"))
        assert not _has(app, "FIL EMPTY")
        assert not view.query_one("#fil-main").display


@pytest.mark.asyncio
async def test_a_delisted_listing_shows_the_banner_above_the_filings_it_has(
    fil_env, world
) -> None:
    app = _make_shell(fil_env)
    async with app.run_test(size=_FULL) as pilot:
        view = await _show(app, pilot, "OLD")

        banner = delisted_banner("OLD", _DELISTED_ON)
        assert view.banner_text == banner
        rows = _screen_lines(app)
        banner_at = next(at for at, row in enumerate(rows) if banner in row)
        header_at = next(at for at, row in enumerate(rows) if "FIL OLD" in row)
        assert banner_at < header_at
        assert any("OLD filing 0 " in row for row in rows)


@pytest.mark.asyncio
async def test_a_delisted_listing_without_filings_shows_banner_and_sentence(
    fil_env, world
) -> None:
    _store(world, "OLD", make_empty_filings())
    app = _make_shell(fil_env)
    async with app.run_test(size=_FULL) as pilot:
        view = await _show(app, pilot, "OLD")

        assert view.banner_text == delisted_banner("OLD", _DELISTED_ON)
        assert _has(app, no_data("SEC filings", "OLD"))


@pytest.mark.asyncio
async def test_a_failed_read_says_so_without_the_cause_and_reload_recovers(
    fil_env, world
) -> None:
    world.errors["filings"] = RuntimeError("connect to db.internal:5432 refused")
    app = _make_shell(fil_env)
    async with app.run_test(size=_FULL) as pilot:
        view = await _show(app, pilot, "AAA")

        assert _has(app, "could not read AAA")
        assert not _has(app, "5432")
        assert not _has(app, "FIL AAA")

        del world.errors["filings"]
        view.action_reload()
        await _load(app, pilot)

        assert _has(app, "FIL AAA")
        assert not _has(app, "could not read")


# --- the 80x24 terminal --------------------------------------------------------------


@pytest.mark.asyncio
async def test_at_80_by_24_every_line_fits_and_the_first_columns_are_not_clipped(
    fil_env, world
) -> None:
    app = _make_shell(fil_env)
    async with app.run_test(size=_COMPACT) as pilot:
        view = await _show(app, pilot, "AAA")

        assert layout_width(view.size.width) == LINE_WIDTH
        rows = _screen_lines(app)
        assert max(len(row) for row in rows) <= _COLUMNS
        heading = ["date", "form", "title"]
        assert [row for row in rows if row.split() == heading] != []
        first = _row_with(app, "AAA filing 0 ").split()
        assert first[:4] == ["▸", "2026-12-11", "10-K", "AAA"]


@pytest.mark.asyncio
async def test_at_80_by_24_every_chip_its_key_and_the_pager_are_on_screen(
    fil_env, world
) -> None:
    app = _make_shell(fil_env)
    async with app.run_test(size=_COMPACT) as pilot:
        await _show(app, pilot, "AAA")

        for chip in ("1 All (60)", "2 10-K (8)", "5 Form 4 (8)", "7 S-3 (7)"):
            assert _has(app, chip), chip
        assert _has(app, "Previous")
        assert _has(app, "Next")
        assert _has(app, "showing 1-25 of 60")
        assert _has(app, "link  https://example.com/AAA/0")


@pytest.mark.asyncio
async def test_at_80_by_24_the_cursor_row_stays_on_screen_while_it_moves_down(
    fil_env, world
) -> None:
    app = _make_shell(fil_env)
    async with app.run_test(size=_COMPACT) as pilot:
        view = await _show(app, pilot, "AAA")
        body = view.query_one(f"#{view.BODY_SCROLL_ID}", VerticalScroll)

        for _ in range(_ROWS_BELOW_THE_FIRST_SCREEN + 6):
            await pilot.press("down")
        await scrolled_until(
            pilot,
            body,
            lambda: any("AAA filing 18 " in row for row in _cursor_rows(app)),
        )

        cursor = _cursor_rows(app)
        assert len(cursor) == 1
        assert "AAA filing 18 " in cursor[0]
        assert _url_text(view).endswith("/AAA/18")
        assert _has(app, "date")


@pytest.mark.asyncio
async def test_at_188_by_48_all_seven_chips_sit_on_one_row_and_the_rows_are_wider(
    fil_env, world
) -> None:
    app = _make_shell(fil_env)
    async with app.run_test(size=_FULL) as pilot:
        view = await _show(app, pilot, "AAA")

        row = _row_with(app, "1 All (60)")
        assert "7 S-3 (7)" in row
        assert layout_width(view.size.width) > LINE_WIDTH


@pytest.mark.asyncio
async def test_a_wider_panel_lays_the_table_out_again(fil_env, world) -> None:
    long_title = "A very long filing title " * 6
    rows = (Filing(_DAY, "10-K", long_title.strip(), "https://example.com/l"),)
    _store(world, "AAA", make_filings(filings=rows, total=1, forms=()))
    app = _make_shell(fil_env)
    async with app.run_test(size=_COMPACT) as pilot:
        await _show(app, pilot, "AAA")
        narrow = _row_with(app, "A very long")
        assert "…" in narrow

        await pilot.resize_terminal(*_FULL)
        await pilot.pause()
        await pilot.pause()

        wide = _row_with(app, "A very long")
        assert len(wide.rstrip()) > len(narrow.rstrip())


# --- a second symbol and what it reads ------------------------------------------------


@pytest.mark.asyncio
async def test_a_symbol_without_filings_replaces_the_one_before_it(
    fil_env, world
) -> None:
    app = _make_shell(fil_env)
    async with app.run_test(size=_FULL) as pilot:
        await _show(app, pilot, "AAA")

        app.workspace.set_ticker("EMPTY")
        await _load(app, pilot)

        assert _has(app, no_data("SEC filings", "EMPTY"))
        assert not _has(app, "FIL AAA")

        app.workspace.set_ticker("AAA")
        await _load(app, pilot)

        assert _has(app, "FIL AAA")
        assert not _has(app, no_data("SEC filings", "EMPTY"))


@pytest.mark.asyncio
async def test_the_filings_are_read_once_for_a_symbol_and_again_only_on_reload(
    fil_env, world
) -> None:
    app = _make_shell(fil_env)
    async with app.run_test(size=_FULL) as pilot:
        view = await _show(app, pilot, "AAA")
        await _load(app, pilot)
        await _load(app, pilot)
        await pilot.press("n", "3", "down")
        await pilot.pause()
        await _load(app, pilot)

        assert world.calls.count("filings") == 1

        view.action_reload()
        await _load(app, pilot)

        assert world.calls.count("filings") == 2


@pytest.mark.asyncio
async def test_a_hidden_panel_reads_nothing_and_reads_once_when_shown(
    fil_env, world
) -> None:
    app = _make_shell(fil_env)
    async with app.run_test(size=_FULL) as pilot:
        view = await open_view(app, "fil", pilot)
        app.workspace.show("posture")
        await pilot.pause()
        assert not view.display

        app.workspace.set_ticker("AAA")
        await _load(app, pilot)
        assert "filings" not in world.calls

        app.workspace.show("fil")
        await pilot.pause()
        await _load(app, pilot)
        await _load(app, pilot)

        assert world.calls.count("filings") == 1
        assert _has(app, "FIL AAA")
