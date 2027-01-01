"""The menu bar: a button per group of functions and a Layout menu, by the command bar.

The bar runs inside the real shell over an empty SQLite database. A click on a button
opens one shared popup list under it; choosing a row posts a message the shell answers,
and the popup closes on a choice, ``Escape``, a click elsewhere or a loss of focus.
Below 80 columns the groups collapse into one ``Menu`` button. Layout choices go
through the same path as the header selector, which stays in step.
"""

from __future__ import annotations

from typing import ClassVar

import pytest
from _workspace_helpers import (
    POPUP_FIRST_ROW,
    POPUP_ROW_COLUMN,
    open_view,
    pick_from_menu,
)
from test_tui import _screen_lines
from test_tui_workspace import shell_env  # noqa: F401  (used by ``menu_env``)
from textual.binding import Binding, BindingType
from textual.pilot import Pilot
from textual.widgets import Button, Input, OptionList, Select

from fund.tui import views as tui_views
from fund.tui._mixins.workspace import LAYOUT_OPTIONS
from fund.tui.app import ShellApp
from fund.tui.workspace import (
    GROUPS,
    LEGACY_KEYS,
    Arrangement,
    CommandBar,
    FunctionSpec,
    functions_by_group,
    parse_command,
    suggest_functions,
)
from fund.tui.workspace.menubar import COLLAPSE_BELOW_WIDTH, MenuBar

_SIZE = (120, 40)
# Narrow enough to fold the menu and tall enough to show the whole folded list.
_TALL_FOLDED_SIZE = (COLLAPSE_BELOW_WIDTH - 1, 48)
_WIDE = (200, 50)
_ARROW = " ▾"


@pytest.fixture
def menu_env(request):
    """The shell's isolated SQLite and in-memory LangGraph handles."""
    return request.getfixturevalue("shell_env")


def _shell(env, shell_class: type[ShellApp] = ShellApp) -> ShellApp:
    return shell_class(
        session_factory=env.get_session,
        persistence=env.persistence,
        model_factory=lambda: None,
        poll_interval=30.0,
    )


def _menu(app: ShellApp) -> MenuBar:
    return app.query_one(MenuBar)


def _popup(app: ShellApp) -> OptionList:
    return app.query_one("#menu-popup", OptionList)


def _button(app: ShellApp, name: str) -> Button:
    return app.query_one(f"#menu-{name.lower()}", Button)


def _shown_labels(app: ShellApp) -> list[str]:
    """The labels of the buttons on screen, without the arrow."""
    return [
        str(button.label).removesuffix(_ARROW)
        for button in _menu(app).query(Button)
        if button.display
    ]


def _rows(app: ShellApp) -> list[str]:
    return [str(option.prompt) for option in _popup(app).options]


def _function_rows(group: str) -> list[str]:
    return [
        f"{function.code}  {function.title}" for function in functions_by_group()[group]
    ]


def _layout_rows() -> list[str]:
    labels = [label for label, _arrangement in LAYOUT_OPTIONS]
    return [*labels, "Save layout...", "Open layout..."]


async def _open(pilot: Pilot, name: str) -> None:
    await pilot.click(f"#menu-{name.lower()}")
    await pilot.pause()


async def _pick_row(pilot: Pilot, index: int) -> None:
    """Click row ``index`` of the popup (rows are one line each)."""
    await pilot.click("#menu-popup", offset=(POPUP_ROW_COLUMN, index + POPUP_FIRST_ROW))
    await pilot.pause()


# --- what the bar lists --------------------------------------------------------


@pytest.mark.asyncio
async def test_menu_lists_groups_that_have_functions(menu_env) -> None:
    app = _shell(menu_env)
    async with app.run_test(size=_SIZE) as pilot:
        await pilot.pause()

        with_functions = list(functions_by_group())
        assert _shown_labels(app) == [*with_functions, "Layout"]
        assert "Fund" in with_functions
        assert "Admin" in with_functions
        for group in GROUPS:
            if group not in with_functions:
                assert not app.query(f"#menu-{group.lower()}")
        assert all(
            str(button.label).endswith(_ARROW) for button in _menu(app).query(Button)
        )


@pytest.mark.asyncio
async def test_a_group_button_lists_its_functions_as_code_and_title(menu_env) -> None:
    app = _shell(menu_env)
    async with app.run_test(size=_SIZE) as pilot:
        await pilot.pause()

        for group in functions_by_group():
            await _open(pilot, group)
            assert _popup(app).display
            assert _rows(app) == _function_rows(group)
            await pilot.press("escape")
            await pilot.pause()


@pytest.mark.asyncio
async def test_gp_is_in_the_markets_menu_and_the_command_bar_finds_it(menu_env) -> None:
    app = _shell(menu_env)
    async with app.run_test(size=_SIZE) as pilot:
        await pilot.pause()

        assert _shown_labels(app)[0] == "Markets"
        await _open(pilot, "Markets")
        assert _rows(app)[0] == "GP  Price chart"
        await pilot.press("escape")
        await pilot.pause()

    for typed in ("GP", "gp", "pri", "price"):
        suggested = suggest_functions(typed)
        assert [function.key for function in suggested] == ["gp"], typed
    parsed = parse_command("GP abc.l")
    assert parsed.function is not None
    assert (parsed.function.key, parsed.query) == ("gp", "abc.l")


@pytest.mark.asyncio
async def test_the_instrument_screens_follow_gp_in_the_markets_menu(menu_env) -> None:
    app = _shell(menu_env)
    async with app.run_test(size=_SIZE) as pilot:
        await pilot.pause()

        await _open(pilot, "Markets")
        assert _rows(app) == [
            "GP  Price chart",
            "SEC  Security",
            "DES  Description",
            "FA  Financials",
            "ANR  Analysts",
            "HDS  Holders",
            "INS  Insiders",
            "OMON  Options",
            "FIL  Filings",
            "N  News",
            "EVT  Events",
            "HOLD  Holdings",
            "MIX  Exposure",
        ]
        await pilot.press("escape")
        await pilot.pause()


@pytest.mark.asyncio
async def test_the_macro_menu_follows_markets_and_lists_the_market_wide_screens(
    menu_env,
) -> None:
    app = _shell(menu_env)
    async with app.run_test(size=_SIZE) as pilot:
        await pilot.pause()

        assert _shown_labels(app)[:2] == ["Markets", "Macro"]
        await _open(pilot, "Macro")
        assert _rows(app) == [
            "ECO  Economy",
            "FX  Currencies",
            "MKTS  Market summary",
            "TOP  Macro news",
            "CAL  Calendars",
        ]
        await pilot.press("escape")
        await pilot.pause()


@pytest.mark.asyncio
async def test_tickets_closes_the_fund_menu(menu_env) -> None:
    app = _shell(menu_env)
    async with app.run_test(size=_SIZE) as pilot:
        await pilot.pause()

        await _open(pilot, "Fund")
        assert _rows(app)[-1] == "TICKETS  Tickets"
        await pilot.press("escape")
        await pilot.pause()


@pytest.mark.asyncio
@pytest.mark.parametrize("group", ["Markets", "Macro"])
async def test_a_long_group_menu_fits_an_80_by_24_terminal_without_scrolling(
    menu_env, group
) -> None:
    app = _shell(menu_env)
    async with app.run_test(size=(80, 24)) as pilot:
        await pilot.pause()

        await _open(pilot, group)

        popup = _popup(app)
        assert popup.max_scroll_y == 0
        assert popup.region.height == len(_rows(app)) + 2
        assert app.screen.region.contains_region(popup.region)
        await pilot.press("escape")
        await pilot.pause()


@pytest.mark.parametrize(
    ("typed", "key", "query"),
    [
        ("FA nvda", "fa", "nvda"),
        ("nvda fa", "fa", "nvda"),
        ("sec eni.mi", "sec", "eni.mi"),
        ("DES AAPL", "des", "AAPL"),
        ("Analysts msft", "anr", "msft"),
        ("HDS aapl", "hds", "aapl"),
        ("N aapl", "n", "aapl"),
        ("eni.mi insiders", "ins", "eni.mi"),
        ("OMON nvda", "omon", "nvda"),
        ("fil nvda", "fil", "nvda"),
        ("EVT msft", "evt", "msft"),
        ("CAL", "cal", ""),
        ("HOLD vwce.de", "hold", "vwce.de"),
        ("vwce.de mix", "mix", "vwce.de"),
        ("Exposure VWCE.DE", "mix", "VWCE.DE"),
        ("TICKETS", "tickets", ""),
        ("ECO", "eco", ""),
        ("economy", "eco", ""),
        ("FX", "fx", ""),
        ("currencies", "fx", ""),
        ("mkts", "mkts", ""),
        ("TOP", "top", ""),
    ],
)
def test_the_command_bar_opens_an_instrument_screen_on_a_symbol(
    typed: str, key: str, query: str
) -> None:
    parsed = parse_command(typed)

    assert parsed.function is not None
    assert (parsed.function.key, parsed.query) == (key, query)


@pytest.mark.parametrize(
    ("typed", "keys"),
    [
        ("fin", ["fa"]),
        ("sec", ["sec"]),
        ("anal", ["anr", "port"]),
        ("descr", ["des"]),
        ("holders", ["hds"]),
        ("insid", ["ins"]),
        ("opti", ["omon", "opt"]),
        ("filin", ["fil"]),
        ("news", ["n", "top"]),
        ("event", ["evt"]),
        ("econ", ["eco"]),
        ("curren", ["fx"]),
        ("market s", ["mkts"]),
        ("macro", ["top"]),
        ("calend", ["cal"]),
        ("holdin", ["hold"]),
        ("expos", ["mix"]),
        ("ticke", ["tickets"]),
    ],
)
def test_the_command_bar_suggests_an_instrument_screen_from_a_few_letters(
    typed: str, keys: list[str]
) -> None:
    assert [function.key for function in suggest_functions(typed)] == keys


@pytest.mark.asyncio
async def test_research_group_now_has_a_menu(menu_env) -> None:
    app = _shell(menu_env)
    async with app.run_test(size=_SIZE) as pilot:
        await pilot.pause()

        assert "Research" in _shown_labels(app)
        await _open(pilot, "Research")
        assert _rows(app) == ["TABLE  Tables"]
        assert [f.key for f in functions_by_group()["Research"]] == ["table"]
        await pilot.press("escape")
        await pilot.pause()

    assert [function.key for function in suggest_functions("tabl")] == ["table"]
    parsed = parse_command("TABLE")
    assert parsed.function is not None
    assert parsed.function.key == "table"


@pytest.mark.asyncio
async def test_the_popup_opens_under_the_clicked_button(menu_env) -> None:
    app = _shell(menu_env)
    async with app.run_test(size=_SIZE) as pilot:
        await pilot.pause()

        for name in (*functions_by_group(), "Layout"):
            await _open(pilot, name)
            button = _button(app, name)
            assert _popup(app).region.x == button.region.x
            assert _popup(app).region.y == button.region.bottom
            await pilot.press("escape")
            await pilot.pause()


# --- choosing a function -------------------------------------------------------


@pytest.mark.asyncio
async def test_choosing_a_function_in_the_menu_opens_and_focuses_it(menu_env) -> None:
    app = _shell(menu_env)
    async with app.run_test(size=_SIZE) as pilot:
        await pilot.pause()
        target = functions_by_group()["Fund"][2]
        assert target.key != app.workspace.active_key

        await _open(pilot, "Fund")
        await _pick_row(pilot, 2)

        assert app.workspace.active_key == target.key
        assert not _popup(app).display
        focused = app.focused
        assert focused is not None
        assert app.workspace.view(target.key) in focused.ancestors_with_self


@pytest.mark.asyncio
async def test_arrow_keys_and_enter_choose_in_the_popup(menu_env) -> None:
    app = _shell(menu_env)
    async with app.run_test(size=_SIZE) as pilot:
        await pilot.pause()
        target = functions_by_group()["Fund"][1]

        _button(app, "Fund").focus()
        await pilot.press("enter")
        await pilot.pause()
        assert _popup(app).display
        assert app.focused is _popup(app)
        await pilot.press("down", "enter")
        await pilot.pause()

        assert app.workspace.active_key == target.key
        assert not _popup(app).display


@pytest.mark.asyncio
async def test_a_choice_posts_the_function_it_names(menu_env) -> None:
    chosen: list[FunctionSpec] = []

    class Recording(ShellApp):
        def on_menu_bar_function_chosen(self, message: MenuBar.FunctionChosen) -> None:
            chosen.append(message.spec)

    app = _shell(menu_env, Recording)
    async with app.run_test(size=_SIZE) as pilot:
        await pilot.pause()
        await _open(pilot, "Admin")
        await _pick_row(pilot, 0)

        assert chosen == [functions_by_group()["Admin"][0]]


# --- closing without a choice --------------------------------------------------


@pytest.mark.asyncio
async def test_escape_closes_the_popup_and_returns_focus(menu_env) -> None:
    app = _shell(menu_env)
    async with app.run_test(size=_SIZE) as pilot:
        await pilot.pause()
        app.workspace.view("posture").focus_primary()
        await pilot.pause()
        before = app.focused
        assert before is not None
        active = app.workspace.active_key

        await _open(pilot, "Fund")
        assert _popup(app).display
        await pilot.press("escape")
        await pilot.pause()

        assert not _popup(app).display
        assert app.focused is before
        assert app.workspace.active_key == active


@pytest.mark.asyncio
async def test_a_second_click_on_the_same_button_closes_the_popup(menu_env) -> None:
    app = _shell(menu_env)
    async with app.run_test(size=_SIZE) as pilot:
        await pilot.pause()
        app.workspace.view("posture").focus_primary()
        await pilot.pause()
        before = app.focused

        await _open(pilot, "Fund")
        assert _popup(app).display
        await _open(pilot, "Fund")

        assert not _popup(app).display
        assert app.focused is before


@pytest.mark.asyncio
async def test_a_second_press_straight_after_the_first_still_closes_the_popup(
    menu_env,
) -> None:
    app = _shell(menu_env)
    async with app.run_test(size=_SIZE) as pilot:
        await pilot.pause()
        title = _button(app, "Fund")

        # Both presses run in one turn of the loop, so no timer can fire between them:
        # a title that ignored a press during a flash would drop the second one on any
        # machine, not only a slow one.
        title.action_press()
        title.action_press()
        await pilot.pause()

        assert not _popup(app).display


@pytest.mark.asyncio
async def test_only_one_popup_is_open_at_a_time(menu_env) -> None:
    app = _shell(menu_env)
    async with app.run_test(size=_SIZE) as pilot:
        await pilot.pause()

        await _open(pilot, "Fund")
        first_rows = _rows(app)
        await _open(pilot, "Layout")

        assert len(app.query("#menu-popup")) == 1
        assert _popup(app).display
        assert _rows(app) == _layout_rows()
        assert _rows(app) != first_rows
        await pilot.press("escape")
        await pilot.pause()
        assert not _popup(app).display


@pytest.mark.asyncio
async def test_a_click_elsewhere_closes_the_popup(menu_env) -> None:
    app = _shell(menu_env)
    async with app.run_test(size=_SIZE) as pilot:
        await pilot.pause()
        app.workspace.view("posture").focus_primary()
        await pilot.pause()
        before = app.focused

        await _open(pilot, "Fund")
        assert _popup(app).display
        await pilot.click("#hdr-mode")
        await pilot.pause()

        assert not _popup(app).display
        assert app.focused is before


@pytest.mark.asyncio
async def test_losing_focus_closes_the_popup_without_choosing(menu_env) -> None:
    app = _shell(menu_env)
    async with app.run_test(size=_SIZE) as pilot:
        await pilot.pause()
        active = app.workspace.active_key

        await _open(pilot, "Fund")
        assert _popup(app).display
        app.query_one("#cmd-input", Input).focus()
        await pilot.pause()

        assert not _popup(app).display
        assert app.focused is app.query_one("#cmd-input", Input)
        assert app.workspace.active_key == active


@pytest.mark.asyncio
async def test_letters_typed_in_the_popup_do_not_reach_the_app_keys(menu_env) -> None:
    app = _shell(menu_env)
    async with app.run_test(size=_SIZE) as pilot:
        await pilot.pause()

        await _open(pilot, "Fund")
        await pilot.press("slash", "question_mark", "k")
        await pilot.pause()

        assert _popup(app).display
        assert len(app.screen_stack) == 1
        assert app.focused is _popup(app)


@pytest.mark.asyncio
async def test_escape_on_a_focused_button_keeps_its_meaning(menu_env) -> None:
    pressed: list[str] = []

    class Probe(ShellApp):
        BINDINGS: ClassVar[list[BindingType]] = [Binding("escape", "probe", "Probe")]

        def action_probe(self) -> None:
            pressed.append("escape")

    app = _shell(menu_env, Probe)
    async with app.run_test(size=_SIZE) as pilot:
        await pilot.pause()

        _button(app, "Fund").focus()
        await pilot.press("escape")
        await pilot.pause()

        assert pressed == ["escape"]


# --- the Layout menu -----------------------------------------------------------


@pytest.mark.asyncio
async def test_the_layout_menu_lists_the_arrangements_and_the_two_saves(
    menu_env,
) -> None:
    app = _shell(menu_env)
    async with app.run_test(size=_SIZE) as pilot:
        await pilot.pause()

        await _open(pilot, "Layout")

        assert _rows(app) == _layout_rows()
        assert _rows(app)[:4] == [label for label, _arrangement in LAYOUT_OPTIONS]


@pytest.mark.asyncio
async def test_layout_menu_changes_the_arrangement(menu_env) -> None:
    app = _shell(menu_env)
    async with app.run_test(size=_SIZE) as pilot:
        await pilot.pause()
        assert app.workspace.visible_keys() == ("posture",)

        await _open(pilot, "Layout")
        await _pick_row(pilot, 1)

        assert app.workspace.snapshot().arrangement is Arrangement.SIDE_BY_SIDE
        assert len(app.workspace.visible_keys()) == 2
        assert not _popup(app).display


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("row", "arrangement"),
    list(enumerate(arrangement for _label, arrangement in LAYOUT_OPTIONS)),
)
async def test_the_layout_menu_keeps_the_header_selector_in_sync(
    menu_env, row, arrangement
) -> None:
    app = _shell(menu_env)
    async with app.run_test(size=_WIDE) as pilot:
        await pilot.pause()
        # Start from another arrangement so the choice is a change in every case.
        other = (
            Arrangement.STACKED if arrangement is Arrangement.ONE else Arrangement.ONE
        )
        app.query_one("#hdr-layout", Select).value = other
        await pilot.pause()

        await _open(pilot, "Layout")
        await _pick_row(pilot, row)

        assert app.workspace.snapshot().arrangement is arrangement
        assert app.query_one("#hdr-layout", Select).value is arrangement
        # The selector keeps working after the menu moved it.
        app.query_one("#hdr-layout", Select).value = other
        await pilot.pause()
        assert app.workspace.snapshot().arrangement is other


@pytest.mark.asyncio
async def test_a_layout_choice_the_terminal_cannot_show_is_remembered(menu_env) -> None:
    app = _shell(menu_env)
    async with app.run_test(size=_SIZE) as pilot:
        await pilot.pause()

        await _open(pilot, "Layout")
        await _pick_row(pilot, 3)

        # 120x40 is too small for four panels: the request stays, fewer panels show.
        assert app.workspace.snapshot().arrangement is Arrangement.FOUR
        assert app.query_one("#hdr-layout", Select).value is Arrangement.FOUR
        assert len(app.workspace.visible_keys()) < 4


@pytest.mark.asyncio
async def test_the_titles_drop_their_arrows_below_92_columns(menu_env) -> None:
    app = _shell(menu_env)
    async with app.run_test(size=(91, 24)) as pilot:
        await pilot.pause()
        titles = [button for button in _menu(app).query(Button) if button.display]
        assert not any(str(button.label).endswith(_ARROW) for button in titles)

        await pilot.resize_terminal(92, 24)
        await pilot.pause()

        assert all(str(button.label).endswith(_ARROW) for button in titles)


# --- the collapsed menu --------------------------------------------------------


@pytest.mark.asyncio
async def test_menu_collapses_below_eighty_columns(menu_env) -> None:
    app = _shell(menu_env)
    async with app.run_test(size=(COLLAPSE_BELOW_WIDTH - 1, 24)) as pilot:
        await pilot.pause()

        assert _shown_labels(app) == ["Menu", "Layout"]

        await _open(pilot, "Menu")
        rows = _rows(app)
        groups = functions_by_group()
        assert [row for row in rows if row in groups] == list(groups)
        for group in groups:
            at = rows.index(group)
            assert rows[at + 1 : at + 1 + len(groups[group])] == _function_rows(group)
        for option in _popup(app).options:
            assert option.disabled == (str(option.prompt) in groups)


@pytest.mark.asyncio
async def test_a_heading_in_the_collapsed_menu_cannot_be_chosen(menu_env) -> None:
    app = _shell(menu_env)
    async with app.run_test(size=(70, 24)) as pilot:
        await pilot.pause()
        first_group = next(iter(functions_by_group()))
        first_function = functions_by_group()[first_group][0]

        await _open(pilot, "Menu")
        # The cursor starts on the first function, never on the heading above it.
        assert _popup(app).highlighted == 1
        await pilot.press("enter")
        await pilot.pause()
        assert app.workspace.active_key == first_function.key


@pytest.mark.asyncio
async def test_the_cursor_skips_the_headings_of_the_collapsed_menu(menu_env) -> None:
    app = _shell(menu_env)
    async with app.run_test(size=(70, 24)) as pilot:
        await pilot.pause()
        await _open(pilot, "Menu")
        rows = _rows(app)
        headings = {rows.index(group) for group in functions_by_group()}

        visited = []
        for _ in rows:
            visited.append(_popup(app).highlighted)
            await pilot.press("down")

        assert headings.isdisjoint(visited)
        assert len(set(visited)) == len(rows) - len(headings)


@pytest.mark.asyncio
async def test_a_function_chosen_in_the_collapsed_menu_opens(menu_env) -> None:
    app = _shell(menu_env)
    async with app.run_test(size=_TALL_FOLDED_SIZE) as pilot:
        await pilot.pause()
        target = functions_by_group()["Admin"][0]

        await _open(pilot, "Menu")
        index = _rows(app).index(f"{target.code}  {target.title}")
        await _pick_row(pilot, index)

        assert app.workspace.active_key == target.key


@pytest.mark.asyncio
async def test_the_collapsed_menu_lists_every_function_without_scrolling(
    menu_env,
) -> None:
    app = _shell(menu_env)
    async with app.run_test(size=_TALL_FOLDED_SIZE) as pilot:
        await pilot.pause()

        await _open(pilot, "Menu")

        popup = _popup(app)
        assert popup.max_scroll_y == 0
        assert popup.region.height == len(_rows(app)) + 2
        assert app.screen.region.contains_region(popup.region)


@pytest.mark.asyncio
async def test_the_collapsed_menu_of_a_short_terminal_scrolls_to_its_last_function(
    menu_env,
) -> None:
    app = _shell(menu_env)
    async with app.run_test(size=(70, 24)) as pilot:
        await pilot.pause()

        await _open(pilot, "Menu")

        popup = _popup(app)
        assert app.screen.region.contains_region(popup.region)
        assert popup.max_scroll_y > 0
        await pilot.press("end")
        await pilot.pause()
        last = list(functions_by_group().values())[-1][-1]
        assert popup.highlighted == len(_rows(app)) - 1
        assert _rows(app)[-1] == f"{last.code}  {last.title}"
        assert popup.scroll_y == popup.max_scroll_y
        await pilot.press("enter")
        await pilot.pause()
        assert app.workspace.active_key == last.key


@pytest.mark.asyncio
async def test_the_menu_collapses_and_restores_on_resize(menu_env) -> None:
    app = _shell(menu_env)
    async with app.run_test(size=_SIZE) as pilot:
        await pilot.pause()
        expanded = [*functions_by_group(), "Layout"]
        assert _shown_labels(app) == expanded

        await _open(pilot, "Fund")
        await pilot.resize_terminal(COLLAPSE_BELOW_WIDTH - 1, 24)
        await pilot.pause()
        assert _shown_labels(app) == ["Menu", "Layout"]
        assert not _popup(app).display

        await pilot.resize_terminal(COLLAPSE_BELOW_WIDTH, 24)
        await pilot.pause()
        assert _shown_labels(app) == expanded


# --- the shared row ------------------------------------------------------------


@pytest.mark.asyncio
async def test_the_menu_and_the_command_bar_share_one_row_at_80_by_24(menu_env) -> None:
    app = _shell(menu_env)
    async with app.run_test(size=(80, 24)) as pilot:
        await pilot.pause()

        nav = app.query_one("#shell-nav")
        header = app.query_one("#shell-header")
        assert nav.region.height == 1
        assert nav.region.y == header.region.y + 1
        assert _menu(app).region.y == nav.region.y
        assert app.query_one(CommandBar).region.y == nav.region.y
        assert app.query_one("#shell-body").region.y == nav.region.y + 1
        row = _screen_lines(app)[nav.region.y]
        for label in (*functions_by_group(), "Layout"):
            assert label in row
        assert "Command" in row
        assert app.query_one("#cmd-input", Input).region.width >= 20


# --- the menu is the way to every view ------------------------------------------


@pytest.mark.asyncio
@pytest.mark.parametrize("size", [(80, 24), (140, 40)])
async def test_no_sidebar_remains(menu_env, size) -> None:
    app = _shell(menu_env)
    async with app.run_test(size=size) as pilot:
        await pilot.pause()

        assert not app.query("#sidebar")
        nav_ids = [w.id for w in app.query("*") if (w.id or "").startswith("nav-")]
        assert nav_ids == []
    assert not hasattr(tui_views, "RAIL_LABELS")
    assert "RAIL_LABELS" not in tui_views.__all__


@pytest.mark.asyncio
@pytest.mark.parametrize("key", LEGACY_KEYS)
async def test_each_view_is_reachable_through_the_menu(menu_env, key) -> None:
    app = _shell(menu_env)
    async with app.run_test(size=_SIZE) as pilot:
        await pilot.pause()
        # Start on another view so choosing `key` is a change in every case.
        await open_view(app, "audit" if key != "audit" else "ask", pilot)

        view = await pick_from_menu(app, key, pilot)

        assert app.workspace.active_key == key
        assert view.display
        assert not _popup(app).display


@pytest.mark.asyncio
async def test_a_view_opens_with_the_keyboard_alone(menu_env) -> None:
    app = _shell(menu_env)
    async with app.run_test(size=_SIZE) as pilot:
        await pilot.pause()
        target = functions_by_group()["Fund"][2]

        app.focus_navigation()
        await pilot.pause()
        assert app.focused is _button(app, "Markets")
        await pilot.press("tab")
        await pilot.pause()
        assert app.focused is _button(app, "Macro")
        await pilot.press("tab")
        await pilot.pause()
        assert app.focused is _button(app, "Research")
        await pilot.press("tab")
        await pilot.pause()
        assert app.focused is _button(app, "Analytics")
        await pilot.press("tab")
        await pilot.pause()
        assert app.focused is _button(app, "Fund")
        await pilot.press("tab")
        await pilot.pause()
        assert app.focused is _button(app, "Admin")
        await pilot.press("shift+tab")
        await pilot.pause()
        assert app.focused is _button(app, "Fund")

        await pilot.press("enter")
        await pilot.pause()
        assert app.focused is _popup(app)
        await pilot.press("down", "down", "enter")
        await pilot.pause()

        assert app.workspace.active_key == target.key
        focused = app.focused
        assert focused is not None
        assert app.workspace.view(target.key) in focused.ancestors_with_self


@pytest.mark.asyncio
async def test_navigation_focus_lands_on_the_menu_title_while_it_is_folded(
    menu_env,
) -> None:
    app = _shell(menu_env)
    async with app.run_test(size=(COLLAPSE_BELOW_WIDTH - 1, 24)) as pilot:
        await pilot.pause()

        app.focus_navigation()
        await pilot.pause()

        assert app.focused is _button(app, "Menu")


@pytest.mark.asyncio
async def test_a_resize_across_eighty_columns_folds_the_menu_and_refits_the_panels(
    menu_env,
) -> None:
    app = _shell(menu_env)
    async with app.run_test(size=(120, 30)) as pilot:
        await pilot.pause()
        await _open(pilot, "Layout")
        await _pick_row(pilot, 1)
        expanded = [*functions_by_group(), "Layout"]
        assert _shown_labels(app) == expanded
        assert len(app.workspace.visible_keys()) == 2

        await pilot.resize_terminal(COLLAPSE_BELOW_WIDTH - 1, 30)
        await pilot.pause()
        assert _shown_labels(app) == ["Menu", "Layout"]
        assert len(app.workspace.visible_keys()) == 1
        assert app.workspace.snapshot().arrangement is Arrangement.SIDE_BY_SIDE

        await pilot.resize_terminal(120, 30)
        await pilot.pause()
        assert _shown_labels(app) == expanded
        assert len(app.workspace.visible_keys()) == 2
