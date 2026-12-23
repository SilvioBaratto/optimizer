"""The TOP screen: the macro headlines by theme, and the article of the one chosen.

The shell runs under Textual's headless pilot with the in-memory readers of
``FakeMacroWorld``. A read starts as soon as the screen is shown, so the tests wait for
what they check instead of driving poll ticks. What each figure is spelled as is
decided by the pure model (``test_top_model.py``); here the question is that the lines
reach the screen, that the chips, the pages and the keys ask for the right read and that
a late answer is dropped.
"""

from __future__ import annotations

import datetime as dt
import threading
from typing import Any

import pytest
from _macro_fakes import FakeMacroWorld, make_headline
from _workspace_helpers import open_view, waited_until
from test_tui import _screen_lines
from test_tui_workspace import _make_shell, shell_env  # noqa: F401  (``top_env``)
from textual.pilot import Pilot

from fund import observe
from fund.tui import views as tui_views
from fund.tui._views.top import TopView
from fund.tui._views.top_article import TopArticle
from fund.tui.app import ShellApp

_FULL = (188, 48)
_COMPACT = (80, 24)
_NOW = dt.datetime(2026, 12, 12, 12, 0, tzinfo=dt.timezone.utc)
_ROWS = "#view-top #pick-rows"
_CHIPS = "#view-top #top-chips"
_CLICK_COLUMN = 3
_WAIT_SECONDS = 10.0
_CURVE_STORIES = 30


@pytest.fixture(autouse=True)
def _pinned_clock(monkeypatch: pytest.MonkeyPatch) -> None:
    """Fix the time the age of the fetch is measured against."""
    monkeypatch.setattr(TopView, "_now", lambda self: _NOW)


@pytest.fixture
def top_env(request):
    """The shell's isolated SQLite and in-memory LangGraph handles."""
    return request.getfixturevalue("shell_env")


@pytest.fixture
def world(monkeypatch: pytest.MonkeyPatch) -> FakeMacroWorld:
    """Thirty stories on the yield curve and one on credit, the newest first."""
    fake = FakeMacroWorld()
    fake.news = (
        make_headline(title="Credit spreads widen", themes=("credit_conditions",)),
        *(
            make_headline(title=f"Curve story {number:02d}")
            for number in range(_CURVE_STORIES)
        ),
    )
    fake.news_bodies = {row.news_id: f"Body of {row.title}." for row in fake.news}
    fake.install(monkeypatch)
    return fake


def _has(app: ShellApp, text: str) -> bool:
    return any(text in row for row in _screen_lines(app))


async def _shows(pilot: Pilot, app: ShellApp, text: str) -> None:
    await waited_until(pilot, lambda: _has(app, text), f"{text!r} on screen")


async def _open(app: ShellApp, pilot: Pilot) -> TopView:
    view = await open_view(app, "top", pilot)
    assert isinstance(view, TopView)
    await _shows(pilot, app, "Credit spreads widen")
    return view


async def _pick_theme(pilot: Pilot, app: ShellApp, word: str) -> None:
    """Click the chip that says ``word``."""
    line = next(row for row in _screen_lines(app) if f"  {word}" in row)
    chips = app.query_one(_CHIPS)
    y = _screen_lines(app).index(line) - chips.region.y
    x = line.index(f"  {word}") + 2 - chips.region.x
    await pilot.click(_CHIPS, offset=(x, y))


def test_the_top_key_builds_a_top_view() -> None:
    assert tui_views._VIEW_CLASSES["top"] is TopView


def test_the_screen_binds_paging_choosing_scrolling_and_reload() -> None:
    bound = {binding.key for binding in TopView.BINDINGS}

    assert bound == {
        "n",
        "p",
        "up",
        "down",
        "enter",
        "pageup",
        "pagedown",
        "home",
        "end",
        "r",
    }


@pytest.mark.asyncio
@pytest.mark.parametrize("size", [_FULL, _COMPACT])
async def test_the_headlines_are_listed_under_their_header(
    top_env, world, size
) -> None:
    app = _make_shell(top_env)
    async with app.run_test(size=size) as pilot:
        await _open(app, pilot)

        assert _has(app, "TOP  macro news  fetched 2026-12-12  age 5 h")
        assert _has(app, "● All")
        assert _has(app, "Business cycle")
        assert _has(app, "showing 1-25 of 31")
        assert _has(app, "press enter or click a headline")
        assert world.calls == ["macro_headlines"]


@pytest.mark.asyncio
async def test_no_news_says_so(top_env, world) -> None:
    world.news = ()
    app = _make_shell(top_env)
    async with app.run_test(size=_COMPACT) as pilot:
        await open_view(app, "top", pilot)

        await _shows(pilot, app, "no macro news stored yet")


@pytest.mark.asyncio
async def test_a_theme_filters_the_feed(top_env, world) -> None:
    app = _make_shell(top_env)
    async with app.run_test(size=_COMPACT) as pilot:
        await _open(app, pilot)

        await _pick_theme(pilot, app, "Credit")

        await _shows(pilot, app, "● Credit")
        await _shows(pilot, app, "showing 1-1 of 1")
        assert _has(app, "Credit spreads widen")
        assert not _has(app, "Curve story")


@pytest.mark.asyncio
async def test_a_theme_without_news_says_so(top_env, world) -> None:
    app = _make_shell(top_env)
    async with app.run_test(size=_COMPACT) as pilot:
        await _open(app, pilot)

        await _pick_theme(pilot, app, "Volatility")

        await _shows(pilot, app, "no macro news for this theme")
        assert not _has(app, "Credit spreads widen")
        await _pick_theme(pilot, app, "All")
        await _shows(pilot, app, "Credit spreads widen")


@pytest.mark.asyncio
async def test_paging_keeps_the_theme(top_env, world) -> None:
    app = _make_shell(top_env)
    async with app.run_test(size=_FULL) as pilot:
        await _open(app, pilot)
        await _pick_theme(pilot, app, "Yield curve")
        await _shows(pilot, app, "showing 1-25 of 30")

        await pilot.press("n")

        await _shows(pilot, app, "showing 26-30 of 30")
        assert _has(app, "● Yield curve")
        assert _has(app, "Curve story 29")
        await pilot.click("#view-top #top-previous")
        await _shows(pilot, app, "showing 1-25 of 30")
        await pilot.click("#view-top #top-next")
        await _shows(pilot, app, "showing 26-30 of 30")
        await pilot.press("p")
        await _shows(pilot, app, "showing 1-25 of 30")


@pytest.mark.asyncio
async def test_enter_shows_the_body(top_env, world) -> None:
    app = _make_shell(top_env)
    async with app.run_test(size=_COMPACT) as pilot:
        await _open(app, pilot)

        await pilot.press("down", "enter")

        await _shows(pilot, app, "Body of Curve story 00.")
        assert _has(app, "link  https://example.test/yields")


@pytest.mark.asyncio
async def test_a_click_on_a_headline_shows_its_body(top_env, world) -> None:
    app = _make_shell(top_env)
    async with app.run_test(size=_COMPACT) as pilot:
        await _open(app, pilot)

        await pilot.click(_ROWS, offset=(_CLICK_COLUMN, 2))

        await _shows(pilot, app, "Body of Curve story 01.")


@pytest.mark.asyncio
async def test_markup_in_a_title_is_literal(top_env, world) -> None:
    title = "[@click=app.quit]quit[/] [bold]loud"
    world.news = (make_headline(title=title),)
    app = _make_shell(top_env)
    async with app.run_test(size=_FULL) as pilot:
        await open_view(app, "top", pilot)
        await _shows(pilot, app, title)

        await pilot.press("enter")

        await _shows(pilot, app, "no text stored for this article")
        assert app.is_running


@pytest.mark.asyncio
async def test_the_page_keys_scroll_the_article(top_env, world) -> None:
    first = world.news[0]
    world.news_bodies[first.news_id] = "\n".join(f"line {n}" for n in range(60))
    app = _make_shell(top_env)
    async with app.run_test(size=_COMPACT) as pilot:
        await _open(app, pilot)
        await pilot.press("enter")
        await _shows(pilot, app, "line 0")

        await pilot.press("end")
        await _shows(pilot, app, "line 59")
        await pilot.press("pageup")
        await waited_until(
            pilot, lambda: not _has(app, "line 59"), "a page up from the end"
        )
        await pilot.press("home")
        await _shows(pilot, app, "Credit spreads widen")
        await pilot.press("pagedown")
        await waited_until(
            pilot, lambda: not _has(app, "example.test"), "a page down from the top"
        )


@pytest.mark.asyncio
async def test_a_late_body_is_dropped(top_env, world, monkeypatch) -> None:
    release, delivered = threading.Event(), []
    read_body, apply_body = observe.macro_article_body, TopArticle._apply
    first = world.news[0].news_id

    def _held_back(session: Any, news_id: Any) -> Any:
        if news_id == first:
            release.wait(_WAIT_SECONDS)
        return read_body(session, news_id)

    def _noted(pane: TopArticle, answer: Any) -> None:
        apply_body(pane, answer)
        delivered.append(answer.identity.detail_key)

    monkeypatch.setattr(observe, "macro_article_body", _held_back)
    monkeypatch.setattr(TopArticle, "_apply", _noted)
    app = _make_shell(top_env)
    async with app.run_test(size=_COMPACT) as pilot:
        await _open(app, pilot)
        await pilot.press("enter", "down", "enter")
        await _shows(pilot, app, "Body of Curve story 00.")

        release.set()
        await waited_until(pilot, lambda: first in delivered, "the late body")

        assert _has(app, "Body of Curve story 00.")
        assert not _has(app, "Body of Credit spreads widen.")


@pytest.mark.asyncio
async def test_a_failed_body_says_so_and_keeps_the_list(top_env, world) -> None:
    world.errors["macro_body"] = RuntimeError("db.internal refused")
    app = _make_shell(top_env)
    async with app.run_test(size=_COMPACT) as pilot:
        await _open(app, pilot)

        await pilot.press("enter")

        await _shows(pilot, app, "could not read the article")
        assert _has(app, "Curve story 00")
        assert not _has(app, "db.internal")


@pytest.mark.asyncio
async def test_a_failed_read_says_so_and_reload_reads_again(top_env, world) -> None:
    world.errors["macro_headlines"] = RuntimeError("db.internal refused")
    app = _make_shell(top_env)
    async with app.run_test(size=_COMPACT) as pilot:
        await open_view(app, "top", pilot)
        await _shows(pilot, app, "could not read the macro news")
        assert not _has(app, "db.internal")

        del world.errors["macro_headlines"]
        await pilot.press("r")

        await _shows(pilot, app, "Credit spreads widen")


@pytest.mark.asyncio
async def test_a_late_list_of_a_left_theme_is_not_shown(
    top_env, world, monkeypatch
) -> None:
    release = threading.Event()
    read_feed = observe.macro_headlines

    def _held_back(session: Any, theme: str | None) -> Any:
        if theme == "credit_conditions":
            release.wait(_WAIT_SECONDS)
        return read_feed(session, theme)

    monkeypatch.setattr(observe, "macro_headlines", _held_back)
    app = _make_shell(top_env)
    async with app.run_test(size=_FULL) as pilot:
        await _open(app, pilot)
        await _pick_theme(pilot, app, "Credit")
        await _shows(pilot, app, "reading the macro news")
        await _pick_theme(pilot, app, "Volatility")
        release.set()

        await _shows(pilot, app, "no macro news for this theme")
        assert not _has(app, "Credit spreads widen")


@pytest.mark.asyncio
async def test_a_failed_reload_keeps_the_last_read(top_env, world) -> None:
    app = _make_shell(top_env)
    async with app.run_test(size=_COMPACT) as pilot:
        await _open(app, pilot)
        world.errors["macro_headlines"] = RuntimeError("db.internal refused")

        await pilot.press("r")

        await _shows(pilot, app, "could not refresh the macro news")
        assert _has(app, "Credit spreads widen")
        assert not _has(app, "db.internal")


@pytest.mark.asyncio
async def test_reload_returns_to_the_first_page_and_forgets_the_choice(
    top_env, world
) -> None:
    app = _make_shell(top_env)
    async with app.run_test(size=_FULL) as pilot:
        await _open(app, pilot)
        await pilot.press("enter")
        await _shows(pilot, app, "Body of Credit spreads widen.")
        await pilot.press("n")
        await _shows(pilot, app, "showing 26-31 of 31")

        await pilot.press("r")

        await _shows(pilot, app, "showing 1-25 of 31")
        assert not _has(app, "Body of Credit")
        assert world.calls.count("macro_headlines") == 2
