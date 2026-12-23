"""The N screen: a listing's stored headlines and the article of the one chosen.

The shell runs under Textual's headless pilot with the in-memory readers of
``FakeStoredWorld``, and a poll tick is driven by hand so a test decides when a read
starts and when its answer is painted. What each figure is spelled as is decided by the
pure model (``test_news_model.py``); here the question is that the right lines reach the
screen, at 80x24 as well as at the full size, that the article is read only when a
headline is chosen and never replaces a newer choice, that a stored article is drawn as
literal text, and that a click on a chip links the workspace.
"""

from __future__ import annotations

import dataclasses
import datetime as dt
import threading

import pytest
from _stored_fakes import (
    FakeStoredWorld,
    make_empty_news_feed,
    make_news_article,
    make_news_feed,
)
from _workspace_helpers import open_view, scrolled_until
from portopt_db.stored_views import NEWS_LIMIT, NewsItem, Sibling
from test_tui import _screen_lines
from test_tui_workspace import _make_shell, shell_env  # noqa: F401  (``news_env``)
from textual.pilot import Pilot
from textual.widgets import Button

from fund import observe
from fund.text_safety import MAX_MESSAGE_CHARS
from fund.tui import views as tui_views
from fund.tui._views.instrument_text import delisted_banner, no_data
from fund.tui._views.news import NewsView
from fund.tui._views.news_model import news_header, news_list
from fund.tui._views.stored_text import LINE_WIDTH, layout_width
from fund.tui.app import ShellApp

_FULL = (188, 48)
_COMPACT = (80, 24)
_COLUMNS = 80
_DELISTED_ON = dt.date(2026, 6, 30)
_NOW = dt.datetime(2026, 12, 12, 11, 0, tzinfo=dt.timezone.utc)
_FIVE_DAYS_LATER = dt.datetime(2026, 12, 17, 7, 0, tzinfo=dt.timezone.utc)
_FETCHED = dt.datetime(2026, 12, 12, 7, 0)
_PUBLISHED = dt.datetime(2026, 12, 11, 9, 30, tzinfo=dt.timezone.utc)
_TOTAL = 262
_SHOWN_ROWS = 6
_LAST_ROW = 24
_NEXT = "#n-next"
_PREVIOUS = "#n-previous"
_PAGER = "#n-pager"
_NOTE = "#instrument-detail-note"
_ARTICLE = "#n-article"
_BUTTON_LIT_SECONDS = 0.3
_THE_ARTICLE_SENTENCE = "could not read the article; press Reload (r)"
_NOTHING_CHOSEN = "press enter or click a headline to read the article"
# Each would raise or attach an action if a chip were read as markup.
_HOSTILE_SYMBOLS = ("[/b]", "[@click=quit]x", "[red]x")


@pytest.fixture(autouse=True)
def _pinned_clock(monkeypatch: pytest.MonkeyPatch) -> None:
    """Fix the time the age of the fetch is measured against."""
    monkeypatch.setattr(NewsView, "_now", lambda self: _NOW)


@pytest.fixture
def news_env(request):
    """The shell's isolated SQLite and in-memory LangGraph handles."""
    return request.getfixturevalue("shell_env")


def _uuid(label: str, number: int) -> str:
    return f"{label}-uuid-{number}"


def _headlines(label: str, count: int) -> tuple[NewsItem, ...]:
    return tuple(
        NewsItem(
            _uuid(label, number),
            _PUBLISHED - dt.timedelta(hours=number),
            "Reuters",
            f"{label} headline {number}",
            f"https://example.com/{label}/{number}",
            True,
        )
        for number in range(count)
    )


def _add_news(world: FakeStoredWorld, symbol: str, count: int, **overrides) -> None:
    """Store ``count`` headlines for ``symbol``, each with a body that names itself."""
    listing = world.instruments[symbol]
    rows = _headlines(symbol, count)
    fields = {
        "articles": rows,
        "total": count,
        "fetched_at": _FETCHED,
        "newest_article": rows[0].publish_time if rows else None,
        **overrides,
    }
    world.news[listing.id] = make_news_feed(**fields)
    for number, row in enumerate(rows):
        world.articles[(listing.id, row.news_uuid)] = make_news_article(
            news_uuid=row.news_uuid,
            body=f"Body of {symbol} article {number}.",
            siblings=(Sibling("MSFT", "Microsoft"),),
            siblings_total=1,
        )


@pytest.fixture
def world(monkeypatch: pytest.MonkeyPatch) -> FakeStoredWorld:
    """Two stocks, a capped one, a quiet one, an empty one and a delisted one."""
    world = FakeStoredWorld()
    world.install(monkeypatch)
    for symbol in ("AAA", "BBB"):
        world.add_instrument(symbol, name=f"{symbol} Inc")
        _add_news(world, symbol, 60)
    world.add_instrument("BIG", name="Big Inc")
    _add_news(world, "BIG", NEWS_LIMIT, total=_TOTAL)
    world.add_instrument("QUIET", name="Quiet Inc")
    _add_news(
        world,
        "QUIET",
        3,
        newest_article=dt.datetime(2026, 11, 1, 9, 30, tzinfo=dt.timezone.utc),
    )
    world.add_instrument("MSFT", name="Microsoft")
    world.add_instrument("EMPTY", name="Empty Inc")
    world.add_instrument("OLD", name="Old Inc", delisted_at=_DELISTED_ON)
    _add_news(world, "OLD", 5)
    return world


def _article_of(
    world: FakeStoredWorld, symbol: str, number: int, **overrides
) -> NewsItem:
    """Replace one stored article and hand back its headline."""
    listing = world.instruments[symbol]
    headline = world.news[listing.id].articles[number]
    overrides.setdefault("body", f"Body of {symbol} article {number}.")
    world.articles[(listing.id, headline.news_uuid)] = make_news_article(
        news_uuid=headline.news_uuid, **overrides
    )
    return headline


async def _load(app: ShellApp, pilot: Pilot) -> None:
    """Run one poll tick and wait for its off-loop read and the paint that follows."""
    app._poll()
    await app.workers.wait_for_complete()
    await pilot.pause()


async def _show(app: ShellApp, pilot: Pilot, symbol: str) -> NewsView:
    """Open N, link ``symbol`` as the command bar does and draw its read."""
    view = await open_view(app, "n", pilot)
    assert isinstance(view, NewsView)
    app.workspace.set_ticker(symbol)
    await pilot.pause()
    await _load(app, pilot)
    return view


async def _read_article(app: ShellApp, pilot: Pilot, count: int = 1) -> None:
    """Choose with ``enter`` and drive the detail read it asks for."""
    await pilot.press("enter")
    await pilot.pause()
    for _ in range(count):
        await _load(app, pilot)


def _row_with(app: ShellApp, text: str) -> str:
    return next(row for row in _screen_lines(app) if text in row)


def _has(app: ShellApp, text: str) -> bool:
    return any(text in row for row in _screen_lines(app))


def _cursor_rows(app: ShellApp) -> list[str]:
    # The panel's own title carries a ▸ too, but never one followed by a space.
    return [row for row in _screen_lines(app) if "▸ " in row]


async def _click_text(pilot: Pilot, app: ShellApp, text: str) -> None:
    rows = _screen_lines(app)
    at = next(number for number, row in enumerate(rows) if text in row)
    await pilot.click(offset=(rows[at].index(text) + 1, at))
    await pilot.pause()


def _gate_article(monkeypatch: pytest.MonkeyPatch, number: int, label: str = "AAA"):
    """Make the read of one article wait until the test lets it go."""
    started, gate = threading.Event(), threading.Event()
    real = observe.news_article
    target = _uuid(label, number)

    def gated(session, symbol, news_uuid):
        if news_uuid == target:
            started.set()
            assert gate.wait(timeout=10)
        return real(session, symbol, news_uuid)

    monkeypatch.setattr(observe, "news_article", gated)
    return started, gate


async def _until(pilot: Pilot, reached) -> None:
    for _ in range(100):
        if reached():
            return
        await pilot.pause(0.05)
    pytest.fail("the condition was not reached")


# --- the registry ----------------------------------------------------------------


def test_the_n_key_builds_a_news_view() -> None:
    assert tui_views._VIEW_CLASSES["n"] is NewsView


# --- what a listing with news shows ---------------------------------------------------


@pytest.mark.asyncio
async def test_the_headlines_are_drawn_newest_first_under_the_header(
    news_env, world
) -> None:
    app = _make_shell(news_env)
    async with app.run_test(size=_FULL) as pilot:
        view = await _show(app, pilot, "AAA")

        listing = world.instruments["AAA"]
        width = layout_width(view.size.width)
        feed = world.news[listing.id]
        header = news_header("AAA", feed, _NOW, listing.name, width)
        rows = _screen_lines(app)
        assert any(header.splitlines()[0] in row for row in rows)
        page = news_list(feed, 0, 0, width)
        for line in (page.title, page.status, *page.table.splitlines()[:_SHOWN_ROWS]):
            assert any(line.rstrip() in row for row in rows), line
        first = _row_with(app, "AAA headline 0 ").split()
        assert first[1:5] == ["2026-12-11", "09:30", "Reuters", "AAA"]
        assert first[-1] == "yes"


@pytest.mark.asyncio
async def test_an_article_with_no_stored_body_is_marked_with_a_dash(
    news_env, world
) -> None:
    listing = world.instruments["AAA"]
    articles = list(world.news[listing.id].articles)
    articles[1] = dataclasses.replace(articles[1], has_body=False)
    world.news[listing.id] = make_news_feed(
        articles=tuple(articles), total=60, fetched_at=_FETCHED
    )
    app = _make_shell(news_env)
    async with app.run_test(size=_FULL) as pilot:
        await _show(app, pilot, "AAA")

        assert _row_with(app, "AAA headline 0 ").split()[-1] == "yes"
        assert _row_with(app, "AAA headline 1 ").split()[-1] == "-"


@pytest.mark.asyncio
async def test_the_first_headline_is_under_the_cursor_and_no_article_is_read_yet(
    news_env, world
) -> None:
    app = _make_shell(news_env)
    async with app.run_test(size=_FULL) as pilot:
        await _show(app, pilot, "AAA")

        cursor = _cursor_rows(app)
        assert len(cursor) == 1
        assert "AAA headline 0 " in cursor[0]
        assert _has(app, _NOTHING_CHOSEN)
        assert "article" not in world.calls


# --- staleness: the fetch, not the newest article -------------------------------------


@pytest.mark.asyncio
async def test_a_quiet_stock_fetched_today_is_not_stale(news_env, world) -> None:
    app = _make_shell(news_env)
    async with app.run_test(size=_FULL) as pilot:
        await _show(app, pilot, "QUIET")

        header = _row_with(app, "N QUIET")
        assert "fetched 2026-12-12  age 4 h" in header
        assert "newest article 2026-11-01" in header
        assert "stale" not in header


@pytest.mark.asyncio
async def test_a_fetch_five_days_old_is_stale_though_the_newest_article_is_new(
    news_env, world, monkeypatch
) -> None:
    monkeypatch.setattr(NewsView, "_now", lambda self: _FIVE_DAYS_LATER)
    listing = world.instruments["AAA"]
    world.news[listing.id] = make_news_feed(
        articles=_headlines("AAA", 3),
        total=3,
        fetched_at=_FETCHED,
        newest_article=_FIVE_DAYS_LATER,
    )
    app = _make_shell(news_env)
    async with app.run_test(size=_FULL) as pilot:
        await _show(app, pilot, "AAA")

        header = _row_with(app, "N AAA")
        assert "stale, age 5.0 d" in header
        assert "newest article 2026-12-17" in header


# --- the article is read when a headline is chosen, not before ------------------------


@pytest.mark.asyncio
async def test_the_cursor_passing_headlines_reads_no_article(news_env, world) -> None:
    app = _make_shell(news_env)
    async with app.run_test(size=_FULL) as pilot:
        await _show(app, pilot, "AAA")

        await pilot.press("down", "down", "down")
        await pilot.pause()
        await _load(app, pilot)
        await _load(app, pilot)

        assert "AAA headline 3 " in _cursor_rows(app)[0]
        assert "article" not in world.calls
        assert _has(app, _NOTHING_CHOSEN)


@pytest.mark.asyncio
async def test_enter_reads_the_article_of_the_headline_under_the_cursor(
    news_env, world
) -> None:
    app = _make_shell(news_env)
    async with app.run_test(size=_FULL) as pilot:
        await _show(app, pilot, "AAA")
        await pilot.press("down", "down")

        await _read_article(app, pilot)

        assert world.calls.count("article") == 1
        assert _has(app, "Body of AAA article 2.")
        assert _has(app, "AAA headline 2")
        assert _has(app, "link  https://example.com/AAA/2")
        assert not _has(app, _NOTHING_CHOSEN)


@pytest.mark.asyncio
async def test_a_click_on_a_headline_chooses_it_and_reads_its_article(
    news_env, world
) -> None:
    app = _make_shell(news_env)
    async with app.run_test(size=_FULL) as pilot:
        await _show(app, pilot, "AAA")

        await _click_text(pilot, app, "AAA headline 4 ")
        await _load(app, pilot)

        assert "AAA headline 4 " in _cursor_rows(app)[0]
        assert world.calls.count("article") == 1
        assert _has(app, "Body of AAA article 4.")


@pytest.mark.asyncio
async def test_choosing_the_same_headline_again_reads_nothing_more(
    news_env, world
) -> None:
    app = _make_shell(news_env)
    async with app.run_test(size=_FULL) as pilot:
        await _show(app, pilot, "AAA")
        await _read_article(app, pilot)

        await _read_article(app, pilot, count=2)

        assert world.calls.count("article") == 1
        assert _has(app, "Body of AAA article 0.")


@pytest.mark.asyncio
async def test_the_list_stays_on_screen_while_the_body_loads(
    news_env, world, monkeypatch
) -> None:
    started, gate = _gate_article(monkeypatch, 1)
    app = _make_shell(news_env)
    async with app.run_test(size=_FULL) as pilot:
        await _show(app, pilot, "AAA")
        await pilot.press("down", "enter")
        await _until(pilot, started.is_set)

        assert _has(app, "AAA headline 0 ")
        assert _has(app, "AAA headline 5 ")
        assert "AAA headline 1 " in _cursor_rows(app)[0]
        assert _has(app, "AAA headline 1")
        assert _has(app, "link  https://example.com/AAA/1")
        assert not _has(app, "Body of AAA article 1.")
        assert not _has(app, _NOTHING_CHOSEN)

        gate.set()
        await app.workers.wait_for_complete()
        await pilot.pause()
        assert _has(app, "Body of AAA article 1.")
        assert _has(app, "AAA headline 5 ")


@pytest.mark.asyncio
async def test_an_answer_for_a_headline_left_behind_is_dropped_after_a_second_pick(
    news_env, world, monkeypatch
) -> None:
    started, gate = _gate_article(monkeypatch, 1)
    app = _make_shell(news_env)
    async with app.run_test(size=_FULL) as pilot:
        await _show(app, pilot, "AAA")
        await pilot.press("down", "enter")
        await _until(pilot, started.is_set)

        await pilot.press("down", "enter")
        await pilot.pause()
        gate.set()
        await app.workers.wait_for_complete()
        await pilot.pause()
        await _load(app, pilot)
        await _load(app, pilot)

        assert not _has(app, "Body of AAA article 1.")
        assert _has(app, "Body of AAA article 2.")
        assert "AAA headline 2 " in _cursor_rows(app)[0]


@pytest.mark.asyncio
async def test_a_second_pick_replaces_the_article_at_once_and_never_shows_the_old_body(
    news_env, world, monkeypatch
) -> None:
    started, gate = _gate_article(monkeypatch, 1)
    app = _make_shell(news_env)
    async with app.run_test(size=_FULL) as pilot:
        await _show(app, pilot, "AAA")
        await _read_article(app, pilot)
        assert _has(app, "Body of AAA article 0.")

        await pilot.press("down", "enter")
        await _until(pilot, started.is_set)

        assert not _has(app, "Body of AAA article 0.")
        assert _has(app, "link  https://example.com/AAA/1")
        gate.set()
        await app.workers.wait_for_complete()


@pytest.mark.asyncio
async def test_a_failed_detail_read_keeps_the_list_and_says_so_without_the_cause(
    news_env, world
) -> None:
    world.errors["article"] = RuntimeError("connect to db.internal:5432 refused")
    app = _make_shell(news_env)
    async with app.run_test(size=_FULL) as pilot:
        view = await _show(app, pilot, "AAA")

        await _read_article(app, pilot)

        assert view.detail_note_text == _THE_ARTICLE_SENTENCE
        assert _has(app, _THE_ARTICLE_SENTENCE)
        assert not _has(app, "5432")
        assert _has(app, "N AAA")
        assert _has(app, "AAA headline 5 ")
        assert not _has(app, "Body of AAA")
        assert _has(app, "link  https://example.com/AAA/0")

        del world.errors["article"]
        view.action_reload()
        await _load(app, pilot)

        assert view.detail_note_text == ""
        assert _has(app, _NOTHING_CHOSEN)


@pytest.mark.asyncio
async def test_an_article_the_listing_no_longer_stores_says_so(news_env, world) -> None:
    listing = world.instruments["AAA"]
    del world.articles[(listing.id, _uuid("AAA", 0))]
    app = _make_shell(news_env)
    async with app.run_test(size=_FULL) as pilot:
        await _show(app, pilot, "AAA")

        await _read_article(app, pilot)

        assert _has(app, "the article is no longer stored; press Reload (r)")
        assert _has(app, "AAA headline 5 ")


# --- the article's text ---------------------------------------------------------------


@pytest.mark.asyncio
async def test_an_article_with_no_body_says_so_and_keeps_its_link(
    news_env, world
) -> None:
    _article_of(world, "AAA", 0, body=None, siblings=(), siblings_total=0)
    app = _make_shell(news_env)
    async with app.run_test(size=_FULL) as pilot:
        await _show(app, pilot, "AAA")

        await _read_article(app, pilot)

        assert _has(app, "no body stored")
        assert _has(app, "link  https://example.com/AAA/0")


@pytest.mark.asyncio
async def test_markup_and_escapes_in_a_body_are_drawn_literally(
    news_env, world
) -> None:
    body = "[red]Alert[/red] [link=https://evil]click[/link]\x1b[2J\x07 done\x9b"
    _article_of(world, "AAA", 0, body=body)
    app = _make_shell(news_env)
    async with app.run_test(size=_FULL) as pilot:
        await _show(app, pilot, "AAA")

        await _read_article(app, pilot)

        assert _has(app, "[red]Alert[/red] [link=https://evil]click[/link][2J done")
        for row in _screen_lines(app):
            assert not any(mark in row for mark in "\x1b\x9b\x07")


@pytest.mark.asyncio
async def test_a_body_over_the_limit_is_cut_and_the_cut_is_said(
    news_env, world
) -> None:
    body = "a" * MAX_MESSAGE_CHARS + "TAIL" * 100
    _article_of(world, "AAA", 0, body=body)
    app = _make_shell(news_env)
    async with app.run_test(size=_FULL) as pilot:
        view = await _show(app, pilot, "AAA")
        await _read_article(app, pilot)

        pane = view.query_one(_ARTICLE)
        pane.scroll_end(animate=False)
        await scrolled_until(pilot, pane, lambda: pane.scroll_y == pane.max_scroll_y)

        assert _has(app, "(400 more characters not shown)")
        assert not _has(app, "TAIL")


@pytest.mark.asyncio
async def test_a_headline_with_markup_is_drawn_literally_in_the_list_and_the_pane(
    news_env, world
) -> None:
    listing = world.instruments["AAA"]
    hostile = NewsItem(
        _uuid("AAA", 0), _PUBLISHED, "[b]Wire[/b]", "[red]Big[/] news", "[i]x[/i]", True
    )
    world.news[listing.id] = make_news_feed(
        articles=(hostile,), total=1, fetched_at=_FETCHED
    )
    world.articles[(listing.id, hostile.news_uuid)] = make_news_article(
        news_uuid=hostile.news_uuid
    )
    app = _make_shell(news_env)
    async with app.run_test(size=_FULL) as pilot:
        await _show(app, pilot, "AAA")
        assert "[b]Wire[/b]" in _row_with(app, "[red]Big[/] news")

        await _read_article(app, pilot)

        assert sum("[red]Big[/] news" in row for row in _screen_lines(app)) == 2
        assert _has(app, "[b]Wire[/b]  2026-12-11 09:30 UTC")
        assert _has(app, "link  [i]x[/i]")


# --- the "also in" chips --------------------------------------------------------------


@pytest.mark.asyncio
async def test_an_article_in_160_feeds_shows_24_chips_and_a_count(
    news_env, world
) -> None:
    siblings = tuple(Sibling(f"SYM{number}", None) for number in range(25))
    _article_of(world, "AAA", 0, siblings=siblings, siblings_total=160)
    app = _make_shell(news_env)
    async with app.run_test(size=_FULL) as pilot:
        view = await _show(app, pilot, "AAA")

        await _read_article(app, pilot)

        text = " ".join(_screen_lines(app))
        assert "also in 160 other instruments" in text
        assert "SYM0" in text
        assert "SYM23" in text
        assert "SYM24" not in text
        assert "+136 more" in text
        assert len(view.query("SiblingChips")) == 1
        assert not view.query("#n-article Button")


@pytest.mark.asyncio
async def test_an_article_with_no_sibling_shows_no_chips(news_env, world) -> None:
    _article_of(world, "AAA", 0, siblings=(), siblings_total=0)
    app = _make_shell(news_env)
    async with app.run_test(size=_FULL) as pilot:
        view = await _show(app, pilot, "AAA")

        await _read_article(app, pilot)

        assert _has(app, "Body of")
        assert not _has(app, "also in")
        assert not _has(app, "more")
        assert not view.query_one("#n-article-chips").display


@pytest.mark.asyncio
async def test_a_click_on_a_chip_links_the_workspace_to_that_instrument(
    news_env, world
) -> None:
    app = _make_shell(news_env)
    async with app.run_test(size=_FULL) as pilot:
        await _show(app, pilot, "AAA")
        await _read_article(app, pilot)
        assert _has(app, "also in 1 other instrument")

        await _click_text(pilot, app, "MSFT")
        await _load(app, pilot)

        assert app.workspace.ticker == "MSFT"
        assert _has(app, no_data("news", "MSFT"))


@pytest.mark.asyncio
async def test_a_click_beside_a_chip_links_nothing(news_env, world) -> None:
    siblings = (Sibling("MSFT", "Microsoft"), Sibling("GOOG", "Alphabet"))
    _article_of(world, "AAA", 0, siblings=siblings, siblings_total=2)
    app = _make_shell(news_env)
    async with app.run_test(size=_FULL) as pilot:
        await _show(app, pilot, "AAA")
        await _read_article(app, pilot)

        await _click_text(pilot, app, "Body of")

        assert app.workspace.ticker == "AAA"


@pytest.mark.asyncio
async def test_the_chip_that_is_clicked_is_the_one_it_names(news_env, world) -> None:
    world.add_instrument("GOOG", name="Alphabet")
    siblings = (Sibling("MSFT", "Microsoft"), Sibling("GOOG", "Alphabet"))
    _article_of(world, "AAA", 0, siblings=siblings, siblings_total=2)
    app = _make_shell(news_env)
    async with app.run_test(size=_FULL) as pilot:
        await _show(app, pilot, "AAA")
        await _read_article(app, pilot)

        await _click_text(pilot, app, "GOOG")
        await _load(app, pilot)

        assert app.workspace.ticker == "GOOG"


@pytest.mark.asyncio
async def test_markup_in_a_sibling_symbol_is_drawn_literally_and_runs_no_action(
    news_env, world
) -> None:
    siblings = tuple(Sibling(symbol, None) for symbol in _HOSTILE_SYMBOLS)
    _article_of(world, "AAA", 0, siblings=siblings, siblings_total=len(siblings))
    app = _make_shell(news_env)
    async with app.run_test(size=_FULL) as pilot:
        await _show(app, pilot, "AAA")
        await _read_article(app, pilot)

        chips = _row_with(app, "[/b]")
        assert all(symbol in chips for symbol in _HOSTILE_SYMBOLS)

        await _click_text(pilot, app, _HOSTILE_SYMBOLS[1])
        await _load(app, pilot)

        assert app.is_running
        assert app.workspace.ticker == _HOSTILE_SYMBOLS[1].upper()


@pytest.mark.asyncio
async def test_control_characters_in_a_sibling_symbol_stay_off_its_chip(
    news_env, world
) -> None:
    siblings = (Sibling("BA\x1b[2J\x07\n\tX", None),)
    _article_of(world, "AAA", 0, siblings=siblings, siblings_total=1)
    app = _make_shell(news_env)
    async with app.run_test(size=_FULL) as pilot:
        await _show(app, pilot, "AAA")
        await _read_article(app, pilot)

        assert _has(app, "BA[2J X")


# --- a listing that has little or nothing stored -------------------------------------


@pytest.mark.asyncio
async def test_a_listing_with_no_news_says_none_is_stored(news_env, world) -> None:
    app = _make_shell(news_env)
    async with app.run_test(size=_FULL) as pilot:
        view = await _show(app, pilot, "EMPTY")

        assert _has(app, no_data("news", "EMPTY"))
        assert not _has(app, "N EMPTY")
        assert not view.query_one("#n-main").display


@pytest.mark.asyncio
async def test_a_delisted_listing_shows_the_banner_above_the_news_it_has(
    news_env, world
) -> None:
    app = _make_shell(news_env)
    async with app.run_test(size=_FULL) as pilot:
        view = await _show(app, pilot, "OLD")

        banner = delisted_banner("OLD", _DELISTED_ON)
        assert view.banner_text == banner
        rows = _screen_lines(app)
        banner_at = next(at for at, row in enumerate(rows) if banner in row)
        header_at = next(at for at, row in enumerate(rows) if "N OLD" in row)
        assert banner_at < header_at
        assert any("OLD headline 0 " in row for row in rows)


@pytest.mark.asyncio
async def test_a_delisted_listing_without_news_shows_banner_and_sentence(
    news_env, world
) -> None:
    listing = world.instruments["OLD"]
    world.news[listing.id] = make_empty_news_feed()
    app = _make_shell(news_env)
    async with app.run_test(size=_FULL) as pilot:
        view = await _show(app, pilot, "OLD")

        assert view.banner_text == delisted_banner("OLD", _DELISTED_ON)
        assert _has(app, no_data("news", "OLD"))


@pytest.mark.asyncio
async def test_a_failed_read_says_so_without_the_cause_and_reload_recovers(
    news_env, world
) -> None:
    world.errors["news"] = RuntimeError("connect to db.internal:5432 refused")
    app = _make_shell(news_env)
    async with app.run_test(size=_FULL) as pilot:
        view = await _show(app, pilot, "AAA")

        assert _has(app, "could not read AAA")
        assert not _has(app, "5432")
        assert not _has(app, "N AAA")

        del world.errors["news"]
        view.action_reload()
        await _load(app, pilot)

        assert _has(app, "N AAA")
        assert not _has(app, "could not read")


# --- the pages -----------------------------------------------------------------------


@pytest.mark.asyncio
async def test_the_first_page_lists_the_newest_25_and_the_status_counts_the_total(
    news_env, world
) -> None:
    app = _make_shell(news_env)
    async with app.run_test(size=_FULL) as pilot:
        await _show(app, pilot, "BIG")

        assert _has(app, "BIG headline 0 ")
        assert _has(app, "showing 1-25 (first 100 of 262)")

        for _ in range(_LAST_ROW + 1):
            await pilot.press("down")
        await pilot.pause()
        await pilot.pause()

        assert "BIG headline 24 " in _cursor_rows(app)[0]
        assert not _has(app, "BIG headline 25 ")


@pytest.mark.asyncio
async def test_n_and_p_turn_the_pages_and_stop_at_both_ends(news_env, world) -> None:
    app = _make_shell(news_env)
    async with app.run_test(size=_FULL) as pilot:
        view = await _show(app, pilot, "AAA")
        previous = view.query_one(_PREVIOUS, Button)
        following = view.query_one(_NEXT, Button)
        assert previous.disabled

        await pilot.press("p")
        await pilot.pause()
        assert _has(app, "showing 1-25 of 60")

        await pilot.press("n")
        await pilot.pause()
        assert _has(app, "showing 26-50 of 60")
        assert _has(app, "AAA headline 25 ")
        assert not _has(app, "AAA headline 0 ")
        assert "AAA headline 25 " in _cursor_rows(app)[0]

        await pilot.press("n", "n")
        await pilot.pause()
        assert _has(app, "showing 51-60 of 60")
        assert following.disabled


@pytest.mark.asyncio
async def test_the_next_and_previous_buttons_turn_the_pages(news_env, world) -> None:
    app = _make_shell(news_env)
    async with app.run_test(size=_FULL) as pilot:
        await _show(app, pilot, "AAA")

        await pilot.click(_NEXT)
        await pilot.pause(_BUTTON_LIT_SECONDS)
        assert _has(app, "showing 26-50 of 60")

        await pilot.click(_PREVIOUS)
        await pilot.pause(_BUTTON_LIT_SECONDS)
        assert _has(app, "showing 1-25 of 60")


@pytest.mark.asyncio
async def test_a_chosen_article_stays_in_the_pane_while_the_list_turns_pages(
    news_env, world
) -> None:
    app = _make_shell(news_env)
    async with app.run_test(size=_FULL) as pilot:
        await _show(app, pilot, "AAA")
        await _read_article(app, pilot)

        await pilot.press("n")
        await pilot.pause()
        await _load(app, pilot)

        assert _has(app, "showing 26-50 of 60")
        assert _has(app, "Body of AAA article 0.")
        assert world.calls.count("article") == 1


@pytest.mark.asyncio
async def test_a_new_symbol_and_a_reload_forget_the_chosen_article(
    news_env, world
) -> None:
    app = _make_shell(news_env)
    async with app.run_test(size=_FULL) as pilot:
        view = await _show(app, pilot, "AAA")
        await pilot.press("n")
        await _read_article(app, pilot)
        assert _has(app, "Body of AAA article 25.")

        view.action_reload()
        await _load(app, pilot)
        await _load(app, pilot)

        assert _has(app, "showing 1-25 of 60")
        assert _has(app, _NOTHING_CHOSEN)
        assert not _has(app, "Body of AAA")

        await _read_article(app, pilot)
        app.workspace.set_ticker("BBB")
        await _load(app, pilot)
        await _load(app, pilot)

        assert _has(app, "BBB headline 0 ")
        assert _has(app, _NOTHING_CHOSEN)
        assert not _has(app, "AAA")


# --- the 80x24 terminal --------------------------------------------------------------


@pytest.mark.asyncio
async def test_at_80_by_24_every_line_fits_and_the_first_columns_are_not_clipped(
    news_env, world
) -> None:
    app = _make_shell(news_env)
    async with app.run_test(size=_COMPACT) as pilot:
        view = await _show(app, pilot, "AAA")
        await _read_article(app, pilot)

        assert layout_width(view.size.width) == LINE_WIDTH
        rows = _screen_lines(app)
        assert max(len(row) for row in rows) <= _COLUMNS
        first = _row_with(app, "AAA headline 0 ").split()
        assert first[:5] == ["▸", "2026-12-11", "09:30", "Reuters", "AAA"]
        heading = ["time", "(UTC)", "publisher", "title", "body"]
        assert any(row.split() == heading for row in rows)
        assert _has(app, "Body of AAA article 0.")


@pytest.mark.asyncio
async def test_at_80_by_24_the_pager_the_header_and_the_choice_hint_are_on_screen(
    news_env, world
) -> None:
    app = _make_shell(news_env)
    async with app.run_test(size=_COMPACT) as pilot:
        await _show(app, pilot, "AAA")

        assert _has(app, "N AAA  AAA Inc  fetched 2026-12-12  age 4 h")
        assert _has(app, "Previous")
        assert _has(app, "Next")
        assert _has(app, "showing 1-25 of 60")
        assert _has(app, _NOTHING_CHOSEN)


@pytest.mark.asyncio
async def test_at_80_by_24_the_cursor_row_stays_on_screen_while_it_moves_down(
    news_env, world
) -> None:
    app = _make_shell(news_env)
    async with app.run_test(size=_COMPACT) as pilot:
        await _show(app, pilot, "AAA")

        for _ in range(20):
            await pilot.press("down")
        await pilot.pause()
        await pilot.pause()

        cursor = _cursor_rows(app)
        assert len(cursor) == 1
        assert "AAA headline 20 " in cursor[0]


@pytest.mark.asyncio
async def test_at_188_by_48_the_list_and_the_article_are_both_on_screen(
    news_env, world
) -> None:
    siblings = tuple(Sibling(f"SYM{number}", None) for number in range(25))
    _article_of(world, "AAA", 0, siblings=siblings, siblings_total=160)
    app = _make_shell(news_env)
    async with app.run_test(size=_FULL) as pilot:
        view = await _show(app, pilot, "AAA")
        await _read_article(app, pilot)

        assert layout_width(view.size.width) > LINE_WIDTH
        assert _has(app, "AAA headline 10 ")
        assert _has(app, "Body of AAA article 0.")
        assert _has(app, "+136 more")


@pytest.mark.asyncio
async def test_a_wider_panel_lays_the_headlines_out_again(news_env, world) -> None:
    listing = world.instruments["AAA"]
    long_headline = NewsItem(
        _uuid("AAA", 0), _PUBLISHED, "Reuters", "A very long headline " * 6, None, True
    )
    world.news[listing.id] = make_news_feed(
        articles=(long_headline,), total=1, fetched_at=_FETCHED
    )
    app = _make_shell(news_env)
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
async def test_the_news_is_read_once_for_a_symbol_and_again_only_on_reload(
    news_env, world
) -> None:
    app = _make_shell(news_env)
    async with app.run_test(size=_FULL) as pilot:
        view = await _show(app, pilot, "AAA")
        await _load(app, pilot)
        await _load(app, pilot)
        await pilot.press("n", "down")
        await pilot.pause()
        await _load(app, pilot)

        assert world.calls.count("news") == 1

        view.action_reload()
        await _load(app, pilot)

        assert world.calls.count("news") == 2


@pytest.mark.asyncio
async def test_a_hidden_panel_reads_nothing_and_reads_once_when_shown(
    news_env, world
) -> None:
    app = _make_shell(news_env)
    async with app.run_test(size=_FULL) as pilot:
        view = await open_view(app, "n", pilot)
        app.workspace.show("posture")
        await pilot.pause()
        assert not view.display

        app.workspace.set_ticker("AAA")
        await _load(app, pilot)
        assert "news" not in world.calls

        app.workspace.show("n")
        await pilot.pause()
        await _load(app, pilot)
        await _load(app, pilot)

        assert world.calls.count("news") == 1
        assert "article" not in world.calls
        assert _has(app, "N AAA")
