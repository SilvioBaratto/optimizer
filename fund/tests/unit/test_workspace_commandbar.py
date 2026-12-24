"""The command bar: type a function, an instrument or both, then pick from a list.

The bar runs inside the real shell over an empty SQLite database, with a fake search
callable standing in for the instrument store. Function suggestions are instant; the
instrument search is debounced and runs on a worker thread, and an answer that arrives
after the text moved on is dropped. Choosing changes only what is on screen: the open
panel and the workspace ticker.
"""

from __future__ import annotations

import logging
import threading
import time
from collections.abc import Callable
from typing import Any

import pytest
from _workspace_helpers import open_view
from portopt_db.ports import InstrumentHit
from rich.text import Text
from sqlalchemy.orm import Session
from test_tui_workspace import _make_shell, shell_env  # noqa: F401  (used by ``bar_env``)
from textual import events
from textual.pilot import Pilot
from textual.widgets import Input, OptionList, Static

from fund.tui.app import ShellApp
from fund.tui.workspace import (
    COMMAND_CHARS,
    LEGACY_KEYS,
    Accepts,
    FunctionSpec,
    Workspace,
    functions_by_group,
    layout_from_record,
    layout_to_record,
)
from fund.tui.workspace import commandbar as commandbar_module
from fund.tui.workspace.commandbar import CommandBar

_SIZE = (120, 40)
_WAIT_SECONDS = 10.0

_NVDA = InstrumentHit("NVDA", "NVIDIA Corporation", "NasdaqGS", "EQUITY")
_NVDY = InstrumentHit("NVDY", "YieldMax NVDA Option Income", "Cboe BZX", "ETF")
# The exchange-native ticker and the symbol Yahoo knows the same listing by differ.
_IBCI_LONDON = InstrumentHit(
    "IBCI", "iShares Inflation Linked Govt Bond", "LSE", "ETF", "IBCI.L"
)
_LINKED_SYMBOL_LIMIT = 24
_KNOWN_KEYS = frozenset(LEGACY_KEYS)


@pytest.fixture
def bar_env(request):
    """The shell's isolated SQLite and in-memory LangGraph handles."""
    return request.getfixturevalue("shell_env")


class _FakeSearch:
    """A search callable that records how it was called and answers from a table."""

    def __init__(self, hits: dict[str, list[InstrumentHit]] | None = None) -> None:
        self.hits = hits or {}
        self.calls: list[tuple[str, int]] = []
        self.threads: list[int] = []
        self.error: Exception | None = None
        self.gates: dict[str, threading.Event] = {}
        self.finished: dict[str, threading.Event] = {}

    def __call__(self, query: str, limit: int) -> list[InstrumentHit]:
        self.calls.append((query, limit))
        self.threads.append(threading.get_ident())
        gate = self.gates.get(query)
        if gate is not None:
            assert gate.wait(_WAIT_SECONDS)
        try:
            if self.error is not None:
                raise self.error
            return list(self.hits.get(query.casefold(), []))
        finally:
            done = self.finished.get(query)
            if done is not None:
                done.set()

    def queries(self) -> list[str]:
        return [query for query, _limit in self.calls]


class _RecordingShell(ShellApp):
    """A shell that notes every choice the bar posts, in the order it arrives."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.chosen: list[str] = []

    def on_command_bar_instrument_chosen(
        self, message: CommandBar.InstrumentChosen
    ) -> None:
        self.chosen.append(f"instrument:{message.hit.ticker}")

    def on_command_bar_function_chosen(
        self, message: CommandBar.FunctionChosen
    ) -> None:
        self.chosen.append(f"function:{message.spec.key}")


async def _until(pilot: Pilot, condition: Callable[[], bool]) -> None:
    end = time.monotonic() + _WAIT_SECONDS
    while not condition():
        assert time.monotonic() < end, "timed out waiting for the condition"
        await pilot.pause(0.02)


def _input(app: ShellApp) -> Input:
    return app.query_one("#cmd-input", Input)


def _suggestions(app: ShellApp) -> OptionList:
    return app.query_one("#cmd-suggestions", OptionList)


def _rows(app: ShellApp) -> list[str]:
    return [str(option.prompt) for option in _suggestions(app).options]


def _lists(app: ShellApp, ticker: str) -> bool:
    return any(row.startswith(ticker) for row in _rows(app))


async def _focus_bar(pilot: Pilot) -> None:
    await pilot.press("slash")
    await pilot.pause()


async def _type(pilot: Pilot, text: str) -> None:
    """Put ``text`` into the focused bar as one edit, then let the bar react.

    Typed key by key, a starved runner can leave more than the search debounce between
    two keys, and the bar then searches for part of the text as well.
    """
    bar = _input(pilot.app)
    assert bar.has_focus
    bar.insert_text_at_cursor(text)
    await pilot.pause()


async def _type_and_list(pilot: Pilot, app: ShellApp, text: str) -> None:
    """Focus the bar, type ``text`` and wait until the NVDA row is listed."""
    await _focus_bar(pilot)
    await _type(pilot, text)
    await _until(pilot, lambda: _lists(app, "NVDA"))


@pytest.mark.asyncio
async def test_typing_a_function_lists_it_and_enter_opens_it(bar_env) -> None:
    app = _make_shell(bar_env, instrument_search=_FakeSearch())
    async with app.run_test(size=_SIZE) as pilot:
        await pilot.pause()
        assert not _suggestions(app).display

        await _focus_bar(pilot)
        await _type(pilot, "audit")

        assert _suggestions(app).display
        assert _rows(app)[0].startswith("AUDIT")
        assert _suggestions(app).highlighted == 0

        await pilot.press("enter")
        await pilot.pause()

        assert app.workspace.visible_keys() == ("audit",)
        assert app.workspace.active_key == "audit"
        assert _input(app).value == ""
        assert not _suggestions(app).display
        focused = app.focused
        assert focused is not None
        assert app.workspace.view("audit") in focused.ancestors_with_self


@pytest.mark.asyncio
async def test_clicking_a_function_suggestion_opens_it(bar_env) -> None:
    app = _make_shell(bar_env, instrument_search=_FakeSearch())
    async with app.run_test(size=_SIZE) as pilot:
        await pilot.pause()
        await _focus_bar(pilot)
        await _type(pilot, "d")
        rows = _rows(app)
        assert rows[0].startswith("DELIBERATION")
        assert rows[1].startswith("DECISIONS")

        # The second row: one line for the list's border, one for the first option.
        await pilot.click("#cmd-suggestions", offset=(4, 2))
        await pilot.pause()

        assert app.workspace.active_key == "decisions"
        assert _input(app).value == ""
        assert not _suggestions(app).display


@pytest.mark.asyncio
async def test_typing_an_instrument_lists_hits_and_choosing_one_sets_the_ticker(
    bar_env,
) -> None:
    search = _FakeSearch({"nvda": [_NVDA, _NVDY]})
    app = _make_shell(bar_env, instrument_search=search)
    async with app.run_test(size=_SIZE) as pilot:
        await pilot.pause()
        before = app.focused
        await _type_and_list(pilot, app, "nvda")

        assert _rows(app) == [
            "NVDA  NVIDIA Corporation  NasdaqGS  EQUITY",
            "NVDY  YieldMax NVDA Option Income  Cboe BZX  ETF",
        ]
        assert _suggestions(app).highlighted == 0

        await pilot.press("down", "enter")
        await pilot.pause()

        assert app.workspace.ticker == "NVDY"
        assert str(app.query_one("#hdr-ticker", Static).render()) == "ticker: NVDY"
        assert app.workspace.active_key == "posture"
        assert _input(app).value == ""
        assert app.focused is before


@pytest.mark.asyncio
async def test_search_runs_off_the_event_loop_and_is_debounced(
    bar_env, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert commandbar_module.SEARCH_DEBOUNCE_SECONDS == 0.15
    # A wider window keeps the "not yet" check below from racing a slow machine.
    # Far longer than the gap between two typed keys, even on a starved runner.
    monkeypatch.setattr(commandbar_module, "SEARCH_DEBOUNCE_SECONDS", 2.0)
    search = _FakeSearch({"nvda": [_NVDA]})
    app = _make_shell(bar_env, instrument_search=search)
    async with app.run_test(size=_SIZE) as pilot:
        await pilot.pause()
        loop_thread = threading.get_ident()

        await _focus_bar(pilot)
        await pilot.press(*"nvda")
        await pilot.pause()
        assert search.calls == []

        await _until(pilot, lambda: bool(search.calls))
        await pilot.pause(0.1)

        assert search.queries() == ["nvda"]
        assert search.calls[0][1] == 8
        assert search.threads[0] != loop_thread


@pytest.mark.asyncio
async def test_escape_clears_and_restores_focus(bar_env) -> None:
    search = _FakeSearch({"nvda": [_NVDA]})
    app = _make_shell(bar_env, instrument_search=search)
    async with app.run_test(size=_SIZE) as pilot:
        await pilot.pause()
        audit = await open_view(app, "audit", pilot)
        before = app.focused
        assert before is not None
        assert audit in before.ancestors_with_self

        await _type_and_list(pilot, app, "nvda")
        assert _suggestions(app).display
        assert app.focused is _input(app)

        await pilot.press("escape")
        await pilot.pause()

        assert _input(app).value == ""
        assert not _suggestions(app).display
        assert app.focused is before
        assert app.workspace.ticker is None


@pytest.mark.asyncio
async def test_slash_focuses_the_bar_but_not_from_an_input(bar_env) -> None:
    app = _make_shell(bar_env, instrument_search=_FakeSearch())
    async with app.run_test(size=_SIZE) as pilot:
        await pilot.pause()
        await open_view(app, "ask", pilot)
        ask_input = app.query_one("#ask-input", Input)
        assert app.focused is ask_input

        await pilot.press("slash")
        await pilot.pause()

        assert app.focused is ask_input
        assert ask_input.value == "/"
        assert _input(app).value == ""

        ask_input.value = ""
        await open_view(app, "audit", pilot)
        await pilot.press("slash")
        await pilot.pause()
        assert app.focused is _input(app)
        assert _input(app).value == ""

        await pilot.press("slash")
        await pilot.pause()
        assert _input(app).value == "/"


@pytest.mark.asyncio
async def test_slash_does_not_reach_the_bar_behind_a_modal(bar_env) -> None:
    app = _make_shell(bar_env, instrument_search=_FakeSearch())
    async with app.run_test(size=_SIZE) as pilot:
        await pilot.pause()
        await pilot.press("question_mark")
        await pilot.pause()
        modal = app.screen
        assert modal is not app.screen_stack[0]

        await pilot.press("slash")
        await pilot.pause()

        assert app.screen is modal
        assert not app.screen_stack[0].query_one("#cmd-input", Input).has_focus


@pytest.mark.asyncio
async def test_a_function_the_workspace_does_not_host_is_refused(
    bar_env, caplog: pytest.LogCaptureFixture
) -> None:
    ghost = FunctionSpec("ghost", "GHOST", "Ghost", "Fund", Accepts.NONE, True)
    app = _make_shell(bar_env, instrument_search=_FakeSearch())
    async with app.run_test(size=_SIZE) as pilot:
        await pilot.pause()
        before = app.workspace.snapshot()

        with caplog.at_level(logging.WARNING):
            app.query_one(CommandBar).post_message(CommandBar.FunctionChosen(ghost))
            await pilot.pause()

        assert app.last_status == "that function is not available"
        assert app.workspace.snapshot() == before
        assert "chose a function not hosted: ghost" in caplog.text


@pytest.mark.asyncio
async def test_escape_elsewhere_keeps_its_meaning(bar_env) -> None:
    app = _make_shell(bar_env, instrument_search=_FakeSearch())
    async with app.run_test(size=_SIZE) as pilot:
        await pilot.pause()
        brief = await open_view(app, "brief", pilot)
        brief.focus()
        await pilot.pause()

        await pilot.press("escape")
        await pilot.pause()

        focused = app.focused
        assert focused is not None
        assert focused.id == f"menu-{next(iter(functions_by_group())).lower()}"


@pytest.mark.asyncio
async def test_search_errors_show_a_status_not_a_traceback(
    bar_env, caplog: pytest.LogCaptureFixture
) -> None:
    search = _FakeSearch({"nvda": [_NVDA]})
    search.error = RuntimeError("secret connection string")
    app = _make_shell(bar_env, instrument_search=search)
    async with app.run_test(size=_SIZE) as pilot:
        await pilot.pause()
        with caplog.at_level(logging.WARNING, logger=commandbar_module.logger.name):
            await _focus_bar(pilot)
            await _type(pilot, "nvda")
            await _until(pilot, lambda: app.last_status == "instrument search failed")

        assert "secret" not in app.last_status
        records = [r for r in caplog.records if r.name == commandbar_module.logger.name]
        assert [record.exc_info for record in records] == [None]
        assert "RuntimeError" in records[0].getMessage()
        assert "secret" not in caplog.text

        # The bar stays usable once the store answers again.
        search.error = None
        await pilot.press("backspace", "a")
        await _until(pilot, lambda: _lists(app, "NVDA"))


@pytest.mark.asyncio
async def test_hit_names_are_cleaned_before_display(bar_env) -> None:
    hostile = InstrumentHit(
        "NV\x00DA\x1b",
        "NVIDIA \x1b]0;pwned\x07[bold]Corp[/bold]\n" + "x" * 200,
        "Nas\x9bdaq",
        "EQ\x07UITY" + "y" * 50,
    )
    search = _FakeSearch({"nvda": [hostile]})
    app = _make_shell(bar_env, instrument_search=search)
    async with app.run_test(size=_SIZE) as pilot:
        await pilot.pause()
        await _focus_bar(pilot)
        await _type(pilot, "nvda")
        await _until(pilot, lambda: bool(_rows(app)))

        (row,) = _rows(app)
        ticker, name, exchange, kind = row.split("  ")
        assert ticker == "NVDA"
        assert name.startswith("NVIDIA ]0;pwned[bold]Corp[/bold] xxxx")
        assert len(name) == 60
        assert exchange == "Nasdaq"
        assert len(kind) == 16
        assert not any(ord(char) < 32 or 127 <= ord(char) < 160 for char in row)


@pytest.mark.asyncio
async def test_a_hit_with_nothing_printable_in_its_ticker_is_not_listed(
    bar_env,
) -> None:
    blank = InstrumentHit("\x00\x1b", "Ghost Corp", None, "")
    search = _FakeSearch({"nvda": [blank, _NVDA]})
    app = _make_shell(bar_env, instrument_search=search)
    async with app.run_test(size=_SIZE) as pilot:
        await pilot.pause()
        await _type_and_list(pilot, app, "nvda")

        assert _rows(app) == ["NVDA  NVIDIA Corporation  NasdaqGS  EQUITY"]


@pytest.mark.asyncio
async def test_a_missing_exchange_and_type_are_left_out_of_the_row(bar_env) -> None:
    bare = InstrumentHit("NVDA", "NVIDIA Corporation", None, "")
    app = _make_shell(bar_env, instrument_search=_FakeSearch({"nvda": [bare]}))
    async with app.run_test(size=_SIZE) as pilot:
        await pilot.pause()
        await _type_and_list(pilot, app, "nvda")

        assert _rows(app) == ["NVDA  NVIDIA Corporation"]


@pytest.mark.asyncio
async def test_choosing_a_hit_links_its_yahoo_symbol(bar_env) -> None:
    app = _make_shell(bar_env, instrument_search=_FakeSearch({"ibci": [_IBCI_LONDON]}))
    async with app.run_test(size=_SIZE) as pilot:
        await pilot.pause()
        await _focus_bar(pilot)
        await _type(pilot, "ibci")
        await _until(pilot, lambda: _lists(app, "IBCI"))

        await pilot.press("enter")
        await pilot.pause()

        assert app.workspace.snapshot().ticker == "IBCI.L"
        assert str(app.query_one("#hdr-ticker", Static).render()) == "ticker: IBCI.L"


@pytest.mark.asyncio
@pytest.mark.parametrize("yahoo_symbol", [None, "", "\x1b"])
async def test_choosing_a_hit_without_a_yahoo_symbol_links_its_ticker(
    bar_env, yahoo_symbol: str | None
) -> None:
    hit = InstrumentHit("IBCI", "iShares", "LSE", "ETF", yahoo_symbol)
    app = _make_shell(bar_env, instrument_search=_FakeSearch({"ibci": [hit]}))
    async with app.run_test(size=_SIZE) as pilot:
        await pilot.pause()
        await _focus_bar(pilot)
        await _type(pilot, "ibci")
        await _until(pilot, lambda: _lists(app, "IBCI"))

        await pilot.press("enter")
        await pilot.pause()

        assert app.workspace.snapshot().ticker == "IBCI"


@pytest.mark.asyncio
async def test_suggestion_shows_both_symbols_when_they_differ(bar_env) -> None:
    app = _make_shell(bar_env, instrument_search=_FakeSearch({"ibci": [_IBCI_LONDON]}))
    async with app.run_test(size=_SIZE) as pilot:
        await pilot.pause()
        await _focus_bar(pilot)
        await _type(pilot, "ibci")
        await _until(pilot, lambda: _lists(app, "IBCI"))

        (row,) = _rows(app)
        assert row == "IBCI  IBCI.L  iShares Inflation Linked Govt Bond  LSE  ETF"
        prompt = _suggestions(app).options[0].prompt
        assert isinstance(prompt, Text)
        dimmed = [
            prompt.plain[span.start : span.end]
            for span in prompt.spans
            if span.style == "dim"
        ]
        assert dimmed == ["IBCI.L"]


@pytest.mark.asyncio
async def test_suggestion_shows_one_symbol_when_they_match(bar_env) -> None:
    same = InstrumentHit("NVDA", "NVIDIA Corporation", "NasdaqGS", "EQUITY", "NVDA")
    app = _make_shell(bar_env, instrument_search=_FakeSearch({"nvda": [same]}))
    async with app.run_test(size=_SIZE) as pilot:
        await pilot.pause()
        await _type_and_list(pilot, app, "nvda")

        assert _rows(app) == ["NVDA  NVIDIA Corporation  NasdaqGS  EQUITY"]


@pytest.mark.asyncio
@pytest.mark.parametrize("symbol", ["^GSPC", "EURUSD=X", "BRK-B", "0700.HK", "IBCI.L"])
async def test_yahoo_symbols_with_punctuation_survive_the_linked_ticker(
    bar_env, symbol: str
) -> None:
    app = _make_shell(bar_env, instrument_search=_FakeSearch())
    async with app.run_test(size=_SIZE) as pilot:
        await pilot.pause()

        app.workspace.set_ticker(symbol)
        await pilot.pause()

        snapshot = app.workspace.snapshot()
        assert snapshot.ticker == symbol
        restored = layout_from_record(layout_to_record(snapshot), _KNOWN_KEYS)
        assert restored is not None
        assert restored.ticker == symbol


@pytest.mark.asyncio
async def test_hostile_yahoo_symbol_is_cleaned(bar_env) -> None:
    hostile = InstrumentHit("IBCI", "iShares", "LSE", "ETF", "IBCI\x1b.L\n[red]x[/]")
    app = _make_shell(bar_env, instrument_search=_FakeSearch({"ibci": [hostile]}))
    async with app.run_test(size=_SIZE) as pilot:
        await pilot.pause()
        await _focus_bar(pilot)
        await _type(pilot, "ibci")
        await _until(pilot, lambda: _lists(app, "IBCI"))

        (row,) = _rows(app)
        assert row.startswith("IBCI  IBCI.L [red]x[/]  iShares")
        prompt = _suggestions(app).options[0].prompt
        assert isinstance(prompt, Text)
        assert not any("red" in str(span.style) for span in prompt.spans)

        await pilot.press("enter")
        await pilot.pause()

        linked = app.workspace.snapshot().ticker
        assert linked == "IBCI.L [RED]X[/]"
        assert "\x1b" not in linked
        assert "\n" not in linked
        assert len(linked) <= _LINKED_SYMBOL_LIMIT


@pytest.mark.asyncio
async def test_the_combined_row_names_the_symbol_it_links(bar_env) -> None:
    app = _make_shell(bar_env, instrument_search=_FakeSearch({"ibci": [_IBCI_LONDON]}))
    async with app.run_test(size=_SIZE) as pilot:
        await pilot.pause()
        await _focus_bar(pilot)
        await _type(pilot, "ibci decisions")
        await _until(pilot, lambda: _lists(app, "Open"))

        assert _rows(app)[0] == "Open Decisions on IBCI.L"

        await pilot.press("enter")
        await pilot.pause()

        assert app.workspace.snapshot().ticker == "IBCI.L"
        assert app.workspace.active_key == "decisions"


@pytest.mark.asyncio
async def test_the_combined_row_opens_the_function_on_the_instrument(
    bar_env,
) -> None:
    search = _FakeSearch({"nvda": [_NVDA, _NVDY]})
    app = _RecordingShell(
        session_factory=bar_env.get_session,
        persistence=bar_env.persistence,
        model_factory=lambda: None,
        poll_interval=30.0,
        instrument_search=search,
    )
    async with app.run_test(size=_SIZE) as pilot:
        await pilot.pause()
        await _focus_bar(pilot)
        await _type(pilot, "nvda decisions")
        await _until(pilot, lambda: _lists(app, "Open"))

        rows = _rows(app)
        assert rows[0] == "Open Decisions on NVDA"
        assert rows[1].startswith("DECISIONS")
        assert rows[2].startswith("NVDA  NVIDIA")

        await pilot.press("enter")
        await pilot.pause()

        assert app.chosen == ["instrument:NVDA", "function:decisions"]
        assert app.workspace.ticker == "NVDA"
        assert app.workspace.active_key == "decisions"


@pytest.mark.asyncio
async def test_function_suggestions_use_the_last_word(bar_env) -> None:
    search = _FakeSearch()
    app = _make_shell(bar_env, instrument_search=search)
    async with app.run_test(size=_SIZE) as pilot:
        await pilot.pause()
        await _focus_bar(pilot)
        await _type(pilot, "nvda dec")

        assert _rows(app)[0].startswith("DECISIONS")
        await _until(pilot, lambda: search.queries() == ["nvda dec"])


@pytest.mark.asyncio
async def test_a_blank_search_result_shows_only_functions(bar_env) -> None:
    search = _FakeSearch()
    app = _make_shell(bar_env, instrument_search=search)
    async with app.run_test(size=_SIZE) as pilot:
        await pilot.pause()
        await _focus_bar(pilot)
        await _type(pilot, "dec")
        await _until(pilot, lambda: search.queries() == ["dec"])
        await pilot.pause(0.1)

        assert [row.split("  ")[0] for row in _rows(app)] == ["DECISIONS"]


@pytest.mark.asyncio
async def test_a_stale_search_result_is_dropped(bar_env) -> None:
    older = InstrumentHit("OLD", "Older answer", None, "")
    search = _FakeSearch({"nv": [older], "nvd": [_NVDA]})
    search.gates["nv"] = threading.Event()
    search.finished["nv"] = threading.Event()
    app = _make_shell(bar_env, instrument_search=search)
    async with app.run_test(size=_SIZE) as pilot:
        await pilot.pause()
        await _focus_bar(pilot)
        await _type(pilot, "nv")
        await _until(pilot, lambda: search.queries() == ["nv"])

        await _type(pilot, "d")
        await _until(pilot, lambda: _lists(app, "NVDA"))
        search.gates["nv"].set()
        assert search.finished["nv"].wait(_WAIT_SECONDS)
        await pilot.pause(0.2)

        assert not _lists(app, "OLD")
        assert _lists(app, "NVDA")


@pytest.mark.asyncio
async def test_clearing_the_text_drops_an_answer_still_on_its_way(bar_env) -> None:
    search = _FakeSearch({"nvda": [_NVDA]})
    search.gates["nvda"] = threading.Event()
    search.finished["nvda"] = threading.Event()
    app = _make_shell(bar_env, instrument_search=search)
    async with app.run_test(size=_SIZE) as pilot:
        await pilot.pause()
        await _focus_bar(pilot)
        await _type(pilot, "nvda")
        await _until(pilot, lambda: search.queries() == ["nvda"])

        await pilot.press("escape")
        await pilot.pause()
        search.gates["nvda"].set()
        assert search.finished["nvda"].wait(_WAIT_SECONDS)
        await pilot.pause(0.2)

        assert _rows(app) == []
        assert not _suggestions(app).display


@pytest.mark.asyncio
async def test_enter_with_no_match_changes_nothing_and_says_so(bar_env) -> None:
    search = _FakeSearch()
    app = _make_shell(bar_env, instrument_search=search)
    async with app.run_test(size=_SIZE) as pilot:
        await pilot.pause()
        await _focus_bar(pilot)
        await _type(pilot, "zzz")
        await _until(pilot, lambda: search.queries() == ["zzz"])
        await pilot.pause(0.1)
        before = app.workspace.snapshot()

        await pilot.press("enter")
        await pilot.pause()

        assert _input(app).value == "zzz"
        assert app.last_status == "nothing matched"
        assert app.workspace.snapshot() == before
        assert app.focused is _input(app)


@pytest.mark.asyncio
async def test_enter_while_the_search_is_pending_does_not_guess(bar_env) -> None:
    search = _FakeSearch({"nvda": [_NVDA]})
    search.gates["nvda"] = threading.Event()
    app = _make_shell(bar_env, instrument_search=search)
    async with app.run_test(size=_SIZE) as pilot:
        await pilot.pause()
        await _focus_bar(pilot)
        await _type(pilot, "nvda")
        await _until(pilot, lambda: search.queries() == ["nvda"])

        await pilot.press("enter")
        await pilot.pause()

        assert app.last_status == "still searching"
        assert app.workspace.ticker is None
        assert _input(app).value == "nvda"
        search.gates["nvda"].set()
        await _until(pilot, lambda: _lists(app, "NVDA"))


@pytest.mark.asyncio
async def test_the_list_is_hidden_while_the_input_is_empty(bar_env) -> None:
    app = _make_shell(bar_env, instrument_search=_FakeSearch())
    async with app.run_test(size=_SIZE) as pilot:
        await pilot.pause()
        await _focus_bar(pilot)
        assert not _suggestions(app).display

        await _type(pilot, "a")
        assert _suggestions(app).display

        await pilot.press("backspace")
        await pilot.pause()
        assert _input(app).value == ""
        assert not _suggestions(app).display
        assert _rows(app) == []


@pytest.mark.asyncio
async def test_the_list_hides_when_focus_leaves_the_bar_and_returns_with_it(
    bar_env,
) -> None:
    app = _make_shell(bar_env, instrument_search=_FakeSearch())
    async with app.run_test(size=_SIZE) as pilot:
        await pilot.pause()
        await _focus_bar(pilot)
        await _type(pilot, "aud")
        assert _suggestions(app).display

        app.query_one("#hdr-portfolio").focus()
        await pilot.pause()
        assert not _suggestions(app).display
        assert _input(app).value == "aud"

        _input(app).focus()
        await pilot.pause()
        assert _input(app).value == "aud"
        assert _suggestions(app).display


@pytest.mark.asyncio
async def test_a_paste_longer_than_a_command_is_refused(bar_env) -> None:
    app = _make_shell(bar_env, instrument_search=_FakeSearch())
    async with app.run_test(size=_SIZE) as pilot:
        await pilot.pause()
        await _focus_bar(pilot)

        _input(app).post_message(events.Paste("a" * (COMMAND_CHARS + 20)))
        await pilot.pause()
        assert _input(app).value == ""

        _input(app).post_message(events.Paste("a" * COMMAND_CHARS))
        await pilot.pause()
        assert len(_input(app).value) == COMMAND_CHARS


@pytest.mark.asyncio
async def test_the_default_search_reads_through_the_session_factory(
    bar_env, monkeypatch: pytest.MonkeyPatch
) -> None:
    sessions: list[Any] = []
    limits: list[int] = []

    class _Reader:
        def __init__(self, session: Session) -> None:
            sessions.append(session)

        def search_instruments(
            self, query: str, *, limit: int = 8
        ) -> list[InstrumentHit]:
            limits.append(limit)
            return [_NVDA] if query == "nvda" else []

    monkeypatch.setattr("fund.readers.instrument_search_reader", _Reader)
    app = _make_shell(bar_env)
    async with app.run_test(size=_SIZE) as pilot:
        await pilot.pause()
        await _type_and_list(pilot, app, "nvda")

        assert isinstance(sessions[0], Session)
        assert limits == [8]


@pytest.mark.asyncio
async def test_the_bar_takes_one_row_under_the_header(bar_env) -> None:
    app = _make_shell(bar_env, instrument_search=_FakeSearch())
    async with app.run_test(size=(80, 24)) as pilot:
        await pilot.pause()

        header = app.query_one("#shell-header")
        bar = app.query_one(CommandBar)
        body = app.query_one("#shell-body")
        assert bar.region.height == 1
        assert bar.region.y == header.region.y + 1
        assert body.region.y == bar.region.y + 1
        assert app.query_one(Workspace).region.height > 0
