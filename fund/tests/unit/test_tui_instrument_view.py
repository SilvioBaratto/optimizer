"""The shared base of the instrument screens: ``InstrumentView`` and its four functions.

``SEC``, ``DES``, ``FA`` and ``ANR`` follow the workspace ticker and read one listing's
stored data through ``fund.observe`` on a worker. The base view owns what they have in
common: the reads (none while hidden, none for no symbol, an answer for an older request
dropped), the sentences for no link, an unknown symbol, a delisted listing and a failed
read, and the ``Reload`` control. A probe subclass stands in for a real screen so the
hooks can be driven; the shell runs under Textual's headless pilot with the in-memory
readers of ``FakeInstrumentWorld`` and a poll interval so long that no tick comes by
itself. A read therefore starts only because a screen asked for it, or because a test
ran a tick by hand, and a gate in the probe lets a test decide when a read is answered.
"""

from __future__ import annotations

import datetime as dt
import logging
import re
import threading
import time
from collections.abc import Callable, Hashable
from typing import Any

import pytest
from _instrument_fakes import FakeInstrumentWorld, make_summary
from _workspace_helpers import open_view, scrolled_until
from portopt_db.instrument_views import SecuritySummary
from sqlalchemy.exc import OperationalError
from test_tui import _screen_lines
from test_tui_workspace import _make_shell, shell_env  # noqa: F401  (``instrument_env``)
from textual import events
from textual.app import ComposeResult
from textual.binding import Binding
from textual.containers import VerticalScroll
from textual.pilot import Pilot
from textual.widgets import Button, Static

from fund import observe
from fund.tui import views as tui_views
from fund.tui._views.anr import AnrView
from fund.tui._views.cal import CalView
from fund.tui._views.corr import CorrelationView
from fund.tui._views.des import DesView
from fund.tui._views.eco import EcoView
from fund.tui._views.est import EstimatesView
from fund.tui._views.evt import EvtView
from fund.tui._views.fa import FaView
from fund.tui._views.fil import FilView
from fund.tui._views.front import FrontierView
from fund.tui._views.fx import FxView
from fund.tui._views.hds import HdsView
from fund.tui._views.hold import HoldView
from fund.tui._views.ins import InsView
from fund.tui._views.instrument_text import NO_LINK, delisted_banner, unknown_symbol
from fund.tui._views.instrument_view import InstrumentView
from fund.tui._views.list_screen import InstrumentListView
from fund.tui._views.mix import ExposureView
from fund.tui._views.mkts import MktsView
from fund.tui._views.news import NewsView
from fund.tui._views.omon import OmonView
from fund.tui._views.opt import OptimiseView
from fund.tui._views.port import PortView
from fund.tui._views.risk import RiskView
from fund.tui._views.sec import SecView
from fund.tui._views.shell import ShellView
from fund.tui._views.tickets import TicketsView
from fund.tui._views.top import TopView
from fund.tui._views.views_screen import TypedViewsView
from fund.tui.app import ShellApp
from fund.tui.screens import _HELP_TEXT
from fund.tui.workspace import FUNCTIONS

_SIZE = (120, 40)
_WAIT_SECONDS = 10.0
_LOGGER = "fund.tui.views"
_DELISTED_ON = dt.date(2026, 6, 30)
_KEYS = ("sec", "des", "fa", "anr")
# The stored-data screens that follow the workspace ticker; ``cal`` follows none.
_STORED_KEYS = ("hds", "ins", "omon", "fil", "n", "evt", "hold", "mix")
# Each ``fund.observe`` call looks the listing up, and FA makes three for a listing that
# stores no statement: the statement group, the groups stored and, to tell a fund from
# a stock, the profile.
_LOOKUPS_PER_READ = {"fa": 3}
_CONTENT = "#instrument-content"
_SCROLL_ID = "probe-scroll"
# Far taller than the 40 rows of the test terminal, so the body can always scroll.
_TALL_BODY = "\n".join(f"row {number}" for number in range(200))


class _ProbeView(InstrumentView):
    """A screen with one switch (``mode``) that records what the base asks of it."""

    def __init__(self, view_key: str, view_title: str, **kwargs: Any) -> None:
        super().__init__(view_key, view_title, **kwargs)
        self.mode = "overview"
        self.read_calls: list[tuple[str, str]] = []
        self.painted: list[observe.InstrumentRead[Any]] = []
        self.gates: dict[str, tuple[threading.Event, threading.Event]] = {}

    def compose_content(self) -> ComposeResult:
        yield Static("", id="probe-body", markup=False)

    def read_key(self) -> Hashable:
        return self.mode

    def read(
        self, session: Any, symbol: str
    ) -> observe.InstrumentRead[SecuritySummary]:
        self.read_calls.append((symbol, self.mode))
        if symbol in self.gates:
            started, gate = self.gates[symbol]
            started.set()
            assert gate.wait(_WAIT_SECONDS)
        return observe.security_summary(session, symbol)

    def paint(self, result: observe.InstrumentRead[Any]) -> None:
        self.painted.append(result)
        self.query_one("#probe-body", Static).update(f"{result.symbol} {self.mode}")


class _ScrollingProbeView(_ProbeView):
    """A screen whose tall body scrolls in the container ``BODY_SCROLL_ID`` names."""

    BODY_SCROLL_ID = _SCROLL_ID

    def compose_content(self) -> ComposeResult:
        with VerticalScroll(id=_SCROLL_ID, can_focus=False):
            yield Static("", id="probe-body", markup=False)

    def paint(self, result: observe.InstrumentRead[Any]) -> None:
        self.painted.append(result)
        self.query_one("#probe-body", Static).update(_TALL_BODY)
        # A listing with nothing stored is a sentence in a real screen, not a body.
        stored = result.status is not observe.InstrumentStatus.NO_DATA
        self._settle_body_scroll(result.symbol if stored else None)


class _KeyCatcher(Static, can_focus=True):
    """A focusable widget of a screen's own that records the keys that reach it."""

    def __init__(self, **kwargs: Any) -> None:
        super().__init__("", **kwargs)
        self.keys: list[str] = []

    def on_key(self, event: events.Key) -> None:
        self.keys.append(event.key)


class _CatchingProbeView(_ProbeView):
    """A screen with a focusable widget of its own and no scrolling body."""

    def compose_content(self) -> ComposeResult:
        yield _KeyCatcher(id="probe-body", markup=False)


class _ControlsProbeView(_ProbeView):
    """A screen with a control of its own that the base never hides."""

    def compose_controls(self) -> ComposeResult:
        yield Static("controls", id="probe-controls", markup=False)


class _DetailProbeView(_ProbeView):
    """A screen with a selection of its own, read apart from the list it sits in.

    ``events`` keeps the order of the hooks across the worker and the event loop, so a
    test can tell that the detail was read after the list was painted.
    """

    DETAIL_WHAT = "the probe detail"

    def __init__(self, view_key: str, view_title: str, **kwargs: Any) -> None:
        super().__init__(view_key, view_title, **kwargs)
        self.selection: str | None = None
        self.events: list[str] = []
        self.detail_calls: list[tuple[str, str]] = []
        self.detail_painted: list[tuple[Hashable, Any]] = []
        self.detail_gates: dict[
            tuple[str, str], tuple[threading.Event, threading.Event]
        ] = {}
        self.detail_errors: dict[tuple[str, str], Exception] = {}

    def compose_content(self) -> ComposeResult:
        yield Static("", id="probe-body", markup=False)
        yield Static("", id="probe-detail", markup=False)

    def read(
        self, session: Any, symbol: str
    ) -> observe.InstrumentRead[SecuritySummary]:
        self.events.append(f"read {symbol}")
        return super().read(session, symbol)

    def paint(self, result: observe.InstrumentRead[Any]) -> None:
        self.events.append(f"paint {result.symbol}")
        super().paint(result)

    def detail_key(self) -> Hashable | None:
        return self.selection

    def read_detail(self, session: Any, symbol: str, key: Hashable) -> str:
        address = (symbol, str(key))
        self.events.append(f"read_detail {key}")
        self.detail_calls.append(address)
        if address in self.detail_gates:
            started, gate = self.detail_gates[address]
            started.set()
            assert gate.wait(_WAIT_SECONDS)
        if address in self.detail_errors:
            raise self.detail_errors[address]
        return f"{symbol}:{key}"

    def paint_detail(self, key: Hashable, outcome: Any) -> None:
        self.events.append(f"paint_detail {key}")
        self.detail_painted.append((key, outcome))
        self.query_one("#probe-detail", Static).update(str(outcome))


class _DriverError(Exception):
    pgcode = "57014"


def _database_error() -> OperationalError:
    """An error shaped like the driver's: the statement and its values in its text."""
    return OperationalError(
        "SELECT secret FROM t WHERE token = :p", {"p": "hunter2"}, _DriverError("boom")
    )


@pytest.fixture
def instrument_env(request):
    """The shell's isolated SQLite and in-memory LangGraph handles."""
    return request.getfixturevalue("shell_env")


@pytest.fixture
def world(monkeypatch: pytest.MonkeyPatch) -> FakeInstrumentWorld:
    """Four listings (two active with data, one without, one delisted) and the fakes."""
    world = FakeInstrumentWorld()
    world.install(monkeypatch)
    for symbol in ("AAA", "BBB"):
        listing = world.add_instrument(symbol, name=f"{symbol} Inc")
        world.summaries[listing.id] = make_summary()
    world.add_instrument("EMPTY", name="Empty Inc")
    world.add_instrument("OLD", name="Old Inc", delisted_at=_DELISTED_ON)
    return world


@pytest.fixture
def probe_keys(monkeypatch: pytest.MonkeyPatch) -> None:
    """Build ``sec`` as the probe screen, leaving the other three keys as they are."""
    monkeypatch.setitem(tui_views._VIEW_CLASSES, "sec", _ProbeView)


@pytest.fixture
def scrolling_probe_keys(monkeypatch: pytest.MonkeyPatch) -> None:
    """Build ``sec`` as the probe screen with a tall scrolling body."""
    monkeypatch.setitem(tui_views._VIEW_CLASSES, "sec", _ScrollingProbeView)


@pytest.fixture
def detail_probe_keys(monkeypatch: pytest.MonkeyPatch) -> None:
    """Build ``sec`` as the probe screen that also reads a selection of its own."""
    monkeypatch.setitem(tui_views._VIEW_CLASSES, "sec", _DetailProbeView)


@pytest.fixture
def catching_probe_keys(monkeypatch: pytest.MonkeyPatch) -> None:
    """Build ``sec`` as the probe screen whose focusable widget records its keys."""
    monkeypatch.setitem(tui_views._VIEW_CLASSES, "sec", _CatchingProbeView)


@pytest.fixture
def controls_probe_keys(monkeypatch: pytest.MonkeyPatch) -> None:
    """Build ``sec`` as the probe screen with a control outside its content."""
    monkeypatch.setitem(tui_views._VIEW_CLASSES, "sec", _ControlsProbeView)


def _reads(world: FakeInstrumentWorld) -> int:
    """How many listings were looked up, which is how many reads ran."""
    return world.calls.count("instrument_for")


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


async def _open(app: ShellApp, pilot: Pilot, symbol: str | None = None) -> _ProbeView:
    """Show the probe screen and point the workspace at ``symbol``, as the bar does."""
    view = await open_view(app, "sec", pilot)
    assert isinstance(view, _ProbeView)
    if symbol is not None:
        app.workspace.set_ticker(symbol)
    await pilot.pause()
    return view


def _messages(caplog: pytest.LogCaptureFixture) -> list[str]:
    return [r.getMessage() for r in caplog.records if r.name == _LOGGER]


# --- the four functions are registered -------------------------------------------


@pytest.mark.parametrize("key", _KEYS)
def test_each_instrument_key_has_an_instrument_view_class(key: str) -> None:
    assert issubclass(tui_views._VIEW_CLASSES[key], InstrumentView)


@pytest.mark.parametrize("key", _STORED_KEYS)
def test_each_stored_data_key_has_an_instrument_view_class(key: str) -> None:
    assert issubclass(tui_views._VIEW_CLASSES[key], InstrumentView)


def test_the_calendars_have_a_view_that_does_not_follow_an_instrument() -> None:
    assert not issubclass(tui_views._VIEW_CLASSES["cal"], InstrumentView)


@pytest.mark.asyncio
@pytest.mark.parametrize("key", _KEYS)
async def test_each_instrument_function_opens_and_says_nothing_is_linked(
    instrument_env, world, key
) -> None:
    app = _make_shell(instrument_env)
    async with app.run_test(size=_SIZE) as pilot:
        view = await open_view(app, key, pilot)

        assert isinstance(view, InstrumentView)
        assert view.view_key == key
        assert view.id == f"view-{key}"
        await _load(app, pilot)

        assert view.message_text == NO_LINK
        assert any(NO_LINK in row for row in _screen_lines(app))
        assert world.calls == []


@pytest.mark.asyncio
@pytest.mark.parametrize("key", _KEYS)
async def test_a_linked_symbol_reaches_every_instrument_function(
    instrument_env, world, key
) -> None:
    app = _make_shell(instrument_env)
    async with app.run_test(size=_SIZE) as pilot:
        view = await open_view(app, key, pilot)
        app.workspace.set_ticker("AAA")
        await _load(app, pilot)

        assert isinstance(view, InstrumentView)
        assert view.shown_symbol == "AAA"
        assert _reads(world) == _LOOKUPS_PER_READ.get(key, 1)
        await _load(app, pilot)
        assert _reads(world) == _LOOKUPS_PER_READ.get(key, 1)


# The words each help line uses for the keys of its screen, and the Textual keys they
# stand for. The line is one of at most 76 columns, so the words are short; the keys
# are looked up in the view's real bindings so a renamed key fails here, not in use.
_SCROLL_KEYS = ("up", "down", "pageup", "pagedown", "home", "end")
_LIST_EDITING_KEYS = ("c", "m", "d", "plus", "minus", "i")
_LIST_KEYS = ("s", "w", "l", "r", "up", "down", "enter", *_LIST_EDITING_KEYS)
_HELP_KEYS_BY_FUNCTION: dict[str, tuple[type[ShellView], tuple[str, ...]]] = {
    "SEC": (SecView, ("up", "down", "enter", "pageup", "pagedown", "home", "end", "r")),
    "DES": (DesView, (*_SCROLL_KEYS, "r")),
    "FA": (FaView, ("1", "2", "3", "4", "5", "6", "y", "m", "g", "escape", "r")),
    "ANR": (AnrView, ("n", "p", *_SCROLL_KEYS, "r")),
    "HDS": (HdsView, (*_SCROLL_KEYS, "r")),
    "INS": (InsView, ("n", "p", *_SCROLL_KEYS, "r")),
    "OMON": (OmonView, ("n", "p", *_SCROLL_KEYS, "r")),
    "FIL": (
        FilView,
        ("n", "p", "1", "2", "3", "4", "5", "6", "7", *_SCROLL_KEYS, "r"),
    ),
    "N": (NewsView, ("n", "p", "enter", *_SCROLL_KEYS, "r")),
    "EVT": (EvtView, (*_SCROLL_KEYS, "r")),
    "CAL": (CalView, ("n", "p", "enter", "1", "2", "3", "4", "w", *_SCROLL_KEYS, "r")),
    "HOLD": (HoldView, ("up", "down", "enter", "r")),
    "MIX": (ExposureView, (*_SCROLL_KEYS, "r")),
    "TICKETS": (TicketsView, ("up", "down", "enter", "r")),
    "ECO": (EcoView, ("up", "down", "enter", "escape", "r")),
    "FX": (FxView, ("up", "down", "enter", "escape", "r")),
    "MKTS": (MktsView, ("up", "down", "enter", "escape", "r")),
    "TOP": (TopView, ("n", "p", "enter", *_SCROLL_KEYS, "r")),
    "RISK": (RiskView, ("s", "w", "x", "X", "r", "m")),
    "PORT": (PortView, ("s", "w", "x", "X", "r", "m", "c", "h")),
    "LIST": (InstrumentListView, _LIST_KEYS),
    "CORR": (
        CorrelationView,
        ("s", "w", "x", "X", "r", "m", "l", "v", "h", "enter", "backspace"),
    ),
    "EST": (EstimatesView, ("s", "w", "x", "X", "r", "l", "m")),
    "VIEWS": (
        TypedViewsView,
        ("s", "w", "x", "X", "r", "l", "c", "d", "m", "z", "up", "down"),
    ),
    "OPT": (
        OptimiseView,
        ("s", "w", "x", "X", "r", "l", "c", "d", "m", "h", "v", "enter", "up", "down"),
    ),
    "FRONT": (
        FrontierView,
        ("s", "w", "x", "X", "r", "l", "z", "c", "j", "h", "m", "v", "left", "right"),
    ),
}
_SCROLL_WORDS = "↑ ↓ PgUp PgDn Home End scroll"
_MOVE_WORDS = "↑ ↓ move"
_JUMP_WORDS = "PgUp PgDn Home End jump"
_ENTER_WORDS = "↵ opens"
# What the Analytics screens share is said once, then each one's own keys.
_ANALYSIS_HELP_WORDS = (
    "s/w source/window",
    "x/X out/back",
    "r reload",
)
# The help merges the screens into family lines (scroll, row cursor, paging and one line
# for FA), so a function is named on every line of its family and each word listed here
# must be on one of them. The screens of _ROW_CURSOR_FUNCTIONS keep a row cursor on the
# arrows, so they never share the line that says the arrows scroll.
_HELP_WORDS_BY_FUNCTION = {
    "SEC": (_MOVE_WORDS, _JUMP_WORDS, _ENTER_WORDS, "r reload"),
    "DES": (_SCROLL_WORDS, "r reload"),
    "FA": ("1-6 mode", "y annual", "m quarterly", "g chart", "esc back", "r reload"),
    "ANR": ("n/p page", _SCROLL_WORDS, "r reload"),
    "HDS": (_SCROLL_WORDS, "r reload"),
    "INS": ("n/p page", _SCROLL_WORDS, "r reload"),
    "OMON": ("OMON n/p expiry", _SCROLL_WORDS, "r reload"),
    "FIL": ("n/p page", "FIL 1-7 form", _MOVE_WORDS, _JUMP_WORDS, "r reload"),
    "N": ("n/p page", _ENTER_WORDS, _MOVE_WORDS, _JUMP_WORDS, "r reload"),
    "EVT": (_SCROLL_WORDS, "r reload"),
    "CAL": (
        "n/p page",
        _ENTER_WORDS,
        "CAL 1-4 calendar",
        "w window",
        _MOVE_WORDS,
        _JUMP_WORDS,
        "r reload",
    ),
    "HOLD": (_MOVE_WORDS, _ENTER_WORDS, "r reload"),
    "MIX": (_SCROLL_WORDS, "r reload"),
    "TICKETS": (_MOVE_WORDS, _ENTER_WORDS, "r reload"),
    "ECO": (_MOVE_WORDS, _ENTER_WORDS, "ECO FX esc", "r reload"),
    "FX": (_MOVE_WORDS, _ENTER_WORDS, "ECO FX esc", "r reload"),
    "MKTS": (_MOVE_WORDS, _ENTER_WORDS, "MKTS ECO FX esc", "r reload"),
    "TOP": ("n/p page", _MOVE_WORDS, _ENTER_WORDS, _JUMP_WORDS, "r reload"),
    "RISK": (*_ANALYSIS_HELP_WORDS, "RISK m"),
    "PORT": (*_ANALYSIS_HELP_WORDS, "PORT m c h"),
    "CORR": (*_ANALYSIS_HELP_WORDS, "CORR l v m h ↵ ⌫"),
    "EST": (*_ANALYSIS_HELP_WORDS, "EST l m"),
    "VIEWS": (*_ANALYSIS_HELP_WORDS, "VIEWS l c d m z ↑↓"),
    "OPT": (*_ANALYSIS_HELP_WORDS, "OPT l c d m h v ↵ ↑↓"),
    "FRONT": (*_ANALYSIS_HELP_WORDS, "FRONT l z c j h m v ← →"),
    "LIST": (
        "s/w source/window",
        "LIST s/w source/window l c m d",
        "+/- i linked",
        _MOVE_WORDS,
        _ENTER_WORDS,
        "r reload",
    ),
}
_ROW_CURSOR_FUNCTIONS = (
    "CORR",
    "LIST",
    "VIEWS",
    "OPT",
    "SEC",
    "FIL",
    "N",
    "CAL",
    "HOLD",
    "TICKETS",
    "ECO",
    "FX",
    "MKTS",
    "TOP",
)
_HELP_BODY_LINES = 21
_HELP_TOKEN_BREAKS = re.compile(r"[\s/,:;()]+")


def _bound_keys(view_class: type[ShellView]) -> set[str]:
    """Every key the class binds itself or inherits, as Textual spells it."""
    return {
        key
        for klass in view_class.__mro__
        for binding in vars(klass).get("BINDINGS", ())
        if isinstance(binding, Binding)
        for key in binding.key.split(",")
    }


def _help_lines_naming(code: str) -> list[str]:
    """The help lines that carry ``code`` as a word of its own."""
    return [
        row for row in _HELP_TEXT.splitlines() if code in _HELP_TOKEN_BREAKS.split(row)
    ]


@pytest.mark.parametrize("code", list(_HELP_WORDS_BY_FUNCTION))
def test_the_help_names_each_instrument_function_with_the_keys_of_its_family(
    code,
) -> None:
    lines = _help_lines_naming(code)

    assert lines
    for words in _HELP_WORDS_BY_FUNCTION[code]:
        assert any(words in row for row in lines), words


@pytest.mark.parametrize("code", _ROW_CURSOR_FUNCTIONS)
def test_the_help_never_says_the_arrows_scroll_a_screen_that_moves_a_row(code) -> None:
    for row in _help_lines_naming(code):
        assert _SCROLL_WORDS not in row, row


def test_the_help_names_every_function_the_registry_adds_to_the_ten() -> None:
    for function in FUNCTIONS[len(tui_views.VIEW_SPECS) :]:
        assert _help_lines_naming(function.code), function.code


def test_the_help_body_stays_within_the_dialog_of_an_80_by_24_terminal() -> None:
    assert len(_HELP_TEXT.splitlines()) <= _HELP_BODY_LINES


@pytest.mark.parametrize("code", list(_HELP_KEYS_BY_FUNCTION))
def test_every_key_the_help_names_for_an_instrument_function_is_bound(code) -> None:
    view_class, keys = _HELP_KEYS_BY_FUNCTION[code]

    assert set(keys) <= _bound_keys(view_class)


def test_the_hooks_of_the_base_are_for_a_subclass_to_fill() -> None:
    view = InstrumentView("sec", "Security")
    result = observe.InstrumentRead(
        "AAA", observe.InstrumentStatus.OK, None, None, None, None
    )

    assert view.read_key() is None
    with pytest.raises(NotImplementedError):
        view.read(object(), "AAA")
    with pytest.raises(NotImplementedError):
        view.paint(result)


def test_a_screen_has_no_controls_of_its_own_unless_it_composes_some() -> None:
    assert list(InstrumentView("sec", "Security").compose_controls()) == []


@pytest.mark.asyncio
async def test_the_controls_of_a_screen_sit_between_the_toolbar_and_the_sentences(
    instrument_env, world, controls_probe_keys
) -> None:
    app = _make_shell(instrument_env)
    async with app.run_test(size=_SIZE) as pilot:
        view = await _open(app, pilot)

        assert [child.id for child in view.children[:4]] == [
            "instrument-toolbar",
            "probe-controls",
            "instrument-banner",
            "instrument-message",
        ]


@pytest.mark.asyncio
@pytest.mark.parametrize("symbol", [None, "ZZZ"])
async def test_the_controls_stay_on_screen_while_the_content_is_a_sentence(
    instrument_env, world, controls_probe_keys, symbol
) -> None:
    app = _make_shell(instrument_env)
    async with app.run_test(size=_SIZE) as pilot:
        view = await _open(app, pilot, symbol)
        await _load(app, pilot)

        assert not view.query_one(_CONTENT).display
        assert view.query_one("#probe-controls").display
        assert any("controls" in row for row in _screen_lines(app))


@pytest.mark.asyncio
async def test_the_controls_stay_on_screen_when_the_read_fails(
    instrument_env, world, controls_probe_keys
) -> None:
    world.errors["instrument_for"] = _database_error()
    app = _make_shell(instrument_env)
    async with app.run_test(size=_SIZE) as pilot:
        view = await _open(app, pilot, "AAA")
        await _load(app, pilot)

        assert "could not read AAA" in view.message_text
        assert not view.query_one(_CONTENT).display
        assert any("controls" in row for row in _screen_lines(app))


# --- when it reads ---------------------------------------------------------------


@pytest.mark.asyncio
async def test_no_symbol_means_no_read(instrument_env, world, probe_keys) -> None:
    app = _make_shell(instrument_env)
    async with app.run_test(size=_SIZE) as pilot:
        view = await _open(app, pilot)
        await _load(app, pilot)
        await _load(app, pilot)

        assert world.calls == []
        assert view.read_calls == []
        assert view.shown_symbol is None


@pytest.mark.asyncio
async def test_a_hidden_screen_reads_nothing_and_reads_once_when_shown(
    instrument_env, world, probe_keys
) -> None:
    app = _make_shell(instrument_env)
    async with app.run_test(size=_SIZE) as pilot:
        view = await _open(app, pilot)
        app.workspace.show("posture")
        await pilot.pause()
        assert not view.display

        app.workspace.set_ticker("AAA")
        await _load(app, pilot)
        await _load(app, pilot)
        assert world.calls == []

        app.workspace.show("sec")
        await pilot.pause()
        await _load(app, pilot)
        await _load(app, pilot)
        await _load(app, pilot)

        assert _reads(world) == 1
        assert view.shown_symbol == "AAA"
        assert [result.symbol for result in view.painted] == ["AAA"]


@pytest.mark.asyncio
async def test_a_poll_for_a_hidden_screen_returns_no_task(
    instrument_env, world, probe_keys
) -> None:
    app = _make_shell(instrument_env)
    async with app.run_test(size=_SIZE) as pilot:
        view = await _open(app, pilot)
        app.workspace.show("posture")
        await pilot.pause()
        app.workspace.set_ticker("AAA")

        assert not view.display
        assert view.poll_task() is None

        app.workspace.show("sec")
        await pilot.pause()

        assert view.poll_task() is not None


@pytest.mark.asyncio
async def test_a_second_symbol_replaces_the_first(
    instrument_env, world, probe_keys
) -> None:
    app = _make_shell(instrument_env)
    async with app.run_test(size=_SIZE) as pilot:
        view = await _open(app, pilot, "AAA")
        await _load(app, pilot)
        assert view.shown_symbol == "AAA"

        app.workspace.set_ticker("BBB")
        await _load(app, pilot)

        assert view.shown_symbol == "BBB"
        assert [result.symbol for result in view.painted] == ["AAA", "BBB"]
        assert _reads(world) == 2


@pytest.mark.asyncio
async def test_nothing_changing_means_no_second_read(
    instrument_env, world, probe_keys
) -> None:
    app = _make_shell(instrument_env)
    async with app.run_test(size=_SIZE) as pilot:
        await _open(app, pilot, "AAA")
        await _load(app, pilot)
        await _load(app, pilot)
        await _load(app, pilot)

        assert _reads(world) == 1


# --- reading at once, without waiting for the poll tick --------------------------
#
# The shell's poll interval is 30 s in these tests, so a read that shows up at all
# started because a view asked for it, not because a timer ticked.


def _count_polls(app: ShellApp, monkeypatch: pytest.MonkeyPatch) -> list[None]:
    """Record every call of the shell's view poll, keeping what it does."""
    polls: list[None] = []
    original = app._poll_visible_views

    def counting() -> None:
        polls.append(None)
        original()

    monkeypatch.setattr(app, "_poll_visible_views", counting)
    return polls


async def _shown(pilot: Pilot, view: Any, symbol: str) -> None:
    await _until(pilot, lambda: view.shown_symbol == symbol)


@pytest.mark.asyncio
async def test_linking_a_symbol_reads_it_without_waiting_for_a_tick(
    instrument_env, world, probe_keys
) -> None:
    app = _make_shell(instrument_env)
    async with app.run_test(size=_SIZE) as pilot:
        view = await _open(app, pilot)

        app.workspace.set_ticker("AAA")
        await _shown(pilot, view, "AAA")

        assert _reads(world) == 1
        assert [result.symbol for result in view.painted] == ["AAA"]


@pytest.mark.asyncio
@pytest.mark.parametrize("key", _KEYS)
async def test_every_instrument_screen_reads_a_linked_symbol_at_once(
    instrument_env, world, key
) -> None:
    app = _make_shell(instrument_env)
    async with app.run_test(size=_SIZE) as pilot:
        view = await open_view(app, key, pilot)
        assert isinstance(view, InstrumentView)

        app.workspace.set_ticker("AAA")
        await _shown(pilot, view, "AAA")
        await pilot.pause()

        assert _reads(world) == _LOOKUPS_PER_READ.get(key, 1)


@pytest.mark.asyncio
@pytest.mark.parametrize("key", _KEYS)
async def test_opening_a_function_from_the_menu_reads_the_linked_symbol_at_once(
    instrument_env, world, key
) -> None:
    app = _make_shell(instrument_env)
    async with app.run_test(size=_SIZE) as pilot:
        app.workspace.set_ticker("AAA")
        await pilot.pause()
        assert world.calls == []

        view = await open_view(app, key, pilot)
        assert isinstance(view, InstrumentView)
        await _shown(pilot, view, "AAA")
        await pilot.pause()

        assert _reads(world) == _LOOKUPS_PER_READ.get(key, 1)


@pytest.mark.asyncio
async def test_a_second_symbol_is_read_at_once_too(
    instrument_env, world, probe_keys
) -> None:
    app = _make_shell(instrument_env)
    async with app.run_test(size=_SIZE) as pilot:
        view = await _open(app, pilot, "AAA")
        await _shown(pilot, view, "AAA")

        app.workspace.set_ticker("BBB")
        await _shown(pilot, view, "BBB")

        assert [result.symbol for result in view.painted] == ["AAA", "BBB"]


@pytest.mark.asyncio
async def test_a_screen_shown_with_a_symbol_already_linked_reads_when_refreshed(
    instrument_env, world, probe_keys
) -> None:
    app = _make_shell(instrument_env)
    async with app.run_test(size=_SIZE) as pilot:
        view = await _open(app, pilot)
        app.workspace.show("posture")
        await pilot.pause()
        app.workspace.set_ticker("AAA")
        await pilot.pause()
        assert world.calls == []

        app.workspace.show("sec")
        view.refresh_view()
        await _shown(pilot, view, "AAA")

        assert _reads(world) == 1


@pytest.mark.asyncio
async def test_reload_by_key_and_by_button_reads_again_at_once(
    instrument_env, world, probe_keys
) -> None:
    app = _make_shell(instrument_env)
    async with app.run_test(size=_SIZE) as pilot:
        view = await _open(app, pilot, "AAA")
        await _shown(pilot, view, "AAA")
        assert _reads(world) == 1

        await pilot.press("r")
        await _until(pilot, lambda: _reads(world) == 2)
        await _until(pilot, lambda: len(view.painted) == 2)

        await pilot.click("#instrument-reload")
        await _until(pilot, lambda: _reads(world) == 3)
        await _until(pilot, lambda: len(view.painted) == 3)


@pytest.mark.asyncio
async def test_an_immediate_read_does_not_double_a_read_that_is_out(
    instrument_env, world, probe_keys
) -> None:
    started, gate = threading.Event(), threading.Event()
    app = _make_shell(instrument_env)
    async with app.run_test(size=_SIZE) as pilot:
        view = await _open(app, pilot)
        view.gates["AAA"] = (started, gate)
        app.workspace.set_ticker("AAA")
        await _until(pilot, started.is_set)

        view.action_reload()
        view.refresh_view()
        await pilot.pause()
        await pilot.pause()
        assert len(view.read_calls) == 1

        gate.set()
        await _shown(pilot, view, "AAA")
        await pilot.pause()
        assert len(view.read_calls) == 1


@pytest.mark.asyncio
async def test_a_view_with_a_current_read_schedules_no_other_when_repainted(
    instrument_env, world, probe_keys, monkeypatch
) -> None:
    app = _make_shell(instrument_env)
    async with app.run_test(size=_SIZE) as pilot:
        view = await _open(app, pilot, "AAA")
        await _shown(pilot, view, "AAA")
        await pilot.pause()
        polls = _count_polls(app, monkeypatch)

        for _ in range(5):
            view.refresh_view()
        app._refresh()
        await pilot.pause()

        assert polls == []
        assert _reads(world) == 1


@pytest.mark.asyncio
async def test_the_shell_poll_does_not_set_off_a_second_poll(
    instrument_env, world, probe_keys, monkeypatch
) -> None:
    app = _make_shell(instrument_env)
    async with app.run_test(size=_SIZE) as pilot:
        view = await _open(app, pilot, "AAA")
        await _shown(pilot, view, "AAA")
        await pilot.pause()
        polls = _count_polls(app, monkeypatch)

        app._poll()
        await app.workers.wait_for_complete()
        await pilot.pause()
        await pilot.pause()

        assert len(polls) == 1
        assert _reads(world) == 1


@pytest.mark.asyncio
async def test_a_failed_read_is_not_read_again_by_a_repaint(
    instrument_env, world, probe_keys, monkeypatch
) -> None:
    world.errors["instrument_for"] = _database_error()
    app = _make_shell(instrument_env)
    async with app.run_test(size=_SIZE) as pilot:
        view = await _open(app, pilot)
        app.workspace.set_ticker("AAA")
        await _until(pilot, lambda: "could not read" in view.message_text)
        polls = _count_polls(app, monkeypatch)

        view.refresh_view()
        app._refresh()
        await pilot.pause()
        await pilot.pause()

        assert polls == []
        assert _reads(world) == 1


@pytest.mark.asyncio
async def test_a_hidden_screen_schedules_no_read_when_linked_or_repainted(
    instrument_env, world, probe_keys, monkeypatch
) -> None:
    app = _make_shell(instrument_env)
    async with app.run_test(size=_SIZE) as pilot:
        view = await _open(app, pilot)
        app.workspace.show("posture")
        await pilot.pause()
        assert not view.display
        polls = _count_polls(app, monkeypatch)

        app.workspace.set_ticker("AAA")
        for _ in range(3):
            view.refresh_view()
        view.action_reload()
        await pilot.pause()
        await pilot.pause()

        assert polls == []
        assert world.calls == []


@pytest.mark.asyncio
async def test_linking_schedules_one_poll_and_relinking_the_same_symbol_none(
    instrument_env, world, probe_keys, monkeypatch
) -> None:
    app = _make_shell(instrument_env)
    async with app.run_test(size=_SIZE) as pilot:
        view = await _open(app, pilot)
        polls = _count_polls(app, monkeypatch)

        app.workspace.set_ticker("AAA")
        await _shown(pilot, view, "AAA")
        await pilot.pause()
        assert len(polls) == 1

        app.workspace.set_ticker("AAA")
        app.workspace.set_ticker(None)
        await pilot.pause()
        assert len(polls) == 1


def test_a_view_that_is_not_mounted_can_be_given_a_symbol() -> None:
    view = InstrumentView("sec", "Security")

    view.set_ticker("AAA")

    assert view.symbol == "AAA"


@pytest.mark.asyncio
async def test_clearing_the_ticker_goes_back_to_the_no_link_text(
    instrument_env, world, probe_keys
) -> None:
    app = _make_shell(instrument_env)
    async with app.run_test(size=_SIZE) as pilot:
        view = await _open(app, pilot, "AAA")
        await _load(app, pilot)
        assert view.query_one(_CONTENT).display

        app.workspace.set_ticker(None)
        await _load(app, pilot)

        assert view.shown_symbol is None
        assert view.message_text == NO_LINK
        assert not view.query_one(_CONTENT).display


@pytest.mark.asyncio
async def test_the_symbol_is_read_exactly_as_it_was_handed_over(
    instrument_env, world, probe_keys
) -> None:
    app = _make_shell(instrument_env)
    async with app.run_test(size=_SIZE) as pilot:
        view = await _open(app, pilot)
        view.set_ticker("aaa")
        await _load(app, pilot)

        assert view.read_calls == [("aaa", "overview")]
        assert view.message_text == unknown_symbol("aaa")


# --- answers that arrive too late ------------------------------------------------


@pytest.mark.asyncio
async def test_an_answer_for_a_symbol_left_behind_is_dropped(
    instrument_env, world, probe_keys
) -> None:
    started, gate = threading.Event(), threading.Event()
    app = _make_shell(instrument_env)
    async with app.run_test(size=_SIZE) as pilot:
        view = await _open(app, pilot)
        view.gates["AAA"] = (started, gate)
        app.workspace.set_ticker("AAA")
        await _until(pilot, started.is_set)
        app.workspace.set_ticker("BBB")

        # No tick repaints a view while its read runs, so the switch shows at once.
        assert view.message_text.startswith("reading BBB")
        assert not view.query_one(_CONTENT).display

        gate.set()
        await app.workers.wait_for_complete()
        await pilot.pause()

        assert view.shown_symbol is None
        assert view.painted == []

        await _load(app, pilot)

        assert view.shown_symbol == "BBB"
        assert [result.symbol for result in view.painted] == ["BBB"]


@pytest.mark.asyncio
async def test_an_answer_for_a_mode_left_behind_is_dropped_and_read_again(
    instrument_env, world, probe_keys
) -> None:
    started, gate = threading.Event(), threading.Event()
    app = _make_shell(instrument_env)
    async with app.run_test(size=_SIZE) as pilot:
        view = await _open(app, pilot)
        view.gates["AAA"] = (started, gate)
        app.workspace.set_ticker("AAA")
        await _until(pilot, started.is_set)
        view.mode = "other"
        gate.set()
        await app.workers.wait_for_complete()
        await pilot.pause()

        assert view.painted == []

        await _load(app, pilot)

        assert len(view.painted) == 1
        assert view.read_calls[-1] == ("AAA", "other")
        assert view.shown_symbol == "AAA"


@pytest.mark.asyncio
async def test_changing_the_key_reads_again(instrument_env, world, probe_keys) -> None:
    app = _make_shell(instrument_env)
    async with app.run_test(size=_SIZE) as pilot:
        view = await _open(app, pilot, "AAA")
        await _load(app, pilot)
        view.mode = "other"
        await _load(app, pilot)
        await _load(app, pilot)

        assert view.read_calls == [("AAA", "overview"), ("AAA", "other")]
        assert len(view.painted) == 2


@pytest.mark.asyncio
async def test_an_older_answer_of_the_same_request_is_dropped_after_a_reload(
    instrument_env, world, probe_keys
) -> None:
    app = _make_shell(instrument_env)
    async with app.run_test(size=_SIZE) as pilot:
        view = await _open(app, pilot)
        view.set_ticker("AAA")
        first = view.poll_task()
        view.action_reload()
        second = view.poll_task()
        assert first is not None and second is not None
        (read_first, apply_first), (read_second, apply_second) = first, second
        late, current = read_first(), read_second()

        apply_second(current)
        apply_first(late)

        assert len(view.painted) == 1
        assert view.shown_symbol == "AAA"


# --- what the base says itself ---------------------------------------------------


@pytest.mark.asyncio
async def test_an_unknown_symbol_is_a_sentence_and_nothing_is_painted(
    instrument_env, world, probe_keys
) -> None:
    app = _make_shell(instrument_env)
    async with app.run_test(size=_SIZE) as pilot:
        view = await _open(app, pilot, "ZZZ")
        await _load(app, pilot)

        assert view.message_text == unknown_symbol("ZZZ")
        assert view.painted == []
        assert not view.query_one(_CONTENT).display
        assert any(unknown_symbol("ZZZ") in row for row in _screen_lines(app))


@pytest.mark.asyncio
async def test_a_symbol_with_markup_and_an_escape_is_drawn_literally(
    instrument_env, world, probe_keys
) -> None:
    app = _make_shell(instrument_env)
    async with app.run_test(size=_SIZE) as pilot:
        view = await _open(app, pilot)
        view.set_ticker("[red]x[/]\x1b[31m")
        await _load(app, pilot)

        assert "\x1b" not in view.message_text
        assert "[red]x[/]" in view.message_text
        assert any("[red]x[/]" in row for row in _screen_lines(app))


@pytest.mark.asyncio
async def test_a_delisted_listing_shows_the_banner_above_what_it_has(
    instrument_env, world, probe_keys
) -> None:
    app = _make_shell(instrument_env)
    async with app.run_test(size=_SIZE) as pilot:
        view = await _open(app, pilot, "OLD")
        await _load(app, pilot)

        banner = delisted_banner("OLD", _DELISTED_ON)
        assert view.banner_text == banner
        assert view.message_text == ""
        assert [result.status for result in view.painted] == [
            observe.InstrumentStatus.DELISTED
        ]
        assert view.query_one(_CONTENT).display
        rows = _screen_lines(app)
        banner_row = next(at for at, row in enumerate(rows) if banner in row)
        body_row = next(at for at, row in enumerate(rows) if "OLD overview" in row)
        assert banner_row < body_row


@pytest.mark.asyncio
async def test_a_listing_with_nothing_stored_is_still_painted_by_the_screen(
    instrument_env, world, probe_keys
) -> None:
    app = _make_shell(instrument_env)
    async with app.run_test(size=_SIZE) as pilot:
        view = await _open(app, pilot, "EMPTY")
        await _load(app, pilot)

        assert [result.status for result in view.painted] == [
            observe.InstrumentStatus.NO_DATA
        ]
        assert view.banner_text == ""
        assert view.message_text == ""
        assert view.query_one(_CONTENT).display


@pytest.mark.asyncio
async def test_the_screen_says_it_is_reading_until_the_answer_comes(
    instrument_env, world, probe_keys
) -> None:
    started, gate = threading.Event(), threading.Event()
    app = _make_shell(instrument_env)
    async with app.run_test(size=_SIZE) as pilot:
        view = await _open(app, pilot)
        view.gates["AAA"] = (started, gate)
        app.workspace.set_ticker("AAA")
        await _until(pilot, started.is_set)

        assert "AAA" in view.message_text
        assert "reading" in view.message_text
        assert not view.query_one(_CONTENT).display

        gate.set()
        await app.workers.wait_for_complete()
        await pilot.pause()

        assert view.message_text == ""
        assert view.query_one(_CONTENT).display


# --- a failed read ---------------------------------------------------------------


@pytest.mark.asyncio
async def test_a_failed_read_offers_reload_and_shows_no_technical_detail(
    instrument_env, world, probe_keys, caplog
) -> None:
    caplog.set_level(logging.WARNING, logger=_LOGGER)
    world.errors["instrument_for"] = _database_error()
    app = _make_shell(instrument_env)
    async with app.run_test(size=_SIZE) as pilot:
        view = await _open(app, pilot, "AAA")
        await _load(app, pilot)

        assert view.message_text == "could not read AAA; press Reload (r)"
        assert not view.query_one(_CONTENT).display
        assert view.painted == []
        screen = "\n".join(_screen_lines(app))
        assert "could not read AAA" in screen
        for detail in ("OperationalError", "sqlstate", "57014", "hunter2", "SELECT"):
            assert detail not in screen
    assert len(_messages(caplog)) == 1
    logged = _messages(caplog)[0]
    assert "OperationalError" in logged
    assert "sqlstate 57014" in logged
    assert "hunter2" not in logged
    assert "SELECT" not in logged


@pytest.mark.asyncio
async def test_a_failure_that_names_a_host_and_port_shows_none_of_it_on_screen(
    instrument_env, world, probe_keys, caplog
) -> None:
    caplog.set_level(logging.WARNING, logger=_LOGGER)
    world.errors["instrument_for"] = ConnectionError(
        'connection to server at "10.0.0.5", port 5432 failed'
    )
    app = _make_shell(instrument_env)
    async with app.run_test(size=_SIZE) as pilot:
        view = await _open(app, pilot, "AAA")
        await _load(app, pilot)

        screen = "\n".join(_screen_lines(app))
        assert view.message_text == "could not read AAA; press Reload (r)"
        for detail in ("10.0.0.5", "5432", "ConnectionError"):
            assert detail not in screen
            assert detail not in view.message_text
    assert any("10.0.0.5" in line for line in _messages(caplog))


@pytest.mark.asyncio
async def test_a_failure_is_not_read_again_until_reload_and_logged_once(
    instrument_env, world, probe_keys, caplog
) -> None:
    caplog.set_level(logging.WARNING, logger=_LOGGER)
    world.errors["instrument_for"] = _database_error()
    app = _make_shell(instrument_env)
    async with app.run_test(size=_SIZE) as pilot:
        view = await _open(app, pilot, "AAA")
        await _load(app, pilot)
        await _load(app, pilot)
        assert _reads(world) == 1

        for _ in range(3):
            view.action_reload()
            await _load(app, pilot)

        assert _reads(world) == 4
    assert len(_messages(caplog)) == 1


@pytest.mark.asyncio
async def test_reload_recovers_and_a_later_failure_is_logged_again(
    instrument_env, world, probe_keys, caplog
) -> None:
    caplog.set_level(logging.WARNING, logger=_LOGGER)
    world.errors["instrument_for"] = _database_error()
    app = _make_shell(instrument_env)
    async with app.run_test(size=_SIZE) as pilot:
        view = await _open(app, pilot, "AAA")
        await _load(app, pilot)
        world.errors.clear()

        view.action_reload()
        await _load(app, pilot)

        assert view.message_text == ""
        assert view.query_one(_CONTENT).display
        assert view.shown_symbol == "AAA"

        world.errors["instrument_for"] = _database_error()
        view.action_reload()
        await _load(app, pilot)
    assert len(_messages(caplog)) == 2


@pytest.mark.asyncio
async def test_a_failed_reload_keeps_what_was_painted_and_says_so(
    instrument_env, world, probe_keys
) -> None:
    app = _make_shell(instrument_env)
    async with app.run_test(size=_SIZE) as pilot:
        view = await _open(app, pilot, "AAA")
        await _load(app, pilot)
        world.errors["instrument_for"] = ConnectionError("down")

        view.action_reload()
        await _load(app, pilot)

        assert view.message_text == (
            "could not refresh AAA; showing the last read; press Reload (r)"
        )
        assert "ConnectionError" not in view.message_text
        assert view.query_one(_CONTENT).display
        assert view.shown_symbol == "AAA"


@pytest.mark.asyncio
async def test_the_text_of_a_failure_never_reaches_the_screen(
    instrument_env, world, probe_keys
) -> None:
    world.errors["instrument_for"] = ConnectionError("down \x1b[2J now")
    app = _make_shell(instrument_env)
    async with app.run_test(size=_SIZE) as pilot:
        view = await _open(app, pilot, "AAA")
        await _load(app, pilot)

        assert view.message_text == "could not read AAA; press Reload (r)"
        assert "\x1b" not in "\n".join(_screen_lines(app))


@pytest.mark.asyncio
async def test_a_failure_for_a_symbol_left_behind_is_not_shown(
    instrument_env, world, probe_keys
) -> None:
    started, gate = threading.Event(), threading.Event()
    world.errors["instrument_for"] = ConnectionError("down")
    app = _make_shell(instrument_env)
    async with app.run_test(size=_SIZE) as pilot:
        view = await _open(app, pilot)
        view.gates["AAA"] = (started, gate)
        app.workspace.set_ticker("AAA")
        await _until(pilot, started.is_set)
        app.workspace.set_ticker("BBB")
        gate.set()
        await app.workers.wait_for_complete()
        await pilot.pause()

        assert "ConnectionError" not in view.message_text
        assert view.message_text.startswith("reading BBB")

        world.errors.clear()
        await _load(app, pilot)

        assert view.shown_symbol == "BBB"
        assert view.message_text == ""


# --- reload ----------------------------------------------------------------------


@pytest.mark.asyncio
async def test_the_r_key_reads_again(instrument_env, world, probe_keys) -> None:
    app = _make_shell(instrument_env)
    async with app.run_test(size=_SIZE) as pilot:
        await _open(app, pilot, "AAA")
        await _load(app, pilot)
        assert _reads(world) == 1

        await pilot.press("r")
        await _load(app, pilot)

        assert _reads(world) == 2


@pytest.mark.asyncio
async def test_the_reload_button_reads_again(instrument_env, world, probe_keys) -> None:
    app = _make_shell(instrument_env)
    async with app.run_test(size=_SIZE) as pilot:
        view = await _open(app, pilot, "AAA")
        await _load(app, pilot)
        button = view.query_one("#instrument-reload", Button)
        assert str(button.label) == "Reload"

        await pilot.click("#instrument-reload")
        await _load(app, pilot)

        assert _reads(world) == 2


@pytest.mark.asyncio
async def test_a_reload_with_no_symbol_reads_nothing(
    instrument_env, world, probe_keys
) -> None:
    app = _make_shell(instrument_env)
    async with app.run_test(size=_SIZE) as pilot:
        view = await _open(app, pilot)

        view.action_reload()
        await _load(app, pilot)

        assert world.calls == []
        assert view.message_text == NO_LINK


# --- the scroll keys and the reader's place in the body ----------------------------


@pytest.mark.asyncio
async def test_a_screen_with_a_body_scroll_forwards_the_page_home_and_end_keys(
    instrument_env, world, scrolling_probe_keys
) -> None:
    app = _make_shell(instrument_env)
    async with app.run_test(size=_SIZE) as pilot:
        view = await _open(app, pilot, "AAA")
        await _load(app, pilot)
        scroll = view.query_one(f"#{_SCROLL_ID}", VerticalScroll)
        assert scroll.max_scroll_y > 0
        assert scroll.scroll_y == 0

        await pilot.press("pagedown")
        await scrolled_until(pilot, scroll, lambda: scroll.scroll_y > 0)
        assert 0 < scroll.scroll_y < scroll.max_scroll_y
        await pilot.press("end")
        await scrolled_until(
            pilot, scroll, lambda: scroll.scroll_y == scroll.max_scroll_y
        )
        await pilot.press("home")
        await scrolled_until(pilot, scroll, lambda: scroll.scroll_y == 0)


@pytest.mark.asyncio
async def test_a_screen_without_a_body_scroll_does_not_claim_the_scroll_keys(
    instrument_env, world, catching_probe_keys
) -> None:
    app = _make_shell(instrument_env)
    async with app.run_test(size=_SIZE) as pilot:
        view = await _open(app, pilot, "AAA")
        await _load(app, pilot)
        catcher = view.query_one(_KeyCatcher)
        catcher.focus()
        await pilot.pause()

        handled = await app.run_action("scroll_body('scroll_up')", view)
        await pilot.press("up", "down")
        await pilot.pause()

        assert handled is False
        assert catcher.keys == ["up", "down"]


@pytest.mark.asyncio
async def test_a_new_symbol_starts_at_the_top_and_a_reload_keeps_the_place(
    instrument_env, world, scrolling_probe_keys
) -> None:
    app = _make_shell(instrument_env)
    async with app.run_test(size=_SIZE) as pilot:
        view = await _open(app, pilot, "AAA")
        await _load(app, pilot)
        scroll = view.query_one(f"#{_SCROLL_ID}", VerticalScroll)
        scroll.scroll_end(animate=False)
        await scrolled_until(pilot, scroll, lambda: scroll.scroll_y > 0)
        place = scroll.scroll_y

        view.action_reload()
        await _load(app, pilot)

        assert len(view.painted) == 2
        assert scroll.scroll_y == place

        app.workspace.set_ticker("BBB")
        await _load(app, pilot)
        await scrolled_until(pilot, scroll, lambda: scroll.scroll_y == 0)

        assert view.shown_symbol == "BBB"


@pytest.mark.asyncio
async def test_a_symbol_drawn_again_after_a_sentence_starts_at_the_top(
    instrument_env, world, scrolling_probe_keys
) -> None:
    app = _make_shell(instrument_env)
    async with app.run_test(size=_SIZE) as pilot:
        view = await _open(app, pilot, "AAA")
        await _load(app, pilot)
        scroll = view.query_one(f"#{_SCROLL_ID}", VerticalScroll)
        scroll.scroll_end(animate=False)
        await scrolled_until(pilot, scroll, lambda: scroll.scroll_y > 0)

        app.workspace.set_ticker("EMPTY")
        await _load(app, pilot)
        app.workspace.set_ticker("AAA")
        await _load(app, pilot)
        await scrolled_until(pilot, scroll, lambda: scroll.scroll_y == 0)

        assert [result.symbol for result in view.painted] == ["AAA", "EMPTY", "AAA"]


# --- the detail channel: a second read inside a screen -----------------------------

_DETAIL_NOTE = "#instrument-detail-note"
_DETAIL_SENTENCE = "could not read the probe detail; press Reload (r)"
_HOST_AND_PORT = 'connection to server at "10.0.0.5", port 5432 failed'


async def _open_detail(
    app: ShellApp, pilot: Pilot, symbol: str | None = "AAA", selection: str = "a1"
) -> _DetailProbeView:
    """Show the probe, choose ``selection`` and link ``symbol``, as a user would."""
    view = await open_view(app, "sec", pilot)
    assert isinstance(view, _DetailProbeView)
    view.selection = selection
    if symbol is not None:
        app.workspace.set_ticker(symbol)
    await pilot.pause()
    return view


async def _detail_done(pilot: Pilot, view: _DetailProbeView, count: int = 1) -> None:
    await _until(pilot, lambda: len(view.detail_painted) >= count)
    await pilot.pause()


def _gate_detail(
    view: _DetailProbeView, symbol: str, key: str
) -> tuple[threading.Event, threading.Event]:
    pair = (threading.Event(), threading.Event())
    view.detail_gates[(symbol, key)] = pair
    return pair


def test_the_detail_hooks_default_to_nothing() -> None:
    view = InstrumentView("sec", "Security")

    assert view.detail_key() is None
    assert view.read_detail(object(), "AAA", "key") is None
    assert view.paint_detail("key", None) is None


@pytest.mark.asyncio
async def test_a_view_with_no_hooks_has_an_empty_note_and_reads_nothing_more(
    instrument_env, world, probe_keys
) -> None:
    app = _make_shell(instrument_env)
    async with app.run_test(size=_SIZE) as pilot:
        view = await _open(app, pilot, "AAA")
        await _load(app, pilot)
        await _load(app, pilot)

        note = view.query_one(_DETAIL_NOTE, Static)
        assert view.detail_note_text == ""
        assert not note.display
        assert view.poll_task() is None
        assert _reads(world) == 1


@pytest.mark.asyncio
async def test_the_detail_is_read_after_the_list_is_painted_not_before(
    instrument_env, world, detail_probe_keys
) -> None:
    app = _make_shell(instrument_env)
    async with app.run_test(size=_SIZE) as pilot:
        view = await _open_detail(app, pilot)
        await _detail_done(pilot, view)

        assert view.events == [
            "read AAA",
            "paint AAA",
            "read_detail a1",
            "paint_detail a1",
        ]
        assert view.detail_painted == [("a1", "AAA:a1")]
        assert view.detail_note_text == ""


@pytest.mark.asyncio
async def test_the_detail_waits_for_the_list_when_polled_directly(
    instrument_env, world, detail_probe_keys
) -> None:
    app = _make_shell(instrument_env)
    async with app.run_test(size=_SIZE) as pilot:
        view = await open_view(app, "sec", pilot)
        assert isinstance(view, _DetailProbeView)
        view.selection = "a1"
        view.set_ticker("AAA")

        primary = view.poll_task()
        assert primary is not None
        # The list read is out, so there is no detail to ask for yet.
        assert view.poll_task() is None

        read, apply = primary
        apply(read())
        detail = view.poll_task()
        assert detail is not None
        assert view.detail_calls == []

        read, apply = detail
        apply(read())

        assert view.detail_painted == [("a1", "AAA:a1")]
        assert view.poll_task() is None


@pytest.mark.asyncio
async def test_no_selection_means_no_detail_read(
    instrument_env, world, detail_probe_keys
) -> None:
    app = _make_shell(instrument_env)
    async with app.run_test(size=_SIZE) as pilot:
        view = await _open(app, pilot)
        app.workspace.set_ticker("AAA")
        await _shown(pilot, view, "AAA")
        await _load(app, pilot)
        await _load(app, pilot)

        assert isinstance(view, _DetailProbeView)
        assert view.detail_calls == []
        assert view.poll_task() is None


@pytest.mark.asyncio
async def test_a_read_detail_is_not_read_again_while_nothing_changes(
    instrument_env, world, detail_probe_keys, monkeypatch
) -> None:
    app = _make_shell(instrument_env)
    async with app.run_test(size=_SIZE) as pilot:
        view = await _open_detail(app, pilot)
        await _detail_done(pilot, view)
        polls = _count_polls(app, monkeypatch)

        for _ in range(5):
            view.refresh_view()
        app._refresh()
        await _load(app, pilot)
        await _load(app, pilot)

        assert view.detail_calls == [("AAA", "a1")]
        assert _reads(world) == 1
        assert len(polls) == 2


@pytest.mark.asyncio
async def test_the_content_stays_on_screen_while_the_detail_read_runs(
    instrument_env, world, detail_probe_keys
) -> None:
    app = _make_shell(instrument_env)
    async with app.run_test(size=_SIZE) as pilot:
        view = await open_view(app, "sec", pilot)
        assert isinstance(view, _DetailProbeView)
        started, gate = _gate_detail(view, "AAA", "a1")
        view.selection = "a1"
        app.workspace.set_ticker("AAA")
        await _until(pilot, started.is_set)

        body = view.query_one("#probe-body", Static)
        assert view.query_one(_CONTENT).display
        assert view.message_text == ""
        assert str(body.render()) == "AAA overview"
        assert view.detail_painted == []

        gate.set()
        await _detail_done(pilot, view)
        assert str(body.render()) == "AAA overview"
        assert view.query_one(_CONTENT).display


@pytest.mark.asyncio
async def test_a_detail_answer_after_the_symbol_changed_is_dropped(
    instrument_env, world, detail_probe_keys
) -> None:
    app = _make_shell(instrument_env)
    async with app.run_test(size=_SIZE) as pilot:
        view = await open_view(app, "sec", pilot)
        assert isinstance(view, _DetailProbeView)
        started, gate = _gate_detail(view, "AAA", "a1")
        view.selection = "a1"
        app.workspace.set_ticker("AAA")
        await _until(pilot, started.is_set)

        app.workspace.set_ticker("BBB")
        gate.set()
        await _detail_done(pilot, view)

        assert view.detail_painted == [("a1", "BBB:a1")]
        assert view.shown_symbol == "BBB"


@pytest.mark.asyncio
async def test_a_detail_answer_after_the_read_key_changed_is_dropped(
    instrument_env, world, detail_probe_keys
) -> None:
    app = _make_shell(instrument_env)
    async with app.run_test(size=_SIZE) as pilot:
        view = await open_view(app, "sec", pilot)
        assert isinstance(view, _DetailProbeView)
        started, gate = _gate_detail(view, "AAA", "a1")
        view.selection = "a1"
        app.workspace.set_ticker("AAA")
        await _until(pilot, started.is_set)

        view.mode = "other"
        gate.set()
        await _detail_done(pilot, view)

        # The first answer was for the old mode, so nothing was painted from it: the
        # next paint comes after the list was read again for the new mode.
        assert view.events == [
            "read AAA",
            "paint AAA",
            "read_detail a1",
            "read AAA",
            "paint AAA",
            "read_detail a1",
            "paint_detail a1",
        ]
        assert view.read_calls[-1] == ("AAA", "other")
        assert view.detail_painted == [("a1", "AAA:a1")]


@pytest.mark.asyncio
async def test_a_detail_for_a_selection_left_behind_is_dropped_and_the_new_one_read(
    instrument_env, world, detail_probe_keys
) -> None:
    app = _make_shell(instrument_env)
    async with app.run_test(size=_SIZE) as pilot:
        view = await open_view(app, "sec", pilot)
        assert isinstance(view, _DetailProbeView)
        started, gate = _gate_detail(view, "AAA", "a1")
        view.selection = "a1"
        app.workspace.set_ticker("AAA")
        await _until(pilot, started.is_set)

        view.selection = "a2"
        view.detail_changed()
        assert view.query_one(_CONTENT).display
        gate.set()
        await _detail_done(pilot, view)

        assert view.detail_painted == [("a2", "AAA:a2")]
        assert str(view.query_one("#probe-detail", Static).render()) == "AAA:a2"
        assert _reads(world) == 1


@pytest.mark.asyncio
async def test_a_new_selection_is_read_at_once_without_a_tick(
    instrument_env, world, detail_probe_keys
) -> None:
    app = _make_shell(instrument_env)
    async with app.run_test(size=_SIZE) as pilot:
        view = await _open_detail(app, pilot)
        await _detail_done(pilot, view)

        view.selection = "a2"
        view.detail_changed()
        await _detail_done(pilot, view, 2)

        assert view.detail_painted == [("a1", "AAA:a1"), ("a2", "AAA:a2")]
        assert _reads(world) == 1


@pytest.mark.asyncio
async def test_a_selection_that_was_thrown_away_is_read_when_it_comes_back(
    instrument_env, world, detail_probe_keys
) -> None:
    app = _make_shell(instrument_env)
    async with app.run_test(size=_SIZE) as pilot:
        view = await open_view(app, "sec", pilot)
        assert isinstance(view, _DetailProbeView)
        started, gate = _gate_detail(view, "AAA", "a1")
        view.selection = "a1"
        app.workspace.set_ticker("AAA")
        await _until(pilot, started.is_set)

        view.selection = None
        view.detail_changed()
        gate.set()
        await app.workers.wait_for_complete()
        await pilot.pause()
        assert view.detail_painted == []

        view.selection = "a1"
        view.detail_changed()
        await _detail_done(pilot, view)

        assert view.detail_painted == [("a1", "AAA:a1")]


@pytest.mark.asyncio
async def test_a_failing_detail_read_shows_a_sentence_without_the_cause(
    instrument_env, world, detail_probe_keys, caplog
) -> None:
    caplog.set_level(logging.WARNING, logger=_LOGGER)
    app = _make_shell(instrument_env)
    async with app.run_test(size=_SIZE) as pilot:
        view = await open_view(app, "sec", pilot)
        assert isinstance(view, _DetailProbeView)
        view.detail_errors[("AAA", "a1")] = ConnectionError(_HOST_AND_PORT)
        view.selection = "a1"
        app.workspace.set_ticker("AAA")
        await _until(pilot, lambda: view.detail_note_text != "")

        screen = "\n".join(_screen_lines(app))
        assert view.detail_note_text == _DETAIL_SENTENCE
        assert view.query_one(_DETAIL_NOTE, Static).display
        assert _DETAIL_SENTENCE in screen
        for cause in ("10.0.0.5", "5432", "ConnectionError"):
            assert cause not in screen
            assert cause not in view.detail_note_text
        # The list and the sentence of the base are untouched by the failure.
        assert view.query_one(_CONTENT).display
        assert view.message_text == ""
        assert view.detail_painted == []
    assert any("10.0.0.5" in line for line in _messages(caplog))


@pytest.mark.asyncio
async def test_a_failed_detail_is_not_read_again_until_reload_and_logged_once(
    instrument_env, world, detail_probe_keys, caplog
) -> None:
    caplog.set_level(logging.WARNING, logger=_LOGGER)
    app = _make_shell(instrument_env)
    async with app.run_test(size=_SIZE) as pilot:
        view = await open_view(app, "sec", pilot)
        assert isinstance(view, _DetailProbeView)
        view.detail_errors[("AAA", "a1")] = _database_error()
        view.selection = "a1"
        app.workspace.set_ticker("AAA")
        await _until(pilot, lambda: view.detail_note_text != "")

        for _ in range(3):
            await _load(app, pilot)
        assert view.detail_calls == [("AAA", "a1")]

        for _ in range(2):
            view.action_reload()
            await _load(app, pilot)
            await _load(app, pilot)

        assert len(view.detail_calls) == 3
        assert view.detail_note_text == _DETAIL_SENTENCE
    assert len(_messages(caplog)) == 1


@pytest.mark.asyncio
async def test_the_note_goes_when_another_selection_reads_well(
    instrument_env, world, detail_probe_keys
) -> None:
    app = _make_shell(instrument_env)
    async with app.run_test(size=_SIZE) as pilot:
        view = await open_view(app, "sec", pilot)
        assert isinstance(view, _DetailProbeView)
        view.detail_errors[("AAA", "a1")] = RuntimeError("boom")
        view.selection = "a1"
        app.workspace.set_ticker("AAA")
        await _until(pilot, lambda: view.detail_note_text != "")

        view.selection = "a2"
        view.detail_changed()
        await _detail_done(pilot, view)

        assert view.detail_note_text == ""
        assert not view.query_one(_DETAIL_NOTE, Static).display
        assert view.detail_painted == [("a2", "AAA:a2")]


@pytest.mark.asyncio
async def test_the_note_goes_with_the_selection_that_failed(
    instrument_env, world, detail_probe_keys
) -> None:
    app = _make_shell(instrument_env)
    async with app.run_test(size=_SIZE) as pilot:
        view = await open_view(app, "sec", pilot)
        assert isinstance(view, _DetailProbeView)
        view.detail_errors[("AAA", "a1")] = RuntimeError("boom")
        view.selection = "a1"
        app.workspace.set_ticker("AAA")
        await _until(pilot, lambda: view.detail_note_text != "")

        view.selection = None
        view.detail_changed()
        await pilot.pause()
        await pilot.pause()

        assert view.detail_note_text == ""
        assert not view.query_one(_DETAIL_NOTE, Static).display


@pytest.mark.asyncio
async def test_reload_reads_the_list_and_the_detail_again(
    instrument_env, world, detail_probe_keys
) -> None:
    app = _make_shell(instrument_env)
    async with app.run_test(size=_SIZE) as pilot:
        view = await _open_detail(app, pilot)
        await _detail_done(pilot, view)
        assert _reads(world) == 1

        await pilot.press("r")
        await _detail_done(pilot, view, 2)

        assert _reads(world) == 2
        assert view.detail_calls == [("AAA", "a1"), ("AAA", "a1")]


@pytest.mark.asyncio
async def test_reload_recovers_a_failed_detail(
    instrument_env, world, detail_probe_keys
) -> None:
    app = _make_shell(instrument_env)
    async with app.run_test(size=_SIZE) as pilot:
        view = await open_view(app, "sec", pilot)
        assert isinstance(view, _DetailProbeView)
        view.detail_errors[("AAA", "a1")] = RuntimeError("boom")
        view.selection = "a1"
        app.workspace.set_ticker("AAA")
        await _until(pilot, lambda: view.detail_note_text != "")

        view.detail_errors.clear()
        await pilot.press("r")
        await _detail_done(pilot, view)

        assert view.detail_note_text == ""
        assert view.detail_painted == [("a1", "AAA:a1")]


@pytest.mark.asyncio
async def test_an_old_detail_answer_is_dropped_after_a_reload(
    instrument_env, world, detail_probe_keys
) -> None:
    app = _make_shell(instrument_env)
    async with app.run_test(size=_SIZE) as pilot:
        view = await open_view(app, "sec", pilot)
        assert isinstance(view, _DetailProbeView)
        view.selection = "a1"
        view.set_ticker("AAA")
        read, apply = view.poll_task() or pytest.fail("no list read")
        apply(read())
        read, apply = view.poll_task() or pytest.fail("no detail read")
        late = read()

        view.action_reload()
        apply(late)

        assert view.detail_painted == []


@pytest.mark.asyncio
async def test_a_hidden_screen_makes_no_detail_read_and_reads_once_when_shown(
    instrument_env, world, detail_probe_keys
) -> None:
    app = _make_shell(instrument_env)
    async with app.run_test(size=_SIZE) as pilot:
        view = await open_view(app, "sec", pilot)
        assert isinstance(view, _DetailProbeView)
        app.workspace.show("posture")
        await pilot.pause()

        view.selection = "a1"
        app.workspace.set_ticker("AAA")
        view.detail_changed()
        await _load(app, pilot)
        await _load(app, pilot)
        assert world.calls == []
        assert view.detail_calls == []
        assert view.poll_task() is None

        app.workspace.show("sec")
        await pilot.pause()
        await _load(app, pilot)
        await _load(app, pilot)
        await _detail_done(pilot, view)

        assert _reads(world) == 1
        assert view.detail_calls == [("AAA", "a1")]


@pytest.mark.asyncio
async def test_a_screen_hidden_while_its_detail_runs_drops_it_and_reads_no_more(
    instrument_env, world, detail_probe_keys
) -> None:
    app = _make_shell(instrument_env)
    async with app.run_test(size=_SIZE) as pilot:
        view = await open_view(app, "sec", pilot)
        assert isinstance(view, _DetailProbeView)
        started, gate = _gate_detail(view, "AAA", "a1")
        view.selection = "a1"
        app.workspace.set_ticker("AAA")
        await _until(pilot, started.is_set)

        app.workspace.show("posture")
        await pilot.pause()
        view.selection = "a2"
        view.detail_changed()
        gate.set()
        await app.workers.wait_for_complete()
        await pilot.pause()
        await _load(app, pilot)

        assert view.detail_calls == [("AAA", "a1")]
        assert view.detail_painted == []
