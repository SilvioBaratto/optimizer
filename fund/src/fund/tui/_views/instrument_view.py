"""The base of the instrument screens: what SEC, DES, FA and ANR have in common.

A screen of this family shows one listing's stored data. It follows the workspace
ticker, which is the listing's Yahoo symbol, and a read of that symbol runs on a worker
through ``fund.observe``. The base reads never while the panel is hidden or no symbol is
linked, once when the symbol, :meth:`InstrumentView.read_key` or a reload request
changed, and not again while none did. The read starts at once when the screen is
linked, repainted or reloaded while shown, by asking the shell for a poll rather than
waiting for its next tick; the shell reads a view only once at a time. An answer that
comes back after the symbol or the key moved on, or after a newer read was started, is
dropped. A failed read is not retried by itself: it says so and waits for ``Reload``.

A screen supplies three hooks (``read_key``, ``read``, ``paint``) and its widgets
through ``compose_content``; the sentences around them are the base's, see
:mod:`fund.tui._views.instrument_screen`. A screen whose body scrolls names its
container in ``BODY_SCROLL_ID`` and the base forwards the scroll keys to it.

A screen that reads a second thing for a choice made inside it (the body of the article
picked, the contracts of the expiry picked) adds the detail hooks ``detail_key``,
``read_detail`` and ``paint_detail``. That read runs only after the screen's own read
was painted, leaves the content on screen while it runs, and is tracked by
:class:`~fund.tui._views.instrument_detail.DetailChannel`; a failure of it is one line
under the controls and keeps the content.

At module scope this imports Textual, the stdlib, the pure instrument modules and the
agent-stack-free ``fund.observe``, so ``import fund.tui.app`` stays light and the view
holds no SQL or ORM.
"""

from __future__ import annotations

import datetime as dt
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, ClassVar

from textual.app import ComposeResult
from textual.binding import Binding, BindingType
from textual.containers import Horizontal, Vertical, VerticalScroll
from textual.css.query import NoMatches
from textual.widgets import Button, Static

from fund import observe
from fund.tui._views.instrument_detail import (
    DetailAnswer,
    DetailChannel,
    DetailIdentity,
    DetailStatus,
    detail_note,
    make_detail_read,
)
from fund.tui._views.instrument_screen import DRAWN_STATUSES, Failed, Screen, screen_for
from fund.tui._views.shell import ShellView, _short_session
from fund.tui._views.table_failures import FailureLog
from fund.tui._views.table_reads import ReadCounter
from fund.tui._views.table_widgets import toolbar_button

if TYPE_CHECKING:
    from collections.abc import Callable, Hashable

    from sqlalchemy.orm import Session

__all__ = ["InstrumentView"]

_TOOLBAR_ID = "instrument-toolbar"
_RELOAD_ID = "instrument-reload"
_DETAIL_NOTE_ID = "instrument-detail-note"
_BANNER_ID = "instrument-banner"
_MESSAGE_ID = "instrument-message"
_CONTENT_ID = "instrument-content"


@dataclass(frozen=True)
class _Answer:
    """What a read brought back to the event loop.

    Attributes:
        request: The number the read was started under.
        symbol: The symbol the read was started for.
        key: The read key it was started for.
        outcome: The screen's read, or what the read raised.
    """

    request: int
    symbol: str
    key: Hashable
    outcome: observe.InstrumentRead[Any] | Exception


@dataclass(frozen=True)
class _Held:
    """The read a screen was last drawn from, and the key it answered."""

    key: Hashable
    result: observe.InstrumentRead[Any]


def _set_line(line: Static, text: str) -> None:
    line.update(text)
    # An empty line would otherwise keep a row of the panel.
    line.display = bool(text)


class InstrumentView(ShellView):
    """A screen of one listing's stored data that follows the workspace ticker.

    The view is hidden while another function is shown and is then not polled; linking
    a symbol meanwhile costs one read when it is shown again. A subclass fills the hooks
    :meth:`read_key`, :meth:`read` and :meth:`paint` and puts its widgets in
    :meth:`compose_content`; the base shows them only while there is something to draw.

    Attributes:
        BODY_SCROLL_ID: Id of the ``VerticalScroll`` a subclass composes its body into,
            or ``None`` for a screen with no scrolling body of its own.
        DETAIL_WHAT: What a failed detail read could not read, as the note under the
            controls names it (``the article``); a screen with a detail sets it.
        symbol: The linked Yahoo symbol exactly as the workspace handed it, or ``None``.
        banner_text: Mirror of the delisted line, a headless-test hook.
        message_text: Mirror of the base's sentence, a headless-test hook.
        detail_note_text: Mirror of the detail note, a headless-test hook.
    """

    BODY_SCROLL_ID: ClassVar[str | None] = None
    DETAIL_WHAT: ClassVar[str] = "the detail"

    # The view takes the keyboard itself, so ``r`` works on a screen whose body is only
    # a sentence; a screen with a table of its own can name it in ``primary_focus``. It
    # therefore forwards the scroll keys to the body rather than making the body a
    # second focus stop.
    can_focus = True
    BINDINGS: ClassVar[list[BindingType]] = [
        Binding("r", "reload", "Reload", show=False),
        Binding("up", "scroll_body('scroll_up')", "Scroll up", show=False),
        Binding("down", "scroll_body('scroll_down')", "Scroll down", show=False),
        Binding("pageup", "scroll_body('page_up')", "Page up", show=False),
        Binding("pagedown", "scroll_body('page_down')", "Page down", show=False),
        Binding("home", "scroll_body('scroll_home')", "Top", show=False),
        Binding("end", "scroll_body('scroll_end')", "Bottom", show=False),
    ]

    DEFAULT_CSS = f"""
    InstrumentView #{_TOOLBAR_ID} {{ height: 1; }}
    InstrumentView #{_RELOAD_ID} {{ width: auto; min-width: 8; }}
    InstrumentView #{_BANNER_ID} {{ height: auto; color: $warning; }}
    InstrumentView #{_MESSAGE_ID} {{ height: auto; }}
    InstrumentView #{_DETAIL_NOTE_ID} {{ height: auto; display: none; }}
    InstrumentView #{_CONTENT_ID} {{ height: 1fr; }}
    """

    def __init__(self, view_key: str, view_title: str, **kwargs: Any) -> None:
        super().__init__(view_key, view_title, **kwargs)
        self.symbol: str | None = None
        self.banner_text = ""
        self.message_text = ""
        self.detail_note_text = ""
        self._held: _Held | None = None
        self._failed: Failed | None = None
        # What the last read was started for: a poll tick reads again only for another.
        self._requested: tuple[str, Hashable] | None = None
        self._reload_requested = False
        # Tells a reload of the symbol on screen, which keeps the reader's place in the
        # body, from a new symbol, which starts at the top.
        self._painted_symbol: str | None = None
        # Numbers the reads so an answer older than the newest read can be told apart.
        self._reads = ReadCounter()
        self._failures = FailureLog(subject="instrument")
        self._detail = DetailChannel(
            view_key, FailureLog(action="read detail", subject="instrument")
        )
        self._screen: Screen | None = None

    def compose(self) -> ComposeResult:
        """Yield the toolbar, the controls, the base's three lines and the content."""
        with Horizontal(id=_TOOLBAR_ID):
            yield toolbar_button("Reload", _RELOAD_ID)
        yield from self.compose_controls()
        yield Static("", id=_BANNER_ID, markup=False)
        yield Static("", id=_MESSAGE_ID, markup=False)
        # Last of the lines, so it sits right over the content a failed detail read
        # left on screen.
        yield Static("", id=_DETAIL_NOTE_ID, markup=False)
        with Vertical(id=_CONTENT_ID):
            yield from self.compose_content()

    def compose_controls(self) -> ComposeResult:
        """Yield the controls the screen keeps on show whatever the read says.

        They sit between the toolbar and the sentences and, unlike
        :meth:`compose_content`, the base never hides them, so a user can still pick
        another mode of the screen while a read failed or the symbol is unknown.

        Returns:
            The widgets, none by default.
        """
        return iter(())

    def compose_content(self) -> ComposeResult:
        """Yield the widgets the screen draws into; shown only while there is content.

        Returns:
            The widgets, none by default.
        """
        return iter(())

    # --- the hooks of a screen ------------------------------------------------

    def read_key(self) -> Hashable:
        """Name what a read depends on besides the symbol, such as a mode.

        A change of the key reads again, and an answer for another key is dropped. It
        runs on the event loop, so a screen returns the choice it keeps there.

        Returns:
            A hashable value, ``None`` by default: one read for each symbol.
        """
        return None

    def read(self, session: Session, symbol: str) -> observe.InstrumentRead[Any]:
        """Read what the screen shows, on a worker thread.

        It must not touch the DOM or ``self.app``, and it reads only what
        :meth:`read_key` identifies: the answer is stamped with the key that was current
        when the read started.

        Args:
            session: A short read-only session, rolled back by the caller.
            symbol: The linked symbol, exactly as handed over.

        Returns:
            The read, as the ``fund.observe`` instrument reads return it.

        Raises:
            NotImplementedError: A screen must supply it.
        """
        raise NotImplementedError

    def paint(self, result: observe.InstrumentRead[Any]) -> None:
        """Draw a read, on the event loop.

        Called for the status ``OK``, ``DELISTED`` or ``NO_DATA`` only; a delisted
        listing may or may not hold a view. The base has already shown the delisted
        line and hidden its own sentence.

        Args:
            result: The read of the symbol and key now on screen.

        Raises:
            NotImplementedError: A screen must supply it.
        """
        raise NotImplementedError

    # --- the detail hooks of a screen that reads a choice made inside it ---------

    def detail_key(self) -> Hashable | None:
        """Name the choice a second read depends on, such as the article selected.

        It runs on the event loop, so a screen returns the choice it keeps there. A
        change of the key reads the detail again, and an answer for another key is
        dropped. A screen that names one also overrides :meth:`read_detail` and
        :meth:`paint_detail`, and calls :meth:`detail_changed` when its choice changes.

        Returns:
            A hashable value, or ``None`` when no detail is wanted, which is the
            default.
        """
        return None

    def read_detail(self, session: Session, symbol: str, key: Hashable) -> Any:
        """Read what the choice ``key`` shows, on a worker thread.

        The same rules as :meth:`read`: no DOM, no ``self.app``. It runs only while the
        screen's own read is on screen and never while the panel is hidden.

        Args:
            session: A short read-only session, rolled back by the caller.
            symbol: The linked symbol, exactly as handed over.
            key: The choice :meth:`detail_key` named when the read started.

        Returns:
            Whatever :meth:`paint_detail` draws; nothing by default.
        """
        return None

    def paint_detail(self, key: Hashable, outcome: Any) -> None:
        """Draw a detail read next to the content that stays on screen, on the loop.

        Args:
            key: The choice the read was for, which is the choice now on screen.
            outcome: What :meth:`read_detail` returned.
        """

    def detail_changed(self) -> None:
        """Read the detail of the choice just made, without waiting for the next tick.

        A screen calls it after its selection changed. The read starts when the screen
        is shown and its own read is on screen, and an answer for the choice left behind
        is dropped.
        """
        self._sync_detail_note()
        self._read_soon()

    # --- the workspace and the poll loop ---------------------------------------

    @property
    def shown_symbol(self) -> str | None:
        """The symbol the screen was last drawn from, or ``None`` before an answer."""
        return None if self._held is None else self._held.result.symbol

    def set_ticker(self, symbol: str | None) -> None:
        """Point the screen at a listing, or at none.

        The symbol is kept as handed over: the lookup is exact and case-sensitive, so
        it is never changed. While the panel is visible the listing is read at once; a
        hidden panel reads it when it is shown again.

        Args:
            symbol: The Yahoo symbol of the listing, or ``None`` for none.
        """
        cleaned = symbol or None
        if cleaned == self.symbol:
            return
        self.symbol = cleaned
        self._held = None
        self._failed = None
        self._requested = None
        self._detail.reset()
        # A read of the old symbol may still be running, and no tick repaints the view
        # until it ends, so the old listing would stay on screen that long.
        self._sync_screen()
        self._read_if_wanted()

    def refresh_view(self) -> None:
        """Repaint the sentences of the base, and read if the screen has not yet.

        A screen that is shown, has a symbol and has no read for it starts one here, so
        opening a function does not wait for the next tick; a screen that is current,
        waiting for its answer or hidden starts none.
        """
        self.render_count += 1
        self._sync_screen()
        self._read_if_wanted()

    def poll_task(self) -> tuple[Callable[[], Any], Callable[[Any], None]] | None:
        """Start a read when the screen is shown and something to read changed.

        The screen's own read comes first. The detail read comes only once that read is
        on screen and the choice :meth:`detail_key` names has not been read.

        Returns:
            The ``(read, apply)`` pair, or ``None`` when no symbol is linked, the panel
            is hidden or what is on screen is current, which leaves the cheap
            :meth:`refresh_view` path.
        """
        self._sync_screen()
        identity = self._identity()
        if identity is None:
            return None
        if self._needs_read(identity):
            return self._primary_task(identity)
        return self._detail_task()

    def _primary_task(
        self, identity: tuple[str, Hashable]
    ) -> tuple[Callable[[], Any], Callable[[Any], None]]:
        symbol, key = identity
        request = self._reads.start()
        self._requested = identity
        self._reload_requested = False
        # The new read repaints the list the detail sat beside, so the detail is read
        # again after it, whatever made this read start.
        self._detail.reset()
        session_factory = self.shell._session_factory

        def read() -> _Answer:
            try:
                with _short_session(session_factory) as session:
                    outcome = self.read(session, symbol)
            except Exception as exc:  # a failed read becomes a message, never a crash
                outcome = exc
            return _Answer(request, symbol, key, outcome)

        return read, self._apply

    def action_reload(self) -> None:
        """Read the listing again at once.

        A read that is already out finishes first; the reload is then read on the next
        poll tick.
        """
        self._reload_requested = True
        self._detail.reset()
        self._read_if_wanted()

    def check_action(self, action: str, parameters: tuple[object, ...]) -> bool | None:
        """Switch the scroll keys off on a screen that has no body scroll.

        A disabled binding is skipped, so ``up`` and the other scroll keys go on to the
        focused widget (a table of the screen's own) instead of being swallowed here.

        Args:
            action: Name of the action a key asks for.
            parameters: The action's parameters, unused here.

        Returns:
            ``False`` for ``scroll_body`` while :attr:`BODY_SCROLL_ID` is ``None``, else
            what the base class answers.
        """
        if action == "scroll_body" and self.BODY_SCROLL_ID is None:
            return False
        return super().check_action(action, parameters)

    def action_scroll_body(self, scroll_action: str) -> None:
        """Scroll the body (the arrow, page, home and end keys).

        Args:
            scroll_action: Name of the ``VerticalScroll`` action to run, such as
                ``"page_down"`` or ``"scroll_end"``.
        """
        body = self._body_scroll()
        if body is not None:
            getattr(body, f"action_{scroll_action}")()

    def on_button_pressed(self, event: Button.Pressed) -> None:
        """Read again when ``Reload`` is pressed."""
        if event.button.id == _RELOAD_ID:
            event.stop()
            self.action_reload()

    # --- helpers for a subclass ------------------------------------------------

    def _now(self) -> dt.datetime:
        """Return the current time in UTC; a test overrides it to move the clock."""
        return dt.datetime.now(dt.timezone.utc)

    def _body_scroll(self) -> VerticalScroll | None:
        """Return the scrolling body, or ``None`` for a screen that names none."""
        if self.BODY_SCROLL_ID is None:
            return None
        return self.query_one(f"#{self.BODY_SCROLL_ID}", VerticalScroll)

    def _settle_body_scroll(self, symbol: str | None) -> None:
        """Place the body after a paint: a new symbol starts at the top, a reload stays.

        Args:
            symbol: The symbol the body now shows, or ``None`` when a sentence stands in
                for it, so the next symbol drawn starts at the top.
        """
        from_top = symbol is not None and symbol != self._painted_symbol
        self._painted_symbol = symbol
        body = self._body_scroll()
        if from_top and body is not None:
            body.scroll_home(animate=False)

    # --- internals -------------------------------------------------------------

    def _identity(self) -> tuple[str, Hashable] | None:
        return None if self.symbol is None else (self.symbol, self.read_key())

    def _needs_read(self, identity: tuple[str, Hashable]) -> bool:
        # The one rule both the poll and the immediate read go by. ``poll_task`` returns
        # ``None`` exactly when this is false, so a view the poll left to
        # ``refresh_view`` is one that ``refresh_view`` schedules nothing for: the two
        # cannot feed each other.
        return self.display and (self._requested != identity or self._reload_requested)

    def _read_if_wanted(self) -> None:
        identity = self._identity()
        if identity is None:
            return
        if self._needs_read(identity) or self._wanted_detail() is not None:
            self._read_soon()

    def _detail_identity(self) -> DetailIdentity | None:
        choice = self.detail_key()
        if self.symbol is None or choice is None:
            return None
        return DetailIdentity(self.symbol, self.read_key(), choice)

    def _wanted_detail(self) -> DetailIdentity | None:
        """The detail that needs a read now, or ``None``.

        It needs the panel shown, the screen's own read on screen and not failed, and a
        choice that has not been asked for.
        """
        detail = self._detail_identity()
        held = self._held_result()
        on_screen = held is not None and held.status in DRAWN_STATUSES
        if detail is None or not self.display or not on_screen:
            return None
        if self._current_failure() is not None or not self._detail.wants(detail):
            return None
        return detail

    def _detail_task(
        self,
    ) -> tuple[Callable[[], Any], Callable[[Any], None]] | None:
        detail = self._wanted_detail()
        if detail is None:
            return None
        request = self._detail.begin(detail)
        session_factory = self.shell._session_factory
        read = make_detail_read(
            request,
            detail,
            lambda: _short_session(session_factory),
            self.read_detail,
        )
        return read, self._apply_detail

    def _apply_detail(self, answer: DetailAnswer) -> None:
        """Take a finished detail read, unless a newer read or choice moved on."""
        verdict = self._detail.accept(
            answer.request, answer.identity, answer.outcome, self._detail_identity()
        )
        if verdict.status is not DetailStatus.STALE:
            self.render_count += 1
        if verdict.status is DetailStatus.PAINT:
            self.paint_detail(answer.identity.detail_key, verdict.value)
        self._sync_detail_note()
        # The choice, or the screen's own read, may have moved on while this ran.
        self._read_if_wanted()

    def _sync_detail_note(self) -> None:
        failed = self._detail.failed
        note = ""
        if failed is not None and failed == self._detail_identity():
            note = detail_note(self.DETAIL_WHAT)
        if note == self.detail_note_text:
            return
        try:
            line = self.query_one(f"#{_DETAIL_NOTE_ID}", Static)
        except NoMatches:
            return
        self.detail_note_text = note
        _set_line(line, note)

    def _read_soon(self) -> None:
        # Deferred so the state change that asked for it is applied first; the shell's
        # in-flight guard keeps a view that is already reading from reading twice. A
        # view outside the DOM has no shell to ask, and its first tick reads it.
        if self.is_attached:
            self.call_later(self.shell._poll_visible_views)

    def _held_result(self) -> observe.InstrumentRead[Any] | None:
        """The read on hand, when it is for the symbol and key on screen."""
        held = self._held
        if held is None or (held.result.symbol, held.key) != self._identity():
            return None
        return held.result

    def _current_failure(self) -> Failed | None:
        failed = self._failed
        if failed is None or (failed.symbol, failed.key) != self._identity():
            return None
        return failed

    def _apply(self, answer: _Answer) -> None:
        """Take a finished read, unless the symbol, the key or a newer read moved on.

        A failure is logged even when its answer is dropped: it happened, whoever is
        still looking.
        """
        outcome = answer.outcome
        if isinstance(outcome, Exception):
            self._failures.record(f"{self.view_key} {answer.symbol}", outcome)
        identity = (answer.symbol, answer.key)
        if not self._reads.is_current(answer.request) or identity != self._identity():
            self._sync_screen()
            return
        self.render_count += 1
        # An answer settles its request, so a failure is not read again by itself.
        self._requested = identity
        if isinstance(outcome, Exception):
            self._failed = Failed(answer.symbol, answer.key)
            self._sync_screen()
            return
        self._failures.clear()
        self._failed = None
        self._held = _Held(answer.key, outcome)
        self._sync_screen()
        if outcome.status in DRAWN_STATUSES:
            self.paint(outcome)
        if self._wanted_detail() is not None:
            self._read_soon()

    def _sync_screen(self) -> None:
        self._sync_detail_note()
        screen = screen_for(self.symbol, self._held_result(), self._current_failure())
        if screen == self._screen:
            return
        try:
            banner = self.query_one(f"#{_BANNER_ID}", Static)
            message = self.query_one(f"#{_MESSAGE_ID}", Static)
            content = self.query_one(f"#{_CONTENT_ID}", Vertical)
        except NoMatches:
            return
        self._screen = screen
        self.banner_text, self.message_text = screen.banner, screen.message
        _set_line(banner, screen.banner)
        _set_line(message, screen.message)
        content.display = screen.show_content
