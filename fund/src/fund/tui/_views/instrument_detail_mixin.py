"""The detail hooks of the instrument view, kept apart from its own read.

A screen that reads a second thing for a choice made inside it (the body of the article
picked, the contracts of the expiry picked) names that choice in ``detail_key``, reads
it in ``read_detail`` and draws it in ``paint_detail``. :class:`DetailReads` is the part
of :class:`~fund.tui._views.instrument_view.InstrumentView` that runs those hooks: it
builds the read for the poll, takes its answer back on the event loop and keeps the one
line under the controls that tells a failed read. The bookkeeping that decides what is
stale lives in the pure :class:`~fund.tui._views.instrument_detail.DetailChannel`.

The class is a mixin that sits in front of ``ShellView`` in the view's bases. It leaves
the view's own read, its screen sentences and the choice of what to poll to the view,
and calls back into it for the few things it needs of it.

At module scope this imports Textual, the stdlib and the pure instrument modules, so
``import fund.tui.app`` stays light and the view holds no SQL or ORM.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, ClassVar

from textual.css.query import NoMatches
from textual.widgets import Static

from fund.tui._views.instrument_detail import (
    DetailChannel,
    DetailIdentity,
    DetailStatus,
    detail_note,
    make_detail_read,
)
from fund.tui._views.instrument_screen import DRAWN_STATUSES
from fund.tui._views.shell import _short_session
from fund.tui._views.table_failures import FailureLog
from fund.tui._views.table_widgets import set_line

if TYPE_CHECKING:
    from collections.abc import Callable, Hashable

    from sqlalchemy.orm import Session

    from fund import observe
    from fund.tui._views.instrument_detail import DetailAnswer
    from fund.tui._views.instrument_screen import Failed
    from fund.tui._views.shell import ShellView

    # The mixin is typed as a ShellView so the widget members it uses resolve; at run
    # time it stays a plain class, and the view puts it in front of ShellView.
    _Host = ShellView
else:
    _Host = object

__all__ = ["DETAIL_NOTE_ID", "DetailReads"]

DETAIL_NOTE_ID = "instrument-detail-note"


class DetailReads(_Host):
    """The detail hooks of a screen and the plumbing that runs them.

    Attributes:
        DETAIL_WHAT: What a failed detail read could not read, as the note under the
            controls names it (``the article``); a screen with a detail sets it.
        detail_note_text: Mirror of the detail note, a headless-test hook.
    """

    DETAIL_WHAT: ClassVar[str] = "the detail"

    if TYPE_CHECKING:
        # What the view this is mixed into provides.
        symbol: str | None

        def read_key(self) -> Hashable: ...

        def _held_result(self) -> observe.InstrumentRead[Any] | None: ...

        def _current_failure(self) -> Failed | None: ...

        def _read_soon(self) -> None: ...

        def _read_if_wanted(self) -> None: ...

    def __init__(self, view_key: str, view_title: str, **kwargs: Any) -> None:
        super().__init__(view_key, view_title, **kwargs)
        self.detail_note_text = ""
        self._detail = DetailChannel(
            view_key, FailureLog(action="read detail", subject="instrument")
        )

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

        The same rules as ``read``: no DOM, no ``self.app``. It runs only while the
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

    # --- internals -------------------------------------------------------------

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
            line = self.query_one(f"#{DETAIL_NOTE_ID}", Static)
        except NoMatches:
            return
        self.detail_note_text = note
        set_line(line, note)
