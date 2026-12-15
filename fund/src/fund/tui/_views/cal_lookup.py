"""The check behind a click on a calendar ticker: is it a listing of the universe?

A calendar names companies by Yahoo's own ticker, which is not always a symbol the
instrument universe holds, so a click first asks ``fund.observe``. The question runs on
a worker thread, for one ticker at a time and never for a whole page of rows, and an
answer that comes back after the user moved on is dropped. A failure is logged once by
its class and cause; the caller tells the user, in a sentence with no cause in it, that
the check could not be made.

At module scope this imports the stdlib, the shell's session helper and the
agent-stack-free ``fund.observe``, and no Textual of its own, so ``import fund.tui.app``
stays light.
"""

from __future__ import annotations

from contextlib import suppress
from dataclasses import dataclass
from functools import partial
from typing import TYPE_CHECKING

from fund import observe
from fund.tui._views.shell import _short_session
from fund.tui._views.table_failures import FailureLog
from fund.tui._views.table_reads import ReadCounter

if TYPE_CHECKING:
    from collections.abc import Callable

    from fund.tui._views.shell import ShellView
    from fund.tui._views.table_reads import SessionScope

__all__ = ["LOOKUP_GROUP", "LookupAnswer", "TickerLookup"]

LOOKUP_GROUP = "cal-lookup"


@dataclass(frozen=True)
class LookupAnswer:
    """What the check of one ticker found.

    Attributes:
        request: The number the check was started under.
        ticker: The ticker that was checked, exactly as stored.
        known: Whether a listing, delisted or not, carries exactly that Yahoo symbol.
        failed: Whether the check could not be made; ``known`` is then ``False`` and
            says nothing.
    """

    request: int
    ticker: str
    known: bool = False
    failed: bool = False


class TickerLookup:
    """Runs the check of one calendar ticker at a time on a worker thread."""

    def __init__(self, host: ShellView) -> None:
        """Bind the lookup to the view whose workers and session it uses.

        Args:
            host: The view the worker runs on; it must be mounted when :meth:`begin`
                is called.
        """
        self._host = host
        self._reads = ReadCounter()
        self._failures = FailureLog("look up", "calendar")

    def begin(self, ticker: str, done: Callable[[LookupAnswer], None]) -> None:
        """Check a ticker and tell ``done`` the answer, on the event loop.

        Args:
            ticker: The ticker to check, exactly as stored.
            done: Called with the answer unless :meth:`cancel` or a newer check made it
                stale in the meantime.
        """
        request = self._reads.start()
        session_factory = self._host.shell._session_factory
        self._host.run_worker(
            partial(self._read, request, ticker, session_factory, done),
            thread=True,
            group=LOOKUP_GROUP,
            exclusive=True,
        )

    def cancel(self) -> None:
        """Drop the answer of a check that is still out."""
        self._reads.start()

    def _read(
        self,
        request: int,
        ticker: str,
        session_factory: SessionScope,
        done: Callable[[LookupAnswer], None],
    ) -> None:
        """Ask on a worker and hand the answer to the loop; a failure is returned."""
        try:
            with _short_session(session_factory) as session:
                known = observe.calendar_ticker_known(session, ticker)
        except Exception as exc:  # a failed check becomes a sentence, never a crash
            self._failures.record(ticker, exc)
            answer = LookupAnswer(request, ticker, failed=True)
        else:
            self._failures.clear()
            answer = LookupAnswer(request, ticker, known)
        # The loop is gone once the app has exited while a check was still running.
        with suppress(RuntimeError):
            self._host.app.call_from_thread(self._finish, answer, done)

    def _finish(
        self, answer: LookupAnswer, done: Callable[[LookupAnswer], None]
    ) -> None:
        """Pass a finished check on, unless the user moved on meanwhile."""
        if self._reads.is_current(answer.request):
            done(answer)
