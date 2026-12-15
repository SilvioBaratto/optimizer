"""The bookkeeping of the read the CAL screen keeps in flight.

``CAL`` follows no instrument, so what a read is for is the calendar and the dates of
its window (:class:`CalIdentity`). :class:`CalendarReads` decides when that identity
needs a read, which answer is stale, what the screen holds and that a failure is told
once. The view runs it: it starts the read, draws what the channel says to draw and owns
the DOM.

An identity is asked for once. An answer, success or failure, settles it, so a failed
read waits for ``Reload`` instead of being tried again by itself, and a read for another
identity, or one started after it, makes every earlier answer stale.

This module is pure. It imports only the standard library and the request counter, and
it is handed the failure log rather than importing it, because that module pulls in the
shell views and with them Textual.
"""

from __future__ import annotations

import datetime as dt
from dataclasses import dataclass
from enum import Enum
from typing import TYPE_CHECKING, NamedTuple

from fund.tui._views.table_reads import ReadCounter

if TYPE_CHECKING:
    from portopt_db.stored_views import CalendarKind, CalendarView

    from fund.tui._views.instrument_detail import FailureSink

__all__ = ["CalIdentity", "CalendarReads", "ReadOutcome", "ReadStatus"]


class CalIdentity(NamedTuple):
    """What one calendar read was for.

    Attributes:
        kind: Which calendar was read.
        start: The first day of the window.
        end: The last day of the window, inclusive.
    """

    kind: CalendarKind
    start: dt.date
    end: dt.date

    @property
    def label(self) -> str:
        """Name the read in the log, such as ``earnings 2026-12-12..2026-12-19``."""
        return f"{self.kind.value} {self.start.isoformat()}..{self.end.isoformat()}"


class ReadStatus(str, Enum):
    """What the view does with an answer."""

    STALE = "stale"
    PAINT = "paint"
    FAILED = "failed"


@dataclass(frozen=True)
class ReadOutcome:
    """What :meth:`CalendarReads.accept` decided about an answer.

    Attributes:
        status: Whether to drop the answer, paint it or tell that the read failed.
        view: What the read returned; only set for a status of ``PAINT``.
    """

    status: ReadStatus
    view: CalendarView | None = None


class CalendarReads:
    """Tracks the calendar reads of one screen, one at a time and newest first."""

    def __init__(self, failures: FailureSink) -> None:
        """Start with nothing asked for.

        Args:
            failures: The log that keeps one persistent fault from filling the log.
        """
        self._failures = failures
        self._reads = ReadCounter()
        self._requested: CalIdentity | None = None
        self._held: tuple[CalIdentity, CalendarView] | None = None
        self._failed: CalIdentity | None = None
        self._reload = False

    def wants(self, identity: CalIdentity, *, shown: bool) -> bool:
        """Whether ``identity`` needs a read now.

        Args:
            identity: What the screen asks for now.
            shown: Whether the panel is on screen; a hidden panel never reads.

        Returns:
            ``True`` for a shown panel whose identity was not asked for yet, or after
            :meth:`reload`.
        """
        return shown and (identity != self._requested or self._reload)

    def reload(self) -> None:
        """Ask for the current identity again, whatever was answered before."""
        self._reload = True

    def begin(self, identity: CalIdentity) -> int:
        """Number a new read, which makes every earlier one stale.

        Args:
            identity: What the read is for.

        Returns:
            The number to stamp on the read and to give back to :meth:`accept`.
        """
        self._requested = identity
        self._reload = False
        return self._reads.start()

    def accept(
        self,
        request: int,
        identity: CalIdentity,
        outcome: CalendarView | Exception,
        current: CalIdentity,
    ) -> ReadOutcome:
        """Decide what to do with an answer.

        A failure is logged even when its answer is dropped: it happened, whoever is
        still looking.

        Args:
            request: The number :meth:`begin` returned for the read.
            identity: What the read was for.
            outcome: The calendar the read returned, or the exception it raised.
            current: What the screen asks for now.

        Returns:
            ``STALE`` when a newer read started or the screen moved on, ``FAILED``
            for an exception and else ``PAINT`` with the view.
        """
        if isinstance(outcome, Exception):
            self._failures.record(identity.label, outcome)
        if not self._reads.is_current(request):
            return ReadOutcome(ReadStatus.STALE)
        if identity != current:
            # A read thrown away must be asked for again if the user comes back to it.
            self._requested = None
            return ReadOutcome(ReadStatus.STALE)
        if isinstance(outcome, Exception):
            self._failed = identity
            return ReadOutcome(ReadStatus.FAILED)
        self._failures.clear()
        self._failed = None
        self._held = (identity, outcome)
        return ReadOutcome(ReadStatus.PAINT, outcome)

    def view_for(self, identity: CalIdentity) -> CalendarView | None:
        """Return the rows on hand when they are for ``identity``.

        Args:
            identity: What the screen shows now.

        Returns:
            The last answer for exactly that calendar and window, else ``None``: rows of
            another calendar are never shown in place of it.
        """
        held = self._held
        if held is None or held[0] != identity:
            return None
        return held[1]

    def failed_for(self, identity: CalIdentity) -> bool:
        """Whether the newest answer for ``identity`` was a failure."""
        return self._failed == identity
