"""The detail channel of the instrument screens: a second read inside a screen.

The base view reads once for each symbol and read key and blanks its content while a new
key is read, which suits a whole-listing read but not a choice made inside a screen: the
body of the article picked in ``N``, the contracts of the expiry picked in ``OMON``. The
list or the ladder must stay on screen while that read runs. :class:`DetailChannel` is
the bookkeeping of such a read: which selection still needs one, which answer is stale,
that a failure is told once and without its cause. The view runs it and the screen
supplies the three hooks the base names.

This module is pure. It imports only the standard library and the request counter, and
it is handed the failure log rather than importing it, because that module pulls in the
shell views and with them Textual.
"""

from __future__ import annotations

from collections.abc import Callable, Hashable
from dataclasses import dataclass
from enum import Enum
from typing import Any, NamedTuple, Protocol

from fund.tui._views.table_reads import ReadCounter, SessionScope

__all__ = [
    "DetailAnswer",
    "DetailChannel",
    "DetailIdentity",
    "DetailOutcome",
    "DetailStatus",
    "detail_note",
    "make_detail_read",
]

# The sentence names what could not be read and never why: a driver's message can carry
# the database's host, address and port, so the cause goes to the log only.
_UNREADABLE = "could not read {what}; press Reload (r)"


class DetailIdentity(NamedTuple):
    """What one detail read was for: the listing, the screen's mode and the selection.

    Attributes:
        symbol: The symbol of the listing the primary read answered for.
        read_key: The screen's read key at the time.
        detail_key: What the screen had selected.
    """

    symbol: str
    read_key: Hashable
    detail_key: Hashable


class DetailStatus(str, Enum):
    """What the view does with an answer."""

    STALE = "stale"
    PAINT = "paint"
    FAILED = "failed"


@dataclass(frozen=True)
class DetailOutcome:
    """What :meth:`DetailChannel.accept` decided about an answer.

    Attributes:
        status: Whether to drop the answer, paint it or tell that the read failed.
        value: What the read returned; only set for a status of ``PAINT``.
    """

    status: DetailStatus
    value: Any = None


@dataclass(frozen=True)
class DetailAnswer:
    """What a detail read brought back to the event loop.

    Attributes:
        request: The number the read was started under.
        identity: What the read was started for.
        outcome: The screen's read, or the exception it raised.
    """

    request: int
    identity: DetailIdentity
    outcome: Any


class FailureSink(Protocol):
    """What the channel needs of the log that tells a failed read once."""

    def record(self, ref: str, exc: BaseException) -> None:
        """Log a failure, unless the same fault was the last one logged."""

    def clear(self) -> None:
        """Forget the last fault, so the next failure is logged afresh."""


class DetailChannel:
    """Tracks the detail reads of one screen, one at a time and newest first.

    An identity is asked for once: an answer, whether it is a success or a failure,
    settles it, so a failed read waits for ``Reload`` instead of being tried again by
    itself. A read started for another identity, or a :meth:`reset`, makes every read
    still out stale.

    Attributes:
        requested: The identity of the newest read, or ``None``.
        held: The identity of the answer that was painted last, or ``None``.
        failed: The identity of the newest read that failed, or ``None``.
    """

    def __init__(self, view_key: str, failures: FailureSink) -> None:
        """Start with nothing asked for.

        Args:
            view_key: The key of the screen, which names it in the log.
            failures: The log that keeps one persistent fault from filling the log.
        """
        self._view_key = view_key
        self._failures = failures
        self._reads = ReadCounter()
        self.requested: DetailIdentity | None = None
        self.held: DetailIdentity | None = None
        self.failed: DetailIdentity | None = None

    def wants(self, identity: DetailIdentity) -> bool:
        """Whether ``identity`` still needs a read.

        Args:
            identity: What the screen has selected now.

        Returns:
            ``False`` for the identity of the newest read, answered or not.
        """
        return identity != self.requested

    def begin(self, identity: DetailIdentity) -> int:
        """Number a new read, which makes every earlier one stale.

        Args:
            identity: What the read is for.

        Returns:
            The number to stamp on the read and to give back to :meth:`accept`.
        """
        self.requested = identity
        return self._reads.start()

    def accept(
        self,
        request: int,
        identity: DetailIdentity,
        outcome: Any,
        current: DetailIdentity | None,
    ) -> DetailOutcome:
        """Decide what to do with an answer.

        A failure is logged even when its answer is dropped: it happened, whoever is
        still looking.

        Args:
            request: The number :meth:`begin` returned for the read.
            identity: What the read was for.
            outcome: What the read returned, or the exception it raised.
            current: What the screen has selected now, or ``None`` for nothing.

        Returns:
            ``STALE`` when a newer read started or the selection moved on, ``FAILED``
            for an exception and else ``PAINT`` with the value.
        """
        failure = outcome if isinstance(outcome, Exception) else None
        if failure is not None:
            self._failures.record(f"{self._view_key} {identity.symbol}", failure)
        if not self._reads.is_current(request):
            return DetailOutcome(DetailStatus.STALE)
        if identity != current:
            # A read thrown away must be asked for again if the user comes back to it.
            self.requested = None
            return DetailOutcome(DetailStatus.STALE)
        if failure is not None:
            self.failed = identity
            return DetailOutcome(DetailStatus.FAILED)
        self._failures.clear()
        self.failed = None
        self.held = identity
        return DetailOutcome(DetailStatus.PAINT, outcome)

    def reset(self) -> None:
        """Forget every identity and make a read that is still out stale.

        The failure log is kept: ``Reload`` against a database that is down must log
        the fault once, not at every press.
        """
        self._reads.start()
        self.requested = None
        self.held = None
        self.failed = None


def detail_note(what: str) -> str:
    """Word the line a failed detail read leaves under the screen's controls.

    Args:
        what: What the screen could not read, as a short noun phrase of its own.

    Returns:
        The sentence, which names no cause.
    """
    return _UNREADABLE.format(what=what)


def make_detail_read(
    request: int,
    identity: DetailIdentity,
    scope: SessionScope,
    read: Callable[[Any, str, Hashable], Any],
) -> Callable[[], DetailAnswer]:
    """Build the function that runs a detail read on a worker thread.

    Args:
        request: The number :meth:`DetailChannel.begin` returned for the read.
        identity: What the read is for.
        scope: Opens the short read-only session the read runs in.
        read: The screen's read of a symbol and a selection.

    Returns:
        A function that returns the answer; a read that raises comes back as its
        exception, never as a crash of the worker.
    """

    def run() -> DetailAnswer:
        try:
            with scope() as session:
                outcome = read(session, identity.symbol, identity.detail_key)
        except Exception as exc:  # a failed read becomes a sentence, never a crash
            outcome = exc
        return DetailAnswer(request, identity, outcome)

    return run
