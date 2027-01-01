"""The two pieces of work RISK and PORT run on worker threads: a read and a sum.

:func:`answering` wraps any such work, and the list screens use it too.

Each builder returns a function for :func:`~fund.tui._views.detail_worker.
start_detail_read`: it takes no argument, never raises and answers with a
:class:`~fund.tui._views.instrument_detail.DetailAnswer`, whose outcome is the result or
the exception. Importing this module loads no skfolio and no agent stack.
"""

from __future__ import annotations

import datetime as dt
import uuid
from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, NamedTuple, cast

from fund import observe_analysis
from fund.analysis_types import AnalysisSource
from fund.tui._views.analysis_model import resolve_source
from fund.tui._views.instrument_detail import DetailAnswer, DetailIdentity
from fund.tui._views.shell import logger

if TYPE_CHECKING:
    from fund.analysis_types import Book, OptCopy, SourceOption, Window
    from fund.tui._views.table_reads import SessionScope

__all__ = [
    "BookKey",
    "FiguresKey",
    "SourceRead",
    "answering",
    "make_book_read",
    "make_figures_read",
]


class BookKey(NamedTuple):
    """What decides what one read of RISK or PORT brings back.

    Attributes:
        source: The source the user picked, or ``None``.
        copy: The OPT copy held, or ``None``; it is a source of its own.
    """

    source: AnalysisSource | None
    copy: OptCopy | None


class FiguresKey(NamedTuple):
    """What one computation was for, beside the book it was computed from.

    Attributes:
        window: How far back the history reaches.
        dropped: Holdings left out.
        options: The screen's own arguments of ``analysis_figures``, as sorted
            ``(name, value)`` pairs.
    """

    window: Window
    dropped: frozenset[str]
    options: tuple[tuple[str, Any], ...]


@dataclass(frozen=True)
class SourceRead:
    """What one read of a portfolio brought back.

    Attributes:
        options: Every source of the portfolio, available or not.
        option: The one analysed; ``None`` when none can be.
        book: What was read about it; ``None`` without one, or when its prices cannot
            be converted to the base currency.
    """

    options: tuple[SourceOption, ...]
    option: SourceOption | None
    book: Book | None


def make_book_read(
    request: int,
    identity: DetailIdentity,
    scope: SessionScope,
    *,
    portfolio_id: uuid.UUID | None,
    today: dt.date,
) -> Callable[[], DetailAnswer]:
    """Build the read of the sources on offer and of the one to analyse.

    Args:
        request: The number the read was started under.
        identity: What the read is for; its ``detail_key`` is a :class:`BookKey`.
        scope: Opens a fresh read-only session; each of the two reads takes its own.
        portfolio_id: The portfolio to read; ``None`` only when a copy is held, which
            is then the only source.
        today: Prices and paper fills after this date are ignored.

    Returns:
        The function to run on the worker; its outcome is a :class:`SourceRead`.
    """
    key = cast("BookKey", identity.detail_key)

    def read() -> SourceRead:
        # Loading fund.performance is left to the worker, which needs it anyway.
        from fund.performance import FxCoverageError

        options = _sources(scope, portfolio_id, key.copy)
        source = resolve_source(options, key.source)
        if source is None:
            return SourceRead(options, None, None)
        option = next(each for each in options if each.source is source)
        try:
            with scope() as session:
                book = _book(session, source, key.copy, portfolio_id, today)
        except FxCoverageError:
            logger.warning(
                "analysis: no FX coverage for %s", portfolio_id, exc_info=True
            )
            book = None
        return SourceRead(options, option, book)

    return answering(request, identity, read)


def _sources(
    scope: SessionScope, portfolio_id: uuid.UUID | None, copy: OptCopy | None
) -> tuple[SourceOption, ...]:
    options: tuple[SourceOption, ...] = ()
    if portfolio_id is not None:
        with scope() as session:
            options = observe_analysis.analysis_sources(session, portfolio_id)
    return options if copy is None else (*options, observe_analysis.COPY_OPTION)


def _book(
    session: Any,
    source: AnalysisSource,
    copy: OptCopy | None,
    portfolio_id: uuid.UUID | None,
    today: dt.date,
) -> Book:
    if source is AnalysisSource.OPT:
        return observe_analysis.copy_book(
            session, cast("OptCopy", copy), portfolio_id=portfolio_id, today=today
        )
    # Every other source is offered only with a portfolio.
    return observe_analysis.analysis_book(
        session, cast("uuid.UUID", portfolio_id), source, today=today
    )


def make_figures_read(
    request: int, identity: DetailIdentity, book: Book
) -> Callable[[], DetailAnswer]:
    """Build the computation of a book's figures, which reads no database.

    Args:
        request: The number the computation was started under.
        identity: What it is for; its ``detail_key`` is a :class:`FiguresKey`.
        book: What was read about the source.

    Returns:
        The function to run on the worker; its outcome is an ``Analysis``.
    """
    key = cast("FiguresKey", identity.detail_key)

    def compute() -> Any:
        return observe_analysis.analysis_figures(
            book, window=key.window, dropped=key.dropped, **dict(key.options)
        )

    return answering(request, identity, compute)


def answering(
    request: int, identity: DetailIdentity, work: Callable[[], Any]
) -> Callable[[], DetailAnswer]:
    """Wrap a piece of work for a worker thread, so that it always answers.

    Args:
        request: The number the work was started under.
        identity: What it is for.
        work: The read or computation.

    Returns:
        A function that never raises; its answer's outcome is what ``work`` returned or
        the exception it raised.
    """

    def run() -> DetailAnswer:
        try:
            outcome = work()
        except Exception as exc:  # a failure becomes a sentence, never a crash
            outcome = exc
        return DetailAnswer(request, identity, outcome)

    return run
