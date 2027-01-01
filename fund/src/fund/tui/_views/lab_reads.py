"""The read LIST and the screens after it run on a worker thread.

One read brings the sources of the header portfolio, chooses the one to show and reads
its book. Like the reads of RISK and PORT it never raises and answers with a
:class:`~fund.tui._views.instrument_detail.DetailAnswer`. Importing this module loads no
skfolio and no agent stack.
"""

from __future__ import annotations

import datetime as dt
from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING, NamedTuple, cast

from fund import observe_analysis, observe_lab
from fund.tui._views.analysis_reads import answering
from fund.tui._views.lab_model import SavedLists, offered_list, resolve_lab_source
from fund.tui._views.shell import logger

if TYPE_CHECKING:
    import uuid

    from fund.analysis_types import SourceOption
    from fund.lab_types import LabBook, LabSource
    from fund.tui._views.instrument_detail import DetailAnswer, DetailIdentity
    from fund.tui._views.table_reads import SessionScope

__all__ = [
    "LabRead",
    "LabReadKey",
    "PickedSource",
    "lab_read_key",
    "make_lab_read",
    "pick_source",
]


class LabReadKey(NamedTuple):
    """Everything that decides what one read brings back.

    Views kept with a list are left out, so that changing one reads nothing again.

    Attributes:
        wanted: The source the user picked, or ``None``.
        listed: Name and tickers of the list read when the source is a list, or
            ``None`` without one.
        names: The saved lists.
        readable: Whether the store could be read.
    """

    wanted: LabSource | None
    listed: tuple[str, tuple[str, ...]] | None
    names: tuple[str, ...]
    readable: bool


@dataclass(frozen=True)
class LabRead:
    """What one read brought back.

    Attributes:
        options: The holdings and candidates of the header portfolio; empty without
            one.
        option: The one shown; ``None`` for a list or without a source.
        book: What was read about the source; ``None`` without one, or when its prices
            cannot be converted to the base currency.
        source: The source shown; ``None`` when there is none.
    """

    options: tuple[SourceOption, ...]
    option: SourceOption | None
    book: LabBook | None
    source: LabSource | None


class PickedSource(NamedTuple):
    """The sources of a portfolio and the one to show.

    Attributes:
        options: The holdings and candidates; empty without a portfolio.
        source: The source to show; ``None`` when there is none.
        option: Its entry among ``options``; ``None`` for a list or without a source.
        tickers: The names of a list; empty for another source.
    """

    options: tuple[SourceOption, ...]
    source: LabSource | None
    option: SourceOption | None
    tickers: tuple[str, ...]


def lab_read_key(
    wanted: LabSource | None, saved: SavedLists, last_used: str | None
) -> LabReadKey:
    """Say what the read of a choice depends on.

    Args:
        wanted: The source the user picked, or ``None``.
        saved: The saved lists.
        last_used: The list picked last in this session, or ``None``.

    Returns:
        The key, equal to an earlier one only when the read would bring the same.
    """
    offered = offered_list(saved.names, wanted, last_used)
    listed = None if offered is None else (offered, saved.tickers_of(offered) or ())
    return LabReadKey(wanted, listed, saved.names, saved.readable)


def make_lab_read(
    request: int,
    identity: DetailIdentity,
    scope: SessionScope,
    *,
    portfolio_id: uuid.UUID | None,
    today: dt.date,
) -> Callable[[], DetailAnswer]:
    """Build the read of the sources and of the one to show.

    Args:
        request: The number the read was started under.
        identity: What the read is for; its ``detail_key`` is a :class:`LabReadKey`.
        scope: Opens a fresh read-only session; each of the two reads takes its own.
        portfolio_id: The header portfolio, or ``None``.
        today: Prices and paper fills after this date are ignored.

    Returns:
        The function to run on the worker; its outcome is a :class:`LabRead`.
    """
    key = cast("LabReadKey", identity.detail_key)

    def read() -> LabRead:
        picked = pick_source(scope, key, portfolio_id)
        if picked.source is None:
            return LabRead(picked.options, None, None, None)
        book = _book(scope, picked.source, portfolio_id, picked.tickers, today)
        return LabRead(picked.options, picked.option, book, picked.source)

    return answering(request, identity, read)


def pick_source(
    scope: SessionScope, key: LabReadKey, portfolio_id: uuid.UUID | None
) -> PickedSource:
    """Read the sources of the header portfolio and choose the one to show.

    Args:
        scope: Opens a fresh read-only session.
        key: What the choice depends on.
        portfolio_id: The header portfolio, or ``None``.

    Returns:
        The sources and the one chosen.
    """
    options: tuple[SourceOption, ...] = ()
    if portfolio_id is not None:
        with scope() as session:
            options = observe_analysis.analysis_sources(session, portfolio_id)
    offered = None if key.listed is None else key.listed[0]
    source = resolve_lab_source(options, key.wanted, offered)
    if source is None:
        return PickedSource(options, None, None, ())
    analysed = source.analysis
    option = next((each for each in options if each.source is analysed), None)
    listed = key.listed if source.list_name is not None else None
    return PickedSource(options, source, option, () if listed is None else listed[1])


def _book(
    scope: SessionScope,
    source: LabSource,
    portfolio_id: uuid.UUID | None,
    tickers: tuple[str, ...],
    today: dt.date,
) -> LabBook | None:
    # Loading fund.performance is left to the worker, which needs it anyway.
    from fund.performance import FxCoverageError

    try:
        with scope() as session:
            return observe_lab.lab_book(
                session,
                source,
                portfolio_id=portfolio_id,
                tickers=tickers,
                today=today,
            )
    except FxCoverageError:
        logger.warning("lists: no FX coverage", exc_info=True)
        return None
