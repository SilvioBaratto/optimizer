"""The read OPT runs on a worker thread.

It brings the sources of the header portfolio, chooses the one to show and reads what
its rows are fitted on, with a stamp of everything read that changes a row's figures.
Like the other reads it never raises and answers with a
:class:`~fund.tui._views.instrument_detail.DetailAnswer`. Importing this module loads no
skfolio and no agent stack.
"""

from __future__ import annotations

from collections.abc import Callable, Hashable
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, cast

from fund import observe_optimise
from fund.tui._views.analysis_reads import answering
from fund.tui._views.lab_reads import LabRead, pick_source
from fund.tui._views.shell import logger

if TYPE_CHECKING:
    import datetime as dt
    import uuid

    from fund.lab_types import LabSource
    from fund.opt_types import OptBook
    from fund.tui._views.instrument_detail import DetailAnswer, DetailIdentity
    from fund.tui._views.lab_reads import LabReadKey, PickedSource
    from fund.tui._views.table_reads import SessionScope

__all__ = ["OptRead", "make_opt_read"]


@dataclass(frozen=True)
class OptRead(LabRead):
    """What one read brought back: the list screens' read and what rows need more.

    Attributes:
        opt: Everything the rows are fitted on; ``None`` without a ``book``.
        stamp: Equal for two reads that would give every row the same figures.
    """

    opt: OptBook | None
    stamp: Hashable


def make_opt_read(
    request: int,
    identity: DetailIdentity,
    scope: SessionScope,
    *,
    portfolio_id: uuid.UUID | None,
    today: dt.date,
) -> Callable[[], DetailAnswer]:
    """Build the read of the sources and of what the rows are fitted on.

    Args:
        request: The number the read was started under.
        identity: What the read is for; its ``detail_key`` is a ``LabReadKey``.
        scope: Opens a fresh read-only session; each of the two reads takes its own,
            since the second leaves its session read-only with a short time limit.
        portfolio_id: The header portfolio, or ``None``.
        today: Prices and paper fills after this date are ignored.

    Returns:
        The function to run on the worker; its outcome is an :class:`OptRead`.
    """
    key = cast("LabReadKey", identity.detail_key)

    def read() -> OptRead:
        picked = pick_source(scope, key, portfolio_id)
        if picked.source is None:
            return OptRead(picked.options, None, None, None, None, None)
        opt = _opt_book(scope, picked, portfolio_id, today)
        book, stamp = (None, None) if opt is None else (opt.book, _stamp(opt))
        return OptRead(picked.options, picked.option, book, picked.source, opt, stamp)

    return answering(request, identity, read)


def _opt_book(
    scope: SessionScope,
    picked: PickedSource,
    portfolio_id: uuid.UUID | None,
    today: dt.date,
) -> OptBook | None:
    # Loading fund.performance is left to the worker, which needs it anyway.
    from fund.performance import FxCoverageError

    try:
        with scope() as session:
            return observe_optimise.optimiser_book(
                session,
                cast("LabSource", picked.source),
                portfolio_id=portfolio_id,
                tickers=picked.tickers,
                today=today,
            )
    except FxCoverageError:
        logger.warning("optimiser: no FX coverage", exc_info=True)
        return None


def _stamp(opt: OptBook) -> Hashable:
    read, profile = opt.book, opt.constraint_set
    benchmark = opt.benchmark_prices
    return (
        read.asof,
        _digest(read.prices),
        None if read.weights is None else tuple(sorted(read.weights.items())),
        None if profile is None else profile.model_dump_json(),
        tuple(sorted(opt.barred)),
        tuple(
            sorted(
                (name, tuple(sorted(shares.items())))
                for name, shares in opt.sector_split.items()
            )
        ),
        tuple(sorted(read.sectors.items())),
        read.candidate_method,
        None if benchmark is None else _digest(benchmark.to_frame()),
    )


def _digest(frame: Any) -> tuple[tuple[str, ...], int]:
    """Stand for a frame of closes by its columns, days and every value."""
    import pandas as pd

    rows = pd.util.hash_pandas_object(frame, index=True)
    return tuple(map(str, frame.columns)), hash(rows.to_numpy().tobytes())
