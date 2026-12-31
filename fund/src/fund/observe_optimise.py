"""The read behind the optimiser and frontier screens.

``optimiser_book`` reads what the rows of one source are fitted on and writes nothing.
Readers, repositories and tools are imported inside the functions, so importing this
module loads neither skfolio nor the agent stack.
"""

from __future__ import annotations

import datetime as dt
import logging
import uuid
from collections.abc import Collection, Sequence
from typing import Any

from fund.analysis_types import AnalysisSource
from fund.lab_types import LabSource
from fund.observe import get_mandate
from fund.observe_analysis import benchmark_history, candidate_universe, holding_facts
from fund.observe_lab import lab_book
from fund.opt_types import OptBook

logger = logging.getLogger(__name__)

_FUND_TYPE = "ETF"
# How the eligibility reasons of an excluded or unplaceable sector start.
_EXCLUDED_PREFIX = "esg"
_UNREADABLE_PROFILE = "The saved profile cannot be read, so its limits are not applied."


def _run_universe(
    session: Any, source: LabSource, portfolio_id: uuid.UUID | None
) -> tuple[str, ...] | None:
    """Give the names behind a candidate source; ``None`` for any other source."""
    candidate = source.analysis not in (None, AnalysisSource.HOLDINGS)
    if not candidate or portfolio_id is None:
        return None
    return candidate_universe(session, portfolio_id)


def _profile(session: Any, portfolio_id: uuid.UUID | None) -> tuple[Any, str | None]:
    """Read the saved ``ConstraintSet``, or say that it cannot be read."""
    from pydantic import ValidationError

    from fund.audit.mifid_repository import MifidProfileRepository
    from fund.schemas.constraint_set import ConstraintSet

    if portfolio_id is None:
        return None, None
    saved = MifidProfileRepository(session).get_active(portfolio_id)
    if saved is None:
        return None, None
    try:
        return ConstraintSet.model_validate(saved.constraint_set), None
    except ValidationError:
        logger.warning(
            "the saved profile of portfolio %s does not validate",
            portfolio_id,
            exc_info=True,
        )
        return None, _UNREADABLE_PROFILE


def _barred(
    session: Any,
    portfolio_id: uuid.UUID | None,
    constraint_set: Any,
    names: Sequence[str],
    today: dt.date,
) -> frozenset[str]:
    from fund.tools.eligibility import resolve_mandate_eligibility

    if portfolio_id is None:
        return frozenset()
    mandate = get_mandate(session, portfolio_id)
    eligible = resolve_mandate_eligibility(
        session, mandate, today, constraint_set=constraint_set
    )
    if eligible is not None:
        return frozenset(eligible.offenders(names))
    if constraint_set is None:
        return frozenset()
    return _barred_by_profile(session, constraint_set, names, today)


def _barred_by_profile(
    session: Any, constraint_set: Any, names: Sequence[str], today: dt.date
) -> frozenset[str]:
    """Name what the profile bars when the mandate has no eligible list.

    A fund is judged by its sector weights, as beside an eligible list. A run without
    one screens funds by a stored sector, which none has, so it would mark them all.
    """
    from fund.tools.eligibility import resolve_eligibility
    from fund.tools.mandate import constraint_set_breaches

    breaches = constraint_set_breaches(
        session, constraint_set, names, funds_by_look_through=True
    )
    judged = resolve_eligibility(session, names, today, constraint_set=constraint_set)
    # Only its exclusion reasons: the price read already reports the names without data.
    reasons = () if judged is None else judged.barred
    return frozenset(breach["asset"] for breach in breaches) | {
        ticker for ticker, reason in reasons if reason.startswith(_EXCLUDED_PREFIX)
    }


def _funds(session: Any, names: Collection[str]) -> set[str]:
    from fund.readers import universe_reader

    kinds: dict[str, str | None] = {}
    # The first row of a symbol is the listing the price reader chooses.
    for row in universe_reader(session).instrument_classes_for(names):
        kinds.setdefault(row.yfinance_ticker, row.instrument_type)
    return {name for name, kind in kinds.items() if kind == _FUND_TYPE}


def _sector_splits(session: Any, names: Collection[str]) -> dict[str, dict[str, float]]:
    """Split each name over its sectors as ``PORT`` does, without the unknown rest."""
    from fund.analysis_breakdown import sector_split

    facts = holding_facts(session, names)
    splits = {name: sector_split(fact) for name, fact in facts.items()}
    return {name: split for name, split in splits.items() if split}


def optimiser_book(
    session: Any,
    source: LabSource,
    *,
    portfolio_id: uuid.UUID | None,
    tickers: Sequence[str] = (),
    today: dt.date,
) -> OptBook:
    """Read everything the rows of one source are fitted on.

    A candidate source reads every name of the run its candidate comes from, so that
    the rows choose among what the run chose among.

    Args:
        session: An injected sync ``portopt_db`` session opened for reading; it is
            left read-only on PostgreSQL when a name is a fund.
        source: The holdings, a candidate or a saved list.
        portfolio_id: The header portfolio. Holdings and candidates need one; without
            one a list is read in EUR with no profile, mandate or benchmark.
        tickers: The names of a list; ignored for holdings and candidates.
        today: Prices and paper fills after this date are ignored.

    Returns:
        The book. A source with no names gives one without prices.

    Raises:
        ValueError: Holdings or a candidate without a portfolio.
        fund.performance.FxCoverageError: A name is in a foreign currency and the
            prices cannot be converted to the base currency at all.
    """
    universe = _run_universe(session, source, portfolio_id)
    book = lab_book(
        session,
        source,
        portfolio_id=portfolio_id,
        tickers=tickers,
        names=universe,
        today=today,
    )
    constraint_set, note = _profile(session, portfolio_id)
    barred = _barred(session, portfolio_id, constraint_set, book.tickers, today)
    benchmark = (
        None
        if portfolio_id is None
        else benchmark_history(session, portfolio_id, book.base_currency, today)
    )
    priced = tuple(book.prices.columns)
    funds = _funds(session, priced)
    # Read last: a fund's read makes the rest of the transaction read-only.
    splits = _sector_splits(session, priced)
    return OptBook(
        book=book,
        constraint_set=constraint_set,
        profile_note=note,
        barred=barred,
        sector_split=splits,
        without_sectors=tuple(n for n in priced if n in funds and n not in splits),
        benchmark_prices=None if benchmark is None else benchmark.prices,
        universe_size=None if universe is None else len(universe),
    )


__all__ = ["optimiser_book"]
