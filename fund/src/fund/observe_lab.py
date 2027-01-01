"""The read behind the LIST, CORR, EST and VIEWS screens.

``lab_book`` reads the prices and stored facts of a saved list, of the holdings or of
a run's candidate, and writes nothing. Readers and tools are imported inside the
functions, so importing this module loads neither skfolio nor the agent stack.
"""

from __future__ import annotations

import datetime as dt
import uuid
from collections.abc import Sequence
from typing import Any, NamedTuple

from fund.lab_types import LabBook, LabSource
from fund.observe_analysis import Held, base_currency_of, held_weights, stock_sector

_FUND_TYPE = "ETF"


class _NameFacts(NamedTuple):
    names: dict[str, str]
    currencies: dict[str, str]
    sectors: dict[str, str]
    unlisted: set[str]


def _weighed(
    session: Any,
    source: LabSource,
    portfolio_id: uuid.UUID | None,
    base_currency: str,
    today: dt.date,
) -> Held | None:
    """Weigh the source's names; ``None`` for a list, which has no weights."""
    if source.analysis is None:
        return None
    if portfolio_id is None:
        raise ValueError(f"{source.analysis.value} needs a portfolio")
    return held_weights(
        session,
        portfolio_id,
        source.analysis,
        base_currency=base_currency,
        today=today,
    )


def _candidate_method(session: Any, run_id: uuid.UUID) -> str | None:
    from fund.audit.repository import AgentRunRepository

    constraints = AgentRunRepository(session).latest_candidate_constraints(run_id)
    method = (constraints or {}).get("moments_estimator")
    return method if isinstance(method, str) else None


def _name_facts(session: Any, tickers: Sequence[str]) -> _NameFacts:
    from fund.readers import price_reader

    catalog = price_reader(session)
    facts = _NameFacts({}, {}, {}, set())
    for ticker in tickers:
        instrument = catalog.instrument_for(ticker)
        if instrument is None:
            facts.unlisted.add(ticker)
            continue
        if instrument.name:
            facts.names[ticker] = instrument.name
        if instrument.currency_code:
            facts.currencies[ticker] = instrument.currency_code
        is_company = instrument.instrument_type != _FUND_TYPE
        sector = stock_sector(session, instrument.id) if is_company else None
        if sector:
            facts.sectors[ticker] = sector
    return facts


def lab_book(
    session: Any,
    source: LabSource,
    *,
    portfolio_id: uuid.UUID | None,
    tickers: Sequence[str] = (),
    names: Sequence[str] | None = None,
    today: dt.date,
) -> LabBook:
    """Read everything the figures of one source are computed from.

    Args:
        session: An injected sync ``portopt_db`` session; read-only here.
        source: The holdings, a candidate or a saved list.
        portfolio_id: The header portfolio. Holdings and candidates need one; a list
            only takes its base currency from it.
        tickers: The names of a list, repeats read once; ignored for holdings and
            candidates, which are named by their weights.
        names: Read these instead of the source's own names, such as every name a
            candidate was chosen from; the weights stay the source's.
        today: Prices and paper fills after this date are ignored.

    Returns:
        The book. A source with no names gives an empty one.

    Raises:
        ValueError: Holdings or a candidate without a portfolio.
        fund.performance.FxCoverageError: A name is in a foreign currency and the
            prices cannot be converted to the base currency at all.
    """
    from fund.tools.prices import load_analysis_panel

    base = base_currency_of(session, portfolio_id)
    held = _weighed(session, source, portfolio_id, base, today)
    own = tickers if held is None else held.weights
    named = tuple(dict.fromkeys(own if names is None else names))
    panel = load_analysis_panel(session, named, base_currency=base, today=today)
    facts = _name_facts(session, named)
    run_id = None if held is None else held.run_id
    return LabBook(
        source=source,
        tickers=named,
        weights=None if held is None else held.weights,
        base_currency=base,
        run_asof=None if held is None else held.run_asof,
        candidate_method=None if run_id is None else _candidate_method(session, run_id),
        prices=panel.frame,
        left_out=panel.left_out,
        asof=panel.asof,
        names=facts.names,
        currencies=facts.currencies,
        sectors=facts.sectors,
        unlisted=frozenset(facts.unlisted),
    )


__all__ = ["lab_book"]
