"""The reads behind the RISK and PORT screens, and the figures computed from them.

``analysis_sources``, ``analysis_book`` and ``copy_book`` read the database and never
write. ``analysis_figures`` works from a :class:`~fund.analysis_types.Book` alone, so a
change of window or of what is left out reads nothing. Readers, tools and computation
are imported inside the functions, so importing this module loads neither skfolio nor
the agent stack.
"""

from __future__ import annotations

import datetime as dt
import logging
import uuid
from collections.abc import Collection, Mapping
from dataclasses import replace
from typing import TYPE_CHECKING, Any, NamedTuple

from fund.analysis_types import (
    MIN_SHARED_DAYS,
    STORED_SOURCES,
    Analysis,
    AnalysisSource,
    BenchmarkNote,
    Book,
    EarnedByGrouping,
    HoldingFacts,
    MadeOfGrouping,
    OptCopy,
    Period,
    RiskMeasureName,
    RollingFigure,
    SourceNote,
    SourceOption,
    Window,
)
from fund.observe import benchmark_symbol, candidate_set, get_mandate

if TYPE_CHECKING:
    import pandas as pd
    from portopt_db.ports import InstrumentSummary

    from fund.schemas.candidates import CandidateSet

logger = logging.getLogger(__name__)

_RUNS_SEARCHED = 10
# The currency the FX feed is seeded in, for a portfolio without a mandate.
_DEFAULT_BASE_CURRENCY = "EUR"
_FUND_TYPE = "ETF"
_LABELS = {
    AnalysisSource.HOLDINGS: "Holdings",
    AnalysisSource.HRP: "HRP",
    AnalysisSource.MEAN_RISK: "Mean-risk",
    AnalysisSource.MIN_RISK: "Min variance",
    AnalysisSource.RISK_PARITY: "Risk parity",
    AnalysisSource.OPT: "From OPT",
}
# The one source that is not read: it is offered while the app holds a copy.
COPY_OPTION = SourceOption(AnalysisSource.OPT, _LABELS[AnalysisSource.OPT], True, None)


class Held(NamedTuple):
    """The weights of one source of a portfolio, and where they come from.

    Attributes:
        weights: Weight of each holding with one.
        as_bought: Whether the holdings could not be marked, so the weights are the
            ones the book was built to.
        value: The portfolio's value in the base currency, cash included; only for
            holdings that were marked and have a stored NAV.
        run_asof: Decision date of the run a candidate comes from; ``None`` for
            holdings or without such a run.
        run_id: That run, on the same terms as ``run_asof``.
    """

    weights: dict[str, float]
    as_bought: bool = False
    value: float | None = None
    run_asof: dt.date | None = None
    run_id: uuid.UUID | None = None


class _StoredSet(NamedTuple):
    run_id: uuid.UUID
    run_asof: dt.date
    candidates: CandidateSet


class Benchmark(NamedTuple):
    """The benchmark of a portfolio's mandate, as far as it can be read.

    Attributes:
        symbol: The symbol it was read under, or the typed one when no listing
            carries it; ``None`` when the mandate names none.
        prices: Its closes in the base currency over its whole stored history;
            ``None`` when it cannot be used.
        note: Why there are no prices; ``None`` when there are.
    """

    symbol: str | None
    prices: pd.Series | None
    note: BenchmarkNote | None


def _invested(weights: Mapping[str, float]) -> dict[str, float]:
    """Drop the zero weights, which would limit the period and show as 0% rows."""
    return {ticker: float(share) for ticker, share in weights.items() if share}


def _bought_weights(session: Any, portfolio_id: uuid.UUID) -> dict[str, float]:
    from fund.audit.positions_repository import PositionRepository

    positions = PositionRepository(session).get_holdings(portfolio_id)
    return _invested({position.ticker: position.weight for position in positions})


def _newest_candidates(session: Any, portfolio_id: uuid.UUID) -> _StoredSet | None:
    """Return the newest stored candidate set and the run it belongs to."""
    from fund.audit.repository import AgentRunRepository

    runs = AgentRunRepository(session).list_runs_for_portfolio(
        portfolio_id, limit=_RUNS_SEARCHED
    )
    for run in runs:
        stored = candidate_set(session, run.id)
        if stored is not None:
            return _StoredSet(run.id, run.asof, stored)
    return None


def _holdings_option(session: Any, portfolio_id: uuid.UUID) -> SourceOption:
    held = bool(_bought_weights(session, portfolio_id))
    note = None if held else SourceNote.NO_HOLDINGS
    source = AnalysisSource.HOLDINGS
    return SourceOption(source, _LABELS[source], held, note)


def _candidate_option(
    source: AnalysisSource, candidates: CandidateSet | None
) -> SourceOption:
    label = _LABELS[source]
    # A stored set holds all four candidates, so only a missing set gives none.
    candidate = None if candidates is None else candidates.candidate(source.value)
    if candidate is None:
        return SourceOption(source, label, False, SourceNote.NO_RUN)
    kinds = (str(entry["type"]) for entry in candidate.breaches if "type" in entry)
    breaches = tuple(dict.fromkeys(kinds))
    if not _invested(candidate.weights):
        return SourceOption(source, label, False, SourceNote.NO_WEIGHTS, breaches)
    note = None if candidate.feasible else SourceNote.BREAKS_LIMIT
    return SourceOption(source, label, True, note, breaches)


def analysis_sources(session: Any, portfolio_id: uuid.UUID) -> tuple[SourceOption, ...]:
    """Say what of a portfolio can be analysed.

    Candidates come from the newest of the portfolio's last ``10`` runs that stores a
    candidate set.

    Args:
        session: An injected sync ``portopt_db`` session; read-only here.
        portfolio_id: The portfolio to read.

    Returns:
        One option per ``STORED_SOURCES``, in that order, available or not.
    """
    stored = _newest_candidates(session, portfolio_id)
    candidates = None if stored is None else stored.candidates
    return (
        _holdings_option(session, portfolio_id),
        *(
            _candidate_option(source, candidates)
            for source in STORED_SOURCES
            if source is not AnalysisSource.HOLDINGS
        ),
    )


def _latest_nav(session: Any, portfolio_id: uuid.UUID) -> float | None:
    from fund.audit.nav_history_repository import NavHistoryRepository

    repository = NavHistoryRepository(session)
    newest = repository.get_navs(
        portfolio_id, start=repository.last_nav_date(portfolio_id)
    )
    return float(newest[-1].nav) if newest else None


def _holdings(
    session: Any, portfolio_id: uuid.UUID, base_currency: str, today: dt.date
) -> Held:
    """Weigh the book at market, or as it was built to when it cannot be marked."""
    from fund.performance import FxCoverageError, marked_weights

    try:
        marked = marked_weights(
            portfolio_id, session=session, base_currency=base_currency, asof=today
        )
    except FxCoverageError:
        logger.warning(
            "analysis: no FX coverage to mark %s", portfolio_id, exc_info=True
        )
        marked = None
    if marked is None:
        return Held(_bought_weights(session, portfolio_id), as_bought=True)
    return Held(_invested(marked), value=_latest_nav(session, portfolio_id))


def candidate_universe(session: Any, portfolio_id: uuid.UUID) -> tuple[str, ...] | None:
    """Give the names the newest stored candidates of a portfolio were chosen from.

    Args:
        session: An injected sync ``portopt_db`` session; read-only here.
        portfolio_id: The portfolio to read.

    Returns:
        The run's whole universe, names no candidate gave a weight included; ``None``
        without a stored candidate set.
    """
    stored = _newest_candidates(session, portfolio_id)
    return None if stored is None else stored.candidates.universe


def _proposed(session: Any, portfolio_id: uuid.UUID, source: AnalysisSource) -> Held:
    stored = _newest_candidates(session, portfolio_id)
    if stored is None:
        return Held({})
    candidate = stored.candidates.candidate(source.value)
    weights = {} if candidate is None else candidate.weights
    return Held(_invested(weights), run_asof=stored.run_asof, run_id=stored.run_id)


def base_currency_of(session: Any, portfolio_id: uuid.UUID | None) -> str:
    """Give the currency the figures read for a portfolio are expressed in.

    Args:
        session: An injected sync ``portopt_db`` session; read-only here.
        portfolio_id: The portfolio to read, or ``None`` when there is none.

    Returns:
        The mandate's base currency; EUR without a portfolio or a mandate.
    """
    mandate = None if portfolio_id is None else get_mandate(session, portfolio_id)
    return _DEFAULT_BASE_CURRENCY if mandate is None else mandate.base_currency


def held_weights(
    session: Any,
    portfolio_id: uuid.UUID,
    source: AnalysisSource,
    *,
    base_currency: str,
    today: dt.date,
) -> Held:
    """Weigh the holdings, or the candidate of the newest run that stores a set.

    Args:
        session: An injected sync ``portopt_db`` session; read-only here.
        portfolio_id: The portfolio to read.
        source: Whose weights to read.
        base_currency: The currency the holdings are marked in.
        today: Prices and paper fills after this date are ignored.

    Returns:
        The weights without the zero ones; empty when the source has nothing.
    """
    if source is AnalysisSource.HOLDINGS:
        return _holdings(session, portfolio_id, base_currency, today)
    return _proposed(session, portfolio_id, source)


def _symbol_history(
    session: Any, symbol: str, base_currency: str, today: dt.date
) -> Benchmark:
    from fund.performance import FxCoverageError
    from fund.tools.prices import load_analysis_panel

    # Loaded apart from the holdings, so it moves neither their date nor staleness.
    try:
        panel = load_analysis_panel(
            session, [symbol], base_currency=base_currency, today=today
        )
    except FxCoverageError:
        logger.warning(
            "analysis: no FX coverage for benchmark %s", symbol, exc_info=True
        )
        return Benchmark(symbol, None, BenchmarkNote.NO_FX)
    if panel.left_out:
        # Read alone a listing is never stale, so each possible reason has a note.
        _, reason = panel.left_out[0]
        return Benchmark(symbol, None, BenchmarkNote(reason.value))
    return Benchmark(symbol, panel.frame[symbol], None)


def benchmark_history(
    session: Any, portfolio_id: uuid.UUID, base_currency: str, today: dt.date
) -> Benchmark:
    """Read the closes of a portfolio's benchmark, or why they cannot be used.

    Args:
        session: An injected sync ``portopt_db`` session; read-only here.
        portfolio_id: The portfolio whose mandate names the benchmark.
        base_currency: The currency every close is expressed in.
        today: Closes after this date are ignored.

    Returns:
        The benchmark; without prices it carries the note that says why.
    """
    from fund.performance import resolve_benchmark

    typed = benchmark_symbol(session, portfolio_id)
    if typed is None:
        return Benchmark(None, None, BenchmarkNote.NOT_SET)
    symbol = resolve_benchmark(session, typed)
    if symbol is None:
        return Benchmark(typed, None, BenchmarkNote.NO_PRICES)
    return _symbol_history(session, symbol, base_currency, today)


def _sector_name(label: str) -> str:
    from fund.tools.universe import yahoo_sector_name

    return yahoo_sector_name(label) or label


def _fund_sectors(
    session: Any, instrument_id: uuid.UUID
) -> tuple[tuple[str, float], ...]:
    from fund.readers import etf_reader

    mix = etf_reader(session).mix(instrument_id)
    if mix is None or mix.sectors is None:
        return ()
    return tuple(
        (_sector_name(row.label), row.weight)
        for row in mix.sectors.rows
        if row.weight is not None
    )


def stock_sector(session: Any, instrument_id: uuid.UUID) -> str | None:
    """Give a company's stored sector, spelled as the funds' sectors are here.

    Args:
        session: An injected sync ``portopt_db`` session; read-only here.
        instrument_id: The listing of a company; a fund's profile says nothing
            about what it holds.

    Returns:
        The sector's name, or ``None`` when none is stored.
    """
    from fund.readers import price_reader

    profile = price_reader(session).profile_for(instrument_id)
    if profile is None or not profile.sector:
        return None
    return _sector_name(profile.sector)


def _stock_sectors(
    session: Any, instrument_id: uuid.UUID
) -> tuple[tuple[str, float], ...]:
    sector = stock_sector(session, instrument_id)
    return () if sector is None else ((sector, 1.0),)


def _facts_of(
    session: Any, instrument: InstrumentSummary, asset_class: str | None
) -> HoldingFacts:
    is_fund = instrument.instrument_type == _FUND_TYPE
    read_sectors = _fund_sectors if is_fund else _stock_sectors
    sectors = read_sectors(session, instrument.id)
    return HoldingFacts(
        asset_class=asset_class,
        sector_weights=sectors,
        estimated=is_fund and bool(sectors),
        currency=instrument.currency_code,
    )


def holding_facts(session: Any, tickers: Collection[str]) -> dict[str, HoldingFacts]:
    """Read what is stored about each listing: asset class, sectors and currency.

    Args:
        session: An injected sync ``portopt_db`` session opened for reading; on
            PostgreSQL a fund among the tickers leaves it read-only, with a statement
            limit, so this is the last read to make with it.
        tickers: yfinance tickers to read.

    Returns:
        Facts by ticker; a ticker no listing carries is absent. A company is wholly
        in its stored sector, a fund in each sector by its newest sector weights.
    """
    from fund.readers import price_reader, universe_reader

    asset_classes: dict[str, str] = {}
    # The first row of a symbol is the listing the price reader chooses.
    for row in universe_reader(session).instrument_classes_for(tickers):
        asset_classes.setdefault(row.yfinance_ticker, row.asset_class)
    catalog = price_reader(session)
    listings = ((ticker, catalog.instrument_for(ticker)) for ticker in tickers)
    return {
        ticker: _facts_of(session, instrument, asset_classes.get(ticker))
        for ticker, instrument in listings
        if instrument is not None
    }


def analysis_book(
    session: Any,
    portfolio_id: uuid.UUID,
    source: AnalysisSource | str,
    *,
    today: dt.date,
) -> Book:
    """Read everything the figures of one source are computed from.

    Args:
        session: An injected sync ``portopt_db`` session opened for reading; it is
            left read-only on PostgreSQL when a holding is a fund.
        portfolio_id: The portfolio to read.
        source: An ``AnalysisSource`` or its value.
        today: Prices and paper fills after this date are ignored.

    Returns:
        The book. A source with nothing to analyse gives one without weights.

    Raises:
        ValueError: ``source`` is not the value of an ``AnalysisSource``.
        fund.performance.FxCoverageError: A holding is in a foreign currency and the
            prices cannot be converted to the mandate's base currency at all.
    """
    from fund.tools.prices import load_analysis_panel

    chosen = AnalysisSource(source)
    base = base_currency_of(session, portfolio_id)
    held = held_weights(session, portfolio_id, chosen, base_currency=base, today=today)
    tickers = list(held.weights)
    panel = load_analysis_panel(session, tickers, base_currency=base, today=today)
    benchmark = benchmark_history(session, portfolio_id, base, today)
    return Book(
        source=chosen,
        weights=held.weights,
        weights_as_bought=held.as_bought,
        value=held.value,
        base_currency=base,
        run_asof=held.run_asof,
        prices=panel.frame,
        left_out=panel.left_out,
        asof=panel.asof,
        benchmark=benchmark.symbol,
        benchmark_prices=benchmark.prices,
        benchmark_note=benchmark.note,
        # Read last: a fund's read makes the rest of the transaction read-only.
        facts=holding_facts(session, tickers),
    )


def _fitted_span(prices: pd.DataFrame, start: dt.date, end: dt.date) -> pd.DataFrame:
    """Cut closes to the period of a fit, filled as the fit filled them."""
    import pandas as pd

    # Filled before cutting, so a holiday on the first day keeps its earlier close.
    filled = prices.dropna(how="all").ffill()
    return filled.loc[pd.Timestamp(start) : pd.Timestamp(end)]


def copy_book(
    session: Any, copy: OptCopy, *, portfolio_id: uuid.UUID | None, today: dt.date
) -> Book:
    """Read what the figures of weights optimised on OPT or FRONT are computed from.

    The closes are cut to the fitted period, so a name that got no weight still sets
    it.

    Args:
        session: An injected sync ``portopt_db`` session opened for reading; it is
            left read-only on PostgreSQL when a holding is a fund.
        copy: The weights with the names and period they were fitted on.
        portfolio_id: The header portfolio, whose base currency and benchmark apply;
            ``None`` gives EUR and no benchmark.
        today: Prices after this date are ignored.

    Returns:
        The book, which has no portfolio value, so no amounts are shown.

    Raises:
        fund.performance.FxCoverageError: A name is in a foreign currency and the
            prices cannot be converted to the base currency at all.
    """
    from fund.tools.prices import load_analysis_panel

    base = base_currency_of(session, portfolio_id)
    names = list(copy.tickers)
    panel = load_analysis_panel(session, names, base_currency=base, today=today)
    benchmark = (
        Benchmark(None, None, BenchmarkNote.NO_PORTFOLIO)
        if portfolio_id is None
        else benchmark_history(session, portfolio_id, base, today)
    )
    weights = _invested(copy.weights)
    prices = _fitted_span(panel.frame, copy.start, copy.end)
    return Book(
        source=AnalysisSource.OPT,
        weights=weights,
        weights_as_bought=False,
        value=None,
        base_currency=base,
        run_asof=None,
        prices=prices,
        # A name without a weight is no part of what is shown, so it is not missing.
        left_out=tuple(entry for entry in panel.left_out if entry[0] in weights),
        asof=None if prices.empty else prices.index[-1].date(),
        benchmark=benchmark.symbol,
        benchmark_prices=benchmark.prices,
        benchmark_note=benchmark.note,
        # Read last: a fund's read makes the rest of the transaction read-only.
        facts=holding_facts(session, list(weights)),
    )


def _full_analysis(
    book: Book,
    returns: pd.DataFrame,
    weights: Mapping[str, float],
    period: Period,
    measure: RiskMeasureName | str,
    rolling: RollingFigure | str,
) -> Analysis:
    from fund.analysis_breakdown import earned_by, made_of
    from fund.analysis_measures import behaviour_figures, risk_figures
    from fund.periods import periods_per_year

    periods = periods_per_year(returns.index)
    closes = book.benchmark_prices
    # On its own days: the figures restate them on the holdings' calendar.
    benchmark = None if closes is None else closes.dropna().pct_change().iloc[1:]
    return Analysis(
        period=period,
        weights=weights,
        risk=risk_figures(returns, weights, measure=measure, periods=periods),
        behaviour=behaviour_figures(
            returns, weights, benchmark, rolling=rolling, periods=periods
        ),
        made_of={by: made_of(weights, book.facts, by=by) for by in MadeOfGrouping},
        earned_by={
            by: earned_by(returns, weights, book.facts, by=by, periods=periods)
            for by in EarnedByGrouping
        },
    )


def analysis_figures(
    book: Book,
    *,
    window: Window | str,
    dropped: frozenset[str],
    measure: RiskMeasureName | str = RiskMeasureName.VOLATILITY,
    rolling: RollingFigure | str = RollingFigure.VOLATILITY,
) -> Analysis:
    """Compute every figure of a book, without reading anything.

    Args:
        book: What :func:`analysis_book` read.
        window: A ``Window`` or its value, counted back from the newest shared day.
        dropped: Holdings the user left out. Their weight, and that of the holdings
            without prices, is shared among the rest; cash is unchanged.
        measure: A ``RiskMeasureName`` or its value: the risk shared out between
            holdings.
        rolling: A ``RollingFigure`` or its value: the figure followed over time.

    Returns:
        The analysis. Under ``MIN_SHARED_DAYS`` shared days, or with no holding
        kept, it carries the period and weights but no figures.

    Raises:
        ValueError: ``window``, ``measure`` or ``rolling`` is not a value of its
            type; ``measure`` and ``rolling`` are checked only when there are figures.
    """
    from fund.analysis_period import reweight, shared_period

    returns, period = shared_period(book.prices, window=window, dropped=dropped)
    if book.source is AnalysisSource.OPT:
        # Its closes are the fitted period: leaving a name out reaches no further back.
        period = replace(period, limiters=())
    weights = reweight(book.weights, returns.columns)
    if period.days < MIN_SHARED_DAYS or not weights:
        return Analysis(period, weights, None, None, {}, {})
    return _full_analysis(book, returns, weights, period, measure, rolling)


__all__ = [
    "COPY_OPTION",
    "Benchmark",
    "Held",
    "analysis_book",
    "analysis_figures",
    "analysis_sources",
    "base_currency_of",
    "benchmark_history",
    "candidate_universe",
    "copy_book",
    "held_weights",
    "holding_facts",
    "stock_sector",
]
