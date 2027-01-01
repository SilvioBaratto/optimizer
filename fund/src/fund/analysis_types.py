"""Limits and result types of the risk and portfolio analysis.

Standard library only, so the screens' text models can read results without loading
pandas or skfolio.
"""

from __future__ import annotations

import datetime as dt
from collections.abc import Mapping
from dataclasses import dataclass
from enum import Enum
from typing import TYPE_CHECKING

from fund.analysis_left_out import LeftOutReason

if TYPE_CHECKING:
    import pandas as pd

CASH_LABEL = "cash"
NOT_KNOWN_LABEL = "not known"

MIN_SHARED_DAYS = 20
MIN_DAYS_99 = 100
ROLLING_DAYS = 126
STALE_AFTER_DAYS = 4
# The level a growth line starts from.
GROWTH_BASE = 100.0
# Holidays that differ between exchanges put first prices a few days apart, so only a
# start later than this counts as one holding cutting the history short.
LIMITER_GRACE_DAYS = 7


class Window(str, Enum):
    """How far back the analysed history reaches; ``MAX`` takes all that is shared."""

    ONE_YEAR = "1y"
    THREE_YEARS = "3y"
    FIVE_YEARS = "5y"
    MAX = "max"


class RiskMeasureName(str, Enum):
    """The risk shared out between holdings; ``SHORTFALL`` is taken at 95%."""

    VOLATILITY = "volatility"
    SHORTFALL = "shortfall"


class RollingFigure(str, Enum):
    """The figure followed over the trailing ``ROLLING_DAYS``."""

    VOLATILITY = "volatility"
    SHARPE = "sharpe"
    BETA = "beta"


class MadeOfGrouping(str, Enum):
    """What a breakdown of the portfolio's weight groups by."""

    ASSET_CLASS = "asset_class"
    SECTOR = "sector"
    CURRENCY = "currency"


class EarnedByGrouping(str, Enum):
    """What a breakdown of the portfolio's return groups by."""

    HOLDING = "holding"
    SECTOR = "sector"


class AnalysisSource(str, Enum):
    """Whose weights are analysed: the book held, a run's candidate or an OPT copy.

    A candidate's value is its stored candidate id.
    """

    HOLDINGS = "holdings"
    HRP = "hrp"
    MEAN_RISK = "mean_risk"
    MIN_RISK = "min_risk"
    RISK_PARITY = "risk_parity"
    OPT = "opt"


# The sources read from the database. An OPT copy is handed over in memory instead.
STORED_SOURCES: tuple[AnalysisSource, ...] = tuple(
    source for source in AnalysisSource if source is not AnalysisSource.OPT
)


# A mapping cannot be hashed, and each opening must read anew even when it repeats an
# earlier one, so a copy is equal only to itself.
@dataclass(frozen=True, eq=False)
class OptCopy:
    """Weights optimised on OPT or FRONT, handed to RISK and PORT and never saved.

    Attributes:
        weights: Weight of each name; what they leave of 1 is cash.
        tickers: Every name of the fit, those given no weight included.
        start: Date of the first price of the fit.
        end: Date of its last price.
        label: The row's name, or which point of the frontier it is.
    """

    weights: Mapping[str, float]
    tickers: tuple[str, ...]
    start: dt.date
    end: dt.date
    label: str


class SourceNote(str, Enum):
    """Why a source cannot be analysed, or what to say about one that can.

    Attributes:
        NO_HOLDINGS: The portfolio holds nothing.
        NO_RUN: No recent run stores a candidate set.
        NO_WEIGHTS: The candidate's method produced no weights.
        BREAKS_LIMIT: The candidate has weights that breach a limit.
    """

    NO_HOLDINGS = "no_holdings"
    NO_RUN = "no_run"
    NO_WEIGHTS = "no_weights"
    BREAKS_LIMIT = "breaks_limit"


class BenchmarkNote(str, Enum):
    """Why there is no benchmark to compare with.

    Attributes:
        NOT_SET: The mandate names no benchmark.
        NO_PORTFOLIO: No portfolio is picked, so no mandate names one.
        NO_PRICES: No instrument carries the symbol, or it has no stored close.
        DELISTED: The benchmark's listing was delisted.
        NO_FX: Its closes cannot be expressed in the base currency.
    """

    NOT_SET = "not_set"
    NO_PORTFOLIO = "no_portfolio"
    NO_PRICES = "no_prices"
    DELISTED = "delisted"
    NO_FX = "no_fx"


# Calendar days each window reaches back from the end of the shared period.
WINDOWS: Mapping[Window, int | None] = {
    Window.ONE_YEAR: 365,
    Window.THREE_YEARS: 1095,
    Window.FIVE_YEARS: 1826,
    Window.MAX: None,
}


@dataclass(frozen=True)
class Period:
    """The span of history the figures cover.

    Attributes:
        start: Date of the first price used, from which the returns are measured;
            ``None`` when no holding is kept. Later than ``end`` when the kept
            holdings share no day.
        end: Date of the last price used; ``None`` when no holding is kept.
        days: Number of daily returns in the period.
        limiters: Holdings whose first price sets ``start`` and comes more than
            ``LIMITER_GRACE_DAYS`` after the window's start (for ``MAX``, after the
            earliest first price), cutting the window short.
        dropped: Holdings the user left out.
    """

    start: dt.date | None
    end: dt.date | None
    days: int
    limiters: tuple[str, ...]
    dropped: tuple[str, ...]


@dataclass(frozen=True)
class TailLoss:
    """Historical one-day loss at one confidence level.

    Attributes:
        level: Confidence level as a fraction, ``0.95`` or ``0.99``.
        value_at_risk: Loss not exceeded at ``level``, as a positive fraction of the
            portfolio; negative when even that day was a gain. ``None`` when the
            history is too short for the level.
        expected_shortfall: Average loss in the tail beyond ``level``, on the same
            terms.
    """

    level: float
    value_at_risk: float | None
    expected_shortfall: float | None


@dataclass(frozen=True)
class RiskShare:
    """One holding's part of the portfolio's risk.

    Attributes:
        ticker: The holding.
        weight: Its weight as a fraction of the portfolio.
        share: Its fraction of the risk measure. The shares sum to 1, and a holding
            that offsets the others has a negative one. ``None`` when the portfolio
            has no risk to divide.
    """

    ticker: str
    weight: float
    share: float | None


@dataclass(frozen=True)
class RiskFigures:
    """How much a set of weights could lose.

    Attributes:
        tails: The one-day losses at 95% and then at 99%.
        volatility: Standard deviation of the returns a year, as a fraction.
        max_drawdown: Largest fall from a peak, as a positive fraction.
        shares: Each holding's part of the chosen risk measure, largest first.
        dates: The days of the history.
        drawdown: Fall from the running peak on each date, in percent and at most 0.
    """

    tails: tuple[TailLoss, ...]
    volatility: float
    max_drawdown: float
    shares: tuple[RiskShare, ...]
    dates: tuple[dt.date, ...]
    drawdown: tuple[float, ...]


@dataclass(frozen=True)
class BehaviourFigures:
    """How a set of weights would have behaved.

    Attributes:
        annual_return: Compounded return a year, as a fraction.
        volatility: Standard deviation of the returns a year, as a fraction.
        sharpe: Yearly Sharpe ratio at a zero risk-free rate; ``None`` when the
            returns do not vary.
        sortino: Yearly Sortino ratio with downside measured below zero; ``None``
            when there is no losing day.
        max_drawdown: Largest fall from a peak, as a positive fraction.
        best_day: Highest daily return.
        worst_day: Lowest daily return.
        beta: Slope against the benchmark over the shared days; ``None`` under
            ``MIN_SHARED_DAYS`` of them or when the benchmark does not vary.
        tracking_error: Standard deviation a year of the return difference over the
            shared days; ``None`` under ``MIN_SHARED_DAYS`` of them.
        benchmark_from: First day compared with the benchmark; ``None`` when no day
            is shared.
        dates: The days of the history.
        growth: Growth of the portfolio on each date, 100 on the first one.
        benchmark_growth: Growth of the benchmark on each date, 100 on
            ``benchmark_from`` and ``None`` where it has no history; empty when no
            day is shared.
        rolling: The chosen figure over the ``ROLLING_DAYS`` ending on each date,
            ``None`` where it cannot be computed; empty when the history is not
            longer than ``ROLLING_DAYS``.
    """

    annual_return: float
    volatility: float
    sharpe: float | None
    sortino: float | None
    max_drawdown: float
    best_day: float
    worst_day: float
    beta: float | None
    tracking_error: float | None
    benchmark_from: dt.date | None
    dates: tuple[dt.date, ...]
    growth: tuple[float, ...]
    benchmark_growth: tuple[float | None, ...]
    rolling: tuple[float | None, ...]


@dataclass(frozen=True)
class HoldingFacts:
    """What is stored about one holding, for grouping it.

    Attributes:
        asset_class: Its asset class, or ``None`` when none is stored.
        sector_weights: ``(sector, fraction)`` pairs: one pair at 1 for a stock, the
            reported split for a fund, empty when nothing is stored. All holdings
            name their sectors in one vocabulary, or a sector shows twice.
        estimated: Whether the split is a fund's reported weights, not a fact of the
            holding itself.
        currency: The currency the listing trades in, possibly a minor unit such as
            ``GBp``; ``None`` when none is stored.
    """

    asset_class: str | None
    sector_weights: tuple[tuple[str, float], ...]
    estimated: bool
    currency: str | None


@dataclass(frozen=True)
class Slice:
    """One group of a breakdown.

    Attributes:
        label: The holding, asset class, sector or currency; ``CASH_LABEL`` for the
            uninvested rest and ``NOT_KNOWN_LABEL`` for what nothing is stored about.
        weight: The group's fraction of the portfolio.
        part_of_return: Its part of the average yearly return, as a fraction; the
            parts add up to that average. ``None`` in a breakdown of weights only.
    """

    label: str
    weight: float
    part_of_return: float | None


@dataclass(frozen=True)
class SourceOption:
    """One source the screens can offer.

    Attributes:
        source: The source.
        label: Its name for the user.
        available: Whether it can be analysed.
        note: Why it cannot, or that it breaks a limit; ``None`` when there is
            nothing to say.
        breaches: The kinds of breach stored with a candidate, in recorded order
            and without repeats; empty for holdings.
    """

    source: AnalysisSource
    label: str
    available: bool
    note: SourceNote | None
    breaches: tuple[str, ...] = ()


# Comparing prices is elementwise, so a book is equal only to itself.
@dataclass(frozen=True, eq=False)
class Book:
    """Everything read about one source, enough to compute every figure.

    Attributes:
        source: Whose weights these are.
        weights: Weight of each holding with one, those left out included. What they
            leave of 1 is cash. Empty when there is nothing to analyse.
        weights_as_bought: Whether the holdings could not be marked, so the weights
            are the ones the book was built to.
        value: The portfolio's value in ``base_currency``, cash included; only for
            holdings that were marked and have a stored NAV.
        base_currency: The currency every price is in.
        run_asof: Decision date of the run a candidate comes from; ``None`` for
            holdings or without such a run.
        prices: Closes in ``base_currency``, one column per usable holding, NaN
            where a holding has no price.
        left_out: ``(ticker, reason)`` for each holding without a column.
        asof: Date of the newest close in ``prices``; ``None`` when it is empty.
        benchmark: The benchmark's stored symbol, or the mandate's spelling when no
            listing matches it; ``None`` when the mandate names none.
        benchmark_prices: Its closes in ``base_currency``; ``None`` when there is
            nothing to compare with.
        benchmark_note: Why ``benchmark_prices`` is ``None``, else ``None``.
        facts: What is stored about each holding with a listing.
    """

    source: AnalysisSource
    weights: Mapping[str, float]
    weights_as_bought: bool
    value: float | None
    base_currency: str
    run_asof: dt.date | None
    prices: pd.DataFrame
    left_out: tuple[tuple[str, LeftOutReason], ...]
    asof: dt.date | None
    benchmark: str | None
    benchmark_prices: pd.Series | None
    benchmark_note: BenchmarkNote | None
    facts: Mapping[str, HoldingFacts]


@dataclass(frozen=True)
class Analysis:
    """Every figure of one book over one window.

    Attributes:
        period: The history the figures cover.
        weights: Weight of each analysed holding, scaled up over what is left out;
            empty when none is kept.
        risk: ``None`` under ``MIN_SHARED_DAYS`` shared days or with no holding.
        behaviour: ``None`` on the same terms as ``risk``.
        made_of: The weight under every grouping; empty on the same terms.
        earned_by: The return under every grouping; empty on the same terms.
    """

    period: Period
    weights: Mapping[str, float]
    risk: RiskFigures | None
    behaviour: BehaviourFigures | None
    made_of: Mapping[MadeOfGrouping, tuple[Slice, ...]]
    earned_by: Mapping[EarnedByGrouping, tuple[Slice, ...]]
