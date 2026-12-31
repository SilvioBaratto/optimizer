"""Limits and types of the instrument lists, their views and the screens' figures.

Standard library only, so the screens' text models and the list store can use them
without loading pandas or skfolio.
"""

from __future__ import annotations

import datetime as dt
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from enum import Enum
from types import MappingProxyType
from typing import TYPE_CHECKING

from fund.analysis_left_out import LeftOutReason
from fund.analysis_types import AnalysisSource, Period

if TYPE_CHECKING:
    import pandas as pd

__all__ = [
    "EW_MIN_DAYS",
    "MAX_LIST_NAMES",
    "NEEDS_SHARED_DAYS",
    "RETURN_FAILURE",
    "RETURN_METHODS",
    "RISK_FAILURE",
    "RISK_METHODS",
    "SLOW_LIMITS",
    "TAIL_CONFIDENCE",
    "CorrAnalysis",
    "CorrFigure",
    "CorrView",
    "EstAnalysis",
    "Estimates",
    "Grouping",
    "InstrumentList",
    "LabBook",
    "LabSource",
    "ListFull",
    "ListRow",
    "Relation",
    "Similarity",
    "Subject",
    "View",
    "ViewKind",
    "ViewMethod",
    "ViewRefusal",
    "ViewResult",
    "ViewStart",
    "YearFigures",
    "black_litterman_allows",
]

MAX_LIST_NAMES = 200

# The level of the tail losses a view can be typed on. It is defined once so that the
# solver, the figures measured and the words on screen cannot disagree.
TAIL_CONFIDENCE = 0.95


class ViewKind(str, Enum):
    """The figure a view is about."""

    RETURN = "return"
    VOLATILITY = "volatility"
    CORRELATION = "correlation"
    SKEW = "skew"
    KURTOSIS = "kurtosis"
    VALUE_AT_RISK = "value_at_risk"
    SHORTFALL = "shortfall"


class Relation(str, Enum):
    """How a view holds the figure to the value typed."""

    IS = "is"
    AT_LEAST = "at_least"
    AT_MOST = "at_most"


class CorrFigure(str, Enum):
    """What a cell of the correlation heatmap holds."""

    CORRELATION = "correlation"
    COVARIANCE = "covariance"


class Similarity(str, Enum):
    """How alike two names are judged when the grouping tree is built."""

    PEARSON = "pearson"
    KENDALL = "kendall"
    SPEARMAN = "spearman"
    # The library's covariance distance, over its default Gerber covariance.
    COVARIANCE = "covariance"
    DISTANCE_CORRELATION = "distance_correlation"
    MUTUAL_INFORMATION = "mutual_information"


class Grouping(str, Enum):
    """How the grouping tree joins names that are alike."""

    WARD = "ward"
    SINGLE = "single"
    COMPLETE = "complete"
    AVERAGE = "average"
    WEIGHTED = "weighted"
    CENTROID = "centroid"
    MEDIAN = "median"


# The library's expected return and covariance estimators by value, without implied
# covariance, which needs option data.
RETURN_METHODS = ("empirical", "shrunk", "ew", "equilibrium")
RISK_METHODS = (
    "empirical",
    "ledoit_wolf",
    "oas",
    "shrunk",
    "ew",
    "regime_adjusted_ew",
    "gerber",
    "graphical_lasso_cv",
    "denoise",
    "detone",
)

# A return and a risk method can share a value, so a failure names its side.
RETURN_FAILURE = "return:"
RISK_FAILURE = "risk:"
# The library's exponentially weighted estimators give nothing under one half-life of
# days, 40 by default.
EW_MIN_DAYS = 40
NEEDS_SHARED_DAYS = f"Needs {EW_MIN_DAYS} shared days."

# Most names each method handles in under ten seconds on five years of days; a method
# not listed stays under that for a list of any length.
SLOW_LIMITS: Mapping[str, int] = MappingProxyType(
    {Similarity.DISTANCE_CORRELATION: 50, "graphical_lasso_cv": 300}
)


# Named for the state a caller handles, without the usual ``Error`` suffix.
class ListFull(ValueError):  # noqa: N818
    """A name was added to a list that already holds ``MAX_LIST_NAMES``."""


@dataclass(frozen=True)
class Subject:
    """What one side of a view is about.

    Attributes:
        name: A ticker, or a sector's name when ``is_sector``.
        is_sector: Whether ``name`` stands for every name of a sector.
    """

    name: str
    is_sector: bool = False


@dataclass(frozen=True)
class View:
    """One statement the user makes about a figure.

    Attributes:
        kind: The figure the view is about.
        subject: Whose figure it is.
        relation: Whether the figure is, is at least or is at most ``value``.
        value: The figure typed, or the multiple when ``times_current``.
        other: What ``subject`` is compared or correlated with; ``None`` for a view
            on ``subject`` alone.
        times_current: Whether ``value`` multiplies the figure as it stands without
            the view.
    """

    kind: ViewKind
    subject: Subject
    relation: Relation
    value: float
    other: Subject | None = None
    times_current: bool = False


@dataclass(frozen=True)
class InstrumentList:
    """A named set of instruments with the views typed on it.

    Attributes:
        name: The list's name, which is also how it is kept.
        tickers: The instruments, in the order they were added.
        views: The views kept with the list. A view may name a ticker the list no
            longer holds.
    """

    name: str
    tickers: tuple[str, ...]
    views: tuple[View, ...] = ()

    def adding(self, ticker: str) -> InstrumentList:
        """Return the list with ``ticker`` at its end.

        Args:
            ticker: The instrument to add; one already held changes nothing.

        Raises:
            ListFull: The list holds ``MAX_LIST_NAMES`` other names.
        """
        if ticker in self.tickers:
            return self
        if len(self.tickers) >= MAX_LIST_NAMES:
            raise ListFull(f"a list holds at most {MAX_LIST_NAMES} names")
        return replace(self, tickers=(*self.tickers, ticker))

    def removing(self, ticker: str) -> InstrumentList:
        """Return the list without ``ticker``, its views unchanged.

        Args:
            ticker: The instrument to remove; one not held changes nothing.
        """
        kept = tuple(held for held in self.tickers if held != ticker)
        return replace(self, tickers=kept)


@dataclass(frozen=True)
class LabSource:
    """Whose names the list, correlation, estimator and view screens work on.

    Attributes:
        analysis: The holdings, or a run's candidate, of the header portfolio.
        list_name: A saved list's name.

    Raises:
        ValueError: Both are given, or neither.
    """

    analysis: AnalysisSource | None = None
    list_name: str | None = None

    def __post_init__(self) -> None:
        if (self.analysis is None) == (self.list_name is None):
            raise ValueError("a source is either an analysis source or a list")


# Comparing prices is elementwise, so a book is equal only to itself.
@dataclass(frozen=True, eq=False)
class LabBook:
    """Everything read about one source, enough to compute every screen's figures.

    Attributes:
        source: Whose names these are.
        tickers: Every name of the source once, those without prices included.
        weights: Weight of each name of the holdings or of a candidate; ``None``
            for a list, which has none.
        base_currency: The currency every price is in.
        run_asof: Decision date of the run a candidate comes from; ``None``
            otherwise.
        candidate_method: The moment estimator recorded for that run's candidates
            (``ledoit_wolf``, ``empirical`` or ``ew``); ``None`` for another source
            or when none is recorded.
        prices: Closes in ``base_currency``, one column per usable name, NaN where
            a name has no price.
        left_out: ``(ticker, reason)`` for each name without a column.
        asof: Date of the newest close in ``prices``; ``None`` when it is empty.
        names: Stored name of each instrument that has one, as stored.
        currencies: Quote currency of each instrument that has one, possibly a
            minor unit such as ``GBp``.
        sectors: Sector of each company that has one stored; funds have none.
        unlisted: Names no listing of the instrument universe carries; a delisted
            listing counts as one that carries its name.
    """

    source: LabSource
    tickers: tuple[str, ...]
    weights: Mapping[str, float] | None
    base_currency: str
    run_asof: dt.date | None
    candidate_method: str | None
    prices: pd.DataFrame
    left_out: tuple[tuple[str, LeftOutReason], ...]
    asof: dt.date | None
    names: Mapping[str, str]
    currencies: Mapping[str, str]
    sectors: Mapping[str, str]
    unlisted: frozenset[str] = frozenset()


@dataclass(frozen=True)
class ListRow:
    """One name of a source, described from its own history inside the window.

    Attributes:
        ticker: The instrument.
        name: Its stored name, not yet cleaned for display; ``None`` when none is
            stored.
        currency: The currency it is quoted in; ``None`` when none is stored.
        first: Date of its first price; ``None`` without a price in the window.
        last: Date of its last price, on the same terms.
        missing: Days between ``first`` and ``last`` on which another name of the
            source has a price and this one does not; ``None`` without prices.
        annual_return: Average daily linear return times the trading days of a
            year; ``None`` under ``MIN_SHARED_DAYS`` returns of its own.
        volatility: Standard deviation of the daily returns times the square root
            of the trading days, on the same terms.
        reason: Why the name has no prices at all, or ``None``.
    """

    ticker: str
    name: str | None
    currency: str | None
    first: dt.date | None = None
    last: dt.date | None = None
    missing: int | None = None
    annual_return: float | None = None
    volatility: float | None = None
    reason: LeftOutReason | None = None


@dataclass(frozen=True)
class CorrView:
    """One level of the correlation heatmap, its rows and columns in the same order.

    Attributes:
        labels: Text of each row: its ticker, or for a group its first ticker and how
            many more it holds, such as ``AAPL +3``.
        members: The tickers each row stands for, in the order of the tree. A row of
            more than one can be opened.
        cells: Correlation, or covariance a year, of row and column. Between two
            groups it is the average over their pairs, and on a group's diagonal the
            average over the pairs within it. ``None`` where the figure is not a
            finite number.
        tree: One line of box characters per row, each as wide as asked for, the
            root at the left and the row at the right end. Empty with fewer than two
            rows.
        flat: Tickers whose price never moved, which no row holds.
        path: The rows opened to reach this level: the path asked for, cut where
            it stopped naming a group.
    """

    labels: tuple[str, ...]
    members: tuple[tuple[str, ...], ...]
    cells: tuple[tuple[float | None, ...], ...]
    tree: tuple[str, ...]
    flat: tuple[str, ...]
    path: tuple[int, ...] = ()


@dataclass(frozen=True)
class CorrAnalysis:
    """The correlation heatmap of a source over the days its names share.

    Attributes:
        period: The shared period, with what the user left out of it.
        names: Names with prices that were not left out, those that never move
            included.
        view: The heatmap; ``None`` under two names or ``MIN_SHARED_DAYS`` days.
    """

    period: Period
    names: int
    view: CorrView | None


@dataclass(frozen=True)
class Estimates:
    """Each name's yearly return and volatility under each method asked for.

    Methods are keyed by their value in ``RETURN_METHODS`` or ``RISK_METHODS``. One
    that failed has no figures, only its sentence in ``failed``.

    Attributes:
        returns_by_method: Return a year of each name, by return method.
        volatility_by_method: Volatility a year of each name, by risk method.
        average_correlation: Mean correlation over the pairs of names, by risk method;
            empty with one name.
        portfolio_return: Return a year of the weighted names, by return method;
            empty without weights.
        portfolio_volatility: Volatility a year of the weighted names, by risk method;
            empty without weights.
        failed: Why a method has no figures, keyed by ``RETURN_FAILURE`` or
            ``RISK_FAILURE`` followed by the method.
        names: The tickers the figures cover, in the order of the returns.
        flat: Tickers whose price never moved, which have no figures.
    """

    returns_by_method: Mapping[str, Mapping[str, float]]
    volatility_by_method: Mapping[str, Mapping[str, float]]
    average_correlation: Mapping[str, float]
    portfolio_return: Mapping[str, float]
    portfolio_volatility: Mapping[str, float]
    failed: Mapping[str, str]
    names: tuple[str, ...]
    flat: tuple[str, ...] = ()

    def return_failure(self, method: str) -> str | None:
        """Say why a return method has no figures.

        Args:
            method: A value of ``RETURN_METHODS``.

        Returns:
            The sentence, or ``None`` when the method did not fail.
        """
        return self.failed.get(RETURN_FAILURE + method)

    def risk_failure(self, method: str) -> str | None:
        """Say why a risk method has no figures.

        Args:
            method: A value of ``RISK_METHODS``.

        Returns:
            The sentence, or ``None`` when the method did not fail.
        """
        return self.failed.get(RISK_FAILURE + method)


@dataclass(frozen=True)
class EstAnalysis:
    """The estimates of a source over the days its names share.

    Attributes:
        period: The shared period, with what the user left out of it.
        figures: Each name's figures; ``None`` under ``MIN_SHARED_DAYS`` days, or when
            the names kept carry none of the holdings' or candidate's weight.
    """

    period: Period
    figures: Estimates | None


class ViewMethod(str, Enum):
    """How typed views are applied to the history."""

    ENTROPY_POOLING = "entropy_pooling"
    BLACK_LITTERMAN = "black_litterman"


class ViewStart(str, Enum):
    """What Black-Litterman moves its estimate away from."""

    CANDIDATES = "candidates"
    EQUILIBRIUM = "equilibrium"


class ViewRefusal(str, Enum):
    """Why there are no figures with the views applied."""

    NEEDS_ENTROPY_POOLING = "needs_entropy_pooling"
    BEYOND_HISTORY = "beyond_history"
    CANNOT_HOLD = "cannot_hold"
    FAILED = "failed"


@dataclass(frozen=True)
class YearFigures:
    """Return and volatility a year of a name or a portfolio, as fractions."""

    annual_return: float
    volatility: float


@dataclass(frozen=True)
class ViewResult:
    """What typed views do to each name's figures.

    Attributes:
        before: Figures of each name without the views; a name that never moves has
            none. Empty when the starting estimate could not be computed.
        after: Figures with the views applied; ``None`` when ``refusal`` is set.
        viewed: Each view's figure without and with the views, in the views' order
            and in the units of ``View.value``; a comparison is the first return less
            the second. ``None`` for an inactive view, for the second figure when
            refused, and for both of a view Black-Litterman cannot take.
        portfolio_before: Figures of the weighted names; ``None`` without weights.
        portfolio_after: The same with the views applied, ``None`` as ``after`` is.
        effective_days: How many days still carry weight under entropy pooling;
            ``None`` under Black-Litterman or when refused.
        unmet: Positions of the views that cannot hold; all those applied when the
            library found no weighting and so does not say which.
        inactive: Positions of the views the source cannot carry, such as one naming
            a ticker it does not hold.
        refusal: Why there is no ``after``, or ``None``.
    """

    before: Mapping[str, YearFigures]
    after: Mapping[str, YearFigures] | None
    viewed: tuple[tuple[float | None, float | None], ...]
    portfolio_before: YearFigures | None
    portfolio_after: YearFigures | None
    effective_days: float | None
    unmet: tuple[int, ...]
    inactive: tuple[int, ...]
    refusal: ViewRefusal | None


def black_litterman_allows(views: Sequence[View]) -> bool:
    """Say whether Black-Litterman can take every one of ``views``.

    Args:
        views: The views to apply; none at all is allowed.

    Returns:
        Whether each is a return view that says what the return is.
    """
    return all(
        view.kind is ViewKind.RETURN and view.relation is Relation.IS for view in views
    )
