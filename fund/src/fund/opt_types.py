"""What a row of the optimiser screen is, what it is fitted on, and what it gives.

Importing it loads the standard library only, so the screens' text models and the
store of rows can use it without pandas or skfolio. Which settings act on a row is in
``opt_rules``.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from enum import Enum
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import pandas as pd

    from fund.lab_types import LabBook
    from fund.schemas.constraint_set import ConstraintSet

__all__ = [
    "DEFAULT_MU_CONFIDENCE",
    "FRONTIER_SUBJECT",
    "HELD_FROM",
    "LABEL_CHARS",
    "MAX_ROWS",
    "MIN_STACK_MEMBERS",
    "OBJECTIVES",
    "RADIUS_RANGE",
    "RISK_MEASURES",
    "Curve",
    "CurveKind",
    "CurvePoint",
    "Figures",
    "FrontierChoice",
    "OptBook",
    "OptRow",
    "Optimiser",
    "RowFit",
    "RowResult",
    "SettingValue",
    "frontier_row",
    "held_out_days",
    "restore_starting",
    "starting_rows",
]

MAX_ROWS = 12

# The smallest weight that counts as holding a name. A solver leaves traces below it,
# which would otherwise count as names held and break limits they do not.
HELD_FROM = 0.001

# The radius robust CVaR takes. The form and the computation both refuse outside it.
RADIUS_RANGE = (1e-4, 2e-3)

# The confidence of a robust row's return set. A row that minimises risk does not show
# it, and the library's set is still built at this one.
DEFAULT_MU_CONFIDENCE = 0.95

# The fewest rows a stacking row combines.
MIN_STACK_MEMBERS = 2

# Of the period's four quarters, those a row is fitted on to be measured on the rest.
_FITTED_QUARTERS = 3
_QUARTERS = 4

# The most characters of a row's label; the form and the store cut to the same.
LABEL_CHARS = 40

# What a sentence about a curve calls it, and the label of the row it is solved as.
FRONTIER_SUBJECT = "the frontier"

# A percentage is held as a fraction; budgets and sector limits as (name, share) pairs.
SettingValue = str | float | int | bool | tuple[tuple[str, float], ...]

# The values of the library's enums, written out because this module cannot import
# the library; a test holds them equal.
OBJECTIVES = ("minimize_risk", "maximize_return", "maximize_utility", "maximize_ratio")
RISK_MEASURES = (
    "variance",
    "semi_variance",
    "standard_deviation",
    "semi_deviation",
    "mean_absolute_deviation",
    "first_lower_partial_moment",
    "cvar",
    "evar",
    "worst_realization",
    "cdar",
    "max_drawdown",
    "average_drawdown",
    "edar",
    "ulcer_index",
    "gini_mean_difference",
)


class Optimiser(str, Enum):
    """What computes a row's weights."""

    MEAN_RISK = "mean_risk"
    ROBUST_MEAN_RISK = "robust_mean_risk"
    RISK_BUDGETING = "risk_budgeting"
    MAX_DIVERSIFICATION = "max_diversification"
    ROBUST_CVAR = "robust_cvar"
    BENCHMARK_TRACKER = "benchmark_tracker"
    HRP = "hrp"
    HERC = "herc"
    SCHUR = "schur"
    NESTED_CLUSTERS = "nested_clusters"
    STACKING = "stacking"
    INVERSE_VOLATILITY = "inverse_volatility"
    EQUAL_WEIGHT = "equal_weight"
    RANDOM = "random"


@dataclass(frozen=True)
class OptRow:
    """One row of the screen: an optimiser, the settings changed on it and a label.

    Attributes:
        optimiser: What computes the row's weights.
        label: The short name the row is listed under.
        settings: ``(key, value)`` for each setting the owner changed and no other;
            the rest follow the profile or the defaults (``opt_rules.row_values``).
        starting: Which of the four starting rows this is (``hrp``, ``mean_risk``,
            ``min_risk`` or ``risk_parity``); ``None`` for a row the owner added.
        members: The rows a stacking row combines, held as copies, so removing a row
            from the list does not break the stack.
    """

    optimiser: Optimiser
    label: str
    settings: tuple[tuple[str, SettingValue], ...] = ()
    starting: str | None = None
    members: tuple[OptRow, ...] = ()


_STARTING_ROWS = (
    OptRow(Optimiser.HRP, "HRP", starting="hrp"),
    OptRow(Optimiser.MEAN_RISK, "Mean-risk", starting="mean_risk"),
    OptRow(Optimiser.MEAN_RISK, "Min variance", starting="min_risk"),
    OptRow(Optimiser.RISK_BUDGETING, "Risk parity", starting="risk_parity"),
)


def starting_rows() -> tuple[OptRow, ...]:
    """Return the four rows the screen starts with, one for each run candidate."""
    return _STARTING_ROWS


def restore_starting(rows: Sequence[OptRow]) -> tuple[OptRow, ...]:
    """Return ``rows`` with the four starting rows as they started.

    A changed starting row is reset where it stands. A missing one is appended while
    there are fewer than ``MAX_ROWS`` rows, so no row of the owner's is dropped.

    Args:
        rows: The rows held now.

    Returns:
        The new rows.
    """
    pristine = {row.starting: row for row in _STARTING_ROWS}
    restored = [pristine.get(row.starting, row) for row in rows]
    held = {row.starting for row in rows}
    missing = [row for row in _STARTING_ROWS if row.starting not in held]
    return (*restored, *missing[: max(MAX_ROWS - len(restored), 0)])


@dataclass(frozen=True)
class FrontierChoice:
    """What the frontier screen computes its main curve with.

    Attributes:
        risk_measure: A value of ``RISK_MEASURES``.
        limits: ``(key, value)`` for each limit the owner changed from the profile's.
    """

    risk_measure: str = "variance"
    limits: tuple[tuple[str, SettingValue], ...] = ()


def frontier_row(
    choice: FrontierChoice,
    profile: Mapping[str, SettingValue],
    methods: tuple[str, str] | None = None,
) -> OptRow:
    """Return the mean-risk row whose settings a frontier curve is computed with.

    Args:
        choice: The risk measure and the limits changed from the profile's.
        profile: What the portfolio's profile sets on a row.
        methods: The return and risk estimates to use instead of the profile's.

    Returns:
        A mean-risk row. Its objective decides only which estimates act, since each
        solve sets its own: maximum ratio reads the expected returns and the risk, as
        a frontier does, where minimum risk would drop the expected returns.
    """
    keys = ("returns_method", "risk_method")
    if methods is None:
        estimates = tuple((key, profile[key]) for key in keys if key in profile)
    else:
        estimates = tuple(zip(keys, methods, strict=True))
    settings = (
        ("objective", "maximize_ratio"),
        ("risk_measure", choice.risk_measure),
        *estimates,
        *choice.limits,
    )
    return OptRow(Optimiser.MEAN_RISK, FRONTIER_SUBJECT, settings=settings)


class CurveKind(str, Enum):
    """Which of the frontier screen's curves is meant."""

    LIMITS = "limits"
    WITHOUT_LIMITS = "without_limits"
    HELD_OUT = "held_out"
    SAMPLE = "sample"
    LEDOIT_WOLF = "ledoit_wolf"
    EW = "ew"


@dataclass(frozen=True)
class CurvePoint:
    """One portfolio of a curve, as it is drawn.

    Attributes:
        weights: Weight of each name.
        annual_return: Average return a year over the days measured, as a fraction.
        risk: The chosen risk measure over the same days, as a fraction: a volatility
            a year for variance, standard deviation and the semi forms, over the
            period for drawdown measures, a day for the rest.
    """

    weights: Mapping[str, float]
    annual_return: float
    risk: float


@dataclass(frozen=True)
class Curve:
    """What computing one curve gave.

    Attributes:
        kind: Which curve it is.
        points: Its portfolios from the least risk to the most return, which is the
            order to draw them in; their risk need not rise along it.
        reason: Why there are no points, in one line; ``None`` when there are.
        notes: What the owner should know about the points, such as a limit that
            could not be applied.
    """

    kind: CurveKind
    points: tuple[CurvePoint, ...]
    reason: str | None = None
    notes: tuple[str, ...] = ()


# Comparing prices is elementwise, so a book is equal only to itself.
@dataclass(frozen=True, eq=False)
class OptBook:
    """Everything read about one source for its rows to be fitted on.

    Attributes:
        book: The names with their prices and stored facts, and the source's weights.
            On a candidate source the names are every name of the run, so some have
            no weight.
        constraint_set: The header portfolio's profile; ``None`` without a portfolio
            or a profile, or when the saved one cannot be read.
        profile_note: Says that the saved profile cannot be read; ``None`` otherwise.
        barred: Names the mandate keeps out: those its eligible list does not allow,
            or, without one, those the profile's exclusions and restrictions bar.
            They stay in the fit.
        sector_split: Each name's share in each sector, by name and then sector. A
            name with no stored sector is absent.
        without_sectors: The funds among the priced names that have no stored sector
            data.
        benchmark_prices: Closes of the portfolio's benchmark in the book's currency;
            ``None`` without a portfolio or a usable benchmark.
        universe_size: How many names the run's candidates were chosen from; ``None``
            for holdings, a list, or a candidate without a run.
    """

    book: LabBook
    constraint_set: ConstraintSet | None
    profile_note: str | None
    barred: frozenset[str]
    sector_split: Mapping[str, Mapping[str, float]]
    without_sectors: tuple[str, ...]
    benchmark_prices: pd.Series | None
    universe_size: int | None


@dataclass(frozen=True)
class RowFit:
    """What computing a row gave.

    Attributes:
        weights: Weight of each name; ``None`` when the row was not solved.
        reason: Why there are no weights, in one line; ``None`` when there are.
        notes: What the owner should know about the weights, such as a setting that
            could not be applied.
    """

    weights: Mapping[str, float] | None
    reason: str | None = None
    notes: tuple[str, ...] = ()


# Here, not beside the figures, so a column header can say how long the check is
# without loading skfolio.
def held_out_days(days: int) -> int:
    """Return how many of ``days`` are kept back to measure a row: the last quarter.

    Args:
        days: Daily returns of the whole period.

    Returns:
        What is left after three quarters of them, rounded down, are fitted on.
    """
    return days - days * _FITTED_QUARTERS // _QUARTERS


@dataclass(frozen=True)
class Figures:
    """How a set of constant weights did over one run of days.

    Attributes:
        annual_return: Compounded return a year, as a fraction.
        volatility: Standard deviation of the returns a year, as a fraction.
        sharpe: Yearly Sharpe ratio at a zero risk-free rate; ``None`` when the
            returns do not vary.
    """

    annual_return: float | None
    volatility: float | None
    sharpe: float | None


@dataclass(frozen=True)
class RowResult:
    """Everything the screen shows for one line of its table.

    Attributes:
        row: The row; ``None`` for the ``now`` line, the source's own weights.
        weights: Weight of each name; ``None`` when the row was not solved.
        fitted: Figures over every day, of the weights fitted on every day.
        held_out: Figures over the last quarter, of weights fitted on the days before
            it (the ``now`` line's own weights); ``None`` when not measured.
        max_drawdown: Largest fall from a peak over every day, as a positive fraction.
        cvar_95: Average loss on the worst 5% of all days, as a positive fraction.
        largest: The largest weight; ``None`` when nothing is held.
        names: How many names are held: a weight of ``HELD_FROM`` or more.
        effective_names: One over the sum of the squared shares of the names held;
            ``None`` when nothing is held.
        breaches: One line for each limit of the profile the weights break.
        reason: Why there are no figures, in one line; ``None`` when there are.
        notes: What the owner should know about the weights or the figures.
    """

    row: OptRow | None
    weights: Mapping[str, float] | None
    fitted: Figures | None
    held_out: Figures | None
    max_drawdown: float | None
    cvar_95: float | None
    largest: float | None
    names: int
    effective_names: float | None
    breaches: tuple[str, ...]
    reason: str | None
    notes: tuple[str, ...]
