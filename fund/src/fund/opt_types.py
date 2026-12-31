"""What a row of the optimiser screen is, and what computing it gives.

Standard library only, so the screens' text models and the store of rows can use them
without loading pandas or skfolio. Which settings act on a row is in ``opt_rules``.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from enum import Enum

__all__ = [
    "MAX_ROWS",
    "OBJECTIVES",
    "RISK_MEASURES",
    "FrontierChoice",
    "OptRow",
    "Optimiser",
    "RowFit",
    "SettingValue",
    "restore_starting",
    "starting_rows",
]

MAX_ROWS = 12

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
