"""Say in one line what a row cannot be computed with, or does not do as asked."""

from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING, cast

from fund.lab_optimise_kwargs import binding_most_names, typed_pairs
from fund.opt_types import Optimiser, SettingValue

if TYPE_CHECKING:
    from fund.lab_optimise import OptInputs

__all__ = ["FAILED", "failure_reason", "limits_reason", "row_notes"]

FAILED = "The optimiser could not solve this row."
_TOLERANCE = 1e-9
_RADIUS_RANGE = (1e-4, 2e-3)


def _percent(share: float) -> str:
    return f"{share * 100:g}%"


def limits_reason(
    optimiser: Optimiser, values: Mapping[str, SettingValue], inputs: OptInputs
) -> str | None:
    """Name a limit no weights can meet, which a solver only calls a failure.

    Args:
        optimiser: The row's optimiser.
        values: The row's live values.
        inputs: The source the row would be fitted on.

    Returns:
        The reason in one line, or ``None`` when the row can be tried.
    """
    return (
        _bounds_reason(values, inputs.returns.shape[1])
        or _radius_reason(values)
        or _budgets_reason(values, inputs)
        or _sector_reason(optimiser, values, inputs)
    )


def _bounds_reason(values: Mapping[str, SettingValue], names: int) -> str | None:
    budget = cast("float", values["budget"])
    most = binding_most_names(values, names)
    held = names if most is None else most
    cap = cast("float | None", values.get("cap"))
    if cap is not None and cap * held < budget - _TOLERANCE:
        return (
            f"With a cap of {_percent(cap)}, {held} names hold at most "
            f"{_percent(cap * held)}, not the {_percent(budget)} to invest."
        )
    # With a limit on the names, the floor holds only the names held.
    floored = names if most is None else 1
    floor = cast("float | None", values.get("floor"))
    if floor is not None and floor * floored > budget + _TOLERANCE:
        return (
            f"With a floor of {_percent(floor)}, {floored} names need at least "
            f"{_percent(floor * floored)}, more than the {_percent(budget)} to invest."
        )
    return None


def _radius_reason(values: Mapping[str, SettingValue]) -> str | None:
    radius = cast("float | None", values.get("radius"))
    low, high = _RADIUS_RANGE
    if radius is None or low - _TOLERANCE <= radius <= high + _TOLERANCE:
        return None
    return f"The radius must be between {_percent(low)} and {_percent(high)}."


def _budgets_reason(
    values: Mapping[str, SettingValue], inputs: OptInputs
) -> str | None:
    typed = typed_pairs(values, "budgets")
    if not typed:
        return None
    names = list(inputs.returns.columns)
    if absent := [name for name in typed if name not in names]:
        return (
            f"A budget is typed for {', '.join(absent)}, which this source does "
            "not hold."
        )
    total = sum(typed.values())
    if total > 1.0 + _TOLERANCE:
        return f"The typed budgets add to {_percent(total)}, more than 100%."
    if len(typed) == len(names) and total < 1.0 - _TOLERANCE:
        return (
            "Every name has a typed budget and they add to "
            f"{_percent(total)}, not 100%."
        )
    return None


def _exposed(inputs: OptInputs, sector: str) -> bool:
    return any(
        inputs.sector_split.get(name, {}).get(sector, 0.0) > 0.0
        for name in inputs.returns.columns
    )


def _sector_reason(
    optimiser: Optimiser, values: Mapping[str, SettingValue], inputs: OptInputs
) -> str | None:
    for sector, floor in typed_pairs(values, "sector_floors").items():
        if floor > 0.0 and not _exposed(inputs, sector):
            return (
                f"No name counts in {sector}, so its floor of {_percent(floor)} "
                "cannot be met."
            )
    if optimiser is not Optimiser.RISK_BUDGETING:
        return None
    for sector, cap in typed_pairs(values, "sector_caps").items():
        if cap <= 0.0 and _exposed(inputs, sector):
            return (
                f"Risk budgeting holds every name, so a cap of 0% on {sector} "
                "cannot be met; leave those names out."
            )
    return None


def row_notes(
    values: Mapping[str, SettingValue],
    unused: Mapping[str, str],
    inputs: OptInputs,
) -> tuple[str, ...]:
    """Say what a computed row leaves out of what it shows.

    Args:
        values: Every value of the row, greyed ones included.
        unused: The reason by setting key for each greyed setting.
        inputs: The source the row is fitted on.

    Returns:
        One line each for a most-names limit that is not applied and for the names a
        sector limit cannot see.
    """
    notes: list[str] = []
    if "most_names" in values and "most_names" in unused:
        limit = values["most_names"]
        reason = unused["most_names"]
        notes.append(f"The limit of {limit} names is not applied. {reason}")
    live = (key for key in ("sector_caps", "sector_floors") if key not in unused)
    if any(typed_pairs(values, key) for key in live):
        split = inputs.sector_split
        if unseen := [n for n in inputs.returns.columns if not split.get(n)]:
            listed = ", ".join(unseen)
            notes.append(f"Not counted in any sector, none is stored: {listed}.")
    return tuple(notes)


def failure_reason(values: Mapping[str, SettingValue]) -> str:
    """Say that a row could not be solved, naming the limits it was given.

    Args:
        values: The row's live values.

    Returns:
        One sentence without the solver's own words.
    """
    floor = cast("float", values.get("floor", 0.0))
    cap = cast("float", values.get("cap", 1.0))
    limits = [
        f"a floor of {_percent(floor)}" if floor > 0.0 else "",
        f"a cap of {_percent(cap)}" if cap < 1.0 else "",
        f"at most {values['most_names']} names" if "most_names" in values else "",
        "sector caps" if values.get("sector_caps") else "",
        "sector floors" if values.get("sector_floors") else "",
        "a turnover limit" if "turnover" in values else "",
        "a tracking-error limit" if "tracking_error" in values else "",
        "a most risk" if "most_risk" in values else "",
        "a least return" if "least_return" in values else "",
    ]
    if not any(limits):
        return FAILED
    named = ", ".join(limit for limit in limits if limit)
    return f"The optimiser could not solve this row with its limits: {named}."
