"""Say in one line what a row cannot be computed with, or does not do as asked."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import replace
from typing import TYPE_CHECKING, Any, cast

from fund.lab_optimise_kwargs import binding_most_names, typed_pairs
from fund.lab_types import ViewMethod
from fund.lab_view_words import black_litterman_words
from fund.opt_rules import NO_VIEWS_REASON, RowContext, greyed, settings_of
from fund.opt_types import RADIUS_RANGE, Optimiser, SettingValue
from fund.tools._base import thin_sample

if TYPE_CHECKING:
    from fund.lab_optimise import OptInputs
    from fund.lab_types import View

__all__ = [
    "FAILED",
    "POOLING_REMEDY",
    "failure_reason",
    "limits_reason",
    "percent",
    "row_notes",
    "thin_reason",
    "views_reason",
]

_CANNOT_SOLVE = "The optimiser could not solve"
FAILED = f"{_CANNOT_SOLVE} this row."
POOLING_REMEDY = "use entropy pooling"
_TOLERANCE = 1e-9


def percent(share: float) -> str:
    """Spell a limit as the owner types it: 0.025 is ``2.5%``.

    Args:
        share: The limit as a fraction.

    Returns:
        The percentage without trailing zeros.
    """
    return f"{share * 100:g}%"


def thin_reason(prices: Any, returns: Any) -> str | None:
    """Say that the shared history is too short to fit a row on.

    Args:
        prices: Closes of the names, each over its own history in the window.
        returns: The names' linear returns on the days all of them have.

    Returns:
        The reason in one line, naming the name with the shortest history; ``None``
        when the history is deep enough (``fund.tools._base.thin_sample``).
    """
    thin = thin_sample(prices, returns)
    if thin is None:
        return None
    return (
        f"Too little shared history: {thin.observations} returns shared by all "
        f"{thin.assets} names, need at least {thin.required}; {thin.shortest} has "
        f"only {thin.shortest_days} priced days, so leave it out (x) or wait for more "
        "history."
    )


def views_reason(
    optimiser: Optimiser,
    values: Mapping[str, SettingValue],
    context: RowContext,
    views: Sequence[View],
) -> str | None:
    """Say why the source cannot give a row the views it asks for.

    Without this the rules would only grey the views, and the row would be fitted
    without them while it says it uses them.

    Args:
        optimiser: The row's optimiser.
        values: The row's values, greyed ones included.
        context: The source the row would be computed on.
        views: The views typed on the source.

    Returns:
        The reason in one line; ``None`` for a row that does not ask for the views,
        that gets them, or whose weights they could not move.
    """
    method = values.get("views_method")
    if method is None or "views_method" not in settings_of(optimiser):
        return None
    # A source that offers every view: what stays greyed there, no view could move.
    taking_any = replace(context, has_views=True, black_litterman_ok=True)
    if "views_method" in greyed(optimiser, values, taking_any):
        return None
    if not context.has_views:
        return NO_VIEWS_REASON
    if method != ViewMethod.BLACK_LITTERMAN.value or context.black_litterman_ok:
        return None
    return black_litterman_words(views, (), POOLING_REMEDY)


def limits_reason(
    optimiser: Optimiser,
    values: Mapping[str, SettingValue],
    inputs: OptInputs,
    left_out: Sequence[str] = (),
) -> str | None:
    """Name a limit no weights can meet, which a solver only calls a failure.

    Args:
        optimiser: The row's optimiser.
        values: The row's live values.
        inputs: The source the row would be fitted on.
        left_out: Names of the source the row is not fitted on, because it uses the
            views and they never move; each is given no weight.

    Returns:
        The reason in one line, or ``None`` when the row can be tried.
    """
    return (
        _left_out_reason(values, inputs, left_out)
        or _bounds_reason(values, inputs.returns.shape[1])
        or _radius_reason(values)
        or _budgets_reason(values, inputs)
        or _sector_reason(optimiser, values, inputs)
    )


def _left_out_reason(
    values: Mapping[str, SettingValue], inputs: OptInputs, left_out: Sequence[str]
) -> str | None:
    typed = typed_pairs(values, "budgets")
    if budgeted := [name for name in left_out if name in typed]:
        return (
            f"A budget is typed for {', '.join(budgeted)}, which never moves, so your "
            "views leave it out."
        )
    most = cast("float | None", values.get("turnover"))
    held = inputs.current or {}
    if most is None:
        return None
    if sold := [name for name in left_out if held.get(name, 0.0) > most + _TOLERANCE]:
        return (
            f"Your views leave out {', '.join(sold)}, which never moves: selling it "
            "all is more than the most change per name."
        )
    return None


def _bounds_reason(values: Mapping[str, SettingValue], names: int) -> str | None:
    budget = cast("float", values["budget"])
    most = binding_most_names(values, names)
    held = names if most is None else most
    cap = cast("float | None", values.get("cap"))
    if cap is not None and cap * held < budget - _TOLERANCE:
        return (
            f"With a cap of {percent(cap)}, {held} names hold at most "
            f"{percent(cap * held)}, not the {percent(budget)} to invest."
        )
    # With a limit on the names, the floor holds only the names held.
    floored = names if most is None else 1
    floor = cast("float | None", values.get("floor"))
    if floor is not None and floor * floored > budget + _TOLERANCE:
        return (
            f"With a floor of {percent(floor)}, {floored} names need at least "
            f"{percent(floor * floored)}, more than the {percent(budget)} to invest."
        )
    return None


def _radius_reason(values: Mapping[str, SettingValue]) -> str | None:
    radius = cast("float | None", values.get("radius"))
    low, high = RADIUS_RANGE
    if radius is None or low - _TOLERANCE <= radius <= high + _TOLERANCE:
        return None
    return f"The radius must be between {percent(low)} and {percent(high)}."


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
        return f"The typed budgets add to {percent(total)}, more than 100%."
    if len(typed) == len(names) and total < 1.0 - _TOLERANCE:
        return (
            f"Every name has a typed budget and they add to {percent(total)}, not 100%."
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
                f"No name counts in {sector}, so its floor of {percent(floor)} "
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


def failure_reason(
    values: Mapping[str, SettingValue], subject: str = "this row"
) -> str:
    """Say that a solve failed, naming the limits it was given.

    Args:
        values: The live values of what was solved.
        subject: What was solved, as the sentence names it.

    Returns:
        One sentence without the solver's own words.
    """
    floor = cast("float", values.get("floor", 0.0))
    cap = cast("float", values.get("cap", 1.0))
    limits = [
        f"a floor of {percent(floor)}" if floor > 0.0 else "",
        f"a cap of {percent(cap)}" if cap < 1.0 else "",
        f"at most {values['most_names']} names" if "most_names" in values else "",
        "sector caps" if values.get("sector_caps") else "",
        "sector floors" if values.get("sector_floors") else "",
        "a turnover limit" if "turnover" in values else "",
        "a tracking-error limit" if "tracking_error" in values else "",
        "a most risk" if "most_risk" in values else "",
        "a least return" if "least_return" in values else "",
    ]
    if not any(limits):
        return f"{_CANNOT_SOLVE} {subject}."
    named = ", ".join(limit for limit in limits if limit)
    return f"{_CANNOT_SOLVE} {subject} with its limits: {named}."
