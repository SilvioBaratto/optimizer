"""What a portfolio is made of, and which parts of it earned the return."""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Callable, Mapping

import pandas as pd
from optimizer.fx import normalize_currency_code

from fund.analysis_types import (
    CASH_LABEL,
    NOT_KNOWN_LABEL,
    EarnedByGrouping,
    HoldingFacts,
    MadeOfGrouping,
    Slice,
)

# A rest smaller than this is the float noise of adding up weights, not a group.
_NEGLIGIBLE = 1e-6


def sector_split(facts: HoldingFacts | None) -> dict[str, float]:
    """Return the fraction of a holding in each sector it is stored in.

    Args:
        facts: What is stored about the holding; ``None`` when nothing is.

    Returns:
        Fractions by sector, never adding to more than 1. What they leave of 1 is not
        known, and a holding with no sector data gives an empty mapping.
    """
    reported = {} if facts is None else dict(facts.sector_weights)
    known = {
        sector: fraction
        for sector, fraction in reported.items()
        if math.isfinite(fraction) and fraction > 0
    }
    # Funds report totals slightly over 1; scaled back, they cannot turn the rest
    # negative or count more than the holding's weight.
    scale = max(sum(known.values()), 1.0)
    return {sector: fraction / scale for sector, fraction in known.items()}


def _sectors(facts: HoldingFacts | None) -> dict[str, float]:
    """Return the fraction of a holding in each sector, the unreported rest included."""
    split = sector_split(facts)
    rest = 1.0 - sum(split.values())
    if rest > _NEGLIGIBLE:
        split[NOT_KNOWN_LABEL] = rest
    return split


def _label(facts: HoldingFacts | None, grouping: MadeOfGrouping) -> str:
    if facts is None:
        return NOT_KNOWN_LABEL
    if grouping is MadeOfGrouping.ASSET_CLASS:
        return facts.asset_class or NOT_KNOWN_LABEL
    if not facts.currency:
        return NOT_KNOWN_LABEL
    return normalize_currency_code(facts.currency)[0]


def _gather(
    weights: Mapping[str, float],
    split_of: Callable[[str], Mapping[str, float]],
    yearly: Mapping[str, float],
) -> list[tuple[str, float, float]]:
    """Add up each group's weight and part of the return, with cash as its own group."""
    held: defaultdict[str, float] = defaultdict(float)
    earned: defaultdict[str, float] = defaultdict(float)
    for ticker, weight in weights.items():
        for label, fraction in split_of(ticker).items():
            held[label] += weight * fraction
            earned[label] += weight * fraction * yearly.get(ticker, 0.0)
    cash = 1.0 - sum(weights.values())
    if cash > _NEGLIGIBLE:
        held[CASH_LABEL] += cash
    return [(label, weight, earned[label]) for label, weight in held.items()]


def made_of(
    weights: Mapping[str, float],
    facts: Mapping[str, HoldingFacts],
    *,
    by: MadeOfGrouping | str,
) -> tuple[Slice, ...]:
    """Split the portfolio's weight by asset class, sector or currency.

    Args:
        weights: Weight of each holding. What they leave of 1 is cash.
        facts: What is stored about each holding; one without facts is not known.
        by: A ``MadeOfGrouping`` or its value. A fund is split across sectors by its
            sector weights, and a minor currency unit counts as its currency.

    Returns:
        The groups, heaviest first, without a part of the return. Their weights add
        up to 1.

    Raises:
        ValueError: ``by`` is not the value of a ``MadeOfGrouping``.
    """
    grouping = MadeOfGrouping(by)

    def split_of(ticker: str) -> Mapping[str, float]:
        if grouping is MadeOfGrouping.SECTOR:
            return _sectors(facts.get(ticker))
        return {_label(facts.get(ticker), grouping): 1.0}

    slices = (
        Slice(label, weight, None)
        for label, weight, _ in _gather(weights, split_of, {})
    )
    return tuple(sorted(slices, key=lambda row: row.weight, reverse=True))


def earned_by(
    returns: pd.DataFrame,
    weights: Mapping[str, float],
    facts: Mapping[str, HoldingFacts],
    *,
    by: EarnedByGrouping | str,
    periods: int,
) -> tuple[Slice, ...]:
    """Split the average yearly return by holding or by sector.

    The average is the arithmetic one, mean daily return times ``periods``, which is
    what can be added up; it differs from the compounded return a year.

    Args:
        returns: Daily linear returns without gaps.
        weights: Weight of each holding, every one a column of ``returns``. What
            they leave of 1 is cash earning nothing.
        facts: What is stored about each holding, read for the sector grouping.
        by: An ``EarnedByGrouping`` or its value.
        periods: Trading days in a year.

    Returns:
        The groups, the largest part of the return first. Their weights add up to 1
        and their parts to the portfolio's average yearly return.

    Raises:
        KeyError: A weight has no column in ``returns``.
        ValueError: ``by`` is not the value of an ``EarnedByGrouping``.
    """
    grouping = EarnedByGrouping(by)
    yearly = (returns[list(weights)].mean() * periods).to_dict()

    def split_of(ticker: str) -> Mapping[str, float]:
        if grouping is EarnedByGrouping.SECTOR:
            return _sectors(facts.get(ticker))
        return {ticker: 1.0}

    slices = (Slice(*group) for group in _gather(weights, split_of, yearly))
    return tuple(
        sorted(slices, key=lambda row: row.part_of_return or 0.0, reverse=True)
    )
