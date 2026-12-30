"""What a portfolio is made of, and which parts of it earned the return."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from fund.analysis_breakdown import earned_by, made_of
from fund.analysis_types import EarnedByGrouping, HoldingFacts, MadeOfGrouping

_YEAR = 252


def _stock(sector: str, currency: str = "EUR") -> HoldingFacts:
    return HoldingFacts("equity", ((sector, 1.0),), False, currency)


def _fund(*sectors: tuple[str, float]) -> HoldingFacts:
    return HoldingFacts("fixed_income", sectors, True, "USD")


def _weights_of(slices) -> dict[str, float]:
    return {row.label: row.weight for row in slices}


def test_a_fund_is_split_by_sector_and_the_rest_is_not_known() -> None:
    facts = {"FUND": _fund(("technology", 0.6), ("healthcare", 0.3))}

    slices = made_of({"FUND": 0.5}, facts, by="sector")

    assert _weights_of(slices) == pytest.approx(
        {"cash": 0.5, "technology": 0.30, "healthcare": 0.15, "not known": 0.05}
    )
    assert [row.label for row in slices] == [
        "cash",
        "technology",
        "healthcare",
        "not known",
    ]
    assert {row.part_of_return for row in slices} == {None}


def test_sector_weights_over_one_leave_no_negative_rest() -> None:
    facts = {"FUND": _fund(("technology", 0.8), ("healthcare", 0.4))}

    slices = made_of({"FUND": 1.0}, facts, by="sector")

    assert _weights_of(slices) == pytest.approx(
        {"technology": 2 / 3, "healthcare": 1 / 3}
    )


@pytest.mark.parametrize("by", list(MadeOfGrouping))
def test_cash_is_its_own_group(by: MadeOfGrouping) -> None:
    facts = {"A": _stock("technology"), "B": _stock("energy")}

    slices = made_of({"A": 0.5, "B": 0.3}, facts, by=by)

    assert _weights_of(slices)["cash"] == pytest.approx(0.2)
    assert sum(row.weight for row in slices) == pytest.approx(1.0)


def test_a_fully_invested_book_has_no_cash_group() -> None:
    weights = dict.fromkeys("ABCDEFGHIJ", 0.1)

    slices = made_of(weights, {}, by="asset_class")

    assert _weights_of(slices) == pytest.approx({"not known": 1.0})


def test_pence_listings_count_as_pounds() -> None:
    facts = {
        "PENCE": _stock("energy", "GBp"),
        "POUNDS": _stock("energy", "GBP"),
        "UNKNOWN": HoldingFacts(None, (), False, None),
    }

    slices = made_of(
        {"PENCE": 0.5, "POUNDS": 0.2, "UNKNOWN": 0.3}, facts, by="currency"
    )

    assert _weights_of(slices) == pytest.approx({"GBP": 0.7, "not known": 0.3})


def test_the_groupings_keep_their_values_and_another_is_refused() -> None:
    returns = pd.DataFrame({"A": [0.01, 0.02]})

    assert [choice.value for choice in MadeOfGrouping] == [
        "asset_class",
        "sector",
        "currency",
    ]
    assert [choice.value for choice in EarnedByGrouping] == ["holding", "sector"]
    with pytest.raises(ValueError, match="holding"):
        made_of({"A": 1.0}, {}, by="holding")
    with pytest.raises(ValueError, match="currency"):
        earned_by(returns, {"A": 1.0}, {}, by="currency", periods=_YEAR)


def test_parts_add_up_to_the_average_yearly_return() -> None:
    noise = np.random.default_rng(11).normal(0.0004, 0.01, (60, 3))
    returns = pd.DataFrame(noise, columns=["A", "B", "FUND"])
    weights = {"A": 0.4, "B": 0.3, "FUND": 0.2}
    facts = {
        "A": _stock("technology"),
        "B": _stock("energy"),
        "FUND": _fund(("technology", 0.5)),
    }
    yearly = (returns[list(weights)] @ pd.Series(weights)).mean() * _YEAR

    for by in EarnedByGrouping:
        slices = earned_by(returns, weights, facts, by=by, periods=_YEAR)

        parts = [row.part_of_return for row in slices]
        assert sum(parts) == pytest.approx(yearly)
        assert parts == sorted(parts, reverse=True)
        assert _weights_of(slices)["cash"] == pytest.approx(0.1)


def test_a_holding_earns_its_weight_times_its_average_and_cash_nothing() -> None:
    returns = pd.DataFrame({"A": [0.01, 0.03], "B": [-0.02, 0.0]})
    facts = {"A": _stock("technology"), "B": _stock("energy")}

    slices = earned_by(returns, {"A": 0.5, "B": 0.3}, facts, by="holding", periods=10)

    assert [row.label for row in slices] == ["A", "cash", "B"]
    assert [row.weight for row in slices] == pytest.approx([0.5, 0.2, 0.3])
    assert [row.part_of_return for row in slices] == pytest.approx([0.1, 0.0, -0.03])
