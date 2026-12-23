"""Tests for ``portopt_db.etf_views``, the ETF screens' result types.

The module is the contract the ETF reader, ``fund.observe`` and the HOLD, MIX and DES
views share, so the tests pin what they rely on: the read limits, the field order every
reader and fake builds in, that every value type is immutable, and that the port imports
nothing outside the standard library.
"""

from __future__ import annotations

import dataclasses
import datetime as dt
import subprocess
import sys

import pytest

from portopt_db import etf_views
from portopt_db.etf_views import (
    HOLDINGS_LIMIT,
    MIX_ROW_LIMIT,
    BondProfile,
    EtfFacts,
    HoldingRow,
    HoldingsView,
    MixView,
    ValuationRatios,
    WeightRow,
    WeightSection,
)

_DAY = dt.date(2026, 12, 12)
_STAMP = dt.datetime(2026, 12, 12, 7, 0, tzinfo=dt.timezone.utc)

_FIELD_ORDER: dict[type, tuple[str, ...]] = {
    HoldingRow: ("symbol", "name", "weight", "known"),
    HoldingsView: ("rows", "as_of", "updated_at"),
    WeightRow: ("label", "weight"),
    WeightSection: ("rows", "as_of"),
    ValuationRatios: (
        "price_to_earnings",
        "price_to_book",
        "price_to_sales",
        "price_to_cashflow",
        "as_of",
    ),
    BondProfile: ("duration", "maturity", "as_of"),
    MixView: ("assets", "sectors", "valuation", "bonds", "ratings"),
    EtfFacts: (
        "fund_family",
        "category",
        "legal_type",
        "expense_ratio",
        "total_assets",
        "net_asset_value",
        "turnover",
        "currency",
        "description",
        "as_of",
    ),
}


def _one_of_each_value_type() -> tuple[object, ...]:
    holding = HoldingRow("AAPL", "Apple Inc.", 0.05, True)
    section = WeightSection((WeightRow("stock", 0.9),), _DAY)
    valuation = ValuationRatios(25.0, 4.0, 3.0, 18.0, _DAY)
    bonds = BondProfile(6.1, 8.4, _DAY)
    return (
        holding,
        HoldingsView((holding,), _DAY, _STAMP),
        section.rows[0],
        section,
        valuation,
        bonds,
        MixView(section, None, valuation, bonds, None),
        EtfFacts(
            "Vanguard",
            "Global Large-Cap Blend",
            "UCITS",
            0.0022,
            1.0e10,
            110.5,
            0.07,
            "USD",
            "Tracks an index.",
            _DAY,
        ),
    )


def test_the_limits_have_the_agreed_values() -> None:
    assert HOLDINGS_LIMIT == 100
    assert MIX_ROW_LIMIT == 20


@pytest.mark.parametrize(
    "value", _one_of_each_value_type(), ids=lambda value: type(value).__name__
)
def test_the_value_types_are_frozen(value: object) -> None:
    """Every result crosses threads between the reader and the cockpit."""
    assert dataclasses.is_dataclass(value)
    with pytest.raises(dataclasses.FrozenInstanceError):
        setattr(value, "zz_new_field", 1)  # noqa: B010


def test_every_result_type_is_covered_by_the_frozen_check() -> None:
    """A dataclass added to the module without an entry here fails."""
    defined = {
        member
        for member in vars(etf_views).values()
        if dataclasses.is_dataclass(member)
        and getattr(member, "__module__", None) == etf_views.__name__
    }

    assert {type(value) for value in _one_of_each_value_type()} == defined
    assert set(_FIELD_ORDER) == defined


@pytest.mark.parametrize(
    ("result_type", "names"),
    list(_FIELD_ORDER.items()),
    ids=[result_type.__name__ for result_type in _FIELD_ORDER],
)
def test_the_result_types_carry_the_fields_the_reader_builds(
    result_type: type, names: tuple[str, ...]
) -> None:
    """The readers and the fakes construct the rows positionally."""
    assert tuple(field.name for field in dataclasses.fields(result_type)) == names


def test_the_port_module_imports_only_the_standard_library() -> None:
    """The cockpit types against the results without loading SQLAlchemy."""
    probe = (
        "import sys\n"
        "before = set(sys.modules)\n"
        "import portopt_db.etf_views\n"
        "loaded = {name.split('.')[0] for name in set(sys.modules) - before}\n"
        "print(sorted(loaded - set(sys.stdlib_module_names) - {'portopt_db'}))\n"
    )

    # The interpreter and the probe text are fixed; nothing external reaches argv.
    probe_run = subprocess.run(  # noqa: S603
        [sys.executable, "-I", "-c", probe],
        capture_output=True,
        text=True,
        check=True,
        timeout=60,
    )

    assert probe_run.stdout.strip() == "[]"


def test_exports_are_listed() -> None:
    """Every public name the module defines is exported, constants first."""
    defined_here = {
        name
        for name, member in vars(etf_views).items()
        if not name.startswith("_")
        and (
            (name.isupper() and isinstance(member, int))
            or getattr(member, "__module__", None) == etf_views.__name__
        )
    }

    assert etf_views.__all__ == sorted(
        defined_here, key=lambda name: (not name.isupper(), name)
    )
