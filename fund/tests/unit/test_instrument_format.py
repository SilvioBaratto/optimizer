"""How the instrument screens spell a number: scale, currency and unit.

A statement table stamps one currency on every row, although a share count, a ratio or
a rate is not money, so the unit decides the spelling and the currency is only added
where it belongs.
"""

from __future__ import annotations

from decimal import Decimal

import pytest

from fund.tui._views.instrument_format import (
    UnitKind,
    currency_label,
    format_value,
    major_unit,
)

Number = Decimal | float | int


@pytest.mark.parametrize(
    ("value", "shown"),
    [
        (114477000000, "114.5B USD"),
        (Decimal("114477000000.000000"), "114.5B USD"),
        (114477000000.0, "114.5B USD"),
        (10**14, "100.0T USD"),
        (-1_200_000_000, "-1.2B USD"),
        (Decimal("-1234"), "-1.2K USD"),
        (0, "0 USD"),
        (Decimal("0.000"), "0 USD"),
        (999, "999 USD"),
        (12.5, "12.5 USD"),
        (12.345, "12.35 USD"),
        (Decimal("-0.004"), "0 USD"),
    ],
)
def test_money_scales_and_names_the_currency(value: Number, shown: str) -> None:
    assert format_value(value, UnitKind.MONEY, "USD") == shown


@pytest.mark.parametrize(
    ("value", "shown"),
    [
        (999.9, "999.9 USD"),
        (999.99, "999.99 USD"),
        (999.999, "1.0K USD"),
        (1000, "1.0K USD"),
        (999_949, "999.9K USD"),
        (999_950, "1.0M USD"),
        (999_999, "1.0M USD"),
        (10**6, "1.0M USD"),
        (999_949_999_999, "999.9B USD"),
        (999_950_000_000, "1.0T USD"),
        (10**12, "1.0T USD"),
        (-999_999, "-1.0M USD"),
        (-(10**12), "-1.0T USD"),
    ],
)
def test_a_value_that_rounds_up_to_the_next_scale_is_spelled_in_that_scale(
    value: Number, shown: str
) -> None:
    assert format_value(value, UnitKind.MONEY, "USD") == shown


def test_money_without_a_currency_prints_none() -> None:
    assert format_value(114477000000, UnitKind.MONEY) == "114.5B"
    assert format_value(114477000000, UnitKind.MONEY, None) == "114.5B"
    assert format_value(114477000000, UnitKind.MONEY, "") == "114.5B"


@pytest.mark.parametrize("kind", list(UnitKind))
def test_a_figure_at_the_edge_of_a_float_does_not_raise(kind: UnitKind) -> None:
    assert format_value(1.7e308, kind, "USD") != "-"
    assert format_value(-1.7e308, kind, "USD") != "-"
    assert format_value(1e-320, kind, "USD") != "-"


def test_money_of_a_huge_float_is_scaled_in_trillions() -> None:
    assert format_value(1e300, UnitKind.MONEY, "USD").endswith("T USD")


@pytest.mark.parametrize("kind", list(UnitKind))
def test_a_decimal_beyond_any_float_is_shown_as_missing(kind: UnitKind) -> None:
    assert format_value(Decimal("1E+400"), kind, "USD") == "-"


@pytest.mark.parametrize(
    ("code", "label"),
    [("GBp", "pence"), ("GBX", "pence"), ("ZAc", "cents")],
)
def test_a_minor_unit_is_spelled_in_words(code: str, label: str) -> None:
    assert currency_label(code) == label
    assert format_value(1500, UnitKind.MONEY, code) == f"1.5K {label}"
    assert format_value(6.42, UnitKind.PER_SHARE, code) == f"6.42 {label}"


@pytest.mark.parametrize("code", ["USD", "GBP", "usd", "Usd", "EUR", "ILA"])
def test_a_currency_label_is_never_changed_apart_from_the_minor_units(
    code: str,
) -> None:
    assert currency_label(code) == code


def test_a_missing_currency_has_an_empty_label() -> None:
    assert currency_label(None) == ""


@pytest.mark.parametrize(
    ("code", "label"),
    [
        ("US\x1b[2J\x07D", "US[2JD"),
        ("GB\x07p", "pence"),
        ("US\r\nD\t", "US D"),
        ("\x1b\x07", ""),
    ],
)
def test_a_stored_currency_loses_its_control_characters(code: str, label: str) -> None:
    assert currency_label(code) == label


def test_a_minor_unit_with_a_control_character_keeps_its_major_unit() -> None:
    assert major_unit("GB\x1b\x07p") == "GBP"


@pytest.mark.parametrize(
    ("code", "major"),
    [
        ("GBp", "GBP"),
        ("GBX", "GBP"),
        ("ZAc", "ZAR"),
        ("ILA", "ILS"),
        ("USD", "USD"),
        ("GBP", "GBP"),
        ("usd", "usd"),
        (None, None),
    ],
)
def test_major_unit_maps_a_minor_unit_to_its_currency(
    code: str | None, major: str | None
) -> None:
    assert major_unit(code) == major


@pytest.mark.parametrize(
    ("value", "shown"),
    [
        (15_400_000_000, "15.4B"),
        (Decimal("15400000000"), "15.4B"),
        (999, "999"),
        (999.4, "999"),
        (999.6, "1.0K"),
        (1000, "1.0K"),
        (1_234_567, "1.2M"),
        (0, "0"),
        (-2_500_000, "-2.5M"),
    ],
)
def test_a_count_scales_like_money_but_never_has_a_currency(
    value: Number, shown: str
) -> None:
    assert format_value(value, UnitKind.COUNT) == shown
    assert format_value(value, UnitKind.COUNT, "USD") == shown


@pytest.mark.parametrize(
    ("value", "currency", "shown"),
    [
        (6.42, "USD", "6.42 USD"),
        (Decimal("6.4"), "USD", "6.40 USD"),
        (Decimal("-1.5"), "EUR", "-1.50 EUR"),
        (6.42, None, "6.42"),
        (6.425, "USD", "6.43 USD"),
        (0, "USD", "0.00 USD"),
        (-0.004, "USD", "0.00 USD"),
        (1234.5, "USD", "1234.50 USD"),
    ],
)
def test_a_per_share_figure_has_two_decimals_and_no_scale(
    value: Number, currency: str | None, shown: str
) -> None:
    assert format_value(value, UnitKind.PER_SHARE, currency) == shown


@pytest.mark.parametrize(
    ("value", "shown"),
    [
        (Decimal("0.150"), "0.15"),
        (0.15, "0.15"),
        (25.127, "25.13"),
        (-1.5, "-1.50"),
        (1500, "1500.00"),
    ],
)
def test_a_ratio_has_two_decimals_and_never_a_currency(
    value: Number, shown: str
) -> None:
    assert format_value(value, UnitKind.RATIO) == shown
    assert format_value(value, UnitKind.RATIO, "USD") == shown


@pytest.mark.parametrize(
    ("value", "shown"),
    [
        (Decimal("0.150"), "15.0%"),
        (0.15, "15.0%"),
        (Decimal("-0.032"), "-3.2%"),
        (1.5, "150.0%"),
        (0, "0.0%"),
        (Decimal("0.12345"), "12.3%"),
    ],
)
def test_a_percent_is_a_stored_fraction_times_one_hundred(
    value: Number, shown: str
) -> None:
    assert format_value(value, UnitKind.PERCENT, "USD") == shown


@pytest.mark.parametrize(
    ("value", "shown"),
    [(0.0022, "0.22%"), (0.00095, "0.10%"), (Decimal("0.0003"), "0.03%"), (0, "0.00%")],
)
def test_a_fee_is_a_percent_with_two_decimals(value: Number, shown: str) -> None:
    assert format_value(value, UnitKind.PERCENT_FINE, "USD") == shown


@pytest.mark.parametrize(
    ("value", "shown"),
    [(7.5, "750%"), (0.07, "7%"), (0.034, "3.4%"), (1, "100%"), (0, "0%")],
)
def test_a_trimmed_percent_drops_only_a_zero_decimal(value: Number, shown: str) -> None:
    assert format_value(value, UnitKind.PERCENT_TRIMMED, "USD") == shown


@pytest.mark.parametrize(
    ("value", "shown"),
    [(6.74, "6.7%"), (Decimal("-2.3"), "-2.3%"), (0, "0.0%"), (150, "150.0%")],
)
def test_percent_points_are_already_a_percentage(value: Number, shown: str) -> None:
    assert format_value(value, UnitKind.PERCENT_POINTS, "USD") == shown


@pytest.mark.parametrize(
    ("value", "shown"),
    [
        (Decimal("1234.500000"), "1234.5"),
        (114477000000, "114477000000"),
        (0.1, "0.1"),
        (1e-7, "0.0000001"),
        (Decimal("0.000"), "0"),
        (Decimal("1E+3"), "1000"),
        (-12.5, "-12.5"),
    ],
)
def test_an_unknown_unit_prints_the_plain_number(value: Number, shown: str) -> None:
    assert format_value(value, UnitKind.UNKNOWN) == shown
    assert format_value(value, UnitKind.UNKNOWN, "USD") == shown


@pytest.mark.parametrize("kind", list(UnitKind))
@pytest.mark.parametrize(
    "value",
    [
        None,
        Decimal("NaN"),
        Decimal("sNaN"),
        Decimal("Infinity"),
        Decimal("-Infinity"),
        float("nan"),
        float("inf"),
        float("-inf"),
    ],
)
def test_a_missing_or_non_finite_value_is_a_dash(
    kind: UnitKind, value: Number | None
) -> None:
    assert format_value(value, kind, "USD") == "-"


@pytest.mark.parametrize("kind", list(UnitKind))
def test_every_kind_has_a_spelling_for_a_plain_number(kind: UnitKind) -> None:
    assert format_value(1, kind, "USD") != "-"
