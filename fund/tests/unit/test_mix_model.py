"""The text of the MIX screen: what a fund is made of, in dated sections.

The model is pure, so every rule about units, hidden sections, hostile text and widths
is decided here without a terminal; ``test_tui_mix.py`` checks that the lines reach the
screen.
"""

from __future__ import annotations

import datetime as dt

import pytest
from _etf_fakes import make_mix
from portopt_db.etf_views import (
    BondProfile,
    MixView,
    ValuationRatios,
    WeightRow,
    WeightSection,
)

from fund.tui._views.mix_model import MixText, build_mix_text, is_blank_mix
from fund.tui._views.stored_text import LINE_WIDTH

# The fake parts are dated 2026-12-11, so they are a day and a half old.
_NOW = dt.datetime(2026, 12, 12, 12, 0, tzinfo=dt.timezone.utc)
_DAY = dt.date(2026, 12, 11)
_OVER_NOTE = "* over 100% as stored"
# The widest label of a section's rows ends before this column.
_LABEL_COLUMNS = 24
_PARTS = ("assets", "sectors", "valuation", "bonds", "ratings")


def _text(mix: MixView | None = None) -> MixText:
    return build_mix_text("VWCE.DE", "Vanguard FTSE", mix or make_mix(), _NOW)


def _weights(*rows: tuple[str, float | None]) -> WeightSection:
    return WeightSection(
        tuple(WeightRow(label, weight) for label, weight in rows), _DAY
    )


def _rows(block: str) -> list[list[str]]:
    """The words of each line under a block's title."""
    return [line.split() for line in block.splitlines()[1:]]


def _labels(block: str) -> list[str]:
    return [line[:_LABEL_COLUMNS].strip() for line in block.splitlines()[1:]]


def _only(**parts: object) -> MixView:
    """A mix that stores nothing but the parts given."""
    return make_mix(**{**dict.fromkeys(_PARTS), **parts})


def test_the_header_names_the_fund() -> None:
    assert _text().header == "MIX VWCE.DE  Vanguard FTSE"


def test_sections_show_their_dates() -> None:
    text = _text(make_mix(bonds=BondProfile(6.1, 8.4, dt.date(2026, 12, 4))))

    for block, title in (
        (text.assets, "Assets"),
        (text.sectors, "Sectors"),
        (text.valuation, "Valuation"),
    ):
        assert f"{title} as of 2026-12-11 age 1.5 d" in block.splitlines()[0]
    assert "Bonds as of 2026-12-04 age 8.5 d" in text.bonds
    assert "Bond ratings as of 2026-12-11 age 1.5 d" in text.bonds


def test_an_old_part_is_flagged_stale_on_its_own() -> None:
    old = WeightSection((WeightRow("energy", 0.5),), dt.date(2026, 11, 1))

    text = _text(make_mix(sectors=old))

    assert "stale, age 41.5 d" in text.sectors.splitlines()[0]
    assert "stale" not in text.assets


def test_assets_are_named_and_shown_as_percent() -> None:
    mix = make_mix(assets=_weights(("stock", 0.991), ("bond", 0.0), ("cash", None)))

    assert _rows(_text(mix).assets) == [
        ["Stock", "99.1%"],
        ["Bond", "0.0%"],
        ["Cash", "-"],
    ]


def test_sectors_are_shown_in_words_with_a_bar_by_weight() -> None:
    sectors = _weights(
        ("basic_materials", 0.4),
        ("communication_services", 0.2),
        ("consumer_cyclical", 0.15),
        ("consumer_defensive", 0.1),
        ("energy", 0.05),
        ("financial_services", 0.04),
        ("healthcare", 0.03),
        ("industrials", 0.02),
        ("realestate", 0.01),
        ("technology", 0.0),
        ("utilities", None),
    )

    block = _text(make_mix(sectors=sectors)).sectors

    assert _labels(block) == [
        "Basic materials",
        "Communication services",
        "Consumer cyclical",
        "Consumer defensive",
        "Energy",
        "Financial services",
        "Healthcare",
        "Industrials",
        "Real estate",
        "Technology",
        "Utilities",
    ]
    bars = [line.count("█") for line in block.splitlines()[1:]]
    assert bars == sorted(bars, reverse=True)
    assert bars[0] > bars[1] > bars[2] > 0
    assert bars[-2:] == [0, 0]


def test_an_unknown_sector_key_is_shown_as_stored() -> None:
    sectors = _weights(("space_mining", 0.4), ("[red]x[/]\x1b[31m", 0.1))

    block = _text(make_mix(sectors=sectors)).sectors

    assert "space_mining" in block
    assert "[red]x[/]" in block
    assert "\x1b" not in block


def test_valuation_ratios_are_shown_as_stored() -> None:
    mix = make_mix(valuation=ValuationRatios(25.1, 4.2, None, 18.3, _DAY))

    assert _rows(_text(mix).valuation) == [
        ["Price", "to", "earnings", "25.10"],
        ["Price", "to", "book", "4.20"],
        ["Price", "to", "sales", "-"],
        ["Price", "to", "cash", "flow", "18.30"],
    ]


def test_duration_and_maturity_are_in_years() -> None:
    mix = make_mix(bonds=BondProfile(6.1, None, _DAY), ratings=None)

    assert _rows(_text(mix).bonds) == [
        ["Duration", "6.10", "years"],
        ["Maturity", "-"],
    ]


def test_ratings_come_in_a_fixed_order() -> None:
    ratings = _weights(
        ("other", 0.02),
        ("b", 0.05),
        ("aaa", 0.03),
        ("us_government", 0.4),
        ("below_b", 0.01),
        ("bbb", 0.2),
        ("unrated", 0.1),
        ("aa", 0.09),
        ("a", 0.06),
        ("bb", 0.04),
    )

    block = _text(make_mix(bonds=None, ratings=ratings)).bonds

    assert _labels(block) == [
        "US government",
        "AAA",
        "AA",
        "A",
        "BBB",
        "BB",
        "B",
        "Below B",
        "Other",
        "unrated",
    ]


@pytest.mark.parametrize(
    "bonds",
    [None, BondProfile(None, None, _DAY), BondProfile(0.0, 0.0, _DAY)],
)
def test_a_zero_only_bond_section_is_hidden(bonds: BondProfile | None) -> None:
    ratings = _weights(("aaa", 0.0), ("aa", None))

    assert _text(make_mix(bonds=bonds, ratings=ratings)).bonds == ""


def test_zero_only_weights_and_ratios_are_hidden() -> None:
    mix = make_mix(
        assets=_weights(("stock", 0.0), ("bond", None)),
        sectors=None,
        valuation=ValuationRatios(0.0, None, 0.0, None, _DAY),
    )

    text = _text(mix)

    assert (text.assets, text.sectors, text.valuation) == ("", "", "")


def test_a_weight_over_100_percent_keeps_the_note() -> None:
    mix = make_mix(
        assets=_weights(("stock", 1.3), ("cash", -0.3)),
        sectors=_weights(("energy", 1.2)),
    )

    text = _text(mix)

    assert "130.0%*" in text.assets
    assert "-30.0%" in text.assets
    assert text.assets.splitlines()[-1] == _OVER_NOTE
    assert text.sectors.splitlines()[-1] == _OVER_NOTE
    assert _OVER_NOTE not in text.bonds


def test_a_mix_with_nothing_to_show_is_blank() -> None:
    assert is_blank_mix(_only(assets=_weights(("stock", 0.0))))
    assert is_blank_mix(_only())
    assert not is_blank_mix(_only(ratings=_weights(("aaa", 0.1))))
    assert not is_blank_mix(make_mix())


def test_lines_fit_80_columns() -> None:
    mix = make_mix(
        assets=_weights(("stock", 12.5)),
        sectors=_weights(("s" * 200, 9.0), ("energy", 1.0)),
        ratings=_weights(("r" * 200, 1.0)),
    )

    text = build_mix_text("V" * 40, "N" * 200, mix, _NOW)

    parts = (text.header, text.assets, text.sectors, text.valuation, text.bonds)
    for line in (line for part in parts for line in part.splitlines()):
        assert len(line) <= LINE_WIDTH, line
