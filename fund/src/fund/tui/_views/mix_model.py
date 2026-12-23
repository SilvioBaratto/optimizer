"""The text of the MIX screen: what a fund is made of, in dated sections.

:func:`build_mix_text` spells the newest snapshot of each part of a fund's mix: asset
classes, sectors with a bar, valuation ratios, and the duration, maturity and credit
ratings of its bonds. Each part is snapshotted on its own schedule, so every section is
titled with its own date, age and stale flag, and a section that holds nothing but zeros
and missing figures is left out. Weights are stored fractions shown as percent, one
above 100 percent as stored with a mark and a footnote; ratios are shown as stored;
duration and maturity are in years.

Text that came from the database is folded to one line and passes through
``instrument_text.safe``; Rich markup stays literal and the widget layer draws the lines
with markup off. This module imports only the standard library and the pure instrument
modules, never Textual.
"""

from __future__ import annotations

import dataclasses
import datetime as dt
from typing import TYPE_CHECKING

from fund.tui._views.anr_actions import one_line
from fund.tui._views.instrument_format import UnitKind, format_value
from fund.tui._views.instrument_fresh import Domain, day_start
from fund.tui._views.instrument_text import safe
from fund.tui._views.stored_text import (
    LINE_WIDTH,
    NO_VALUE,
    over_footnote,
    rule,
    share_cells,
    stamp_text,
)

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from portopt_db.etf_views import (
        BondProfile,
        MixView,
        ValuationRatios,
        WeightRow,
        WeightSection,
    )

__all__ = ["MixText", "build_mix_text", "is_blank_mix"]

_CODE = "MIX"
_SYMBOL_CHARS = 16
_LABEL_WIDTH = 24
# Wide enough for a share above 1,000 percent with its mark.
_VALUE_WIDTH = 8
# The characters a whole fund's bar takes.
_BAR_CHARS = 30
_BAR = "█"
_GAP = "  "

_ASSET_NAMES = {
    "stock": "Stock",
    "bond": "Bond",
    "cash": "Cash",
    "preferred": "Preferred",
    "convertible": "Convertible",
    "other": "Other",
}
_SECTOR_NAMES = {
    "basic_materials": "Basic materials",
    "communication_services": "Communication services",
    "consumer_cyclical": "Consumer cyclical",
    "consumer_defensive": "Consumer defensive",
    "energy": "Energy",
    "financial_services": "Financial services",
    "healthcare": "Healthcare",
    "industrials": "Industrials",
    "realestate": "Real estate",
    "technology": "Technology",
    "utilities": "Utilities",
}
# In the order the ratings are listed: best credit first.
_RATING_NAMES = {
    "us_government": "US government",
    "aaa": "AAA",
    "aa": "AA",
    "a": "A",
    "bbb": "BBB",
    "bb": "BB",
    "b": "B",
    "below_b": "Below B",
    "other": "Other",
}


@dataclasses.dataclass(frozen=True)
class MixText:
    """The lines of the MIX screen, one string for each part.

    Attributes:
        header: Code, symbol and name; the name goes on a second line when it does not
            fit the first.
        assets: The asset-class section, or empty when it has nothing to show.
        sectors: The sector section with a bar for each sector, or empty.
        valuation: The valuation ratios of the equity holdings, or empty.
        bonds: Duration and maturity, then the weight of each credit rating, each under
            its own date; empty when neither has anything to show.
    """

    header: str
    assets: str
    sectors: str
    valuation: str
    bonds: str


def build_mix_text(
    symbol: str, name: str | None, mix: MixView, now: dt.datetime
) -> MixText:
    """Lay what a fund is made of out as dated sections of text lines.

    Args:
        symbol: The Yahoo symbol of the fund, as given.
        name: The fund's name, or ``None`` when it has none.
        mix: The fund's mix, each part at its own newest snapshot.
        now: The current time the age of each part is measured against.

    Returns:
        The header and the sections. No line is wider than an 80-column panel; text
        that does not fit is cut with an ellipsis.
    """
    return MixText(
        header=_header(symbol, name),
        assets=_weights("Assets", mix.assets, _ASSET_NAMES, now),
        sectors=_weights("Sectors", mix.sectors, _SECTOR_NAMES, now, bars=True),
        valuation=_valuation(mix.valuation, now),
        bonds=_bonds(mix.bonds, mix.ratings, now),
    )


def is_blank_mix(mix: MixView) -> bool:
    """Say whether no section of a mix would be shown.

    Args:
        mix: The fund's mix.

    Returns:
        ``True`` when every part is absent or holds only zeros and missing figures.
    """
    figures = (
        _section_weights(mix.assets),
        _section_weights(mix.sectors),
        _section_weights(mix.ratings),
        [value for _, value in _ratios(mix.valuation)],
        [value for _, value in _years(mix.bonds)],
    )
    return not any(any(values) for values in figures)


def _header(symbol: str, name: str | None) -> str:
    lead = f"{_CODE} {safe(symbol, _SYMBOL_CHARS)}"
    shown_name = one_line(name, LINE_WIDTH)
    header = f"{lead}{_GAP}{shown_name}"
    return header if len(header) <= LINE_WIDTH else f"{lead}\n{shown_name}"


def _section(title: str, as_of: dt.date, lines: Sequence[str], now: dt.datetime) -> str:
    stamp = stamp_text(day_start(as_of), Domain.WEEKLY, now, label="as of")
    return "\n".join((rule(f"{title} {stamp}", LINE_WIDTH), *lines))


def _section_weights(section: WeightSection | None) -> list[float | None]:
    return [] if section is None else [row.weight for row in section.rows]


def _weights(
    title: str,
    section: WeightSection | None,
    names: Mapping[str, str],
    now: dt.datetime,
    *,
    bars: bool = False,
) -> str:
    if section is None or not any(_section_weights(section)):
        return ""
    weights = _section_weights(section)
    lines = [
        _weight_line(row, cell, names, bars=bars)
        for row, cell in zip(section.rows, share_cells(weights), strict=True)
    ]
    footnote = over_footnote(weights)
    if footnote:
        lines.append(footnote)
    return _section(title, section.as_of, lines, now)


def _weight_line(
    row: WeightRow, cell: str, names: Mapping[str, str], *, bars: bool
) -> str:
    # A key with no name of its own is shown as stored.
    label = names.get(row.label) or one_line(row.label, _LABEL_WIDTH - 1)
    line = _line(label, cell)
    if bars:
        line = f"{line}{_GAP}{_bar(row.weight)}"
    return line.rstrip()


def _line(label: str, value: str) -> str:
    return f"{label:<{_LABEL_WIDTH}}{value:>{_VALUE_WIDTH}}"


def _bar(weight: float | None) -> str:
    # A short position has no bar, and a share above a whole stops at the full width.
    share = min(max(weight or 0.0, 0.0), 1.0)
    return _BAR * round(share * _BAR_CHARS)


def _ratios(
    valuation: ValuationRatios | None,
) -> tuple[tuple[str, float | None], ...]:
    if valuation is None:
        return ()
    return (
        ("Price to earnings", valuation.price_to_earnings),
        ("Price to book", valuation.price_to_book),
        ("Price to sales", valuation.price_to_sales),
        ("Price to cash flow", valuation.price_to_cashflow),
    )


def _valuation(valuation: ValuationRatios | None, now: dt.datetime) -> str:
    ratios = _ratios(valuation)
    if valuation is None or not any(value for _, value in ratios):
        return ""
    lines = [
        _line(label, format_value(value, UnitKind.RATIO)) for label, value in ratios
    ]
    return _section("Valuation", valuation.as_of, lines, now)


def _years(bonds: BondProfile | None) -> tuple[tuple[str, float | None], ...]:
    if bonds is None:
        return ()
    return (("Duration", bonds.duration), ("Maturity", bonds.maturity))


def _year_line(label: str, value: float | None) -> str:
    spelled = format_value(value, UnitKind.RATIO)
    line = _line(label, spelled)
    return line if spelled == NO_VALUE else f"{line} years"


def _profile(bonds: BondProfile | None, now: dt.datetime) -> str:
    years = _years(bonds)
    if bonds is None or not any(value for _, value in years):
        return ""
    lines = [_year_line(label, value) for label, value in years]
    return _section("Bonds", bonds.as_of, lines, now)


def _by_rating(section: WeightSection) -> WeightSection:
    order = list(_RATING_NAMES)
    # A rating without a place in the order goes last; the sort keeps those as read.
    rows = sorted(
        section.rows,
        key=lambda row: (
            order.index(row.label) if row.label in _RATING_NAMES else len(order)
        ),
    )
    return dataclasses.replace(section, rows=tuple(rows))


def _bonds(
    bonds: BondProfile | None, ratings: WeightSection | None, now: dt.datetime
) -> str:
    ordered = None if ratings is None else _by_rating(ratings)
    parts = (
        _profile(bonds, now),
        _weights("Bond ratings", ordered, _RATING_NAMES, now),
    )
    return "\n".join(part for part in parts if part)
