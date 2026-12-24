"""The result types and limits of the cockpit's ETF screens.

The HOLD and MIX screens and the ETF facts of DES read stored fund data without writing
anything. :class:`portopt_db.ports.EtfReader` is the reader the cockpit types against and
it returns the frozen dataclasses defined here. This module imports only the standard
library, so a view can name the types and a test can fake the reader without importing
SQLAlchemy or a repository.

Units follow the stored columns and nothing is converted:

* A holding, asset-class, sector or rating weight and the expense ratio are fractions
  (``0.25`` is 25 %), shown as a percent. A stored weight above ``1`` is not clipped.
* Turnover is a fraction of the fund's assets per year.
* The valuation ratios are ratios as stored (price divided by earnings, and so on).
* Duration and maturity are in years.
* Total assets and net asset value are in the fund's reporting currency, which many
  funds do not have stored.

Each table is snapshotted on its own schedule, so every part carries the date of its own
newest snapshot.
"""

from __future__ import annotations

import datetime as dt
from dataclasses import dataclass

HOLDINGS_LIMIT = 100
MIX_ROW_LIMIT = 20


@dataclass(frozen=True)
class HoldingRow:
    """One constituent of a fund (``etf_holdings``).

    Attributes:
        symbol: The constituent's Yahoo symbol, ``holding_symbol``.
        name: The constituent's name, ``holding_name``.
        weight: The fraction of the fund it makes up.
        known: Whether a listing in the universe carries exactly this Yahoo symbol, so
            a screen can open it.
    """

    symbol: str
    name: str | None
    weight: float | None
    known: bool


@dataclass(frozen=True)
class HoldingsView:
    """The newest stored holdings snapshot of one fund.

    Attributes:
        rows: The constituents, largest weight first (one without a weight last), then
            by symbol, at most ``HOLDINGS_LIMIT``.
        as_of: The snapshot's date.
        updated_at: The newest ``updated_at`` among the rows.
    """

    rows: tuple[HoldingRow, ...]
    as_of: dt.date
    updated_at: dt.datetime | None


@dataclass(frozen=True)
class WeightRow:
    """One slice of an allocation.

    Attributes:
        label: What the slice is: an asset class (``stock``, ``bond``, ``cash``,
            ``preferred``, ``convertible`` or ``other``), or the sector or credit
            rating as stored.
        weight: The fraction of the fund in the slice.
    """

    label: str
    weight: float | None


@dataclass(frozen=True)
class WeightSection:
    """One allocation of a fund at one snapshot.

    Attributes:
        rows: The slices. Asset classes come in the fixed order of
            :attr:`WeightRow.label`; sectors and ratings come largest first (one
            without a weight last), then by label, at most ``MIX_ROW_LIMIT``.
        as_of: The snapshot's date.
    """

    rows: tuple[WeightRow, ...]
    as_of: dt.date


@dataclass(frozen=True)
class ValuationRatios:
    """The valuation of a fund's equity holdings (``etf_equity_holdings``).

    Attributes:
        price_to_earnings: Price divided by earnings.
        price_to_book: Price divided by book value.
        price_to_sales: Price divided by sales.
        price_to_cashflow: Price divided by cash flow.
        as_of: The snapshot's date.
    """

    price_to_earnings: float | None
    price_to_book: float | None
    price_to_sales: float | None
    price_to_cashflow: float | None
    as_of: dt.date


@dataclass(frozen=True)
class BondProfile:
    """The rate sensitivity of a fund's bond holdings (``etf_bond_holdings``).

    Attributes:
        duration: The duration in years.
        maturity: The average maturity in years.
        as_of: The snapshot's date.
    """

    duration: float | None
    maturity: float | None
    as_of: dt.date


@dataclass(frozen=True)
class MixView:
    """What one fund is made of, each part at its own newest snapshot.

    A part is ``None`` when its table holds nothing for the fund.

    Attributes:
        assets: The asset-class allocation (``etf_asset_classes``).
        sectors: The sector allocation (``etf_sector_weights``).
        valuation: The valuation ratios of the equity holdings.
        bonds: The duration and maturity of the bond holdings.
        ratings: The credit-rating allocation (``etf_bond_ratings``).
    """

    assets: WeightSection | None
    sectors: WeightSection | None
    valuation: ValuationRatios | None
    bonds: BondProfile | None
    ratings: WeightSection | None


@dataclass(frozen=True)
class EtfFacts:
    """A fund's fees, size and identity.

    Everything but :attr:`turnover` comes from the fund's ``etf_metadata`` row and is
    ``None`` for a fund without one.

    Attributes:
        fund_family: The company that runs the fund.
        category: Yahoo's category of the fund.
        legal_type: Yahoo's legal form of the fund.
        expense_ratio: The yearly fee as a fraction of assets.
        total_assets: The assets under management, ``aum``, in :attr:`currency`.
        net_asset_value: The net asset value per share, ``nav``, in :attr:`currency`.
        turnover: The fraction of the holdings replaced in a year, from the newest
            ``etf_fund_operations`` snapshot.
        currency: The fund's reporting currency, ``base_currency``.
        description: The fund's prospectus summary.
        as_of: The date of the metadata.
    """

    fund_family: str | None
    category: str | None
    legal_type: str | None
    expense_ratio: float | None
    total_assets: float | None
    net_asset_value: float | None
    turnover: float | None
    currency: str | None
    description: str | None
    as_of: dt.date | None


__all__ = [
    "HOLDINGS_LIMIT",
    "MIX_ROW_LIMIT",
    "BondProfile",
    "EtfFacts",
    "HoldingRow",
    "HoldingsView",
    "MixView",
    "ValuationRatios",
    "WeightRow",
    "WeightSection",
]
