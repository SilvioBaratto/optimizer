"""The line items the statement screen knows: their unit, section and reading order.

The stored line items are yfinance's labels, and a statement table stamps one currency
on every row although a per-share figure, a share count, a ratio or a tax rate is not
money. This catalogue says what each well-known label measures, so the screen can spell
it, and in which order a reader of that statement expects it.

It was curated from the labels the 300 largest stocks carry: every label that at least
nine in ten of them report is listed, together with the plain, well-known lines most of
them report (two thirds or more of the sample, as the interest, tax and per-share lines)
and a few that a reader looks for although fewer carry them (research and development,
selling and marketing, stock-based compensation, preferred stock, discontinued
operations). A label that is not listed still shows: :func:`arrange` puts it after the
listed ones as an unknown-unit row, never guessed.

Labels are spelled exactly as Yahoo spells them, typos included (``Investmentin``).

This imports only the standard library and ``portopt_db.instrument_views`` (also
standard library only).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from portopt_db.instrument_views import StatementKind, StatementRow

from fund.tui._views.instrument_format import UnitKind

__all__ = ["CATALOGUE", "OTHER_SECTION", "ArrangedRow", "CatalogueItem", "arrange"]

# The heading the screen puts over the rows the catalogue does not list.
OTHER_SECTION = "Other"


@dataclass(frozen=True)
class CatalogueItem:
    """One well-known line item.

    Attributes:
        label: The line item exactly as the table stores it.
        unit: What the line measures, which decides how its values are spelled.
        section: The heading it is shown under; the items of one section are
            consecutive in the catalogue.
    """

    label: str
    unit: UnitKind
    section: str


@dataclass(frozen=True)
class ArrangedRow:
    """One stored row placed in reading order, with the unit it is spelled in.

    Attributes:
        row: The stored row, as it was given.
        unit: The catalogued unit, or ``UnitKind.UNKNOWN`` for a label not listed.
        known: Whether the label is in the catalogue for the statement.
        section: The catalogued section, or :data:`OTHER_SECTION` for an unknown label.
    """

    row: StatementRow
    unit: UnitKind
    known: bool
    section: str


def _items(unit: UnitKind, section: str, *labels: str) -> tuple[CatalogueItem, ...]:
    return tuple(CatalogueItem(label, unit, section) for label in labels)


def _money(section: str, *labels: str) -> tuple[CatalogueItem, ...]:
    return _items(UnitKind.MONEY, section, *labels)


# Revenue down to net income, then per-share lines and share counts, as an income
# statement is read.
_INCOME = (
    *_money("Revenue", "Total Revenue", "Operating Revenue"),
    *_money("Costs", "Cost Of Revenue", "Reconciled Cost Of Revenue"),
    *_money("Profit", "Gross Profit"),
    *_money(
        "Operating expenses",
        "Selling General And Administration",
        "General And Administrative Expense",
        "Selling And Marketing Expense",
        "Research And Development",
        "Other Operating Expenses",
        "Operating Expense",
        "Total Expenses",
    ),
    *_money(
        "Operating income",
        "Operating Income",
        "Total Operating Income As Reported",
        "EBIT",
        "EBITDA",
        "Normalized EBITDA",
        "Reconciled Depreciation",
    ),
    *_money(
        "Interest",
        "Interest Income",
        "Interest Expense",
        "Net Interest Income",
        "Interest Income Non Operating",
        "Interest Expense Non Operating",
        "Net Non Operating Interest Income Expense",
        "Other Non Operating Income Expenses",
    ),
    *_money(
        "Unusual items",
        "Special Income Charges",
        "Other Special Charges",
        "Write Off",
        "Total Unusual Items",
        "Total Unusual Items Excluding Goodwill",
    ),
    *_money("Pre-tax income", "Pretax Income"),
    *_money("Tax", "Tax Provision"),
    # Stored as a fraction: 0.150 is 15.0%.
    *_items(UnitKind.PERCENT, "Tax", "Tax Rate For Calcs"),
    *_money("Tax", "Tax Effect Of Unusual Items"),
    *_money(
        "Net income",
        "Net Income Including Noncontrolling Interests",
        "Minority Interests",
        "Net Income Continuous Operations",
        "Net Income From Continuing Operation Net Minority Interest",
        "Net Income Discontinuous Operations",
        "Net Income From Continuing And Discontinued Operation",
        "Net Income",
        "Net Income Common Stockholders",
        "Normalized Income",
    ),
    *_items(UnitKind.PER_SHARE, "Per share", "Basic EPS", "Diluted EPS"),
    *_items(UnitKind.COUNT, "Shares", "Basic Average Shares", "Diluted Average Shares"),
)

# Assets, liabilities and equity, then the derived capital measures and share counts.
_BALANCE = (
    *_money(
        "Assets",
        "Cash And Cash Equivalents",
        "Other Short Term Investments",
        "Cash Cash Equivalents And Short Term Investments",
        "Available For Sale Securities",
        "Gross Accounts Receivable",
        "Other Receivables",
        "Accounts Receivable",
        "Inventory",
        "Other Current Assets",
        "Current Assets",
        "Land And Improvements",
        "Buildings And Improvements",
        "Machinery Furniture Equipment",
        "Construction In Progress",
        "Properties",
        "Other Properties",
        "Gross PPE",
        "Accumulated Depreciation",
        "Net PPE",
        "Goodwill",
        "Other Intangible Assets",
        "Goodwill And Other Intangible Assets",
        "Long Term Equity Investment",
        "Investmentin Financial Assets",
        "Non Current Deferred Taxes Assets",
        "Other Non Current Assets",
        "Total Non Current Assets",
        "Total Assets",
    ),
    *_money(
        "Liabilities",
        "Accounts Payable",
        "Total Tax Payable",
        "Other Payable",
        "Payables",
        "Current Provisions",
        "Current Debt",
        "Current Capital Lease Obligation",
        "Current Debt And Capital Lease Obligation",
        "Other Current Liabilities",
        "Current Liabilities",
        "Long Term Debt",
        "Long Term Capital Lease Obligation",
        "Capital Lease Obligations",
        "Long Term Debt And Capital Lease Obligation",
        "Long Term Provisions",
        "Non Current Pension And Other Postretirement Benefit Plans",
        "Non Current Deferred Taxes Liabilities",
        "Other Non Current Liabilities",
        "Total Non Current Liabilities Net Minority Interest",
        "Total Debt",
        "Net Debt",
        "Total Liabilities Net Minority Interest",
    ),
    *_money(
        "Equity",
        "Common Stock",
        "Preferred Stock",
        "Capital Stock",
        "Additional Paid In Capital",
        "Retained Earnings",
        "Treasury Stock",
        "Other Equity Interest",
        "Stockholders Equity",
        "Minority Interest",
        "Total Equity Gross Minority Interest",
    ),
    *_money(
        "Capital",
        "Total Capitalization",
        "Common Stock Equity",
        "Invested Capital",
        "Working Capital",
        "Net Tangible Assets",
        "Tangible Book Value",
    ),
    *_items(
        UnitKind.COUNT,
        "Shares",
        "Share Issued",
        "Ordinary Shares Number",
        "Treasury Shares Number",
        "Preferred Shares Number",
    ),
)

# Operating, investing and financing cash flow, then free cash flow and the cash
# position, as a cash-flow statement is read.
_CASH_FLOW = (
    *_money(
        "Operating",
        "Net Income From Continuing Operations",
        "Depreciation And Amortization",
        "Depreciation",
        "Deferred Tax",
        "Stock Based Compensation",
        "Gain Loss On Sale Of PPE",
        "Gain Loss On Investment Securities",
        "Net Foreign Currency Exchange Gain Loss",
        "Other Non Cash Items",
        "Change In Receivables",
        "Change In Inventory",
        "Change In Payable",
        "Change In Other Current Assets",
        "Change In Other Current Liabilities",
        "Change In Working Capital",
        "Taxes Refund Paid",
        "Interest Paid Cfo",
        "Interest Received Cfo",
        "Operating Cash Flow",
    ),
    *_money(
        "Investing",
        "Capital Expenditure",
        "Purchase Of PPE",
        "Sale Of PPE",
        "Net PPE Purchase And Sale",
        "Purchase Of Business",
        "Sale Of Business",
        "Net Business Purchase And Sale",
        "Purchase Of Intangibles",
        "Net Intangibles Purchase And Sale",
        "Purchase Of Investment",
        "Sale Of Investment",
        "Net Investment Purchase And Sale",
        "Net Other Investing Changes",
        "Investing Cash Flow",
    ),
    *_money(
        "Financing",
        "Issuance Of Debt",
        "Repayment Of Debt",
        "Net Issuance Payments Of Debt",
        "Long Term Debt Issuance",
        "Long Term Debt Payments",
        "Net Long Term Debt Issuance",
        "Net Short Term Debt Issuance",
        "Common Stock Payments",
        "Repurchase Of Capital Stock",
        "Net Common Stock Issuance",
        "Cash Dividends Paid",
        "Net Other Financing Charges",
        "Financing Cash Flow",
    ),
    *_money("Free cash flow", "Free Cash Flow"),
    *_money(
        "Cash position",
        "Beginning Cash Position",
        "Changes In Cash",
        "Effect Of Exchange Rate Changes",
        "Other Cash Adjustment Outside Changein Cash",
        "End Cash Position",
    ),
)

# The weekly valuation panel: size first, then the multiples.
_VALUATION = (
    *_money("Size", "Market Cap", "Enterprise Value"),
    *_items(
        UnitKind.RATIO,
        "Multiples",
        "Trailing P/E",
        "Forward P/E",
        "PEG Ratio (5yr expected)",
        "Price/Sales",
        "Price/Book",
        "Enterprise Value/Revenue",
        "Enterprise Value/EBITDA",
    ),
)

CATALOGUE: dict[StatementKind, tuple[CatalogueItem, ...]] = {
    StatementKind.INCOME: _INCOME,
    StatementKind.BALANCE: _BALANCE,
    StatementKind.CASH_FLOW: _CASH_FLOW,
    StatementKind.VALUATION: _VALUATION,
}

_POSITIONS: dict[StatementKind, dict[str, int]] = {
    kind: {item.label: position for position, item in enumerate(items)}
    for kind, items in CATALOGUE.items()
}


def arrange(kind: StatementKind, rows: Sequence[StatementRow]) -> list[ArrangedRow]:
    """Put stored rows in reading order and attach the unit of each.

    Args:
        kind: The statement the rows belong to; a label is only known under the kind
            that lists it.
        rows: The stored rows, in any order.

    Returns:
        Every row once: the listed ones first in catalogue order, then the others
        sorted by label with ``known=False`` and ``UnitKind.UNKNOWN``. Rows with the
        same label keep their given order, and an empty input gives an empty list.
    """
    positions = _POSITIONS[kind]
    catalogue_items = CATALOGUE[kind]
    listed = sorted(
        (row for row in rows if row.line_item in positions),
        key=lambda row: positions[row.line_item],
    )
    unlisted = sorted(
        (row for row in rows if row.line_item not in positions),
        key=lambda row: row.line_item,
    )
    arranged = [
        _known(row, catalogue_items[positions[row.line_item]]) for row in listed
    ]
    arranged.extend(
        ArrangedRow(row, UnitKind.UNKNOWN, False, OTHER_SECTION) for row in unlisted
    )
    return arranged


def _known(row: StatementRow, item: CatalogueItem) -> ArrangedRow:
    return ArrangedRow(row, item.unit, True, item.section)
