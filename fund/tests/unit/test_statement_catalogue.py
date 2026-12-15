"""The statement catalogue: which line items are known, in which unit and order.

The catalogue is curated from the labels the 300 largest stocks carry
(``_statement_label_sample``), so these tests pin it against that fixed sample and need
no database. A label the catalogue lacks still shows, as an unknown-unit row.
"""

from __future__ import annotations

from collections import Counter
from decimal import Decimal

import pytest
from _statement_label_sample import LABEL_LINES, SAMPLE_STOCKS
from portopt_db.instrument_views import StatementKind, StatementRow

from fund.tui._views.instrument_format import UnitKind
from fund.tui._views.statement_catalogue import (
    CATALOGUE,
    OTHER_SECTION,
    ArrangedRow,
    CatalogueItem,
    arrange,
)

# A reader of a statement expects every line that nine in ten of the biggest
# companies report.
_COMMON_SHARE = 0.9
# Below that line only plain, well-known lines are listed, each carried by enough stocks
# that a reader meets it.
_MIN_STOCKS_BELOW_THE_LINE = 30

# The line items that are not money, by kind; every other catalogued line is money.
_NON_MONEY_UNITS = {
    StatementKind.INCOME: {
        "Tax Rate For Calcs": UnitKind.PERCENT,
        "Basic EPS": UnitKind.PER_SHARE,
        "Diluted EPS": UnitKind.PER_SHARE,
        "Basic Average Shares": UnitKind.COUNT,
        "Diluted Average Shares": UnitKind.COUNT,
    },
    StatementKind.BALANCE: {
        "Ordinary Shares Number": UnitKind.COUNT,
        "Share Issued": UnitKind.COUNT,
        "Treasury Shares Number": UnitKind.COUNT,
        "Preferred Shares Number": UnitKind.COUNT,
    },
    StatementKind.CASH_FLOW: {},
    StatementKind.VALUATION: {
        "Trailing P/E": UnitKind.RATIO,
        "Forward P/E": UnitKind.RATIO,
        "PEG Ratio (5yr expected)": UnitKind.RATIO,
        "Price/Sales": UnitKind.RATIO,
        "Price/Book": UnitKind.RATIO,
        "Enterprise Value/Revenue": UnitKind.RATIO,
        "Enterprise Value/EBITDA": UnitKind.RATIO,
    },
}


def _sampled_counts() -> dict[StatementKind, dict[str, int]]:
    counts: dict[StatementKind, dict[str, int]] = {kind: {} for kind in StatementKind}
    for line in LABEL_LINES.splitlines():
        statement_type, label, stocks = line.split("|")
        counts[StatementKind(statement_type)][label] = int(stocks)
    return counts


SAMPLED = _sampled_counts()


def _row(label: str, value: str) -> StatementRow:
    return StatementRow(label, (Decimal(value),))


def _labels(kind: StatementKind) -> list[str]:
    return [item.label for item in CATALOGUE[kind]]


def test_the_sample_is_the_whole_export() -> None:
    assert sum(len(labels) for labels in SAMPLED.values()) == 313
    assert max(max(labels.values()) for labels in SAMPLED.values()) == SAMPLE_STOCKS


def test_every_statement_kind_has_a_catalogue() -> None:
    assert set(CATALOGUE) == set(StatementKind)
    assert all(CATALOGUE[kind] for kind in StatementKind)


@pytest.mark.parametrize("kind", list(StatementKind))
def test_a_label_is_listed_once_within_its_kind(kind: StatementKind) -> None:
    duplicates = [label for label, n in Counter(_labels(kind)).items() if n > 1]

    assert duplicates == []


@pytest.mark.parametrize("kind", list(StatementKind))
def test_every_catalogued_label_is_in_the_sample_under_the_same_kind(
    kind: StatementKind,
) -> None:
    missing = [label for label in _labels(kind) if label not in SAMPLED[kind]]

    assert missing == []


@pytest.mark.parametrize("kind", list(StatementKind))
def test_every_label_nine_in_ten_stocks_carry_is_catalogued(
    kind: StatementKind,
) -> None:
    common = {
        label
        for label, stocks in SAMPLED[kind].items()
        if stocks >= SAMPLE_STOCKS * _COMMON_SHARE
    }

    assert common
    assert sorted(common - set(_labels(kind))) == []


@pytest.mark.parametrize("kind", list(StatementKind))
def test_a_label_below_the_common_line_is_carried_by_enough_stocks(
    kind: StatementKind,
) -> None:
    thin = [
        label
        for label in _labels(kind)
        if SAMPLED[kind][label] < _MIN_STOCKS_BELOW_THE_LINE
    ]

    assert thin == []


@pytest.mark.parametrize("kind", list(StatementKind))
def test_only_the_lines_that_are_not_money_have_another_unit(
    kind: StatementKind,
) -> None:
    other_units = {
        item.label: item.unit for item in CATALOGUE[kind] if item.unit != UnitKind.MONEY
    }

    assert other_units == _NON_MONEY_UNITS[kind]


def test_a_tax_rate_is_a_percent_and_never_money() -> None:
    item = next(i for i in CATALOGUE[StatementKind.INCOME] if "Tax Rate" in i.label)

    assert item.label == "Tax Rate For Calcs"
    assert item.unit is UnitKind.PERCENT


def test_market_cap_and_enterprise_value_are_money() -> None:
    units = {item.label: item.unit for item in CATALOGUE[StatementKind.VALUATION]}

    assert units["Market Cap"] is UnitKind.MONEY
    assert units["Enterprise Value"] is UnitKind.MONEY


@pytest.mark.parametrize("kind", list(StatementKind))
def test_every_item_has_a_section_and_a_section_is_never_split(
    kind: StatementKind,
) -> None:
    sections = [item.section for item in CATALOGUE[kind]]
    runs = [
        section
        for position, section in enumerate(sections)
        if position == 0 or sections[position - 1] != section
    ]

    assert all(section.strip() for section in sections)
    assert OTHER_SECTION not in sections
    assert len(runs) == len(set(runs))


def _in_order(kind: StatementKind, *labels: str) -> bool:
    positions = [_labels(kind).index(label) for label in labels]
    return positions == sorted(positions) and len(set(positions)) == len(positions)


def test_an_income_statement_reads_from_revenue_down_to_the_share_count() -> None:
    assert _in_order(
        StatementKind.INCOME,
        "Total Revenue",
        "Cost Of Revenue",
        "Gross Profit",
        "Operating Expense",
        "Operating Income",
        "Interest Expense",
        "Pretax Income",
        "Tax Provision",
        "Net Income",
        "Diluted EPS",
        "Diluted Average Shares",
    )


def test_a_balance_sheet_reads_assets_then_liabilities_then_equity() -> None:
    assert _in_order(
        StatementKind.BALANCE,
        "Cash And Cash Equivalents",
        "Total Assets",
        "Total Debt",
        "Total Liabilities Net Minority Interest",
        "Retained Earnings",
        "Stockholders Equity",
        "Total Equity Gross Minority Interest",
        "Share Issued",
    )


def test_a_cash_flow_reads_operating_investing_financing_then_free_cash_flow() -> None:
    assert _in_order(
        StatementKind.CASH_FLOW,
        "Operating Cash Flow",
        "Investing Cash Flow",
        "Financing Cash Flow",
        "Free Cash Flow",
        "End Cash Position",
    )


def test_the_valuation_panel_reads_size_then_multiples() -> None:
    assert _in_order(
        StatementKind.VALUATION,
        "Market Cap",
        "Enterprise Value",
        "Trailing P/E",
        "Enterprise Value/EBITDA",
    )


def test_arrange_keeps_catalogued_rows_in_catalogue_order() -> None:
    asked = [
        _row("Net Income", "1"),
        _row("Total Revenue", "2"),
        _row("Gross Profit", "3"),
    ]

    arranged = arrange(StatementKind.INCOME, asked)

    assert [a.row.line_item for a in arranged] == [
        "Total Revenue",
        "Gross Profit",
        "Net Income",
    ]
    assert all(a.known for a in arranged)


def test_arrange_gives_each_row_its_unit_and_section() -> None:
    arranged = arrange(
        StatementKind.INCOME,
        [_row("Tax Rate For Calcs", "0.150"), _row("Diluted EPS", "6.42")],
    )

    by_label = {a.row.line_item: a for a in arranged}
    assert by_label["Tax Rate For Calcs"].unit is UnitKind.PERCENT
    assert by_label["Tax Rate For Calcs"].unit is not UnitKind.MONEY
    assert by_label["Diluted EPS"].unit is UnitKind.PER_SHARE
    assert by_label["Diluted EPS"].section == "Per share"
    assert by_label["Tax Rate For Calcs"].section == "Tax"


def test_an_unlisted_label_comes_last_unknown_and_sorted_by_label() -> None:
    asked = [
        _row("Zebra Item", "1"),
        _row("Net Income", "2"),
        _row("Alpha Item", "3"),
        _row("Total Revenue", "4"),
    ]

    arranged = arrange(StatementKind.INCOME, asked)

    assert [a.row.line_item for a in arranged] == [
        "Total Revenue",
        "Net Income",
        "Alpha Item",
        "Zebra Item",
    ]
    assert [a.known for a in arranged] == [True, True, False, False]
    assert [a.unit for a in arranged[2:]] == [UnitKind.UNKNOWN, UnitKind.UNKNOWN]
    assert [a.section for a in arranged[2:]] == [OTHER_SECTION, OTHER_SECTION]


def test_a_label_of_another_statement_is_unknown_here() -> None:
    arranged = arrange(StatementKind.BALANCE, [_row("Total Revenue", "1")])

    assert [(a.known, a.unit) for a in arranged] == [(False, UnitKind.UNKNOWN)]


def test_arrange_of_no_rows_is_empty() -> None:
    assert arrange(StatementKind.CASH_FLOW, []) == []
    assert arrange(StatementKind.CASH_FLOW, ()) == []


def test_arrange_is_total_stable_and_keeps_the_rows_themselves() -> None:
    first, second = _row("Unlisted", "1"), _row("Unlisted", "2")
    revenue = _row("Total Revenue", "3")
    asked = [first, revenue, second]

    arranged = arrange(StatementKind.INCOME, asked)

    assert len(arranged) == len(asked)
    assert [a.row for a in arranged] == [revenue, first, second]
    assert arranged[0].row is revenue
    assert arranged[1].row is first and arranged[2].row is second


def test_arrange_does_not_change_its_input() -> None:
    asked = [_row("Net Income", "1"), _row("Total Revenue", "2")]
    before = list(asked)

    arrange(StatementKind.INCOME, asked)

    assert asked == before


def test_the_types_are_frozen_and_hashable() -> None:
    item = CatalogueItem("Total Revenue", UnitKind.MONEY, "Revenue")
    arranged = ArrangedRow(_row("X", "1"), UnitKind.UNKNOWN, False, OTHER_SECTION)

    assert hash(item) == hash(CatalogueItem("Total Revenue", UnitKind.MONEY, "Revenue"))
    assert hash(arranged) == hash(
        ArrangedRow(_row("X", "1"), UnitKind.UNKNOWN, False, OTHER_SECTION)
    )
