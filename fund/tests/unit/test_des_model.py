"""The text of the DES screen, built from a stored profile without a terminal.

``build_des_text`` turns a ``ProfileView`` into the header line and the four blocks of
the description screen. It is pure, so what each figure is spelled as, what a missing
field prints, what the stale flag says and that no line outgrows the 80-column terminal
are all decided here; the view test only checks that the lines reach the screen.
"""

from __future__ import annotations

import dataclasses
import datetime as dt
from decimal import Decimal

import pytest
from _etf_fakes import make_facts
from _instrument_fakes import make_profile
from portopt_db.etf_views import EtfFacts

from fund.tui._views.des_model import (
    CELL_WIDTH,
    GUTTER,
    LABEL_WIDTH,
    LINE_WIDTH,
    SUMMARY_CHARS,
    DesText,
    build_des_text,
)

_UTC = dt.timezone.utc
# Four hours after the stamp of ``make_profile``.
_NOW = dt.datetime(2026, 12, 12, 11, 0, tzinfo=_UTC)
_FIVE_DAYS_LATER = dt.datetime(2026, 12, 17, 7, 0, tzinfo=_UTC)
_NO_FIELD = {
    field.name: None
    for field in dataclasses.fields(make_profile())
    if field.name not in {"name", "symbol"}
}


def _text(symbol: str = "AAPL", name: str | None = "Apple Inc.", **overrides):
    return build_des_text(symbol, name, make_profile(**overrides), _NOW)


def _single(block: str) -> dict[str, str]:
    """The label and value of each row of a one-column block, title row dropped."""
    rows = block.splitlines()[1:]
    return {row[:LABEL_WIDTH].strip(): row[LABEL_WIDTH:].strip() for row in rows}


def _grid(block: str) -> dict[str, str]:
    """The label and value of every cell of a two-column block, title row dropped."""
    cells: dict[str, str] = {}
    for row in block.splitlines()[1:]:
        for cell in (row[:CELL_WIDTH], row[CELL_WIDTH + GUTTER :]):
            if cell.strip():
                cells[cell[:LABEL_WIDTH].strip()] = cell[LABEL_WIDTH:].strip()
    return cells


def _every_line(text: DesText) -> list[str]:
    return [
        line
        for part in (
            text.header,
            text.identity,
            text.etf,
            text.quote,
            text.ownership,
            text.summary,
        )
        for line in part.splitlines()
    ]


def _etf(facts: EtfFacts | None, **overrides) -> DesText:
    profile = make_profile(instrument_type="ETF", **overrides)
    return build_des_text("VWCE.DE", "Vanguard FTSE All-World", profile, _NOW, facts)


# --- the header ------------------------------------------------------------------


def test_the_header_names_symbol_name_exchange_currency_and_stamp() -> None:
    assert _text().header == (
        "DES AAPL  Apple Inc.  NMS  USD  updated 2026-12-12  age 4 h"
    )


def test_a_fresh_profile_shows_its_age_without_the_stale_flag() -> None:
    header = _text().header

    assert "age 4 h" in header
    assert "stale" not in header


def test_a_profile_older_than_four_days_is_stale_and_shows_its_age() -> None:
    text = build_des_text("AAPL", "Apple Inc.", make_profile(), _FIVE_DAYS_LATER)

    assert "stale" in text.header
    assert "5.0 d" in text.header


def test_a_profile_without_a_stamp_is_stale_with_an_unknown_age() -> None:
    header = _text(updated_at=None).header

    assert "updated -" in header
    assert "stale" in header
    assert "age unknown" in header


def test_a_pence_quote_is_named_pence_in_the_header_too() -> None:
    assert "  pence  " in _text(currency="GBp").header


def test_a_missing_name_and_exchange_print_dashes() -> None:
    header = _text(name=None, exchange=None).header

    assert header.startswith("DES AAPL  -  -  USD  updated 2026-12-12")


def test_a_currency_that_is_not_stored_is_said_in_the_header_and_the_quote_title() -> (
    None
):
    text = _text(currency=None)

    assert text.header == (
        "DES AAPL  Apple Inc.  NMS  currency not stored  updated 2026-12-12  age 4 h"
    )
    assert text.quote.splitlines()[0].startswith(
        "─ Quote and valuation (currency not stored) ─"
    )
    assert "USD" not in text.quote
    assert _grid(text.quote)["Price"] == "198.50"


def test_a_currency_that_is_stored_leaves_the_quote_title_plain() -> None:
    assert _text().quote.splitlines()[0].startswith("─ Quote and valuation ─")
    assert "currency" not in _text().quote.splitlines()[0]


def test_a_name_that_does_not_fit_the_first_line_goes_on_a_second_line() -> None:
    name = "Taiwan Semiconductor Manufacturing Company Limited"

    first, second = _text(symbol="LONGNAME.MI", name=name).header.splitlines()

    assert first == "DES LONGNAME.MI  NMS  USD  updated 2026-12-12  age 4 h"
    assert second == name


def test_the_stale_flag_and_the_age_stay_on_the_first_line_beside_a_long_name() -> None:
    name = "Taiwan Semiconductor Manufacturing Company Limited"

    text = build_des_text("TSM", name, make_profile(), _FIVE_DAYS_LATER)

    first = text.header.splitlines()[0]
    assert "stale, age 5.0 d" in first
    assert "…" not in first
    assert max(len(line) for line in text.header.splitlines()) <= LINE_WIDTH


def test_a_name_that_fits_stays_on_the_first_line() -> None:
    # The rest of the line is 47 columns and the separator 2, so 27 fill the 76.
    fitting = _text(name="N" * 27).header
    overflowing = _text(name="N" * 28).header

    assert len(fitting.splitlines()) == 1
    assert len(fitting) == LINE_WIDTH
    assert fitting.startswith("DES AAPL  " + "N" * 27 + "  NMS  USD  updated")
    assert len(overflowing.splitlines()) == 2


def test_a_name_longer_than_the_line_is_cut_on_its_own_line() -> None:
    header = _text(name="N" * 500).header

    second = header.splitlines()[1]
    assert len(second) == LINE_WIDTH
    assert second.endswith("…")


def test_a_first_line_that_overflows_breaks_between_its_parts_not_inside_one() -> None:
    text = build_des_text(
        "LONGNAME.MI",
        "Some Company",
        make_profile(currency=None, exchange="NASDAQ"),
        _FIVE_DAYS_LATER,
    )

    lines = text.header.splitlines()
    assert max(len(line) for line in lines) <= LINE_WIDTH
    assert "…" not in text.header
    assert "stale, age 5.0 d" in lines[-2] + lines[-1]
    assert lines[0].startswith("DES LONGNAME.MI")


# --- the identity block ----------------------------------------------------------


def test_the_identity_block_lists_the_stored_fields() -> None:
    assert _single(_text().identity) == {
        "Sector": "Technology",
        "Industry": "Consumer Electronics",
        "Country": "United States",
        "ISIN": "US0378331005",
        "Employees": "150,000",
        "Website": "https://www.apple.com",
        "Last FY ended": "2026-09-27",
    }


def test_an_isin_that_is_not_stored_says_so() -> None:
    assert _single(_text(isin=None).identity)["ISIN"] == "not stored"


def test_a_last_fiscal_year_that_is_not_stored_prints_a_dash() -> None:
    assert _single(_text(last_fiscal_year_end=None).identity)["Last FY ended"] == "-"


# --- the quote and valuation block -----------------------------------------------


def test_the_quote_block_spells_each_figure_in_its_unit() -> None:
    assert _grid(_text().quote) == {
        "Price": "198.50 USD",
        "52-week low": "120.25 USD",
        "52-week high": "210.75 USD",
        "Dividend yield": "0.3%",
        "Ex-dividend": "2026-11-07",
        "Gross margin": "45.0%",
        "Operating margin": "30.0%",
        "Profit margin": "25.0%",
        "Market cap": "3.0T USD",
        "Enterprise value": "3.1T USD",
        "Shares": "15.0B (2026-12-11)",
        "Shares year ago": "15.5B",
        "Trailing P/E": "31.50",
        "Forward P/E": "28.25",
        "Price to book": "45.50",
        "Beta": "1.25",
    }


def test_a_pence_listing_has_pence_on_the_price_and_pounds_on_the_market_cap() -> None:
    cells = _grid(
        _text(
            currency="GBp",
            price=Decimal("1850"),
            week52_low=Decimal("1500"),
            week52_high=Decimal("2100"),
            market_cap=Decimal("45000000000"),
            enterprise_value=Decimal("52000000000"),
        ).quote
    )

    assert cells["Price"] == "1850.00 pence"
    assert cells["52-week low"] == "1500.00 pence"
    assert cells["52-week high"] == "2100.00 pence"
    assert cells["Market cap"] == "45.0B GBP"
    assert cells["Enterprise value"] == "52.0B GBP"


def test_a_figure_that_is_not_money_never_carries_a_currency_or_a_scale() -> None:
    cells = _grid(_text().quote)

    for label in ("Trailing P/E", "Forward P/E", "Price to book", "Beta"):
        assert not any(letter in cells[label] for letter in "KMBT")
        assert "USD" not in cells[label]
    assert "USD" not in cells["Shares"]
    assert "USD" not in cells["Gross margin"]


def test_a_share_count_without_a_date_has_no_parenthesis() -> None:
    cells = _grid(_text(shares_date=None).quote)

    assert cells["Shares"] == "15.0B"


def test_a_missing_quote_field_prints_a_dash() -> None:
    cells = _grid(_text(price=None, market_cap=None, shares=None, beta=None).quote)

    assert cells["Price"] == "-"
    assert cells["Market cap"] == "-"
    assert cells["Shares"] == "-"
    assert cells["Beta"] == "-"


def test_a_market_cap_of_ten_to_the_fourteenth_is_a_number() -> None:
    cells = _grid(_text(market_cap=Decimal("1e14"), enterprise_value=None).quote)

    assert cells["Market cap"] == "100.0T USD"


# --- the ownership and risk block ------------------------------------------------


def test_the_ownership_block_spells_fractions_as_percent_and_scores_out_of_ten() -> (
    None
):
    assert _grid(_text().ownership) == {
        "Insiders": "0.1%",
        "Institutions": "62.0%",
        "Short shares": "100.0M",
        "Days to cover": "2.50",
        "Overall risk": "5/10",
        "Audit risk": "6/10",
        "Board risk": "1/10",
        "Pay risk": "10/10",
        "Rights risk": "1/10",
    }


def test_institutions_above_one_are_shown_as_reported() -> None:
    cells = _grid(_text(institution_percent=Decimal("1.04")).ownership)

    assert cells["Institutions"] == "104.0%"


def test_a_missing_ownership_field_prints_a_dash() -> None:
    cells = _grid(_text(**_NO_FIELD).ownership)

    assert set(cells.values()) == {"-"}


# --- what a profile without data looks like --------------------------------------


@pytest.mark.parametrize("name", [None, "Some Fund"])
def test_a_profile_with_nothing_but_a_name_renders_every_field_as_a_dash(
    name: str | None,
) -> None:
    text = _text(name=name, **_NO_FIELD)

    shown = _every_line(text)
    assert not any("None" in line or "nan" in line.lower() for line in shown)
    assert _single(text.identity)["Sector"] == "-"
    assert _single(text.identity)["ISIN"] == "not stored"
    assert _single(text.identity)["Employees"] == "-"
    assert text.summary.splitlines()[-1] == "-"


def test_an_etf_profile_renders_like_a_stock_with_dashes_and_no_statement_wording() -> (
    None
):
    text = _text(
        symbol="SPY",
        name="SPDR S&P 500 ETF",
        instrument_type="ETF",
        sector=None,
        industry=None,
        country=None,
        employees=None,
        price=None,
        beta=None,
        trailing_pe=None,
        last_fiscal_year_end=None,
        overall_risk=None,
        audit_risk=None,
        board_risk=None,
        compensation_risk=None,
        shareholder_rights_risk=None,
    )

    assert _single(text.identity)["Sector"] == "-"
    assert _grid(text.quote)["Price"] == "-"
    assert _grid(text.ownership)["Overall risk"] == "-"
    assert "statement" not in "\n".join(_every_line(text)).lower()


# --- the ETF facts block ---------------------------------------------------------


def test_an_etf_shows_fee_and_size() -> None:
    text = _etf(make_facts(turnover=7.5))

    assert text.etf.splitlines()[0].startswith("─ ETF facts ")
    assert len(text.etf.splitlines()[0]) == LINE_WIDTH
    assert "0.22%" in text.etf
    assert "750%" in text.etf
    assert _single(text.etf) == {
        "Family": "Vanguard",
        "Category": "Global Large-Cap Blend",
        "Legal type": "Exchange Traded Fund",
        "Expense ratio": "0.22% a year",
        "Assets": "15.0B USD",
        "NAV": "110.25 USD",
        "Turnover": "750%",
        "As of": "2026-12-11  age 1.5 d",
    }


def test_a_share_has_no_etf_block() -> None:
    assert _text().etf == ""


def test_a_missing_currency_says_so() -> None:
    rows = _single(_etf(make_facts(currency=None)).etf)

    assert rows["Assets"] == "15.0B  currency not stored"
    assert rows["NAV"] == "110.25  currency not stored"


def test_a_fact_that_is_not_stored_is_a_dash_and_carries_no_note() -> None:
    nothing = {field.name: None for field in dataclasses.fields(EtfFacts)}

    rows = _single(_etf(make_facts(**nothing)).etf)

    assert set(rows.values()) == {"-"}


def test_etf_facts_older_than_ten_days_are_stale() -> None:
    rows = _single(_etf(make_facts(as_of=dt.date(2026, 12, 1))).etf)

    assert rows["As of"] == "2026-12-01  stale, age 11.5 d"


def test_an_etf_with_no_stored_facts_says_so() -> None:
    lines = _etf(None).etf.splitlines()

    assert lines[0].startswith("─ ETF facts ")
    assert lines[1:] == ["VWCE.DE: no ETF facts stored"]


def test_description_is_used_only_without_a_summary() -> None:
    facts = make_facts(description="Tracks an index.")

    with_summary = _etf(facts, summary="Own words.")
    without_summary = _etf(facts, summary=None)
    with_blank_summary = _etf(facts, summary="  ")

    assert with_summary.summary.splitlines()[1:] == ["Own words."]
    assert without_summary.summary.splitlines()[1:] == ["Tracks an index."]
    assert with_blank_summary.summary.splitlines()[1:] == ["Tracks an index."]


def test_hostile_and_oversized_facts_are_cleaned_and_fit_the_line() -> None:
    facts = make_facts(
        fund_family="[red]x[/]\x1b[31m" + "F" * 300,
        category="C" * 300,
        legal_type="L" * 300,
        currency="Z" * 100,
        total_assets=1e300,
        net_asset_value=1e300,
        turnover=1e300,
        expense_ratio=1e300,
        description="word " * 3000,
    )

    text = _etf(facts, summary=None)

    assert _single(text.etf)["Family"].startswith("[red]x[/]")
    assert "\x1b" not in "\n".join(_every_line(text))
    assert max(len(line) for line in _every_line(text)) <= LINE_WIDTH


@pytest.mark.parametrize(
    ("field", "label"),
    [
        ("fund_family", "Family"),
        ("category", "Category"),
        ("legal_type", "Legal type"),
    ],
)
def test_a_line_break_in_a_stored_fund_text_does_not_break_its_row(
    field: str, label: str
) -> None:
    text = _etf(make_facts(**{field: "a\nb\tc\r\n  d"}))

    assert _single(text.etf)[label] == "a b c d"
    assert len(text.etf.splitlines()) == len(_etf(make_facts()).etf.splitlines())


# --- text that came from the database --------------------------------------------


def test_database_text_loses_its_terminal_escapes() -> None:
    text = build_des_text(
        "AAPL",
        "Ap\x1b[31mple",
        make_profile(
            exchange="N\x9bMS",
            sector="Tech\x07nology",
            industry="Elec\x1b]0;x\x07tronics",
            website="https://a.example/\x1b[2J",
            summary="Makes\x1b[2J phones.",
        ),
        _NOW,
    )

    assert not any("\x1b" in line or "\x9b" in line for line in _every_line(text))
    assert "Technology" in text.identity


def test_markup_in_database_text_comes_back_as_literal_characters() -> None:
    text = _text(name="[red]Apple[/]", summary="Sells [bold]phones[/bold].")

    assert "[red]Apple[/]" in text.header
    assert "[bold]phones[/bold]" in text.summary


# --- width -----------------------------------------------------------------------


def test_the_layout_constants_make_two_cells_fill_a_line() -> None:
    assert 2 * CELL_WIDTH + GUTTER == LINE_WIDTH
    assert LINE_WIDTH <= 80


def test_no_line_exceeds_the_line_width_at_the_worst_lengths() -> None:
    text = build_des_text(
        "S" * 200,
        "N" * 500,
        make_profile(
            exchange="E" * 100,
            currency="C" * 100,
            country="C" * 300,
            sector="S" * 300,
            industry="I" * 300,
            website="https://" + "w" * 500,
            isin="X" * 200,
            summary=("word " * 3000) + ("u" * 400),
            price=Decimal("12345678901234.56"),
            week52_low=Decimal("12345678901234.56"),
            week52_high=Decimal("12345678901234.56"),
            market_cap=Decimal("1e14"),
            enterprise_value=Decimal("-1e14"),
            shares=10**13,
            short_shares=10**13,
            institution_percent=Decimal("123456"),
        ),
        _NOW,
    )

    assert max(len(line) for line in _every_line(text)) <= LINE_WIDTH


def test_a_summary_is_wrapped_and_cut_to_a_bounded_length() -> None:
    text = _text(summary="word " * 20_000)

    assert text.summary.splitlines()[0].startswith("─ Business summary ")
    body = "".join(text.summary.splitlines()[1:])
    assert len(body.replace(" ", "")) <= SUMMARY_CHARS
    assert max(len(line) for line in text.summary.splitlines()) <= LINE_WIDTH


def test_a_summary_keeps_its_paragraphs() -> None:
    text = _text(summary="First paragraph.\n\nSecond paragraph.")

    assert text.summary.splitlines()[1:] == [
        "First paragraph.",
        "",
        "Second paragraph.",
    ]


def test_each_block_opens_with_a_rule_that_names_it() -> None:
    text = _text()

    assert text.identity.splitlines()[0].startswith("─ Identity ")
    assert text.quote.splitlines()[0].startswith("─ Quote and valuation ")
    assert text.ownership.splitlines()[0].startswith("─ Ownership and risk ")
    for block in (text.identity, text.quote, text.ownership, text.summary):
        assert len(block.splitlines()[0]) == LINE_WIDTH
