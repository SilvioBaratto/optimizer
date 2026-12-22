"""The text of the HDS screen, built from stored holders without a terminal.

``build_hds_text`` turns a ``HoldersView`` into the header line, the ownership summary
and the two holder tables. It is pure, so what each figure is spelled as, what a missing
value prints, which currency a value is labelled with and that no line outgrows the
panel are decided here; the view test only checks that the lines reach the screen.
"""

from __future__ import annotations

import datetime as dt
from decimal import Decimal

import pytest
from _stored_fakes import (
    make_empty_holders,
    make_holder_row,
    make_holders,
    make_major_holders,
)
from portopt_db.stored_views import HOLDER_LIMIT

from fund.tui._views.hds_model import LABEL_WIDTH, HdsText, build_hds_text
from fund.tui._views.stored_text import LINE_WIDTH, MAX_LINE_WIDTH

_UTC = dt.timezone.utc
# Four hours after the stamp of ``make_holders``.
_NOW = dt.datetime(2026, 12, 12, 11, 0, tzinfo=_UTC)
_FIVE_DAYS_LATER = dt.datetime(2026, 12, 17, 7, 0, tzinfo=_UTC)
_OVER_NOTE = "over 100% as stored"


def _text(holders=None, currency: str | None = "USD", **options) -> HdsText:
    view = make_holders() if holders is None else holders
    return build_hds_text("AAPL", view, currency, _NOW, name="Apple Inc.", **options)


def _summary(text: HdsText) -> dict[str, str]:
    """The label and value of each summary row, title row dropped."""
    rows = text.summary.splitlines()[1:]
    return {row[:LABEL_WIDTH].strip(): row[LABEL_WIDTH:].strip() for row in rows}


def _table(block: str) -> list[list[str]]:
    """The cells of each table line of a block, title row dropped, split on gaps."""
    return [line.split("  ") for line in block.splitlines()[1:]]


def _all_lines(text: HdsText) -> list[str]:
    return [
        line
        for part in (text.header, text.summary, text.institutions, text.funds)
        for line in part.splitlines()
    ]


# --- the header ---------------------------------------------------------------------


def test_the_header_names_the_symbol_the_listing_and_the_age_of_the_holders() -> None:
    assert _text().header == "HDS AAPL  Apple Inc.  updated 2026-12-12  age 4 h"


def test_holders_older_than_four_days_are_flagged_stale_with_their_age() -> None:
    text = build_hds_text("AAPL", make_holders(), "USD", _FIVE_DAYS_LATER, name="Apple")

    assert text.header.endswith("updated 2026-12-12  stale, age 5.0 d")


def test_holders_stored_three_days_ago_are_not_stale() -> None:
    three_days_later = dt.datetime(2026, 12, 15, 7, 0, tzinfo=_UTC)

    text = build_hds_text("AAPL", make_holders(), "USD", three_days_later, name="A")

    assert "stale" not in text.header
    assert text.header.endswith("age 3.0 d")


def test_a_holder_list_with_no_stamp_is_flagged_stale_and_says_so() -> None:
    text = _text(make_holders(updated_at=None))

    assert text.header.endswith("updated -  stale, age unknown")


# --- the ownership summary ----------------------------------------------------------


def test_the_summary_shows_each_fraction_as_a_percent_and_the_count_plain() -> None:
    assert _summary(_text()) == {
        "Insiders": "0.1%",
        "Institutions": "62.0%",
        "Institutions (of float)": "63.0%",
        "Institution count": "6,000",
    }


def _insiders_percent(fraction: Decimal) -> str:
    """The summary's insiders cell for a stored fraction."""
    major = make_major_holders(insiders_percent=fraction)
    return _summary(_text(make_holders(major=major)))["Insiders"]


def test_a_percent_is_rounded_half_up_to_one_decimal() -> None:
    # 0.9995 is 99.95 %, which rounds half up to 100.0 %; 0.99949 is 99.949 %, 99.9 %.
    assert _insiders_percent(Decimal("0.9995")) == "100.0%"
    assert _insiders_percent(Decimal("0.99949")) == "99.9%"


def test_a_percent_above_one_hundred_is_shown_as_stored_with_a_note() -> None:
    major = make_major_holders(institutions_percent=Decimal("255.87"))

    summary = _summary(_text(make_holders(major=major)))

    assert summary["Institutions"] == f"25587.0%  {_OVER_NOTE}"
    assert _OVER_NOTE not in summary["Insiders"]
    assert _OVER_NOTE not in summary["Institutions (of float)"]


def test_exactly_one_hundred_percent_carries_no_note() -> None:
    assert _insiders_percent(Decimal(1)) == "100.0%"


@pytest.mark.parametrize("stored", [Decimal("NaN"), Decimal("Infinity")])
def test_a_percent_that_is_not_a_number_prints_a_dash_and_no_note(stored) -> None:
    assert _insiders_percent(stored) == "-"


def test_a_missing_figure_prints_a_dash_never_zero() -> None:
    major = make_major_holders(
        insiders_percent=None,
        institutions_percent=None,
        institutions_float_percent=None,
        institutions_count=None,
    )

    assert set(_summary(_text(make_holders(major=major))).values()) == {"-"}


def test_holders_with_no_ownership_breakdown_say_so_and_keep_the_tables() -> None:
    text = _text(make_holders(major=None))

    assert text.summary.splitlines()[1] == "no ownership breakdown stored for AAPL"
    assert "Vanguard Group Inc" in text.institutions


# --- the holder tables --------------------------------------------------------------


def test_an_institution_row_shows_name_date_shares_value_and_percent_held() -> None:
    cells = _table(_text().institutions)

    assert [cell.strip() for cell in cells[0] if cell.strip()] == [
        "holder",
        "reported",
        "shares",
        "value",
        "% held",
    ]
    assert [cell.strip() for cell in cells[1] if cell.strip()] == [
        "Vanguard Group Inc",
        "2026-12-11",
        "1.3B",
        "250.0B USD",
        "8.9%",
    ]


def test_fund_holders_have_their_own_table_with_the_same_columns() -> None:
    text = _text(width=MAX_LINE_WIDTH)

    assert "Vanguard Total Stock Market Index Fund" in text.funds
    assert text.funds.splitlines()[1].split() == [
        "holder",
        "reported",
        "shares",
        "value",
        "%",
        "held",
    ]


def test_the_title_of_each_table_counts_the_holders_loaded() -> None:
    two = make_holders(institutions=(make_holder_row(), make_holder_row(name="B")))

    assert _text(two).institutions.startswith("─ Institutional holders (2) ─")
    assert _text(two).funds.startswith("─ Fund holders (1) ─")


def test_a_list_at_the_cap_says_only_the_largest_holders_are_shown() -> None:
    capped = make_holders(
        institutions=tuple(make_holder_row(name=f"H{n}") for n in range(HOLDER_LIMIT))
    )

    title = _text(capped).institutions.splitlines()[0]

    assert f"(largest {HOLDER_LIMIT} shown)" in title


def test_a_pence_listing_labels_the_holder_value_pence_not_pounds() -> None:
    text = _text(currency="GBp")

    assert "250.0B pence" in text.institutions
    assert "GBP" not in text.institutions


def test_a_listing_with_no_currency_prints_the_value_bare_and_says_so() -> None:
    text = _text(currency=None)

    assert "250.0B" in text.institutions
    assert "250.0B USD" not in text.institutions
    assert "currency not stored" in text.institutions.splitlines()[0]
    assert "currency not stored" in text.funds.splitlines()[0]


def test_an_unusual_currency_code_is_printed_exactly_as_stored() -> None:
    assert "250.0B ILA" in _text(currency="ILA").institutions


def test_a_missing_value_shares_date_and_percent_each_print_a_dash() -> None:
    bare = make_holder_row(date_reported=None, shares=None, value=None, pct_held=None)

    cells = _table(_text(make_holders(institutions=(bare,))).institutions)

    assert [cell.strip() for cell in cells[1] if cell.strip()][1:] == ["-"] * 4


def test_a_percent_held_of_ninety_nine_point_nine_nine_five_rounds_half_up() -> None:
    row = make_holder_row(pct_held=Decimal("0.9995"))

    lines = _text(make_holders(institutions=(row,))).institutions.splitlines()

    assert lines[-1].endswith("100.0%")


def test_a_holder_percent_above_one_is_shown_as_stored_with_a_marker_and_footnote() -> (
    None
):
    row = make_holder_row(pct_held=Decimal("255.87"))

    lines = _text(make_holders(institutions=(row,))).institutions.splitlines()

    assert lines[-2].endswith("25587.0%*")
    assert lines[-1] == f"* {_OVER_NOTE}"


def test_the_fund_holders_table_marks_and_footnotes_a_percent_above_one_too() -> None:
    row = make_holder_row(pct_held=Decimal("1.2"))

    funds = _text(make_holders(funds=(row,))).funds.splitlines()

    assert funds[-2].endswith("120.0%*")
    assert funds[-1] == f"* {_OVER_NOTE}"


def test_a_table_with_no_percent_above_one_has_no_marker_and_no_footnote() -> None:
    row = make_holder_row(pct_held=Decimal(1))

    text = _text(make_holders(institutions=(row,)))

    assert "*" not in text.institutions
    assert _OVER_NOTE not in text.institutions


def test_the_percent_signs_stay_in_line_when_only_one_row_is_marked() -> None:
    rows = (
        make_holder_row(name="Small", pct_held=Decimal("0.5")),
        make_holder_row(name="Odd", pct_held=Decimal("1.2")),
    )

    lines = _text(make_holders(institutions=rows)).institutions.splitlines()

    small, odd = lines[2], lines[3]
    assert small.rindex("%") == odd.rindex("%")
    assert odd.endswith("120.0%*")
    assert small.endswith("50.0%")


def test_the_footnote_never_outgrows_the_narrowest_line() -> None:
    row = make_holder_row(pct_held=Decimal("1.2"))

    lines = _text(make_holders(institutions=(row,)), width=LINE_WIDTH).institutions

    assert max(len(line) for line in lines.splitlines()) <= LINE_WIDTH


def test_markup_in_a_holder_name_stays_literal_and_escapes_are_removed() -> None:
    row = make_holder_row(name="[red]Fund[/] [link=x]y[/]\x1b[2J\x07")

    block = _text(make_holders(institutions=(row,))).institutions

    assert "[red]Fund[/] [link=x]y[/][2J" in block
    assert "\x1b" not in block
    assert "\x07" not in block


def test_control_characters_in_the_quote_currency_never_reach_a_holder_value() -> None:
    text = _text(currency="US\x1b[2J\x07D")

    assert "250.0B US[2JD" in text.institutions
    assert not any(mark in line for line in _all_lines(text) for mark in "\x1b\x07")


def test_a_line_break_in_a_holder_name_does_not_add_a_row() -> None:
    row = make_holder_row(name="Vanguard\nGroup\r\nInc")

    block = _text(make_holders(institutions=(row,))).institutions

    assert len(block.splitlines()) == 3
    assert "Vanguard Group Inc" in block


def test_a_blank_holder_name_prints_a_dash() -> None:
    row = make_holder_row(name="   ")

    cells = _table(_text(make_holders(institutions=(row,))).institutions)

    assert cells[1][0].strip() == "-"


# --- empty lists --------------------------------------------------------------------


def test_each_empty_list_says_none_is_stored_for_the_symbol() -> None:
    text = _text(make_holders(institutions=(), funds=()))

    assert text.institutions.splitlines()[1] == (
        "no institutional holders stored for AAPL"
    )
    assert text.funds.splitlines()[1] == "no fund holders stored for AAPL"


def test_only_the_empty_list_gets_the_sentence() -> None:
    text = _text(make_holders(funds=()))

    assert "no institutional holders" not in text.institutions
    assert "no fund holders stored for AAPL" in text.funds


def test_a_symbol_in_a_sentence_is_made_safe() -> None:
    text = build_hds_text("A\x1b[2JB", make_empty_holders(), "USD", _NOW, name="x")

    assert "\x1b" not in "\n".join(_all_lines(text))
    assert "no institutional holders stored for A[2JB" in text.institutions


# --- widths -------------------------------------------------------------------------


@pytest.mark.parametrize("width", [LINE_WIDTH, 90, MAX_LINE_WIDTH])
def test_no_line_is_wider_than_the_line_even_with_the_longest_names(width) -> None:
    long_row = make_holder_row(name="N" * 300, value=999_999_999_999_999)
    view = make_holders(institutions=(long_row,), funds=(long_row,))

    text = build_hds_text("S" * 50, view, "GBp", _NOW, name="C" * 300, width=width)

    assert max(len(line) for line in _all_lines(text)) <= width


def test_a_wider_line_gives_the_holder_name_more_room() -> None:
    row = make_holder_row(name="A Very Long Institutional Holder Name Incorporated LLC")
    view = make_holders(institutions=(row,))

    narrow = _text(view, width=LINE_WIDTH).institutions
    wide = _text(view, width=MAX_LINE_WIDTH).institutions

    assert row.name not in narrow
    assert "…" in narrow
    assert row.name in wide


def test_a_width_outside_the_bounds_is_brought_inside_them() -> None:
    view = make_holders(institutions=(make_holder_row(name="N" * 300),))

    assert max(len(x) for x in _all_lines(_text(view, width=10))) <= LINE_WIDTH
    assert max(len(x) for x in _all_lines(_text(view, width=900))) <= MAX_LINE_WIDTH
