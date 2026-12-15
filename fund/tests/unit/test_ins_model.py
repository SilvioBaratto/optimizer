"""The text of the INS screen, built from stored insiders without a terminal.

``build_ins_text`` turns an ``InsidersView`` into the header, the six-month summary and
the roster, and ``transactions_page`` one page of the transaction table. Both are pure,
so what each figure is spelled as, which columns a narrow line drops, how the pages are
counted and that no line outgrows the panel are decided here; the view test only checks
that the lines reach the screen.
"""

from __future__ import annotations

import datetime as dt

import pytest
from _stored_fakes import make_empty_insiders, make_insiders
from portopt_db.stored_views import (
    INSIDER_TRANSACTION_LIMIT,
    ROSTER_LIMIT,
    InsiderSummary,
    InsiderTransaction,
    RosterRow,
)

from fund.tui._views.ins_model import (
    LABEL_WIDTH,
    OWNERSHIP_WIDTH,
    POSITION_WIDTH,
    ROSTER_TEXT_WIDTH,
    InsText,
    TransactionsPage,
    build_ins_text,
    transactions_page,
)
from fund.tui._views.stored_text import LINE_WIDTH, MAX_LINE_WIDTH

_UTC = dt.timezone.utc
# Four hours after the stamp of ``make_insiders``.
_NOW = dt.datetime(2026, 12, 12, 11, 0, tzinfo=_UTC)
_FIVE_DAYS_LATER = dt.datetime(2026, 12, 17, 7, 0, tzinfo=_UTC)
_DAY = dt.date(2026, 12, 11)
_TOTAL = 895


def _text(insiders=None, width: int = LINE_WIDTH) -> InsText:
    view = make_insiders() if insiders is None else insiders
    return build_ins_text("AAPL", view, _NOW, name="Apple Inc.", width=width)


def _transaction(number: int = 0, **overrides) -> InsiderTransaction:
    fields = {
        "start_date": _DAY - dt.timedelta(days=number),
        "insider": f"Insider {number}",
        "position": "CEO",
        "transaction_type": "Sale at price 187.13 per share.",
        "shares": 5000,
        "value": 990_000,
        "ownership": "D",
    }
    return InsiderTransaction(**{**fields, **overrides})


def _loaded(count: int, total: int | None = None):
    rows = tuple(_transaction(number) for number in range(count))
    return make_insiders(transactions=rows, transactions_total=total or count)


def _page(insiders=None, page: int = 0, width: int = LINE_WIDTH) -> TransactionsPage:
    view = make_insiders() if insiders is None else insiders
    return transactions_page(view, page, width, "AAPL")


def _summary(text: InsText) -> dict[str, str]:
    rows = text.summary.splitlines()[1:]
    return {row[:LABEL_WIDTH].strip(): row[LABEL_WIDTH:].strip() for row in rows}


def _cells(line: str) -> list[str]:
    return [cell.strip() for cell in line.split("  ") if cell.strip()]


# --- the header and the six-month summary -------------------------------------------


def test_the_header_names_the_symbol_the_listing_and_the_age_of_the_insiders() -> None:
    assert _text().header == "INS AAPL  Apple Inc.  updated 2026-12-12  age 4 h"


def test_insiders_older_than_four_days_are_flagged_stale_with_their_age() -> None:
    text = build_ins_text("AAPL", make_insiders(), _FIVE_DAYS_LATER, name="Apple")

    assert text.header.endswith("updated 2026-12-12  stale, age 5.0 d")


def test_the_summary_shows_bought_sold_net_and_total_held_in_shares() -> None:
    assert _summary(_text()) == {
        "Bought": "1.0K",
        "Sold": "5.0K",
        "Net": "-4.0K",
        "Held by all insiders": "3.0M",
    }


def test_a_net_purchase_carries_no_sign_and_a_net_sale_a_minus() -> None:
    bought = make_insiders(summary=InsiderSummary(9000, 1000, 8000, 2_000_000))

    assert _summary(_text(bought))["Net"] == "8.0K"


def test_a_summary_figure_that_is_not_stored_prints_a_dash_never_zero() -> None:
    bare = make_insiders(summary=InsiderSummary(None, None, None, None))

    assert set(_summary(_text(bare)).values()) == {"-"}


def test_insiders_with_no_summary_say_so_and_keep_the_roster() -> None:
    text = _text(make_insiders(summary=None))

    assert text.summary.splitlines()[1] == "no six-month summary stored for AAPL"
    assert "Cook Timothy D" in text.roster


# --- the roster ---------------------------------------------------------------------


def test_a_wide_roster_row_shows_name_position_last_transaction_date_and_shares() -> (
    None
):
    lines = _text(width=ROSTER_TEXT_WIDTH).roster.splitlines()

    assert _cells(lines[1]) == [
        "insider",
        "position",
        "last transaction",
        "date",
        "held directly (shares)",
    ]
    assert _cells(lines[2]) == ["Cook Timothy D", "CEO", "Sale", "2026-12-11", "3.0M"]


def test_a_narrow_roster_drops_the_last_transaction_text_and_keeps_its_date() -> None:
    lines = _text(width=ROSTER_TEXT_WIDTH - 1).roster.splitlines()

    assert _cells(lines[1]) == [
        "insider",
        "position",
        "date",
        "held directly (shares)",
    ]
    assert _cells(lines[2]) == ["Cook Timothy D", "CEO", "2026-12-11", "3.0M"]


def test_the_roster_title_counts_the_people_and_says_when_it_is_capped() -> None:
    capped = make_insiders(
        roster=tuple(
            RosterRow(f"R{number}", None, None, None, None)
            for number in range(ROSTER_LIMIT)
        )
    )

    assert _text().roster.startswith("─ Roster (1) ─")
    assert f"(largest {ROSTER_LIMIT} shown)" in _text(capped).roster.splitlines()[0]


def test_a_roster_row_with_nothing_stored_prints_dashes() -> None:
    bare = make_insiders(roster=(RosterRow("Bare Name", None, None, None, None),))

    lines = _text(bare, width=ROSTER_TEXT_WIDTH).roster.splitlines()

    assert _cells(lines[2]) == ["Bare Name", "-", "-", "-", "-"]


def test_markup_and_escapes_in_a_roster_name_stay_literal_and_clean() -> None:
    hostile = RosterRow(
        "[red]X[/]\x1b[2J\x07", "[b]CEO[/b]", "[link=y]Sale[/]", _DAY, 1
    )

    roster = _text(make_insiders(roster=(hostile,))).roster

    assert "[red]X[/][2J" in roster
    assert "[b]CEO[/b]" in roster
    assert "\x1b" not in roster
    assert "\x07" not in roster


def test_an_empty_roster_says_none_is_stored_for_the_symbol() -> None:
    text = _text(make_insiders(roster=()))

    assert text.roster.splitlines()[1] == "no insider roster stored for AAPL"


# --- the transactions ---------------------------------------------------------------


def test_a_narrow_line_shows_date_insider_type_shares_and_value_only() -> None:
    lines = _page(width=LINE_WIDTH).table.splitlines()

    assert _cells(lines[0]) == ["date", "insider", "type", "shares", "value"]
    assert _cells(lines[1])[0] == "2026-12-11"
    assert _cells(lines[1])[-2:] == ["5.0K", "990.0K USD"]


def test_a_wider_line_adds_the_position_and_a_wider_still_the_ownership() -> None:
    wide = _page(width=POSITION_WIDTH).table.splitlines()[0]
    widest = _page(width=OWNERSHIP_WIDTH).table.splitlines()[0]

    assert _cells(wide) == ["date", "insider", "position", "type", "shares", "value"]
    assert _cells(widest) == [
        "date",
        "insider",
        "position",
        "type",
        "shares",
        "value",
        "own",
    ]
    assert _cells(_page(width=OWNERSHIP_WIDTH).table.splitlines()[1])[-1] == "D"


def test_the_value_is_labelled_usd_whatever_the_listing() -> None:
    page = _page()

    assert "990.0K USD" in page.table
    assert "pence" not in page.table


def test_a_missing_value_shares_date_and_ownership_each_print_a_dash() -> None:
    bare = _transaction(start_date=None, shares=None, value=None, ownership=None)

    page = _page(make_insiders(transactions=(bare,), transactions_total=1), width=100)

    assert _cells(page.table.splitlines()[1])[0] == "-"
    assert _cells(page.table.splitlines()[1])[-3:] == ["-", "-", "-"]


def test_markup_and_escapes_in_a_transaction_type_stay_literal_and_clean() -> None:
    hostile = _transaction(
        insider="[red]X[/]", transaction_type="[b]Sale[/b]\x1b[2J\nat\x07 price"
    )

    page = _page(make_insiders(transactions=(hostile,), transactions_total=1))

    assert "[red]X[/]" in page.table
    assert "[b]Sale[/b][2J at price" in page.table
    assert "\x1b" not in page.table
    assert "\x07" not in page.table


def test_a_line_break_in_a_transaction_does_not_add_a_row() -> None:
    page = _page(make_insiders(transactions=(_transaction(insider="A\nB"),)))

    assert len(page.table.splitlines()) == 2


def test_the_first_page_holds_the_newest_25_and_the_status_says_which_of_how_many() -> (
    None
):
    page = _page(_loaded(INSIDER_TRANSACTION_LIMIT, _TOTAL))

    assert len(page.table.splitlines()) == 1 + 25
    assert "Insider 0 " in page.table
    assert "Insider 24 " in page.table
    assert "Insider 25 " not in page.table
    assert page.status == "showing 1-25 (first 200 of 895)"
    assert (page.page, page.pages) == (0, 8)


def test_the_last_page_stops_at_the_loaded_rows_not_at_the_total() -> None:
    page = _page(_loaded(INSIDER_TRANSACTION_LIMIT, _TOTAL), page=7)

    assert page.status == "showing 176-200 (first 200 of 895)"
    assert "Insider 199 " in page.table
    assert (page.page, page.pages) == (7, 8)


@pytest.mark.parametrize(("asked", "shown"), [(-3, 0), (8, 7), (999, 7)])
def test_a_page_outside_the_loaded_rows_is_pulled_to_the_nearest_page(
    asked: int, shown: int
) -> None:
    page = _page(_loaded(INSIDER_TRANSACTION_LIMIT, _TOTAL), page=asked)

    assert page.page == shown


def test_all_the_transactions_loaded_say_of_the_total_without_a_cap() -> None:
    page = _page(_loaded(30), page=1)

    assert page.status == "showing 26-30 of 30"
    assert len(page.table.splitlines()) == 1 + 5


def test_no_transaction_says_none_is_stored_for_the_symbol_and_has_no_status() -> None:
    page = _page(make_empty_insiders())

    assert page.table == "no insider transactions stored for AAPL"
    assert page.status == ""
    assert (page.page, page.pages) == (0, 1)


def test_the_symbol_of_the_sentence_is_made_safe() -> None:
    page = transactions_page(make_empty_insiders(), 0, LINE_WIDTH, "A\x1b[2JB")

    assert page.table == "no insider transactions stored for A[2JB"


# --- widths -------------------------------------------------------------------------


@pytest.mark.parametrize("width", [LINE_WIDTH, POSITION_WIDTH, 95, 105, MAX_LINE_WIDTH])
def test_no_line_is_wider_than_the_line_even_with_the_longest_text(width: int) -> None:
    long_rows = tuple(
        _transaction(
            number,
            insider="I" * 300,
            position="P" * 300,
            transaction_type="T" * 300,
            ownership="O" * 300,
            value=999_999_999_999_999,
        )
        for number in range(25)
    )
    long_roster = RosterRow("N" * 300, "P" * 300, "T" * 300, _DAY, 10**12)
    view = make_insiders(
        transactions=long_rows, transactions_total=25, roster=(long_roster,)
    )

    text = build_ins_text("S" * 50, view, _NOW, name="C" * 300, width=width)
    page = transactions_page(view, 0, width, "S" * 50)

    lines = [
        *text.header.splitlines(),
        *text.summary.splitlines(),
        *text.roster.splitlines(),
        *page.title.splitlines(),
        *page.table.splitlines(),
    ]
    assert max(len(line) for line in lines) <= width


def test_a_wider_line_gives_the_transaction_type_more_room() -> None:
    long_type = "Sale at price 187.13 - 190.00 per share (multiple trades)."
    view = make_insiders(
        transactions=(_transaction(transaction_type=long_type),), transactions_total=1
    )

    assert long_type not in _page(view, width=LINE_WIDTH).table
    assert long_type in _page(view, width=MAX_LINE_WIDTH).table
