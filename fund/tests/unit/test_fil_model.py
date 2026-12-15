"""The text of the FIL screen, built from stored filings without a terminal.

``build_filings_page`` turns a ``FilingsView`` and what the user chose (a form, a page,
a row) into one page of the table, the form chips and the link of the selected row. It
is pure, so how the form filter applies to the loaded rows, how the pages are counted,
what the link looks like and that no line outgrows the panel are decided here; the view
test only checks that the lines reach the screen.
"""

from __future__ import annotations

import datetime as dt

import pytest
from _stored_fakes import make_empty_filings, make_filings
from portopt_db.stored_views import FILINGS_LIMIT, Filing, FormCount

from fund.tui._views.fil_model import (
    CHIP_COUNT,
    FilingsPage,
    FilState,
    build_filings_page,
    chip_form,
    chip_text,
    filings_header,
)
from fund.tui._views.stored_text import CURSOR_WIDTH, LINE_WIDTH, MAX_LINE_WIDTH

_UTC = dt.timezone.utc
# Four hours after the stamp of ``make_filings``.
_NOW = dt.datetime(2026, 12, 12, 11, 0, tzinfo=_UTC)
_FIVE_DAYS_LATER = dt.datetime(2026, 12, 17, 7, 0, tzinfo=_UTC)
_ELEVEN_DAYS_LATER = dt.datetime(2026, 12, 23, 7, 0, tzinfo=_UTC)
_DAY = dt.date(2026, 12, 11)
_FORMS = ("10-K", "8-K", "10-Q", "4", "DEF 14A", "S-3", "424B2", "SC 13G")


def _filing(number: int, form: str = "8-K", **overrides) -> Filing:
    fields = {
        "filing_date": _DAY - dt.timedelta(days=number),
        "form_type": form,
        "title": f"Filing {number}",
        "url": f"https://example.com/filing/{number}",
    }
    return Filing(**{**fields, **overrides})


def _view(filings: tuple[Filing, ...], total: int | None = None, **overrides):
    counts: dict[str, int] = {}
    for filing in filings:
        counts[filing.form_type] = counts.get(filing.form_type, 0) + 1
    ordered = sorted(counts.items(), key=lambda pair: -pair[1])
    fields = {
        "filings": filings,
        "total": len(filings) if total is None else total,
        "forms": tuple(FormCount(form, count) for form, count in ordered),
    }
    return make_filings(**{**fields, **overrides})


def _mixed(count: int):
    """``count`` filings that rotate through the forms, newest first."""
    rows = tuple(_filing(n, _FORMS[n % len(_FORMS)]) for n in range(count))
    return _view(rows)


def _page(view=None, state: FilState | None = None, width: int = LINE_WIDTH):
    shown = make_filings() if view is None else view
    return build_filings_page(shown, state or FilState(), width)


def _rows(page: FilingsPage) -> list[str]:
    """The lines of the table under its heading, mark column cut off."""
    return [line[CURSOR_WIDTH:] for line in page.table.splitlines()[1:]]


# --- the header -----------------------------------------------------------------------


def test_the_header_names_the_symbol_the_listing_and_the_age_of_the_filings() -> None:
    header = filings_header("AAPL", make_filings(), _NOW, "Apple Inc.", LINE_WIDTH)

    assert header == "FIL AAPL  Apple Inc.  updated 2026-12-12  age 4 h"


def test_filings_are_stale_only_after_ten_days_not_four() -> None:
    view = make_filings()

    five = filings_header("AAPL", view, _FIVE_DAYS_LATER, "Apple", LINE_WIDTH)
    eleven = filings_header("AAPL", view, _ELEVEN_DAYS_LATER, "Apple", LINE_WIDTH)

    assert "stale" not in five
    assert "age 5.0 d" in five
    assert "stale, age 11.0 d" in eleven


# --- the chips ------------------------------------------------------------------------


def test_the_chips_are_all_and_the_six_commonest_forms_with_table_counts() -> None:
    forms = tuple(FormCount(form, 100 - number) for number, form in enumerate(_FORMS))
    view = make_filings(filings=(_filing(0),), total=900, forms=forms)

    page = _page(view)

    assert CHIP_COUNT == 7
    assert page.forms == (
        ("All", 900),
        ("10-K", 100),
        ("8-K", 99),
        ("10-Q", 98),
        ("4", 97),
        ("DEF 14A", 96),
        ("S-3", 95),
    )


def test_a_listing_with_two_forms_has_three_chips() -> None:
    page = _page(_view((_filing(0, "10-K"), _filing(1, "8-K"), _filing(2, "8-K"))))

    assert page.forms == (("All", 3), ("8-K", 2), ("10-K", 1))


def test_a_chip_names_its_key_its_form_and_its_count_in_brackets() -> None:
    assert chip_text(1, "All", 83, chosen=False) == "  1 All (83)"
    assert chip_text(2, "10-K", 1234, chosen=True) == "● 2 10-K (1,234)"


def test_a_form_that_is_a_number_is_named_form_so_it_is_not_read_as_a_count() -> None:
    assert chip_text(5, "4", 8, chosen=False) == "  5 Form 4 (8)"
    assert chip_text(6, "144", 1234, chosen=True) == "● 6 Form 144 (1,234)"
    assert chip_text(7, "13F-HR", 3, chosen=False) == "  7 13F-HR (3)"


def test_chip_zero_is_every_form_and_the_others_name_theirs() -> None:
    page = _page(_view((_filing(0, "10-K"), _filing(1, "8-K"), _filing(2, "8-K"))))

    assert chip_form(page, 0) is None
    assert chip_form(page, 1) == "8-K"
    assert chip_form(page, 2) == "10-K"


@pytest.mark.parametrize("position", [-1, 2, 5])
def test_a_chip_that_does_not_exist_is_refused(position: int) -> None:
    page = _page(_view((_filing(0, "10-K"),)))

    with pytest.raises(IndexError):
        chip_form(page, position)


def test_choosing_a_form_goes_back_to_the_first_page_and_row() -> None:
    state = FilState(form=None, page=3, row=7)

    chosen = state.select_form("10-K")

    assert chosen == FilState(form="10-K", page=0, row=0)
    assert state.select_form(None) == FilState()


# --- the form filter ------------------------------------------------------------------


def test_the_filter_keeps_only_the_rows_of_the_form_among_the_loaded_ones() -> None:
    view = _mixed(40)

    page = _page(view, FilState(form="10-K"))

    rows = _rows(page)
    assert len(rows) == 5
    assert all("10-K" in row.split()[1:2] for row in rows)


def test_the_chips_keep_the_counts_of_the_whole_table_while_a_form_is_chosen() -> None:
    view = _mixed(40)

    unfiltered = _page(view)
    filtered = _page(view, FilState(form="10-K"))

    assert filtered.forms == unfiltered.forms


def test_a_filtered_status_says_how_many_of_the_loaded_rows_it_shows() -> None:
    page = _page(_mixed(40), FilState(form="10-K"))

    assert page.status == "showing 1-5 of 5 (10-K)"


def test_a_filter_over_a_capped_load_says_it_applies_to_the_loaded_rows() -> None:
    rows = tuple(_filing(n, _FORMS[n % 2]) for n in range(FILINGS_LIMIT))
    view = _view(rows, total=1_095)

    page = _page(view, FilState(form="8-K"))

    assert page.status == "showing 1-25 of 100 (8-K, newest 200 of 1,095 loaded)"


def test_a_form_with_no_row_among_the_loaded_says_so_instead_of_showing_a_blank() -> (
    None
):
    rows = tuple(_filing(n, "8-K") for n in range(5))
    view = make_filings(
        filings=rows, total=5, forms=(FormCount("8-K", 5), FormCount("10-K", 2))
    )

    page = _page(view, FilState(form="10-K"))

    assert page.table == "no 10-K filing among the 5 loaded"
    assert page.selected_url == ""
    assert page.pages == 1
    assert page.rows == 0


# --- the pages ------------------------------------------------------------------------


def test_the_first_page_holds_the_newest_25_and_the_status_counts_the_loaded() -> None:
    page = _page(_view(tuple(_filing(n) for n in range(60))))

    rows = _rows(page)
    assert len(rows) == 25
    assert rows[0].split()[0] == _DAY.isoformat()
    assert page.status == "showing 1-25 of 60"
    assert (page.page, page.pages) == (0, 3)


def test_a_capped_load_says_how_many_of_the_total_it_shows() -> None:
    view = _view(tuple(_filing(n) for n in range(FILINGS_LIMIT)), total=1_095)

    page = _page(view, FilState(page=1))

    assert page.status == "showing 26-50 (first 200 of 1,095)"
    assert page.pages == 8


def test_the_last_page_stops_at_the_loaded_rows() -> None:
    page = _page(_view(tuple(_filing(n) for n in range(60))), FilState(page=2))

    assert len(_rows(page)) == 10
    assert page.status == "showing 51-60 of 60"


@pytest.mark.parametrize(("asked", "shown"), [(-3, 0), (99, 2)])
def test_a_page_outside_the_loaded_rows_is_pulled_to_the_nearest_page(
    asked: int, shown: int
) -> None:
    page = _page(_view(tuple(_filing(n) for n in range(60))), FilState(page=asked))

    assert page.page == shown


def test_the_title_of_the_block_is_a_rule_as_wide_as_the_line() -> None:
    page = _page()

    assert page.title.startswith("─ Filings")
    assert len(page.title) == LINE_WIDTH


# --- the cursor and the link ----------------------------------------------------------


def test_the_cursor_marks_one_row_and_the_link_is_that_rows() -> None:
    view = _view(tuple(_filing(n) for n in range(5)))

    page = _page(view, FilState(row=2))

    lines = page.table.splitlines()
    assert lines[3].startswith("▸ ")
    assert sum(line.startswith("▸") for line in lines) == 1
    assert page.row == 2
    assert page.selected_url == "link  https://example.com/filing/2"


def test_a_cursor_below_the_page_is_pulled_to_its_last_row() -> None:
    view = _view(tuple(_filing(n) for n in range(60)))

    page = _page(view, FilState(page=2, row=20))

    assert page.rows == 10
    assert page.row == 9
    assert page.selected_url.endswith("/filing/59")


def test_a_filing_with_no_link_says_so() -> None:
    view = _view((_filing(0, url=None),))

    assert _page(view).selected_url == "no link stored for this filing"


def test_a_long_link_is_wrapped_to_the_line_and_loses_nothing() -> None:
    url = "https://www.sec.gov/Archives/edgar/data/320193/" + "0" * 120 + "/10k.htm"
    view = _view((_filing(0, url=url),))

    page = _page(view)

    lines = page.selected_url.splitlines()
    assert len(lines) > 1
    assert all(len(line) <= LINE_WIDTH for line in lines)
    assert "".join(lines).replace("link  ", "", 1) == url


def test_markup_and_escapes_in_a_link_stay_literal_and_clean() -> None:
    view = _view((_filing(0, url="https://x.example/[red]a[/]\x1b[2J\x07b"),))

    link = _page(view).selected_url

    assert "[red]a[/]" in link
    assert "\x1b" not in link
    assert "\x07" not in link


def test_a_link_is_cut_at_a_bound_so_a_hostile_one_cannot_fill_the_pane() -> None:
    view = _view((_filing(0, url="https://x.example/" + "a" * 10_000),))

    link = _page(view).selected_url

    assert len(link.replace("\n", "")) < 3_000
    assert link.endswith("…")


# --- what a row shows -----------------------------------------------------------------


def test_a_row_shows_the_date_the_form_and_the_title_under_their_headings() -> None:
    page = _page(make_filings())

    heading, row = page.table.splitlines()
    assert heading.split() == ["date", "form", "title"]
    assert row[CURSOR_WIDTH:].split(None, 2) == ["2026-12-11", "10-K", "Annual report"]


def test_a_missing_date_prints_a_dash_never_none() -> None:
    page = _page(_view((_filing(0, filing_date=None),)))

    assert _rows(page)[0].split()[0] == "-"
    assert "None" not in page.table


def test_markup_and_escapes_in_a_title_stay_literal_and_clean() -> None:
    view = _view((_filing(0, title="[red]Annual[/]\x1b[2J\nreport\x9b"),))

    row = _rows(_page(view))[0]

    assert "[red]Annual[/]" in row
    assert "\x1b" not in row
    assert "\x9b" not in row
    assert "Annual[/][2J report" in row
    assert len(_page(view).table.splitlines()) == 2


def test_a_form_type_that_is_a_filing_carries_its_whole_name_in_the_table() -> None:
    view = _view((_filing(0, "SC 13G/A"),))

    assert "SC 13G/A" in _rows(_page(view))[0]


@pytest.mark.parametrize("width", [LINE_WIDTH, 100, MAX_LINE_WIDTH])
def test_no_line_is_wider_than_the_line_even_with_the_longest_title(width: int) -> None:
    view = _view((_filing(0, title="T" * 500, url="https://x/" + "u" * 500),))

    page = _page(view, width=width)

    for line in (page.title, page.status, *page.table.splitlines()):
        assert len(line) <= width
    assert all(len(line) <= width for line in page.selected_url.splitlines())


# --- nothing stored -------------------------------------------------------------------


def test_no_filing_gives_a_one_row_empty_page_with_no_link() -> None:
    page = _page(make_empty_filings())

    assert (page.page, page.pages, page.rows) == (0, 1, 0)
    assert page.selected_url == ""
    assert page.forms == (("All", 0),)
