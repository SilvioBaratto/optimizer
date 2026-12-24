"""``fund.tui._views.list_paging``: the paging the stored-data list screens share.

The module is pure, so every bound is tested without a terminal: the page count, the
page a request is pulled to, the slice of rows a page holds and the status line.
"""

from __future__ import annotations

import pytest

from fund.tui._views.list_paging import (
    PAGE_SIZE,
    clamp_page,
    page_count,
    page_slice,
    page_status,
)


def test_a_page_holds_twenty_five_rows() -> None:
    assert PAGE_SIZE == 25


@pytest.mark.parametrize(
    ("loaded", "pages"),
    [(0, 1), (1, 1), (25, 1), (26, 2), (50, 2), (51, 3), (200, 8)],
)
def test_the_page_count_rounds_up_and_is_at_least_one(loaded, pages) -> None:
    assert page_count(loaded) == pages


@pytest.mark.parametrize(
    ("page", "loaded", "clamped"),
    [(0, 60, 0), (2, 60, 2), (3, 60, 2), (99, 60, 2), (-1, 60, 0), (5, 0, 0)],
)
def test_a_page_outside_the_loaded_rows_is_pulled_to_the_nearest_one(
    page, loaded, clamped
) -> None:
    assert clamp_page(page, loaded) == clamped


def test_a_slice_is_the_rows_of_its_page_and_the_last_page_is_short() -> None:
    rows = list(range(60))

    assert page_slice(rows, 0) == rows[:25]
    assert page_slice(rows, 1) == rows[25:50]
    assert page_slice(rows, 2) == rows[50:]


def test_a_slice_of_a_page_outside_the_rows_is_the_nearest_page() -> None:
    rows = list(range(60))

    assert page_slice(rows, 9) == rows[50:]
    assert page_slice(rows, -4) == rows[:25]
    assert page_slice([], 3) == []


def test_the_status_names_the_rows_of_the_page_and_the_total() -> None:
    assert page_status(0, 981, 981) == "showing 1-25 of 981"
    assert page_status(1, 981, 981) == "showing 26-50 of 981"
    assert page_status(39, 981, 981) == "showing 976-981 of 981"


def test_the_status_of_a_short_last_page_stops_at_the_loaded_rows() -> None:
    assert page_status(2, 60, 60) == "showing 51-60 of 60"


def test_the_status_says_when_only_the_first_rows_of_a_longer_list_are_loaded() -> None:
    assert page_status(1, 200, 981) == "showing 26-50 (first 200 of 981)"
    assert page_status(7, 200, 981) == "showing 176-200 (first 200 of 981)"


def test_a_number_of_a_thousand_or_more_has_a_thousands_separator() -> None:
    assert page_status(40, 1095, 1095) == "showing 1,001-1,025 of 1,095"
    assert page_status(0, 100, 4213) == "showing 1-25 (first 100 of 4,213)"
    assert page_status(0, 2000, 4213) == "showing 1-25 (first 2,000 of 4,213)"


def test_a_total_below_the_loaded_rows_does_not_contradict_the_table() -> None:
    assert page_status(0, 30, 10) == "showing 1-25 of 30"


def test_an_empty_list_says_so() -> None:
    assert page_status(0, 0, 0) == "showing 0 of 0"
    assert page_status(4, 0, 0) == "showing 0 of 0"


def test_a_page_beyond_the_rows_is_shown_as_the_nearest_page() -> None:
    assert page_status(50, 60, 60) == "showing 51-60 of 60"
