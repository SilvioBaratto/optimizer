"""The text of the EVT screen, built from stored corporate events without a terminal.

``build_evt_text`` turns an ``EventsView`` into the header line and the three blocks:
earnings dates, dividends and splits. It is pure, so what each figure is spelled as, how
the trailing twelve months are counted, which earnings date is the next one, what a
missing value prints, which unit a dividend is labelled with and that no line outgrows
the panel are decided here; the view test only checks that the lines reach the screen.
"""

from __future__ import annotations

import datetime as dt
import re
from decimal import Decimal

from _stored_fakes import make_empty_events, make_events
from portopt_db.stored_views import (
    DIVIDEND_LIMIT,
    EVENT_EARNINGS_PAST,
    EVENT_EARNINGS_UPCOMING,
    SPLIT_LIMIT,
    Dividend,
    EarningsEvent,
    EventsView,
    Split,
)

from fund.tui._views.evt_model import EvtText, build_evt_text
from fund.tui._views.stored_text import LINE_WIDTH, MAX_LINE_WIDTH

_UTC = dt.timezone.utc
# Four hours after the stamp of ``make_events``, on the day the stamp was made.
_NOW = dt.datetime(2026, 12, 12, 11, 0, tzinfo=_UTC)
_TODAY = dt.date(2026, 12, 12)
_FIVE_DAYS_LATER = dt.datetime(2026, 12, 17, 7, 0, tzinfo=_UTC)
_STAMP = dt.datetime(2026, 12, 12, 7, 0)
_GAP = re.compile(r"\s{2,}")


def _text(events=None, currency: str | None = "USD", **options) -> EvtText:
    view = make_events() if events is None else events
    today = options.pop("today", _TODAY)
    return build_evt_text(
        "AAPL", view, currency, today, _NOW, name="Apple Inc.", **options
    )


def _cells(block: str) -> list[list[str]]:
    """The cells of each table row of a block: the lines under the heading line."""
    lines = block.splitlines()
    heading = next(at for at, line in enumerate(lines) if line.startswith("date"))
    return [_GAP.split(line) for line in lines[heading + 1 :]]


def _headings(block: str) -> list[str]:
    heading = next(line for line in block.splitlines() if line.startswith("date"))
    return _GAP.split(heading)


def _earning(day: dt.date | None, estimate=None, actual=None, surprise=None):
    return EarningsEvent(
        day,
        None if estimate is None else Decimal(estimate),
        None if actual is None else Decimal(actual),
        None if surprise is None else Decimal(surprise),
    )


def _dividend(day: dt.date | None, amount: str | None = "1") -> Dividend:
    return Dividend(day, None if amount is None else Decimal(amount))


def _dividends(*rows: Dividend, total: int | None = None) -> EventsView:
    return make_events(
        dividends=rows, dividends_total=len(rows) if total is None else total
    )


def _all_lines(text: EvtText) -> list[str]:
    return [
        line
        for part in (text.header, text.earnings, text.dividends, text.splits)
        for line in part.splitlines()
    ]


# --- the header ---------------------------------------------------------------------


def test_the_header_names_the_symbol_the_listing_and_the_age_of_the_events() -> None:
    assert _text().header == "EVT AAPL  Apple Inc.  updated 2026-12-12  age 4 h"


def test_events_older_than_four_days_are_flagged_stale_with_their_age() -> None:
    text = build_evt_text(
        "AAPL", make_events(), "USD", _TODAY, _FIVE_DAYS_LATER, name="Apple"
    )

    assert text.header.endswith("updated 2026-12-12  stale, age 5.0 d")


def test_events_stored_three_days_ago_are_not_stale() -> None:
    three_days_later = dt.datetime(2026, 12, 15, 7, 0, tzinfo=_UTC)

    text = build_evt_text("AAPL", make_events(), "USD", _TODAY, three_days_later)

    assert "stale" not in text.header
    assert text.header.endswith("age 3.0 d")


def test_events_with_no_stamp_are_flagged_stale_and_say_so() -> None:
    text = _text(make_events(updated_at=None))

    assert text.header.endswith("updated -  stale, age unknown")


# --- the earnings dates -------------------------------------------------------------


def test_a_reported_earnings_row_shows_estimate_actual_and_surprise_in_points() -> None:
    text = _text()

    assert _headings(text.earnings) == [
        "date",
        "estimate",
        "actual",
        "surprise",
        "status",
    ]
    assert _cells(text.earnings) == [["2026-10-30", "1.50", "1.60", "6.7%", "reported"]]


def test_the_earnings_block_says_that_the_eps_currency_is_not_stored() -> None:
    title = _text().earnings.splitlines()[0]

    assert "currency not stored" in title
    assert "EPS" in title


def test_the_earnings_currency_note_is_the_same_for_a_pence_listing() -> None:
    title = _text(currency="GBp").earnings.splitlines()[0]

    assert "currency not stored" in title
    assert "pence" not in title


def test_the_next_earnings_date_is_marked_and_an_open_row_prints_dashes() -> None:
    events = make_events(
        earnings=(
            _earning(dt.date(2026, 10, 30), "1.5", "1.6", "6.67"),
            _earning(dt.date(2027, 1, 29), "1.7"),
            _earning(dt.date(2027, 4, 29)),
        )
    )

    rows = _cells(_text(events).earnings)

    assert [row[0] for row in rows] == ["2027-04-29", "2027-01-29", "2026-10-30"]
    assert rows[1] == ["2027-01-29", "1.70", "-", "-", "next"]
    assert rows[0] == ["2027-04-29", "-", "-", "-", "upcoming"]
    assert rows[2][-1] == "reported"


def test_only_the_nearest_date_after_today_is_next() -> None:
    events = make_events(
        earnings=(
            _earning(dt.date(2027, 4, 29)),
            _earning(dt.date(2027, 1, 29)),
            _earning(dt.date(2026, 12, 13)),
        )
    )

    marks = {row[0]: row[-1] for row in _cells(_text(events).earnings)}

    assert marks == {
        "2027-04-29": "upcoming",
        "2027-01-29": "upcoming",
        "2026-12-13": "next",
    }


def test_an_earnings_date_of_today_counts_as_past_like_the_reader_counts_it() -> None:
    events = make_events(
        earnings=(
            _earning(_TODAY, "1.5", "1.6", "6.67"),
            _earning(dt.date(2027, 1, 29), "1.7"),
        )
    )

    marks = {row[0]: row[-1] for row in _cells(_text(events).earnings)}

    assert marks == {"2027-01-29": "next", "2026-12-12": "reported"}


def test_a_past_earnings_date_with_no_actual_says_nothing_about_a_report() -> None:
    events = make_events(earnings=(_earning(dt.date(2026, 7, 30), "1.4"),))

    assert _cells(_text(events).earnings) == [["2026-07-30", "1.40", "-", "-", "-"]]


def test_a_missing_earnings_date_prints_a_dash_and_sorts_last() -> None:
    events = make_events(
        earnings=(_earning(None, "1.4"), _earning(dt.date(2026, 7, 30), "1.3"))
    )

    rows = _cells(_text(events).earnings)

    assert [row[0] for row in rows] == ["2026-07-30", "-"]
    assert rows[1] == ["-", "1.40", "-", "-", "-"]


def test_a_negative_surprise_keeps_its_sign() -> None:
    events = make_events(
        earnings=(_earning(dt.date(2026, 7, 30), "1.5", "1.4", "-6.67"),)
    )

    assert _cells(_text(events).earnings)[0][3] == "-6.7%"


def test_with_no_earnings_date_the_block_is_one_sentence() -> None:
    text = _text(make_events(earnings=()))

    assert text.earnings.splitlines()[1:] == ["no earnings dates stored for AAPL"]


def test_the_earnings_title_counts_what_is_shown() -> None:
    events = make_events(
        earnings=(
            _earning(dt.date(2026, 7, 30), "1.4", "1.5", "7.1"),
            _earning(dt.date(2026, 10, 30), "1.5", "1.6", "6.7"),
            _earning(dt.date(2027, 1, 29), "1.7"),
        )
    )

    title = _text(events).earnings.splitlines()[0]

    assert "2 reported, 1 upcoming" in title


def _capped_earnings() -> EventsView:
    past = tuple(
        _earning(_TODAY - dt.timedelta(days=90 * (n + 1)), "1.5")
        for n in range(EVENT_EARNINGS_PAST)
    )
    ahead = tuple(
        _earning(_TODAY + dt.timedelta(days=90 * (n + 1)), "1.5")
        for n in range(EVENT_EARNINGS_UPCOMING)
    )
    return make_events(earnings=past + ahead)


def test_a_list_at_the_reader_caps_is_called_the_latest_and_the_next_ones() -> None:
    title = _text(_capped_earnings()).earnings.splitlines()[0]

    assert f"latest {EVENT_EARNINGS_PAST} reported" in title
    assert f"next {EVENT_EARNINGS_UPCOMING} upcoming" in title


def test_the_longest_earnings_title_still_fits_the_line_whole() -> None:
    title = _text(_capped_earnings()).earnings.splitlines()[0]

    assert len(title) == LINE_WIDTH
    assert "currency not stored)" in title


# --- the dividends ------------------------------------------------------------------


def test_dividends_are_listed_newest_first_with_the_amount_per_share() -> None:
    events = _dividends(
        _dividend(dt.date(2026, 5, 8), "0.24"), _dividend(dt.date(2026, 8, 7), "0.25")
    )

    block = _text(events).dividends

    assert _headings(block) == ["date", "amount"]
    assert _cells(block) == [["2026-08-07", "0.25"], ["2026-05-08", "0.24"]]


def test_the_dividend_title_names_the_unit_of_the_listing() -> None:
    assert "per share in USD" in _text().dividends.splitlines()[0]


def test_a_pence_listing_labels_its_dividends_pence() -> None:
    events = _dividends(_dividend(dt.date(2026, 11, 20), "4.5"))

    block = _text(events, currency="GBp").dividends

    assert "per share in pence" in block.splitlines()[0]
    assert "last 12 months  4.50 pence" in block
    assert "GBp" not in block
    assert "GBP" not in block


def test_a_listing_with_no_currency_says_so_and_prints_no_unit() -> None:
    events = _dividends(_dividend(dt.date(2026, 11, 20), "0.5"))

    block = _text(events, currency=None).dividends

    assert "per share, currency not stored" in block.splitlines()[0]
    assert "last 12 months  0.50" in block
    assert "USD" not in block


def test_a_dividend_keeps_every_stored_decimal_and_at_least_two() -> None:
    events = _dividends(
        _dividend(dt.date(2026, 11, 20), "0.0625"),
        _dividend(dt.date(2026, 8, 20), "1.200000"),
        _dividend(dt.date(2026, 5, 20), "3"),
    )

    amounts = [row[1] for row in _cells(_text(events).dividends)]

    assert amounts == ["0.0625", "1.20", "3.00"]


def test_the_last_twelve_months_sum_counts_both_sides_of_the_boundary() -> None:
    # A year before 2026-12-12 is 2025-12-12: that day is outside, the next one inside,
    # and a dividend dated after today is not paid yet.
    events = _dividends(
        _dividend(dt.date(2025, 12, 11), "100"),
        _dividend(dt.date(2025, 12, 12), "10"),
        _dividend(dt.date(2025, 12, 13), "1"),
        _dividend(dt.date(2026, 6, 1), "2"),
        _dividend(_TODAY, "4"),
        _dividend(dt.date(2026, 12, 13), "1000"),
    )

    assert "last 12 months  7.00 USD" in _text(events).dividends


def test_the_boundary_of_the_year_follows_a_leap_day() -> None:
    events = _dividends(
        _dividend(dt.date(2027, 2, 28), "10"),
        _dividend(dt.date(2027, 3, 1), "1"),
        _dividend(dt.date(2028, 2, 29), "2"),
    )

    block = _text(events, today=dt.date(2028, 2, 29)).dividends

    assert "last 12 months  3.00 USD" in block


def test_no_dividend_in_the_last_twelve_months_sums_to_zero() -> None:
    events = _dividends(_dividend(dt.date(2024, 5, 1), "1"))

    assert "last 12 months  0.00 USD" in _text(events).dividends


def test_a_missing_amount_prints_a_dash_and_makes_the_sum_a_lower_bound() -> None:
    events = _dividends(
        _dividend(dt.date(2026, 8, 7), None), _dividend(dt.date(2026, 5, 8), "2")
    )

    block = _text(events).dividends

    assert _cells(block)[0] == ["2026-08-07", "-"]
    assert "last 12 months  at least 2.00 USD" in block


def test_a_year_of_dividends_with_no_amount_has_no_sum() -> None:
    events = _dividends(_dividend(dt.date(2026, 8, 7), None))

    block = _text(events).dividends

    assert "last 12 months  -" in block
    assert "at least" not in block


def test_a_missing_dividend_date_prints_a_dash_and_stays_out_of_the_sum() -> None:
    events = _dividends(_dividend(None, "50"), _dividend(dt.date(2026, 5, 8), "2"))

    block = _text(events).dividends

    assert [row[0] for row in _cells(block)] == ["2026-05-08", "-"]
    assert "last 12 months  2.00 USD" in block


def test_the_dividend_count_says_how_many_of_the_stored_ones_are_shown() -> None:
    events = _dividends(
        _dividend(dt.date(2026, 5, 8), "0.24"), _dividend(dt.date(2026, 8, 7), "0.25")
    )

    lines = _text(events).dividends.splitlines()

    assert "showing 2 of 2" in lines
    assert not any("newest" in line for line in lines)


def _monthly(count: int, spacing_days: int, newest: dt.date) -> tuple[Dividend, ...]:
    return tuple(
        _dividend(newest - dt.timedelta(days=spacing_days * n), "1")
        for n in range(count)
    )


def test_a_dividend_list_cut_at_its_cap_says_it_holds_only_the_newest() -> None:
    rows = _monthly(DIVIDEND_LIMIT, 30, dt.date(2026, 12, 1))

    lines = _text(_dividends(*rows, total=93)).dividends.splitlines()

    assert f"showing {DIVIDEND_LIMIT} of 93 (newest {DIVIDEND_LIMIT})" in lines


def test_a_cut_list_that_reaches_back_a_year_gives_the_exact_sum() -> None:
    # Monthly dividends: 40 of them reach back more than three years.
    rows = _monthly(DIVIDEND_LIMIT, 30, dt.date(2026, 12, 1))

    block = _text(_dividends(*rows, total=93)).dividends

    assert "last 12 months  12.00 USD" in block
    assert "at least" not in block


def test_a_cut_list_that_stops_inside_the_year_gives_a_lower_bound() -> None:
    # Weekly dividends: 40 of them cover only 40 weeks, so older ones may belong in the
    # year and the sum can only be a floor.
    rows = _monthly(DIVIDEND_LIMIT, 7, dt.date(2026, 12, 7))

    block = _text(_dividends(*rows, total=120)).dividends

    assert "last 12 months  at least 40.00 USD" in block


def test_a_total_below_the_loaded_rows_is_read_as_the_loaded_rows() -> None:
    events = _dividends(_dividend(dt.date(2026, 5, 8), "0.24"), total=0)

    assert "showing 1 of 1" in _text(events).dividends.splitlines()


def test_a_thousand_or_more_dividends_carry_a_thousands_separator() -> None:
    events = _dividends(_dividend(dt.date(2026, 5, 8), "0.24"), total=1_234)

    assert "showing 1 of 1,234 (newest 1)" in _text(events).dividends.splitlines()


def test_with_no_dividend_the_block_is_one_sentence() -> None:
    text = _text(make_events(dividends=(), dividends_total=0))

    assert text.dividends.splitlines()[1:] == ["no dividends stored for AAPL"]


# --- the splits ---------------------------------------------------------------------


def _splits(*rows: tuple[dt.date | None, str | None]) -> EvtText:
    pairs = tuple(Split(day, None if r is None else Decimal(r)) for day, r in rows)
    return _text(make_events(splits=pairs))


def test_a_factor_of_four_reads_forward_split_four_to_one() -> None:
    text = _splits((dt.date(2020, 8, 31), "4.000000"))

    assert _headings(text.splits) == ["date", "factor", "kind"]
    assert _cells(text.splits) == [["2020-08-31", "4", "forward split 4:1"]]


def test_a_factor_of_one_half_reads_reverse_split_and_keeps_the_stored_factor() -> None:
    text = _splits((dt.date(2024, 1, 2), "0.500000"))

    assert _cells(text.splits) == [["2024-01-02", "0.5", "reverse split"]]


def test_a_fractional_forward_factor_is_printed_as_stored() -> None:
    text = _splits((dt.date(2022, 6, 1), "1.5"))

    assert _cells(text.splits) == [["2022-06-01", "1.5", "forward split 1.5:1"]]


def test_a_factor_of_one_is_no_change() -> None:
    text = _splits((dt.date(2022, 6, 1), "1"))

    assert _cells(text.splits)[0][2] == "no change"


def test_a_factor_that_cannot_be_a_split_has_no_kind() -> None:
    text = _splits((dt.date(2022, 6, 1), "0"), (dt.date(2021, 6, 1), "-2"))

    assert _cells(text.splits) == [
        ["2022-06-01", "0", "-"],
        ["2021-06-01", "-2", "-"],
    ]


def test_a_missing_factor_and_a_missing_date_print_dashes() -> None:
    text = _splits((None, "2"), (dt.date(2022, 6, 1), None))

    assert _cells(text.splits) == [
        ["2022-06-01", "-", "-"],
        ["-", "2", "forward split 2:1"],
    ]


def test_splits_are_listed_newest_first() -> None:
    text = _splits((dt.date(2014, 6, 9), "7"), (dt.date(2020, 8, 31), "4"))

    assert [row[0] for row in _cells(text.splits)] == ["2020-08-31", "2014-06-09"]


def test_a_split_list_at_its_cap_says_it_holds_the_newest_ones() -> None:
    first = dt.date(2000, 1, 1)
    rows = tuple((first + dt.timedelta(days=n), "2") for n in range(SPLIT_LIMIT))

    title = _splits(*rows).splits.splitlines()[0]

    assert f"newest {SPLIT_LIMIT} shown" in title


def test_with_no_split_the_block_is_one_sentence() -> None:
    text = _text(make_events(splits=()))

    assert text.splits.splitlines()[1:] == ["no splits stored for AAPL"]


# --- an instrument with little or nothing ---------------------------------------------


def test_an_instrument_with_no_event_gets_one_sentence_for_each_block() -> None:
    text = _text(make_empty_events())

    assert text.earnings.splitlines()[1:] == ["no earnings dates stored for AAPL"]
    assert text.dividends.splitlines()[1:] == ["no dividends stored for AAPL"]
    assert text.splits.splitlines()[1:] == ["no splits stored for AAPL"]
    assert text.header.endswith("updated -  stale, age unknown")


def test_an_instrument_with_only_past_earnings_has_no_next_mark() -> None:
    events = EventsView(
        earnings=(_earning(dt.date(2026, 10, 30), "1.5", "1.6", "6.67"),),
        dividends=(),
        dividends_total=0,
        splits=(),
        updated_at=_STAMP,
    )

    text = _text(events)

    assert _cells(text.earnings) == [["2026-10-30", "1.50", "1.60", "6.7%", "reported"]]
    assert "next" not in text.earnings
    assert text.dividends.splitlines()[1:] == ["no dividends stored for AAPL"]


# --- text from the database and widths -----------------------------------------------


def test_a_symbol_with_a_terminal_escape_is_cleaned_in_the_sentences() -> None:
    text = build_evt_text(
        "A\x1b[2JB", make_empty_events(), "USD", _TODAY, _NOW, name="Apple"
    )

    assert not any("\x1b" in line for line in _all_lines(text))
    assert "no splits stored for A[2JB" in text.splits


def test_control_characters_in_the_quote_currency_never_reach_the_dividends() -> None:
    text = build_evt_text("AAPL", make_events(), "US\x1b[2J\x07D", _TODAY, _NOW)

    assert text.dividends.splitlines()[1].endswith("0.25 US[2JD")
    assert not any(mark in line for line in _all_lines(text) for mark in "\x1b\x07")


def test_no_line_outgrows_the_line_width_at_80_columns() -> None:
    first = _TODAY - dt.timedelta(days=300)
    events = make_events(
        dividends=_monthly(DIVIDEND_LIMIT, 30, _TODAY),
        dividends_total=1_234_567,
        earnings=tuple(
            _earning(first + dt.timedelta(days=30 * n), "9999.12", "9999.12", "999.9")
            for n in range(EVENT_EARNINGS_PAST + EVENT_EARNINGS_UPCOMING)
        ),
    )

    text = build_evt_text(
        "A" * 40, events, "GBp", _TODAY, _NOW, name="N" * 200, width=LINE_WIDTH
    )

    assert max(len(line) for line in _all_lines(text)) <= LINE_WIDTH


def test_a_width_outside_the_screen_bounds_is_brought_inside_them() -> None:
    narrow = _text(width=10)
    wide = _text(width=10_000)

    assert narrow.earnings.splitlines()[0] == _text().earnings.splitlines()[0]
    assert len(wide.earnings.splitlines()[0]) == MAX_LINE_WIDTH
