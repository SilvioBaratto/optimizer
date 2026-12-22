"""The text of the CAL screen, built from stored calendar windows without a terminal.

``build_cal_page`` turns a ``CalendarView`` and what the user chose into the header, the
status line, the table and the tickers that can be clicked. It is pure, so the windows,
the columns of each calendar, the paging, the cap sentence, the empty window, what a
missing value prints and that stored text stays literal are decided here; the view test
only checks that the lines reach the screen.
"""

from __future__ import annotations

import datetime as dt
import re
from decimal import Decimal

import pytest
from _stored_fakes import make_calendar, make_empty_calendar
from portopt_db.stored_views import (
    CALENDAR_MAX_DAYS,
    CALENDAR_ROW_LIMIT,
    CalendarKind,
    EarningsCalendarRow,
    EconomicCalendarRow,
    IpoCalendarRow,
    SplitCalendarRow,
)

from fund.tui._views.cal_model import (
    CALENDARS,
    PAGER_CONTROLS_WIDTH,
    CalPage,
    CalState,
    Window,
    build_cal_page,
    kind_chip_text,
    lookup_failed,
    not_in_universe,
    read_message,
    window_chip_text,
    window_dates,
)
from fund.tui._views.list_paging import PAGE_SIZE
from fund.tui._views.stored_text import CURSOR_WIDTH, LINE_WIDTH, MAX_LINE_WIDTH

_UTC = dt.timezone.utc
_TODAY = dt.date(2026, 12, 12)
# Four hours after the stamp of ``make_calendar``, on the day the stamp was made.
_NOW = dt.datetime(2026, 12, 12, 11, 0, tzinfo=_UTC)
_FIVE_DAYS_LATER = dt.datetime(2026, 12, 17, 7, 0, tzinfo=_UTC)
_ELEVEN_DAYS_LATER = dt.datetime(2026, 12, 23, 7, 0, tzinfo=_UTC)
_DAY = dt.date(2026, 12, 14)
_START = dt.date(2026, 12, 14)
_END = dt.date(2026, 12, 20)
_GAP = re.compile(r"\s{2,}")
_COMPACT = 80
_WIDE = 188
_ECONOMIC_ROWS_ABOVE_THE_CAP = 2_100
_ECONOMIC_TOTAL_WITH_FIVE_DIGITS = 12_345
_HOSTILE_TEXT_CHARS = 200
_LONG_COMPANY_REPEATS = 10


def _page(
    view=None,
    state: CalState | None = None,
    width: int = LINE_WIDTH,
    now: dt.datetime = _NOW,
) -> CalPage:
    shown = make_calendar() if view is None else view
    return build_cal_page(shown, state or CalState(shown.kind), width, now)


def _headings(page: CalPage) -> list[str]:
    heading = page.table.splitlines()[0]
    return _GAP.split(heading.strip())


def _cells(page: CalPage) -> list[list[str]]:
    """The cells of each table row, the mark column and the heading line cut off."""
    return [
        _GAP.split(line[CURSOR_WIDTH:].strip()) for line in page.table.splitlines()[1:]
    ]


def _earnings(count: int) -> tuple[EarningsCalendarRow, ...]:
    return tuple(
        EarningsCalendarRow(
            _START + dt.timedelta(days=number % 7),
            f"T{number:04d}",
            f"Company {number}",
            Decimal("1.5"),
            None,
            None,
        )
        for number in range(count)
    )


def _economic(count: int) -> tuple[EconomicCalendarRow, ...]:
    return tuple(
        EconomicCalendarRow(_START, "US", f"Release {number}", None, "3.1%")
        for number in range(count)
    )


# --- the windows ------------------------------------------------------------------


def test_the_windows_are_the_next_week_the_next_month_and_the_past_week() -> None:
    assert window_dates(Window.NEXT_7, _TODAY) == (
        dt.date(2026, 12, 12),
        dt.date(2026, 12, 19),
    )
    assert window_dates(Window.NEXT_30, _TODAY) == (
        dt.date(2026, 12, 12),
        dt.date(2027, 1, 11),
    )
    assert window_dates(Window.PAST_7, _TODAY) == (
        dt.date(2026, 12, 5),
        dt.date(2026, 12, 12),
    )


@pytest.mark.parametrize("window", list(Window))
@pytest.mark.parametrize("today", [dt.date(2026, 12, 12), dt.date(2028, 2, 29)])
def test_no_window_is_wider_than_the_reader_allows(
    window: Window, today: dt.date
) -> None:
    start, end = window_dates(window, today)

    assert start <= end
    assert (end - start).days <= CALENDAR_MAX_DAYS


def test_the_window_labels_are_the_words_the_header_and_the_chips_use() -> None:
    assert [window.value for window in Window] == [
        "next 7 days",
        "next 30 days",
        "past 7 days",
    ]


# --- what the user chose --------------------------------------------------------


def test_the_state_starts_on_the_coming_earnings() -> None:
    state = CalState()

    assert (state.kind, state.window, state.page, state.row) == (
        CalendarKind.EARNINGS,
        Window.NEXT_7,
        0,
        0,
    )


def test_a_new_calendar_or_window_goes_back_to_the_first_row() -> None:
    state = CalState(CalendarKind.IPO, Window.NEXT_30, page=3, row=7)

    assert state.with_kind(CalendarKind.SPLITS) == CalState(
        CalendarKind.SPLITS, Window.NEXT_30
    )
    assert state.with_window(Window.PAST_7) == CalState(CalendarKind.IPO, Window.PAST_7)


def test_the_window_key_cycles_through_the_three_windows_and_wraps() -> None:
    state = CalState(CalendarKind.ECONOMIC, page=2)

    seen = [state.window]
    for _ in range(len(Window)):
        state = state.next_window()
        seen.append(state.window)

    assert seen == [Window.NEXT_7, Window.NEXT_30, Window.PAST_7, Window.NEXT_7]
    assert state.kind is CalendarKind.ECONOMIC
    assert (state.page, state.row) == (0, 0)


def test_a_page_turn_keeps_the_choices_and_starts_on_the_first_row() -> None:
    state = CalState(CalendarKind.IPO, Window.PAST_7, row=4).with_page(2)

    assert state == CalState(CalendarKind.IPO, Window.PAST_7, page=2, row=0)
    assert state.with_row(5).row == 5


def test_the_four_calendars_are_the_chips_one_to_four() -> None:
    assert CALENDARS == (
        CalendarKind.EARNINGS,
        CalendarKind.IPO,
        CalendarKind.SPLITS,
        CalendarKind.ECONOMIC,
    )


def test_a_chip_names_its_key_and_marks_the_choice_in_its_text() -> None:
    assert kind_chip_text(1, CalendarKind.EARNINGS, chosen=True) == "● 1 Earnings"
    assert kind_chip_text(2, CalendarKind.IPO, chosen=False) == "  2 IPO"
    assert kind_chip_text(4, CalendarKind.ECONOMIC, chosen=False) == "  4 Economic"
    assert window_chip_text(Window.NEXT_30, chosen=True) == "● next 30 days"
    assert window_chip_text(Window.PAST_7, chosen=False) == "  past 7 days"


# --- the sentences ------------------------------------------------------------------


def test_a_failed_read_is_one_plain_sentence_with_no_cause_in_it() -> None:
    assert read_message(held=False, failed=True) == (
        "could not read the calendar; press Reload (r)"
    )
    assert read_message(held=True, failed=True) == (
        "could not read the calendar; press Reload (r)"
    )


def test_rows_being_read_are_announced_and_rows_on_hand_need_no_word() -> None:
    assert read_message(held=False, failed=False) == "reading the calendar…"
    assert read_message(held=True, failed=False) == ""


def test_a_ticker_outside_the_universe_is_named_and_stays_literal() -> None:
    assert not_in_universe("ZZZZ") == "ZZZZ is not in the universe"
    assert not_in_universe("[b]X\x1b[2J") == "[b]X[2J is not in the universe"


def test_a_failed_check_of_a_ticker_names_no_cause() -> None:
    assert lookup_failed("AAPL") == "could not look up AAPL; click it again"


def test_control_characters_in_a_ticker_do_not_split_the_sentence() -> None:
    hostile = "A\x1b\x07\n\tB"

    assert not_in_universe(hostile) == "A B is not in the universe"
    assert lookup_failed(hostile) == "could not look up A B; click it again"


# --- the header ---------------------------------------------------------------------


def test_the_header_names_the_calendar_the_window_and_the_age_of_the_rows() -> None:
    page = _page(make_calendar())

    assert page.header == "CAL  Earnings  next 7 days  updated 2026-12-12  age 4 h"


@pytest.mark.parametrize(
    ("kind", "label"),
    [
        (CalendarKind.EARNINGS, "Earnings"),
        (CalendarKind.IPO, "IPO"),
        (CalendarKind.SPLITS, "Splits"),
        (CalendarKind.ECONOMIC, "Economic"),
    ],
)
def test_the_header_carries_the_label_of_each_calendar(
    kind: CalendarKind, label: str
) -> None:
    page = _page(make_calendar(kind), CalState(kind, Window.PAST_7))

    assert page.header.startswith(f"CAL  {label}  past 7 days  updated 2026-12-12")


def test_calendar_rows_are_stale_only_after_ten_days_not_four() -> None:
    view = make_calendar()

    five = _page(view, now=_FIVE_DAYS_LATER).header
    eleven = _page(view, now=_ELEVEN_DAYS_LATER).header

    assert "stale" not in five
    assert "age 5.0 d" in five
    assert "stale, age 11.0 d" in eleven


def test_the_stamp_is_the_newest_one_of_the_window_rows() -> None:
    view = make_calendar(updated_at=dt.datetime(2026, 12, 9, 7, 0))

    header = _page(view).header

    assert "updated 2026-12-09" in header


def test_an_empty_window_says_no_rows_instead_of_a_stamp() -> None:
    page = _page(make_empty_calendar(CalendarKind.IPO, _START, _END))

    assert page.header == "CAL  IPO  next 7 days  no rows"


def test_a_window_with_rows_but_no_stamp_says_the_stamp_is_unknown() -> None:
    page = _page(make_calendar(updated_at=None))

    assert "updated -" in page.header
    assert "stale, age unknown" in page.header


# --- the columns of each calendar -----------------------------------------------


@pytest.mark.parametrize("width", [LINE_WIDTH, _COMPACT, _WIDE])
@pytest.mark.parametrize(
    ("kind", "headings"),
    [
        (
            CalendarKind.EARNINGS,
            ["date", "ticker", "company", "estimate", "actual", "surprise"],
        ),
        (CalendarKind.IPO, ["date", "ticker", "company", "exchange", "currency"]),
        (CalendarKind.SPLITS, ["date", "ticker", "company", "ratio"]),
        (CalendarKind.ECONOMIC, ["date", "country", "event", "actual", "prior"]),
    ],
)
def test_each_calendar_keeps_all_its_columns_at_every_width(
    kind: CalendarKind, headings: list[str], width: int
) -> None:
    page = _page(make_calendar(kind), width=width)

    assert _headings(page) == headings


def test_an_earnings_row_spells_its_figures_per_share_and_its_surprise_in_percent() -> (
    None
):
    row = EarningsCalendarRow(
        _DAY, "AAPL", "Apple Inc.", Decimal("1.5"), Decimal("1.6"), Decimal("6.67")
    )

    page = _page(make_calendar(rows=(row,)))

    assert _cells(page) == [
        ["2026-12-14", "AAPL", "Apple Inc.", "1.50", "1.60", "6.7%"]
    ]


def test_the_earnings_title_says_the_eps_currency_is_not_stored() -> None:
    page = _page(make_calendar())

    assert page.title.startswith("─ Earnings 2026-12-14 to 2026-12-20")
    assert "EPS currency not stored" in page.title


@pytest.mark.parametrize(
    "kind", [CalendarKind.IPO, CalendarKind.SPLITS, CalendarKind.ECONOMIC]
)
def test_the_other_titles_name_the_window_and_make_no_claim_about_a_currency(
    kind: CalendarKind,
) -> None:
    page = _page(make_calendar(kind))

    assert "2026-12-14 to 2026-12-20" in page.title
    assert "currency" not in page.title


def test_an_ipo_row_shows_its_exchange_and_its_currency_as_stored() -> None:
    row = IpoCalendarRow(_DAY, "NEWCO", "NewCo Holdings", "NASDAQ", "USD")

    page = _page(make_calendar(CalendarKind.IPO, rows=(row,)))

    assert _cells(page) == [["2026-12-14", "NEWCO", "NewCo Holdings", "NASDAQ", "USD"]]


def test_a_split_row_shows_the_ratio_text_as_stored() -> None:
    row = SplitCalendarRow(_DAY, "NVDA", "NVIDIA Corp.", "10:1")

    page = _page(make_calendar(CalendarKind.SPLITS, rows=(row,)))

    assert _cells(page) == [["2026-12-14", "NVDA", "NVIDIA Corp.", "10:1"]]


def test_an_economic_row_shows_its_actual_and_prior_as_stored_text() -> None:
    row = EconomicCalendarRow(_DAY, "US", "Nonfarm Payrolls", "225K", "-12.5%")

    page = _page(make_calendar(CalendarKind.ECONOMIC, rows=(row,)))

    assert _cells(page) == [["2026-12-14", "US", "Nonfarm Payrolls", "225K", "-12.5%"]]


# --- missing values -------------------------------------------------------------------


def test_every_missing_value_prints_a_dash_never_none_or_nan() -> None:
    earnings = EarningsCalendarRow(None, "AAPL", None, None, None, None)
    ipo = IpoCalendarRow(None, "NEWCO", None, None, None)
    split = SplitCalendarRow(None, "NVDA", None, None)
    economic = EconomicCalendarRow(None, "US", "CPI", None, None)

    pages = [
        _page(make_calendar(CalendarKind.EARNINGS, rows=(earnings,))),
        _page(make_calendar(CalendarKind.IPO, rows=(ipo,))),
        _page(make_calendar(CalendarKind.SPLITS, rows=(split,))),
        _page(make_calendar(CalendarKind.ECONOMIC, rows=(economic,))),
    ]

    assert _cells(pages[0]) == [["-", "AAPL", "-", "-", "-", "-"]]
    assert _cells(pages[1]) == [["-", "NEWCO", "-", "-", "-"]]
    assert _cells(pages[2]) == [["-", "NVDA", "-", "-"]]
    assert _cells(pages[3]) == [["-", "US", "CPI", "-", "-"]]
    for page in pages:
        assert "None" not in page.table
        assert "nan" not in page.table.lower()


# --- the tickers ----------------------------------------------------------------


def test_the_tickers_of_the_page_are_the_stored_symbols_in_row_order() -> None:
    rows = (
        EarningsCalendarRow(_DAY, "AAPL", "Apple", None, None, None),
        EarningsCalendarRow(_DAY, "brk-b", "Berkshire", None, None, None),
    )

    page = _page(make_calendar(rows=rows, total=2))

    assert page.tickers == ("AAPL", "brk-b")


def test_a_blank_ticker_cannot_be_clicked() -> None:
    row = EarningsCalendarRow(_DAY, "   ", "Nameless", None, None, None)

    page = _page(make_calendar(rows=(row,)))

    assert page.tickers == (None,)


def test_an_economic_row_names_no_ticker() -> None:
    page = _page(make_calendar(CalendarKind.ECONOMIC, rows=_economic(3), total=3))

    assert page.tickers == (None, None, None)


def test_the_tickers_follow_the_page_that_is_shown() -> None:
    view = make_calendar(rows=_earnings(60), total=60)

    first = _page(view, CalState(page=0))
    last = _page(view, CalState(page=2))

    assert first.tickers[0] == "T0000"
    assert last.tickers == tuple(f"T{number:04d}" for number in range(50, 60))


# --- paging and the cap ---------------------------------------------------------


def test_rows_are_shown_twenty_five_to_a_page_with_their_position() -> None:
    view = make_calendar(rows=_earnings(450), total=450)

    first = _page(view)
    second = _page(view, CalState(page=1))
    last = _page(view, CalState(page=17))

    assert (first.page, first.pages, first.rows) == (0, 18, PAGE_SIZE)
    assert first.status == "showing 1-25 of 450"
    assert second.status == "showing 26-50 of 450"
    assert (last.page, last.rows) == (17, PAGE_SIZE)
    assert last.status == "showing 426-450 of 450"


def test_a_last_page_with_fewer_rows_says_where_it_ends() -> None:
    view = make_calendar(rows=_earnings(30), total=30)

    page = _page(view, CalState(page=1))

    assert page.rows == 5
    assert page.status == "showing 26-30 of 30"


@pytest.mark.parametrize(("asked", "expected"), [(-3, 0), (99, 1)])
def test_a_page_outside_the_rows_is_pulled_to_the_nearest_one(
    asked: int, expected: int
) -> None:
    view = make_calendar(rows=_earnings(30), total=30)

    page = _page(view, CalState(page=asked))

    assert page.page == expected


def test_a_window_above_the_cap_says_how_many_rows_it_holds_and_to_narrow_it() -> None:
    view = make_calendar(
        CalendarKind.ECONOMIC,
        rows=_economic(CALENDAR_ROW_LIMIT),
        total=_ECONOMIC_ROWS_ABOVE_THE_CAP,
    )

    page = _page(view)

    assert page.status == "first 2,000 of 2,100; narrow window  rows 1-25"
    assert page.pages == CALENDAR_ROW_LIMIT // PAGE_SIZE
    assert page.rows == PAGE_SIZE


def test_the_cap_sentence_still_says_which_loaded_rows_are_on_screen() -> None:
    view = make_calendar(
        CalendarKind.ECONOMIC,
        rows=_economic(CALENDAR_ROW_LIMIT),
        total=_ECONOMIC_ROWS_ABOVE_THE_CAP,
    )

    page = _page(view, CalState(CalendarKind.ECONOMIC, page=1))

    assert page.status == "first 2,000 of 2,100; narrow window  rows 26-50"


@pytest.mark.parametrize("page_number", [0, 1, 3, 4, 40, 79])
def test_the_cap_sentence_fits_the_pager_on_every_page_at_80_columns(
    page_number: int,
) -> None:
    view = make_calendar(
        CalendarKind.ECONOMIC,
        rows=_economic(CALENDAR_ROW_LIMIT),
        total=_ECONOMIC_TOTAL_WITH_FIVE_DIGITS,
    )

    page = _page(view, CalState(CalendarKind.ECONOMIC, page=page_number))

    first = page_number * PAGE_SIZE + 1
    assert len(page.status) <= LINE_WIDTH - PAGER_CONTROLS_WIDTH
    assert page.status.endswith(f"rows {first}-{first + PAGE_SIZE - 1}")
    assert "2,000 of 12,345" in page.status


def test_the_cap_sentence_gives_up_the_advice_before_it_wraps() -> None:
    view = make_calendar(
        CalendarKind.ECONOMIC,
        rows=_economic(CALENDAR_ROW_LIMIT),
        total=_ECONOMIC_ROWS_ABOVE_THE_CAP,
    )

    narrow = _page(view, CalState(CalendarKind.ECONOMIC, page=4), LINE_WIDTH)
    wide = _page(view, CalState(CalendarKind.ECONOMIC, page=4), MAX_LINE_WIDTH)

    assert narrow.status == "first 2,000 of 2,100  rows 101-125"
    assert wide.status == "first 2,000 of 2,100; narrow window  rows 101-125"


def test_a_window_that_fits_the_cap_exactly_makes_no_cap_sentence() -> None:
    view = make_calendar(
        CalendarKind.ECONOMIC,
        rows=_economic(CALENDAR_ROW_LIMIT),
        total=CALENDAR_ROW_LIMIT,
    )

    page = _page(view)

    assert page.status == "showing 1-25 of 2,000"
    assert "narrow" not in page.status


# --- the empty window -----------------------------------------------------------


@pytest.mark.parametrize(
    ("kind", "sentence"),
    [
        (CalendarKind.EARNINGS, "no earnings between 2026-12-14 and 2026-12-20"),
        (CalendarKind.IPO, "no IPOs between 2026-12-14 and 2026-12-20"),
        (CalendarKind.SPLITS, "no splits between 2026-12-14 and 2026-12-20"),
        (CalendarKind.ECONOMIC, "no economic events between 2026-12-14 and 2026-12-20"),
    ],
)
def test_an_empty_window_says_which_calendar_and_which_days_have_no_rows(
    kind: CalendarKind, sentence: str
) -> None:
    page = _page(make_empty_calendar(kind, _START, _END))

    assert page.table == sentence
    assert page.status == ""
    assert page.title == ""
    assert page.tickers == ()
    assert (page.page, page.pages, page.rows) == (0, 1, 0)


# --- text from the database -----------------------------------------------------


def test_markup_and_terminal_escapes_in_stored_text_stay_literal_and_clean() -> None:
    row = EarningsCalendarRow(
        _DAY, "[b]X[/b]", "[red]Evil\x1b[2J\nCo\x9b[/]", None, None, None
    )

    page = _page(make_calendar(rows=(row,)))

    assert "[b]X[/b]" in page.table
    assert "[red]Evil[2J Co[/]" in page.table
    assert not any(mark in page.table for mark in "\x1b\x9b")
    assert len(page.table.splitlines()) == 2


def test_a_long_company_name_is_cut_with_an_ellipsis_and_a_figure_is_not() -> None:
    row = EarningsCalendarRow(
        _DAY,
        "AAPL",
        "A very long company name " * _LONG_COMPANY_REPEATS,
        Decimal("123456.78"),
        None,
        None,
    )

    page = _page(make_calendar(rows=(row,)))

    line = page.table.splitlines()[1]
    assert len(line) <= LINE_WIDTH
    assert "…" in line
    assert "123456.78" in line


@pytest.mark.parametrize("width", [LINE_WIDTH, _COMPACT, 100, _WIDE])
@pytest.mark.parametrize("kind", list(CalendarKind))
def test_no_line_outgrows_the_width_it_was_laid_out_for(
    kind: CalendarKind, width: int
) -> None:
    long = "N" * _HOSTILE_TEXT_CHARS
    rows = {
        CalendarKind.EARNINGS: (
            EarningsCalendarRow(_DAY, "T" * 40, long, None, None, None),
        ),
        CalendarKind.IPO: (IpoCalendarRow(_DAY, "T" * 40, long, "E" * 90, "C" * 50),),
        CalendarKind.SPLITS: (SplitCalendarRow(_DAY, "T" * 40, long, "R" * 90),),
        CalendarKind.ECONOMIC: (
            EconomicCalendarRow(_DAY, "C" * 90, long, "A" * 90, "P" * 90),
        ),
    }[kind]

    page = _page(make_calendar(kind, rows=rows), width=width)

    limit = min(width, MAX_LINE_WIDTH)
    for text in (page.header, page.title, *page.table.splitlines()):
        assert len(text) <= limit, text


# --- the cursor -----------------------------------------------------------------


def test_the_cursor_row_carries_the_mark_and_no_other_row_does() -> None:
    view = make_calendar(rows=_earnings(5), total=5)

    page = _page(view, CalState(row=2))

    marked = [line for line in page.table.splitlines() if line.startswith("▸")]
    assert len(marked) == 1
    assert "T0002" in marked[0]
    assert page.row == 2


@pytest.mark.parametrize(("asked", "expected"), [(-4, 0), (9, 4)])
def test_a_cursor_outside_the_page_is_pulled_to_the_nearest_row(
    asked: int, expected: int
) -> None:
    view = make_calendar(rows=_earnings(5), total=5)

    page = _page(view, CalState(row=asked))

    assert page.row == expected
