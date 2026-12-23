"""The text of the OMON screen, built from a stored options snapshot without a terminal.

``ladder`` pairs the calls and puts of one expiry by strike, ``expiry_summary`` adds the
volume and open interest of each side, ``options_header`` builds the pinned header and
``OmonState`` moves through the expiries. All are pure, so how a figure is spelled,
which columns survive a narrow panel and that no line outgrows it are decided here; the
view test only checks that the lines reach the screen.
"""

from __future__ import annotations

import datetime as dt
from decimal import Decimal

import pytest
from _stored_fakes import (
    FAR_EXPIRY,
    NEAR_EXPIRY,
    OPTIONS_AS_OF,
    make_option_contract,
    make_options,
    make_options_expiry,
)
from portopt_db.stored_views import ExpiryCount

from fund.tui._views.omon_model import (
    EXPIRY_CHIPS,
    SIDE_HEADINGS,
    ExpirySummary,
    OmonState,
    chip_text,
    expiry_summary,
    ladder,
    more_label,
    nearest_index,
    options_header,
    pager_status,
    price_unit,
    selected_expiry,
    stored_contracts,
    summary_text,
)
from fund.tui._views.stored_text import LINE_WIDTH, MAX_LINE_WIDTH

_UTC = dt.timezone.utc
# A day and a half after the snapshot date of ``make_options``.
_NOW = dt.datetime(2026, 12, 12, 11, 0, tzinfo=_UTC)
_ELEVEN_DAYS_LATER = dt.datetime(2026, 12, 22, 11, 0, tzinfo=_UTC)
_EIGHT_DAYS = dt.timedelta(days=8)
_WIDTH_STEP = 5
_LONG_SYMBOL_CHARS = 40
_BIG_COUNT = 9_999_999
_CAPPED_CONTRACTS = 1000
_STORED_CONTRACTS = 3026


def _call(strike: str, **overrides):
    fields = {
        "strike": Decimal(strike),
        "option_type": "call",
        "contract_symbol": f"C{strike}",
        **overrides,
    }
    return make_option_contract(**fields)


def _put(strike: str, **overrides):
    fields = {
        "strike": Decimal(strike),
        "option_type": "put",
        "contract_symbol": f"P{strike}",
        **overrides,
    }
    return make_option_contract(**fields)


def _expiries(count: int) -> tuple[ExpiryCount, ...]:
    return tuple(
        ExpiryCount(NEAR_EXPIRY + dt.timedelta(days=7 * number), 10)
        for number in range(count)
    )


def _lines(text: str) -> list[str]:
    return text.splitlines()


def _row_of(contracts, strike: str, width: int = MAX_LINE_WIDTH) -> str:
    """The ladder line whose strike column reads ``strike``."""
    rows = _lines(ladder(contracts, width).rows)
    return next(line for line in rows if f"{Decimal(strike):.2f}" in line.split())


def _sample() -> tuple:
    return tuple(
        contract
        for strike in ("95", "100", "105")
        for contract in (_call(strike), _put(strike))
    )


# --- pairing the two sides ------------------------------------------------------------


def test_a_call_and_a_put_at_one_strike_share_a_line() -> None:
    contracts = (_call("100", bid=Decimal("1.10")), _put("100", bid=Decimal("2.20")))

    rows = _lines(ladder(contracts, MAX_LINE_WIDTH).rows)

    assert len(rows) == 1
    assert "1.10" in rows[0]
    assert "2.20" in rows[0]


def test_a_strike_with_a_call_only_leaves_the_put_side_blank() -> None:
    contracts = (_call("90"), _put("90"), _call("100"), _put("110"))

    line = _row_of(contracts, "100")

    assert line.rstrip().endswith("100.00")


def test_a_strike_with_a_put_only_leaves_the_call_side_blank() -> None:
    contracts = (_call("90"), _put("90"), _call("100"), _put("110"))

    line = _row_of(contracts, "110")

    assert line.startswith(" ")
    assert line.strip().startswith("110.00")
    assert "2.50" in line.split()


def test_the_strikes_are_listed_in_ascending_order_whatever_the_input_order() -> None:
    contracts = (_put("110"), _call("90"), _call("100"), _put("90"))

    rows = _lines(ladder(contracts, MAX_LINE_WIDTH).rows)

    strikes = ("90.00", "100.00", "110.00")
    order = [next(token for token in strikes if token in row.split()) for row in rows]
    assert order == list(strikes)


def test_two_contracts_of_one_side_at_one_strike_keep_their_own_lines() -> None:
    contracts = (
        _call("100", bid=Decimal("1.10")),
        _call("100", bid=Decimal("1.30"), contract_symbol="AAPL7C"),
        _put("100", bid=Decimal("2.20")),
    )

    text = ladder(contracts, MAX_LINE_WIDTH)
    rows = _lines(text.rows)

    assert len(rows) == 2
    assert "1.10" in rows[0]
    assert "2.20" in rows[0]
    assert "1.30" in rows[1]
    assert text.strikes == 2


def test_a_contract_with_no_strike_gets_a_line_of_its_own_after_the_others() -> None:
    contracts = (_call("100"), make_option_contract(strike=None, bid=Decimal("9.99")))

    rows = _lines(ladder(contracts, MAX_LINE_WIDTH).rows)

    assert len(rows) == 2
    assert "9.99" in rows[1]
    assert rows[1].rstrip().split()[-1] == "-"


def test_a_non_finite_strike_is_treated_as_a_missing_one() -> None:
    contracts = (_call("100"), make_option_contract(strike=Decimal("NaN")))

    rows = _lines(ladder(contracts, MAX_LINE_WIDTH).rows)

    assert len(rows) == 2
    assert rows[1].rstrip().endswith("-")


def test_a_contract_that_is_neither_a_call_nor_a_put_is_left_out() -> None:
    contracts = (_call("100"), make_option_contract(option_type="straddle"))

    assert ladder(contracts, MAX_LINE_WIDTH).strikes == 1


def test_no_contracts_say_so_and_have_no_heading() -> None:
    text = ladder((), MAX_LINE_WIDTH)

    assert text.rows == "no contracts stored for this expiry"
    assert text.head == ""
    assert text.columns == ()
    assert text.strikes == 0


def test_the_heading_names_the_two_sides_over_their_columns() -> None:
    head = _lines(ladder((_call("100"), _put("100")), MAX_LINE_WIDTH).head)

    band, headings = head
    assert band.index("calls") < band.index("puts")
    assert band.index("puts") == headings.index("strike") + len("strike") + 2
    assert headings.split().count("bid") == 2


def test_the_heading_names_the_unit_of_the_prices_over_the_strike_column() -> None:
    both = (_call("100"), _put("100"))

    band, headings = _lines(ladder(both, LINE_WIDTH, "USD").head)

    assert band.split() == ["calls", "USD", "puts"]
    assert band.index("USD") + len("USD") == headings.index("strike") + len("strike")
    assert len(band) <= LINE_WIDTH


def test_the_heading_has_no_unit_when_the_caller_names_none() -> None:
    band = _lines(ladder((_call("100"), _put("100")), LINE_WIDTH).head)[0]

    assert band.split() == ["calls", "puts"]


@pytest.mark.parametrize(
    ("currency", "unit"),
    [
        ("USD", "USD"),
        ("GBp", "pence"),
        ("ZAc", "cents"),
        (None, "no currency"),
        ("US\x1b[2J\x07D", "US[2JD"),
    ],
)
def test_the_unit_of_the_prices_is_the_currency_label_or_says_there_is_none(
    currency: str | None, unit: str
) -> None:
    assert price_unit(currency) == unit


def test_a_unit_too_long_for_the_room_over_the_strike_is_cut_not_overflowed() -> None:
    both = (_call("100"), _put("100"))

    band, headings = _lines(ladder(both, LINE_WIDTH, "x" * _LONG_SYMBOL_CHARS).head)

    assert "…" in band
    assert band.split()[-1] == "puts"
    assert band.index("puts") == headings.index("strike") + len("strike") + 2


# --- what each cell prints ------------------------------------------------------------


def test_a_missing_bid_and_volume_print_a_dash() -> None:
    line = _row_of((_call("100", bid=None, volume=None),), "100")

    assert line.split()[:4] == ["-", "2.60", "-", "4,500"]


def test_prices_have_two_decimals_and_counts_a_thousands_separator() -> None:
    line = _row_of(
        (_call("100", bid=Decimal("0.5"), ask=Decimal("0.55"), volume=1234567),), "100"
    )

    assert line.split()[:3] == ["0.50", "0.55", "1,234,567"]


def test_an_implied_volatility_of_13_875_prints_as_1387_5_percent() -> None:
    line = _row_of((_call("100", implied_volatility=Decimal("13.875")),), "100")

    assert "1387.5%" in line.split()


def test_a_fractional_implied_volatility_prints_as_a_percent() -> None:
    line = _row_of((_call("100", implied_volatility=Decimal("0.3")),), "100")

    assert "30.0%" in line.split()


def test_a_missing_implied_volatility_and_last_price_print_a_dash() -> None:
    line = _row_of((_call("100", implied_volatility=None, last_price=None),), "100")

    assert line.split()[4:6] == ["-", "-"]


def test_the_in_the_money_mark_is_a_star_and_a_contract_out_of_it_has_none() -> None:
    inside = _row_of((_call("100", in_the_money=True),), "100").split()
    outside = _row_of((_call("100", in_the_money=False),), "100").split()
    unknown = _row_of((_call("100", in_the_money=None),), "100").split()

    assert inside[-2:] == ["*", "100.00"]
    assert outside[-1] == "100.00"
    assert "*" not in outside
    assert unknown[-2:] == ["-", "100.00"]


# --- the columns that fit -------------------------------------------------------------


def test_the_full_set_of_columns_shows_at_the_widest_line() -> None:
    text = ladder(_sample(), MAX_LINE_WIDTH)

    assert text.columns == SIDE_HEADINGS
    assert text.columns == ("bid", "ask", "vol", "oi", "iv", "last", "itm")


def test_a_narrow_line_drops_the_last_columns_first() -> None:
    text = ladder(_sample(), LINE_WIDTH)

    assert text.columns == SIDE_HEADINGS[: len(text.columns)]
    assert 2 <= len(text.columns) < len(SIDE_HEADINGS)
    assert text.columns[:2] == ("bid", "ask")


@pytest.mark.parametrize("width", range(LINE_WIDTH, MAX_LINE_WIDTH + 1, _WIDTH_STEP))
def test_no_line_outgrows_the_width_and_the_columns_only_grow_with_it(
    width: int,
) -> None:
    text = ladder(_sample(), width)
    wider = ladder(_sample(), width + _WIDTH_STEP)

    lines = [*_lines(text.head), *_lines(text.rows)]
    assert max(len(line) for line in lines) <= width
    assert text.columns == SIDE_HEADINGS[: len(text.columns)]
    assert len(wider.columns) >= len(text.columns)


def test_a_width_outside_the_screens_bounds_is_brought_inside_them() -> None:
    assert ladder(_sample(), 10).columns == ladder(_sample(), LINE_WIDTH).columns
    assert ladder(_sample(), 900).columns == ladder(_sample(), MAX_LINE_WIDTH).columns


# --- the totals and the put to call ratios --------------------------------------------


def test_the_summary_adds_volume_and_open_interest_by_side() -> None:
    contracts = (
        _call("100", volume=100, open_interest=1000),
        _call("105", volume=50, open_interest=500),
        _put("100", volume=75, open_interest=2000),
    )

    summary = expiry_summary(contracts)

    assert summary == ExpirySummary(
        contracts=3,
        call_volume=150,
        put_volume=75,
        call_open_interest=1500,
        put_open_interest=2000,
        put_call_volume=Decimal(75) / Decimal(150),
        put_call_open_interest=Decimal(2000) / Decimal(1500),
    )


def test_a_missing_figure_is_left_out_of_a_total_and_no_figure_at_all_gives_none() -> (
    None
):
    contracts = (
        _call("100", volume=None, open_interest=None),
        _call("105", volume=10, open_interest=None),
        _put("100", volume=None, open_interest=None),
    )

    summary = expiry_summary(contracts)

    assert summary.call_volume == 10
    assert summary.put_volume is None
    assert summary.call_open_interest is None
    assert summary.put_call_volume is None
    assert summary.put_call_open_interest is None


def test_a_ratio_over_a_call_volume_of_zero_is_not_given() -> None:
    contracts = (_call("100", volume=0), _put("100", volume=5))

    summary = expiry_summary(contracts)

    assert summary.call_volume == 0
    assert summary.put_call_volume is None


def test_a_put_volume_of_zero_over_calls_is_a_ratio_of_zero() -> None:
    contracts = (_call("100", volume=40), _put("100", volume=0))

    assert expiry_summary(contracts).put_call_volume == Decimal(0)


def test_the_summary_of_no_contracts_has_nothing_to_add() -> None:
    assert expiry_summary(()) == ExpirySummary(0, None, None, None, None, None, None)


def test_the_summary_text_has_the_expiry_the_counts_and_the_ratios() -> None:
    contracts = (
        _call("100", volume=150, open_interest=1500),
        _put("100", volume=75, open_interest=3000),
    )

    lines = _lines(summary_text(NEAR_EXPIRY, expiry_summary(contracts), None))

    assert lines[0].split() == [
        "expiry",
        "2026-12-18",
        "2",
        "contracts",
        "calls",
        "puts",
        "put/call",
    ]
    assert lines[1].split() == ["volume", "150", "75", "0.50"]
    assert lines[2].split() == ["open", "interest", "1,500", "3,000", "2.00"]


def test_a_ratio_with_no_denominator_prints_a_dash_in_the_text() -> None:
    contracts = (
        _call("100", volume=0, open_interest=None),
        _put("100", volume=5, open_interest=None),
    )

    lines = _lines(summary_text(NEAR_EXPIRY, expiry_summary(contracts), None))

    assert lines[1].split() == ["volume", "0", "5", "-"]
    assert lines[2].split() == ["open", "interest", "-", "-", "-"]


def test_one_contract_is_not_spelled_in_the_plural() -> None:
    text = summary_text(NEAR_EXPIRY, expiry_summary((_call("100"),)), None)

    assert "1 contract" in text
    assert "contracts" not in text


def test_a_capped_expiry_says_how_many_of_the_stored_contracts_it_holds() -> None:
    summary = ExpirySummary(
        _CAPPED_CONTRACTS, 5, 6, 7, 8, Decimal("1.2"), Decimal("1.14")
    )

    text = summary_text(NEAR_EXPIRY, summary, _STORED_CONTRACTS)

    assert "1,000 of 3,026 contracts" in _lines(text)[0]


def test_the_summary_text_never_outgrows_the_width() -> None:
    summary = ExpirySummary(
        _CAPPED_CONTRACTS,
        _BIG_COUNT,
        _BIG_COUNT,
        _BIG_COUNT,
        _BIG_COUNT,
        Decimal("1.2"),
        Decimal("1.2"),
    )

    text = summary_text(NEAR_EXPIRY, summary, _STORED_CONTRACTS, LINE_WIDTH)

    assert max(len(line) for line in _lines(text)) <= LINE_WIDTH


# --- the header -----------------------------------------------------------------------


def test_the_header_follows_its_siblings_name_stamp_and_age() -> None:
    header = options_header("AAPL", "Apple Inc.", OPTIONS_AS_OF, _NOW)

    assert header == "OMON AAPL  Apple Inc.  snapshot 2026-12-11  age 1.5 d"


def test_the_header_carries_no_unit_which_sits_over_the_strike_column() -> None:
    header = options_header("VOD.L", "Vodafone", OPTIONS_AS_OF, _NOW)

    assert "pence" not in header
    assert "currency" not in header


def test_a_snapshot_eleven_days_old_is_stale() -> None:
    header = options_header("AAPL", "Apple Inc.", OPTIONS_AS_OF, _ELEVEN_DAYS_LATER)

    assert header.endswith("snapshot 2026-12-11  stale, age 11.5 d")


def test_a_snapshot_nine_days_old_is_not_stale() -> None:
    header = options_header("AAPL", "Apple Inc.", OPTIONS_AS_OF, _NOW + _EIGHT_DAYS)

    assert "stale" not in header
    assert header.endswith("age 9.5 d")


def test_a_symbol_with_markup_and_an_escape_is_drawn_literally_and_clean() -> None:
    header = options_header("[red]X\x1b[2J[/]", "Apple Inc.", OPTIONS_AS_OF, _NOW)

    assert header.startswith("OMON [red]X[2J[/]  ")
    assert "\x1b" not in header


def test_a_long_header_wraps_instead_of_outgrowing_the_line() -> None:
    header = options_header(
        "A" * _LONG_SYMBOL_CHARS, None, OPTIONS_AS_OF, _ELEVEN_DAYS_LATER
    )

    assert max(len(line) for line in _lines(header)) <= LINE_WIDTH
    assert "stale" in header


def test_a_long_name_takes_a_line_of_its_own_and_the_stale_flag_stays_whole() -> None:
    name = "A Very Long Listing Name Incorporated " * 3
    header = options_header("AAPL", name, OPTIONS_AS_OF, _ELEVEN_DAYS_LATER)

    assert max(len(line) for line in _lines(header)) <= LINE_WIDTH
    assert "stale, age 11.5 d" in _lines(header)[0]


# --- the expiries ---------------------------------------------------------------------


def test_next_and_previous_stay_inside_the_expiry_list() -> None:
    expiries = _expiries(3)
    state = OmonState()

    assert state.previous(expiries) == OmonState(0)
    assert state.next(expiries) == OmonState(1)
    assert OmonState(2).next(expiries) == OmonState(2)
    assert OmonState(2).previous(expiries) == OmonState(1)


def test_a_state_past_the_end_of_a_shorter_list_is_pulled_back() -> None:
    assert OmonState(9).previous(_expiries(3)) == OmonState(2)
    assert OmonState(5).next(()) == OmonState(0)


def test_select_clamps_the_position_to_the_list() -> None:
    expiries = _expiries(3)

    assert OmonState().select(7, expiries) == OmonState(2)
    assert OmonState().select(-4, expiries) == OmonState(0)
    assert OmonState().select(1, expiries) == OmonState(1)


def test_the_first_expiry_drawn_is_the_one_the_snapshot_brought() -> None:
    options = make_options(
        expiries=(
            ExpiryCount(dt.date(2026, 12, 4), 4),
            ExpiryCount(NEAR_EXPIRY, 2),
            ExpiryCount(FAR_EXPIRY, 2),
        )
    )

    assert nearest_index(options) == 1


def test_a_snapshot_with_no_first_expiry_starts_at_the_first_of_the_list() -> None:
    assert nearest_index(make_options(first=None)) == 0


def test_a_first_expiry_missing_from_the_list_starts_at_the_first_of_the_list() -> None:
    options = make_options(first=make_options_expiry(expiry=dt.date(2030, 1, 1)))

    assert nearest_index(options) == 0


def test_the_selected_expiry_is_the_one_the_state_points_at() -> None:
    expiries = _expiries(3)

    assert selected_expiry(expiries, OmonState(0)) == NEAR_EXPIRY
    assert selected_expiry(expiries, OmonState(2)) == expiries[2].expiry
    assert selected_expiry(expiries, OmonState(9)) == expiries[2].expiry
    assert selected_expiry((), OmonState(0)) is None


def test_the_stored_count_of_an_expiry_comes_from_the_list() -> None:
    expiries = (ExpiryCount(NEAR_EXPIRY, 3026), ExpiryCount(FAR_EXPIRY, 40))

    assert stored_contracts(expiries, FAR_EXPIRY) == 40
    assert stored_contracts(expiries, dt.date(2030, 1, 1)) is None


def test_a_chip_names_its_key_and_the_expiry_and_marks_the_chosen_one() -> None:
    assert chip_text(1, NEAR_EXPIRY, chosen=True) == "● 1 2026-12-18"
    assert chip_text(8, FAR_EXPIRY, chosen=False) == "  8 2027-01-15"


def test_the_first_eight_expiries_get_a_chip_and_the_rest_a_count() -> None:
    assert EXPIRY_CHIPS == 8
    assert more_label(_expiries(24)) == "+16 more"
    assert more_label(_expiries(9)) == "+1 more"
    assert more_label(_expiries(8)) == ""
    assert more_label(_expiries(1)) == ""


def test_the_pager_status_names_the_expiry_its_place_and_the_ones_without_a_chip() -> (
    None
):
    status = pager_status(_expiries(24), 2)

    assert status == "expiry 2027-01-01 (3 of 24)  +16 more"


def test_the_pager_status_names_the_expiry_on_screen_when_it_is_another() -> None:
    expiries = _expiries(2)

    status = pager_status(expiries, 1, expiries[0].expiry)

    assert status == "expiry 2026-12-25 (2 of 2)  showing 2026-12-18"


def test_the_pager_status_is_silent_about_the_expiry_on_screen_when_it_is_chosen() -> (
    None
):
    expiries = _expiries(2)

    assert pager_status(expiries, 1, expiries[1].expiry) == "expiry 2026-12-25 (2 of 2)"
    assert pager_status(expiries, 1, None) == "expiry 2026-12-25 (2 of 2)"


def test_the_pager_status_of_no_expiries_is_empty() -> None:
    assert pager_status((), 0) == ""
