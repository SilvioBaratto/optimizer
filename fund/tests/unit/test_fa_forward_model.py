"""The text of the FA forward modes, built from stored estimates without a terminal.

``build_estimates_text`` turns an ``EstimatesView`` into a header and five blocks (the
earnings and revenue consensus, the growth rows, the EPS trend and the revisions) and
``build_surprises_text`` turns a ``SurprisesView`` into the surprise history and the
earnings dates. Both are pure, so which label a period gets, how a fraction and a
percent-point value are spelled, when a block is flagged stale and that no line outgrows
the panel are decided here; the view test only checks that the lines reach the screen.
"""

from __future__ import annotations

import datetime as dt
import re
from decimal import Decimal

import pytest
from _instrument_fakes import (
    make_estimates,
    make_forward_row,
    make_surprise_row,
    make_surprises,
)
from portopt_db.instrument_views import (
    EarningsDateRow,
    EpsRevisionRow,
    EpsTrendRow,
    GrowthRow,
    SurpriseRow,
)

from fund.tui._views.fa_forward_model import (
    build_estimates_text,
    build_surprises_text,
)
from fund.tui._views.fa_table_text import LINE_WIDTH

_UTC = dt.timezone.utc
# Four hours after the stamp of ``make_estimates``.
_NOW = dt.datetime(2026, 12, 12, 11, 0, tzinfo=_UTC)
_ELEVEN_DAYS_LATER = dt.datetime(2026, 12, 23, 7, 0, tzinfo=_UTC)
_TODAY = dt.date(2026, 12, 12)
_PERIODS = ("0q", "+1q", "0y", "+1y")
_CELLS = re.compile(r"\s{2,}")
_WIDEST = Decimal("99999999999999")


def _cells(line: str) -> list[str]:
    """Split a table line into its cells; a cell never holds two spaces in a row."""
    return _CELLS.split(line.strip())


def _row(lines: tuple[str, ...], label: str) -> list[str]:
    return next(_cells(line) for line in lines if line.strip().startswith(label))


def _forwards(**overrides):
    """One forward row for each of the four periods."""
    return tuple(make_forward_row(period, **overrides) for period in _PERIODS)


def _full_estimates(**overrides):
    fields = {
        "earnings": _forwards(),
        "revenue": _forwards(
            average=Decimal("114500000000"),
            low=Decimal("110000000000"),
            high=Decimal("120000000000"),
            year_ago=Decimal("100000000000"),
            growth=Decimal("0.145"),
        ),
        "growth": (
            GrowthRow("+5y", Decimal("0.123"), None),
            GrowthRow("-5y", Decimal("0.25"), None),
            GrowthRow("LTG", None, Decimal("0.08")),
        ),
        "eps_trend": tuple(
            EpsTrendRow(
                period,
                Decimal("2.5"),
                Decimal("2.4"),
                Decimal("2.3"),
                Decimal("2.2"),
                Decimal("2.1"),
                "USD",
            )
            for period in _PERIODS
        ),
        "revisions": tuple(EpsRevisionRow(period, 3, 5, 1, 2) for period in _PERIODS),
        **overrides,
    }
    return make_estimates(**fields)


def _estimates(view=None, *, now=_NOW, currency="USD", name="Apple Inc."):
    return build_estimates_text(
        "AAA", name, view or _full_estimates(), now, quote_currency=currency
    )


def _surprise(day: dt.date, percent: str | None = "4.5", **overrides) -> SurpriseRow:
    fields = {
        "period_date": day,
        "eps_estimate": Decimal("1.5"),
        "eps_actual": Decimal("1.6"),
        "eps_difference": Decimal("0.1"),
        "surprise_percent": None if percent is None else Decimal(percent),
        **overrides,
    }
    return SurpriseRow(**fields)


def _event(day: dt.date, actual: str | None = "1.6") -> EarningsDateRow:
    return EarningsDateRow(
        day,
        Decimal("1.5"),
        None if actual is None else Decimal(actual),
        None if actual is None else Decimal("6.67"),
    )


def _surprises_text(view=None, *, now=_NOW):
    return build_surprises_text("AAA", "Apple Inc.", view or make_surprises(), now)


def _every_line(text) -> list[str]:
    return [text.header, *(line for block in text.blocks for line in block)]


# --- the forward table -------------------------------------------------------------


def test_the_period_labels_become_the_four_row_names_in_reading_order() -> None:
    text = _estimates(_full_estimates(earnings=_forwards()[::-1]))

    names = [_cells(line)[0] for line in text.earnings[2:]]

    assert names == ["current quarter", "next quarter", "current year", "next year"]


def test_the_forward_table_has_a_column_for_each_figure_the_spec_names() -> None:
    heading = _cells(_estimates().earnings[1])

    assert heading == [
        "period",
        "average",
        "low",
        "high",
        "analysts",
        "year ago",
        "growth",
    ]


def test_the_earnings_row_spells_per_share_figures_analysts_and_growth() -> None:
    row = _row(_estimates().earnings, "current quarter")

    assert row == ["current quarter", "2.50", "2.00", "3.00", "20", "2.00", "25.0%"]


def test_the_revenue_row_is_scaled_to_thousands_millions_and_billions() -> None:
    row = _row(_estimates().revenue, "next year")

    assert row[1:4] == ["114.5B", "110.0B", "120.0B"]
    assert row[5] == "100.0B"


def test_a_growth_fraction_prints_as_a_percent_and_a_surprise_as_points() -> None:
    earnings = (make_forward_row("0q", growth=Decimal("0.045")),)
    growth = _row(_estimates(_full_estimates(earnings=earnings)).earnings, "current q")
    history = (_surprise(dt.date(2026, 9, 30), "4.5"),)
    surprise = _row(_surprises_text(make_surprises(history=history)).history, "2026")

    assert growth[-1] == "4.5%"
    assert surprise[-1] == "4.5%"


def test_a_period_missing_from_the_data_leaves_a_row_of_dashes() -> None:
    lines = _estimates(_full_estimates(earnings=_forwards()[:3])).earnings

    assert _row(lines, "next year") == ["next year", "-", "-", "-", "-", "-", "-"]
    assert _row(lines, "current year")[1] == "2.50"
    assert len(lines) == 2 + 4


def test_a_missing_figure_prints_a_dash_never_none_or_nan() -> None:
    sparse = make_forward_row(
        "0q",
        num_analysts=None,
        average=None,
        low=Decimal("NaN"),
        high=None,
        year_ago=None,
        growth=None,
    )

    text = _estimates(_full_estimates(earnings=(sparse,)))

    assert _row(text.earnings, "current quarter")[1:] == ["-"] * 6
    for line in text.earnings:
        assert "None" not in line
        assert "nan" not in line.lower()


def test_a_value_of_ten_to_the_fourteen_prints_within_the_panel() -> None:
    huge = make_forward_row("0q", average=Decimal("1E14"), high=Decimal("1E14"))

    text = _estimates(_full_estimates(revenue=(huge,)))

    assert "100.0T" in _row(text.revenue, "current quarter")
    assert max(len(line) for line in text.revenue) <= LINE_WIDTH


# --- the currency ------------------------------------------------------------------


def test_the_block_titles_and_the_header_carry_the_currency_the_rows_store() -> None:
    text = _estimates(currency="EUR")

    assert text.earnings[0] == "Earnings per share (USD)"
    assert text.revenue[0] == "Revenue (USD)"
    assert text.eps_trend[0] == "EPS trend (USD per share)"
    assert text.header.startswith("FA AAA  Estimates  USD  fetched")


def test_rows_with_no_currency_borrow_the_one_the_answer_names() -> None:
    text = _estimates(
        _full_estimates(earnings=_forwards(currency=None)), currency="EUR"
    )

    assert text.earnings[0] == "Earnings per share (EUR)"


def test_a_listing_with_no_currency_anywhere_says_it_is_not_stored() -> None:
    trend = tuple(
        EpsTrendRow(period, Decimal("2.5"), None, None, None, None, None)
        for period in _PERIODS
    )
    view = _full_estimates(
        earnings=_forwards(currency=None),
        revenue=_forwards(currency=None),
        eps_trend=trend,
    )

    text = _estimates(view, currency=None)

    assert "currency not stored" in text.earnings[0]
    assert "currency not stored" in text.revenue[0]
    assert "currency not stored" in text.eps_trend[0]
    assert "currency not stored" in text.header
    assert "USD" not in "\n".join(text.earnings + text.revenue + text.eps_trend)


def test_a_minor_unit_is_spelled_in_words() -> None:
    text = _estimates(_full_estimates(earnings=_forwards(currency="GBp")))

    assert text.earnings[0] == "Earnings per share (pence)"


def test_a_currency_with_markup_and_an_escape_is_cut_and_loses_its_escape() -> None:
    odd = "[b]\x1b[2J" + "Y" * 30

    text = _estimates(_full_estimates(earnings=_forwards(currency=odd)))

    assert "\x1b" not in text.earnings[0]
    assert "([b]" in text.earnings[0]
    assert len(text.earnings[0]) < 40


# --- growth, the EPS trend and the revisions ------------------------------------------


def test_the_growth_block_has_the_long_range_rows_with_stock_and_index_trend() -> None:
    lines = _estimates().growth

    assert lines[0] == "Growth"
    assert _cells(lines[1]) == ["period", "stock trend", "index trend"]
    assert _row(lines, "next 5 years") == ["next 5 years (+5y)", "12.3%", "-"]
    assert _row(lines, "past 5 years") == ["past 5 years (-5y)", "25.0%", "-"]
    assert _row(lines, "long term") == ["long term (LTG)", "-", "8.0%"]


def test_the_eps_trend_shows_now_and_the_four_days_ago_columns_per_period() -> None:
    lines = _estimates().eps_trend

    assert _cells(lines[1]) == [
        "period",
        "now",
        "7d ago",
        "30d ago",
        "60d ago",
        "90d ago",
    ]
    assert _row(lines, "next quarter") == [
        "next quarter",
        "2.50",
        "2.40",
        "2.30",
        "2.20",
        "2.10",
    ]


def test_the_revisions_keep_the_seven_and_thirty_day_windows_apart() -> None:
    lines = _estimates().revisions

    assert _cells(lines[1]) == ["period", "up 7d", "down 7d", "up 30d", "down 30d"]
    assert _row(lines, "current year") == ["current year", "3", "1", "5", "2"]
    assert "8" not in _row(lines, "current year")
    assert "overlap" in lines[0]


def test_a_missing_revision_count_prints_a_dash() -> None:
    view = _full_estimates(revisions=(EpsRevisionRow("0q", None, 4, None, None),))

    row = _row(_estimates(view).revisions, "current quarter")

    assert row == ["current quarter", "-", "-", "4", "-"]


def test_an_empty_table_says_none_is_stored_under_its_title() -> None:
    text = _estimates(_full_estimates(revenue=(), growth=(), revisions=()))

    assert text.revenue == ("Revenue (USD)", "none stored")
    assert text.growth == ("Growth", "none stored")
    assert text.revisions[1] == "none stored"


def test_the_five_blocks_are_listed_in_the_order_they_are_drawn() -> None:
    text = _estimates()

    assert text.blocks == (
        text.earnings,
        text.revenue,
        text.growth,
        text.eps_trend,
        text.revisions,
    )


# --- how stale the estimates are -------------------------------------------------


def test_fresh_estimates_show_their_age_and_no_flag() -> None:
    assert _estimates().header == "FA AAA  Estimates  USD  fetched 4 h"


def test_estimates_older_than_ten_days_are_flagged_stale_with_their_age() -> None:
    header = _estimates(now=_ELEVEN_DAYS_LATER).header

    assert header == "FA AAA  Estimates  USD  stale, fetched 11.0 d"


def test_estimates_of_exactly_ten_days_are_not_yet_stale() -> None:
    ten_days = dt.datetime(2026, 12, 22, 7, 0, tzinfo=_UTC)

    assert "stale" not in _estimates(now=ten_days).header


def test_estimates_with_no_stamp_are_stale_and_say_the_age_is_unknown() -> None:
    header = _estimates(_full_estimates(updated_at=None)).header

    assert "stale" in header
    assert "fetched unknown" in header


def test_a_symbol_in_the_header_loses_its_escape_and_is_cut() -> None:
    text = build_estimates_text(
        "A\x1b[2JA" + "B" * 40, None, _full_estimates(), _NOW, quote_currency="USD"
    )

    assert "\x1b" not in text.header
    assert len(text.header) < 60


def test_the_name_is_kept_clean_for_a_caller_that_wants_it() -> None:
    assert "\x1b" not in _estimates(name="Odd\x1b[2J Name").name
    assert _estimates(name=None).name == "-"


def test_no_line_of_the_estimates_is_wider_than_the_panel_at_eighty_columns() -> None:
    widest = _forwards(
        average=_WIDEST,
        low=-_WIDEST,
        high=_WIDEST,
        year_ago=-_WIDEST,
        growth=Decimal("-12.345"),
        num_analysts=123456,
        currency="GBp",
    )

    text = _estimates(_full_estimates(earnings=widest, revenue=widest))

    assert max(len(line) for line in _every_line(text)) <= LINE_WIDTH


# --- the surprises ---------------------------------------------------------------


def test_the_surprise_history_lists_twelve_quarters_newest_first() -> None:
    quarters = [
        dt.date(2026 - number // 4, 12 - 3 * (number % 4), 28) for number in range(14)
    ]
    history = tuple(_surprise(day) for day in reversed(quarters))

    lines = _surprises_text(make_surprises(history=history)).history

    days = [_cells(line)[0] for line in lines[2:]]
    assert days == [day.isoformat() for day in quarters[:12]]


def test_a_surprise_row_shows_estimate_actual_difference_and_percent_points() -> None:
    lines = _surprises_text().history

    assert lines[0] == "Earnings surprises (currency not stored)"
    assert _cells(lines[1]) == [
        "quarter",
        "estimate",
        "actual",
        "difference",
        "surprise",
    ]
    assert _row(lines, "2026-09-30") == ["2026-09-30", "1.50", "1.60", "0.10", "6.7%"]


def test_a_surprise_of_four_point_five_points_is_not_multiplied() -> None:
    history = (_surprise(dt.date(2026, 9, 30), "4.5"),)

    row = _row(_surprises_text(make_surprises(history=history)).history, "2026-09-30")

    assert row[-1] == "4.5%"
    assert "450" not in "".join(row)


def test_a_negative_surprise_keeps_its_sign_and_a_missing_one_is_a_dash() -> None:
    history = (
        _surprise(dt.date(2026, 9, 30), "-3.25"),
        _surprise(dt.date(2026, 6, 30), None, eps_actual=None, eps_difference=None),
    )

    lines = _surprises_text(make_surprises(history=history)).history

    assert _row(lines, "2026-09-30")[-1] == "-3.3%"
    assert _row(lines, "2026-06-30") == ["2026-06-30", "1.50", "-", "-", "-"]


def test_the_surprise_figures_carry_no_currency() -> None:
    text = _surprises_text()

    assert "USD" not in "\n".join(text.history + text.dates)


def test_an_event_dated_today_is_upcoming_and_one_dated_yesterday_is_not() -> None:
    dates = (
        _event(_TODAY + dt.timedelta(days=30), None),
        _event(_TODAY, None),
        _event(_TODAY - dt.timedelta(days=1)),
    )

    lines = _surprises_text(make_surprises(dates=dates)).dates

    assert _row(lines, "2027-01-11")[-1] == "upcoming"
    assert _row(lines, "2026-12-12")[-1] == "upcoming"
    assert _row(lines, "2026-12-11")[-1] != "upcoming"


def test_the_day_of_an_event_is_compared_with_the_utc_date() -> None:
    new_york = dt.timezone(dt.timedelta(hours=-5))
    late_in_new_york = dt.datetime(2026, 12, 11, 22, 0, tzinfo=new_york)
    after_midnight = dt.datetime(2026, 12, 13, 0, 30, tzinfo=_UTC)
    view = make_surprises(dates=(_event(dt.date(2026, 12, 12), None),))

    late = _surprises_text(view, now=late_in_new_york).dates
    next_day = _surprises_text(view, now=after_midnight).dates

    assert _row(late, "2026-12-12")[-1] == "upcoming"
    assert _row(next_day, "2026-12-12")[-1] != "upcoming"


def test_the_earnings_dates_say_no_currency_is_stored_and_list_newest_first() -> None:
    dates = (_event(dt.date(2026, 9, 30)), _event(dt.date(2027, 1, 30), None))

    lines = _surprises_text(make_surprises(dates=dates)).dates

    assert lines[0] == "Earnings dates (currency not stored)"
    assert _cells(lines[1]) == ["date", "estimate", "actual", "surprise", "status"]
    assert [_cells(line)[0] for line in lines[2:]] == ["2027-01-30", "2026-09-30"]
    assert _row(lines, "2026-09-30")[-1] == "reported"


def test_surprises_with_no_dates_say_none_is_stored_under_the_dates_title() -> None:
    assert _surprises_text().dates == (
        "Earnings dates (currency not stored)",
        "none stored",
    )


def test_the_surprise_header_has_no_currency_and_uses_the_weekly_threshold() -> None:
    eight_days = dt.datetime(2026, 12, 20, 7, 0, tzinfo=_UTC)

    assert _surprises_text().header == "FA AAA  Surprises  fetched 4 h"
    assert _surprises_text(now=_ELEVEN_DAYS_LATER).header == (
        "FA AAA  Surprises  stale, fetched 11.0 d"
    )
    assert "stale" not in _surprises_text(now=eight_days).header


def test_surprises_with_no_stamp_are_stale_and_say_the_age_is_unknown() -> None:
    header = _surprises_text(make_surprises(updated_at=None)).header

    assert header == "FA AAA  Surprises  stale, fetched unknown"


def test_the_surprise_blocks_are_listed_in_the_order_they_are_drawn() -> None:
    text = _surprises_text()

    assert text.blocks == (text.history, text.dates)


@pytest.mark.parametrize("percent", ["-9999999999999.99", "9999999999999.99"])
def test_no_line_of_the_surprises_is_wider_than_the_panel_at_eighty_columns(
    percent,
) -> None:
    history = (
        _surprise(
            dt.date(2026, 9, 30),
            percent,
            eps_estimate=-_WIDEST,
            eps_actual=_WIDEST,
            eps_difference=_WIDEST,
        ),
    )
    dates = (_event(_TODAY, None), _event(dt.date(2026, 9, 30)))

    text = _surprises_text(make_surprises(history=history, dates=dates))

    assert max(len(line) for line in _every_line(text)) <= LINE_WIDTH


def test_the_fakes_default_surprise_is_the_beat_these_tests_assume() -> None:
    assert make_surprise_row().surprise_percent == Decimal("6.67")
