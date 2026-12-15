"""The text of the ANR screen, built from stored analyst data without a terminal.

``build_anr_text`` turns an ``AnrData`` into the header and the rating and price-target
blocks, and ``actions_page`` turns the loaded rating changes into one page of a table.
Both are pure, so what a missing count prints, where the price marker sits, how an
action code is spelled, how a page is counted and that no line outgrows the panel are
decided here; the view test only checks that the lines reach the screen.
"""

from __future__ import annotations

import datetime as dt
import re
from decimal import Decimal

import pytest
from _instrument_fakes import make_analysts, make_target
from portopt_db.instrument_views import (
    AnalystAction,
    AnalystView,
    PriceTarget,
    RecommendationRow,
)

from fund.tui._views.anr_model import (
    LINE_WIDTH,
    MAX_LINE_WIDTH,
    PAGE_SIZE,
    ActionsPage,
    AnrData,
    AnrText,
    actions_page,
    analyst_count,
    build_anr_text,
    layout_width,
    page_count,
)

_UTC = dt.timezone.utc
# Four hours after the stamp of ``make_analysts``.
_NOW = dt.datetime(2026, 12, 12, 11, 0, tzinfo=_UTC)
_ELEVEN_DAYS_LATER = dt.datetime(2026, 12, 23, 7, 0, tzinfo=_UTC)
_DAY = dt.date(2026, 12, 11)
_MARKER = "●"
_BARS = re.compile("[█▏▎▍▌▋▊▉]+")
_LABEL_WIDTH = 14
_TARGET_LABEL_WIDTH = 17
_LOW = Decimal("100")
_HIGH = Decimal("200")


def _row(period: str, *counts: int | None) -> RecommendationRow:
    return RecommendationRow(period, *counts)


def _data(analysts: AnalystView | None = None, price: str | None = "150") -> AnrData:
    return AnrData(
        analysts=analysts or make_analysts(target=_target()),
        price=None if price is None else Decimal(price),
    )


def _text(
    anr: AnrData | None = None,
    *,
    currency: str | None = "USD",
    now: dt.datetime = _NOW,
    width: int = LINE_WIDTH,
) -> AnrText:
    return build_anr_text("AAA", anr or _data(), currency, now, width)


def _target(**overrides: Decimal | None) -> PriceTarget:
    fields = {
        "current": Decimal("150"),
        "low": _LOW,
        "high": _HIGH,
        "mean": Decimal("160"),
        "median": Decimal("155"),
        "updated_at": make_target().updated_at,
        **overrides,
    }
    return PriceTarget(**fields)


def _rated(*rows: RecommendationRow, **overrides) -> AnalystView:
    return make_analysts(recommendations=rows, **overrides)


def _line(block: str, start: str) -> str:
    return next(line for line in block.splitlines() if line.startswith(start))


def _values(line: str) -> list[str]:
    """The words after the label of a ratings row, with the bars taken out."""
    return _BARS.sub(" ", line[_LABEL_WIDTH:]).split()


def _bars(line: str) -> list[str]:
    return _BARS.findall(line[_LABEL_WIDTH:])


def _rows_of(block: str) -> dict[str, str]:
    """The text after the label of each ``label   value`` row of the target block."""
    rows = block.splitlines()[1:]
    labelled = [row for row in rows if row[:_TARGET_LABEL_WIDTH].strip()]
    return {
        row[:_TARGET_LABEL_WIDTH].strip(): row[_TARGET_LABEL_WIDTH:].strip()
        for row in labelled
    }


def _track(block: str) -> str:
    """The inside of the range bar, between its two end caps."""
    line = next(line for line in block.splitlines() if "├" in line)
    return line.split("├", 1)[1].split("┤", 1)[0]


def _actions(count: int, **overrides) -> AnalystView:
    items = tuple(
        AnalystAction(_DAY, f"Firm {number}", "Hold", "Buy", "up")
        for number in range(count)
    )
    return make_analysts(actions=items, **{"actions_total": count, **overrides})


def _single_action(**fields: str | None) -> ActionsPage:
    action = AnalystAction(
        **{
            "action_date": _DAY,
            "firm": "Bank",
            "from_grade": "Hold",
            "to_grade": "Buy",
            "action": "up",
            **fields,
        }
    )
    return actions_page(make_analysts(actions=(action,), actions_total=1))


def _action_rows(page: ActionsPage) -> list[str]:
    return page.table.splitlines()[1:]


# --- the header ------------------------------------------------------------------


def test_the_header_names_the_symbol_the_analyst_count_and_the_stamp() -> None:
    assert _text().header == "ANR AAA  30 analysts  updated 2026-12-12  age 4 h"


def test_a_stamp_older_than_four_days_is_stale_and_shows_its_age() -> None:
    header = _text(now=_ELEVEN_DAYS_LATER).header

    assert "stale" in header
    assert "11.0 d" in header


def test_a_fresh_stamp_has_no_stale_flag() -> None:
    assert "stale" not in _text().header


def test_one_analyst_is_not_plural() -> None:
    analysts = _rated(_row("0m", 1, 0, 0, 0, 0))

    assert _text(_data(analysts)).header.startswith("ANR AAA  1 analyst  ")


def test_the_count_is_a_dash_when_every_bucket_of_the_current_row_is_empty() -> None:
    analysts = _rated(_row("0m", None, None, None, None, None))

    assert _text(_data(analysts)).header.startswith("ANR AAA  - analysts")


def test_the_count_is_a_dash_without_a_current_row() -> None:
    analysts = _rated(_row("-1m", 5, 5, 5, 5, 5))

    assert _text(_data(analysts)).header.startswith("ANR AAA  - analysts")


def test_the_count_skips_a_bucket_that_is_not_stored() -> None:
    assert analyst_count((_row("0m", 4, None, 2, None, 1),)) == 7


def test_a_missing_stamp_is_stale_with_an_unknown_age() -> None:
    analysts = make_analysts(recommendations_updated_at=None, target=None)

    header = _text(_data(analysts)).header

    assert header.endswith("updated -  stale, age unknown")


def test_the_stamp_of_the_target_stands_in_when_there_are_no_ratings() -> None:
    analysts = make_analysts(recommendations=(), recommendations_updated_at=None)

    assert "updated 2026-12-12" in _text(_data(analysts)).header


def test_markup_and_escapes_in_the_symbol_are_kept_literal_and_safe() -> None:
    text = build_anr_text("[red]X\x1b[2J", _data(), "USD", _NOW)

    assert text.header.startswith("ANR [red]X[2J  ")


# --- the rating distribution -----------------------------------------------------


def test_each_stored_snapshot_is_a_row_in_the_order_it_was_read() -> None:
    rows = (
        _row("0m", 10, 15, 5, 0, 0),
        _row("-1m", 9, 15, 6, 0, 0),
        _row("-2m", 8, 15, 6, 1, 0),
        _row("-3m", 8, 14, 7, 1, 0),
        _row("-10m", 7, 14, 7, 2, 0),
    )

    lines = _text(_data(_rated(*rows))).ratings.splitlines()

    labels = [line[:_LABEL_WIDTH].strip() for line in lines[2:7]]
    assert labels == [
        "now",
        "1 month ago",
        "2 months ago",
        "3 months ago",
        "10 months ago",
    ]


def test_the_columns_are_named_for_the_five_buckets() -> None:
    header = _text().ratings.splitlines()[1]

    assert " ".join(header.split()) == "period strong buy buy hold sell strong sell"


def test_a_count_is_printed_beside_its_bar() -> None:
    line = _line(_text().ratings, "now")

    assert _values(line) == ["10", "15", "5", "0", "0"]


def test_a_count_that_is_not_stored_prints_a_dash_and_never_zero() -> None:
    analysts = _rated(_row("0m", None, None, None, None, None))

    line = _line(_text(_data(analysts)).ratings, "now")

    assert _values(line) == ["-", "-", "-", "-", "-"]
    assert "0" not in line
    assert _bars(line) == []


def test_a_stored_zero_prints_as_zero() -> None:
    analysts = _rated(_row("0m", 0, None, 0, None, 0))

    line = _line(_text(_data(analysts)).ratings, "now")

    assert _values(line) == ["0", "-", "0", "-", "0"]


def test_the_largest_count_takes_the_whole_bar_and_the_others_a_share_of_it() -> None:
    analysts = _rated(_row("0m", 20, 10, 5, 0, None))

    line = _line(_text(_data(analysts)).ratings, "now")

    assert _bars(line) == ["██████", "███", "█▌"]


def test_a_zero_and_a_missing_count_draw_no_bar() -> None:
    analysts = _rated(_row("0m", 12, 0, None, 0, None))

    line = _line(_text(_data(analysts)).ratings, "now")

    assert _bars(line) == ["██████"]


def test_a_small_count_still_draws_a_visible_bar() -> None:
    analysts = _rated(_row("0m", 1000, 1, 0, 0, 0))

    line = _line(_text(_data(analysts)).ratings, "now")

    assert _bars(line) == ["██████", "▏"]


def test_bars_are_scaled_across_all_rows_so_snapshots_compare() -> None:
    analysts = _rated(_row("0m", 10, 0, 0, 0, 0), _row("-1m", 20, 0, 0, 0, 0))

    ratings = _text(_data(analysts)).ratings

    assert _bars(_line(ratings, "now")) == ["███"]
    assert _bars(_line(ratings, "1 month")) == ["██████"]


def test_a_wider_panel_gets_longer_bars() -> None:
    analysts = _rated(_row("0m", 10, 0, 0, 0, 0))

    narrow = _bars(_line(_text(_data(analysts), width=76).ratings, "now"))
    wide = _bars(_line(_text(_data(analysts), width=120).ratings, "now"))

    assert len(wide[0]) > len(narrow[0])


def test_each_bucket_changes_against_the_oldest_stored_row() -> None:
    analysts = _rated(
        _row("0m", 10, 15, 5, 0, 0),
        _row("-1m", 9, 15, 6, 0, 0),
        _row("-3m", 8, 16, 5, 1, None),
    )

    ratings = _text(_data(analysts)).ratings

    assert "Change against 3 months ago" in ratings
    after_title = ratings.split("Change against 3 months ago")[1].splitlines()[1:]
    rows = {
        line[:_LABEL_WIDTH].strip(): line[_LABEL_WIDTH:].split() for line in after_title
    }
    assert rows["now"] == ["+2", "-1", "0", "-1", "-"]
    assert rows["1 month ago"] == ["+1", "-1", "+1", "-1", "-"]
    assert "3 months ago" not in rows


def test_a_single_snapshot_says_there_is_nothing_older_to_compare() -> None:
    analysts = _rated(_row("0m", 10, 15, 5, 0, 0))

    ratings = _text(_data(analysts)).ratings

    assert "Change against" not in ratings
    assert "no older snapshot to compare" in ratings


def test_a_period_label_outside_the_signed_offsets_prints_as_stored() -> None:
    analysts = _rated(_row("0m", 1, 1, 1, 1, 1), _row("[red]Q3[/]\x1b", 1, 1, 1, 1, 1))

    ratings = _text(_data(analysts)).ratings

    assert "[red]Q3[/]" in ratings
    assert "\x1b" not in ratings


def test_no_snapshot_prints_a_dash() -> None:
    analysts = make_analysts(recommendations=(), recommendations_updated_at=None)

    ratings = _text(_data(analysts)).ratings

    assert ratings.splitlines()[1:] == ["-"]


def test_a_count_too_wide_for_its_column_is_cut_not_spilled() -> None:
    analysts = _rated(_row("0m", 10**12, 1, 1, 1, 1), _row("-1m", 1, 1, 1, 1, 10**12))

    for line in _text(_data(analysts)).ratings.splitlines():
        assert len(line) <= LINE_WIDTH


# --- the price target ------------------------------------------------------------


def test_the_target_block_lists_each_figure_under_the_currency() -> None:
    block = _text().target

    assert block.splitlines()[0].startswith("─ Price target (USD) ─")
    rows = _rows_of(block)
    assert rows["Low target"] == "100.00"
    assert rows["Mean target"] == "160.00"
    assert rows["Median target"] == "155.00"
    assert rows["High target"] == "200.00"
    assert rows["Current price"].startswith("150.00")


def test_a_pence_listing_is_labelled_pence() -> None:
    assert "Price target (pence)" in _text(currency="GBp").target


def test_a_currency_that_is_not_stored_says_so() -> None:
    assert "Price target (currency not stored)" in _text(currency=None).target


def test_the_mean_over_the_price_is_the_upside() -> None:
    analysts = make_analysts(target=_target(mean=Decimal("210")))

    rows = _rows_of(_text(_data(analysts, price="198.5")).target)

    assert rows["Upside to mean"] == "+5.8%"


def test_a_mean_below_the_price_is_a_negative_upside() -> None:
    analysts = make_analysts(target=_target(mean=Decimal("180")))

    rows = _rows_of(_text(_data(analysts, price="198.5")).target)

    assert rows["Upside to mean"] == "-9.3%"


def test_a_mean_equal_to_the_price_is_zero_upside_without_a_sign() -> None:
    analysts = make_analysts(target=_target(mean=Decimal("150")))

    assert _rows_of(_text(_data(analysts)).target)["Upside to mean"] == "0.0%"


@pytest.mark.parametrize("price", [None, "0"])
def test_the_upside_is_left_out_without_a_usable_price(price: str | None) -> None:
    block = _text(_data(price=price)).target

    assert "Upside" not in block


def test_the_upside_is_left_out_without_a_mean() -> None:
    analysts = make_analysts(target=_target(mean=None))

    block = _text(_data(analysts)).target

    assert "Upside" not in block
    assert _rows_of(block)["Mean target"] == "-"


def test_the_marker_sits_in_proportion_between_the_low_and_the_high() -> None:
    track = _track(_text(_data(price="150")).target)

    assert track.count(_MARKER) == 1
    assert abs(track.index(_MARKER) - (len(track) - 1) / 2) <= 0.5


def test_the_marker_is_a_quarter_along_for_a_quarter_of_the_range() -> None:
    track = _track(_text(_data(price="125")).target)

    assert abs(track.index(_MARKER) - (len(track) - 1) / 4) <= 0.5


@pytest.mark.parametrize("price", ["100", "99.99", "1", "-5"])
def test_a_price_at_or_below_the_low_puts_the_marker_at_the_left_end(
    price: str,
) -> None:
    track = _track(_text(_data(price=price)).target)

    assert track.index(_MARKER) == 0


@pytest.mark.parametrize("price", ["200", "200.01", "99999"])
def test_a_price_at_or_above_the_high_puts_the_marker_at_the_right_end(
    price: str,
) -> None:
    track = _track(_text(_data(price=price)).target)

    assert track.index(_MARKER) == len(track) - 1


def test_the_marker_is_named_beside_the_current_price() -> None:
    assert _MARKER in _rows_of(_text().target)["Current price"]


def test_the_range_bar_carries_the_low_and_the_high_at_its_ends() -> None:
    line = next(line for line in _text().target.splitlines() if "├" in line)

    assert line.startswith("100.00 ├")
    assert line.endswith("┤ 200.00")


def test_a_wider_panel_gets_a_longer_range_bar() -> None:
    narrow = _track(_text(width=76).target)
    wide = _track(_text(width=120).target)

    assert len(wide) > len(narrow)


def test_without_a_price_the_target_figures_show_and_the_bar_does_not() -> None:
    block = _text(_data(price=None)).target

    assert "├" not in block
    assert _MARKER not in block
    rows = _rows_of(block)
    assert rows["Low target"] == "100.00"
    assert rows["Current price"] == "-"


@pytest.mark.parametrize("missing", ["low", "high"])
def test_a_target_without_a_low_or_a_high_has_no_bar(missing: str) -> None:
    analysts = make_analysts(target=_target(**{missing: None}))

    block = _text(_data(analysts)).target

    assert "├" not in block
    assert _rows_of(block)["Mean target"] == "160.00"


def test_a_range_that_is_one_price_still_draws_a_bar() -> None:
    analysts = make_analysts(target=_target(low=_LOW, high=_LOW))

    assert _track(_text(_data(analysts, price="100")).target).index(_MARKER) == 0


def test_a_range_whose_low_is_above_its_high_draws_no_bar() -> None:
    analysts = make_analysts(target=_target(low=_HIGH, high=_LOW))

    assert "├" not in _text(_data(analysts)).target


def test_a_missing_target_prints_a_dash_under_its_title() -> None:
    analysts = make_analysts(target=None)

    block = _text(_data(analysts)).target

    assert block.splitlines()[1:] == ["-"]
    assert "Price target (USD)" in block


def test_a_price_that_is_not_a_number_draws_no_bar_and_no_upside() -> None:
    block = _text(_data(price="NaN")).target

    assert "├" not in block
    assert "Upside" not in block


def test_a_figure_of_ten_to_the_fourteenth_is_a_number_inside_the_width() -> None:
    analysts = make_analysts(
        target=_target(high=Decimal(10**14), mean=Decimal(10**14), low=Decimal(1))
    )

    block = _text(_data(analysts, price="100000000000000")).target

    assert "100000000000000.00" in block
    assert all(len(line) <= LINE_WIDTH for line in block.splitlines())
    assert "None" not in block
    assert "nan" not in block.lower()


# --- the rating changes ----------------------------------------------------------


def test_a_row_shows_the_date_the_firm_the_grades_and_the_action_in_words() -> None:
    row = _action_rows(actions_page(make_analysts()))[0]

    assert row.startswith("2026-12-11  Some Bank")
    assert "Hold -> Buy" in row
    assert row.endswith("upgrade")


def test_the_table_opens_with_its_column_names() -> None:
    header = actions_page(make_analysts()).table.splitlines()[0]

    assert header.split() == ["date", "firm", "from", "->", "to", "action"]


@pytest.mark.parametrize(
    ("code", "word"),
    [
        ("up", "upgrade"),
        ("down", "downgrade"),
        ("init", "initiated"),
        ("main", "maintained"),
        ("reit", "reiterated"),
    ],
)
def test_each_of_the_five_codes_is_spelled_in_words(code: str, word: str) -> None:
    assert _action_rows(_single_action(action=code))[0].endswith(word)


@pytest.mark.parametrize("code", ["target", "UP", "[b]x[/]", "Upgrade"])
def test_any_other_code_prints_its_raw_text(code: str) -> None:
    assert _action_rows(_single_action(action=code))[0].endswith(code)


def test_a_code_that_is_not_stored_prints_a_dash() -> None:
    assert _action_rows(_single_action(action=None))[0].endswith("-")


def test_a_grade_that_is_not_stored_prints_a_dash() -> None:
    assert "- -> Buy" in _action_rows(_single_action(from_grade=None))[0]
    blank = _action_rows(_single_action(from_grade="", to_grade=""))[0]
    assert "- -> -" in blank


def test_a_firm_with_markup_is_kept_as_literal_text() -> None:
    assert "[red]x[/]" in _single_action(firm="[red]x[/]").table


def test_terminal_escapes_and_line_breaks_in_a_row_never_reach_the_table() -> None:
    page = _single_action(
        firm="Big\x1b[2J\nBank", from_grade="Ho\tld", to_grade="Bu\x07y"
    )

    assert len(page.table.splitlines()) == 2
    row = _action_rows(page)[0]
    assert "Big[2J Bank" in row
    assert "Ho ld -> Buy" in row
    assert "\x1b" not in page.table
    assert "\x07" not in page.table


def test_a_long_firm_and_long_grades_are_cut_and_the_action_stays_whole() -> None:
    page = _single_action(
        firm="F" * 80, from_grade="A" * 60, to_grade="Market Perform" * 5, action="reit"
    )

    row = _action_rows(page)[0]
    assert len(row) <= LINE_WIDTH
    assert row.endswith("reiterated")
    assert "…" in row


def test_a_short_from_grade_leaves_its_room_to_a_long_to_grade() -> None:
    page = _single_action(
        from_grade="Buy", to_grade="Market Perform Plus Rated Now Please"
    )

    assert "Buy -> Market Perform Plus Rat…" in page.table


def test_the_first_page_shows_the_newest_25_and_the_total() -> None:
    page = actions_page(_actions(200, actions_total=981))

    assert len(_action_rows(page)) == PAGE_SIZE == 25
    assert _action_rows(page)[0].split("  ")[1].strip() == "Firm 0"
    assert page.status.startswith("showing 1-25 of 981")
    assert (page.page, page.pages) == (0, 8)


def test_the_last_page_stays_inside_what_was_loaded_and_says_so() -> None:
    page = actions_page(_actions(200, actions_total=981), 7)

    assert len(_action_rows(page)) == 25
    assert page.status.startswith("showing 176-200 of 981")
    assert "newest 200" in page.status


def test_a_partial_last_page_counts_only_its_rows() -> None:
    page = actions_page(_actions(60, actions_total=60), 2)

    assert len(_action_rows(page)) == 10
    assert page.status == "showing 51-60 of 60"
    assert page.pages == 3


def test_a_page_outside_the_loaded_rows_is_pulled_back_inside() -> None:
    view = _actions(30, actions_total=30)

    assert actions_page(view, 99).page == 1
    assert actions_page(view, -4).page == 0


def test_the_page_count_rounds_up_and_is_never_zero() -> None:
    counts = (0, 1, 25, 26, 50, 200)

    assert [page_count(count) for count in counts] == [1, 1, 1, 2, 2, 8]


def test_a_total_smaller_than_what_was_loaded_never_shows_a_smaller_total() -> None:
    page = actions_page(_actions(30, actions_total=10))

    assert page.status == "showing 1-25 of 30"


def test_no_rating_change_prints_a_dash_and_no_page_text() -> None:
    page = actions_page(make_analysts(actions=(), actions_total=0))

    assert page.table == "-"
    assert page.status == ""
    assert (page.page, page.pages) == (0, 1)


def test_the_actions_title_is_a_rule_that_names_the_block() -> None:
    title = actions_page(make_analysts()).title

    assert title.startswith("─ Rating changes ─")
    assert len(title) == LINE_WIDTH


# --- layout ----------------------------------------------------------------------


def test_the_layout_width_leaves_room_for_the_scroll_bar_and_is_bounded() -> None:
    assert layout_width(78) == LINE_WIDTH
    assert layout_width(10) == LINE_WIDTH
    assert layout_width(0) == LINE_WIDTH
    assert layout_width(100) == 97
    assert layout_width(500) == MAX_LINE_WIDTH


def test_the_layout_width_keeps_a_blank_column_before_the_scroll_bar() -> None:
    scroll_bar_columns = 2
    panel_of_an_80_column_terminal = 78

    assert layout_width(panel_of_an_80_column_terminal) == (
        panel_of_an_80_column_terminal - scroll_bar_columns - 1
    )
    assert layout_width(100) == 100 - scroll_bar_columns - 1


# --- the rating-change table on a wide panel ---------------------------------------

_WIDE = layout_width(188)
_TABLE_LIMIT = 90
_FIRM_LIMIT = 36
_DATE_COLUMNS = 10
_GAP_COLUMNS = 2


def _wide_table(changes: tuple[AnalystAction, ...]) -> list[str]:
    analysts = make_analysts(actions=changes, actions_total=len(changes))
    return actions_page(analysts, 0, _WIDE).table.splitlines()


def _mixed_changes() -> tuple[AnalystAction, ...]:
    grades = (
        ("Market Perform", "Outperform", "up"),
        ("Buy", "Hold", "down"),
        ("Neutral", "Buy", "reit"),
        ("Hold", "Buy", "init"),
    )
    return tuple(
        AnalystAction(_DAY, f"Firm {number}", before, after, code)
        for number, (before, after, code) in enumerate(grades)
    )


def test_a_wide_panel_keeps_the_table_compact_and_left_aligned() -> None:
    rows = _wide_table(_actions(25).actions)

    assert max(len(row) for row in rows) <= _TABLE_LIMIT
    for row in rows[1:]:
        before_action = row[: -len(row.split()[-1])]
        blanks = len(before_action) - len(before_action.rstrip())
        assert blanks <= 12, row


def test_the_firm_column_takes_the_spare_width_up_to_36_columns() -> None:
    change = AnalystAction(_DAY, "F" * 80, "Hold", "Buy", "up")

    header, row = _wide_table((change,))

    grades_at = _DATE_COLUMNS + _GAP_COLUMNS + _FIRM_LIMIT + _GAP_COLUMNS
    assert header.index("from -> to") == grades_at
    assert row[_DATE_COLUMNS + _GAP_COLUMNS : grades_at].rstrip() == "F" * 35 + "…"


def test_the_grades_and_action_columns_are_as_wide_as_their_longest_content() -> None:
    header, *rows = _wide_table(_mixed_changes())

    grades_at = _DATE_COLUMNS + _GAP_COLUMNS + _FIRM_LIMIT + _GAP_COLUMNS
    longest_grades = len("Market Perform -> Outperform")
    action_at = grades_at + longest_grades + _GAP_COLUMNS
    assert header.index("action") == action_at
    assert [row[action_at:] for row in rows] == [
        "upgrade",
        "downgrade",
        "reiterated",
        "initiated",
    ]
    assert all(len(row) <= action_at + len("reiterated") for row in [header, *rows])


def test_a_narrow_panel_gives_the_grades_no_more_than_their_share_of_the_room() -> None:
    change = AnalystAction(_DAY, "Bank", "A" * 60, "B" * 60, "up")

    header, row = actions_page(
        make_analysts(actions=(change,), actions_total=1)
    ).table.splitlines()

    assert len(row) <= LINE_WIDTH
    assert row.endswith("upgrade")
    assert header.index("firm") == _DATE_COLUMNS + _GAP_COLUMNS


@pytest.mark.parametrize("panel", [10, 78, 100, 122, 400])
def test_no_line_outgrows_the_width_it_was_built_for(panel: int) -> None:
    limit = layout_width(panel)
    long_action = AnalystAction(_DAY, "F" * 90, "G" * 90, "H" * 90, "x" * 90)
    analysts = make_analysts(
        recommendations=(
            _row("0m", 99, 1, 2, 3, 4),
            _row("-1m", 10**9, 1, 2, 3, 4),
            _row("-" + "9" * 80 + "m", 1, 2, 3, 4, 5),
        ),
        actions=(long_action,) * 3,
        actions_total=981,
    )
    anr = AnrData(analysts, Decimal(10**14))

    text = build_anr_text("S" * 90, anr, "U" * 90, _NOW, limit)
    page = actions_page(analysts, 0, limit)

    lines = [
        *text.header.splitlines(),
        *text.ratings.splitlines(),
        *text.target.splitlines(),
        *page.title.splitlines(),
        *page.table.splitlines(),
        page.status,
    ]
    assert max(len(line) for line in lines) <= limit


def test_a_block_that_has_nothing_to_show_is_still_titled_and_never_blank() -> None:
    empty = AnrData(
        AnalystView(
            recommendations=(),
            target=None,
            actions=(),
            actions_total=0,
            recommendations_updated_at=None,
        ),
        None,
    )

    text = _text(empty)

    for block in (text.ratings, text.target):
        assert block.startswith("─ ")
        assert block.splitlines()[-1] == "-"
