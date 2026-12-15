"""The pure side of the FA screen: its modes, availability, header and grid layout.

``FaState`` says what the screen reads, ``mode_reasons`` and ``period_reasons`` say what
a listing cannot show, ``header_line`` builds the line above the grid and
``build_layout`` turns a stored statement table into the cells of the grid at a given
width. All of it is pure, so what each figure is spelled as, how many periods fit and
that no row outgrows the width are decided here; the view test only checks that the
lines reach the screen.
"""

from __future__ import annotations

import datetime as dt
from decimal import Decimal

import pytest
from _instrument_fakes import make_statement_summary, make_statement_table
from portopt_db.instrument_views import (
    PeriodKind,
    StatementKind,
    StatementRow,
    StatementSummary,
)

from fund.tui._views.fa_layout import GAP, MIN_PERIODS, GridLine, build_layout
from fund.tui._views.fa_model import (
    MODE_LABELS,
    MODE_ORDER,
    FaData,
    FaMode,
    FaState,
    mode_reasons,
    period_reasons,
    status_line,
)
from fund.tui._views.fa_text import header_line
from fund.tui._views.instrument_format import UnitKind

_UTC = dt.timezone.utc
# Four hours after the stamp of ``make_statement_table``.
_NOW = dt.datetime(2026, 12, 12, 11, 0, tzinfo=_UTC)
_ELEVEN_DAYS_LATER = dt.datetime(2026, 12, 23, 7, 0, tzinfo=_UTC)
_COMPACT_WIDTH = 76
_FULL_WIDTH = 186
_ANNUAL_PERIODS = tuple(dt.date(2026 - year, 9, 27) for year in range(8))
_QUARTER_ENDS = (
    dt.date(2026, 9, 30),
    dt.date(2026, 6, 30),
    dt.date(2026, 3, 31),
    dt.date(2025, 12, 31),
)
_CURRENT = dt.date(2026, 12, 12)
_ANNUAL = PeriodKind.ANNUAL
_QUARTERLY = PeriodKind.QUARTERLY
_POINT = PeriodKind.POINT_IN_TIME


def _row(label: str, value: Decimal | None, count: int = 8) -> StatementRow:
    return StatementRow(label, (value,) * count)


def _income(**overrides):
    """An annual income statement of eight periods with a row of each unit."""
    fields = {
        "periods": _ANNUAL_PERIODS,
        "rows": (
            _row("Total Revenue", Decimal("114500000000")),
            _row("Diluted EPS", Decimal("6.425")),
            _row("Tax Rate For Calcs", Decimal("0.21")),
            _row("Basic Average Shares", Decimal("15400000000")),
            _row("Zzz Unlisted Line", Decimal("1234567.5")),
            _row("Net Income", None),
        ),
        **overrides,
    }
    return make_statement_table(**fields)


def _valuation():
    return make_statement_table(
        kind=StatementKind.VALUATION,
        period_kind=_POINT,
        periods=(_CURRENT, *_QUARTER_ENDS),
        rows=(
            _row("Market Cap", Decimal("3000000000000"), 5),
            _row("Trailing P/E", Decimal("31.525"), 5),
            _row("Enterprise Value/Revenue", None, 5),
        ),
        current_date=_CURRENT,
    )


def _summary(kind: StatementKind, period: PeriodKind) -> StatementSummary:
    return make_statement_summary(kind=kind, period_kind=period)


_FULL_OVERVIEW = (
    _summary(StatementKind.INCOME, _ANNUAL),
    _summary(StatementKind.INCOME, _QUARTERLY),
    _summary(StatementKind.BALANCE, _ANNUAL),
    _summary(StatementKind.BALANCE, _QUARTERLY),
    _summary(StatementKind.CASH_FLOW, _ANNUAL),
    _summary(StatementKind.CASH_FLOW, _QUARTERLY),
    _summary(StatementKind.VALUATION, _POINT),
)


def _without(overview, *, kind=None, period=None):
    return tuple(
        summary
        for summary in overview
        if summary.kind is not kind and summary.period_kind is not period
    )


# --- the state ---------------------------------------------------------------------


def test_the_screen_opens_on_the_annual_income_statement() -> None:
    state = FaState()

    assert state.mode is FaMode.INCOME
    assert state.period is PeriodKind.ANNUAL
    assert state.statement_args() == (StatementKind.INCOME, PeriodKind.ANNUAL)


def test_the_modes_are_in_the_order_of_the_chips() -> None:
    assert [MODE_LABELS[mode] for mode in MODE_ORDER] == [
        "Income",
        "Balance",
        "Cash flow",
        "Valuation",
        "Estimates",
        "Surprises",
    ]


@pytest.mark.parametrize(
    ("mode", "kind"),
    [
        (FaMode.INCOME, StatementKind.INCOME),
        (FaMode.BALANCE, StatementKind.BALANCE),
        (FaMode.CASH_FLOW, StatementKind.CASH_FLOW),
    ],
)
def test_a_statement_mode_reads_its_statement_for_the_chosen_period(
    mode: FaMode, kind: StatementKind
) -> None:
    state = FaState()
    state.select_mode(mode)

    assert state.statement_args() == (kind, PeriodKind.ANNUAL)
    state.select_period(PeriodKind.QUARTERLY)
    assert state.statement_args() == (kind, PeriodKind.QUARTERLY)


def test_the_valuation_reads_its_point_in_time_panel() -> None:
    state = FaState()
    state.select_mode(FaMode.VALUATION)

    assert state.statement_args() == (StatementKind.VALUATION, _POINT)


@pytest.mark.parametrize("mode", [FaMode.ESTIMATES, FaMode.SURPRISES])
def test_the_forward_modes_read_no_statement(mode: FaMode) -> None:
    state = FaState()
    state.select_mode(mode)

    assert state.statement_args() is None


def test_choosing_the_other_period_changes_the_read_key_and_back_restores_it() -> None:
    state = FaState()
    before = state.read_key()

    assert state.select_period(PeriodKind.QUARTERLY) is True

    assert state.period is PeriodKind.QUARTERLY
    assert state.read_key() != before
    assert state.select_period(PeriodKind.ANNUAL) is True
    assert state.period is PeriodKind.ANNUAL
    assert state.read_key() == before


def test_choosing_the_period_in_force_changes_nothing() -> None:
    state = FaState()
    before = state.read_key()

    state.select_period(PeriodKind.ANNUAL)

    assert state.read_key() == before


@pytest.mark.parametrize("mode", [FaMode.VALUATION, FaMode.ESTIMATES, FaMode.SURPRISES])
def test_a_mode_with_no_period_ignores_the_period_choice(mode: FaMode) -> None:
    state = FaState()
    state.select_mode(mode)
    before = (state.read_key(), state.statement_args(), state.period)

    assert state.select_period(PeriodKind.QUARTERLY) is False

    assert (state.read_key(), state.statement_args(), state.period) == before


def test_switching_the_mode_changes_the_read_key() -> None:
    state = FaState()
    keys = {state.read_key()}
    for mode in MODE_ORDER[1:]:
        state.select_mode(mode)
        keys.add(state.read_key())

    assert len(keys) == len(MODE_ORDER)


def test_the_period_is_kept_while_another_mode_is_shown() -> None:
    state = FaState()
    state.select_period(PeriodKind.QUARTERLY)
    state.select_mode(FaMode.VALUATION)
    state.select_mode(FaMode.BALANCE)

    assert state.statement_args() == (StatementKind.BALANCE, PeriodKind.QUARTERLY)


def test_the_point_in_time_is_no_period_to_choose() -> None:
    with pytest.raises(ValueError, match="annual or quarterly"):
        FaState().select_period(PeriodKind.POINT_IN_TIME)


# --- what a listing cannot show -----------------------------------------------------


def test_a_stock_with_every_group_greys_nothing() -> None:
    assert mode_reasons(_FULL_OVERVIEW, _ANNUAL) == {}
    assert period_reasons(_FULL_OVERVIEW, FaMode.INCOME) == {}
    assert status_line(_FULL_OVERVIEW, FaState()) == ""


def test_a_stock_with_only_annual_statements_greys_the_quarterly_period() -> None:
    overview = _without(_FULL_OVERVIEW, period=_QUARTERLY)

    reasons = period_reasons(overview, FaMode.INCOME)

    assert set(reasons) == {PeriodKind.QUARTERLY}
    assert "Quarterly" in reasons[PeriodKind.QUARTERLY]
    assert "Income" in reasons[PeriodKind.QUARTERLY]
    assert reasons[PeriodKind.QUARTERLY] in status_line(overview, FaState())


def test_a_stock_with_no_cash_flow_rows_greys_the_cash_flow_mode() -> None:
    overview = _without(_FULL_OVERVIEW, kind=StatementKind.CASH_FLOW)

    reasons = mode_reasons(overview, _ANNUAL)

    assert set(reasons) == {FaMode.CASH_FLOW}
    assert reasons[FaMode.CASH_FLOW].startswith("Cash flow")
    assert reasons[FaMode.CASH_FLOW] in status_line(overview, FaState())


def test_the_status_line_names_the_greyed_statements_once_for_the_period() -> None:
    overview = (
        _summary(StatementKind.INCOME, _ANNUAL),
        _summary(StatementKind.INCOME, _QUARTERLY),
    )

    line = status_line(overview, FaState())

    assert "Balance, Cash flow: none stored (annual)" in line
    assert "Valuation: none stored" in line
    assert line.count("none stored") == 2


def test_a_mode_is_greyed_for_the_period_in_force_only() -> None:
    overview = (
        _summary(StatementKind.INCOME, _ANNUAL),
        _summary(StatementKind.BALANCE, _QUARTERLY),
    )

    assert set(mode_reasons(overview, _ANNUAL)) == {
        FaMode.BALANCE,
        FaMode.CASH_FLOW,
        FaMode.VALUATION,
    }
    assert set(mode_reasons(overview, _QUARTERLY)) == {
        FaMode.INCOME,
        FaMode.CASH_FLOW,
        FaMode.VALUATION,
    }


def test_a_listing_with_no_statement_group_greys_nothing() -> None:
    assert mode_reasons((), _ANNUAL) == {}
    assert period_reasons((), FaMode.INCOME) == {}
    assert status_line((), FaState()) == ""


def test_a_forward_mode_known_to_hold_nothing_is_greyed_with_its_reason() -> None:
    estimates = mode_reasons(_FULL_OVERVIEW, _ANNUAL, {FaMode.ESTIMATES})
    surprises = mode_reasons(_FULL_OVERVIEW, _ANNUAL, {FaMode.SURPRISES})

    assert estimates == {FaMode.ESTIMATES: "no estimates stored"}
    assert surprises == {FaMode.SURPRISES: "no earnings surprises stored"}


def test_a_fund_still_greys_a_forward_mode_that_was_found_empty() -> None:
    reasons = mode_reasons((), _ANNUAL, {FaMode.ESTIMATES, FaMode.SURPRISES})

    assert set(reasons) == {FaMode.ESTIMATES, FaMode.SURPRISES}


def test_the_status_line_says_which_forward_mode_has_nothing_stored() -> None:
    state = FaState()
    state.select_mode(FaMode.ESTIMATES)

    line = status_line(_FULL_OVERVIEW, state, {FaMode.ESTIMATES, FaMode.SURPRISES})

    assert "no estimates stored" in line
    assert "no earnings surprises stored" in line
    assert status_line(_FULL_OVERVIEW, state, ()) == status_line(_FULL_OVERVIEW, state)


def test_the_forward_reasons_come_in_the_order_of_the_chips() -> None:
    line = status_line((), FaState(), {FaMode.SURPRISES, FaMode.ESTIMATES})

    assert line.index("no estimates stored") < line.index("no earnings surprises")


def test_what_the_screen_reads_holds_no_forward_view_until_one_is_read() -> None:
    fa_read = FaData(table=None, overview=(), instrument_type=None)

    assert fa_read.estimates is None
    assert fa_read.surprises is None


def test_the_period_toggle_is_explained_in_a_mode_that_has_no_period() -> None:
    state = FaState()
    state.select_mode(FaMode.VALUATION)

    line = status_line(_FULL_OVERVIEW, state)

    assert "Annual" in line
    assert "Quarterly" in line
    assert "statements" in line


# --- the header --------------------------------------------------------------------


def test_the_header_names_symbol_mode_period_currency_latest_period_and_age() -> None:
    header = header_line("AAA", FaState(), _income(), _NOW)

    assert header == "FA AAA  Income  annual  USD  latest 2026-09-27  fetched 4 h"


def test_the_header_flags_a_table_older_than_ten_days_as_stale_with_its_age() -> None:
    header = header_line("AAA", FaState(), _income(), _ELEVEN_DAYS_LATER)

    assert "stale" in header
    assert "fetched 11.0 d" in header


def test_a_fresh_table_shows_its_age_and_no_flag() -> None:
    assert "stale" not in header_line("AAA", FaState(), _income(), _NOW)


def test_a_table_with_no_stamp_is_stale_and_says_the_age_is_unknown() -> None:
    header = header_line("AAA", FaState(), _income(fetched_at=None), _NOW)

    assert "stale" in header
    assert "fetched unknown" in header


def test_a_table_with_no_currency_says_so() -> None:
    header = header_line("AAA", FaState(), _income(currency=None), _NOW)

    assert "currency not stored" in header


def test_the_header_says_how_many_periods_the_grid_shows_of_those_stored() -> None:
    header = header_line("AAA", FaState(), _income(), _NOW, shown_periods=4)

    assert header == (
        "FA AAA  Income  annual  USD  latest 2026-09-27  "
        "showing 4 of 8 periods  fetched 4 h"
    )


@pytest.mark.parametrize("shown", [8, 9, None])
def test_the_header_adds_nothing_when_every_stored_period_is_shown(
    shown: int | None,
) -> None:
    header = header_line("AAA", FaState(), _income(), _NOW, shown_periods=shown)

    assert header == "FA AAA  Income  annual  USD  latest 2026-09-27  fetched 4 h"


def test_the_periods_note_keeps_the_stale_flag_and_the_age_last() -> None:
    header = header_line(
        "AAA", FaState(), _income(), _ELEVEN_DAYS_LATER, shown_periods=4
    )

    assert header.endswith("showing 4 of 8 periods  stale, fetched 11.0 d")


def test_the_header_of_a_mode_with_no_table_ignores_the_shown_periods() -> None:
    state = FaState()
    state.select_mode(FaMode.ESTIMATES)

    assert header_line("AAA", state, None, _NOW, shown_periods=2) == "FA AAA  Estimates"


def test_the_header_of_the_valuation_names_its_point_in_time_columns() -> None:
    state = FaState()
    state.select_mode(FaMode.VALUATION)

    header = header_line("AAA", state, _valuation(), _NOW)

    assert header.startswith("FA AAA  Valuation  point in time  USD  latest 2026-12-12")


def test_the_header_of_a_mode_with_no_table_is_the_symbol_and_the_mode() -> None:
    state = FaState()
    state.select_mode(FaMode.ESTIMATES)

    assert header_line("AAA", state, None, _NOW) == "FA AAA  Estimates"


def test_a_symbol_in_the_header_loses_its_escapes_and_is_cut() -> None:
    header = header_line("A\x1b[2JA" + "B" * 40, FaState(), None, _NOW)

    assert "\x1b" not in header
    assert len(header) < 40


# --- the grid ----------------------------------------------------------------------


def _labels(table, available=_FULL_WIDTH) -> list[str]:
    return [line.label for line in build_layout(table, available).lines]


def _line(table, label: str, available=_FULL_WIDTH) -> GridLine:
    layout = build_layout(table, available)
    return next(line for line in layout.lines if line.label.startswith(label))


def test_catalogued_rows_come_first_in_reading_order_and_unknown_ones_last() -> None:
    labels = _labels(_income())

    assert labels[-1] == "Zzz Unlisted Line"
    assert labels.index("Total Revenue") < labels.index("Diluted EPS")
    assert labels.index("Diluted EPS") < labels.index("Zzz Unlisted Line")
    assert labels.index("Net Income") < labels.index("Zzz Unlisted Line")


def test_each_figure_is_spelled_for_its_unit() -> None:
    table = _income()

    assert _line(table, "Total Revenue").cells[0] == "114.5B USD"
    assert _line(table, "Diluted EPS").cells[0] == "6.43 USD"
    assert _line(table, "Tax Rate For Calcs").cells[0] == "21.0%"
    assert _line(table, "Basic Average Shares").cells[0] == "15.4B"


def test_a_missing_value_prints_a_dash() -> None:
    assert set(_line(_income(), "Net Income").cells) == {"-"}


def test_a_figure_with_no_table_currency_carries_none() -> None:
    table = _income(currency=None)

    assert _line(table, "Total Revenue").cells[0] == "114.5B"
    assert _line(table, "Diluted EPS").cells[0] == "6.43"


def test_the_unlisted_rows_sit_under_a_heading_naming_their_unit_as_unknown() -> None:
    layout = build_layout(_income(), _FULL_WIDTH)

    headings = [line for line in layout.lines if line.heading]
    unknown = next(line for line in layout.lines if line.label == "Zzz Unlisted Line")

    assert [line.label for line in headings] == ["Other (unit not known)"]
    assert layout.lines.index(headings[0]) == layout.lines.index(unknown) - 1
    assert unknown.cells[0] == "1234567.5"


def test_a_line_item_row_keeps_its_stored_row_and_a_heading_keeps_none() -> None:
    lines = build_layout(_income(), _FULL_WIDTH).lines

    items = [line for line in lines if not line.heading]
    stored = {line.source.row.line_item: line.source for line in items if line.source}
    assert set(stored) == {
        "Total Revenue",
        "Diluted EPS",
        "Net Income",
        "Basic Average Shares",
        "Tax Rate For Calcs",
        "Zzz Unlisted Line",
    }
    assert len(stored) == len(items)
    assert stored["Total Revenue"].unit is UnitKind.MONEY
    assert stored["Zzz Unlisted Line"].known is False
    assert [line.source for line in lines if line.heading] == [None]


def test_a_wide_grid_adds_a_trailing_note_to_the_unknown_row() -> None:
    layout = build_layout(_income(), _FULL_WIDTH)

    unknown = next(line for line in layout.lines if line.label == "Zzz Unlisted Line")
    known = next(line for line in layout.lines if line.label == "Total Revenue")
    assert layout.note_width > 0
    assert unknown.note == "unit not known"
    assert known.note == ""


def test_a_compact_grid_keeps_its_period_columns_and_drops_the_trailing_note() -> None:
    layout = build_layout(_income(), _COMPACT_WIDTH)

    assert layout.note_width == 0
    assert len(layout.headings) == MIN_PERIODS


def test_a_table_with_no_unknown_row_has_no_note_column_and_no_heading() -> None:
    table = _income(rows=(_row("Total Revenue", Decimal(1)),))

    layout = build_layout(table, _FULL_WIDTH)

    assert layout.note_width == 0
    assert not any(line.heading for line in layout.lines)


def test_four_period_columns_fit_at_eighty_columns_and_all_eight_when_wide() -> None:
    narrow = build_layout(_income(), _COMPACT_WIDTH)
    wide = build_layout(_income(), _FULL_WIDTH)

    assert narrow.headings == tuple(day.isoformat() for day in _ANNUAL_PERIODS[:4])
    assert len(wide.headings) == 8


def test_a_quarterly_table_shows_as_many_periods_as_fit_when_wide() -> None:
    periods = tuple(dt.date(2026, 9, 30) - dt.timedelta(days=91 * n) for n in range(12))
    rows = (_row("Total Revenue", Decimal("114500000000"), 12),)
    table = _income(period_kind=_QUARTERLY, periods=periods, rows=rows)

    layout = build_layout(table, _FULL_WIDTH)

    assert MIN_PERIODS < len(layout.headings) <= 12
    assert layout.headings[0] == periods[0].isoformat()


@pytest.mark.parametrize("available", [60, 76, 100, 120, 186, 250])
def test_no_row_is_wider_than_the_width_it_was_given(available: int) -> None:
    layout = build_layout(_income(), available)

    total = layout.label_width + sum(width + GAP for width in layout.widths)
    if layout.note_width:
        total += layout.note_width + GAP
    assert total <= available
    for line in layout.lines:
        assert len(line.label) <= layout.label_width
        assert len(line.cells) == len(layout.widths)
        for cell, width in zip(line.cells, layout.widths, strict=True):
            assert len(cell) <= width


def test_the_valuation_names_the_current_panel_then_the_quarter_ends() -> None:
    layout = build_layout(_valuation(), _COMPACT_WIDTH)

    assert layout.headings == (
        "Current 2026-12-12",
        "2026-09-30",
        "2026-06-30",
        "2026-03-31",
    )
    assert layout.lines[0].label == "Market Cap"
    assert layout.lines[0].cells[0] == "3.0T USD"
    assert _line(_valuation(), "Trailing P/E").cells[0] == "31.53"


def test_the_valuation_keeps_its_longest_label_at_eighty_columns() -> None:
    assert "Enterprise Value/Revenue" in _labels(_valuation(), _COMPACT_WIDTH)


def test_a_long_label_is_cut_with_an_ellipsis_to_the_label_column() -> None:
    long_label = "Net Income From Continuing Operation Net Minority Interest"
    table = _income(rows=(_row(long_label, Decimal(1)),))

    layout = build_layout(table, _COMPACT_WIDTH)

    shown = layout.lines[0].label
    assert len(shown) == layout.label_width
    assert shown.endswith("…")
    assert long_label.startswith(shown[:-1])


def test_a_label_with_markup_and_an_escape_is_kept_as_literal_text() -> None:
    table = _income(rows=(_row("[red]Odd[/] \x1b[2Jline", Decimal(1)),))

    labels = _labels(table)

    assert "[red]Odd[/] [2Jline" in labels
    assert not any("\x1b" in label for label in labels)


def test_a_huge_or_not_a_number_value_never_breaks_the_grid() -> None:
    values = (Decimal("1E+300"), Decimal("NaN"), Decimal("-0.001"), None) * 2
    table = _income(rows=(StatementRow("Total Revenue", values),))

    layout = build_layout(table, _COMPACT_WIDTH)

    cells = layout.lines[0].cells
    assert len(cells) == len(layout.widths)
    assert all(
        len(cell) <= width for cell, width in zip(cells, layout.widths, strict=True)
    )
    assert "None" not in "".join(cells)


def test_a_row_shorter_than_the_periods_is_padded_with_dashes() -> None:
    table = _income(rows=(StatementRow("Total Revenue", (Decimal(5),)),))

    layout = build_layout(table, _FULL_WIDTH)

    assert layout.lines[0].cells[1:] == ("-",) * 7


def test_an_empty_table_gives_an_empty_grid_with_its_periods() -> None:
    layout = build_layout(_income(rows=()), _FULL_WIDTH)

    assert layout.lines == ()
    assert len(layout.headings) == 8
