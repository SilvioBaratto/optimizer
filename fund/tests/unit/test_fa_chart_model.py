"""What the FA ``g`` key charts, decided from a stored statement row without a terminal.

``plan_chart`` turns the grid's selected row into the points of one line item across the
loaded periods (oldest to newest) or into the sentence that says why there is no chart,
and ``chart_rows`` sizes the chart for the panel. Both are pure, so which values are
skipped, which unit the axis carries and when the panel counts as too small are decided
here; the view test only checks that the chart opens, refuses and closes.
"""

from __future__ import annotations

import datetime as dt
from decimal import Decimal

import pytest
from _instrument_fakes import make_statement_table
from portopt_db.instrument_views import PeriodKind, StatementKind, StatementRow

from fund.tui._views.fa_chart_model import (
    MIN_CHART_ROWS,
    MIN_VIEW_ROWS,
    NEEDS_TWO_VALUES,
    NO_LINE_ITEM,
    TOO_SMALL,
    chart_rows,
    plan_chart,
)
from fund.tui._views.instrument_format import UnitKind
from fund.tui._views.statement_catalogue import ArrangedRow

_PERIODS = tuple(dt.date(2026 - number, 9, 27) for number in range(5))
_ROOMY = 48
_FETCHED = dt.datetime(2026, 12, 12, 7, 0, tzinfo=dt.timezone.utc)


def _arranged(
    label: str = "Total Revenue",
    values: tuple[Decimal | None, ...] = (
        Decimal(5),
        Decimal(4),
        Decimal(3),
        Decimal(2),
        Decimal(1),
    ),
    unit: UnitKind = UnitKind.MONEY,
) -> ArrangedRow:
    return ArrangedRow(StatementRow(label, values), unit, True, "Revenue")


def _table(**overrides):
    fields = {"periods": _PERIODS, "fetched_at": _FETCHED, **overrides}
    return make_statement_table(**fields)


def _plan(row=None, table=None, view_rows=_ROOMY):
    return plan_chart(row or _arranged(), table or _table(), view_rows)


def test_a_row_with_five_values_is_charted_oldest_to_newest() -> None:
    plan = _plan()

    assert plan.note == ""
    assert plan.points is not None
    assert plan.points.dates == tuple(reversed(_PERIODS))
    assert plan.points.values == (1.0, 2.0, 3.0, 4.0, 5.0)
    assert plan.points.label == "Total Revenue"


def test_a_missing_value_is_skipped_not_drawn_as_zero() -> None:
    values = (Decimal(5), None, Decimal(3), None, Decimal(1))

    plan = _plan(_arranged(values=values))

    assert plan.points is not None
    assert plan.points.values == (1.0, 3.0, 5.0)
    assert plan.points.dates == (_PERIODS[4], _PERIODS[2], _PERIODS[0])


def test_a_row_with_a_single_value_says_it_cannot_be_drawn() -> None:
    values = (Decimal(5), None, None, None, None)

    plan = _plan(_arranged(values=values))

    assert plan.points is None
    assert plan.note == NEEDS_TWO_VALUES
    assert NEEDS_TWO_VALUES == "needs at least 2 values to draw a chart"


def test_a_row_with_no_value_at_all_says_the_same() -> None:
    plan = _plan(_arranged(values=(None,) * 5))

    assert (plan.points, plan.note) == (None, NEEDS_TWO_VALUES)


def test_a_value_that_is_not_a_finite_number_is_skipped() -> None:
    values = (Decimal("NaN"), Decimal("Infinity"), Decimal(3), Decimal(2), Decimal(1))

    plan = _plan(_arranged(values=values))

    assert plan.points is not None
    assert plan.points.values == (1.0, 2.0, 3.0)


def test_a_value_beyond_a_floats_range_is_skipped() -> None:
    values = (Decimal("1E400"), Decimal(2), Decimal(1), None, None)

    plan = _plan(_arranged(values=values))

    assert plan.points is not None
    assert plan.points.values == (1.0, 2.0)


def test_a_row_shorter_than_the_periods_counts_the_missing_ones_as_none() -> None:
    plan = _plan(_arranged(values=(Decimal(2), Decimal(1))))

    assert plan.points is not None
    assert plan.points.values == (1.0, 2.0)
    assert plan.points.dates == (_PERIODS[1], _PERIODS[0])


def test_no_selected_row_says_to_pick_a_line_item() -> None:
    plan = plan_chart(None, _table(), _ROOMY)

    assert (plan.points, plan.note) == (None, NO_LINE_ITEM)


def test_the_panel_is_too_small_below_twenty_four_rows() -> None:
    assert _plan(view_rows=MIN_VIEW_ROWS - 1).note == TOO_SMALL
    assert _plan(view_rows=MIN_VIEW_ROWS - 1).points is None
    assert _plan(view_rows=MIN_VIEW_ROWS).points is not None
    assert TOO_SMALL == "the panel is too small for a chart"


def test_a_row_that_cannot_be_drawn_is_told_so_before_the_panel_size_is() -> None:
    plan = _plan(_arranged(values=(Decimal(1), None, None, None, None)), view_rows=10)

    assert plan.note == NEEDS_TWO_VALUES


@pytest.mark.parametrize(
    ("unit", "currency", "expected"),
    [
        (UnitKind.MONEY, "USD", "USD"),
        (UnitKind.PER_SHARE, "EUR", "EUR"),
        (UnitKind.MONEY, "GBp", "pence"),
        (UnitKind.MONEY, None, ""),
        (UnitKind.COUNT, "USD", ""),
        (UnitKind.RATIO, "USD", ""),
        (UnitKind.PERCENT, "USD", ""),
        (UnitKind.UNKNOWN, "USD", ""),
    ],
)
def test_only_money_and_per_share_rows_carry_the_currency_as_their_unit(
    unit: UnitKind, currency: str | None, expected: str
) -> None:
    plan = _plan(_arranged(unit=unit), _table(currency=currency))

    assert plan.points is not None
    assert plan.points.unit == expected


def test_a_row_the_catalogue_does_not_list_is_charted_under_its_raw_label() -> None:
    row = ArrangedRow(
        StatementRow("Zzz Unlisted Line", (Decimal(2), Decimal(1), None, None, None)),
        UnitKind.UNKNOWN,
        False,
        "Other",
    )

    plan = _plan(row)

    assert plan.points is not None
    assert plan.points.label == "Zzz Unlisted Line"
    assert plan.points.unit == ""


def test_a_label_with_an_escape_and_markup_loses_the_escape_and_is_cut() -> None:
    row = _arranged(label="[red]Odd[/]\x1b[2J" + "L" * 100)

    plan = _plan(row)

    assert plan.points is not None
    assert "\x1b" not in plan.points.label
    assert plan.points.label.startswith("[red]Odd[/]")
    assert len(plan.points.label) <= 60


def test_the_chart_is_as_of_the_day_the_table_was_fetched() -> None:
    assert _plan().points.asof == dt.date(2026, 12, 12)


def test_a_table_with_no_fetch_stamp_is_as_of_its_newest_charted_period() -> None:
    plan = _plan(table=_table(fetched_at=None))

    assert plan.points is not None
    assert plan.points.asof == _PERIODS[0]


def test_the_valuation_charts_the_current_panel_after_the_quarter_ends() -> None:
    current = dt.date(2026, 12, 12)
    periods = (current, dt.date(2026, 9, 30), dt.date(2026, 6, 30))
    table = make_statement_table(
        kind=StatementKind.VALUATION,
        period_kind=PeriodKind.POINT_IN_TIME,
        periods=periods,
        fetched_at=_FETCHED,
        current_date=current,
    )
    row = _arranged("Trailing P/E", (Decimal(30), Decimal(29), Decimal(28)))

    plan = plan_chart(row, table, _ROOMY)

    assert plan.points is not None
    assert plan.points.dates == tuple(reversed(periods))
    assert plan.points.values == (28.0, 29.0, 30.0)


def test_the_chart_takes_two_fifths_of_the_panel_and_never_under_eight_rows() -> None:
    assert chart_rows(MIN_VIEW_ROWS) == 9
    assert chart_rows(48) == 19
    assert chart_rows(10) == MIN_CHART_ROWS
    assert chart_rows(0) == MIN_CHART_ROWS
