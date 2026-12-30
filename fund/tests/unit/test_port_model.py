"""The words and tables of the PORT screen, on hand-built figures.

Pure functions, so nothing here needs a terminal or a database. How the figures are
computed is pinned by the measure and breakdown tests; here the question is how they
read.
"""

from __future__ import annotations

import datetime as dt
from typing import Any

import pytest

from fund.analysis_types import (
    CASH_LABEL,
    NOT_KNOWN_LABEL,
    BehaviourFigures,
    BenchmarkNote,
    EarnedByGrouping,
    HoldingFacts,
    MadeOfGrouping,
    RollingFigure,
    Slice,
)
from fund.tui._views.port_model import (
    earned_by_lines,
    growth_heading,
    growth_line,
    growth_series,
    made_of_lines,
    rolling_heading,
    rolling_line,
    rolling_sentence,
    rolling_series,
    slice_rows,
    summary_lines,
    uses_estimates,
)

_FIRST_DAY = dt.date(2026, 1, 5)


def _days(count: int) -> tuple[dt.date, ...]:
    return tuple(_FIRST_DAY + dt.timedelta(days=at) for at in range(count))


def _figures(**changes: Any) -> BehaviourFigures:
    values: dict[str, Any] = {
        "annual_return": 0.081,
        "volatility": 0.11,
        "sharpe": 0.74,
        "sortino": 1.02,
        "max_drawdown": 0.143,
        "best_day": 0.031,
        "worst_day": -0.04,
        "beta": 0.81,
        "tracking_error": 0.042,
        "benchmark_from": _FIRST_DAY,
        "dates": _days(30),
        "growth": tuple(100.0 + at for at in range(30)),
        "benchmark_growth": tuple(100.0 + at / 2 for at in range(30)),
        "rolling": (),
    }
    return BehaviourFigures(**(values | changes))


def test_the_summary_reads_the_yearly_figures_and_the_benchmark() -> None:
    assert summary_lines(_figures(), "SXR8.DE", None) == (
        "Return a year 8.1%  Volatility 11.0%  Sharpe 0.74  Sortino 1.02",
        "Max drawdown -14.3%  Best day 3.1%  Worst day -4.0% · 30 daily returns",
        "Against SXR8.DE: beta 0.81, tracking error 4.2%",
    )


def test_a_flat_series_reads_a_dash_and_never_infinity() -> None:
    flat = _figures(
        sharpe=None, sortino=None, beta=None, tracking_error=None, volatility=0.0
    )

    first, _second, third = summary_lines(flat, "SXR8.DE", None)

    assert "Sharpe —  Sortino —" in first
    assert third == "Against SXR8.DE: beta —, tracking error —"
    assert "inf" not in first


def test_a_benchmark_that_starts_late_says_from_when() -> None:
    days = _days(30)
    late = (None,) * 10 + (100.0,) * 20

    line = summary_lines(
        _figures(benchmark_from=days[10], benchmark_growth=late), "BENCH", None
    )[2]

    assert line.endswith(f", compared from {days[10]}")


def test_a_benchmark_that_ends_early_says_to_when() -> None:
    days = _days(30)
    ends = (100.0,) * 24 + (None,) * 6

    line = summary_lines(_figures(benchmark_growth=ends), "BENCH", None)[2]

    assert line.endswith(f", compared to {days[23]}")


def test_a_benchmark_a_few_days_short_at_the_end_is_not_called_out() -> None:
    four_short = (100.0,) * 26 + (None,) * 4

    line = summary_lines(_figures(benchmark_growth=four_short), "BENCH", None)[2]

    assert "compared" not in line


def test_without_a_benchmark_the_reason_is_the_third_line() -> None:
    bare = _figures(
        beta=None, tracking_error=None, benchmark_from=None, benchmark_growth=()
    )

    third = summary_lines(bare, None, BenchmarkNote.NOT_SET)[2]

    assert third == "the mandate names no benchmark"


def test_a_benchmark_sharing_no_day_says_so() -> None:
    apart = _figures(
        beta=None, tracking_error=None, benchmark_from=None, benchmark_growth=()
    )

    third = summary_lines(apart, "BENCH", None)[2]

    assert third == "Against BENCH: no day of this history to compare"


def _late_benchmark() -> BehaviourFigures:
    days = _days(4)
    return _figures(
        dates=days,
        growth=(100.0, 125.0, 150.0, 100.0),
        benchmark_from=days[1],
        benchmark_growth=(None, 100.0, 104.0, 110.0),
    )


def test_a_late_benchmark_starts_both_growth_lines_on_its_first_day() -> None:
    days = _days(4)

    series = growth_series(_late_benchmark())

    assert (series.since, series.dates) == (days[1], days[1:])
    assert series.portfolio == pytest.approx((100.0, 120.0, 80.0))
    assert series.benchmark == (100.0, 104.0, 110.0)


@pytest.mark.parametrize(
    "changes", [{}, {"benchmark_from": None, "benchmark_growth": ()}]
)
def test_the_growth_is_left_whole_without_a_late_benchmark(
    changes: dict[str, Any],
) -> None:
    figures = _figures(**changes)

    series = growth_series(figures)

    assert series.since is None
    assert series.dates == figures.dates
    assert series.portfolio == figures.growth
    assert series.benchmark == figures.benchmark_growth


def test_the_line_that_stands_in_for_the_growth_chart() -> None:
    whole = growth_series(_figures())
    assert growth_line("Growth of 100", whole, "BENCH") == (
        "Growth of 100: portfolio 129.0, BENCH 114.5 (a taller panel draws it)"
    )
    alone = growth_series(_figures(benchmark_growth=(), benchmark_from=None))
    assert "BENCH" not in growth_line("Growth of 100", alone, "BENCH")


def test_the_heading_and_line_of_a_late_benchmark_name_the_common_day() -> None:
    series = growth_series(_late_benchmark())
    named = f"Growth of 100 from {_days(4)[1]}"

    assert growth_heading("Growth of 100", series) == named
    assert growth_line("Growth of 100", series, "BENCH") == (
        f"{named}: portfolio 80.0, BENCH 110.0 (a taller panel draws it)"
    )


def test_the_rolling_heading_marks_the_figure_followed() -> None:
    assert rolling_heading(RollingFigure.SHARPE) == (
        "Rolling 6 months: volatility [Sharpe] beta"
    )


def test_a_short_history_says_why_there_is_no_rolling_figure() -> None:
    short = _figures()

    assert rolling_series(short, RollingFigure.VOLATILITY) is None
    assert rolling_sentence(short, RollingFigure.VOLATILITY) == (
        "rolling figures need more than 126 daily returns; this history has 30"
    )


def test_rolling_volatility_is_in_percent_from_its_first_value() -> None:
    days = _days(30)
    rolling = (None,) * 27 + (0.10, 0.11, 0.12)

    series = rolling_series(_figures(rolling=rolling), RollingFigure.VOLATILITY)

    assert series is not None
    assert (series.dates, series.unit) == (days[27:], "%")
    assert [round(value, 1) for value in series.values] == [10.0, 11.0, 12.0]
    assert rolling_line(series) == (
        f"latest 12.0% on {days[-1]} (a taller panel draws it)"
    )


def test_a_rolling_ratio_has_no_unit_and_reads_its_last_value() -> None:
    days = _days(30)
    rolling = (None,) * 26 + (0.5, 0.7, 0.9, None)

    series = rolling_series(_figures(rolling=rolling), RollingFigure.BETA)

    assert series is not None
    assert series.unit == ""
    assert rolling_line(series).startswith(f"latest 0.90 on {days[28]}")


def test_a_rolling_figure_without_any_value_says_so() -> None:
    empty = _figures(rolling=(None,) * 30)

    assert rolling_series(empty, RollingFigure.BETA) is None
    assert rolling_sentence(empty, RollingFigure.BETA) == (
        "no rolling beta can be worked out over this history"
    )


def _weights() -> tuple[Slice, ...]:
    return (
        Slice("fixed_income", 0.5, None),
        Slice(CASH_LABEL, 0.3, None),
        Slice(NOT_KNOWN_LABEL, 0.2, None),
    )


def _parts() -> tuple[Slice, ...]:
    return (
        Slice("AAA", 0.6, 0.12),
        Slice(CASH_LABEL, 0.1, 0.0),
        Slice("BBB", 0.3, -0.03),
    )


def test_slices_keep_their_order_with_weight_and_bar() -> None:
    rows = slice_rows(_weights(), width=60)

    assert [row.split()[0] for row in rows] == ["fixed", "cash", "not"]
    assert rows[0].count("█") == 20
    assert rows[1].count("█") == 12


def test_a_negative_part_shows_its_number_and_no_bar() -> None:
    gain, cash, loss = slice_rows(_parts(), width=60)

    assert "12.0%" in gain and "█" in gain
    assert "█" not in cash
    assert "-3.0%" in loss and "█" not in loss


def test_slice_rows_fit_a_narrow_panel() -> None:
    long = (Slice("Communication Services\x1b[2J", 1.0, 0.1),)

    for width in (40, 50, 76):
        (row,) = slice_rows(long, width=width)
        assert len(row) <= width
        assert "\x1b" not in row


def test_the_return_parts_are_labelled_average_and_add_up() -> None:
    lines = earned_by_lines(
        EarnedByGrouping.HOLDING, _parts(), width=76, estimated=False
    )

    assert lines[0] == "Earned by  [holding] sector"
    assert "average (arithmetic) yearly return, 9.0%" in lines[1]
    assert "not compounded" in lines[1]
    assert lines[2].split() == ["Weight", "Part"]
    assert lines[2].index("Weight") + len("Weight") == (
        lines[3].index("60.0%") + len("60.0%")
    )


def test_a_sector_table_built_on_fund_weights_says_they_are_estimates() -> None:
    by_sector = made_of_lines(
        MadeOfGrouping.SECTOR, _weights(), width=76, estimated=True
    )
    by_currency = made_of_lines(
        MadeOfGrouping.CURRENCY, _weights(), width=76, estimated=True
    )
    earned = earned_by_lines(
        EarnedByGrouping.SECTOR, _parts(), width=76, estimated=True
    )

    assert by_sector[0] == "Made of  asset class [sector] currency"
    assert "estimates" in by_sector[-1]
    assert "estimates" in earned[-1]
    assert "estimates" not in "\n".join(by_currency)


def test_only_an_analysed_fund_makes_a_table_an_estimate() -> None:
    facts = {
        "FUND": HoldingFacts("equity", (("Energy", 0.5),), True, "EUR"),
        "AAA": HoldingFacts("equity", (("Energy", 1.0),), False, "EUR"),
    }

    assert uses_estimates(("AAA", "FUND"), facts)
    assert not uses_estimates(("AAA", "NOPE"), facts)
