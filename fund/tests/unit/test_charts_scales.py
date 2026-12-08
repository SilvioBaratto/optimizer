"""Scales, tick selection, rebasing and drawdown for the chart engine."""

from __future__ import annotations

import dataclasses
import datetime as dt
import itertools
import math
import random

import pytest

from fund.tui.charts.model import Ohlc, Pane, Series, SeriesKind, Window, YScale
from fund.tui.charts.scales import (
    LinearScale,
    LogScale,
    date_ticks,
    drawdown,
    format_tick,
    log_ticks,
    make_scale,
    nice_ticks,
    positive_only,
    rebase,
    rebase_pane,
)

_NICE_MANTISSAS = (1.0, 2.0, 2.5, 5.0, 10.0)


def _assert_nice_step(ticks: tuple[float, ...]) -> None:
    """Check that equally spaced ticks sit on a 1, 2, 2.5 or 5 times 10**n step."""
    step = ticks[1] - ticks[0]
    mantissa = step / 10.0 ** math.floor(math.log10(step))
    assert any(abs(mantissa - nice) < 1e-6 for nice in _NICE_MANTISSAS), step
    for earlier, later in itertools.pairwise(ticks):
        assert later - earlier == pytest.approx(step, rel=1e-5)
    for tick in ticks:
        assert tick / step == pytest.approx(round(tick / step), rel=1e-6, abs=1e-5)


def _is_day_label(label: str) -> bool:
    day, month = label.split(" ")
    return len(day) == 2 and day.isdigit() and month.isalpha()


def _line(label: str, x: tuple[float, ...], y: tuple[float | None, ...]) -> Series:
    return Series(SeriesKind.LINE, label, "price", x=x, y=y)


def test_nice_ticks_are_round_and_inside_the_range() -> None:
    ticks = nice_ticks(0.0, 100.0, 5)

    assert ticks == (0.0, 20.0, 40.0, 60.0, 80.0, 100.0)
    _assert_nice_step(ticks)


def test_nice_ticks_use_two_and_a_half_steps_and_clean_floats() -> None:
    assert nice_ticks(0.0, 10.0, 4) == (0.0, 2.5, 5.0, 7.5, 10.0)
    assert nice_ticks(0.0, 0.5, 5) == (0.0, 0.1, 0.2, 0.3, 0.4, 0.5)


def test_nice_ticks_keep_negative_ranges_ascending_and_inside() -> None:
    ticks = nice_ticks(-0.23, 0.07, 6)

    assert list(ticks) == sorted(ticks)
    assert all(-0.23 <= tick <= 0.07 for tick in ticks)
    assert 0.0 in ticks


def test_nice_ticks_hold_for_random_ranges() -> None:
    rng = random.Random(20261206)  # noqa: S311 - seeded so a failure reproduces
    for _ in range(500):
        lo = rng.uniform(-1.0, 1.0) * 10.0 ** rng.uniform(-3, 5)
        hi = lo + 10.0 ** rng.uniform(-3, 4)
        target = rng.randint(2, 12)

        ticks = nice_ticks(lo, hi, target)

        assert len(ticks) <= target + 1
        assert list(ticks) == sorted(set(ticks))
        assert all(lo <= tick <= hi for tick in ticks)
        if len(ticks) >= 2:
            _assert_nice_step(ticks)


@pytest.mark.parametrize(
    ("lo", "hi", "target"),
    [
        (5.0, 5.0, 5),
        (9.0, 1.0, 5),
        (0.0, math.nan, 5),
        (math.nan, 1.0, 5),
        (0.0, math.inf, 5),
        (-math.inf, 1.0, 5),
        (-1e308, 1e308, 5),
        (0.0, 1.5e308, 1),
        (0.0, 5e-324, 5),
        (0.0, 1.0, 0),
    ],
)
def test_nice_ticks_return_nothing_for_degenerate_input(
    lo: float, hi: float, target: int
) -> None:
    assert nice_ticks(lo, hi, target) == ()


def test_flat_range_is_padded_not_divided_by_zero() -> None:
    for kind in YScale:
        for value in (5.0, 0.5, 100.0):
            scale = make_scale(kind, value, value)

            assert scale.lo < value < scale.hi
            assert scale.unit(value) == pytest.approx(0.5)

    flat_zero = make_scale(YScale.LINEAR, 0.0, 0.0)
    assert flat_zero.lo < 0.0 < flat_zero.hi


def test_make_scale_sorts_a_reversed_domain() -> None:
    scale = make_scale(YScale.LINEAR, 10.0, 0.0)

    assert (scale.lo, scale.hi) == (0.0, 10.0)


def test_linear_scale_maps_the_domain_to_unit_positions() -> None:
    scale = make_scale(YScale.LINEAR, 10.0, 30.0)

    assert isinstance(scale, LinearScale)
    assert scale.unit(10.0) == 0.0
    assert scale.unit(30.0) == 1.0
    assert scale.unit(20.0) == pytest.approx(0.5)
    assert scale.unit(40.0) == pytest.approx(1.5)
    assert scale.unit(0.0) == pytest.approx(-0.5)


def test_log_scale_maps_ratios_to_equal_distances() -> None:
    scale = make_scale(YScale.LOG, 1.0, 100.0)

    assert isinstance(scale, LogScale)
    assert scale.unit(1.0) == 0.0
    assert scale.unit(10.0) == pytest.approx(0.5)
    assert scale.unit(100.0) == pytest.approx(1.0)
    assert scale.unit(1000.0) == pytest.approx(1.5)


def test_log_scale_puts_a_non_positive_value_below_the_domain() -> None:
    scale = make_scale(YScale.LOG, 1.0, 100.0)

    assert scale.unit(0.0) == -math.inf
    assert scale.unit(-3.0) == -math.inf
    assert math.isnan(scale.unit(math.nan))


def test_log_scale_rejects_non_positive_domain() -> None:
    for lo, hi in ((0.0, 5.0), (-1.0, 5.0), (0.0, 0.0), (-2.0, -2.0)):
        with pytest.raises(ValueError, match="positive"):
            make_scale(YScale.LOG, lo, hi)

    with pytest.raises(ValueError, match="positive"):
        LogScale(0.0, 1.0)


def test_scales_reject_a_domain_with_no_width_or_no_finite_ends() -> None:
    with pytest.raises(ValueError, match="finite"):
        make_scale(YScale.LINEAR, 0.0, math.inf)
    with pytest.raises(ValueError, match="finite"):
        make_scale(YScale.LINEAR, math.nan, 1.0)
    with pytest.raises(ValueError, match="finite"):
        make_scale(YScale.LOG, 1.0, math.inf)
    with pytest.raises(ValueError, match="finite"):
        LinearScale(-1e308, 1e308)
    with pytest.raises(ValueError, match="width"):
        LinearScale(3.0, 3.0)
    with pytest.raises(ValueError, match="width"):
        LogScale(2.0, 2.0)


def test_scales_are_frozen() -> None:
    scale = make_scale(YScale.LINEAR, 0.0, 1.0)

    with pytest.raises(dataclasses.FrozenInstanceError):
        scale.lo = 5.0  # type: ignore[misc]


def test_log_ticks_pick_decades_over_a_wide_range() -> None:
    assert log_ticks(1.0, 1000.0, 6) == (1.0, 10.0, 100.0, 1000.0)
    assert log_ticks(1.0, 100.0, 6) == (1.0, 10.0, 100.0)


def test_log_ticks_add_two_and_five_over_a_narrow_range() -> None:
    assert log_ticks(1.0, 10.0, 6) == (1.0, 2.0, 5.0, 10.0)


def test_log_ticks_add_every_multiple_when_there_is_room() -> None:
    ticks = log_ticks(0.25, 3.0, 12)

    assert ticks == (0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 2.0, 3.0)


def test_log_ticks_thin_out_many_decades() -> None:
    ticks = log_ticks(1e-6, 1e6, 4)

    assert 2 <= len(ticks) <= 4
    assert all(1e-6 <= tick <= 1e6 for tick in ticks)
    for tick in ticks:
        assert math.log10(tick) == pytest.approx(round(math.log10(tick)), abs=1e-9)


@pytest.mark.parametrize(
    ("lo", "hi", "target"),
    [
        (0.0, 10.0, 5),
        (-1.0, 10.0, 5),
        (5.0, 5.0, 5),
        (10.0, 1.0, 5),
        (1.0, math.inf, 5),
        (math.nan, 10.0, 5),
        (1.0, 10.0, 0),
        (1.2, 1.5, 5),
    ],
)
def test_log_ticks_return_nothing_for_degenerate_input(
    lo: float, hi: float, target: int
) -> None:
    assert log_ticks(lo, hi, target) == ()


def test_format_tick_uses_just_enough_decimals_for_the_step() -> None:
    assert format_tick(20.0, 20.0) == "20"
    assert format_tick(1500.0, 500.0) == "1500"
    assert format_tick(2.5, 2.5) == "2.5"
    assert format_tick(0.25, 0.25) == "0.25"
    assert format_tick(0.3, 0.1) == "0.3"
    assert format_tick(0.05, 0.05) == "0.05"
    assert format_tick(-7.5, 2.5) == "-7.5"


def test_format_tick_never_prints_a_negative_zero() -> None:
    assert format_tick(-0.0, 1.0) == "0"
    assert format_tick(-1e-12, 0.5) == "0.0"


def test_format_tick_survives_odd_input() -> None:
    assert format_tick(math.nan, 1.0) == ""
    assert format_tick(math.inf, 1.0) == ""
    assert format_tick(3.14159, 0.0) == "3.14159"
    assert format_tick(3.0, math.nan) == "3"
    assert format_tick(3.0, 5e-324) == "3.000000000000"


def test_date_ticks_switch_from_days_to_months() -> None:
    short = date_ticks(dt.date(2025, 3, 1), dt.date(2025, 3, 20), 6)
    long = date_ticks(dt.date(2025, 1, 1), dt.date(2025, 12, 31), 6)

    assert short[0] == (float(dt.date(2025, 3, 1).toordinal()), "01 Mar")
    assert all(_is_day_label(label) for _, label in short)
    assert [label for _, label in long] == [
        "Jan 2025",
        "Mar",
        "May",
        "Jul",
        "Sep",
        "Nov",
    ]
    assert long[0][0] == float(dt.date(2025, 1, 1).toordinal())


def test_date_ticks_boundary_is_sixty_days() -> None:
    first = dt.date(2025, 1, 1)

    days = date_ticks(first, first + dt.timedelta(days=60), 6)
    months = date_ticks(first, first + dt.timedelta(days=61), 6)

    assert all(_is_day_label(label) for _, label in days)
    assert [label for _, label in months] == ["Jan 2025", "Feb", "Mar"]


def test_date_ticks_show_the_year_on_january_and_on_the_first_label() -> None:
    ticks = date_ticks(dt.date(2024, 10, 15), dt.date(2025, 4, 20), 12)

    assert [label for _, label in ticks] == [
        "Nov 2024",
        "Dec",
        "Jan 2025",
        "Feb",
        "Mar",
        "Apr",
    ]


def test_date_ticks_thin_long_spans_to_calendar_aligned_januaries() -> None:
    ticks = date_ticks(dt.date(2015, 1, 1), dt.date(2025, 12, 31), 6)

    assert 2 <= len(ticks) <= 6
    assert all(label.startswith("Jan 20") for _, label in ticks)
    ordinals = [ordinal for ordinal, _ in ticks]
    assert ordinals == sorted(ordinals)


def test_date_ticks_keep_one_label_when_thinning_skips_every_month() -> None:
    ticks = date_ticks(dt.date(2025, 2, 10), dt.date(2025, 9, 20), 1)

    assert [label for _, label in ticks] == ["Mar 2025"]


def test_date_ticks_are_empty_for_a_reversed_range_or_no_target() -> None:
    assert date_ticks(dt.date(2025, 5, 1), dt.date(2025, 4, 1), 6) == ()
    assert date_ticks(dt.date(2025, 4, 1), dt.date(2025, 5, 1), 0) == ()


def test_date_ticks_for_a_single_day() -> None:
    day = dt.date(2025, 4, 1)

    assert date_ticks(day, day, 6) == ((float(day.toordinal()), "01 Apr"),)


def test_date_ticks_reach_the_last_representable_month() -> None:
    ticks = date_ticks(dt.date(9999, 1, 1), dt.date(9999, 12, 31), 12)

    assert ticks[-1][1] == "Dec"


def test_day_ticks_stay_inside_the_range_and_within_target() -> None:
    first = dt.date(2025, 3, 1)
    last = dt.date(2025, 4, 25)

    ticks = date_ticks(first, last, 5)

    assert 2 <= len(ticks) <= 5
    assert all(first.toordinal() <= o <= last.toordinal() for o, _ in ticks)
    assert len(date_ticks(first, last, 1)) == 1


def test_rebase_starts_at_100_and_scales_the_rest() -> None:
    assert rebase([50.0, 55.0, 40.0], 0) == (100.0, 110.0, 80.0)


def test_rebase_can_anchor_in_the_middle() -> None:
    assert rebase([10.0, 50.0, 100.0], 1) == (20.0, 100.0, 200.0)


def test_rebase_with_zero_anchor_is_all_none() -> None:
    assert rebase([0.0, 5.0, 6.0], 0) == (None, None, None)


def test_rebase_with_missing_or_unusable_anchor_is_all_none() -> None:
    assert rebase([None, 5.0, 6.0], 0) == (None, None, None)
    assert rebase([math.nan, 5.0], 0) == (None, None)
    assert rebase([5.0, 6.0], 2) == (None, None)
    assert rebase([5.0, 6.0], -1) == (None, None)
    assert rebase([], 0) == ()


def test_rebase_keeps_gaps_and_drops_non_finite_values() -> None:
    result = rebase([50.0, None, math.nan, math.inf, 75.0], 0)

    assert result == (100.0, None, None, None, 150.0)


def test_rebase_drops_a_result_that_overflows() -> None:
    assert rebase([4.0, 1e308], 0) == (100.0, None)


def test_drawdown_matches_a_hand_computed_series() -> None:
    assert drawdown([100.0, 120.0, 90.0, 130.0]) == (0.0, 0.0, -0.25, 0.0)


def test_drawdown_skips_none() -> None:
    result = drawdown([100.0, None, 75.0, math.nan, 100.0, 50.0])

    assert result == (0.0, None, -0.25, None, 0.0, -0.5)


def test_drawdown_without_a_positive_peak_is_none() -> None:
    assert drawdown([]) == ()
    assert drawdown([None, None]) == (None, None)
    assert drawdown([0.0, 100.0, 50.0]) == (None, 0.0, -0.5)
    assert drawdown([-5.0, -2.0]) == (None, None)


def test_drawdown_is_never_positive() -> None:
    rng = random.Random(7)  # noqa: S311 - seeded so a failure reproduces
    values = [rng.uniform(1.0, 200.0) for _ in range(200)]

    result = [fraction for fraction in drawdown(values) if fraction is not None]

    assert len(result) == len(values)
    assert max(result) <= 0.0
    assert min(result) < 0.0


def test_positive_only_counts_dropped_points() -> None:
    xs = (1.0, 2.0, 3.0, 4.0, 5.0, 6.0)
    ys = (10.0, 0.0, -3.0, math.nan, math.inf, 20.0)

    kept_x, kept_y, dropped = positive_only(xs, ys)

    assert kept_x == (1.0, 6.0)
    assert kept_y == (10.0, 20.0)
    assert dropped == 4


def test_positive_only_drops_gaps_and_non_finite_positions() -> None:
    xs = (1.0, 2.0, math.nan, 4.0)
    ys = (None, 5.0, 6.0, 7.0)

    kept_x, kept_y, dropped = positive_only(xs, ys)

    assert (kept_x, kept_y, dropped) == ((2.0, 4.0), (5.0, 7.0), 2)


def test_positive_only_on_clean_and_empty_input() -> None:
    assert positive_only((1.0, 2.0), (3.0, 4.0)) == ((1.0, 2.0), (3.0, 4.0), 0)
    assert positive_only((), ()) == ((), (), 0)


def test_positive_only_rejects_mismatched_lengths() -> None:
    with pytest.raises(ValueError, match="length"):
        positive_only((1.0, 2.0), (3.0,))


def test_rebase_pane_anchors_at_the_first_visible_point() -> None:
    x = (1.0, 2.0, 3.0, 4.0)
    pane = Pane(
        series=(
            _line("nav", x, (40.0, 80.0, 100.0, 120.0)),
            _line("benchmark", x, (5.0, 20.0, 30.0, 10.0)),
        ),
        rebase=True,
    )

    result = rebase_pane(pane, Window(2.0, 4.0))

    assert result.series[0].y == (50.0, 100.0, 125.0, 150.0)
    assert result.series[1].y == (25.0, 100.0, 150.0, 50.0)
    assert result.series[0].x == x
    assert pane.series[0].y == (40.0, 80.0, 100.0, 120.0)


def test_rebase_pane_returns_the_pane_itself_when_rebase_is_off() -> None:
    pane = Pane(series=(_line("nav", (1.0, 2.0), (5.0, 6.0)),), rebase=False)

    assert rebase_pane(pane, Window(1.0, 2.0)) is pane


def test_rebase_pane_skips_gaps_to_find_the_anchor() -> None:
    pane = Pane(
        series=(_line("nav", (1.0, 2.0, 3.0), (None, 40.0, 60.0)),),
        rebase=True,
    )

    result = rebase_pane(pane, Window(1.0, 3.0))

    assert result.series[0].y == (None, 100.0, 150.0)


def test_rebase_pane_leaves_a_series_with_no_visible_point_alone() -> None:
    outside = _line("old", (1.0, 2.0), (5.0, 6.0))
    visible = _line("nav", (10.0, 11.0), (50.0, 60.0))
    pane = Pane(series=(outside, visible), rebase=True)

    result = rebase_pane(pane, Window(10.0, 11.0))

    assert result.series[0] == outside
    assert result.series[1].y == (100.0, 120.0)


def test_rebase_pane_leaves_candles_and_heatmaps_alone() -> None:
    candles = Series(
        SeriesKind.CANDLE,
        "bars",
        "price",
        x=(1.0, 2.0),
        ohlc=(Ohlc(1.0, 2.0, 0.5, 1.5), Ohlc(1.5, 2.5, 1.0, 2.0)),
    )
    heat = Series(
        SeriesKind.HEATMAP,
        "corr",
        "price",
        matrix=((1.0, 0.5), (0.5, 1.0)),
        row_labels=("a", "b"),
        col_labels=("a", "b"),
    )
    pane = Pane(series=(candles, heat), rebase=True)

    result = rebase_pane(pane, Window(1.0, 2.0))

    assert result.series == (candles, heat)


def test_rebase_pane_with_a_zero_anchor_blanks_the_series() -> None:
    pane = Pane(series=(_line("nav", (1.0, 2.0), (0.0, 5.0)),), rebase=True)

    result = rebase_pane(pane, Window(1.0, 2.0))

    assert result.series[0].y == (None, None)


def test_rebase_pane_handles_empty_series_and_a_reversed_window() -> None:
    empty = Pane(series=(_line("nav", (), ()),), rebase=True)
    reversed_window = Pane(
        series=(_line("nav", (1.0, 2.0), (10.0, 20.0)),), rebase=True
    )

    assert rebase_pane(empty, Window(0.0, 1.0)).series[0].y == ()
    assert rebase_pane(reversed_window, Window(2.0, 1.0)).series == (
        reversed_window.series
    )


def test_rebase_pane_anchors_on_the_first_stored_point_of_unsorted_x() -> None:
    pane = Pane(
        series=(_line("nav", (3.0, 1.0, 2.0), (30.0, 10.0, 20.0)),), rebase=True
    )

    result = rebase_pane(pane, Window(1.0, 3.0))

    assert result.series[0].y == pytest.approx((100.0, 100.0 / 3.0, 200.0 / 3.0))
