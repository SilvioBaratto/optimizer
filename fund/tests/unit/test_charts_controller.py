"""Interaction state of a chart: range, zoom, pan, crosshair, toggles and readout."""

from __future__ import annotations

import datetime as dt
import math
import random
import unicodedata

import pytest

from fund.tui.charts.anchor import Anchor
from fund.tui.charts.controller import ChartController, RangeKey, Readout
from fund.tui.charts.model import (
    ChartSpec,
    Ohlc,
    Pane,
    Series,
    SeriesKind,
    Window,
    XAxis,
)

_FIRST_DAY = dt.date(2026, 1, 1).toordinal()
_DAYS = 400
_LAST = float(_FIRST_DAY + _DAYS - 1)
_FIRST = float(_FIRST_DAY)


def _days(count: int, step: int = 1) -> tuple[float, ...]:
    return tuple(float(_FIRST_DAY + index * step) for index in range(count))


def _line(
    label: str = "Close",
    count: int = _DAYS,
    *,
    step: int = 1,
    values: tuple[float | None, ...] | None = None,
) -> Series:
    ys = values if values is not None else tuple(100.0 + i for i in range(count))
    return Series(SeriesKind.LINE, label, "price", x=_days(len(ys), step), y=tuple(ys))


def _spec(*series: Series, unit: str = "", x_axis: XAxis = XAxis.DATE) -> ChartSpec:
    return ChartSpec(panes=(Pane(series=series, unit=unit),), x_axis=x_axis)


def _daily() -> ChartController:
    return ChartController(_spec(_line()))


def _candle_spec(label: str = "AAPL") -> ChartSpec:
    xs = _days(3)
    candles = Series(
        SeriesKind.CANDLE,
        label,
        "price",
        x=xs,
        ohlc=(
            Ohlc(99.0, 101.0, 98.0, 100.0),
            Ohlc(100.0, 103.0, 99.5, 101.3),
            Ohlc(101.0, 102.0, 100.5, 98.7),
        ),
    )
    volume = Series(
        SeriesKind.BAR, "Volume", "volume", x=xs, y=(1_000_000.0, 2_800_000.0, 900.0)
    )
    return ChartSpec(panes=(Pane((candles,)), Pane((volume,))))


def _width(controller: ChartController) -> float:
    return controller.window.x1 - controller.window.x0


@pytest.mark.parametrize(
    ("key", "days"),
    [(RangeKey.M1, 30), (RangeKey.M3, 91), (RangeKey.M6, 182), (RangeKey.Y1, 365)],
)
def test_range_buttons_set_the_window_from_the_last_point(
    key: RangeKey, days: int
) -> None:
    controller = _daily()

    controller.set_range(key)

    assert controller.window == Window(_LAST - days, _LAST)


def test_max_is_the_full_extent() -> None:
    controller = _daily()
    controller.set_range(RangeKey.M1)
    controller.pan(-5.0)

    controller.set_range(RangeKey.MAX)

    assert controller.window == Window(_FIRST, _LAST)


def test_a_range_longer_than_the_data_shows_the_full_extent() -> None:
    controller = _daily()

    controller.set_range(RangeKey.Y5)

    assert controller.window == Window(_FIRST, _LAST)


def test_a_range_that_would_leave_few_points_is_widened_to_five() -> None:
    controller = ChartController(_spec(_line(step=30, count=40)))
    last = _FIRST + 39 * 30

    controller.set_range(RangeKey.M1)

    assert controller.window == Window(last - 4 * 30, last)


def test_fewer_than_five_points_always_show_the_full_extent() -> None:
    controller = ChartController(_spec(_line(count=3)))

    controller.set_range(RangeKey.M1)
    controller.zoom(0.1, None)

    assert controller.window == Window(_FIRST, _FIRST + 2)


def test_only_max_is_meaningful_on_a_number_axis() -> None:
    xs = (0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0)
    series = Series(SeriesKind.LINE, "f", "price", x=xs, y=tuple(x * x for x in xs))
    controller = ChartController(_spec(series, x_axis=XAxis.NUMBER))
    controller.zoom(0.5, 3.0)
    narrowed = controller.window

    controller.set_range(RangeKey.M1)
    assert controller.window == narrowed

    controller.set_range(RangeKey.MAX)
    assert controller.window == Window(0.0, 7.0)


def test_zoom_keeps_the_point_under_the_pointer_fixed() -> None:
    controller = _daily()
    around = _FIRST + 100.0
    before = (around - controller.window.x0) / _width(controller)

    controller.zoom(0.5, around)

    after = (around - controller.window.x0) / _width(controller)
    assert _width(controller) == pytest.approx((_LAST - _FIRST) * 0.5)
    assert after == pytest.approx(before)


def test_zoom_without_a_pointer_keeps_the_centre() -> None:
    controller = _daily()
    controller.set_range(RangeKey.Y1)
    centre = (controller.window.x0 + controller.window.x1) / 2

    controller.zoom(0.5, None)

    assert (controller.window.x0 + controller.window.x1) / 2 == pytest.approx(centre)


def test_zoom_is_clamped_both_ways() -> None:
    controller = _daily()

    controller.zoom(1e-9, _FIRST + 50.0)
    assert _width(controller) == pytest.approx(4.0)

    controller.zoom(1e9, _FIRST + 50.0)
    assert controller.window == Window(_FIRST, _LAST)


def test_zoom_never_leaves_fewer_than_the_width_of_five_points() -> None:
    controller = ChartController(_spec(_line(step=7, count=60)))

    controller.zoom(1e-9, None)

    assert _width(controller) == pytest.approx(4 * 7.0)


def test_pan_is_clamped_to_the_data() -> None:
    controller = _daily()
    controller.set_range(RangeKey.M3)
    width = _width(controller)

    controller.pan(1e9)
    assert controller.window == Window(_LAST - width, _LAST)

    controller.pan(-1e9)
    assert controller.window == Window(_FIRST, _FIRST + width)

    controller.pan(10.0)
    assert controller.window == Window(_FIRST + 10.0, _FIRST + 10.0 + width)


def test_reset_restores_the_full_extent_and_keeps_the_pin() -> None:
    controller = _daily()
    controller.toggle_pin(_LAST - 3)
    controller.set_range(RangeKey.M1)

    controller.reset()

    assert controller.window == Window(_FIRST, _LAST)
    assert controller.pinned_x == _LAST - 3


def test_hover_snaps_to_the_nearest_point_inside_the_window() -> None:
    controller = ChartController(_spec(_line(step=7, count=60)))
    controller.set_range(RangeKey.M6)
    left = controller.window.x0
    first_inside = min(x for x in _days(60, 7) if x >= left)

    controller.hover(left + 3.2)
    assert controller.hover_x == first_inside

    controller.hover(_FIRST)
    assert controller.hover_x == first_inside

    controller.hover(1e12)
    assert controller.hover_x == _FIRST + 59 * 7

    controller.hover(None)
    assert controller.hover_x is None


def test_pinned_crosshair_wins_over_hover() -> None:
    controller = _daily()

    controller.hover(_FIRST + 10.0)
    assert controller.readout().x == _FIRST + 10.0

    controller.toggle_pin(_FIRST + 20.0)
    controller.hover(_FIRST + 30.0)

    assert controller.hover_x == _FIRST + 30.0
    assert controller.pinned_x == _FIRST + 20.0
    assert controller.readout().x == _FIRST + 20.0
    assert controller.readout().text.startswith(
        dt.date.fromordinal(_FIRST_DAY + 20).isoformat()
    )


def test_toggle_pin_twice_unpins() -> None:
    controller = _daily()

    controller.toggle_pin(_FIRST + 20.0)
    assert controller.pinned_x == _FIRST + 20.0

    controller.toggle_pin(_FIRST + 20.2)
    assert controller.pinned_x is None

    controller.toggle_pin(_FIRST + 20.0)
    controller.toggle_pin(_FIRST + 21.0)
    assert controller.pinned_x == _FIRST + 21.0


def test_step_cursor_moves_one_point_and_stops_at_the_ends() -> None:
    controller = _daily()
    controller.toggle_pin(_FIRST + 5.0)

    controller.step_cursor(1)
    assert controller.pinned_x == _FIRST + 6.0

    controller.step_cursor(-40)
    assert controller.pinned_x == _FIRST + 5.0

    for _ in range(10):
        controller.step_cursor(-1)
    assert controller.pinned_x == _FIRST

    controller.step_cursor(0)
    assert controller.pinned_x == _FIRST

    controller.toggle_pin(_LAST)
    controller.step_cursor(1)
    assert controller.pinned_x == _LAST


def test_step_cursor_starts_at_the_last_point_inside_the_window() -> None:
    controller = _daily()
    controller.set_range(RangeKey.M1)

    controller.step_cursor(-1)

    assert controller.pinned_x == _LAST - 1


def test_step_cursor_pans_the_window_to_keep_the_cursor_visible() -> None:
    controller = _daily()
    controller.set_range(RangeKey.M1)
    controller.toggle_pin(controller.window.x0)
    width = _width(controller)

    controller.step_cursor(-1)

    assert controller.pinned_x == _LAST - 31
    assert controller.window == Window(_LAST - 31, _LAST - 31 + width)


def test_step_cursor_brings_a_pinned_cursor_back_into_view() -> None:
    controller = _daily()
    controller.set_range(RangeKey.M1)
    controller.toggle_pin(_LAST)
    controller.pan(-10.0)

    controller.step_cursor(1)

    assert controller.pinned_x == _LAST
    assert controller.window == Window(_LAST - 30, _LAST)


def test_readout_for_candles_shows_ohlcv_and_a_signed_change_with_a_glyph() -> None:
    controller = ChartController(_candle_spec())

    controller.toggle_pin(_FIRST + 1)

    assert controller.readout() == Readout(
        "2026-01-02 · AAPL O 100.00 H 103.00 L 99.50 C 101.30 V 2.8M · ▲ +1.30 (+1.3%)",
        _FIRST + 1,
    )


def test_readout_for_a_falling_close_uses_the_down_glyph_and_a_minus_sign() -> None:
    controller = ChartController(_candle_spec())

    controller.toggle_pin(_FIRST + 2)

    text = controller.readout().text
    assert text.endswith("▼ -2.60 (-2.6%)")
    assert "V 900" in text


def test_readout_for_the_first_point_has_no_change() -> None:
    controller = ChartController(_candle_spec())

    controller.hover(_FIRST)

    text = controller.readout().text
    assert text.startswith("2026-01-01 · AAPL O 99.00")
    assert "▲" not in text
    assert "▼" not in text


def test_readout_compares_with_the_previous_point_outside_the_window() -> None:
    controller = _daily()
    controller.set_range(RangeKey.M1)

    controller.hover(controller.window.x0)

    assert controller.readout().text.endswith("▲ +1.00 (+0.2%)")


def test_readout_for_a_flat_series_uses_the_square_glyph() -> None:
    controller = ChartController(_spec(_line(values=(5.0, 5.0, 5.0))))

    controller.hover(_FIRST + 1)

    assert controller.readout().text == "2026-01-02 · Close 5.00 · ■ 0.00 (0.0%)"


def test_readout_omits_the_percentage_when_the_previous_value_is_zero() -> None:
    controller = ChartController(_spec(_line(values=(0.0, 2.5))))

    controller.hover(_FIRST + 1)

    assert controller.readout().text.endswith("▲ +2.50")


def test_readout_percentage_follows_the_direction_for_a_negative_base() -> None:
    controller = ChartController(_spec(_line(values=(-10.0, -5.0))))

    controller.hover(_FIRST + 1)

    assert controller.readout().text.endswith("▲ +5.00 (+50.0%)")


def test_readout_prints_na_for_missing_and_non_finite_values() -> None:
    nan = float("nan")
    controller = ChartController(_spec(_line(values=(1.0, None, 2.0, nan, math.inf))))

    controller.hover(_FIRST + 1)
    assert controller.readout().text == "2026-01-02 · Close n/a"

    controller.hover(_FIRST + 3)
    assert controller.readout().text == "2026-01-04 · Close n/a"

    controller.hover(_FIRST + 4)
    assert controller.readout().text == "2026-01-05 · Close n/a"

    controller.hover(_FIRST + 2)
    assert controller.readout().text == "2026-01-03 · Close 2.00 · ▲ +1.00 (+100.0%)"


def test_readout_prints_n_a_for_a_candle_with_missing_prices() -> None:
    xs = _days(2)
    series = Series(
        SeriesKind.CANDLE,
        "AAPL",
        "price",
        x=xs,
        ohlc=(Ohlc(1.0, 2.0, 0.5, 1.5), Ohlc(None, None, None, None)),
    )
    controller = ChartController(_spec(series))

    controller.hover(_FIRST + 1)

    assert controller.readout().text == "2026-01-02 · AAPL O n/a H n/a L n/a C n/a"


def test_readout_applies_the_pane_unit_to_prices_and_the_change() -> None:
    controller = ChartController(_spec(_line(values=(100.0, 101.0)), unit="$"))

    controller.hover(_FIRST + 1)

    assert controller.readout().text == "2026-01-02 · Close 101.00$ · ▲ +1.00$ (+1.0%)"


def test_readout_of_a_rebased_pane_keeps_the_raw_figures_and_their_unit() -> None:
    pane = Pane(series=(_line(values=(100.0, 101.0)),), unit="GBp", rebase=True)
    controller = ChartController(ChartSpec(panes=(pane,), x_axis=XAxis.DATE))

    controller.hover(_FIRST + 1)

    assert controller.readout().text == (
        "2026-01-02 · Close 101.00GBp · ▲ +1.00GBp (+1.0%)"
    )


def test_readout_lists_every_visible_series_with_a_point_at_the_cursor() -> None:
    nav = _line("NAV", count=10)
    short = Series(SeriesKind.LINE, "Index", "benchmark", x=_days(5), y=(1.0,) * 5)
    controller = ChartController(_spec(nav, short))

    controller.hover(_FIRST + 2)
    both = controller.readout().text
    controller.hover(_FIRST + 8)
    only_nav = controller.readout().text

    assert "NAV 102.00" in both
    assert "Index 1.00" in both
    assert "NAV 108.00" in only_nav
    assert "Index" not in only_nav


def test_volume_without_a_candle_series_is_a_plain_series() -> None:
    xs = _days(3)
    volume = Series(SeriesKind.BAR, "volume", "volume", x=xs, y=(5.0, 150_000.0, 7.0))
    controller = ChartController(_spec(volume))

    controller.hover(_FIRST + 1)

    assert controller.readout().text == "2026-01-02 · volume 150K"


def test_readout_on_a_number_axis_prints_the_plain_x() -> None:
    xs = (0.0, 0.5, 1.0, 1.5, 2.0, 2.5)
    series = Series(SeriesKind.LINE, "f", "price", x=xs, y=(1.0,) * 6)
    controller = ChartController(_spec(series, x_axis=XAxis.NUMBER))

    controller.hover(1.5)
    assert controller.readout().text.startswith("1.5 · f 1.00")

    controller.hover(2.0)
    assert controller.readout().text.startswith("2 · f 1.00")


def test_a_series_whose_values_are_shorter_than_its_positions_never_raises() -> None:
    bare = Series(SeriesKind.LINE, "Bare", "price", x=_days(3))
    bare_candles = Series(SeriesKind.CANDLE, "Bars", "price", x=_days(3))
    controller = ChartController(_spec(bare, bare_candles))

    controller.hover(_FIRST + 1)

    assert controller.readout().text == (
        "2026-01-02 · Bare n/a · Bars O n/a H n/a L n/a C n/a"
    )


def test_a_volume_series_with_a_missing_value_prints_n_a() -> None:
    volume = Series(SeriesKind.BAR, "Volume", "volume", x=_days(2), y=(5.0, None))
    controller = ChartController(_spec(volume))

    controller.hover(_FIRST + 1)

    assert controller.readout().text == "2026-01-02 · Volume n/a"


def test_a_heatmap_neither_anchors_the_cursor_nor_appears_in_the_readout() -> None:
    heat = Series(
        SeriesKind.HEATMAP,
        "Correlation",
        "heat",
        x=(_FIRST + 500,),
        matrix=((1.0,),),
        row_labels=("a",),
        col_labels=("a",),
    )
    controller = ChartController(
        ChartSpec(panes=(Pane((heat,)), Pane((_line(count=10),))))
    )

    controller.hover(_FIRST + 500)

    assert controller.hover_x == _FIRST + 9
    assert "Correlation" not in controller.readout().text


def test_an_empty_anchor_answers_none_to_every_question() -> None:
    anchor = Anchor.of(ChartSpec(panes=()))

    assert anchor.extent is None
    assert anchor.nearest(1.0) is None
    assert anchor.at_or_before(1.0) is None
    assert anchor.step(1.0, 1) is None
    assert anchor.trailing(30.0) is None
    assert anchor.fit(0.0, 1.0) is None
    assert not anchor.overlaps(Window(0.0, 1.0))


def test_hidden_series_leave_the_visible_spec_and_the_readout() -> None:
    spec = _candle_spec()
    controller = ChartController(spec)
    controller.toggle_pin(_FIRST + 1)

    controller.toggle_series("Volume")

    visible = controller.visible_spec()
    assert [pane.series[0].label for pane in visible.panes] == ["AAPL"]
    assert len(spec.panes) == 2
    assert controller.hidden == frozenset({"Volume"})
    assert " V " not in controller.readout().text
    assert controller.spec is spec

    controller.toggle_series("Volume")

    assert controller.hidden == frozenset()
    assert controller.visible_spec() is spec
    assert " V 2.8M" in controller.readout().text


def test_hiding_every_series_of_a_pane_removes_that_pane_only() -> None:
    price = _line("Close")
    average = _line("SMA")
    drawdown = Series(SeriesKind.AREA, "Drawdown", "drawdown", x=_days(5), y=(0.0,) * 5)
    spec = ChartSpec(panes=(Pane((price, average)), Pane((drawdown,), unit="%")))
    controller = ChartController(spec)

    controller.toggle_series("SMA")
    assert [len(p.series) for p in controller.visible_spec().panes] == [1, 1]

    controller.toggle_series("Drawdown")
    visible = controller.visible_spec()
    assert len(visible.panes) == 1
    assert [s.label for s in visible.panes[0].series] == ["Close"]
    assert visible.panes[0].weight == spec.panes[0].weight

    controller.toggle_series("Close")
    assert controller.visible_spec().panes == ()


def test_hiding_the_anchor_series_keeps_the_cursor_on_its_points() -> None:
    controller = ChartController(_spec(_line("Close"), _line("Other", count=50)))
    controller.toggle_pin(_FIRST + 100.0)

    controller.toggle_series("Close")
    controller.toggle_pin(_FIRST + 200.4)

    assert controller.pinned_x == _FIRST + 200.0


def test_toggle_series_ignores_a_label_that_does_not_exist() -> None:
    controller = _daily()

    controller.toggle_series("Nope")

    assert controller.hidden == frozenset()


def test_set_spec_keeps_a_window_that_still_overlaps() -> None:
    controller = _daily()
    controller.set_range(RangeKey.M3)
    kept = controller.window

    controller.set_spec(_spec(_line(count=_DAYS)))
    assert controller.window == kept

    controller.set_spec(_spec(_line(count=_DAYS + 1)))
    assert controller.window == kept


def test_set_spec_resets_a_window_outside_the_new_data() -> None:
    controller = _daily()
    controller.set_range(RangeKey.M1)
    later = Series(
        SeriesKind.LINE,
        "Close",
        "price",
        x=tuple(_LAST + 1000 + i for i in range(30)),
        y=(1.0,) * 30,
    )

    controller.set_spec(_spec(later))

    assert controller.window == Window(_LAST + 1000, _LAST + 1029)


def test_set_spec_clamps_a_kept_window_into_shorter_data() -> None:
    controller = _daily()
    controller.set_range(RangeKey.M3)
    controller.pan(-150.0)

    controller.set_spec(_spec(_line(count=200)))

    assert controller.window == Window(_FIRST + 108, _FIRST + 199)


def test_the_first_data_after_an_empty_spec_starts_at_the_full_extent() -> None:
    controller = ChartController(ChartSpec(panes=()))

    controller.set_spec(_spec(_line()))

    assert controller.window == Window(_FIRST, _LAST)


def test_set_spec_snaps_the_cursor_and_drops_stale_hidden_labels() -> None:
    controller = ChartController(_spec(_line("Close"), _line("Old", count=5)))
    controller.toggle_series("Old")
    controller.toggle_pin(_FIRST + 11.0)
    controller.hover(_FIRST + 12.0)

    shifted = Series(
        SeriesKind.LINE,
        "Close",
        "price",
        x=tuple(_FIRST + 10.4 + 2 * i for i in range(20)),
        y=(1.0,) * 20,
    )
    controller.set_spec(_spec(shifted))

    assert controller.hidden == frozenset()
    assert controller.pinned_x == _FIRST + 10.4
    assert controller.hover_x == _FIRST + 10.4 + 2

    controller.set_spec(ChartSpec(panes=()))
    assert controller.pinned_x is None
    assert controller.hover_x is None


def test_hostile_labels_are_cleaned_in_the_readout() -> None:
    label = "AAPL\x1b[31m\nnext\r[red]x[/]\x07 " + "z" * 200
    controller = ChartController(_candle_spec(label))

    controller.toggle_pin(_FIRST + 1)

    text = controller.readout().text
    assert "\x1b" not in text
    assert "\n" not in text
    assert "\r" not in text
    assert "\x07" not in text
    assert "[red]x[/]" in text
    assert "z" * 100 not in text


def test_readout_never_contains_control_characters() -> None:
    nasty = "".join(chr(code) for code in range(0xA0))
    controller = ChartController(
        ChartSpec(
            panes=(
                Pane((_line(nasty, count=5),), unit=nasty),
                Pane((_line(nasty + "2", count=5),)),
            )
        )
    )

    controller.hover(_FIRST + 2)
    controller.toggle_pin(_FIRST + 3)
    text = controller.readout().text

    assert text
    assert not [c for c in text if unicodedata.category(c) == "Cc"]


def test_empty_spec_has_empty_readout_and_ignores_input() -> None:
    no_points = Pane(series=(Series(SeriesKind.LINE, "Close", "price"),))
    for spec in (ChartSpec(panes=()), ChartSpec(panes=(no_points,))):
        controller = ChartController(spec)
        before = controller.window

        for key in RangeKey:
            controller.set_range(key)
        controller.zoom(0.5, 3.0)
        controller.zoom(0.5, None)
        controller.pan(10.0)
        controller.hover(5.0)
        controller.toggle_pin(5.0)
        controller.step_cursor(1)
        controller.step_cursor(-1)
        controller.reset()

        assert controller.window == before
        assert controller.hover_x is None
        assert controller.pinned_x is None
        assert controller.readout() == Readout("", None)
        assert controller.visible_spec() is spec


def test_a_single_point_never_raises_and_keeps_a_zero_width_window() -> None:
    controller = ChartController(_spec(_line(count=1)))

    for key in RangeKey:
        controller.set_range(key)
    controller.zoom(0.5, None)
    controller.pan(3.0)
    controller.hover(_FIRST + 5)
    controller.step_cursor(1)

    assert controller.window == Window(_FIRST, _FIRST)
    assert controller.pinned_x == _FIRST
    assert controller.readout().text.startswith("2026-01-01 · Close 100.00")


def test_non_finite_input_never_raises_and_leaves_the_window_inside_the_data() -> None:
    controller = _daily()
    controller.set_range(RangeKey.M3)
    before = controller.window
    nan = float("nan")

    controller.zoom(nan, 5.0)
    controller.zoom(math.inf, 5.0)
    controller.zoom(0.0, 5.0)
    controller.zoom(-2.0, 5.0)
    controller.pan(nan)
    controller.hover(nan)
    controller.toggle_pin(nan)

    assert controller.window == before
    assert controller.hover_x is None
    assert controller.pinned_x is None

    controller.zoom(0.5, nan)
    controller.zoom(0.5, math.inf)
    controller.pan(-math.inf)
    assert controller.window.x0 == _FIRST
    controller.pan(math.inf)
    assert controller.window.x1 == _LAST

    controller.hover(math.inf)
    assert controller.hover_x == _LAST


def test_random_input_sequences_never_raise_and_keep_the_window_inside_the_data() -> (
    None
):
    rng = random.Random(20261206)  # noqa: S311 - seeded so a failure reproduces
    controller = _daily()
    special = (math.nan, math.inf, -math.inf, 0.0, -1.0, 1e300, -1e300)

    def number(low: float, high: float) -> float:
        return rng.choice(special) if rng.random() < 0.15 else rng.uniform(low, high)

    def factor() -> float:
        if rng.random() < 0.15:
            return rng.choice(special)
        return math.exp(rng.uniform(-3.0, 3.0))

    for _ in range(300):
        operation = rng.randrange(10)
        position = number(_FIRST - 20, _LAST + 20)
        if operation == 0:
            controller.set_range(rng.choice(list(RangeKey)))
        elif operation == 1:
            controller.zoom(factor(), position)
        elif operation == 2:
            controller.zoom(factor(), None)
        elif operation == 3:
            controller.pan(number(-120.0, 120.0))
        elif operation == 4:
            controller.reset()
        elif operation == 5:
            controller.hover(position)
        elif operation == 6:
            controller.toggle_pin(position)
        elif operation == 7:
            controller.step_cursor(rng.choice((-3, -1, 0, 1, 3)))
        elif operation == 8:
            controller.toggle_series(rng.choice(("Close", "Other")))
        else:
            controller.set_spec(_spec(_line(count=rng.choice((_DAYS, 250, 80)))))

        window = controller.window
        assert math.isfinite(window.x0)
        assert math.isfinite(window.x1)
        assert window.x0 <= window.x1
        assert window.x0 >= _FIRST
        assert window.x1 <= _FIRST + _DAYS - 1
        for cursor in (controller.hover_x, controller.pinned_x):
            assert cursor is None or _FIRST <= cursor <= _LAST
        controller.readout()
        controller.visible_spec()
