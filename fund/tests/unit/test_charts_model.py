"""The chart data model and the one place that holds the chart colours."""

from __future__ import annotations

import dataclasses
import datetime as dt

import pytest
from rich.style import Style

from fund.tui.charts import (
    ChartSpec,
    Ohlc,
    Pane,
    Series,
    SeriesKind,
    Window,
    XAxis,
    YScale,
    style_for,
)

_HEAT_BUCKETS = range(-4, 5)
_THEME_KEYS = (
    "",
    "axis",
    "grid",
    "label",
    "price",
    "benchmark",
    "volume",
    "drawdown",
    "up",
    "down",
    "cross",
    *(f"heat:{bucket}" for bucket in _HEAT_BUCKETS),
)


def _rgb(key: str) -> tuple[int, int, int]:
    color = style_for(key).color
    assert color is not None, key
    triplet = color.get_truecolor()
    return triplet.red, triplet.green, triplet.blue


def _redness(key: str) -> int:
    red, _, blue = _rgb(key)
    return red - blue


def test_enums_carry_the_documented_members() -> None:
    assert {kind.name for kind in SeriesKind} == {
        "LINE",
        "AREA",
        "STEP",
        "BAR",
        "SCATTER",
        "CANDLE",
        "HEATMAP",
    }
    assert {axis.name for axis in XAxis} == {"DATE", "NUMBER"}
    assert {scale.name for scale in YScale} == {"LINEAR", "LOG"}
    assert isinstance(SeriesKind.LINE, str)
    assert isinstance(XAxis.DATE, str)
    assert isinstance(YScale.LOG, str)


def test_series_defaults_to_empty_data() -> None:
    series = Series(SeriesKind.LINE, "Price", "price")

    assert series.x == ()
    assert series.y == ()
    assert series.ohlc == ()
    assert series.matrix == ()
    assert series.row_labels == ()
    assert series.col_labels == ()


def test_series_keeps_dates_as_ordinal_floats_and_gaps_as_none() -> None:
    first = float(dt.date(2026, 12, 1).toordinal())
    series = Series(
        SeriesKind.LINE,
        "Price",
        "price",
        x=(first, first + 1.0, first + 2.0),
        y=(10.0, None, 12.5),
    )

    assert series.x[1] - series.x[0] == 1.0
    assert series.y[1] is None


def test_series_rejects_a_y_of_another_length_than_x() -> None:
    with pytest.raises(ValueError, match="y"):
        Series(SeriesKind.LINE, "Price", "price", x=(1.0, 2.0), y=(1.0,))


def test_series_rejects_an_ohlc_of_another_length_than_x() -> None:
    bar = Ohlc(1.0, 2.0, 0.5, 1.5)

    with pytest.raises(ValueError, match="ohlc"):
        Series(SeriesKind.CANDLE, "Bars", "price", x=(1.0, 2.0), ohlc=(bar,))


def test_series_accepts_matching_ohlc_and_missing_prices() -> None:
    series = Series(
        SeriesKind.CANDLE,
        "Bars",
        "price",
        x=(1.0, 2.0),
        ohlc=(Ohlc(1.0, 2.0, 0.5, 1.5), Ohlc(None, None, None, None)),
    )

    assert len(series.ohlc) == 2
    assert series.ohlc[1].close is None


def test_a_heatmap_series_needs_no_x() -> None:
    series = Series(
        SeriesKind.HEATMAP,
        "Correlation",
        "heat:0",
        matrix=((1.0, 0.2), (0.2, None)),
        row_labels=("A", "B"),
        col_labels=("A", "B"),
    )

    assert series.matrix[1][1] is None
    assert series.x == ()


def test_pane_defaults() -> None:
    pane = Pane(series=())

    assert pane.weight == 1
    assert pane.scale is YScale.LINEAR
    assert pane.title == ""
    assert pane.unit == ""
    assert pane.rebase is False
    assert pane.priority == 0


def test_chart_spec_defaults() -> None:
    spec = ChartSpec(panes=())

    assert spec.x_axis is XAxis.DATE
    assert spec.title == ""
    assert spec.asof is None
    assert spec.notes == ()


def test_window_and_ohlc_hold_their_values() -> None:
    window = Window(10.0, 20.0)
    bar = Ohlc(1.0, 3.0, 0.5, 2.0)

    assert (window.x0, window.x1) == (10.0, 20.0)
    assert (bar.open, bar.high, bar.low, bar.close) == (1.0, 3.0, 0.5, 2.0)


def test_the_model_is_frozen_and_hashable() -> None:
    series = Series(SeriesKind.LINE, "Price", "price", x=(1.0,), y=(2.0,))
    pane = Pane(series=(series,))
    spec = ChartSpec(panes=(pane,), asof=dt.date(2026, 12, 6), notes=("note",))

    for frozen in (Window(1.0, 2.0), Ohlc(1.0, 2.0, 0.5, 1.5), series, pane, spec):
        with pytest.raises(dataclasses.FrozenInstanceError):
            frozen.__setattr__("nonexistent", 1)
        assert isinstance(hash(frozen), int)
    assert spec == ChartSpec(panes=(pane,), asof=dt.date(2026, 12, 6), notes=("note",))


@pytest.mark.parametrize("key", _THEME_KEYS)
def test_every_theme_key_resolves(key: str) -> None:
    assert isinstance(style_for(key), Style)


def test_the_default_key_adds_no_colour() -> None:
    assert style_for("").color is None


def test_every_named_key_other_than_the_default_sets_a_colour() -> None:
    for key in _THEME_KEYS[1:]:
        assert style_for(key).color is not None, key


def test_an_unknown_key_falls_back_to_the_default_style() -> None:
    assert style_for("no-such-key") == style_for("")
    assert style_for("heat:9") == style_for("")


def test_up_is_green_and_down_is_red() -> None:
    up_red, up_green, up_blue = _rgb("up")
    down_red, down_green, down_blue = _rgb("down")

    assert up_green > up_red and up_green > up_blue
    assert down_red > down_green and down_red > down_blue


def test_the_heat_palette_runs_from_blue_through_neutral_to_red() -> None:
    redness = [_redness(f"heat:{bucket}") for bucket in _HEAT_BUCKETS]

    assert redness == sorted(redness)
    assert len(set(redness)) == len(redness)
    assert _redness("heat:-4") < 0 < _redness("heat:4")


def test_the_middle_heat_bucket_is_neutral() -> None:
    red, green, blue = _rgb("heat:0")

    assert red == green == blue


def test_the_heat_palette_has_nine_distinct_colours() -> None:
    assert len({_rgb(f"heat:{bucket}") for bucket in _HEAT_BUCKETS}) == 9
