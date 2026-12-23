"""The chart spec of one table column: a single line over its dates."""

from __future__ import annotations

import datetime as dt

import pytest

from fund.tui.charts import column_spec as exported_column_spec
from fund.tui.charts.builders import column_spec
from fund.tui.charts.model import (
    DEFAULT_DECIMALS,
    Pane,
    SeriesKind,
    Window,
    XAxis,
    YScale,
)
from fund.tui.charts.raster import FLOOR_WIDTH, render, render_text
from fund.tui.charts.readout import build_readout
from fund.tui.charts.static_rows import build_static_rows
from fund.tui.charts.theme import style_for

_FIRST_DAY = dt.date(2026, 11, 2)
_ASOF = dt.date(2026, 12, 4)
_WIDE_WINDOW = Window(0.0, 1e9)


def _days(count: int) -> tuple[dt.date, ...]:
    return tuple(_FIRST_DAY + dt.timedelta(days=index) for index in range(count))


def _window_of(days: tuple[dt.date, ...]) -> Window:
    return Window(float(days[0].toordinal()), float(days[-1].toordinal()))


def test_column_spec_has_one_line_series_over_dates() -> None:
    days = _days(4)

    spec = column_spec(
        days, [1.5, 2.5, 2.0, 3.0], label="close", unit="USD", asof=_ASOF
    )

    (pane,) = spec.panes
    (series,) = pane.series
    assert spec.x_axis is XAxis.DATE
    assert (spec.title, spec.asof, spec.notes) == ("close", _ASOF, ())
    assert (pane.title, pane.unit) == ("close", "USD")
    assert (pane.scale, pane.rebase) == (YScale.LINEAR, False)
    assert series.kind is SeriesKind.LINE
    assert (series.label, series.style) == ("close", "price")
    assert series.x == tuple(float(day.toordinal()) for day in days)
    assert series.y == (1.5, 2.5, 2.0, 3.0)
    assert style_for(series.style) is not None


def test_unit_and_asof_default_to_empty() -> None:
    spec = column_spec(_days(2), [1.0, 2.0], label="volume")

    assert spec.asof is None
    assert spec.panes[0].unit == ""


def test_gaps_stay_gaps() -> None:
    spec = column_spec(_days(4), [1.0, None, None, 4.0], label="close")

    assert spec.panes[0].series[0].y == (1.0, None, None, 4.0)


def test_the_engine_breaks_the_line_at_a_gap() -> None:
    days = _days(30)
    rising = [float(index) for index in range(30)]
    gapped = [None if 10 <= index < 20 else value for index, value in enumerate(rising)]

    whole = render_text(
        render(column_spec(days, rising, label="n"), _window_of(days), 80, 20)
    )
    broken = render_text(
        render(column_spec(days, gapped, label="n"), _window_of(days), 80, 20)
    )

    assert broken != whole


def test_length_mismatch_raises() -> None:
    with pytest.raises(ValueError, match=r"2 values for 3 dates"):
        column_spec(_days(3), [1.0, 2.0], label="close")


def test_an_empty_series_is_a_valid_spec() -> None:
    spec = column_spec([], [], label="close", unit="USD")

    (series,) = spec.panes[0].series
    assert (series.x, series.y) == ((), ())
    assert render_text(render(spec, _WIDE_WINDOW, 80, 20)) == "close not enough data"


def test_the_engine_draws_it() -> None:
    days = _days(40)
    values = [100.0 + index % 7 + index * 0.5 for index in range(40)]
    spec = column_spec(days, values, label="close", unit="USD", asof=days[-1])

    window = _window_of(days)

    drawn = render(spec, window, 80, 20)
    # The plot rows carry no title; the title and the date of the last row reach the
    # user through the summary line and the readout, so those are what is read here.
    summary = render_text(render(spec, window, FLOOR_WIDTH - 1, 20))
    readout = build_readout(spec, window.x1).text

    assert drawn.geometry is not None
    assert "USD" in render_text(drawn)
    assert build_static_rows(spec, window, None, (80, 20)).strips
    for text in (summary, readout):
        assert "close" in text
        assert days[-1].isoformat() in text


def test_a_flat_column_is_drawn_when_the_caller_asks_for_it() -> None:
    days = _days(30)
    spec = column_spec(days, [0.0] * 30, label="flag", draw_flat=True)

    drawn = render(spec, _window_of(days), 80, 20)

    assert drawn.geometry is not None
    assert "not enough data" not in render_text(drawn)


def test_the_readout_spells_a_small_value_with_the_decimals_asked_for() -> None:
    days = _days(2)
    spec = column_spec(days, [0.000581, 0.000583], label="rate", decimals=6)

    text = build_readout(spec, float(days[1].toordinal())).text

    assert "rate 0.000583" in text
    assert "▲ +0.000002" in text


def test_a_column_and_a_pane_share_one_default_for_the_decimals() -> None:
    days = _days(2)

    spec = column_spec(days, [1.0, 2.0], label="rate")

    assert spec.panes[0].decimals == DEFAULT_DECIMALS
    assert Pane(spec.panes[0].series).decimals == DEFAULT_DECIMALS


def test_hostile_label_is_left_to_the_engine_to_clean() -> None:
    days = _days(5)
    spec = column_spec(days, [1.0, 2.0, 3.0, 2.0, 1.0], label="A\x1b[31mB\n[red]x[/]")

    text = render_text(render(spec, _window_of(days), 80, 20))

    assert "\x1b" not in text


def test_column_spec_is_exported_from_the_chart_package() -> None:
    assert exported_column_spec is column_spec
