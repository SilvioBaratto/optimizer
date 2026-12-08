"""The pure builders that turn price bars and NAV points into a chart spec."""

from __future__ import annotations

import datetime as dt
import uuid

import pytest

from fund.performance import NavPoint, portfolio_metrics
from fund.tui.charts.builders import BarData, PriceStyle, nav_spec, price_spec
from fund.tui.charts.model import SeriesKind, Window, XAxis, YScale
from fund.tui.charts.raster import FLOOR_WIDTH, render, render_text, summary_line
from fund.tui.charts.readout import build_readout
from fund.tui.charts.theme import style_for

_FIRST_DAY = dt.date(2026, 11, 2)
_ASOF = dt.date(2026, 12, 4)
_NO_FX_NOTE = "local currency, no FX adjustment"
_PID = uuid.UUID("11111111-1111-1111-1111-111111111111")
_WIDE_WINDOW = Window(0.0, 1e9)
_THEME_KEYS = {"", "axis", "grid", "label", "price", "benchmark", "volume", "drawdown"}


def _days(count: int) -> tuple[dt.date, ...]:
    return tuple(_FIRST_DAY + dt.timedelta(days=index) for index in range(count))


def _ordinals(days: tuple[dt.date, ...]) -> tuple[float, ...]:
    return tuple(float(day.toordinal()) for day in days)


def _bars(
    symbol: str = "AAPL",
    *,
    count: int = 6,
    unit: str | None = "USD",
    base: float = 100.0,
) -> BarData:
    closes = tuple(base + index * 1.5 + (index % 3) for index in range(count))
    return BarData(
        symbol=symbol,
        unit=unit,
        asof=_ASOF,
        dates=_days(count),
        open=tuple(close - 0.5 for close in closes),
        high=tuple(close + 1.0 for close in closes),
        low=tuple(close - 1.0 for close in closes),
        close=closes,
        volume=tuple(1000.0 * (index + 1) for index in range(count)),
    )


def _window_of(bars: BarData) -> Window:
    ordinals = _ordinals(bars.dates)
    return Window(ordinals[0], ordinals[-1])


def _navs() -> list[float]:
    return [100.0, 104.0, 101.0, 108.0, 99.0, 103.0, 110.0, 95.0, 97.0, 112.0]


def test_price_spec_has_candles_and_a_volume_pane() -> None:
    bars = _bars()

    spec = price_spec(bars)

    price, volume = spec.panes
    assert (price.weight, volume.weight) == (3, 1)
    assert spec.x_axis is XAxis.DATE
    assert (spec.title, spec.asof, spec.notes) == ("AAPL", _ASOF, ())
    (candles,) = price.series
    assert candles.kind is SeriesKind.CANDLE
    assert candles.x == _ordinals(bars.dates)
    assert candles.ohlc[0].open == bars.open[0]
    assert candles.ohlc[-1].close == bars.close[-1]
    (bar_series,) = volume.series
    assert bar_series.kind is SeriesKind.BAR
    assert bar_series.label == "Volume"
    assert bar_series.y == bars.volume
    assert volume.scale is YScale.LINEAR
    assert volume.priority > price.priority


def test_missing_fields_stay_none_and_are_never_zero() -> None:
    bars = BarData(
        symbol="AAPL",
        unit="USD",
        asof=_ASOF,
        dates=_days(3),
        open=(10.0, None, 12.0),
        high=(11.0, 12.0, None),
        low=(9.0, 10.0, 11.0),
        close=(10.5, None, 12.5),
        volume=(100.0, None, 300.0),
    )

    spec = price_spec(bars)

    candles = spec.panes[0].series[0]
    assert candles.ohlc[1].open is None
    assert candles.ohlc[1].close is None
    assert candles.ohlc[2].high is None
    assert spec.panes[1].series[0].y[1] is None
    text = render_text(render(spec, _window_of(bars), 80, 20))
    assert "2 bars with missing prices not drawn" in text


@pytest.mark.parametrize(
    ("style", "kind"),
    [(PriceStyle.LINE, SeriesKind.LINE), (PriceStyle.AREA, SeriesKind.AREA)],
)
def test_line_and_area_styles_draw_the_closes(
    style: PriceStyle, kind: SeriesKind
) -> None:
    bars = _bars()

    spec = price_spec(bars, style=style)

    (closes,) = spec.panes[0].series
    assert closes.kind is kind
    assert closes.y == bars.close
    assert closes.ohlc == ()


def test_log_flag_sets_the_price_pane_scale() -> None:
    bars = _bars()

    assert price_spec(bars).panes[0].scale is YScale.LINEAR
    logged = price_spec(bars, log=True)
    assert logged.panes[0].scale is YScale.LOG
    assert logged.panes[1].scale is YScale.LINEAR


def test_vs_benchmark_switches_to_rebased_close_lines() -> None:
    bars = _bars()
    index = _bars("^GSPC", count=4, unit="USD", base=4000.0)

    spec = price_spec(bars, benchmark=index, vs_benchmark=True)

    price = spec.panes[0]
    assert price.rebase is True
    assert [series.kind for series in price.series] == [SeriesKind.LINE] * 2
    assert [series.label for series in price.series] == ["AAPL", "^GSPC"]
    assert price.series[0].y == bars.close
    assert price.series[1].y == index.close
    assert price.series[1].x == _ordinals(index.dates)
    assert price.series[0].style != price.series[1].style
    assert spec.panes[1].rebase is False
    assert spec.notes == ()


def test_vs_benchmark_ignores_the_style_flag() -> None:
    spec = price_spec(
        _bars(), style=PriceStyle.AREA, benchmark=_bars("^GSPC"), vs_benchmark=True
    )

    assert [series.kind for series in spec.panes[0].series] == [SeriesKind.LINE] * 2


def test_vs_benchmark_without_a_benchmark_changes_nothing() -> None:
    bars = _bars()

    assert price_spec(bars, vs_benchmark=True) == price_spec(bars)


def test_candles_are_not_rebased_even_with_a_benchmark() -> None:
    spec = price_spec(_bars(), benchmark=_bars("^GSPC", base=4000.0))

    (series,) = spec.panes[0].series
    assert spec.panes[0].rebase is False
    assert series.kind is SeriesKind.CANDLE
    assert series.label == "AAPL"
    assert spec.notes == ()


def test_unit_mismatch_adds_the_no_fx_note() -> None:
    bars = _bars(unit="USD")

    mismatch = price_spec(bars, benchmark=_bars("^FTSE", unit="GBP"), vs_benchmark=True)
    same = price_spec(bars, benchmark=_bars("^GSPC", unit="USD"), vs_benchmark=True)
    unknown = price_spec(bars, benchmark=_bars("^GSPC", unit=None), vs_benchmark=True)
    unknown_own = price_spec(
        _bars(unit=None), benchmark=_bars("^GSPC", unit="USD"), vs_benchmark=True
    )

    assert mismatch.notes == (_NO_FX_NOTE,)
    assert same.notes == ()
    assert unknown.notes == ()
    assert unknown_own.notes == ()


def test_pence_and_pounds_count_as_different_units() -> None:
    spec = price_spec(
        _bars(unit="GBp"), benchmark=_bars("^FTSE", unit="GBP"), vs_benchmark=True
    )

    assert spec.notes == (_NO_FX_NOTE,)


def test_minor_unit_is_labelled_not_converted() -> None:
    bars = _bars(unit="GBp", base=1250.0)

    spec = price_spec(bars)

    assert spec.panes[0].unit == "GBp"
    assert spec.panes[0].series[0].ohlc[0].close == bars.close[0]
    assert price_spec(bars, style=PriceStyle.LINE).panes[0].series[0].y == bars.close


def test_an_unknown_unit_gives_no_unit_label() -> None:
    assert price_spec(_bars(unit=None)).panes[0].unit == ""


def test_bar_columns_of_different_length_are_refused() -> None:
    with pytest.raises(ValueError, match="close"):
        BarData(
            symbol="AAPL",
            unit="USD",
            asof=_ASOF,
            dates=_days(3),
            open=(1.0, 2.0, 3.0),
            high=(1.0, 2.0, 3.0),
            low=(1.0, 2.0, 3.0),
            close=(1.0, 2.0),
            volume=(1.0, 2.0, 3.0),
        )


def test_no_bars_give_a_valid_spec_that_renders_in_words() -> None:
    empty = BarData("AAPL", "USD", None, (), (), (), (), (), ())

    spec = price_spec(empty)

    assert summary_line(spec, _WIDE_WINDOW) == "AAPL not enough data"
    assert render_text(render(spec, _WIDE_WINDOW, 80, 20)) == "AAPL not enough data"


def test_a_full_price_spec_renders_at_a_normal_size() -> None:
    bars = _bars(count=40)
    spec = price_spec(bars, benchmark=_bars("^FTSE", count=40, unit="GBP"))

    frame = render(spec, _window_of(bars), 80, 20)

    assert frame.geometry is not None
    assert len(frame.geometry.panes) == 2


def test_hostile_text_is_cleaned_by_the_engine_not_interpreted() -> None:
    bars = _bars(symbol="A\x1b[31mAPL\n[red]x[/]", count=3)
    spec = price_spec(bars, style=PriceStyle.LINE)

    line = summary_line(spec, _window_of(bars))

    assert "\x1b" not in line
    assert "\n" not in line


def test_builders_name_only_theme_keys() -> None:
    bars = _bars()
    nav = nav_spec(
        _days(5),
        [1.0, 2.0, 1.5, 2.5, 2.0],
        [1.0] * 5,
        base_currency="EUR",
        asof=_ASOF,
    )
    specs = [
        price_spec(bars),
        price_spec(bars, benchmark=_bars("^GSPC"), vs_benchmark=True),
        nav,
    ]

    styles = {
        series.style for spec in specs for pane in spec.panes for series in pane.series
    }

    assert styles <= _THEME_KEYS
    assert all(key in _THEME_KEYS and style_for(key) is not None for key in styles)


def test_nav_spec_has_nav_benchmark_and_drawdown_panes() -> None:
    navs = _navs()
    benchmark = [50.0 + index for index in range(len(navs))]
    days = _days(len(navs))

    spec = nav_spec(days, navs, benchmark, base_currency="EUR", asof=_ASOF)

    nav_pane, drawdown_pane = spec.panes
    assert spec.x_axis is XAxis.DATE
    assert spec.asof == _ASOF
    assert (nav_pane.weight, drawdown_pane.weight) == (3, 1)
    assert nav_pane.rebase is True
    assert nav_pane.unit == "EUR"
    nav_series, benchmark_series = nav_pane.series
    assert [nav_series.kind, benchmark_series.kind] == [SeriesKind.LINE] * 2
    assert nav_series.y == tuple(navs)
    assert benchmark_series.y == tuple(benchmark)
    assert nav_series.style != benchmark_series.style
    assert nav_series.x == _ordinals(days)
    assert drawdown_pane.rebase is False
    assert drawdown_pane.priority == 1
    assert drawdown_pane.priority > nav_pane.priority
    (curve,) = drawdown_pane.series
    assert curve.kind is SeriesKind.AREA
    assert curve.y[0] == 0.0
    assert curve.x == nav_series.x


def test_nav_spec_leaves_the_benchmark_out_when_there_is_none() -> None:
    navs = _navs()
    days = _days(len(navs))

    absent = nav_spec(days, navs, [], base_currency="EUR", asof=_ASOF)
    blank = nav_spec(days, navs, [None] * len(navs), base_currency="EUR", asof=_ASOF)

    assert len(absent.panes[0].series) == 1
    assert absent == blank


def test_nav_spec_keeps_gaps_of_a_late_benchmark() -> None:
    spec = nav_spec(
        _days(4),
        [100.0, 101.0, 102.0, 103.0],
        [None, None, 50.0, 51.0],
        base_currency="EUR",
        asof=None,
    )

    assert spec.panes[0].series[1].y == (None, None, 50.0, 51.0)


@pytest.mark.parametrize(
    "navs",
    [
        _navs(),
        [100.0, 90.0, 95.0, 99.0, 98.0],
        [100.0, 101.0, 103.0, 106.0],
        [100.0, 80.0, 120.0, 60.0, 130.0],
    ],
)
def test_nav_drawdown_minimum_equals_portfolio_metrics_max_drawdown(
    navs: list[float],
) -> None:
    days = _days(len(navs))
    points = [
        NavPoint(date=day, nav=nav, benchmark=None)
        for day, nav in zip(days, navs, strict=True)
    ]

    spec = nav_spec(days, navs, [], base_currency="EUR", asof=None)

    curve = spec.panes[1].series[0].y
    deepest = -min(value for value in curve if value is not None)
    summary = portfolio_metrics(_PID, points)
    assert summary.max_drawdown is not None
    # The curve is in percent, the shipped figure is a fraction.
    assert deepest == pytest.approx(summary.max_drawdown * 100.0, abs=1e-7)


def test_nav_drawdown_pane_reads_in_percent() -> None:
    days = _days(3)
    day_of_the_low = float(days[1].toordinal())

    spec = nav_spec(days, [100.0, 75.0, 90.0], [], base_currency="EUR", asof=None)

    pane = spec.panes[1]
    assert pane.unit == "%"
    assert pane.series[0].y == pytest.approx((0.0, -25.0, -10.0))
    assert "Drawdown -25.00%" in build_readout(spec, day_of_the_low).text
    rows = render_text(render(spec, _WIDE_WINDOW, 80, 24)).splitlines()
    labels = [row.split()[0] for row in rows if row.split()]
    assert "-25%" in labels
    assert "0%" in labels
    assert not any(label.startswith("-0.") for label in labels)


def test_fewer_than_two_nav_points_render_as_the_summary_line() -> None:
    none = nav_spec((), [], [], base_currency="EUR", asof=None)
    one = nav_spec(_days(1), [100.0], [None], base_currency="EUR", asof=_ASOF)

    none_frame = render(none, _WIDE_WINDOW, 80, 20)
    one_frame = render(one, _WIDE_WINDOW, FLOOR_WIDTH - 1, 20)

    assert render_text(none_frame) == "NAV not enough data"
    assert none_frame.geometry is None
    assert render_text(one_frame) == "NAV 100.00EUR (1 point) as of 2026-12-04"
    assert summary_line(one, _WIDE_WINDOW) == render_text(one_frame)


def test_nav_columns_of_different_length_are_refused() -> None:
    with pytest.raises(ValueError, match="length"):
        nav_spec(_days(3), [1.0, 2.0], [], base_currency="EUR", asof=None)
