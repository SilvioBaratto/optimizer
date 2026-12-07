"""The time the chart engine takes to draw the heaviest chart the cockpit shows."""

from __future__ import annotations

import datetime as dt
import random
import statistics
import time

from fund.tui.charts.builders import BarData, price_spec
from fund.tui.charts.controller import ChartController
from fund.tui.charts.static_rows import build_static_rows

_BAR_COUNT = 1_260
_PLOT_SIZE = (188, 48)
_RENDERS = 20
# The design target is 20 ms; a shared CI runner can be several times slower than the
# machine the target was measured on, so the guard only catches a change of order of
# magnitude, such as a per-cell colour change or a per-point Python loop.
_BUDGET_SECONDS = 0.150


def _five_years_of_bars() -> BarData:
    """Build 1,260 weekday bars of a seeded random walk, with a volume for each."""
    rng = random.Random(7)  # noqa: S311 - seeded so the timed input never changes
    dates: list[dt.date] = []
    day = dt.date(2021, 12, 6)
    while len(dates) < _BAR_COUNT:
        if day.weekday() < 5:
            dates.append(day)
        day += dt.timedelta(days=1)
    opens, highs, lows, closes, volumes = [], [], [], [], []
    price = 100.0
    for _ in dates:
        open_ = price
        price = max(1.0, price * (1.0 + rng.gauss(0.0004, 0.012)))
        opens.append(open_)
        closes.append(price)
        highs.append(max(open_, price) * (1.0 + abs(rng.gauss(0.0, 0.004))))
        lows.append(min(open_, price) * (1.0 - abs(rng.gauss(0.0, 0.004))))
        volumes.append(float(rng.randint(500_000, 5_000_000)))
    return BarData(
        symbol="TEST",
        unit="USD",
        asof=dates[-1],
        dates=tuple(dates),
        open=tuple(opens),
        high=tuple(highs),
        low=tuple(lows),
        close=tuple(closes),
        volume=tuple(volumes),
    )


def test_candles_and_volume_redraw_stays_inside_the_budget() -> None:
    """Five years of candles over a volume pane redraw in well under 150 ms.

    The widget rebuilds its plot rows through ``build_static_rows`` whenever the data,
    the window, the size or the hidden series change, and a wheel burst or a drag
    asks for that many times a second. This draws the full five years of a candle
    chart with its volume pane on a full-screen plot, once to warm up and then 20
    times, and holds the median to the budget. The design target is 20 ms; the
    asserted figure leaves room for a slow runner and is there to catch a change of
    order of magnitude, not a few milliseconds.
    """
    controller = ChartController(price_spec(_five_years_of_bars()))
    spec, window = controller.visible_spec(), controller.window
    build_static_rows(spec, window, None, _PLOT_SIZE)

    durations: list[float] = []
    for _ in range(_RENDERS):
        started = time.perf_counter()
        rows = build_static_rows(spec, window, None, _PLOT_SIZE)
        durations.append(time.perf_counter() - started)

    # A chart too small or empty would come back as a one-line summary, and the timing
    # would then say nothing about the candle and volume panes.
    assert rows.frame is not None and rows.frame.geometry is not None
    assert len(rows.frame.geometry.panes) == 2
    assert statistics.median(durations) < _BUDGET_SECONDS
