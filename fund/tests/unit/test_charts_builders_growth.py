"""The growth chart of PORT: the simulated portfolio beside its benchmark."""

from __future__ import annotations

import datetime as dt

import pytest

from fund.tui.charts.builders import growth_spec
from fund.tui.charts.model import SeriesKind, XAxis

_DAYS = tuple(dt.date(2026, 1, 5) + dt.timedelta(days=at) for at in range(4))
_PORTFOLIO = (100.0, 101.0, 99.0, 102.0)


def test_growth_spec_has_one_pane_and_names_the_simulation() -> None:
    benchmark = (None, 100.0, 100.5, 101.0)

    spec = growth_spec(
        _DAYS, _PORTFOLIO, benchmark, benchmark_label="SXR8.DE", asof=_DAYS[-1]
    )

    (pane,) = spec.panes
    assert (spec.x_axis, spec.asof, spec.title) == (
        XAxis.DATE,
        _DAYS[-1],
        "Growth of 100",
    )
    assert (pane.rebase, pane.draw_flat, pane.unit) == (True, True, "")
    assert [series.label for series in pane.series] == [
        "Portfolio (simulated)",
        "SXR8.DE",
    ]
    assert [series.kind for series in pane.series] == [SeriesKind.LINE] * 2
    assert [series.style for series in pane.series] == ["price", "benchmark"]
    assert pane.series[1].y == benchmark


@pytest.mark.parametrize("benchmark", [(), (None, None, None, None)])
def test_without_a_benchmark_the_portfolio_is_drawn_alone(
    benchmark: tuple[None, ...],
) -> None:
    spec = growth_spec(
        _DAYS, _PORTFOLIO, benchmark, benchmark_label="SXR8.DE", asof=None
    )

    (pane,) = spec.panes
    assert [series.label for series in pane.series] == ["Portfolio (simulated)"]


def test_a_benchmark_of_another_length_is_refused() -> None:
    with pytest.raises(ValueError, match="length"):
        growth_spec(_DAYS, _PORTFOLIO, (100.0,), benchmark_label="SXR8.DE", asof=None)
