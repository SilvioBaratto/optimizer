"""The rules and words of FRONT: the curves drawn, their marks and what is said."""

from __future__ import annotations

import datetime as dt

import pytest

from fund.analysis_types import Period
from fund.opt_rules import RowContext
from fund.opt_types import (
    RISK_MEASURES,
    Curve,
    CurveKind,
    CurvePoint,
    FrontierChoice,
    Optimiser,
    OptRow,
    RowResult,
)
from fund.tui._views.front_model import (
    MEASURES,
    Addition,
    CurveLine,
    Figure,
    RowLine,
    RowPoint,
    Shown,
    above_line,
    additions_on,
    axis_labels,
    chart_parts,
    curve_kinds,
    curve_refusal,
    frontier_row,
    legend_entries,
    limits_of,
    list_lines,
    marks_line,
    most_names_applies,
    point_at,
    point_lines,
    settings_lines,
    status_lines,
    walked,
)
from fund.tui._views.opt_model import Frame

_TAIL = (
    "cvar",
    "evar",
    "worst_realization",
    "cdar",
    "max_drawdown",
    "average_drawdown",
    "edar",
    "ulcer_index",
)
_SEMI = (
    "semi_variance",
    "semi_deviation",
    "mean_absolute_deviation",
    "first_lower_partial_moment",
)


def _frame(names: int = 4, days: int = 200) -> Frame:
    period = Period(dt.date(2026, 1, 1), dt.date(2026, 10, 1), days, (), ())
    return Frame(period, days, names, 252, False, False, False)


def _context(names: int = 10) -> RowContext:
    return RowContext(
        has_benchmark=False,
        has_weights=False,
        names=names,
        days=200,
        has_views=False,
        black_litterman_ok=True,
    )


def _point(risk: float, annual_return: float, name: str = "AAA") -> CurvePoint:
    return CurvePoint({name: 1.0}, annual_return, risk)


_MAIN = (
    _point(0.10, 0.05, "AAA"),
    _point(0.15, 0.09, "BBB"),
    _point(0.20, 0.12, "CCC"),
)


def _result(weights: dict[str, float] | None, reason: str | None = None) -> RowResult:
    return RowResult(
        row=OptRow(Optimiser.HRP, "HRP"),
        weights=weights,
        fitted=None,
        held_out=None,
        max_drawdown=None,
        cvar_95=None,
        largest=None,
        names=0,
        effective_names=None,
        breaches=(),
        reason=reason,
        notes=(),
    )


def _row(number: str, risk: float, annual_return: float) -> RowLine:
    point = Figure(risk, annual_return)
    return RowLine(number, f"Row {number}", RowPoint(_result({"AAA": 1.0}), point))


def _curve(kind: CurveKind, points: tuple[CurvePoint, ...] = _MAIN) -> CurveLine:
    return CurveLine(kind, Curve(kind, points))


def _shown(
    *curves: CurveLine,
    rows: tuple[RowLine, ...] = (),
    names: tuple[Figure, ...] = (),
    now: Figure | None = None,
) -> Shown:
    return Shown(_frame(), curves or (_curve(CurveKind.LIMITS),), names, now, rows)


# --- the cursor ------------------------------------------------------------------


def test_the_cursor_walks_the_main_curve_in_order() -> None:
    # The second portfolio has less risk than the first: the order is the curve's own.
    points = (
        _point(0.12, 0.05, "AAA"),
        _point(0.10, 0.08, "BBB"),
        _point(0.20, 0.12, "CCC"),
    )
    shown = _shown(_curve(CurveKind.LIMITS, points))
    cursor, seen = 0, []
    for _ in range(4):
        seen.append(" ".join(point_lines(shown, cursor, "variance", frozenset(), 76)))
        cursor = walked(cursor, 1, len(points))

    assert [line.split(" · ")[0] for line in seen] == [
        "Point 1 of 3",
        "Point 2 of 3",
        "Point 3 of 3",
        "Point 3 of 3",
    ]
    assert ("AAA 100.0%" in seen[0], "BBB 100.0%" in seen[1]) == (True, True)
    assert "volatility 10.0% a year" in seen[1]
    assert "average return 8.0% a year" in seen[1]
    assert walked(0, -1, 3) == 0
    assert walked(9, 1, 3) == 2
    assert walked(0, 1, 0) == 0


def test_a_click_picks_the_nearest_point() -> None:
    points = (_point(0.10, 0.05), _point(0.30, 0.09), _point(0.20, 0.07))

    # A click is in the chart's units, which are percent.
    assert point_at(points, 21.0) == 2
    assert point_at(points, -5.0) == 0
    assert point_at(points, 99.0) == 1


# --- what is drawn ---------------------------------------------------------------


def test_which_additions_start_on() -> None:
    usual = additions_on({}, most_names=False)
    limited = additions_on({}, most_names=True)

    assert usual == {Addition.WITHOUT_LIMITS, Addition.HELD_OUT}
    assert limited == {Addition.WITHOUT_LIMITS}
    assert Addition.HELD_OUT in additions_on({Addition.HELD_OUT: True}, True)
    toggled = {Addition.WITHOUT_LIMITS: False, Addition.BY_ESTIMATE: True}
    assert additions_on(toggled, False) == {Addition.HELD_OUT, Addition.BY_ESTIMATE}
    assert curve_kinds(frozenset()) == (CurveKind.LIMITS,)
    assert curve_kinds(frozenset(Addition)) == (
        CurveKind.LIMITS,
        CurveKind.WITHOUT_LIMITS,
        CurveKind.HELD_OUT,
        CurveKind.SAMPLE,
        CurveKind.LEDOIT_WOLF,
        CurveKind.EW,
    )


def test_gini_is_not_offered() -> None:
    assert set(MEASURES) == set(RISK_MEASURES) - {"gini_mean_difference"}
    reason = curve_refusal(CurveKind.LIMITS, "gini_mean_difference", 5, False)
    assert reason is not None and "not offered" in reason


@pytest.mark.parametrize("measure", _TAIL)
def test_tail_measures_are_greyed_above_50_names(measure) -> None:
    assert curve_refusal(CurveKind.LIMITS, measure, 50, False) is None
    reason = curve_refusal(CurveKind.WITHOUT_LIMITS, measure, 51, False)
    assert reason is not None and "50" in reason and "51" in reason


@pytest.mark.parametrize(
    ("measure", "most"),
    [
        ("variance", 400),
        ("standard_deviation", 400),
        *((measure, 100) for measure in _SEMI),
    ],
)
def test_other_measures_are_greyed_above_their_sizes(measure, most) -> None:
    assert curve_refusal(CurveKind.LIMITS, measure, most, False) is None
    reason = curve_refusal(CurveKind.LIMITS, measure, most + 1, False)
    assert reason is not None and str(most) in reason


def test_a_most_names_curve_is_greyed_above_50_names() -> None:
    measure = "mean_absolute_deviation"
    limited = [kind for kind in CurveKind if kind is not CurveKind.WITHOUT_LIMITS]

    for kind in limited:
        assert curve_refusal(kind, measure, 50, True) is None
        reason = curve_refusal(kind, measure, 51, True)
        assert reason is not None and "c (Limits)" in reason and "51" in reason
    assert curve_refusal(CurveKind.WITHOUT_LIMITS, measure, 51, True) is None


def test_most_names_applies_only_where_the_solver_counts_names() -> None:
    three = (("most_names", 3),)

    assert most_names_applies(FrontierChoice("cvar", three), {}, _context())
    assert most_names_applies(FrontierChoice("cvar"), {"most_names": 3}, _context())
    assert not most_names_applies(FrontierChoice("variance", three), {}, _context())
    assert not most_names_applies(
        FrontierChoice("cvar", (("most_names", 10),)), {}, _context()
    )


def test_the_limits_of_a_typed_row_are_only_the_frontiers_own() -> None:
    choice = FrontierChoice("cvar", (("cap", 0.4),))
    row = frontier_row(choice, {"floor": 0.01, "returns_method": "ew"})

    assert dict(row.settings)["risk_measure"] == "cvar"
    assert dict(row.settings)["returns_method"] == "ew"
    assert limits_of(row) == (("cap", 0.4),)


def test_the_settings_line_says_the_limits_that_act() -> None:
    choice = FrontierChoice("variance", (("cap", 0.4), ("most_names", 2)))

    said = " ".join(
        settings_lines(choice, {"budget": 0.9, "floor": 0.02}, _context(), 76)
    )

    assert "Risk measure: variance" in said
    assert "floor 2%" in said and "cap 40%" in said
    assert "invests 90%" in said
    # Variance rows take no most-names limit, so it is not listed as one that acts.
    assert "at most 2 names" not in said
    none = " ".join(settings_lines(FrontierChoice(), {}, _context(), 76))
    assert "limits: none (long only)" in none


def test_the_axes_say_the_measure_and_over_what_time() -> None:
    assert axis_labels("semi_variance") == (
        "semi-deviation, % a year",
        "average return, % a year",
    )
    assert axis_labels("cvar")[0] == "CVaR 95%, % a day"
    assert axis_labels("max_drawdown")[0] == "max drawdown, % whole period"
    for measure in MEASURES:
        across, up = axis_labels(measure)
        assert len(f"across: {across} · up: {up}") <= 72


def test_the_main_curve_is_drawn_last_and_every_curve_has_its_letter() -> None:
    away = tuple(_point(p.risk + 0.1, p.annual_return) for p in _MAIN)
    shown = _shown(
        _curve(CurveKind.LIMITS),
        _curve(CurveKind.WITHOUT_LIMITS, away),
        rows=(_row("1", 0.17, 0.02),),
        names=(Figure(0.25, 0.01),),
        now=Figure(0.18, 0.03),
    )

    parts = chart_parts(shown, 0)

    assert [label for label, _style, _points in parts.curves] == [
        "without limits",
        "your limits",
    ]
    assert parts.selected == (10.0, 5.0)
    glyphs = [glyph for glyph, _x, _y in parts.marks]
    assert glyphs == ["•", "1", "N", "W", "M"]
    assert parts.curves[-1][2][-1] == (20.0, 12.0)


def test_curve_letters_stay_apart_when_curves_coincide() -> None:
    shown = _shown(_curve(CurveKind.LIMITS), _curve(CurveKind.WITHOUT_LIMITS))

    marks = {glyph: (x, y) for glyph, x, y in chart_parts(shown, 2).marks}

    # The selected point covers the right end, so neither letter sits on it.
    assert marks["M"] == (15.0, 9.0)
    assert marks["W"] == (10.0, 5.0)


def test_the_legend_names_each_curve_and_says_what_it_is_doing() -> None:
    shown = _shown(
        _curve(CurveKind.LIMITS),
        CurveLine(CurveKind.WITHOUT_LIMITS, None),
        CurveLine(CurveKind.HELD_OUT, Curve(CurveKind.HELD_OUT, (), "Too short.")),
    )

    entries = legend_entries(shown)

    assert [entry.letter for entry in entries] == ["M", "W", "H"]
    assert entries[0].words == "your limits"
    assert entries[1].words == "without limits, computing…"
    assert entries[2].words == "held out (last 2 months), not drawn"
    assert len({entry.style for entry in entries}) == 3


def test_reasons_and_notes_are_said_with_their_curves() -> None:
    note = "Most names was not applied."
    shown = _shown(
        CurveLine(CurveKind.LIMITS, Curve(CurveKind.LIMITS, _MAIN, notes=(note,))),
        CurveLine(
            CurveKind.WITHOUT_LIMITS,
            Curve(CurveKind.WITHOUT_LIMITS, _MAIN, notes=(note,)),
        ),
        CurveLine(CurveKind.HELD_OUT, Curve(CurveKind.HELD_OUT, (), "Too short.")),
    )

    lines = status_lines(shown, 76)

    assert "H held out (last 2 months): Too short." in lines
    assert f"M, W: {note}" in lines


# --- the rows --------------------------------------------------------------------


def test_a_row_above_the_curve_is_said() -> None:
    above = _shown(rows=(_row("1", 0.125, 0.11), _row("2", 0.125, 0.06)))
    left = _shown(rows=(_row("3", 0.05, 0.01),))
    beyond = _shown(rows=(_row("4", 0.30, 0.13),))
    on_it = _shown(rows=(_row("5", 0.15, 0.09), _row("6", 0.10, 0.05)))

    assert "(1)" in above_line(above)
    assert "looser limits" in above_line(above) and "history" in above_line(above)
    assert "(3)" in above_line(left)
    assert "(4)" in above_line(beyond)
    assert above_line(on_it) == ""
    assert len(above_line(above)) <= 76


def test_the_list_carries_every_row_and_its_figures() -> None:
    shown = _shown(
        rows=(
            _row("1", 0.10, 0.05),
            RowLine("2", "Mean-risk", None),
            RowLine("3", "Broken", RowPoint(_result(None, "Not solved."), None)),
        ),
        now=Figure(0.12, 0.07),
    )

    lines = list_lines(shown, "variance", 76)

    assert lines[0].split() == ["#", "Row", "Risk", "Return"]
    assert lines[1].split() == ["now", "As", "held", "12.0%", "7.0%"]
    assert lines[2].split() == ["1", "Row", "1", "10.0%", "5.0%"]
    assert lines[3].endswith("computing…")
    assert lines[4].endswith("Not solved.")
    assert max(map(len, lines)) <= 76


def test_the_marks_are_explained() -> None:
    shown = _shown(
        rows=(_row("1", 0.1, 0.05), _row("2", 0.1, 0.05)),
        names=(Figure(0.2, 0.01),),
        now=Figure(0.1, 0.02),
    )

    assert marks_line(shown) == "1-2 rows · N as held · • a name"
    assert marks_line(_shown(rows=(_row("3", 0.1, 0.05),))) == "3 a row"
    assert marks_line(_shown()) == ""
