"""The words and the table of OPT, laid out from built figures without a terminal."""

from __future__ import annotations

import datetime as dt
from typing import Any

from fund.analysis_types import Period
from fund.lab_types import ViewMethod
from fund.opt_rules import RowContext, profile_values
from fund.opt_types import Figures, Optimiser, OptRow, RowResult
from fund.tui._views.opt_model import (
    Frame,
    Line,
    detail_lines,
    header_note,
    held_out_heading,
    opt_table,
    rows_sentence,
    uses_views,
)
from fund.tui.row_store import UNREADABLE_ROWS, SavedRows

_WIDTH = 75
_HELD = "held out (last 9 months)"
_CONTEXT = RowContext(
    has_benchmark=False,
    has_weights=True,
    names=3,
    days=200,
    has_views=False,
    black_litterman_ok=True,
)


def _result(row: OptRow | None = None, **changed: Any) -> RowResult:
    values: dict[str, Any] = {
        "row": row,
        "weights": {"AAA": 0.6, "BBB": 0.4},
        "fitted": Figures(0.152, 0.161, 0.94),
        "held_out": Figures(-0.052, 0.182, -0.29),
        "max_drawdown": 0.213,
        "cvar_95": 0.0244,
        "largest": 0.6,
        "names": 2,
        "effective_names": 1.92,
        "breaches": (),
        "reason": None,
        "notes": (),
    }
    return RowResult(**{**values, **changed})


def _line(
    label: str = "Mean-risk",
    result: RowResult | None = None,
    row: OptRow | None = None,
    number: str = "1",
) -> Line:
    return Line(number, label, row or OptRow(Optimiser.MEAN_RISK, label), result)


def _detail(line: Line, **changed: Any) -> str:
    arguments: dict[str, Any] = {
        "profile": profile_values(None),
        "context": _CONTEXT,
        "barred": frozenset(),
        "width": _WIDTH,
    }
    return "\n".join(detail_lines(line, **{**arguments, **changed}))


def test_the_columns_fit_80_columns_with_every_figure_whole() -> None:
    lines = [
        Line("now", "As held", None, _result(largest=1.0)),
        _line("Min variance", _result(breaches=("a", "b")), number="12"),
        _line("A label far too long for its column", _result()),
    ]

    # What a panel of an 80-column terminal leaves the table beside the cursor.
    table = opt_table(lines, 73, _HELD)

    every = (table.groups, table.heading, *table.rows)
    assert max(len(text) for text in every) <= 73
    assert "fitted on all days" in table.groups
    assert _HELD in table.groups
    assert table.heading.split() == [
        "#",
        "Row",
        "Return",
        "Vol",
        "Sharpe",
        "Return",
        "Vol",
        "Sharpe",
        "Largest",
        "Breaks",
    ]
    assert table.rows[0].split()[:3] == ["now", "As", "held"]
    assert "100.0%" in table.rows[0]
    assert "Min variance" in table.rows[1]
    assert table.rows[1].split()[-9:] == [
        "15.2%",
        "16.1%",
        "0.94",
        "-5.2%",
        "18.2%",
        "-0.29",
        "60.0%",
        "●",
        "2",
    ]
    assert "…" in table.rows[2]


def test_a_row_still_computing_says_so() -> None:
    table = opt_table([_line("HRP")], _WIDTH, _HELD)

    assert table.rows[0].split() == ["1", "HRP", "computing…"]
    assert "computing…" in _detail(_line("HRP"))


def test_a_row_without_figures_shows_why_in_the_table_and_whole_below() -> None:
    reason = "Too little shared history: " + "word " * 20 + "the end."
    failed = _result(weights=None, fitted=None, held_out=None, reason=reason)

    table = opt_table([_line(result=failed)], _WIDTH, _HELD)

    assert "Too little shared history" in table.rows[0]
    assert table.rows[0].endswith("…")
    assert len(table.rows[0]) <= _WIDTH
    assert "the end." in " ".join(_detail(_line(result=failed)).split())


def test_a_figure_that_is_not_there_reads_a_dash() -> None:
    bare = _result(held_out=None, fitted=Figures(0.1, 0.1, None))

    table = opt_table([_line(result=bare)], _WIDTH, _HELD)

    shown = table.rows[0].split()[-7:]
    assert shown == ["10.0%", "10.0%", "—", "—", "—", "—", "60.0%"]


def test_the_held_out_heading_says_how_long_the_period_is() -> None:
    assert held_out_heading(756, 252) == "held out (last 9 months)"
    assert held_out_heading(100, 252) == "held out (last 25 days)"
    assert held_out_heading(60, 252) == "held out: under 20 days"


def test_the_settings_in_words_are_those_that_act() -> None:
    row = OptRow(Optimiser.MEAN_RISK, "Mean-risk", (("cap", 0.1),), "mean_risk")

    shown = _detail(_line(row=row, result=_result(row)))

    assert shown.startswith("Row 1 · Mean-risk")
    for words in ("mean-risk", "max ratio", "variance", "cap 10%", "Ledoit-Wolf risk"):
        assert words in shown
    # Nothing that would not change the weights is listed.
    for words in ("risk aversion", "tail", "floor", "L1", "L2", "gamma"):
        assert words not in shown


def test_a_changed_setting_that_does_not_act_is_said() -> None:
    settings = (("objective", "minimize_risk"), ("cost", 0.01))
    row = OptRow(Optimiser.MEAN_RISK, "Cheap", settings)

    shown = " ".join(_detail(_line("Cheap", _result(row), row)).split())

    assert "Not applied: A cost needs a mean-risk row" in shown
    assert "cost 1%" not in shown


def test_unused_views_are_not_said_to_be_typed_when_none_are() -> None:
    settings = (("views_method", "entropy_pooling"),)
    row = OptRow(Optimiser.BENCHMARK_TRACKER, "Tracker", settings)

    shown = " ".join(_detail(_line("Tracker", _result(row), row)).split())

    assert "Not applied: It fits on returns over the benchmark" in shown
    assert "typed" not in shown


def test_the_detail_gives_breaches_notes_figures_and_weights() -> None:
    result = _result(
        weights={"BBB": 0.4, "AAA": 0.6, "CCC": 0.0},
        breaches=("Over the profile's cap of 10%: AAA.",),
        notes=("Something the owner should know.",),
    )

    shown = _detail(_line(result=result), barred=frozenset({"BBB"}))

    assert "● Breaks: Over the profile's cap of 10%: AAA." in shown
    assert "Something the owner should know." in shown
    assert "worst drawdown 21.3%" in shown
    assert "CVaR 95% 2.4%" in shown
    assert "2 names" in shown
    assert "effective 1.9" in shown
    assert "AAA 60.0%  BBB (barred) 40.0%" in shown
    assert "CCC" not in shown


def test_a_trace_weight_is_not_shown_as_nothing() -> None:
    result = _result(weights={"AAA": 1.0, "BBB": 1e-7})

    shown = _detail(_line(result=result))

    assert "BBB <0.1%" in shown


def test_a_weight_that_does_not_count_as_held_reads_below_a_tenth() -> None:
    result = _result(weights={"AAA": 0.999, "BBB": 0.00096})

    shown = _detail(_line(result=result))

    assert "BBB <0.1%" in shown


def test_no_line_of_the_detail_is_wider_than_asked() -> None:
    weights = {f"LONGNAME{at:02}.MI": 0.05 for at in range(20)}
    result = _result(weights=weights, names=20, notes=("word " * 60,))

    shown = _detail(_line(result=result), width=60)

    assert max(len(text) for text in shown.splitlines()) <= 60
    assert "LONGNAME19.MI 5.0%" in shown


def test_stored_names_reach_the_screen_without_control_characters() -> None:
    result = _result(weights={"BAD\x1b[2J": 1.0})
    line = _line("evil\x07label", result)

    assert "\x07" not in "".join(opt_table([line], _WIDTH, _HELD).rows)
    shown = _detail(line)
    assert "\x1b" not in shown and "\x07" not in shown


def test_the_now_line_has_no_settings() -> None:
    shown = _detail(Line("now", "As held", None, _result()))

    assert shown.startswith("now · As held")
    assert "mean-risk" not in shown
    assert "worst drawdown" in shown


def test_a_row_that_uses_your_views_says_they_knew_the_held_out_period() -> None:
    method = ViewMethod.ENTROPY_POOLING.value
    viewed = OptRow(Optimiser.HRP, "Viewed", (("views_method", method),))
    stack = OptRow(Optimiser.STACKING, "Stack", members=(viewed,))
    plain = OptRow(Optimiser.HRP, "HRP")

    assert [uses_views(row) for row in (viewed, stack, plain)] == [True, True, False]
    words = "The views were typed knowing the held-out period."
    context = RowContext(False, True, 3, 200, True, True)
    shown = _detail(_line("Viewed", _result(viewed), viewed), context=context)
    assert words in " ".join(shown.split())
    assert "your views by entropy pooling" in " ".join(shown.split())
    assert words not in _detail(_line("HRP", _result(plain), plain))


def test_the_rows_are_said_to_be_missing_for_the_right_reason() -> None:
    frontier = UNREADABLE_ROWS.frontier
    rows = SavedRows((OptRow(Optimiser.HRP, "HRP"),), frontier)

    assert rows_sentence(None, False) == "reading the saved rows…"
    assert "store cannot be reached" in rows_sentence(UNREADABLE_ROWS, True)
    unreadable = rows_sentence(UNREADABLE_ROWS, False)
    assert "cannot be read" in unreadable and "left as they are" in unreadable
    assert rows_sentence(SavedRows((), frontier), False) == "There are no rows."
    assert rows_sentence(rows, False) == ""


def test_the_header_names_the_run_universe_and_an_uncovered_benchmark() -> None:
    period = Period(dt.date(2024, 1, 2), dt.date(2024, 3, 29), 60, (), ())
    frame = Frame(period, 60, 3, 252, True, False, True)

    both = header_note(frame, 40)

    assert "from 40 names of the run" in both
    assert "benchmark does not cover this period" in both
    assert header_note(frame._replace(benchmark_uncovered=False), None) == ""
