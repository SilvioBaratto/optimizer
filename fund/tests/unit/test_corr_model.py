"""``corr_model``: the cells, the readout, the settings and the sentences of CORR."""

from __future__ import annotations

import datetime as dt
from types import SimpleNamespace
from typing import Any

import pytest

from fund.analysis_types import Period
from fund.lab_types import CorrAnalysis, CorrFigure, CorrView, Grouping, Similarity
from fund.tui._views.corr_model import (
    effective_similarity,
    group_line,
    heat_rows,
    missing_sentence,
    next_similarity,
    readout,
    readout_lines,
    rows_that_fit,
    settings_line,
    similarity_notes,
    tree_width,
    working_sentence,
)

# The multiplication sign between the two sides of a cell.
_BY = "\u00d7"

_VIEW = CorrView(
    labels=("AAA", "BBB +1"),
    members=(("AAA",), ("BBB", "CCC")),
    cells=((1.0, -0.15), (-0.15, 0.7)),
    tree=("─┐", "─┘"),
    flat=(),
)


def _view(*cells: tuple[float | None, ...], **changes: Any) -> CorrView:
    names = tuple(f"N{at}" for at in range(len(cells)))
    fields: dict[str, Any] = {
        "labels": names,
        "members": tuple((name,) for name in names),
        "cells": cells,
        "tree": ("─",) * len(cells),
        "flat": (),
    }
    return CorrView(**(fields | changes))


def _book(*tickers: str) -> Any:
    return SimpleNamespace(prices=SimpleNamespace(columns=tickers))


def _analysis(
    *,
    names: int = 3,
    days: int = 250,
    view: CorrView | None = None,
    limiters: tuple[str, ...] = (),
    dropped: tuple[str, ...] = (),
) -> CorrAnalysis:
    period = Period(dt.date(2025, 1, 2), dt.date(2026, 1, 2), days, limiters, dropped)
    return CorrAnalysis(period, names, view)


# --- the readout ----------------------------------------------------------------


def test_the_readout_names_both_and_signs_the_figure() -> None:
    between = readout(_VIEW, 0, 1, CorrFigure.CORRELATION)
    alone = readout(_VIEW, 0, 0, CorrFigure.CORRELATION)
    within = readout(_VIEW, 1, 1, CorrFigure.CORRELATION)

    assert between == f"AAA {_BY} BBB +1   average correlation -0.15"
    assert alone == f"AAA {_BY} AAA   correlation +1.00"
    assert within == "within BBB +1   average correlation +0.70"


def test_the_readout_of_a_covariance_is_a_year_with_four_decimals() -> None:
    view = _view((0.04, 0.0123456), (0.0123456, 0.09))

    text = readout(view, 0, 1, CorrFigure.COVARIANCE)

    assert text == f"N0 {_BY} N1   covariance a year +0.0123"


def test_a_cell_without_a_figure_reads_a_dash() -> None:
    view = _view((None, None), (None, None))

    assert readout(view, 0, 1, CorrFigure.CORRELATION).endswith("correlation —")


# --- the cells ------------------------------------------------------------------


def test_a_negative_cell_carries_a_minus_sign() -> None:
    top, bottom = heat_rows(_VIEW, CorrFigure.CORRELATION)

    assert [cell.text for cell in top.cells] == ["██", "-░"]
    assert [cell.text for cell in bottom.cells] == ["-░", "▓▓"]
    assert [cell.share for cell in top.cells] == [1.0, -0.15]
    assert (top.tree, top.label, top.group) == ("─┐", "AAA", False)
    assert (bottom.label, bottom.group) == ("BBB +1", True)


def test_correlation_is_coloured_on_a_fixed_scale() -> None:
    view = _view((0.3, -0.3), (-0.3, 0.3))

    top = heat_rows(view, CorrFigure.CORRELATION)[0]

    assert [cell.share for cell in top.cells] == [0.3, -0.3]


def test_covariance_is_coloured_against_its_largest_value() -> None:
    view = _view((0.02, -0.04), (-0.04, 0.08))

    top, bottom = heat_rows(view, CorrFigure.COVARIANCE)

    assert [cell.share for cell in (*top.cells, *bottom.cells)] == [
        0.25,
        -0.5,
        -0.5,
        1.0,
    ]


def test_a_cell_without_a_figure_or_a_scale_is_still_drawn() -> None:
    missing = heat_rows(_view((None,)), CorrFigure.CORRELATION)[0]
    no_scale = heat_rows(_view((0.0,)), CorrFigure.COVARIANCE)[0]

    assert (missing.cells[0].text, missing.cells[0].share) == ("··", None)
    assert no_scale.cells[0].share == 0.0


def test_labels_are_cleaned_and_markup_stays_literal() -> None:
    view = _view((1.0,), members=(("[b]\x1b[2J\nX",),))

    assert heat_rows(view, CorrFigure.CORRELATION)[0].label == "[b][2J X"
    assert readout(view, 0, 0, CorrFigure.CORRELATION).startswith(f"[b][2J X {_BY} ")


def test_a_long_ticker_is_cut_and_keeps_the_count_of_its_group() -> None:
    members = (("ABCDEFGHIJKLMNOP", "B", "C"),)
    view = _view((1.0,), members=members)

    label = heat_rows(view, CorrFigure.CORRELATION)[0].label

    assert label.endswith("… +2")
    assert len(label) <= 14


# --- the settings ---------------------------------------------------------------


def test_the_settings_line_marks_the_figure_and_names_the_two_methods() -> None:
    line = settings_line(
        CorrFigure.COVARIANCE, Similarity.COVARIANCE, Grouping.WARD, 78
    )

    assert "● Covariance" in line
    assert "● Correlation" not in line
    assert "Similarity: Gerber covariance" in line
    assert "Grouping: Ward" in line
    assert "\n" not in line


def test_a_long_settings_line_breaks_before_the_methods() -> None:
    line = settings_line(
        CorrFigure.CORRELATION, Similarity.DISTANCE_CORRELATION, Grouping.WARD, 78
    )

    figures, methods = line.split("\n")
    assert "● Correlation" in figures
    assert methods == "Similarity: Distance correlation   Grouping: Ward"


def test_a_slow_similarity_is_skipped_and_replaced_above_its_size() -> None:
    slow = Similarity.DISTANCE_CORRELATION

    assert effective_similarity(slow, 50) is slow
    assert effective_similarity(slow, 51) is Similarity.PEARSON
    assert next_similarity(Similarity.COVARIANCE, 50) is slow
    assert next_similarity(Similarity.COVARIANCE, 51) is Similarity.MUTUAL_INFORMATION
    assert next_similarity(Similarity.MUTUAL_INFORMATION, 51) is Similarity.PEARSON


def test_a_greyed_similarity_says_why() -> None:
    greyed = similarity_notes(Similarity.PEARSON, 51)
    replaced = similarity_notes(Similarity.DISTANCE_CORRELATION, 51)

    assert greyed == ("⊘ Distance correlation: too slow above 50 names",)
    assert replaced == (
        "⊘ Distance correlation: too slow above 50 names, so Pearson is used",
    )
    assert similarity_notes(Similarity.PEARSON, 50) == ()


def test_a_slow_risk_method_is_not_named_among_the_similarities() -> None:
    # Above the size at which graphical lasso, a risk method, is slow too.
    assert similarity_notes(Similarity.PEARSON, 301) == (
        "⊘ Distance correlation: too slow above 50 names",
    )


@pytest.mark.parametrize(
    "similarity", [Similarity.DISTANCE_CORRELATION, Similarity.MUTUAL_INFORMATION]
)
def test_a_similarity_that_ignores_the_sign_says_so(similarity: Similarity) -> None:
    (note,) = similarity_notes(similarity, 3)

    assert "ignores the sign" in note


# --- what is missing ------------------------------------------------------------


def test_fewer_than_two_names_is_one_sentence() -> None:
    sentence = missing_sentence(_book("AAA"), _analysis(names=1))

    assert sentence == "a correlation needs at least two names with prices"


def test_under_20_shared_days_names_the_limiter() -> None:
    analysis = _analysis(days=19, limiters=("NEW\x07F",))

    sentence = missing_sentence(_book("AAA", "NEWF"), analysis)

    assert sentence == "fewer than 20 shared days, limited by NEWF: no figures"


def test_under_20_shared_days_without_a_limiter_still_says_so() -> None:
    sentence = missing_sentence(_book("AAA", "BBB"), _analysis(days=5))

    assert sentence == "fewer than 20 shared days: no figures"


def test_every_name_left_out_offers_to_put_them_back() -> None:
    analysis = _analysis(names=0, days=0, dropped=("AAA", "BBB"))

    sentence = missing_sentence(_book("AAA", "BBB"), analysis)

    assert sentence == "every name is left out; press X to put all back"


def test_one_moving_name_is_said_with_the_names_that_do_not_move() -> None:
    still = _view((1.0,), flat=("FLAT", "DULL"))

    sentence = missing_sentence(
        _book("AAA", "FLAT", "DULL"), _analysis(names=3, view=still)
    )

    assert sentence == (
        "a correlation needs at least two names whose price moves. "
        "No movement: FLAT, DULL"
    )


def test_nothing_is_missing_with_two_moving_names() -> None:
    analysis = _analysis(view=_VIEW)

    assert missing_sentence(_book("AAA", "BBB", "CCC"), analysis) == ""


def test_an_opened_group_says_how_to_return() -> None:
    opened = _view((1.0, 0.0), (0.0, 1.0), members=(("A", "B"), ("C",)), path=(1,))

    assert group_line(opened) == "Inside a group of 3 names; ⌫ goes back"
    assert group_line(_VIEW) == ""


def test_the_screen_says_what_it_is_working_out() -> None:
    words = working_sentence(
        12, CorrFigure.COVARIANCE, Similarity.DISTANCE_CORRELATION, Grouping.SINGLE
    )

    assert words == (
        "calculating the covariances of 12 names (Distance correlation, single)…"
    )


# --- what fits ------------------------------------------------------------------


def test_the_rows_that_fit_follow_the_room_left_and_are_never_under_two() -> None:
    assert rows_that_fit(-1, 10, 20) == 2
    assert rows_that_fit(8, 78, 20) == 8
    # The cells take two columns a name, so a narrow panel holds fewer rows.
    assert rows_that_fit(60, 50, 200) < rows_that_fit(60, 150, 200)
    assert 4 <= tree_width(20) <= tree_width(200) <= 16


def test_room_beyond_the_names_changes_nothing() -> None:
    assert rows_that_fit(40, 78, 12) == rows_that_fit(12, 78, 12) == 12


@pytest.mark.parametrize(("width", "lines"), [(150, 1), (80, 1), (40, 2)])
def test_a_narrow_panel_keeps_a_second_line_for_the_readout(
    width: int, lines: int
) -> None:
    assert readout_lines(width) == lines
