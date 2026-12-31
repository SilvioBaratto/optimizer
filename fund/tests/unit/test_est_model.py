"""The words and tables of the EST screen, over figures made by hand."""

from __future__ import annotations

import datetime as dt
from types import SimpleNamespace
from typing import Any

from fund.analysis_types import Period
from fund.lab_types import (
    EW_MIN_DAYS,
    NEEDS_SHARED_DAYS,
    RETURN_METHODS,
    RISK_METHODS,
    EstAnalysis,
    Estimates,
)
from fund.tui._views.est_model import (
    RETURN_LABELS,
    RISK_LABELS,
    MethodChoice,
    estimate_rows,
    figure_notes,
    greyed_methods,
    greyed_notes,
    mark_note,
    method_label,
    missing_sentence,
    working_sentence,
)

_FAILED = "Could not be computed from these days and names."
_DEFAULT = ("empirical", "ledoit_wolf", True)
_OF_THE_RUN = ("empirical", "ledoit_wolf", False)


def _figures(**changes: Any) -> Estimates:
    """Two names under two return and three risk methods."""
    given: dict[str, Any] = {
        "returns_by_method": {
            "empirical": {"AAA": 0.12, "BBB": 0.08},
            "shrunk": {"AAA": 0.105, "BBB": 0.095},
        },
        "volatility_by_method": {
            "empirical": {"AAA": 0.24, "BBB": 0.2},
            "ledoit_wolf": {"AAA": 0.23, "BBB": 0.21},
            "ew": {"AAA": 0.28, "BBB": 0.25},
        },
        "average_correlation": {"empirical": 0.41, "ledoit_wolf": 0.36, "ew": 0.52},
        "portfolio_return": {"empirical": 0.1, "shrunk": 0.099},
        "portfolio_volatility": {"empirical": 0.11, "ledoit_wolf": 0.112, "ew": 0.13},
        "failed": {},
        "names": ("AAA", "BBB"),
    }
    return Estimates(**{**given, **changes})


def _words(rows: tuple[str, ...]) -> list[list[str]]:
    return [row.split() for row in rows]


def _starting(rows: tuple[str, ...], head: str) -> list[str]:
    return next(row.split() for row in rows if row.startswith(head))


def test_every_method_has_a_label() -> None:
    assert tuple(RETURN_LABELS) == RETURN_METHODS
    assert tuple(RISK_LABELS) == RISK_METHODS


def test_the_screen_opens_with_the_default_methods_and_keeps_their_order() -> None:
    opening = MethodChoice()

    assert opening == (("empirical",), ("empirical", "ledoit_wolf", "ew"))
    switched = opening.toggling("oas", risk=True).toggling("empirical", risk=True)
    assert switched.risks == ("ledoit_wolf", "oas", "ew")
    assert switched.returns == opening.returns
    assert opening.toggling("shrunk", risk=False).returns == ("empirical", "shrunk")
    assert opening.toggling("empirical", risk=False).returns == ()


def test_volatility_then_return_with_portfolio_and_correlation_rows() -> None:
    rows = estimate_rows(_figures(), _DEFAULT, width=80)

    assert _words(rows) == [
        ["Volatility", "a", "year", "sample", "Ledoit-Wolf*", "EW"],
        ["AAA", "24.0%", "23.0%", "28.0%"],
        ["BBB", "20.0%", "21.0%", "25.0%"],
        ["Portfolio", "11.0%", "11.2%", "13.0%"],
        ["Average", "correlation", "0.41", "0.36", "0.52"],
        [],
        ["Return", "a", "year", "sample*", "shrunk"],
        ["AAA", "12.0%", "10.5%"],
        ["BBB", "8.0%", "9.5%"],
        ["Portfolio", "10.0%", "9.9%"],
    ]


def test_the_candidates_methods_are_marked() -> None:
    marks = ("empirical", "empirical", False)

    rows = estimate_rows(_figures(), marks, width=80)

    assert rows[0].split()[3:] == ["sample*", "Ledoit-Wolf", "EW"]
    assert _starting(rows, "Return")[3:] == ["sample*", "shrunk"]
    assert method_label("empirical", risk=True, marks=marks) == "sample*"
    assert method_label("ledoit_wolf", risk=True, marks=marks) == "Ledoit-Wolf"
    assert mark_note(False) == "* used by this run's candidates"
    # Without a run to read it from, the default is never called the candidates'.
    assert mark_note(True) == "* the default"


def test_a_list_has_no_portfolio_row() -> None:
    figures = _figures(portfolio_return={}, portfolio_volatility={})

    rows = estimate_rows(figures, _DEFAULT, width=80)

    assert not any(row.startswith("Portfolio") for row in rows)


def test_one_name_has_no_correlation_row() -> None:
    rows = estimate_rows(_figures(average_correlation={}), _DEFAULT, width=80)

    assert not any(row.startswith("Average") for row in rows)


def test_a_failed_method_shows_why_in_its_column() -> None:
    figures = _figures(
        volatility_by_method={"empirical": {"AAA": 0.24, "BBB": 0.2}},
        average_correlation={"empirical": 0.41},
        portfolio_volatility={"empirical": 0.11},
        failed={
            "risk:graphical_lasso_cv": _FAILED,
            "risk:ew": NEEDS_SHARED_DAYS,
            "risk:regime_adjusted_ew": NEEDS_SHARED_DAYS,
        },
    )

    rows = estimate_rows(figures, _OF_THE_RUN, width=80)
    text = "\n".join(rows)

    # In the order of the methods, not of the failures.
    assert rows[0].split()[3:] == [
        "sample",
        "EW",
        *("regime", "EW"),
        *("graphical", "lasso"),
    ]
    assert _starting(rows, "AAA")[1:] == [
        "24.0%",
        *("needs", "40"),
        *("needs", "40"),
        *("not", "computed"),
    ]
    assert _starting(rows, "Average")[2:] == [
        "0.41",
        *("needs", "40"),
        *("needs", "40"),
        *("not", "computed"),
    ]
    assert f"EW, regime EW: {NEEDS_SHARED_DAYS}" in text
    assert f"graphical lasso: {_FAILED}" in text
    assert NEEDS_SHARED_DAYS == "Needs 40 shared days."


def test_the_short_history_cell_names_the_days_the_method_needs() -> None:
    figures = _figures(
        returns_by_method={},
        portfolio_return={},
        failed={"return:ew": NEEDS_SHARED_DAYS},
    )

    rows = estimate_rows(figures, _DEFAULT, width=80)

    assert f"needs {EW_MIN_DAYS}" in "\n".join(rows)


def test_a_side_with_every_method_failed_still_has_its_table() -> None:
    figures = _figures(
        returns_by_method={},
        portfolio_return={},
        failed={"return:ew": NEEDS_SHARED_DAYS},
    )

    rows = estimate_rows(figures, _DEFAULT, width=80)

    assert _starting(rows, "Return")[3:] == ["EW"]
    assert rows[-1] == f"EW: {NEEDS_SHARED_DAYS}"


def test_columns_that_do_not_fit_go_on_in_further_blocks() -> None:
    every = {method: {"AAA": 0.2, "BBB": 0.3} for method in RISK_METHODS}
    figures = _figures(
        volatility_by_method=every,
        average_correlation=dict.fromkeys(RISK_METHODS, 0.5),
        portfolio_volatility=dict.fromkeys(RISK_METHODS, 0.1),
        returns_by_method={},
        portfolio_return={},
    )

    rows = estimate_rows(figures, _DEFAULT, width=60)

    heads = [row for row in rows if row.startswith("Volatility a year")]
    assert len(heads) > 1
    named = " ".join(row.removeprefix("Volatility a year") for row in heads)
    for method in RISK_METHODS:
        assert RISK_LABELS[method] in named
    assert all(len(row) <= 60 for row in rows)
    # Every block repeats the names, so no figure is left without one.
    assert sum(row.startswith("AAA") for row in rows) == len(heads)
    # A blank line sets each further block off from the one above it.
    assert all(rows[at - 1] == "" for at, row in enumerate(rows) if at and row in heads)


def test_a_ticker_is_cleaned_and_markup_stays_literal() -> None:
    names = ("\x1b[31mA\nB", "[red]Z")
    column = dict.fromkeys(names, 0.1)
    figures = _figures(
        volatility_by_method={"empirical": column},
        returns_by_method={},
        names=names,
    )

    text = "\n".join(estimate_rows(figures, _DEFAULT, width=80))

    assert "\x1b" not in text
    assert "[red]Z" in text


def test_no_method_gives_no_rows() -> None:
    figures = _figures(returns_by_method={}, volatility_by_method={})

    assert estimate_rows(figures, _DEFAULT, width=80) == ()


_EQUAL = "Equilibrium returns use equal weights: a list has none."
_SPREAD = (
    "The shrunk return spreads the names further apart than the sample average does: "
    "the library sets no limit on that shrinkage."
)


def test_equilibrium_on_a_list_is_labelled_equal_weights() -> None:
    figures = _figures(returns_by_method={"equilibrium": {"AAA": 0.1, "BBB": 0.2}})

    assert figure_notes(figures, listed=True) == (_EQUAL,)
    assert figure_notes(figures, listed=False) == ()
    assert figure_notes(_figures(), listed=True) == ()


def test_a_shrunk_return_wider_than_the_sample_one_is_said() -> None:
    def notes(shrunk: dict[str, float] | None) -> tuple[str, ...]:
        returns = {"empirical": {"AAA": 0.12, "BBB": 0.08}}
        if shrunk is not None:
            returns["shrunk"] = shrunk
        return figure_notes(_figures(returns_by_method=returns), listed=False)

    assert notes({"AAA": 0.2, "BBB": -0.1}) == (_SPREAD,)
    assert notes({"AAA": 0.11, "BBB": 0.09}) == ()
    assert notes({"AAA": 0.12, "BBB": 0.08}) == ()
    # Said only while both are shown.
    assert notes(None) == ()
    alone = _figures(returns_by_method={"shrunk": {"AAA": 0.9, "BBB": -0.9}})
    assert figure_notes(alone, listed=False) == ()


def test_names_that_never_move_are_named() -> None:
    assert figure_notes(_figures(flat=("FLAT",)), listed=False) == (
        "No movement: FLAT",
    )


def test_only_a_slow_method_above_its_size_is_greyed() -> None:
    assert greyed_methods(300) == frozenset()
    assert greyed_notes(300) == ()
    assert greyed_methods(301) == {"graphical_lasso_cv"}
    assert greyed_notes(301) == ("⊘ graphical lasso: too slow above 300 names",)


def test_the_working_sentence_counts_names_and_methods() -> None:
    assert working_sentence(12, 4) == (
        "calculating the estimates of 12 names under 4 methods…"
    )
    assert (
        working_sentence(1, 1) == "calculating the estimates of 1 name under 1 method…"
    )


def _book(*tickers: str) -> Any:
    return SimpleNamespace(prices=SimpleNamespace(columns=list(tickers)))


def _analysis(
    figures: Estimates | None, *, days: int = 50, dropped: tuple[str, ...] = ()
) -> EstAnalysis:
    day = dt.date(2026, 1, 5)
    return EstAnalysis(Period(day, day, days, (), dropped), figures)


def test_a_missing_figure_is_said_in_one_sentence() -> None:
    nothing = Estimates({}, {}, {}, {}, {}, {}, (), ("FLAT",))
    unchosen = Estimates({}, {}, {}, {}, {}, {}, ("AAA",))

    assert missing_sentence(_book("AAA"), _analysis(_figures())) == ""
    assert missing_sentence(_book("AAA"), _analysis(None, days=19)) == (
        "fewer than 20 shared days: no figures"
    )
    assert missing_sentence(_book("AAA"), _analysis(None, dropped=("AAA",))) == (
        "every name is left out; press X to put all back"
    )
    assert missing_sentence(_book("AAA"), _analysis(None)) == (
        "no name kept has a weight: no figures"
    )
    assert missing_sentence(_book("FLAT"), _analysis(nothing)) == (
        "no price moved in these days, so there are no figures. No movement: FLAT"
    )
    assert missing_sentence(_book("AAA"), _analysis(unchosen)) == (
        "no method is switched on; press m to choose"
    )
