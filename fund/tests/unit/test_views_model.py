"""The words and the form rules of VIEWS, over hand-built figures.

No screen, database or solver is involved: the figures are written into a
``ViewsAnalysis`` by hand, so each sentence and row can be checked on its own.
"""

from __future__ import annotations

import datetime as dt
from types import SimpleNamespace

import pytest

from fund.analysis_types import Period
from fund.lab_types import (
    TAIL_CONFIDENCE,
    Relation,
    Subject,
    View,
    ViewKind,
    ViewMethod,
    ViewRefusal,
    ViewResult,
    ViewStart,
    YearFigures,
)
from fund.lab_views_book import ViewsAnalysis
from fund.tui._views.views_form_model import (
    TIMES,
    FormError,
    FormNames,
    form_names,
    kind_hint,
    multiple_allowed,
    other_options,
    relation_options,
    subject_options,
    typed_view,
    unit_words,
)
from fund.tui._views.views_model import (
    SAVED_HEADINGS,
    figure_lines,
    footnotes,
    inactive_reason,
    missing_sentence,
    refusal_sentence,
    view_lines,
    view_sentence,
    working_sentence,
)

_NAMES = ("AAA", "BBB", "CCC")
_SECTORS = {"AAA": "Energy", "BBB": "Energy", "GONE": "Utilities"}
_MARKS = ("empirical", "ledoit_wolf", True)
_ENERGY = Subject("Energy", is_sector=True)


def _view(
    kind: ViewKind = ViewKind.RETURN,
    name: str | Subject = "AAA",
    value: float = 0.08,
    *,
    relation: Relation = Relation.IS,
    other: str | None = None,
    times_current: bool = False,
) -> View:
    subject = Subject(name) if isinstance(name, str) else name
    against = None if other is None else Subject(other)
    return View(kind, subject, relation, value, against, times_current)


def _result(views: tuple[View, ...], **overrides) -> ViewResult:
    figures = {name: YearFigures(0.12, 0.24) for name in _NAMES}
    after = {name: YearFigures(0.08, 0.25) for name in _NAMES}
    fields = {
        "before": figures,
        "after": after,
        "viewed": tuple((0.12, 0.08) for _ in views),
        "portfolio_before": None,
        "portfolio_after": None,
        "effective_days": 640.2,
        "unmet": (),
        "inactive": (),
        "refusal": None,
    }
    return ViewResult(**{**fields, **overrides})


def _analysis(
    views: tuple[View, ...] = (),
    *,
    method: ViewMethod = ViewMethod.ENTROPY_POOLING,
    start: ViewStart = ViewStart.CANDIDATES,
    days: int = 710,
    dropped: tuple[str, ...] = (),
    **result,
) -> ViewsAnalysis:
    period = Period(dt.date(2023, 1, 2), dt.date(2025, 12, 31), days, (), dropped)
    return ViewsAnalysis(
        period,
        views,
        method,
        start,
        _result(views, **result),
        names=_NAMES,
        flat=("FLAT",),
    )


def _text(lines) -> str:
    return "\n".join(lines)


def _view_text(views: tuple[View, ...], analysis: ViewsAnalysis | None) -> str:
    lines = view_lines(views, analysis, {}, cursor=0, width=100, saved=True)
    return _text(line.text for line in lines)


# --- what the form offers -------------------------------------------------------


def test_the_form_offers_sectors_for_returns_only() -> None:
    names = form_names(_NAMES, _SECTORS)

    offered = subject_options(ViewKind.RETURN, names)
    against = other_options(ViewKind.RETURN, Subject("CCC"), names)

    assert ("Energy (sector, 2 names)", _ENERGY) in offered
    assert ("AAA", Subject("AAA")) in offered
    assert _ENERGY in [value for _, value in against]
    for kind in ViewKind:
        if kind is ViewKind.RETURN:
            continue
        subjects = [value for _, value in subject_options(kind, names)]
        others = [value for _, value in other_options(kind, Subject("AAA"), names)]
        assert not any(value.is_sector for value in subjects)
        assert not any(value.is_sector for value in others if value is not None)


def test_a_sector_without_an_analysed_name_is_not_offered() -> None:
    names = form_names(_NAMES, _SECTORS)

    assert names == FormNames(_NAMES, {"Energy": 2})
    labels = [label for label, _ in subject_options(ViewKind.RETURN, names)]
    assert not any("Utilities" in label for label in labels)


def test_one_name_of_a_sector_is_said_in_the_singular() -> None:
    names = form_names(("AAA",), _SECTORS)

    offered = subject_options(ViewKind.RETURN, names)

    assert "Energy (sector, 1 name)" in [label for label, _ in offered]


def test_only_returns_and_correlations_take_a_second_side() -> None:
    names = form_names(_NAMES, _SECTORS)

    returns = other_options(ViewKind.RETURN, Subject("AAA"), names)
    pairs = other_options(ViewKind.CORRELATION, Subject("AAA"), names)

    # Neither offers the subject against itself; a return may be compared with nothing.
    assert returns[0][1] is None
    assert Subject("AAA") not in [value for _, value in returns]
    assert [value for _, value in pairs] == [None, Subject("BBB"), Subject("CCC")]
    for kind in (
        ViewKind.VOLATILITY,
        ViewKind.SKEW,
        ViewKind.KURTOSIS,
        ViewKind.VALUE_AT_RISK,
        ViewKind.SHORTFALL,
    ):
        assert other_options(kind, Subject("AAA"), names) == []


def test_the_shortfall_takes_no_bound() -> None:
    for kind in ViewKind:
        offered = [value for _, value in relation_options(kind)]
        expected = (
            [Relation.IS]
            if kind is ViewKind.SHORTFALL
            else [Relation.IS, Relation.AT_LEAST, Relation.AT_MOST]
        )
        assert offered == expected


def test_a_comparison_takes_no_multiple() -> None:
    assert not multiple_allowed(ViewKind.RETURN, Subject("BBB"))
    assert multiple_allowed(ViewKind.RETURN, None)
    assert multiple_allowed(ViewKind.CORRELATION, Subject("BBB"))
    with pytest.raises(FormError, match="multiple"):
        typed_view(
            ViewKind.RETURN,
            Subject("AAA"),
            Relation.IS,
            "2",
            other=Subject("BBB"),
            times_current=True,
        )


@pytest.mark.parametrize(
    ("kind", "typed", "value"),
    [
        (ViewKind.RETURN, "8", 0.08),
        (ViewKind.RETURN, " -3.5 % ", -0.035),
        (ViewKind.VOLATILITY, "30%", 0.30),
        (ViewKind.VALUE_AT_RISK, "3", 0.03),
        (ViewKind.SHORTFALL, "4.5", 0.045),
        (ViewKind.SKEW, "-0.2", -0.2),
        (ViewKind.KURTOSIS, "5", 5.0),
    ],
)
def test_figures_are_kept_in_engine_units(kind, typed, value) -> None:
    view = typed_view(kind, Subject("AAA"), Relation.IS, typed)

    assert view.value == pytest.approx(value)
    assert not view.times_current


def test_a_multiple_is_kept_as_typed() -> None:
    view = typed_view(
        ViewKind.VOLATILITY, Subject("AAA"), Relation.AT_MOST, "2", times_current=True
    )

    assert view == _view(
        ViewKind.VOLATILITY, value=2.0, relation=Relation.AT_MOST, times_current=True
    )


def test_a_correlation_needs_a_second_name() -> None:
    with pytest.raises(FormError, match="second name"):
        typed_view(ViewKind.CORRELATION, Subject("AAA"), Relation.IS, "0.5")

    view = typed_view(
        ViewKind.CORRELATION, Subject("AAA"), Relation.IS, "0.5", other=Subject("BBB")
    )

    assert view == _view(ViewKind.CORRELATION, value=0.5, other="BBB")


@pytest.mark.parametrize(
    ("kind", "typed"),
    [
        (ViewKind.RETURN, ""),
        (ViewKind.RETURN, "eight"),
        (ViewKind.RETURN, "nan"),
        (ViewKind.RETURN, "inf"),
        (ViewKind.RETURN, "8,5"),
        (ViewKind.SKEW, "8%"),
        (ViewKind.CORRELATION, "1.5"),
        (ViewKind.VOLATILITY, "-3"),
        (ViewKind.VALUE_AT_RISK, "-1"),
        (ViewKind.SHORTFALL, "-1"),
    ],
)
def test_typed_text_that_is_no_figure_is_refused(kind, typed) -> None:
    with pytest.raises(FormError):
        typed_view(kind, Subject("AAA"), Relation.IS, typed, other=Subject("BBB"))


def test_the_units_follow_the_kind() -> None:
    assert unit_words(ViewKind.RETURN, False) == "% a year"
    assert unit_words(ViewKind.VOLATILITY, False) == "% a year"
    assert unit_words(ViewKind.VALUE_AT_RISK, False) == "% loss"
    assert unit_words(ViewKind.CORRELATION, False) == "-1 to 1"
    assert unit_words(ViewKind.KURTOSIS, False) == "number"
    assert unit_words(ViewKind.VOLATILITY, True) == f"{TIMES} before"


# --- the views as sentences -----------------------------------------------------


@pytest.mark.parametrize(
    ("view", "sentence"),
    [
        (_view(), "AAA return is 8% a year"),
        (_view(relation=Relation.AT_LEAST), "AAA return is at least 8% a year"),
        (_view(other="BBB", value=0.02), "AAA beats BBB by 2% a year"),
        (
            _view(name=_ENERGY, other="CCC", value=0.035, relation=Relation.AT_MOST),
            "Energy (sector) beats CCC by at most 3.5% a year",
        ),
        (_view(ViewKind.VOLATILITY, value=0.3), "AAA volatility is 30% a year"),
        (
            _view(ViewKind.CORRELATION, value=0.5, other="BBB"),
            "AAA and BBB correlation is 0.5",
        ),
        (_view(ViewKind.SKEW, value=-0.2), "AAA skew of daily returns is -0.2"),
        (_view(ViewKind.KURTOSIS, value=5.0), "AAA kurtosis of daily returns is 5"),
        (
            _view(ViewKind.VALUE_AT_RISK, value=0.03),
            "AAA value at risk (1 day, 95%) is a loss of 3%",
        ),
        (
            _view(ViewKind.SHORTFALL, value=0.045),
            "AAA expected shortfall (1 day, 95%) is a loss of 4.5%",
        ),
        (
            _view(ViewKind.VOLATILITY, value=2.0, times_current=True),
            f"AAA volatility is 2 {TIMES} before",
        ),
    ],
)
def test_views_read_as_sentences(view, sentence) -> None:
    assert view_sentence(view) == sentence


@pytest.mark.parametrize("kind", [ViewKind.VALUE_AT_RISK, ViewKind.SHORTFALL])
def test_the_tail_level_on_screen_is_the_one_computed_with(kind: ViewKind) -> None:
    level = f"{TAIL_CONFIDENCE:.0%}"
    hint = kind_hint(kind, sector=False)

    assert f"(1 day, {level})" in view_sentence(_view(kind, value=0.03))
    assert f"One day, {level}:" in hint
    assert f"1 day in {round(1 / (1 - TAIL_CONFIDENCE))}" in hint


def test_names_are_cleaned_and_never_markup() -> None:
    view = _view(name="[red]Z\x1b[2J")

    sentence = view_sentence(view)

    assert "\x1b" not in sentence
    assert sentence.startswith("[red]Z")


# --- the list of views ----------------------------------------------------------


def test_each_view_shows_its_figure_before_and_after() -> None:
    views = (_view(), _view(ViewKind.CORRELATION, value=0.5, other="BBB"))
    analysis = _analysis(views, viewed=((0.12, 0.08), (0.82, 0.5)))

    text = _view_text(views, analysis)

    assert "1  AAA return is 8% a year · before 12.0%, after 8.0%" in text
    assert "2  AAA and BBB correlation is 0.5 · before 0.82, after 0.50" in text


def test_the_cursor_marks_one_view_and_a_line_knows_its_view() -> None:
    views = (_view(), _view(name="BBB"))

    lines = view_lines(views, None, {}, cursor=1, width=100, saved=True)

    assert [line.view for line in lines] == [None, 0, 1]
    assert [line.text.startswith("▸") for line in lines] == [False, False, True]


def test_a_narrow_list_wraps_a_view_under_its_number() -> None:
    views = (_view(name=_ENERGY, other="CCC", value=0.02),)

    lines = view_lines(views, _analysis(views), {}, cursor=0, width=40, saved=True)

    of_view = [line for line in lines if line.view == 0]
    assert len(of_view) > 1
    assert all(len(line.text) <= 40 for line in of_view)


def test_the_list_says_whether_the_views_are_saved() -> None:
    empty = view_lines((), None, {}, cursor=0, width=100, saved=False)
    held = view_lines((_view(),), None, {}, cursor=0, width=100, saved=False)
    kept = view_lines((_view(),), None, {}, cursor=0, width=100, saved=True)

    assert "press c" in empty[0].text
    assert "not saved" in empty[0].text
    assert held[0].text == SAVED_HEADINGS[False]
    assert kept[0].text == SAVED_HEADINGS[True]
    assert "not saved" in SAVED_HEADINGS[False]


@pytest.mark.parametrize(
    ("view", "why"),
    [
        (_view(name="ZZZ"), "ZZZ is not in the source"),
        (_view(name="GONE"), "GONE is left out"),
        (_view(name="FLAT"), "FLAT never moves"),
        (_view(name="NOPE"), "NOPE has no usable prices"),
        (
            _view(name=Subject("Utilities", is_sector=True)),
            "no analysed name is in Utilities",
        ),
        (
            _view(ViewKind.CORRELATION, other="AAA"),
            "these names cannot carry it",
        ),
    ],
)
def test_inactive_views_say_why(view, why) -> None:
    analysis = _analysis((view,), inactive=(0,), dropped=("GONE",))

    reason = inactive_reason(view, analysis, {"NOPE"}, _SECTORS)

    assert reason == why


def test_an_inactive_view_is_greyed_with_its_reason() -> None:
    views = (_view(name="ZZZ"),)
    analysis = _analysis(views, inactive=(0,), viewed=((None, None),))

    lines = view_lines(views, analysis, _SECTORS, cursor=0, width=100, saved=True)

    held = [line for line in lines if line.view == 0]
    assert "not applied: ZZZ is not in the source" in held[0].text
    assert all(line.dim for line in held)


# --- refusals -------------------------------------------------------------------


def _refused(views, refusal, *, unmet=(), method=ViewMethod.ENTROPY_POOLING):
    return _analysis(
        views,
        method=method,
        refusal=refusal,
        unmet=unmet,
        after=None,
        effective_days=None,
        viewed=tuple((0.12, None) for _ in views),
    )


def test_unmet_views_are_named_in_one_sentence() -> None:
    views = (_view(), _view(value=0.2), _view(name="BBB"))

    two = refusal_sentence(_refused(views, ViewRefusal.CANNOT_HOLD, unmet=(0, 1)))
    one = refusal_sentence(_refused(views, ViewRefusal.BEYOND_HISTORY, unmet=(2,)))

    assert two == "Views 1 and 2 cannot hold together with this history."
    assert one == (
        "View 3 goes beyond anything in the history, so no weighting of these days "
        "can meet it."
    )


def test_black_litterman_names_the_views_it_cannot_take() -> None:
    views = (_view(), _view(ViewKind.VOLATILITY, value=0.3))
    analysis = _refused(
        views,
        ViewRefusal.NEEDS_ENTROPY_POOLING,
        method=ViewMethod.BLACK_LITTERMAN,
    )

    sentence = refusal_sentence(analysis)

    assert sentence == (
        'Black-Litterman takes only return views that say "is", not view 2: '
        "press m for entropy pooling."
    )


def test_a_failure_is_one_plain_sentence() -> None:
    with_views = _refused((_view(),), ViewRefusal.FAILED)
    without = _refused((), ViewRefusal.FAILED)

    assert refusal_sentence(with_views) == (
        "The views could not be applied to these days and names."
    )
    assert refusal_sentence(without) == (
        "These figures could not be worked out from these days and names."
    )


def test_an_unmet_view_is_marked_in_the_list() -> None:
    views = (_view(), _view(value=0.2))

    text = _view_text(views, _refused(views, ViewRefusal.CANNOT_HOLD, unmet=(1,)))

    first, second = [line for line in text.splitlines() if "AAA return" in line]
    assert "cannot hold" not in first
    assert "cannot hold" in second
    assert "after" not in text


def test_a_book_without_figures_says_why() -> None:
    priced = SimpleNamespace(prices=SimpleNamespace(columns=_NAMES))
    period = Period(None, None, 5, (), ())
    short = ViewsAnalysis(period, (), ViewMethod.ENTROPY_POOLING, ViewStart.CANDIDATES)

    assert missing_sentence(priced, short) == ("fewer than 20 shared days: no figures")
    assert missing_sentence(priced, _analysis()) == ""


# --- the table and the footnotes ------------------------------------------------


def test_the_table_has_each_name_before_and_after_and_the_portfolio() -> None:
    views = (_view(),)
    analysis = _analysis(
        views,
        portfolio_before=YearFigures(0.1, 0.11),
        portfolio_after=YearFigures(0.09, 0.12),
    )

    lines = figure_lines(analysis, width=78)

    assert lines[0] == "Days that still count: 640 of 710"
    assert lines[2].split() == ["A", "year", "Return", "after", "Volatility", "after"]
    assert lines[3].split() == ["AAA", "12.0%", "8.0%", "24.0%", "25.0%"]
    assert lines[-1].split() == ["Portfolio", "10.0%", "9.0%", "11.0%", "12.0%"]


@pytest.mark.parametrize(
    "analysis",
    [
        _analysis(),
        _refused((_view(),), ViewRefusal.CANNOT_HOLD, unmet=(0,)),
        _analysis((_view(name="ZZZ"),), inactive=(0,)),
    ],
    ids=["no view", "refused", "nothing applied"],
)
def test_without_views_applied_there_is_no_after(analysis) -> None:
    lines = figure_lines(analysis, width=78)

    assert lines[0].split() == ["A", "year", "Return", "Volatility"]
    assert "after" not in _text(lines)
    assert "Days that still count" not in _text(lines)


def test_black_litterman_has_no_days_line() -> None:
    analysis = _analysis(
        (_view(),), method=ViewMethod.BLACK_LITTERMAN, effective_days=None
    )

    assert "Days that still count" not in _text(figure_lines(analysis, width=78))


def test_the_footnotes_say_how_the_methods_differ() -> None:
    blending = _analysis(method=ViewMethod.BLACK_LITTERMAN)

    pooled = _text(footnotes(_analysis(), _MARKS, listed=False))
    blended = _text(footnotes(blending, _MARKS, listed=False))

    for text in (pooled, blended):
        assert "re-weights the days" in text
        assert "part of the way" in text
    assert "plain history" in pooled
    assert "its own uncertainty" not in pooled
    assert "its own uncertainty" in blended
    assert "sample return and Ledoit-Wolf risk, the default" in blended


def test_the_equilibrium_start_says_its_weights() -> None:
    analysis = _analysis(method=ViewMethod.BLACK_LITTERMAN, start=ViewStart.EQUILIBRIUM)

    listed = _text(footnotes(analysis, _MARKS, listed=True))
    held = _text(footnotes(analysis, _MARKS, listed=False))

    assert "equilibrium return and Ledoit-Wolf risk" in listed
    assert "equal weights: a list has none" in listed
    assert "from the source's weights" in held


def test_a_run_s_own_estimates_are_said_to_be_its_own() -> None:
    analysis = _analysis(method=ViewMethod.BLACK_LITTERMAN)

    text = _text(footnotes(analysis, ("empirical", "empirical", False), listed=False))

    assert "sample return and sample risk, as this run's candidates" in text


def test_skew_and_kurtosis_are_said_to_be_of_daily_returns() -> None:
    without = _text(footnotes(_analysis((_view(),)), _MARKS, listed=False))
    views = (_view(ViewKind.KURTOSIS, value=5.0),)
    with_one = _text(footnotes(_analysis(views), _MARKS, listed=False))

    assert "daily returns" not in without
    assert "Skew and kurtosis are of daily returns" in with_one
    assert "kurtosis 3" in with_one


def test_a_sector_view_says_what_a_sector_means_and_flat_names_are_named() -> None:
    views = (_view(name=_ENERGY),)

    text = _text(footnotes(_analysis(views), _MARKS, listed=False))

    assert "plain average" in text
    assert "No movement: FLAT" in text


def test_the_working_sentence_says_what_is_being_done() -> None:
    assert working_sentence(12, 0, ViewMethod.ENTROPY_POOLING) == (
        "working out the figures of 12 names…"
    )
    assert working_sentence(1, 1, ViewMethod.BLACK_LITTERMAN) == (
        "applying 1 view to 1 name by Black-Litterman…"
    )
    assert working_sentence(12, 2, ViewMethod.ENTROPY_POOLING) == (
        "applying 2 views to 12 names by entropy pooling; this can take 20 seconds…"
    )
