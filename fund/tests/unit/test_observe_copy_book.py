"""``copy_book``: what RISK and PORT read of weights handed over by OPT or FRONT.

A copy carries the weights and the names and period they were fitted on, so the figures
are measured on the fitted history. Every test reads built SQLite data.
"""

from __future__ import annotations

import datetime as dt
import uuid
from collections.abc import Mapping

import pytest
from sqlalchemy.orm import Session
from test_observe_analysis import _closes, _listing, _mandate, _navs

from fund.analysis_left_out import LeftOutReason
from fund.analysis_types import (
    STORED_SOURCES,
    Analysis,
    AnalysisSource,
    BenchmarkNote,
    Book,
    OptCopy,
    Window,
)
from fund.observe_analysis import (
    COPY_OPTION,
    analysis_figures,
    analysis_sources,
    copy_book,
)

_PID = uuid.UUID("aaaaaaaa-0000-0000-0000-000000000001")
_TODAY = dt.date(2024, 3, 29)
_LONG_DAYS = 200
_YOUNG_DAYS = 60
_CLOSES_AFTER_THE_FIT = 10
_NAV = 5000.0


def _copy(
    weights: Mapping[str, float], *, start: dt.date, end: dt.date = _TODAY
) -> OptCopy:
    return OptCopy(weights, tuple(weights), start, end, "Min variance")


def _figures(book: Book, window: Window = Window.MAX) -> Analysis:
    return analysis_figures(book, window=window, dropped=frozenset())


@pytest.fixture
def listed(db_session: Session) -> dict[str, dict[dt.date, float]]:
    """A long and a young price history, and the closes of each."""
    closes = {"AAA": _closes(_LONG_DAYS), "NEWF": _closes(_YOUNG_DAYS)}
    for ticker, series in closes.items():
        _listing(db_session, ticker, series)
    return closes


def test_a_copy_keeps_the_fitted_period_when_a_young_name_got_no_weight(
    db_session, listed
) -> None:
    first = min(listed["NEWF"])
    copy = _copy({"AAA": 1.0, "NEWF": 0.0}, start=first)

    book = copy_book(db_session, copy, portfolio_id=None, today=_TODAY)
    analysis = _figures(book)

    assert book.source is AnalysisSource.OPT
    assert dict(book.weights) == {"AAA": 1.0}
    assert (analysis.period.start, analysis.period.end) == (first, _TODAY)
    assert analysis.period.days == _YOUNG_DAYS - 1
    assert [share.ticker for share in analysis.risk.shares] == ["AAA"]


def test_a_window_longer_than_the_fit_offers_no_name_to_leave_out(
    db_session, listed
) -> None:
    copy = _copy({"AAA": 0.5, "NEWF": 0.5}, start=min(listed["NEWF"]))

    book = copy_book(db_session, copy, portfolio_id=None, today=_TODAY)

    assert _figures(book, Window.ONE_YEAR).period.limiters == ()


def test_the_first_day_keeps_the_close_before_it_for_a_name_on_holiday(
    db_session,
) -> None:
    closes = _closes(_LONG_DAYS)
    first = sorted(closes)[-_YOUNG_DAYS]
    _listing(db_session, "AAA", closes)
    _listing(db_session, "BBB", {d: c for d, c in closes.items() if d != first})
    copy = _copy({"AAA": 0.5, "BBB": 0.5}, start=first)

    book = copy_book(db_session, copy, portfolio_id=None, today=_TODAY)
    analysis = _figures(book)

    assert analysis.period.start == first
    assert analysis.period.days == _YOUNG_DAYS - 1


def test_closes_newer_than_the_fit_are_not_measured(db_session, listed) -> None:
    end = sorted(listed["AAA"])[-_CLOSES_AFTER_THE_FIT - 1]
    copy = _copy({"AAA": 1.0}, start=min(listed["AAA"]), end=end)

    book = copy_book(db_session, copy, portfolio_id=None, today=_TODAY)

    assert book.asof == end
    assert _figures(book).period.end == end


def test_without_a_portfolio_it_is_in_eur_with_no_amounts(db_session, listed) -> None:
    copy = _copy({"AAA": 1.0}, start=min(listed["AAA"]))

    book = copy_book(db_session, copy, portfolio_id=None, today=_TODAY)

    assert (book.base_currency, book.value, book.run_asof) == ("EUR", None, None)
    assert (book.benchmark, book.benchmark_prices) == (None, None)
    assert book.benchmark_note is BenchmarkNote.NO_PORTFOLIO
    assert not book.weights_as_bought


def test_with_a_portfolio_its_currency_and_benchmark_apply(db_session) -> None:
    closes = _closes(_LONG_DAYS)
    for ticker in ("USA", "BMK"):
        _listing(db_session, ticker, closes, unit="USD")
    _mandate(db_session, _PID, benchmark="BMK", base_currency="USD")
    _navs(db_session, _PID, {_TODAY: _NAV})
    copy = _copy({"USA": 1.0}, start=min(closes))

    book = copy_book(db_session, copy, portfolio_id=_PID, today=_TODAY)

    assert (book.base_currency, book.benchmark) == ("USD", "BMK")
    assert book.benchmark_prices is not None and book.benchmark_note is None
    assert book.value is None


def test_a_name_without_prices_is_named_only_when_it_had_a_weight(
    db_session, listed
) -> None:
    weights = {"AAA": 0.5, "GONE": 0.5, "IDLE": 0.0}
    copy = _copy(weights, start=min(listed["AAA"]))

    book = copy_book(db_session, copy, portfolio_id=None, today=_TODAY)

    assert book.left_out == (("GONE", LeftOutReason.NO_PRICES),)


def test_every_source_has_a_label(db_session) -> None:
    offered = (*analysis_sources(db_session, _PID), COPY_OPTION)

    assert tuple(option.source for option in offered) == tuple(AnalysisSource)
    assert tuple(option.source for option in offered[:-1]) == STORED_SOURCES
    assert all(option.label for option in offered)
    assert (COPY_OPTION.label, COPY_OPTION.available) == ("From OPT", True)
