"""Tests for ``observe.nav_series``.

The read feeds the NAV and drawdown chart of the Performance view: the stored NAV
points of a portfolio with the benchmark level of each, in the mandate's base currency.
It reads the same ``nav_history`` rows as ``performance_summary``, so the two must agree
on every input.
"""

from __future__ import annotations

import uuid
from datetime import date, timedelta
from decimal import Decimal

import pytest

from fund import observe
from fund.audit.mandate_repository import MandateRepository
from fund.audit.nav_history_repository import NavHistoryRepository
from fund.performance import NavPoint, portfolio_metrics
from fund.schemas.mandate import PortfolioMandate, RunTriggers

# A letter-bearing id: an all-digit hex id is stored as REAL by the SQLite test engine.
_PID = uuid.UUID("cccc1111-2222-3333-4444-555566667777")
_START = date(2026, 10, 1)


def _mandate(db_session, *, base_currency: str = "EUR", benchmark: str = "SPY"):
    MandateRepository(db_session).upsert(
        PortfolioMandate(
            portfolio_id=str(_PID),
            capital=Decimal("100000"),
            base_currency=base_currency,
            benchmark=benchmark,
            drift_l1_threshold=0.1,
            triggers=RunTriggers(cron=True, drift=False),
        )
    )


def _seed(db_session, navs, benchmarks, *, tickers=None):
    """Upsert one NAV mark per entry of ``navs`` on consecutive days from ``_START``."""
    rows = []
    for i, nav in enumerate(navs):
        level = benchmarks[i]
        rows.append(
            {
                "portfolio_id": _PID,
                "date": _START + timedelta(days=i),
                "nav": Decimal(str(nav)),
                "benchmark": None if level is None else Decimal(str(level)),
                "benchmark_ticker": None if tickers is None else tickers[i],
            }
        )
    NavHistoryRepository(db_session).upsert_navs(rows)
    db_session.flush()


def test_nav_series_matches_performance_summary_inputs(db_session):
    """The series holds exactly the points ``performance_summary`` measures."""
    navs = [100.0, 102.0, 101.0, 103.0, 106.0]
    levels = [450.0, 452.0, 451.0, 455.0, 458.0]
    _mandate(db_session, base_currency="USD")
    _seed(db_session, navs, levels)

    series = observe.nav_series(db_session, _PID)

    assert series.dates == tuple(_START + timedelta(days=i) for i in range(5))
    assert series.nav == tuple(navs)
    assert series.benchmark == tuple(levels)
    assert series.base_currency == "USD"
    assert series.asof == _START + timedelta(days=4)
    points = [
        NavPoint(date=d, nav=n, benchmark=b)
        for d, n, b in zip(series.dates, series.nav, series.benchmark, strict=True)
    ]
    assert portfolio_metrics(_PID, points) == observe.performance_summary(
        db_session, _PID
    )


def test_nav_series_honours_the_asof_bound(db_session):
    _seed(db_session, [100.0, 101.0, 102.0, 103.0], [None] * 4)
    cutoff = _START + timedelta(days=1)

    series = observe.nav_series(db_session, _PID, asof=cutoff)

    assert series.nav == (100.0, 101.0)
    assert series.asof == cutoff


def test_nav_series_for_an_unmarked_portfolio_is_empty(db_session):
    series = observe.nav_series(db_session, _PID)

    assert series.dates == ()
    assert series.nav == ()
    assert series.benchmark == ()
    assert series.asof is None
    assert series.base_currency == "EUR"


def test_nav_series_reads_the_base_currency_of_an_unmarked_portfolios_mandate(
    db_session,
):
    _mandate(db_session, base_currency="GBP")

    assert observe.nav_series(db_session, _PID).base_currency == "GBP"


def test_nav_series_drops_the_levels_of_a_previous_benchmark(db_session):
    """Rows tagged with another benchmark carry no level, as in the summary."""
    _mandate(db_session, benchmark="ACWI")
    _seed(
        db_session,
        [100.0, 101.0, 102.0, 103.0],
        [450.0, 452.0, 100.0, 101.0],
        tickers=["SPY", "SPY", "ACWI", "ACWI"],
    )

    series = observe.nav_series(db_session, _PID)

    assert series.benchmark == (None, None, 100.0, 101.0)


def test_benchmark_gap_is_forward_filled_as_in_the_macro_attribution(db_session):
    """An interior hole takes the last level before it, the way the attribution does.

    ``performance_summary`` leaves a gap as ``None`` and trims to the sub-series that
    has a level; the chart needs a continuous line, so it bridges the hole with the
    attribution's own fill. Leading and trailing runs stay ``None``: a trailing run
    means the benchmark was removed, and a carried level would invent a flat line.
    """
    _seed(
        db_session,
        [100.0, 101.0, 102.0, 103.0, 104.0, 105.0, 106.0],
        [None, 450.0, None, None, 456.0, None, None],
    )

    series = observe.nav_series(db_session, _PID)

    assert series.benchmark == (None, 450.0, 450.0, 450.0, 456.0, None, None)
    assert series.nav == pytest.approx(
        (100.0, 101.0, 102.0, 103.0, 104.0, 105.0, 106.0)
    )
