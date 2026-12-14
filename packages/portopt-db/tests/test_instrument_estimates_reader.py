"""Tests for the estimate and surprise reads of ``FundamentalsReadRepository``.

They back the ANR screen: the five forward-estimate tables are read newest-fetch-only
and put into the period order the screen shows, and the earnings history and the
earnings calendar are cut to a bounded window around a fixed "today". The repository
runs on the in-memory SQLite database of the unit suite; the read-only transaction is
pinned in ``test_instrument_fundamentals_reader.py``.
"""

from __future__ import annotations

import datetime as dt
import uuid
from decimal import Decimal

import pytest
from _fixtures import seed_universe
from sqlalchemy.orm import Session

from portopt_db.instrument_views import (
    EARNINGS_DATES_PER_SIDE,
    EARNINGS_HISTORY_QUARTERS,
    EarningsDateRow,
    EpsRevisionRow,
    EpsTrendRow,
    EstimatesView,
    ForwardRow,
    GrowthRow,
    SurpriseRow,
    SurprisesView,
)
from portopt_db.models.market_data.yfinance_data import (
    EarningsDate,
    EarningsEstimate,
    EarningsHistory,
    EpsRevisions,
    EpsTrend,
    GrowthEstimate,
    RevenueEstimate,
)
from portopt_db.models.universe.universe import Instrument
from portopt_db.repositories.instrument_views.fundamentals_reader import (
    FundamentalsReadRepository,
)

_TODAY = dt.date(2026, 12, 14)
_FORWARD_PERIODS = ("0q", "+1q", "0y", "+1y")
_GROWTH_PERIODS = (*_FORWARD_PERIODS, "+5y", "-5y", "LTG")
_TABLE_NAMES = ("earnings", "revenue", "growth", "eps_trend", "revisions")


def _stamp(day: int, hour: int = 7) -> dt.datetime:
    return dt.datetime(2026, 12, day, hour, 0)


def _instrument(session: Session, ticker: str = "AAPL") -> Instrument:
    return seed_universe(session, ticker=ticker).instrument


def _repository(session: Session) -> FundamentalsReadRepository:
    return FundamentalsReadRepository(session, today=lambda: _TODAY)


def _estimates(session: Session, instrument: Instrument) -> EstimatesView:
    return _repository(session).estimates(instrument.id)


def _surprises(session: Session, instrument: Instrument) -> SurprisesView:
    return _repository(session).surprises(instrument.id)


def _earnings_row(
    instrument: Instrument,
    period: str,
    *,
    average: float | None = 2.5,
    updated_at: dt.datetime = _stamp(1),
) -> EarningsEstimate:
    return EarningsEstimate(
        instrument_id=instrument.id,
        period=period,
        num_analysts=20,
        avg=average,
        low=2.0,
        high=3.0,
        year_ago_eps=2.0,
        growth=0.25,
        currency="USD",
        updated_at=updated_at,
    )


def _revenue_row(
    instrument: Instrument, period: str, *, updated_at: dt.datetime = _stamp(1)
) -> RevenueEstimate:
    return RevenueEstimate(
        instrument_id=instrument.id,
        period=period,
        num_analysts=18,
        avg=1_500_000_000.0,
        low=1_400_000_000.0,
        high=1_600_000_000.0,
        year_ago_revenue=1_200_000_000.0,
        growth=0.25,
        currency="USD",
        updated_at=updated_at,
    )


def _growth_row(
    instrument: Instrument, period: str, *, updated_at: dt.datetime = _stamp(1)
) -> GrowthEstimate:
    return GrowthEstimate(
        instrument_id=instrument.id,
        period=period,
        stock_trend=0.12,
        index_trend=0.08,
        updated_at=updated_at,
    )


def _trend_row(
    instrument: Instrument, period: str, *, updated_at: dt.datetime = _stamp(1)
) -> EpsTrend:
    return EpsTrend(
        instrument_id=instrument.id,
        period=period,
        current_estimate=2.5,
        days_ago_7=2.4,
        days_ago_30=2.3,
        days_ago_60=2.2,
        days_ago_90=2.1,
        currency="USD",
        updated_at=updated_at,
    )


def _revision_row(
    instrument: Instrument, period: str, *, updated_at: dt.datetime = _stamp(1)
) -> EpsRevisions:
    return EpsRevisions(
        instrument_id=instrument.id,
        period=period,
        up_last_7days=3,
        up_last_30days=5,
        down_last_7days=1,
        down_last_30days=2,
        currency="USD",
        updated_at=updated_at,
    )


def _history_row(
    instrument: Instrument,
    period_date: dt.date,
    *,
    updated_at: dt.datetime = _stamp(1),
) -> EarningsHistory:
    return EarningsHistory(
        instrument_id=instrument.id,
        period_date=period_date,
        eps_estimate=1.5,
        eps_actual=1.6,
        eps_difference=0.1,
        surprise_percent=6.67,
        updated_at=updated_at,
    )


def _date_row(
    instrument: Instrument,
    earnings_date: dt.date,
    *,
    reported: bool = True,
    updated_at: dt.datetime = _stamp(1),
) -> EarningsDate:
    return EarningsDate(
        instrument_id=instrument.id,
        earnings_date=earnings_date,
        eps_estimate=1.5,
        eps_actual=1.6 if reported else None,
        surprise_percent=6.67 if reported else None,
        updated_at=updated_at,
    )


def _quarter_ends(count: int) -> list[dt.date]:
    return [dt.date(2020, 3, 31) + dt.timedelta(days=91 * n) for n in range(count)]


def _seed_all_five(session: Session, instrument: Instrument) -> None:
    session.add_all(
        [
            *(_earnings_row(instrument, period) for period in _FORWARD_PERIODS),
            *(_revenue_row(instrument, period) for period in _FORWARD_PERIODS),
            *(_growth_row(instrument, period) for period in _GROWTH_PERIODS),
            *(_trend_row(instrument, period) for period in _FORWARD_PERIODS),
            *(_revision_row(instrument, period) for period in _FORWARD_PERIODS),
        ]
    )
    session.flush()


def test_the_periods_of_every_table_come_back_in_screen_order(
    db_session: Session,
) -> None:
    instrument = _instrument(db_session)
    scrambled = ("+1y", "0q", "+1q", "0y")
    db_session.add_all(
        [
            *(_earnings_row(instrument, period) for period in scrambled),
            *(_revenue_row(instrument, period) for period in scrambled),
            *(_trend_row(instrument, period) for period in scrambled),
            *(_revision_row(instrument, period) for period in scrambled),
            *(
                _growth_row(instrument, period)
                for period in ("LTG", "-5y", "+1y", "+5y", "0q", "0y", "+1q")
            ),
        ]
    )
    db_session.flush()

    view = _estimates(db_session, instrument)

    assert [row.period for row in view.earnings] == list(_FORWARD_PERIODS)
    assert [row.period for row in view.revenue] == list(_FORWARD_PERIODS)
    assert [row.period for row in view.eps_trend] == list(_FORWARD_PERIODS)
    assert [row.period for row in view.revisions] == list(_FORWARD_PERIODS)
    assert [row.period for row in view.growth] == list(_GROWTH_PERIODS)


def test_a_label_the_screen_does_not_know_follows_the_known_ones(
    db_session: Session,
) -> None:
    instrument = _instrument(db_session)
    db_session.add_all(
        _growth_row(instrument, period) for period in ("+10y", "LTG", "0q", "+7y")
    )
    db_session.flush()

    view = _estimates(db_session, instrument)

    assert [row.period for row in view.growth] == ["0q", "LTG", "+10y", "+7y"]


def test_an_instrument_with_none_of_the_five_tables_gets_an_empty_view(
    db_session: Session,
) -> None:
    instrument = _instrument(db_session)

    assert _estimates(db_session, instrument) == EstimatesView(
        earnings=(),
        revenue=(),
        growth=(),
        eps_trend=(),
        revisions=(),
        updated_at=None,
    )


def test_a_table_with_rows_does_not_fill_in_the_ones_without(
    db_session: Session,
) -> None:
    instrument = _instrument(db_session)
    db_session.add(_growth_row(instrument, "0y", updated_at=_stamp(5)))
    db_session.flush()

    view = _estimates(db_session, instrument)

    assert view.growth == (GrowthRow("0y", Decimal("0.12"), Decimal("0.08")),)
    assert (view.earnings, view.revenue, view.eps_trend, view.revisions) == ((),) * 4
    assert view.updated_at == _stamp(5)


@pytest.mark.parametrize("newest_table", _TABLE_NAMES)
def test_updated_at_is_the_newest_of_the_five_tables(
    db_session: Session, newest_table: str
) -> None:
    instrument = _instrument(db_session)
    stamps = {name: _stamp(10 if name == newest_table else 2) for name in _TABLE_NAMES}
    db_session.add_all(
        [
            _earnings_row(instrument, "0q", updated_at=stamps["earnings"]),
            _revenue_row(instrument, "0q", updated_at=stamps["revenue"]),
            _growth_row(instrument, "0q", updated_at=stamps["growth"]),
            _trend_row(instrument, "0q", updated_at=stamps["eps_trend"]),
            _revision_row(instrument, "0q", updated_at=stamps["revisions"]),
        ]
    )
    db_session.flush()

    assert _estimates(db_session, instrument).updated_at == _stamp(10)


def test_updated_at_is_the_newest_row_of_a_table_too(db_session: Session) -> None:
    instrument = _instrument(db_session)
    db_session.add_all(
        [
            _earnings_row(instrument, "0q", updated_at=_stamp(3)),
            _earnings_row(instrument, "+1q", updated_at=_stamp(9, hour=15)),
            _earnings_row(instrument, "0y", updated_at=_stamp(9, hour=8)),
        ]
    )
    db_session.flush()

    assert _estimates(db_session, instrument).updated_at == _stamp(9, hour=15)


def test_each_estimate_row_carries_its_columns_in_the_documented_unit(
    db_session: Session,
) -> None:
    instrument = _instrument(db_session)
    _seed_all_five(db_session, instrument)

    view = _estimates(db_session, instrument)

    assert view.earnings[0] == ForwardRow(
        period="0q",
        num_analysts=20,
        average=Decimal("2.5"),
        low=Decimal("2"),
        high=Decimal("3"),
        year_ago=Decimal("2"),
        growth=Decimal("0.25"),
        currency="USD",
    )
    assert view.revenue[0] == ForwardRow(
        period="0q",
        num_analysts=18,
        average=Decimal("1500000000"),
        low=Decimal("1400000000"),
        high=Decimal("1600000000"),
        year_ago=Decimal("1200000000"),
        growth=Decimal("0.25"),
        currency="USD",
    )
    assert view.growth[5] == GrowthRow("-5y", Decimal("0.12"), Decimal("0.08"))
    assert view.eps_trend[0] == EpsTrendRow(
        period="0q",
        current=Decimal("2.5"),
        days_ago_7=Decimal("2.4"),
        days_ago_30=Decimal("2.3"),
        days_ago_60=Decimal("2.2"),
        days_ago_90=Decimal("2.1"),
        currency="USD",
    )
    assert view.revisions[0] == EpsRevisionRow(
        period="0q", up_7=3, up_30=5, down_7=1, down_30=2
    )


def test_a_stored_null_stays_none_in_every_table(db_session: Session) -> None:
    instrument = _instrument(db_session)
    db_session.add_all(
        [
            EarningsEstimate(instrument_id=instrument.id, period="0q"),
            RevenueEstimate(instrument_id=instrument.id, period="0q"),
            GrowthEstimate(instrument_id=instrument.id, period="LTG"),
            EpsTrend(instrument_id=instrument.id, period="0q"),
            EpsRevisions(instrument_id=instrument.id, period="0q"),
        ]
    )
    db_session.flush()

    view = _estimates(db_session, instrument)

    empty_forward = ForwardRow("0q", None, None, None, None, None, None, None)
    assert view.earnings == (empty_forward,)
    assert view.revenue == (empty_forward,)
    assert view.growth == (GrowthRow("LTG", None, None),)
    assert view.eps_trend == (EpsTrendRow("0q", None, None, None, None, None, None),)
    assert view.revisions == (EpsRevisionRow("0q", None, None, None, None),)


def test_a_stored_zero_is_a_value_not_a_missing_number(db_session: Session) -> None:
    instrument = _instrument(db_session)
    db_session.add(_earnings_row(instrument, "0q", average=0.0))
    db_session.flush()

    assert _estimates(db_session, instrument).earnings[0].average == Decimal("0")


def test_another_instruments_estimates_never_appear(db_session: Session) -> None:
    mine = _instrument(db_session)
    other = _instrument(db_session, "MSFT")
    db_session.add_all(
        [
            _earnings_row(mine, "0q", updated_at=_stamp(2)),
            _earnings_row(other, "0q", average=9.0, updated_at=_stamp(11)),
            _earnings_row(other, "+1q", updated_at=_stamp(11)),
            _growth_row(other, "LTG", updated_at=_stamp(11)),
            _revision_row(other, "0y", updated_at=_stamp(11)),
        ]
    )
    db_session.flush()

    view = _estimates(db_session, mine)

    assert [(row.period, row.average) for row in view.earnings] == [
        ("0q", Decimal("2.5"))
    ]
    assert (view.revenue, view.growth, view.eps_trend, view.revisions) == ((),) * 4
    assert view.updated_at == _stamp(2)


def test_an_unknown_instrument_has_no_estimates_and_no_surprises(
    db_session: Session,
) -> None:
    repository = _repository(db_session)

    assert repository.estimates(uuid.uuid4()).updated_at is None
    assert repository.surprises(uuid.uuid4()) == SurprisesView((), (), None)


def test_the_surprise_history_is_capped_to_the_newest_twelve(
    db_session: Session,
) -> None:
    instrument = _instrument(db_session)
    quarters = _quarter_ends(15)
    db_session.add_all(_history_row(instrument, quarter) for quarter in quarters)
    db_session.flush()

    history = _surprises(db_session, instrument).history

    assert len(history) == EARNINGS_HISTORY_QUARTERS == 12
    assert [row.period_date for row in history] == sorted(quarters, reverse=True)[:12]


def test_a_history_row_carries_its_columns_in_the_documented_unit(
    db_session: Session,
) -> None:
    instrument = _instrument(db_session)
    db_session.add(_history_row(instrument, dt.date(2026, 9, 30)))
    db_session.flush()

    assert _surprises(db_session, instrument).history == (
        SurpriseRow(
            period_date=dt.date(2026, 9, 30),
            eps_estimate=Decimal("1.5"),
            eps_actual=Decimal("1.6"),
            eps_difference=Decimal("0.1"),
            surprise_percent=Decimal("6.67"),
        ),
    )


def test_the_earnings_dates_split_around_today_into_eight_and_eight(
    db_session: Session,
) -> None:
    instrument = _instrument(db_session)
    past = [_TODAY - dt.timedelta(days=90 * n) for n in range(1, 11)]
    upcoming = [_TODAY + dt.timedelta(days=90 * n) for n in range(1, 11)]
    db_session.add_all(
        [
            *(_date_row(instrument, day) for day in past),
            *(_date_row(instrument, day, reported=False) for day in upcoming),
        ]
    )
    db_session.flush()

    dates = _surprises(db_session, instrument).dates

    assert EARNINGS_DATES_PER_SIDE == 8
    # The eight nearest on each side of today survive, the whole list newest first.
    assert [row.earnings_date for row in dates] == sorted(
        [*past[:8], *upcoming[:8]], reverse=True
    )


def test_an_upcoming_date_has_no_actual_and_a_past_one_has(
    db_session: Session,
) -> None:
    instrument = _instrument(db_session)
    db_session.add_all(
        [
            _date_row(instrument, dt.date(2027, 2, 5), reported=False),
            _date_row(instrument, dt.date(2026, 10, 30)),
        ]
    )
    db_session.flush()

    assert _surprises(db_session, instrument).dates == (
        EarningsDateRow(dt.date(2027, 2, 5), Decimal("1.5"), None, None),
        EarningsDateRow(
            dt.date(2026, 10, 30), Decimal("1.5"), Decimal("1.6"), Decimal("6.67")
        ),
    )


def test_a_side_with_fewer_than_eight_dates_returns_what_exists(
    db_session: Session,
) -> None:
    instrument = _instrument(db_session)
    db_session.add_all(
        [
            _date_row(instrument, _TODAY + dt.timedelta(days=30), reported=False),
            *(_date_row(instrument, _TODAY - dt.timedelta(days=d)) for d in (10, 100)),
        ]
    )
    db_session.flush()

    dates = _surprises(db_session, instrument).dates

    assert [row.earnings_date for row in dates] == [
        _TODAY + dt.timedelta(days=30),
        _TODAY - dt.timedelta(days=10),
        _TODAY - dt.timedelta(days=100),
    ]


def test_an_event_dated_today_counts_as_upcoming(db_session: Session) -> None:
    instrument = _instrument(db_session)
    past = [_TODAY - dt.timedelta(days=90 * n) for n in range(1, 9)]
    db_session.add_all(
        [
            _date_row(instrument, _TODAY, reported=False),
            *(_date_row(instrument, day) for day in past),
        ]
    )
    db_session.flush()

    dates = _surprises(db_session, instrument).dates

    # All eight past rows still fit: today took the upcoming side, not a past slot.
    assert [row.earnings_date for row in dates] == [_TODAY, *past]


def test_a_stored_null_stays_none_in_the_surprises(db_session: Session) -> None:
    instrument = _instrument(db_session)
    db_session.add_all(
        [
            EarningsHistory(
                instrument_id=instrument.id, period_date=dt.date(2026, 9, 30)
            ),
            EarningsDate(
                instrument_id=instrument.id, earnings_date=dt.date(2026, 10, 30)
            ),
        ]
    )
    db_session.flush()

    view = _surprises(db_session, instrument)

    assert view.history == (SurpriseRow(dt.date(2026, 9, 30), None, None, None, None),)
    assert view.dates == (EarningsDateRow(dt.date(2026, 10, 30), None, None, None),)


def test_surprises_updated_at_is_the_newest_of_the_rows_read(
    db_session: Session,
) -> None:
    instrument = _instrument(db_session)
    db_session.add_all(
        [
            *(
                _history_row(instrument, quarter, updated_at=_stamp(2))
                for quarter in _quarter_ends(12)
            ),
            # Older than the twelve above, so it is not read and must not stamp the view.
            _history_row(instrument, dt.date(2010, 3, 31), updated_at=_stamp(12)),
            _date_row(instrument, dt.date(2026, 10, 30), updated_at=_stamp(8)),
        ]
    )
    db_session.flush()

    assert _surprises(db_session, instrument).updated_at == _stamp(8)


@pytest.mark.parametrize("newest_table", ["history", "dates"])
def test_surprises_updated_at_follows_either_table(
    db_session: Session, newest_table: str
) -> None:
    instrument = _instrument(db_session)
    db_session.add_all(
        [
            _history_row(
                instrument,
                dt.date(2026, 9, 30),
                updated_at=_stamp(9 if newest_table == "history" else 3),
            ),
            _date_row(
                instrument,
                dt.date(2026, 10, 30),
                updated_at=_stamp(9 if newest_table == "dates" else 3),
            ),
        ]
    )
    db_session.flush()

    assert _surprises(db_session, instrument).updated_at == _stamp(9)


def test_an_instrument_with_neither_surprise_table_gets_an_empty_view(
    db_session: Session,
) -> None:
    instrument = _instrument(db_session)

    assert _surprises(db_session, instrument) == SurprisesView((), (), None)


def test_another_instruments_surprises_never_appear(db_session: Session) -> None:
    mine = _instrument(db_session)
    other = _instrument(db_session, "MSFT")
    db_session.add_all(
        [
            _history_row(mine, dt.date(2026, 9, 30), updated_at=_stamp(2)),
            _history_row(other, dt.date(2026, 6, 30), updated_at=_stamp(11)),
            _date_row(other, dt.date(2026, 10, 30), updated_at=_stamp(11)),
            _date_row(other, dt.date(2027, 2, 5), reported=False),
        ]
    )
    db_session.flush()

    view = _surprises(db_session, mine)

    assert [row.period_date for row in view.history] == [dt.date(2026, 9, 30)]
    assert view.dates == ()
    assert view.updated_at == _stamp(2)


def test_the_default_clock_is_the_current_date(db_session: Session) -> None:
    instrument = _instrument(db_session)
    db_session.add(_date_row(instrument, dt.date.today(), reported=False))
    db_session.flush()

    view = FundamentalsReadRepository(db_session).surprises(instrument.id)

    assert [row.earnings_date for row in view.dates] == [dt.date.today()]
