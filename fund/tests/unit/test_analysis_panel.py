"""``load_analysis_panel``: the close panel the analysis screens read.

It is stricter than ``load_price_frame``: staleness is judged against the newest
close among the requested listings rather than a decision date, and no listing is
ever left in its own currency.
"""

from __future__ import annotations

import datetime as dt

import pytest
from test_prices_tool import _seed_fx, _seed_instrument, _seed_prices

from fund.analysis_left_out import LeftOutReason
from fund.performance import FxCoverageError
from fund.tools.prices import load_analysis_panel

_TODAY = dt.date(2024, 3, 29)


def _days_before(days: int) -> dt.date:
    return _TODAY - dt.timedelta(days=days)


def _listing(
    db_session,
    ticker: str,
    *,
    ends: int,
    unit: str | None = "EUR",
    delisted_at: dt.date | None = None,
) -> None:
    """Seed three daily closes of 10, the last one ``ends`` days before today."""
    instrument = _seed_instrument(db_session, ticker, delisted_at=delisted_at)
    closes = {_days_before(ends + back): 10.0 for back in range(3)}
    _seed_prices(db_session, instrument, closes, price_unit=unit)


def test_old_data_is_kept_when_every_listing_is_equally_old(db_session) -> None:
    _listing(db_session, "AAA", ends=30)
    _listing(db_session, "BBB", ends=30)

    panel = load_analysis_panel(
        db_session, ["AAA", "BBB"], base_currency="EUR", today=_TODAY
    )

    assert panel.left_out == ()
    assert list(panel.frame.columns) == ["AAA", "BBB"]
    assert panel.asof == _days_before(30)


def test_a_listing_11_days_behind_the_others_is_stale(db_session) -> None:
    _listing(db_session, "AAA", ends=0)
    _listing(db_session, "TEN", ends=10)
    _listing(db_session, "ELEVEN", ends=11)

    panel = load_analysis_panel(
        db_session, ["AAA", "TEN", "ELEVEN"], base_currency="EUR", today=_TODAY
    )

    assert panel.left_out == (("ELEVEN", "stale"),)
    assert list(panel.frame.columns) == ["AAA", "TEN"]
    assert panel.asof == _TODAY


def test_every_reason_is_a_member_of_the_enum(db_session) -> None:
    _listing(db_session, "AAA", ends=0)
    _listing(db_session, "OLD", ends=11)
    _listing(db_session, "GONE", ends=0, delisted_at=_TODAY)
    _listing(db_session, "X.SW", ends=0, unit="CHF")

    panel = load_analysis_panel(
        db_session,
        ["OLD", "GONE", "UNKNOWN", "X.SW", "AAA"],
        base_currency="EUR",
        today=_TODAY,
    )

    reasons = [reason for _, reason in panel.left_out]
    assert reasons == ["stale", "delisted", "no_prices", "no_fx"]
    assert all(isinstance(reason, LeftOutReason) for reason in reasons)


def test_bars_after_today_are_ignored(db_session) -> None:
    _listing(db_session, "AAA", ends=2)
    ahead = _seed_instrument(db_session, "AHEAD")
    closes = {_days_before(2): 10.0, _days_before(-30): 11.0}
    _seed_prices(db_session, ahead, closes, price_unit="EUR")

    panel = load_analysis_panel(
        db_session, ["AAA", "AHEAD"], base_currency="EUR", today=_TODAY
    )

    assert panel.left_out == ()
    assert panel.asof == _days_before(2)


def test_unusable_listings_are_named_in_requested_order(db_session) -> None:
    _listing(db_session, "AAA", ends=0)
    _listing(db_session, "GONE", ends=0, delisted_at=_TODAY)
    _seed_instrument(db_session, "EMPTY")

    panel = load_analysis_panel(
        db_session,
        ["GONE", "UNKNOWN", "AAA", "EMPTY"],
        base_currency="EUR",
        today=_TODAY,
    )

    assert panel.left_out == (
        ("GONE", "delisted"),
        ("UNKNOWN", "no_prices"),
        ("EMPTY", "no_prices"),
    )
    assert list(panel.frame.columns) == ["AAA"]


def test_a_currency_without_a_rate_is_dropped_while_others_convert(db_session) -> None:
    _listing(db_session, "AAA.DE", ends=1)
    _listing(db_session, "U.US", ends=1, unit="USD")
    # Newer than the others, so that its last day must not survive it in the panel.
    _listing(db_session, "X.SW", ends=0, unit="CHF")
    _seed_fx(db_session, "USD", {_days_before(back): 0.5 for back in range(5)})

    panel = load_analysis_panel(
        db_session, ["AAA.DE", "X.SW", "U.US"], base_currency="EUR", today=_TODAY
    )

    assert panel.left_out == (("X.SW", "no_fx"),)
    assert list(panel.frame.columns) == ["AAA.DE", "U.US"]
    assert panel.frame["U.US"].tolist() == [5.0, 5.0, 5.0]
    assert panel.asof == _days_before(1)


def test_no_rate_for_any_foreign_currency_drops_each_without_raising(
    db_session,
) -> None:
    _listing(db_session, "U.US", ends=0, unit="USD")
    _listing(db_session, "X.SW", ends=0, unit="CHF")

    panel = load_analysis_panel(
        db_session, ["U.US", "X.SW"], base_currency="EUR", today=_TODAY
    )

    assert panel.left_out == (("U.US", "no_fx"), ("X.SW", "no_fx"))
    assert panel.frame.empty
    assert panel.asof is None


def test_a_listing_with_no_rate_on_any_of_its_days_is_dropped(db_session) -> None:
    _listing(db_session, "AAA.DE", ends=0)
    _listing(db_session, "U.US", ends=1, unit="USD")
    _seed_fx(db_session, "USD", {_TODAY: 0.5})

    panel = load_analysis_panel(
        db_session, ["AAA.DE", "U.US"], base_currency="EUR", today=_TODAY
    )

    assert panel.left_out == (("U.US", "no_fx"),)
    assert list(panel.frame.columns) == ["AAA.DE"]


def test_a_listing_with_no_known_currency_is_left_out(db_session) -> None:
    _listing(db_session, "AAA", ends=0)
    _listing(db_session, "NOUNIT", ends=0, unit=None)

    panel = load_analysis_panel(
        db_session, ["AAA", "NOUNIT"], base_currency="EUR", today=_TODAY
    )

    assert panel.left_out == (("NOUNIT", "no_fx"),)
    assert list(panel.frame.columns) == ["AAA"]


def test_a_change_of_quote_unit_is_not_a_price_jump(db_session) -> None:
    instrument = _seed_instrument(db_session, "LSE.L")
    pounds = {_days_before(2): 10.0, _days_before(1): 10.0}
    _seed_prices(db_session, instrument, pounds, price_unit="GBP")
    _seed_prices(db_session, instrument, {_TODAY: 1000.0}, price_unit="GBp")

    panel = load_analysis_panel(
        db_session, ["LSE.L"], base_currency="GBP", today=_TODAY
    )

    assert panel.frame["LSE.L"].tolist() == [10.0, 10.0, 10.0]


def test_an_unsupported_base_with_foreign_listings_raises(db_session) -> None:
    _listing(db_session, "U.US", ends=0, unit="USD")

    with pytest.raises(FxCoverageError):
        load_analysis_panel(db_session, ["U.US"], base_currency="CHF", today=_TODAY)
