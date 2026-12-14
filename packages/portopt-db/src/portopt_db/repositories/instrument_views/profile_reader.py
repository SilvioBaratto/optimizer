"""The reader behind the description screen: one instrument's stored profile.

:class:`ProfileRepository` implements :class:`~portopt_db.ports.ProfileReader` on one
SQLAlchemy session. It reads ``ticker_profiles``, ``ticker_profile_extras``, the
instrument's own row, the newest ``shares_outstanding`` rows and the newest annual
income statement date, and writes nothing: every public method opens a read-only
transaction under a statement limit through
:func:`~portopt_db.repositories.read_only.reading`.
"""

from __future__ import annotations

import datetime as dt
import math
import uuid
from decimal import Decimal
from typing import Any, NamedTuple

import sqlalchemy as sa
from sqlalchemy.orm import Session

from portopt_db.instrument_views import (
    READ_TIMEOUT_MS,
    PeriodKind,
    ProfileView,
    StatementKind,
)
from portopt_db.models.market_data.yfinance_data import (
    FinancialStatement,
    SharesOutstanding,
    TickerProfile,
    TickerProfileExtra,
)
from portopt_db.models.universe.universe import Instrument
from portopt_db.repositories.read_only import reading

_EXTRA_FIELD_NAMES = (
    "short_shares",
    "short_ratio",
    "insider_percent",
    "institution_percent",
    "overall_risk",
    "audit_risk",
    "board_risk",
    "compensation_risk",
    "shareholder_rights_risk",
)
_LAST_DAY_OF_FEBRUARY = 28


class _ShareCounts(NamedTuple):
    count: int | None
    date: dt.date | None
    year_ago: int | None


class _ShareRow(NamedTuple):
    date: dt.date
    shares: int | None


def _decimal(value: float | int | None) -> Decimal | None:
    # ``str`` keeps 0.1 as 0.1 instead of its binary expansion; a non-finite float is
    # an unusable figure and is reported as absent so no screen has to render ``nan``.
    if value is None or (isinstance(value, float) and not math.isfinite(value)):
        return None
    return Decimal(str(value))


def _profile_statement(
    instrument_id: uuid.UUID,
) -> sa.Select[TickerProfile, TickerProfileExtra, Instrument]:
    return (
        sa.select(TickerProfile, TickerProfileExtra, Instrument)
        .select_from(TickerProfile)
        .join(Instrument, Instrument.id == TickerProfile.instrument_id)
        .outerjoin(
            TickerProfileExtra,
            TickerProfileExtra.instrument_id == TickerProfile.instrument_id,
        )
        .where(TickerProfile.instrument_id == instrument_id)
    )


def _identity_fields(profile: TickerProfile, instrument: Instrument) -> dict[str, Any]:
    return {
        "name": profile.long_name,
        "symbol": profile.symbol,
        # The instrument's own ISIN and type are authoritative; the profile's are
        # legacy values Yahoo reported and can differ.
        "isin": instrument.isin,
        "instrument_type": instrument.instrument_type,
        "exchange": profile.exchange,
        "country": profile.country,
        "sector": profile.sector,
        "industry": profile.industry,
        "employees": profile.full_time_employees,
        "website": profile.website,
        "currency": profile.currency,
        "summary": profile.long_business_summary,
        "updated_at": profile.updated_at,
    }


def _quote_fields(profile: TickerProfile) -> dict[str, Any]:
    return {
        "market_cap": _decimal(profile.market_cap),
        "enterprise_value": _decimal(profile.enterprise_value),
        "price": _decimal(profile.current_price),
        "week52_low": _decimal(profile.fifty_two_week_low),
        "week52_high": _decimal(profile.fifty_two_week_high),
        "trailing_pe": _decimal(profile.trailing_pe),
        "forward_pe": _decimal(profile.forward_pe),
        "price_to_book": _decimal(profile.price_to_book),
        "beta": _decimal(profile.beta),
        "dividend_yield": _decimal(profile.dividend_yield),
        "ex_dividend_date": profile.ex_dividend_date,
        "gross_margin": _decimal(profile.gross_margins),
        "operating_margin": _decimal(profile.operating_margins),
        "profit_margin": _decimal(profile.profit_margins),
    }


def _extra_fields(extra: TickerProfileExtra | None) -> dict[str, Any]:
    if extra is None:
        return dict.fromkeys(_EXTRA_FIELD_NAMES)
    return {
        "short_shares": extra.shares_short,
        "short_ratio": _decimal(extra.short_ratio),
        "insider_percent": _decimal(extra.held_percent_insiders),
        "institution_percent": _decimal(extra.held_percent_institutions),
        "overall_risk": extra.overall_risk,
        "audit_risk": extra.audit_risk,
        "board_risk": extra.board_risk,
        "compensation_risk": extra.compensation_risk,
        "shareholder_rights_risk": extra.shareholder_rights_risk,
    }


def _share_fields(
    shares: _ShareCounts, last_fiscal_year_end: dt.date | None
) -> dict[str, Any]:
    return {
        "shares": shares.count,
        "shares_date": shares.date,
        "shares_year_ago": shares.year_ago,
        "last_fiscal_year_end": last_fiscal_year_end,
    }


def _one_year_before(date: dt.date) -> dt.date:
    try:
        return date.replace(year=date.year - 1)
    except ValueError:
        # 29 February has no counterpart in the previous year.
        return date.replace(year=date.year - 1, day=_LAST_DAY_OF_FEBRUARY)


def _share_row(
    session: Session,
    instrument_id: uuid.UUID,
    *conditions: sa.ColumnElement[bool],
    newest_first: bool,
) -> _ShareRow | None:
    order = SharesOutstanding.date.desc() if newest_first else SharesOutstanding.date
    row = session.execute(
        sa.select(SharesOutstanding.date, SharesOutstanding.shares)
        .where(SharesOutstanding.instrument_id == instrument_id, *conditions)
        .order_by(order)
        .limit(1)
    ).first()
    return None if row is None else _ShareRow(row.date, row.shares)


def _shares_year_ago(
    session: Session, instrument_id: uuid.UUID, newest: dt.date
) -> int | None:
    target = _one_year_before(newest)
    at_or_before = _share_row(
        session,
        instrument_id,
        SharesOutstanding.date <= target,
        newest_first=True,
    )
    # A history that does not reach back a year has no count to compare with; the
    # nearest row it does have would be a shorter span than the screen labels it.
    if at_or_before is None:
        return None
    after = _share_row(
        session,
        instrument_id,
        SharesOutstanding.date > target,
        SharesOutstanding.date < newest,
        newest_first=False,
    )
    if after is not None and (after.date - target) < (target - at_or_before.date):
        return after.shares
    return at_or_before.shares


def _share_counts(session: Session, instrument_id: uuid.UUID) -> _ShareCounts:
    newest = _share_row(session, instrument_id, newest_first=True)
    if newest is None:
        return _ShareCounts(None, None, None)
    year_ago = _shares_year_ago(session, instrument_id, newest.date)
    return _ShareCounts(newest.shares, newest.date, year_ago)


def _last_fiscal_year_end(session: Session, instrument_id: uuid.UUID) -> dt.date | None:
    newest: dt.date | None = session.execute(
        sa.select(sa.func.max(FinancialStatement.period_date)).where(
            FinancialStatement.instrument_id == instrument_id,
            FinancialStatement.statement_type == StatementKind.INCOME.value,
            FinancialStatement.period_type == PeriodKind.ANNUAL.value,
        )
    ).scalar_one()
    return newest


class ProfileRepository:
    """Reads one instrument's stored profile for the cockpit without ever writing.

    The repository holds no state beyond its session, so one instance serves a session
    for as long as the caller keeps it.
    """

    def __init__(self, session: Session) -> None:
        """Bind the reader to a session.

        Args:
            session: The session to read through. Each read makes its current
                transaction read-only; the caller owns its end.
        """
        self._session = session

    def profile(self, instrument_id: uuid.UUID) -> ProfileView | None:
        """Return the instrument's latest stored profile.

        Args:
            instrument_id: The instrument's primary key.

        Returns:
            The profile with its extras, share counts and last fiscal year end, or
            ``None`` when the instrument has no ``ticker_profiles`` row (an instrument
            with no profile still has a listing).

        Raises:
            sqlalchemy.exc.DBAPIError: If the database fails the read, including the
                statement limit; the session has been rolled back.
        """
        with reading(self._session, READ_TIMEOUT_MS):
            row = self._session.execute(_profile_statement(instrument_id)).first()
            if row is None:
                return None
            profile, extra, instrument = row
            fields = {
                **_identity_fields(profile, instrument),
                **_quote_fields(profile),
                **_extra_fields(extra),
                **_share_fields(
                    _share_counts(self._session, instrument_id),
                    _last_fiscal_year_end(self._session, instrument_id),
                ),
            }
            return ProfileView(**fields)

    def quote_currency(self, instrument_id: uuid.UUID) -> str | None:
        """Return the currency the instrument's quote fields are in.

        Args:
            instrument_id: The instrument's primary key.

        Returns:
            ``ticker_profiles.currency`` as Yahoo spells it, ``GBp`` (pence) included,
            or ``None`` when there is no profile or it has no currency.

        Raises:
            sqlalchemy.exc.DBAPIError: If the database fails the read, including the
                statement limit; the session has been rolled back.
        """
        with reading(self._session, READ_TIMEOUT_MS):
            currency: str | None = self._session.execute(
                sa.select(TickerProfile.currency).where(
                    TickerProfile.instrument_id == instrument_id
                )
            ).scalar_one_or_none()
            return currency
