"""The reader behind the ETF screens: holdings, exposure and fund facts.

:class:`EtfReadRepository` implements :class:`~portopt_db.ports.EtfReader` on one
SQLAlchemy session. The fund tables keep a history of dated snapshots, refreshed on their
own schedules, so each table is read at its own newest ``as_of``. It writes nothing:
every public method opens a read-only transaction under a statement limit through
:func:`~portopt_db.repositories.read_only.reading`.
"""

from __future__ import annotations

import uuid
from collections.abc import Sequence
from typing import Any, TypeVar

import sqlalchemy as sa
from sqlalchemy.orm import InstrumentedAttribute, Session

from portopt_db.etf_views import (
    HOLDINGS_LIMIT,
    MIX_ROW_LIMIT,
    BondProfile,
    EtfFacts,
    HoldingRow,
    HoldingsView,
    MixView,
    ValuationRatios,
    WeightRow,
    WeightSection,
)
from portopt_db.instrument_views import READ_TIMEOUT_MS
from portopt_db.models.market_data.etf_metadata import (
    ETFAssetClass,
    ETFBondHoldings,
    ETFBondRating,
    ETFEquityHoldings,
    ETFFundOperations,
    ETFHolding,
    ETFMetadata,
    ETFSectorWeight,
)
from portopt_db.models.universe.universe import Instrument
from portopt_db.repositories.instrument_views._values import to_float
from portopt_db.repositories.read_only import reading

# The tables below share the columns the queries name but no base class that declares
# them, so constrained variables keep each query's row type exact.
_DatedT = TypeVar(
    "_DatedT", ETFAssetClass, ETFEquityHoldings, ETFBondHoldings, ETFFundOperations
)
_WeightedT = TypeVar("_WeightedT", ETFHolding, ETFSectorWeight, ETFBondRating)

_EMPTY_MIX = MixView(None, None, None, None, None)
_METADATA_FIELD_NAMES = (
    "fund_family",
    "category",
    "legal_type",
    "expense_ratio",
    "total_assets",
    "net_asset_value",
    "currency",
    "description",
    "as_of",
)


def _newest_row(
    session: Session, table: type[_DatedT], instrument_id: uuid.UUID
) -> _DatedT | None:
    return session.execute(
        sa.select(table)
        .where(table.instrument_id == instrument_id)
        .order_by(table.as_of.desc())
        .limit(1)
    ).scalar_one_or_none()


def _newest_snapshot(
    session: Session,
    table: type[_WeightedT],
    instrument_id: uuid.UUID,
    label: InstrumentedAttribute[str],
    limit: int,
) -> Sequence[_WeightedT]:
    newest_date = (
        sa.select(sa.func.max(table.as_of))
        .where(table.instrument_id == instrument_id)
        .scalar_subquery()
    )
    # ``label`` completes the table's unique key, so which rows survive the limit is the
    # same on every read; PostgreSQL would otherwise put NULL first on a descending sort.
    return (
        session.execute(
            sa.select(table)
            .where(table.instrument_id == instrument_id, table.as_of == newest_date)
            .order_by(table.weight.desc().nulls_last(), label)
            .limit(limit)
        )
        .scalars()
        .all()
    )


def _known_symbols(session: Session, symbols: Sequence[str]) -> set[str | None]:
    return set(
        session.execute(
            sa.select(Instrument.yfinance_ticker)
            .where(Instrument.yfinance_ticker.in_(symbols))
            .distinct()
            .limit(len(symbols))
        ).scalars()
    )


def _holding(row: ETFHolding, known: bool) -> HoldingRow:
    return HoldingRow(
        symbol=row.holding_symbol,
        name=row.holding_name,
        weight=to_float(row.weight),
        known=known,
    )


def _asset_section(session: Session, instrument_id: uuid.UUID) -> WeightSection | None:
    row = _newest_row(session, ETFAssetClass, instrument_id)
    if row is None:
        return None
    shares = (
        ("stock", row.stock_pct),
        ("bond", row.bond_pct),
        ("cash", row.cash_pct),
        ("preferred", row.preferred_pct),
        ("convertible", row.convertible_pct),
        ("other", row.other_pct),
    )
    rows = tuple(WeightRow(label, to_float(share)) for label, share in shares)
    return WeightSection(rows, row.as_of)


def _sector_section(session: Session, instrument_id: uuid.UUID) -> WeightSection | None:
    stored = _newest_snapshot(
        session,
        ETFSectorWeight,
        instrument_id,
        ETFSectorWeight.sector,
        MIX_ROW_LIMIT,
    )
    if not stored:
        return None
    rows = tuple(WeightRow(row.sector, to_float(row.weight)) for row in stored)
    return WeightSection(rows, stored[0].as_of)


def _rating_section(session: Session, instrument_id: uuid.UUID) -> WeightSection | None:
    stored = _newest_snapshot(
        session, ETFBondRating, instrument_id, ETFBondRating.rating, MIX_ROW_LIMIT
    )
    if not stored:
        return None
    rows = tuple(WeightRow(row.rating, to_float(row.weight)) for row in stored)
    return WeightSection(rows, stored[0].as_of)


def _valuation(session: Session, instrument_id: uuid.UUID) -> ValuationRatios | None:
    row = _newest_row(session, ETFEquityHoldings, instrument_id)
    if row is None:
        return None
    return ValuationRatios(
        price_to_earnings=to_float(row.price_to_earnings),
        price_to_book=to_float(row.price_to_book),
        price_to_sales=to_float(row.price_to_sales),
        price_to_cashflow=to_float(row.price_to_cashflow),
        as_of=row.as_of,
    )


def _bond_profile(session: Session, instrument_id: uuid.UUID) -> BondProfile | None:
    row = _newest_row(session, ETFBondHoldings, instrument_id)
    if row is None:
        return None
    return BondProfile(to_float(row.duration), to_float(row.maturity), row.as_of)


def _metadata_fields(metadata: ETFMetadata | None) -> dict[str, Any]:
    if metadata is None:
        return dict.fromkeys(_METADATA_FIELD_NAMES)
    return {
        "fund_family": metadata.fund_family,
        "category": metadata.category,
        "legal_type": metadata.legal_type,
        "expense_ratio": to_float(metadata.expense_ratio),
        "total_assets": to_float(metadata.aum),
        "net_asset_value": to_float(metadata.nav),
        "currency": metadata.base_currency,
        "description": metadata.description,
        "as_of": metadata.as_of,
    }


class EtfReadRepository:
    """Reads one fund's stored composition for the cockpit without ever writing.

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

    def instrument_type(self, instrument_id: uuid.UUID) -> str | None:
        """Return what kind of instrument a listing is.

        Args:
            instrument_id: The instrument's primary key.

        Returns:
            ``instruments.instrument_type`` as stored (``ETF`` for a fund), or ``None``
            for an unknown instrument or one without a type.

        Raises:
            sqlalchemy.exc.DBAPIError: If the database fails the read, including the
                statement limit; the session has been rolled back.
        """
        with reading(self._session, READ_TIMEOUT_MS):
            return self._session.execute(
                sa.select(Instrument.instrument_type)
                .where(Instrument.id == instrument_id)
                .limit(1)
            ).scalar_one_or_none()

    def holdings(self, instrument_id: uuid.UUID) -> HoldingsView | None:
        """Read the newest holdings snapshot of a fund.

        Args:
            instrument_id: The instrument's primary key.

        Returns:
            The snapshot's constituents, largest weight first (one without a weight
            last) then by symbol, cut at ``HOLDINGS_LIMIT``, each marked ``known`` when
            a listing carries exactly its symbol; ``None`` when nothing is stored.

        Raises:
            sqlalchemy.exc.DBAPIError: As for :meth:`instrument_type`.
        """
        with reading(self._session, READ_TIMEOUT_MS):
            stored = _newest_snapshot(
                self._session,
                ETFHolding,
                instrument_id,
                ETFHolding.holding_symbol,
                HOLDINGS_LIMIT,
            )
            if not stored:
                return None
            symbols = [row.holding_symbol for row in stored]
            known = _known_symbols(self._session, symbols)
            return HoldingsView(
                rows=tuple(
                    _holding(row, row.holding_symbol in known) for row in stored
                ),
                as_of=stored[0].as_of,
                updated_at=max(row.updated_at for row in stored),
            )

    def mix(self, instrument_id: uuid.UUID) -> MixView | None:
        """Read what a fund is made of, each part at its own newest snapshot.

        Args:
            instrument_id: The instrument's primary key.

        Returns:
            The asset classes, sectors, valuation ratios, bond duration and maturity
            and credit ratings, a part being ``None`` when its table holds nothing for
            the fund; ``None`` when all five are absent.

        Raises:
            sqlalchemy.exc.DBAPIError: As for :meth:`instrument_type`.
        """
        with reading(self._session, READ_TIMEOUT_MS):
            mix = MixView(
                assets=_asset_section(self._session, instrument_id),
                sectors=_sector_section(self._session, instrument_id),
                valuation=_valuation(self._session, instrument_id),
                bonds=_bond_profile(self._session, instrument_id),
                ratings=_rating_section(self._session, instrument_id),
            )
            return None if mix == _EMPTY_MIX else mix

    def facts(self, instrument_id: uuid.UUID) -> EtfFacts | None:
        """Read a fund's fees, size and identity.

        Args:
            instrument_id: The instrument's primary key.

        Returns:
            The metadata row's figures with the turnover of the newest fund-operations
            snapshot, a missing figure being ``None``; ``None`` when the fund has
            neither row. The total net assets of the operations table are never used,
            because their scale is not known.

        Raises:
            sqlalchemy.exc.DBAPIError: As for :meth:`instrument_type`.
        """
        with reading(self._session, READ_TIMEOUT_MS):
            metadata = self._session.execute(
                sa.select(ETFMetadata)
                .where(ETFMetadata.instrument_id == instrument_id)
                .limit(1)
            ).scalar_one_or_none()
            operations = _newest_row(self._session, ETFFundOperations, instrument_id)
            if metadata is None and operations is None:
                return None
            turnover = (
                None if operations is None else operations.annual_holdings_turnover
            )
            return EtfFacts(**_metadata_fields(metadata), turnover=to_float(turnover))
