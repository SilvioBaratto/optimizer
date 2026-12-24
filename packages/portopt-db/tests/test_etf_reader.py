"""Tests for ``EtfReadRepository``, the reader behind the HOLD, MIX and DES screens.

The reader returns the newest snapshot of each ETF table, each read at its own date, and
the fund facts from the metadata row. It runs on the in-memory SQLite database of the
unit suite; the read-only transaction is covered by ``test_read_only_helper.py`` and
``tests/integration``.
"""

from __future__ import annotations

import datetime as dt
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from decimal import Decimal
from types import SimpleNamespace
from typing import Any, NoReturn, cast

import pytest
from _fixtures import add_and_flush, get_or_create_exchange
from sqlalchemy import event
from sqlalchemy.exc import OperationalError
from sqlalchemy.orm import Session

from portopt_db.etf_views import (
    HOLDINGS_LIMIT,
    MIX_ROW_LIMIT,
    BondProfile,
    EtfFacts,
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
from portopt_db.ports import EtfReader
from portopt_db.repositories import read_only
from portopt_db.repositories.instrument_views._values import to_float
from portopt_db.repositories.instrument_views.etf_reader import EtfReadRepository

_OLDER = dt.date(2026, 12, 5)
_NEWEST = dt.date(2026, 12, 12)
_READS = ("instrument_type", "holdings", "mix", "facts")


def _stamp(day: int) -> dt.datetime:
    return dt.datetime(2026, 12, day, 7, 0)


def _instrument(
    session: Session, symbol: str = "VWRL.L", instrument_type: str = "ETF"
) -> Instrument:
    ticker = symbol.split(".")[0]
    return add_and_flush(
        session,
        Instrument(
            ticker=ticker,
            short_name=ticker,
            name=f"{ticker} listing",
            exchange=get_or_create_exchange(session, "Test Exchange"),
            yfinance_ticker=symbol,
            instrument_type=instrument_type,
        ),
    )


def _holding(
    fund: Instrument,
    symbol: str,
    weight: float | None,
    *,
    as_of: dt.date = _NEWEST,
    **fields: object,
) -> ETFHolding:
    return ETFHolding(
        instrument_id=fund.id,
        as_of=as_of,
        holding_symbol=symbol,
        weight=weight,
        **fields,
    )


def _seed(session: Session, *rows: object) -> None:
    session.add_all(rows)
    session.flush()


def _reader(session: Session) -> EtfReadRepository:
    return EtfReadRepository(session)


@contextmanager
def _captured_sql(session: Session) -> Iterator[list[str]]:
    """Collect the SQL text of every statement the session's connection sends."""
    seen: list[str] = []

    def record(_conn: Any, _cursor: Any, statement: str, *_rest: Any) -> None:
        seen.append(statement)

    connection = session.connection()
    event.listen(connection, "before_cursor_execute", record)
    try:
        yield seen
    finally:
        event.remove(connection, "before_cursor_execute", record)


def test_repository_implements_the_etf_port(db_session: Session) -> None:
    assert isinstance(EtfReadRepository(db_session), EtfReader)


def test_an_unknown_instrument_reads_nothing(db_session: Session) -> None:
    reader = _reader(db_session)
    unknown = uuid.uuid4()

    assert [getattr(reader, name)(unknown) for name in _READS] == [None] * 4


def test_the_instrument_type_is_the_stored_one(db_session: Session) -> None:
    fund = _instrument(db_session)
    share = _instrument(db_session, "AAPL", instrument_type="STOCK")

    assert _reader(db_session).instrument_type(fund.id) == "ETF"
    assert _reader(db_session).instrument_type(share.id) == "STOCK"


def test_holdings_are_the_newest_snapshot_largest_first(db_session: Session) -> None:
    fund = _instrument(db_session)
    _seed(
        db_session,
        _holding(fund, "OLD", 0.9, as_of=_OLDER),
        _holding(fund, "MSFT", 0.04, holding_name="Microsoft", updated_at=_stamp(12)),
        _holding(fund, "AAPL", 0.05, holding_name="Apple", updated_at=_stamp(13)),
    )

    view = _reader(db_session).holdings(fund.id)

    assert view is not None
    assert view.as_of == _NEWEST
    assert [(row.symbol, row.name) for row in view.rows] == [
        ("AAPL", "Apple"),
        ("MSFT", "Microsoft"),
    ]
    assert view.rows[0].weight == 0.05
    assert view.updated_at == _stamp(13)


def test_a_holding_without_a_weight_sorts_last_and_ties_sort_by_symbol(
    db_session: Session,
) -> None:
    fund = _instrument(db_session)
    _seed(
        db_session,
        _holding(fund, "NONE", None),
        _holding(fund, "BBB", 0.02),
        _holding(fund, "AAA", 0.02),
        _holding(fund, "BIG", 1.2),
    )

    view = _reader(db_session).holdings(fund.id)

    assert view is not None
    assert [(row.symbol, row.weight) for row in view.rows] == [
        ("BIG", 1.2),
        ("AAA", 0.02),
        ("BBB", 0.02),
        ("NONE", None),
    ]


def test_holdings_are_cut_at_the_limit(db_session: Session) -> None:
    fund = _instrument(db_session)
    _seed(
        db_session,
        *(
            _holding(fund, f"H{rank:03d}", rank / 100_000)
            for rank in range(HOLDINGS_LIMIT + 5)
        ),
    )

    view = _reader(db_session).holdings(fund.id)

    assert view is not None
    assert len(view.rows) == HOLDINGS_LIMIT
    assert view.rows[0].symbol == f"H{HOLDINGS_LIMIT + 4:03d}"


def test_a_holding_in_the_universe_is_known(db_session: Session) -> None:
    fund = _instrument(db_session)
    _instrument(db_session, "AAPL", instrument_type="STOCK")
    _seed(db_session, _holding(fund, "AAPL", 0.05), _holding(fund, "aapl", 0.04))

    view = _reader(db_session).holdings(fund.id)

    assert view is not None
    assert [row.known for row in view.rows] == [True, False]


def test_the_universe_is_asked_once_for_all_the_holdings(db_session: Session) -> None:
    fund = _instrument(db_session)
    _seed(db_session, *(_holding(fund, f"S{rank}", 0.01) for rank in range(5)))

    with _captured_sql(db_session) as statements:
        _reader(db_session).holdings(fund.id)

    assert len([sql for sql in statements if "FROM instruments" in sql]) == 1


def test_each_mix_part_keeps_its_own_date(db_session: Session) -> None:
    fund = _instrument(db_session)
    days = [dt.date(2026, 12, day) for day in (1, 2, 3, 4, 5)]
    _seed(
        db_session,
        ETFAssetClass(instrument_id=fund.id, as_of=days[0], stock_pct=0.99),
        ETFSectorWeight(
            instrument_id=fund.id, as_of=days[1], sector="technology", weight=0.3
        ),
        ETFEquityHoldings(instrument_id=fund.id, as_of=days[2], price_to_book=4.5),
        ETFBondHoldings(instrument_id=fund.id, as_of=days[3], duration=6.1),
        ETFBondRating(instrument_id=fund.id, as_of=days[4], rating="aaa", weight=0.5),
    )

    mix = _reader(db_session).mix(fund.id)

    assert mix is not None
    assert mix.assets is not None and mix.sectors is not None
    assert mix.ratings is not None
    assert mix.valuation == ValuationRatios(None, 4.5, None, None, days[2])
    assert mix.bonds == BondProfile(6.1, None, days[3])
    assert [mix.assets.as_of, mix.sectors.as_of, mix.ratings.as_of] == [
        days[0],
        days[1],
        days[4],
    ]


def test_each_mix_part_reads_only_its_newest_snapshot(db_session: Session) -> None:
    fund = _instrument(db_session)
    _seed(
        db_session,
        *(
            ETFSectorWeight(
                instrument_id=fund.id, as_of=day, sector=sector, weight=weight
            )
            for day, sector, weight in (
                (_OLDER, "energy", 0.9),
                (_NEWEST, "utilities", 0.1),
            )
        ),
        ETFAssetClass(instrument_id=fund.id, as_of=_OLDER, stock_pct=0.1),
        ETFAssetClass(instrument_id=fund.id, as_of=_NEWEST, stock_pct=0.8),
    )

    mix = _reader(db_session).mix(fund.id)

    assert mix is not None
    assert mix.sectors == WeightSection((WeightRow("utilities", 0.1),), _NEWEST)
    assert mix.assets is not None
    assert mix.assets.rows[0] == WeightRow("stock", 0.8)


def test_the_asset_labels_are_fixed_and_a_missing_share_stays_missing(
    db_session: Session,
) -> None:
    fund = _instrument(db_session)
    _seed(
        db_session,
        ETFAssetClass(
            instrument_id=fund.id,
            as_of=_NEWEST,
            stock_pct=0.6,
            bond_pct=0.3,
            cash_pct=0.1,
            other_pct=0,
        ),
    )

    mix = _reader(db_session).mix(fund.id)

    assert mix is not None and mix.assets is not None
    assert [(row.label, row.weight) for row in mix.assets.rows] == [
        ("stock", 0.6),
        ("bond", 0.3),
        ("cash", 0.1),
        ("preferred", None),
        ("convertible", None),
        ("other", 0.0),
    ]
    assert (mix.sectors, mix.valuation, mix.bonds, mix.ratings) == (None,) * 4


def test_sectors_and_ratings_are_largest_first_and_cut_at_the_limit(
    db_session: Session,
) -> None:
    fund = _instrument(db_session)
    _seed(
        db_session,
        *(
            ETFSectorWeight(
                instrument_id=fund.id,
                as_of=_NEWEST,
                sector=f"sector_{rank:02d}",
                weight=rank / 1_000,
            )
            for rank in range(MIX_ROW_LIMIT + 3)
        ),
        ETFBondRating(instrument_id=fund.id, as_of=_NEWEST, rating="bb", weight=None),
        ETFBondRating(instrument_id=fund.id, as_of=_NEWEST, rating="a", weight=0.2),
        ETFBondRating(instrument_id=fund.id, as_of=_NEWEST, rating="aaa", weight=0.7),
    )

    mix = _reader(db_session).mix(fund.id)

    assert mix is not None
    assert mix.sectors is not None and mix.ratings is not None
    assert len(mix.sectors.rows) == MIX_ROW_LIMIT
    assert mix.sectors.rows[0].label == f"sector_{MIX_ROW_LIMIT + 2:02d}"
    assert [row.label for row in mix.ratings.rows] == ["aaa", "a", "bb"]


def test_mix_of_a_listing_with_nothing_is_none(db_session: Session) -> None:
    fund = _instrument(db_session)

    assert _reader(db_session).mix(fund.id) is None


def test_facts_take_size_from_metadata_and_turnover_from_operations(
    db_session: Session,
) -> None:
    fund = _instrument(db_session)
    _seed(
        db_session,
        ETFMetadata(
            instrument_id=fund.id,
            aum=Decimal("1500000000.00"),
            nav=Decimal("110.25"),
            fund_family="Vanguard",
            category="Global Large-Cap Blend",
            legal_type="Exchange Traded Fund",
            expense_ratio=Decimal("0.0022"),
            base_currency="USD",
            description="Tracks an index.",
            as_of=_NEWEST,
        ),
        ETFFundOperations(
            instrument_id=fund.id,
            as_of=_OLDER,
            annual_holdings_turnover=Decimal("9"),
        ),
        ETFFundOperations(
            instrument_id=fund.id,
            as_of=_NEWEST,
            annual_report_expense_ratio=Decimal("0.5"),
            annual_holdings_turnover=Decimal("0.07"),
            total_net_assets=Decimal("123.00"),
        ),
    )

    assert _reader(db_session).facts(fund.id) == EtfFacts(
        fund_family="Vanguard",
        category="Global Large-Cap Blend",
        legal_type="Exchange Traded Fund",
        expense_ratio=0.0022,
        total_assets=1_500_000_000.0,
        net_asset_value=110.25,
        turnover=0.07,
        currency="USD",
        description="Tracks an index.",
        as_of=_NEWEST,
    )


def test_facts_without_operations_have_no_turnover(db_session: Session) -> None:
    fund = _instrument(db_session)
    _seed(db_session, ETFMetadata(instrument_id=fund.id, fund_family="iShares"))

    facts = _reader(db_session).facts(fund.id)

    assert facts is not None
    assert (facts.fund_family, facts.turnover, facts.total_assets) == (
        "iShares",
        None,
        None,
    )


def test_facts_without_a_metadata_row_keep_the_turnover(db_session: Session) -> None:
    fund = _instrument(db_session)
    _seed(
        db_session,
        ETFFundOperations(
            instrument_id=fund.id,
            as_of=_NEWEST,
            annual_holdings_turnover=Decimal("0.4"),
            total_net_assets=Decimal("123.00"),
        ),
    )

    assert _reader(db_session).facts(fund.id) == EtfFacts(
        None, None, None, None, None, None, 0.4, None, None, None
    )


@pytest.mark.parametrize(
    ("stored", "shown"),
    [
        (Decimal("0.5"), 0.5),
        (0, 0.0),
        (None, None),
        (Decimal("NaN"), None),
        (float("inf"), None),
    ],
)
def test_a_figure_that_is_not_finite_is_missing(
    stored: Decimal | float | None, shown: float | None
) -> None:
    assert to_float(stored) == shown


def test_every_statement_has_a_limit(db_session: Session) -> None:
    fund = _instrument(db_session)
    _seed(db_session, _holding(fund, "AAPL", 0.05))

    with _captured_sql(db_session) as statements:
        for name in _READS:
            getattr(_reader(db_session), name)(fund.id)

    assert statements
    assert [sql for sql in statements if "LIMIT" not in sql] == []


def test_every_read_begins_with_the_read_only_helper(
    db_session: Session, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list[tuple[Session, int]] = []
    monkeypatch.setattr(
        read_only, "begin_read", lambda session, ms: calls.append((session, ms))
    )

    for name in _READS:
        getattr(_reader(db_session), name)(uuid.uuid4())

    assert calls == [(db_session, READ_TIMEOUT_MS)] * len(_READS)


class _FailingSession:
    """A session whose every statement fails like a lost connection."""

    def __init__(self) -> None:
        self.rollbacks = 0

    def get_bind(self) -> SimpleNamespace:
        return SimpleNamespace(dialect=SimpleNamespace(name="sqlite"))

    def execute(self, *_args: object, **_kwargs: object) -> NoReturn:
        raise OperationalError("SELECT 1", {}, Exception("connection lost"))

    def rollback(self) -> None:
        self.rollbacks += 1


@pytest.mark.parametrize("name", _READS)
def test_a_database_error_rolls_the_session_back_and_propagates(name: str) -> None:
    session = _FailingSession()
    repository = EtfReadRepository(cast(Session, session))

    with pytest.raises(OperationalError):
        getattr(repository, name)(uuid.uuid4())

    assert session.rollbacks == 1
