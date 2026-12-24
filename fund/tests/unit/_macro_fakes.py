"""In-memory macro readers for the observe and cockpit tests.

:class:`FakeMacroWorld` extends :class:`_etf_fakes.FakeEtfWorld` with a fake of each
Macro port (``EconomicReader``, ``FxBoardReader``, ``MarketBoardReader`` and
``MacroNewsReader``), so a test needs no database and a cockpit test still has listings
to open. A reader answers as the real one does when nothing is stored: an empty tuple,
board or feed. :meth:`FakeMacroWorld.install` swaps the ``fund.readers`` factories for
the fakes.

Each reader method is recorded, and can be made to fail, under its own name:
``economic_levels``, ``economic_history``, ``fx_pairs``, ``fx_history``,
``market_quotes``, ``market_sectors``, ``market_sector_detail``, ``macro_headlines``
and ``macro_body``.

What it does not model: the read-only transaction, the statement limit, the row caps and
the ordering of the real readers; it serves whatever it was given.
"""

from __future__ import annotations

import datetime as dt
import uuid
from collections.abc import Sequence
from typing import Any

import pytest
from _etf_fakes import FakeEtfWorld
from portopt_db.macro_views import (
    CompanyRow,
    MacroHeadline,
    MacroNewsFeed,
    PairLevel,
    QuoteBoard,
    QuoteRow,
    SectorBoard,
    SectorDetail,
    SectorRow,
    SeriesLevel,
    SeriesPoint,
)

from fund import readers

_STAMP = dt.datetime(2026, 12, 12, 7, 0)
_DAY = dt.date(2026, 12, 11)


def make_level(**overrides: Any) -> SeriesLevel:
    """Build the level of the ten-year rate.

    Args:
        **overrides: ``SeriesLevel`` field values that differ from the defaults.

    Returns:
        The level.
    """
    fields: dict[str, Any] = {
        "series_id": "DGS10",
        "latest": 4.25,
        "date": _DAY,
        "previous": 4.2,
        "year_ago": 3.9,
        "updated_at": _STAMP,
    }
    return SeriesLevel(**{**fields, **overrides})


def make_pair(**overrides: Any) -> PairLevel:
    """Build the level of one pair, pounds priced in euros.

    Args:
        **overrides: ``PairLevel`` field values that differ from the defaults.

    Returns:
        The level.
    """
    fields: dict[str, Any] = {
        "base": "EUR",
        "quote": "GBP",
        "rate": 1.1545,
        "date": _DAY,
        "day_ago": 1.15,
        "month_ago": 1.14,
        "year_ago": 1.2,
        "updated_at": _STAMP,
    }
    return PairLevel(**{**fields, **overrides})


def make_points(*values: float) -> tuple[SeriesPoint, ...]:
    """Build daily points that end on the fakes' latest day.

    Args:
        *values: The figures, oldest first.

    Returns:
        One point per figure.
    """
    first = _DAY - dt.timedelta(days=len(values) - 1)
    return tuple(
        SeriesPoint(first + dt.timedelta(days=offset), value)
        for offset, value in enumerate(values)
    )


def make_quote(**overrides: Any) -> QuoteRow:
    """Build the newest quote of the S&P 500.

    Args:
        **overrides: ``QuoteRow`` field values that differ from the defaults.

    Returns:
        The quote.
    """
    fields: dict[str, Any] = {
        "market": "US",
        "symbol": "^GSPC",
        "name": "S&P 500",
        "price": 6912.45,
        "change": 85.3,
        "change_percent": 1.25,
        "state": "CLOSED",
        "as_of": _DAY,
        "updated_at": _STAMP,
    }
    return QuoteRow(**{**fields, **overrides})


def make_quote_board(*rows: QuoteRow) -> QuoteBoard:
    """Build a quote board of the given rows, dated as the newest of them.

    Args:
        *rows: The quotes, in the order shown.

    Returns:
        The board.
    """
    return QuoteBoard(
        rows,
        max((row.as_of for row in rows), default=None),
        max((row.updated_at for row in rows if row.updated_at), default=None),
    )


def make_sector(**overrides: Any) -> SectorRow:
    """Build the technology sector of the United States.

    Args:
        **overrides: ``SectorRow`` field values that differ from the defaults.

    Returns:
        The sector.
    """
    fields: dict[str, Any] = {
        "sector_key": "technology",
        "name": "Technology",
        "market_weight": 0.317,
        "companies_count": 812,
        "as_of": _DAY,
        "updated_at": _STAMP,
    }
    return SectorRow(**{**fields, **overrides})


def make_sector_board(region: str, *rows: SectorRow) -> SectorBoard:
    """Build the sector board of a region, dated as the newest of its rows.

    Args:
        region: The region code.
        *rows: The sectors, in the order shown.

    Returns:
        The board.
    """
    return SectorBoard(
        region,
        rows,
        max((row.as_of for row in rows), default=None),
        max((row.updated_at for row in rows if row.updated_at), default=None),
    )


def make_company(**overrides: Any) -> CompanyRow:
    """Build the largest company of the technology sector.

    Args:
        **overrides: ``CompanyRow`` field values that differ from the defaults.

    Returns:
        The company, one that the universe lists.
    """
    fields: dict[str, Any] = {
        "symbol": "NVDA",
        "name": "NVIDIA Corporation",
        "weight": 0.213,
        "rating": "Strong Buy",
        "known": True,
    }
    return CompanyRow(**{**fields, **overrides})


def make_detail(**overrides: Any) -> SectorDetail:
    """Build the industries and companies of the technology sector.

    Args:
        **overrides: ``SectorDetail`` field values that differ from the defaults.

    Returns:
        The detail.
    """
    fields: dict[str, Any] = {
        "sector_key": "technology",
        "region": "US",
        "industries": ("Semiconductors", "Software"),
        "companies": (make_company(),),
        "as_of": _DAY,
    }
    return SectorDetail(**{**fields, **overrides})


def make_headline(**overrides: Any) -> MacroHeadline:
    """Build a headline about the yield curve.

    Args:
        **overrides: ``MacroHeadline`` field values that differ from the defaults; an
            article that is not given an id gets one of its own.

    Returns:
        The headline.
    """
    fields: dict[str, Any] = {
        "news_id": uuid.uuid4(),
        "publish_time": _STAMP,
        "publisher": "Reuters",
        "title": "Yields rise",
        "link": "https://example.test/yields",
        "themes": ("yield_curve",),
    }
    return MacroHeadline(**{**fields, **overrides})


class FakeMacroWorld(FakeEtfWorld):
    """Listings, plus what is stored of the data the Macro screens read.

    Attributes:
        levels: The level by series id; a series without one has nothing stored.
        series_points: The observations by series id.
        series_asked: The ids of every ``levels`` read, in order.
        pairs: The stored pairs.
        pair_points: The rates by base and quote code.
        quote_board: The quote snapshot.
        sector_boards: The sectors by region; a region without one has none.
        sector_details: The industries and companies by sector key and region.
        news: The macro headlines, newest first.
        news_bodies: The text by article id; an article without one has none stored.
    """

    def __init__(self) -> None:
        """Start with no listings and nothing stored."""
        super().__init__()
        self.levels: dict[str, SeriesLevel] = {}
        self.series_points: dict[str, tuple[SeriesPoint, ...]] = {}
        self.series_asked: list[tuple[str, ...]] = []
        self.pairs: tuple[PairLevel, ...] = ()
        self.pair_points: dict[tuple[str, str], tuple[SeriesPoint, ...]] = {}
        self.quote_board = make_quote_board()
        self.sector_boards: dict[str, SectorBoard] = {}
        self.sector_details: dict[tuple[str, str], SectorDetail] = {}
        self.news: tuple[MacroHeadline, ...] = ()
        self.news_bodies: dict[uuid.UUID, str] = {}

    def install(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Make the ``fund.readers`` factories hand out this world's fakes.

        Args:
            monkeypatch: The test's patcher, which restores the factories afterwards.
        """
        super().install(monkeypatch)
        monkeypatch.setattr(
            readers, "economic_reader", self._factory(FakeEconomicReader)
        )
        monkeypatch.setattr(
            readers, "fx_board_reader", self._factory(FakeFxBoardReader)
        )
        monkeypatch.setattr(
            readers, "market_board_reader", self._factory(FakeMarketBoardReader)
        )
        monkeypatch.setattr(
            readers, "macro_news_reader", self._factory(FakeMacroNewsReader)
        )


class FakeEconomicReader:
    """An ``EconomicReader`` over the world's series."""

    def __init__(self, world: FakeMacroWorld) -> None:
        """Read from ``world``."""
        self._world = world

    def levels(self, series_ids: Sequence[str]) -> tuple[SeriesLevel, ...]:
        """Return the stored levels of the ids asked, in that order."""
        self._world.record("economic_levels")
        self._world.series_asked.append(tuple(series_ids))
        stored = self._world.levels
        return tuple(stored[name] for name in series_ids if name in stored)

    def history(self, series_id: str) -> tuple[SeriesPoint, ...]:
        """Return the stored observations, or an empty tuple."""
        self._world.record("economic_history")
        return self._world.series_points.get(series_id, ())


class FakeFxBoardReader:
    """An ``FxBoardReader`` over the world's pairs."""

    def __init__(self, world: FakeMacroWorld) -> None:
        """Read from ``world``."""
        self._world = world

    def pairs(self) -> tuple[PairLevel, ...]:
        """Return the stored pairs."""
        self._world.record("fx_pairs")
        return self._world.pairs

    def history(self, base: str, quote: str) -> tuple[SeriesPoint, ...]:
        """Return the stored rates of the pair, or an empty tuple."""
        self._world.record("fx_history")
        return self._world.pair_points.get((base, quote), ())


class FakeMarketBoardReader:
    """A ``MarketBoardReader`` over the world's quotes and sectors."""

    def __init__(self, world: FakeMacroWorld) -> None:
        """Read from ``world``."""
        self._world = world

    def quotes(self) -> QuoteBoard:
        """Return the stored quote board."""
        self._world.record("market_quotes")
        return self._world.quote_board

    def sectors(self, region: str) -> SectorBoard:
        """Return the region's sectors, or an empty board."""
        self._world.record("market_sectors")
        return self._world.sector_boards.get(region) or make_sector_board(region)

    def sector_detail(self, sector_key: str, region: str) -> SectorDetail:
        """Return the stored detail, or empty lists with no day."""
        self._world.record("market_sector_detail")
        stored = self._world.sector_details.get((sector_key, region))
        return stored or SectorDetail(sector_key, region, (), (), None)


class FakeMacroNewsReader:
    """A ``MacroNewsReader`` over the world's macro news."""

    def __init__(self, world: FakeMacroWorld) -> None:
        """Read from ``world``."""
        self._world = world

    def headlines(self, theme: str | None) -> MacroNewsFeed:
        """Return the headlines of the theme, or all of them."""
        self._world.record("macro_headlines")
        rows = tuple(
            row for row in self._world.news if theme is None or theme in row.themes
        )
        times = [row.publish_time for row in rows if row.publish_time is not None]
        return MacroNewsFeed(
            rows,
            len(rows),
            _STAMP if self._world.news else None,
            max(times, default=None),
        )

    def body(self, news_id: uuid.UUID) -> str | None:
        """Return the stored text of the article, or ``None``."""
        self._world.record("macro_body")
        return self._world.news_bodies.get(news_id)
