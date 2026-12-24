"""``fund.observe`` reads for the Macro screens: ECO, FX, MKTS and TOP.

These screens follow no instrument, so each read hands back what the port of
``fund.readers`` returned, an empty tuple, board or feed standing for nothing stored.
The reads never write and never commit; the repository behind the port makes the
session's transaction read-only and bounds each read in time.

The module is re-exported by :mod:`fund.observe`. It imports only the standard library
at module load; ``fund.readers``, and through it every repository, is imported inside
the function bodies, so ``import fund.observe`` stays free of the database layer.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    import uuid

    from portopt_db.macro_views import (
        MacroNewsFeed,
        PairLevel,
        QuoteBoard,
        SectorBoard,
        SectorDetail,
        SeriesLevel,
        SeriesPoint,
    )


def economic_levels(session: Any, series_ids: Sequence[str]) -> tuple[SeriesLevel, ...]:
    """Read where each of the named economic series stands, for the ECO screen.

    Args:
        session: An injected sync ``portopt_db`` session; not owned here.
        series_ids: FRED identifiers, matched exactly.

    Returns:
        One level per series that has a value, in the order asked.

    Raises:
        sqlalchemy.exc.DBAPIError: The database failed a read, the statement limit
            included; the reader has rolled the session back.
    """
    from fund.readers import economic_reader

    return economic_reader(session).levels(series_ids)


def economic_history(session: Any, series_id: str) -> tuple[SeriesPoint, ...]:
    """Read one economic series' newest observations, for the ECO chart.

    Args:
        session: An injected sync ``portopt_db`` session; not owned here.
        series_id: The FRED identifier, matched exactly.

    Returns:
        The observations, oldest first, at most ``SERIES_LIMIT``; empty for a series
        with nothing stored.

    Raises:
        sqlalchemy.exc.DBAPIError: As for :func:`economic_levels`.
    """
    from fund.readers import economic_reader

    return economic_reader(session).history(series_id)


def fx_pairs(session: Any) -> tuple[PairLevel, ...]:
    """Read where each stored currency pair stands, for the FX screen.

    Args:
        session: An injected sync ``portopt_db`` session; not owned here.

    Returns:
        The pairs, ordered by base then quote code, at most ``PAIR_LIMIT``.

    Raises:
        sqlalchemy.exc.DBAPIError: As for :func:`economic_levels`.
    """
    from fund.readers import fx_board_reader

    return fx_board_reader(session).pairs()


def fx_history(session: Any, base: str, quote: str) -> tuple[SeriesPoint, ...]:
    """Read one currency pair's newest rates, for the FX chart.

    Args:
        session: An injected sync ``portopt_db`` session; not owned here.
        base: ISO-4217 code the rate is expressed in.
        quote: ISO-4217 code of the unit being priced.

    Returns:
        The rates, base units per one quote unit, oldest first, at most
        ``SERIES_LIMIT``; empty for a pair that is not stored.

    Raises:
        sqlalchemy.exc.DBAPIError: As for :func:`economic_levels`.
    """
    from fund.readers import fx_board_reader

    return fx_board_reader(session).history(base, quote)


def market_quotes(session: Any) -> QuoteBoard:
    """Read the newest quote snapshot of every market, for the MKTS screen.

    Args:
        session: An injected sync ``portopt_db`` session; not owned here.

    Returns:
        The quotes, at most ``QUOTE_LIMIT``; an empty board with nothing stored.

    Raises:
        sqlalchemy.exc.DBAPIError: As for :func:`economic_levels`.
    """
    from fund.readers import market_board_reader

    return market_board_reader(session).quotes()


def market_sectors(session: Any, region: str) -> SectorBoard:
    """Read the sectors of one region, for the MKTS screen.

    Args:
        session: An injected sync ``portopt_db`` session; not owned here.
        region: ISO 3166 alpha-2 code, matched exactly.

    Returns:
        The sectors, at most ``SECTOR_LIMIT``; an empty board for a region with none.

    Raises:
        sqlalchemy.exc.DBAPIError: As for :func:`economic_levels`.
    """
    from fund.readers import market_board_reader

    return market_board_reader(session).sectors(region)


def market_sector_detail(session: Any, sector_key: str, region: str) -> SectorDetail:
    """Read the industries and largest companies of one sector, for the MKTS screen.

    Args:
        session: An injected sync ``portopt_db`` session; not owned here.
        sector_key: Yahoo's sector slug, matched exactly.
        region: ISO 3166 alpha-2 code, matched exactly.

    Returns:
        The lists of the sector's newest snapshot; both empty for a sector that is not
        stored.

    Raises:
        sqlalchemy.exc.DBAPIError: As for :func:`economic_levels`.
    """
    from fund.readers import market_board_reader

    return market_board_reader(session).sector_detail(sector_key, region)


def macro_headlines(session: Any, theme: str | None) -> MacroNewsFeed:
    """Read the newest macro headlines of one theme, or of all, for the TOP screen.

    Args:
        session: An injected sync ``portopt_db`` session; not owned here.
        theme: The stored theme name, or ``None`` for every article.

    Returns:
        At most ``MACRO_NEWS_LIMIT`` headlines, the newest first; an empty feed with
        nothing stored.

    Raises:
        sqlalchemy.exc.DBAPIError: As for :func:`economic_levels`.
    """
    from fund.readers import macro_news_reader

    return macro_news_reader(session).headlines(theme)


def macro_article_body(session: Any, news_id: uuid.UUID) -> str | None:
    """Read the text of one macro news article, for the TOP screen.

    Args:
        session: An injected sync ``portopt_db`` session; not owned here.
        news_id: The id of a headline of :func:`macro_headlines`.

    Returns:
        The full text, else the snippet, else ``None``.

    Raises:
        sqlalchemy.exc.DBAPIError: As for :func:`economic_levels`.
    """
    from fund.readers import macro_news_reader

    return macro_news_reader(session).body(news_id)


__all__ = [
    "economic_history",
    "economic_levels",
    "fx_history",
    "fx_pairs",
    "macro_article_body",
    "macro_headlines",
    "market_quotes",
    "market_sector_detail",
    "market_sectors",
]
