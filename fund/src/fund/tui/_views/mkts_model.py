"""The text of the MKTS screen: the index quotes, the sectors and one sector's lists.

:func:`build_quote_text` groups the newest quotes by market, each group under its name
and snapshot day. The price and the change are in a currency the database does not
record, which the header says; the change percent is stored in percent points.
:func:`build_sector_text` lists the sectors of one region, with a market weight and a
company count only where the region has them stored (Yahoo gives them for the US).
:func:`build_detail_text` spells a sector's industries and largest companies.

Names, symbols, states and ratings come from the database, so each is folded to one
line. This module imports only the standard library and the pure instrument modules,
never Textual.
"""

from __future__ import annotations

import datetime as dt
import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING

from fund.tui._views.anr_actions import one_line
from fund.tui._views.board_model import (
    BoardRow,
    BoardText,
    signed_figure,
    significant_places,
    stale_note,
)
from fund.tui._views.instrument_fresh import Domain
from fund.tui._views.stored_text import (
    CURSOR_WIDTH,
    LINE_WIDTH,
    NO_VALUE,
    Column,
    bounded_width,
    over_footnote,
    share_cells,
    stamp_text,
    table_lines,
    wrap_text,
)

if TYPE_CHECKING:
    from portopt_db.macro_views import (
        QuoteBoard,
        QuoteRow,
        SectorBoard,
        SectorDetail,
        SectorRow,
    )

__all__ = [
    "REGIONS",
    "DetailText",
    "build_detail_text",
    "build_quote_text",
    "build_sector_text",
    "build_sector_title",
]

# The regions the sector sweep stores, the one Yahoo scopes everything for first.
REGIONS = ("US", "GB", "DE", "FR", "IT", "ES", "SE", "CA")

_QUOTES_TITLE = "MKTS  quotes"
_SECTORS_TITLE = "MKTS  sectors"
_NO_CURRENCY = "currency not stored"
_QUOTES_FOOTNOTE = "chg: since the previous close"
_WEIGHT_FOOTNOTE = "weight: share of the whole market"
_COMPANY_FOOTNOTE = "weight: share of the sector"
_NO_INDUSTRIES = "no industries stored"
_NO_COMPANIES = "no companies stored"
_MARKET_NAMES = {
    "US": "US",
    "GB": "GB",
    "ASIA": "Asia",
    "EUROPE": "Europe",
    "RATES": "Rates",
    "COMMODITIES": "Commodities",
    "CURRENCIES": "Currencies",
    "CRYPTOCURRENCIES": "Crypto",
}
_MARKET_CHARS = 16
_STATE_CHARS = 10
_SYMBOL_CHARS = 16
_RATING_CHARS = 16
_NAME_CHARS = 120
# From this size on two decimals say enough; a smaller figure, such as an exchange rate
# or a small coin, needs its significant digits.
_TWO_PLACES_FROM = 10.0
_TWO_PLACES = 2


@dataclass(frozen=True)
class DetailText:
    """What the pane of one sector shows.

    Attributes:
        title: The sector, the region and the day of the lists.
        industries: The industry names, wrapped, or a sentence that none are stored.
        table: The companies' column names and one line for each, laid out one row
            cursor narrower than the line; a sentence when none are stored.
        footnote: What the weight stands for; empty without a company.
    """

    title: str
    industries: str
    table: str
    footnote: str


def build_quote_text(
    board: QuoteBoard, now: dt.datetime, width: int = LINE_WIDTH
) -> BoardText:
    """Lay the quotes out as the list's header, column names and rows.

    Args:
        board: The newest quotes, a market's rows next to each other.
        now: The current time the age of each fetch is measured against.
        width: The width of a line, from ``stored_text.layout_width``; a value outside
            the bounds of the instrument screens is brought inside them.

    Returns:
        One row for each quote, keyed by market and symbol, the first of each market
        under the market's name and day; no rows when there is no quote.
    """
    if not board.rows:
        return BoardText(_QUOTES_TITLE, "", ())
    line_width = bounded_width(width)
    lines = table_lines(_quote_columns(board.rows), line_width - CURSOR_WIDTH)
    rows: list[BoardRow] = []
    market = None
    for quote, line in zip(board.rows, lines[1:], strict=True):
        title = "" if quote.market == market else _market_title(quote, board, now)
        market = quote.market
        rows.append(BoardRow(f"{quote.market} {quote.symbol}", line, title=title))
    fetched = stamp_text(board.updated_at, Domain.WEEKLY, now, label="fetched")
    header = f"{_QUOTES_TITLE}  {fetched}  {_NO_CURRENCY}"
    return BoardText(header, lines[0], tuple(rows), _QUOTES_FOOTNOTE)


def build_sector_text(
    board: SectorBoard, now: dt.datetime, width: int = LINE_WIDTH
) -> BoardText:
    """Lay the sectors of a region out as the list's header, column names and rows.

    Args:
        board: The sectors of one region.
        now: The current time the age of the fetch is measured against.
        width: The width of a line.

    Returns:
        One row for each sector, keyed by its slug, with a note under one that is
        behind the newest day; no rows when the region has no sector.
    """
    title = f"{_SECTORS_TITLE} {one_line(board.region, _SYMBOL_CHARS)}"
    if not board.rows or board.as_of is None:
        return BoardText(title, "", ())
    line_width = bounded_width(width)
    lines = table_lines(_sector_columns(board.rows), line_width - CURSOR_WIDTH)
    rows = tuple(
        BoardRow(sector.sector_key, line, note=_lag_note(sector, board.as_of, now))
        for sector, line in zip(board.rows, lines[1:], strict=True)
    )
    fetched = stamp_text(board.updated_at, Domain.WEEKLY, now, label="fetched")
    header = f"{title}  as of {board.as_of.isoformat()}  {fetched}"
    return BoardText(header, lines[0], rows, _sector_footnote(board.rows))


def build_sector_title(name: str, region: str) -> str:
    """Spell a sector's title, the same before its lists are read as after.

    Args:
        name: The sector's stored name.
        region: ISO 3166 alpha-2 code.

    Returns:
        ``name, region`` on one line without terminal control characters; Rich markup
        stays as literal characters.
    """
    return f"{one_line(name, _NAME_CHARS)}, {one_line(region, _SYMBOL_CHARS)}"


def build_detail_text(
    detail: SectorDetail, name: str, width: int = LINE_WIDTH
) -> DetailText:
    """Spell one sector's industries and largest companies.

    Args:
        detail: The lists of the sector's newest snapshot.
        name: The sector's name, as its row shows it.
        width: The width of a line.

    Returns:
        The text; the companies' lines are in the order of ``detail.companies``.
    """
    line_width = bounded_width(width)
    title = build_sector_title(name, detail.region)
    if detail.as_of is not None:
        title = f"{title}  as of {detail.as_of.isoformat()}"
    weights = [company.weight for company in detail.companies]
    footnote = _COMPANY_FOOTNOTE if detail.companies else ""
    return DetailText(
        title=title,
        industries=_industries(detail.industries, line_width),
        table=_company_table(detail, line_width - CURSOR_WIDTH),
        footnote=_joined(footnote, over_footnote(weights)),
    )


def _joined(*notes: str) -> str:
    return "; ".join(note for note in notes if note)


def _figure(value: float | None, places: int) -> str:
    if value is None or not math.isfinite(value):
        return NO_VALUE
    return f"{value:,.{places}f}"


def _move(value: float | None, places: int, suffix: str = "") -> str:
    if value is None or not math.isfinite(value):
        return NO_VALUE
    return f"{signed_figure(value, places, ',')}{suffix}"


def _places(price: float | None) -> int:
    if price is None or abs(price) >= _TWO_PLACES_FROM:
        return _TWO_PLACES
    return significant_places(price)


def _quote_columns(quotes: Sequence[QuoteRow]) -> tuple[Column, ...]:
    places = tuple(_places(quote.price) for quote in quotes)
    pairs = tuple(zip(quotes, places, strict=True))
    return (
        Column("name", tuple(q.name or q.symbol for q in quotes), flexible=True),
        Column("price", tuple(_figure(q.price, p) for q, p in pairs), right=True),
        Column("chg", tuple(_move(q.change, p) for q, p in pairs), right=True),
        Column(
            "chg %",
            tuple(_move(q.change_percent, _TWO_PLACES, "%") for q in quotes),
            right=True,
        ),
        Column("state", tuple(_word(q.state, _STATE_CHARS) for q in quotes)),
    )


def _word(text: str | None, limit: int) -> str:
    return one_line(text, limit) if text else NO_VALUE


def _market_title(quote: QuoteRow, board: QuoteBoard, now: dt.datetime) -> str:
    name = _MARKET_NAMES.get(quote.market) or one_line(quote.market, _MARKET_CHARS)
    stamps = [
        row.updated_at
        for row in board.rows
        if row.market == quote.market and row.updated_at is not None
    ]
    note = stale_note(max(stamps, default=None), Domain.WEEKLY, now)
    title = f"{name}  as of {quote.as_of.isoformat()}"
    return f"{title}  {note}" if note else title


def _sector_columns(sectors: Sequence[SectorRow]) -> tuple[Column, ...]:
    columns = [Column("sector", tuple(s.name for s in sectors), flexible=True)]
    weights = [sector.market_weight for sector in sectors]
    if any(weight is not None for weight in weights):
        columns.append(Column("weight", share_cells(weights), right=True))
    counts = [sector.companies_count for sector in sectors]
    if any(count is not None for count in counts):
        cells = tuple(NO_VALUE if n is None else f"{n:,}" for n in counts)
        columns.append(Column("companies", cells, right=True))
    return tuple(columns)


def _sector_footnote(sectors: Sequence[SectorRow]) -> str:
    weights = [sector.market_weight for sector in sectors]
    if all(weight is None for weight in weights):
        return ""
    return _joined(_WEIGHT_FOOTNOTE, over_footnote(weights))


def _lag_note(sector: SectorRow, newest: dt.date, now: dt.datetime) -> str:
    if sector.as_of >= newest:
        return ""
    stale = stale_note(sector.updated_at, Domain.WEEKLY, now)
    note = f"as of {sector.as_of.isoformat()}"
    return f"{note}  {stale}" if stale else note


def _industries(names: Sequence[str], width: int) -> str:
    if not names:
        return _NO_INDUSTRIES
    listed = ", ".join(one_line(name, _NAME_CHARS) for name in names)
    return "\n".join(wrap_text(f"Industries ({len(names)}): {listed}", width))


def _company_table(detail: SectorDetail, width: int) -> str:
    companies = detail.companies
    if not companies:
        return _NO_COMPANIES
    columns = (
        Column("symbol", tuple(one_line(c.symbol, _SYMBOL_CHARS) for c in companies)),
        Column("name", tuple(c.name for c in companies), flexible=True),
        Column("weight", share_cells([c.weight for c in companies]), right=True),
        Column("rating", tuple(_word(c.rating, _RATING_CHARS) for c in companies)),
    )
    return "\n".join(table_lines(columns, width))
