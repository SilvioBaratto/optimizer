"""The text of the DES screen: a stored profile turned into labelled lines.

:func:`build_des_text` spells every figure of a ``ProfileView`` for its unit and lays
the header and the blocks out as plain text lines that never outgrow
:data:`LINE_WIDTH`. A block is a label/value grid, so the view only has to draw the
strings and every rule about units, missing values and widths is tested without a
terminal.

Text that came from the database passes through ``instrument_text.safe`` before it is
laid out; Rich markup is left in as literal characters and the widget layer draws the
lines with markup interpretation off.

This module imports only the standard library and the pure instrument modules, never
Textual.
"""

from __future__ import annotations

import datetime as dt
import textwrap
from dataclasses import dataclass
from decimal import Decimal
from typing import TYPE_CHECKING

from fund.tui._views.anr_actions import one_line
from fund.tui._views.instrument_format import (
    UnitKind,
    currency_label,
    format_value,
    major_unit,
)
from fund.tui._views.instrument_fresh import Domain, age_text, day_start, freshness
from fund.tui._views.instrument_text import (
    currency_not_stored,
    is_fund,
    no_data,
    safe,
)

if TYPE_CHECKING:
    from collections.abc import Sequence

    from portopt_db.etf_views import EtfFacts
    from portopt_db.instrument_views import ProfileView

__all__ = [
    "CELL_WIDTH",
    "GUTTER",
    "LABEL_WIDTH",
    "LINE_WIDTH",
    "SUMMARY_CHARS",
    "DesText",
    "build_des_text",
]

# The view of an 80-column terminal is 78 wide and its scroll bar takes two.
LINE_WIDTH = 76
GUTTER = 2
CELL_WIDTH = (LINE_WIDTH - GUTTER) // 2
LABEL_WIDTH = 17
# Yahoo's own summaries run to a few thousand characters; this bounds a stored one.
SUMMARY_CHARS = 6000

_NO_VALUE = "-"
_ISIN_NOT_STORED = "not stored"
_RULE = "─"
_HEADER_WORDS = "DES"
_HEADER_SEPARATOR = "  "
_QUOTE_TITLE = "Quote and valuation"
_FACTS_TITLE = "ETF facts"
# Yahoo's symbols, exchange codes and currency codes are a few characters long.
_SYMBOL_CHARS = 16
_EXCHANGE_CHARS = 8
_CURRENCY_CHARS = 8
_RISK_SCALE = 10
_OWNERSHIP_TITLE = f"Ownership and risk (scores 1 low to {_RISK_SCALE} high)"

Cell = tuple[str, str]
Figure = Decimal | float | int | None


@dataclass(frozen=True)
class DesText:
    """The lines of the DES screen, one string for each part.

    Attributes:
        header: The identity header: symbol, name, exchange, currency, update stamp
            with the stale flag and the age, on one line; the name goes on a second
            line when it does not fit the first.
        identity: The identity block: a rule, then one label/value row per field.
        etf: The fund's fees and size, one label/value row per fact; empty for a share.
        quote: The quote and valuation block, two cells to a row.
        ownership: The ownership and risk block, two cells to a row.
        summary: The business summary, or the fund's description when there is no
            summary, wrapped to :data:`LINE_WIDTH`, under its rule.
    """

    header: str
    identity: str
    etf: str
    quote: str
    ownership: str
    summary: str


def build_des_text(
    symbol: str,
    name: str | None,
    profile: ProfileView,
    now: dt.datetime,
    facts: EtfFacts | None = None,
) -> DesText:
    """Lay one stored profile out as the lines of the DES screen.

    Args:
        symbol: The Yahoo symbol the screen was asked for, as given.
        name: The listing's name, the profile's full name when it has one.
        profile: The stored profile; a field that is not stored prints ``-``.
        now: The current time the age of the profile and of the facts is measured
            against.
        facts: The fund's stored facts; ``None`` for a share, and for a fund with none
            stored, which the facts block then says.

    Returns:
        The header and the blocks. No line is longer than :data:`LINE_WIDTH`; a
        database text that does not fit is cut with an ellipsis.
    """
    return DesText(
        header=_header(symbol, name, profile, now),
        identity=_identity(profile),
        etf=_fund_block(symbol, profile, facts, now),
        quote=_titled(_quote_title(profile), _quote_rows(profile)),
        ownership=_titled(_OWNERSHIP_TITLE, _ownership_rows(profile)),
        summary=_summary(profile, facts),
    )


def _header(
    symbol: str, name: str | None, profile: ProfileView, now: dt.datetime
) -> str:
    lead = f"{_HEADER_WORDS} {safe(symbol, _SYMBOL_CHARS)}"
    rest = (
        safe(profile.exchange, _EXCHANGE_CHARS),
        _header_currency(profile.currency),
        _stamp(profile.updated_at, now),
    )
    shown_name = safe(name, LINE_WIDTH)
    inline = _pack((lead, shown_name, *rest))
    if len(inline) == 1:
        return inline[0]
    # The name is the only part of unbounded length. Cutting it to fit the line cost the
    # reader the company's identity, so it takes a line of its own instead.
    return "\n".join((*_pack((lead, *rest)), shown_name))


def _pack(parts: Sequence[str]) -> list[str]:
    """Join parts with the header separator, starting a line where one would overflow.

    A line breaks between parts, never inside one, so the stale flag and the age of the
    stamp are never cut off however long the symbol or the exchange code is.
    """
    lines: list[str] = []
    for part in parts:
        if lines and len(lines[-1]) + len(_HEADER_SEPARATOR) + len(part) <= LINE_WIDTH:
            lines[-1] = f"{lines[-1]}{_HEADER_SEPARATOR}{part}"
        else:
            lines.append(part)
    return lines


def _header_currency(currency: str | None) -> str:
    label = currency_label(currency)
    return safe(label, _CURRENCY_CHARS) if label else currency_not_stored()


def _stamp(updated_at: dt.datetime | None, now: dt.datetime) -> str:
    day = _NO_VALUE if updated_at is None else updated_at.date().isoformat()
    state = _age_state(updated_at, Domain.DAILY, now)
    return f"updated {day}{_HEADER_SEPARATOR}{state}"


def _age_state(stamp: dt.datetime | None, domain: Domain, now: dt.datetime) -> str:
    seen = freshness(stamp, domain, now)
    age = f"age {age_text(seen.age)}"
    return f"stale, {age}" if seen.stale else age


def _fund_block(
    symbol: str, profile: ProfileView, facts: EtfFacts | None, now: dt.datetime
) -> str:
    if not is_fund(profile.instrument_type):
        return ""
    if facts is None:
        return _titled(_FACTS_TITLE, [no_data(_FACTS_TITLE, symbol)])
    return _titled(_FACTS_TITLE, _fund_rows(facts, now))


def _fund_rows(facts: EtfFacts, now: dt.datetime) -> list[str]:
    room = LINE_WIDTH - LABEL_WIDTH
    # Folded before the cut: a stored line break or tab would break the row.
    stored = [
        ("Family", facts.fund_family),
        ("Category", facts.category),
        ("Legal type", facts.legal_type),
    ]
    # Not folded: the double space before a note is part of the layout.
    spelled = [
        ("Expense ratio", _yearly_fee(facts.expense_ratio)),
        ("Assets", _fund_money(facts.total_assets, UnitKind.MONEY, facts.currency)),
        (
            "NAV",
            _fund_money(facts.net_asset_value, UnitKind.PER_SHARE, facts.currency),
        ),
        ("Turnover", _spell(facts.turnover, UnitKind.PERCENT_TRIMMED)),
        ("As of", _fund_day(facts.as_of, now)),
    ]
    return [
        *(_row(label, one_line(value, room)) for label, value in stored),
        *(_row(label, safe(value, room)) for label, value in spelled),
    ]


def _yearly_fee(ratio: float | None) -> str:
    spelled = _spell(ratio, UnitKind.PERCENT_FINE)
    return spelled if spelled == _NO_VALUE else f"{spelled} a year"


def _fund_money(value: float | None, kind: UnitKind, currency: str | None) -> str:
    spelled = _spell(value, kind, currency)
    # A fund's reporting currency is often not stored; a bare figure must not pass for
    # one in the listing's currency.
    if spelled == _NO_VALUE or currency_label(currency):
        return spelled
    return f"{spelled}{_HEADER_SEPARATOR}{currency_not_stored()}"


def _fund_day(as_of: dt.date | None, now: dt.datetime) -> str:
    if as_of is None:
        return _NO_VALUE
    state = _age_state(day_start(as_of), Domain.WEEKLY, now)
    return f"{as_of.isoformat()}{_HEADER_SEPARATOR}{state}"


def _identity(profile: ProfileView) -> str:
    room = LINE_WIDTH - LABEL_WIDTH
    fields: list[Cell] = [
        ("Sector", safe(profile.sector, room)),
        ("Industry", safe(profile.industry, room)),
        ("Country", safe(profile.country, room)),
        ("ISIN", safe(profile.isin, room) if profile.isin else _ISIN_NOT_STORED),
        ("Employees", _count_with_commas(profile.employees)),
        ("Website", safe(profile.website, room)),
        ("Last FY ended", _day(profile.last_fiscal_year_end)),
    ]
    return _titled("Identity", [_row(label, value) for label, value in fields])


def _quote_title(profile: ProfileView) -> str:
    # Figures carry no unit when none is stored, so the title is where that is said.
    if currency_label(profile.currency):
        return _QUOTE_TITLE
    return f"{_QUOTE_TITLE} ({currency_not_stored()})"


def _quote_rows(profile: ProfileView) -> list[str]:
    return _grid(_quote_cells(profile), _valuation_cells(profile))


def _quote_cells(profile: ProfileView) -> list[Cell]:
    unit = profile.currency
    return [
        ("Price", _spell(profile.price, UnitKind.PER_SHARE, unit)),
        ("52-week low", _spell(profile.week52_low, UnitKind.PER_SHARE, unit)),
        ("52-week high", _spell(profile.week52_high, UnitKind.PER_SHARE, unit)),
        ("Dividend yield", _spell(profile.dividend_yield, UnitKind.PERCENT)),
        ("Ex-dividend", _day(profile.ex_dividend_date)),
        ("Gross margin", _spell(profile.gross_margin, UnitKind.PERCENT)),
        ("Operating margin", _spell(profile.operating_margin, UnitKind.PERCENT)),
        ("Profit margin", _spell(profile.profit_margin, UnitKind.PERCENT)),
    ]


def _valuation_cells(profile: ProfileView) -> list[Cell]:
    # A stock quoted in a minor unit (pence) is capitalised in the major one (pounds).
    unit = major_unit(profile.currency)
    return [
        ("Market cap", _spell(profile.market_cap, UnitKind.MONEY, unit)),
        ("Enterprise value", _spell(profile.enterprise_value, UnitKind.MONEY, unit)),
        ("Shares", _shares(profile)),
        ("Shares year ago", _spell(profile.shares_year_ago, UnitKind.COUNT)),
        ("Trailing P/E", _spell(profile.trailing_pe, UnitKind.RATIO)),
        ("Forward P/E", _spell(profile.forward_pe, UnitKind.RATIO)),
        ("Price to book", _spell(profile.price_to_book, UnitKind.RATIO)),
        ("Beta", _spell(profile.beta, UnitKind.RATIO)),
    ]


def _ownership_rows(profile: ProfileView) -> list[str]:
    holders = [
        ("Insiders", _spell(profile.insider_percent, UnitKind.PERCENT)),
        ("Institutions", _spell(profile.institution_percent, UnitKind.PERCENT)),
        ("Short shares", _spell(profile.short_shares, UnitKind.COUNT)),
        ("Days to cover", _spell(profile.short_ratio, UnitKind.RATIO)),
    ]
    risks = [
        ("Overall risk", _risk(profile.overall_risk)),
        ("Audit risk", _risk(profile.audit_risk)),
        ("Board risk", _risk(profile.board_risk)),
        ("Pay risk", _risk(profile.compensation_risk)),
        ("Rights risk", _risk(profile.shareholder_rights_risk)),
    ]
    return _grid(holders, risks)


def _summary(profile: ProfileView, facts: EtfFacts | None) -> str:
    stored = profile.summary
    if facts is not None and not (stored or "").strip():
        stored = facts.description
    text = safe(stored, SUMMARY_CHARS)
    lines: list[str] = []
    for paragraph in text.split("\n"):
        lines.extend(textwrap.wrap(paragraph, LINE_WIDTH) or [""])
    return _titled("Business summary", lines)


def _spell(value: Figure, kind: UnitKind, currency: str | None = None) -> str:
    return format_value(value, kind, currency)


def _shares(profile: ProfileView) -> str:
    count = _spell(profile.shares, UnitKind.COUNT)
    if profile.shares is None or profile.shares_date is None:
        return count
    return f"{count} ({profile.shares_date.isoformat()})"


def _risk(score: int | None) -> str:
    return _NO_VALUE if score is None else f"{score}/{_RISK_SCALE}"


def _count_with_commas(count: int | None) -> str:
    return _NO_VALUE if count is None else f"{count:,}"


def _day(day: dt.date | None) -> str:
    return _NO_VALUE if day is None else day.isoformat()


def _row(label: str, value: str) -> str:
    return f"{label:<{LABEL_WIDTH}}{value}"


def _cell(label: str, value: str) -> str:
    return _row(label, safe(value, CELL_WIDTH - LABEL_WIDTH))


def _grid(left: Sequence[Cell], right: Sequence[Cell]) -> list[str]:
    rows = []
    for at in range(max(len(left), len(right))):
        first = _cell(*left[at]) if at < len(left) else ""
        second = _cell(*right[at]) if at < len(right) else ""
        rows.append(f"{first:<{CELL_WIDTH}}{' ' * GUTTER}{second}".rstrip())
    return rows


def _titled(title: str, rows: Sequence[str]) -> str:
    rule = f"{_RULE} {title} ".ljust(LINE_WIDTH, _RULE)
    return "\n".join([rule, *rows])
