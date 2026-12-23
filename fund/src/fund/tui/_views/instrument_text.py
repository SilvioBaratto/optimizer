"""The words of the instrument screens, and the one place their text is made safe.

A name, a summary, a firm name, a grade or a line item comes from the database and
nobody here wrote it, so it passes through :func:`safe` before it is drawn: terminal
escapes are removed and a long text is cut. Rich markup is left in the text as literal
characters; the widget layer draws it with markup interpretation off.

This imports only the standard library and ``fund.text_safety`` (itself standard
library only).
"""

from __future__ import annotations

import datetime as dt

from fund.text_safety import strip_control

__all__ = [
    "NO_LINK",
    "currency_not_stored",
    "delisted_banner",
    "fund_has_no_statements",
    "is_fund",
    "linked_not_an_etf",
    "no_data",
    "none_for",
    "none_stored_for",
    "not_an_etf",
    "safe",
    "unit_not_known",
    "unknown_symbol",
]

NO_LINK = "no instrument linked: link an instrument in the command bar (press /)"

_NOTHING_TO_SHOW = "-"
_ELLIPSIS = "…"
# Yahoo symbols are a few characters long; this bounds what a hostile stored symbol can
# stretch a sentence to.
_SYMBOL_CHARS = 32
_DATE_CHARS = 10
_FUND_TYPE = "ETF"
_FUND_NO_STATEMENTS = "funds report no statements here; see HOLD and MIX"


def safe(text: str | None, limit: int) -> str:
    """Make stored text fit a line and reach the screen as literal characters.

    Args:
        text: The stored text, or ``None``.
        limit: The most characters to show, the ellipsis included; a limit below 1
            reads as 1.

    Returns:
        The text with terminal control characters removed (line feeds and tabs stay as
        layout), cut to ``limit`` characters with one ``…`` last when it was cut, and
        ``-`` for ``None`` or a text with nothing left to show. Rich markup is not
        escaped: it comes back as the literal characters it is.
    """
    if text is None:
        return _NOTHING_TO_SHOW
    cleaned = strip_control(text)
    if not cleaned.strip():
        return _NOTHING_TO_SHOW
    if len(cleaned) <= limit:
        return cleaned
    return cleaned[: max(limit - len(_ELLIPSIS), 0)] + _ELLIPSIS


def unknown_symbol(symbol: str) -> str:
    """Say that no listing carries the symbol.

    Args:
        symbol: The symbol as the user gave it.
    """
    return (
        f"{safe(symbol, _SYMBOL_CHARS)}: no listing carries this symbol; "
        "spell it as Yahoo does, for example ENI.MI"
    )


def delisted_banner(symbol: str, delisted_at: dt.date | None) -> str:
    """Say that a listing is delisted and that its stored data is still shown.

    Args:
        symbol: The listing's Yahoo symbol.
        delisted_at: The delisting date, or ``None`` when it was not recorded.
    """
    when = ""
    if delisted_at is not None:
        when = f" on {safe(delisted_at.isoformat(), _DATE_CHARS)}"
    return (
        f"{safe(symbol, _SYMBOL_CHARS)}: delisted{when}; showing what was last stored"
    )


def no_data(what: str, symbol: str) -> str:
    """Say that nothing of one kind is stored for an active listing.

    Args:
        what: A plain noun phrase chosen by the screen, such as ``analyst ratings``.
        symbol: The listing's Yahoo symbol.
    """
    return f"{safe(symbol, _SYMBOL_CHARS)}: no {what} stored"


def is_fund(instrument_type: str | None) -> bool:
    """Say whether a profile's instrument type is a fund, which reports no statements.

    Args:
        instrument_type: The profile's ``STOCK`` or ``ETF``, or ``None`` when it was not
            read or is not stored.

    Returns:
        ``True`` for an ETF in any case, ``False`` for any other type and for ``None``.
    """
    return (instrument_type or "").upper() == _FUND_TYPE


def fund_has_no_statements(symbol: str) -> str:
    """Say that a fund has no statements and which screens describe it instead.

    Args:
        symbol: The fund's Yahoo symbol.
    """
    return f"{safe(symbol, _SYMBOL_CHARS)}: {_FUND_NO_STATEMENTS}"


def not_an_etf(symbol: str, code: str, what: str) -> str:
    """Say that a screen of funds has nothing to show for a listing that is no fund.

    Args:
        symbol: The listing's Yahoo symbol.
        code: The screen's code, such as ``HOLD``.
        what: A plain noun phrase for what the screen shows, such as ``holdings``.
    """
    return f"{safe(symbol, _SYMBOL_CHARS)} is not an ETF; {code} shows {what}."


def none_stored_for(what: str, symbol: str) -> str:
    """Say that a fund has nothing of one kind stored.

    Args:
        what: A plain noun phrase chosen by the screen, such as ``holdings``.
        symbol: The fund's Yahoo symbol.
    """
    return f"no {what} stored for {safe(symbol, _SYMBOL_CHARS)}"


def none_for(what: str, symbol: str) -> str:
    """Say that a fund has none of one kind to show, though something is stored.

    Args:
        what: A plain noun phrase chosen by the screen, such as ``exposure figures``.
        symbol: The fund's Yahoo symbol.
    """
    return f"no {what} for {safe(symbol, _SYMBOL_CHARS)}"


def linked_not_an_etf(symbol: str) -> str:
    """Note that the linked listing is not the fund on screen, because it is no fund.

    Args:
        symbol: The linked listing's Yahoo symbol.
    """
    return f"linked: {safe(symbol, _SYMBOL_CHARS)} is not an ETF"


def currency_not_stored() -> str:
    """Return the note for a table that has no currency column."""
    return "currency not stored"


def unit_not_known() -> str:
    """Return the note for a line item the catalogue does not list."""
    return "unit not known"
