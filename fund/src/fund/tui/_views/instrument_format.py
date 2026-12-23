"""How the instrument screens spell a number: its scale, its currency and its unit.

A statement table stamps one currency on every row, although a share count, a ratio or a
tax rate is not money, so the unit of a line decides the spelling and only money and
per-share figures name a currency. Nothing is converted between currencies: the label is
the one the stored table carries, with a minor unit such as ``GBp`` spelled in words.
A currency code is stored text, so it loses its control characters here, where every
label is made.

This module imports only the standard library and ``fund.text_safety`` (itself standard
library only).
"""

from __future__ import annotations

import math
from collections.abc import Callable
from decimal import ROUND_HALF_UP, Context, Decimal
from enum import Enum

from fund.text_safety import strip_control

__all__ = ["UnitKind", "currency_label", "format_value", "major_unit"]


class UnitKind(str, Enum):
    """What a stored figure measures, which decides how it is spelled.

    Attributes:
        MONEY: An amount in whole currency units, scaled to K, M, B or T.
        PER_SHARE: An amount per share, two decimals and the currency, never scaled.
        COUNT: A number of things (shares), scaled like money but with no currency.
        RATIO: A dimensionless multiple (a P/E), two decimals.
        PERCENT: A stored fraction, where 0.15 is 15.0%.
        PERCENT_FINE: A stored fraction small enough to need two decimals, such as a
            fee, where 0.0022 is 0.22%.
        PERCENT_TRIMMED: A stored fraction whose zero decimal is dropped, where 7.5 is
            750% and 0.034 is 3.4%.
        PERCENT_POINTS: A value already in percent, where 6.74 is 6.7%.
        UNKNOWN: A line the catalogue does not list, shown as the plain number.
    """

    MONEY = "money"
    PER_SHARE = "per_share"
    COUNT = "count"
    RATIO = "ratio"
    PERCENT = "percent"
    PERCENT_FINE = "percent_fine"
    PERCENT_TRIMMED = "percent_trimmed"
    PERCENT_POINTS = "percent_points"
    UNKNOWN = "unknown"


_NO_VALUE = "-"

# A float reaches 309 integer digits, and quantizing needs that many plus the decimals;
# the default 28 would raise on an absurd stored value instead of printing it. A decimal
# beyond a float's range is shown as missing (see _finite), so 400 digits suffice.
_CONTEXT = Context(prec=400, rounding=ROUND_HALF_UP)
_LARGEST_ADJUSTED = 308
_SCALE_LETTERS = ("", "K", "M", "B", "T")
_LAST_SCALE = len(_SCALE_LETTERS) - 1
_DIGITS_PER_SCALE = 3
_NEXT_SCALE_AT = Decimal(10**_DIGITS_PER_SCALE)
_WHOLE = Decimal(1)
_ONE_DECIMAL = Decimal("0.1")
_TWO_DECIMALS = Decimal("0.01")
_PERCENT_FACTOR = Decimal(100)

# Yahoo quotes some listings in a minor unit; the stored statements use the major one.
_MINOR_UNIT_WORDS = {"GBp": "pence", "GBX": "pence", "ZAc": "cents"}
_MAJOR_UNITS = {"GBp": "GBP", "GBX": "GBP", "ZAc": "ZAR", "ILA": "ILS"}


def currency_label(code: str | None) -> str:
    """Spell a currency as a label to print after a figure.

    Args:
        code: The currency as the table stores it (``USD``, ``GBp``), or ``None``.

    Returns:
        ``pence`` for ``GBp`` and ``GBX``, ``cents`` for ``ZAc``, any other code as
        given (never upper-cased), and an empty string for ``None``. Control characters
        are removed first and line breaks and tabs become one space, so a code made of
        nothing else is an empty string too.
    """
    if code is None:
        return ""
    plain = _plain_code(code)
    return _MINOR_UNIT_WORDS.get(plain, plain)


def major_unit(code: str | None) -> str | None:
    """Return the major currency of a code, for a figure stored in the major unit.

    Args:
        code: The currency a listing is quoted in, which can be a minor unit.

    Returns:
        ``GBP`` for ``GBp`` and ``GBX``, ``ZAR`` for ``ZAc``, ``ILS`` for ``ILA``, the
        code itself for any other, and ``None`` for ``None``. The code is cleaned as
        :func:`currency_label` cleans it.
    """
    if code is None:
        return None
    plain = _plain_code(code)
    return _MAJOR_UNITS.get(plain, plain)


def format_value(
    value: Decimal | float | int | None,
    kind: UnitKind,
    currency: str | None = None,
) -> str:
    """Spell one stored figure for its unit.

    Args:
        value: The figure, or ``None`` when it is not stored.
        kind: What the figure measures.
        currency: The currency label to print after money and per-share figures; other
            units never print one, and ``None`` prints none.

    Returns:
        ``-`` for ``None``, ``NaN`` and an infinity. Otherwise money and counts as
        ``114.5B USD`` and ``15.4B`` (K, M, B and T with one decimal, a figure below
        1,000 with up to two decimals and no letter), a per-share figure as
        ``6.42 USD``, a ratio as ``0.15``, a percent as ``15.0%`` (``0.22%`` for a fine
        one, ``750%`` for a trimmed one) and an unknown unit as the plain number.
    """
    number = _finite(value)
    if number is None:
        return _NO_VALUE
    return _SPELLERS[kind](number, currency)


def _plain_code(code: str) -> str:
    # Cleaned before any lookup: a minor unit that missed it would label a figure held
    # in the major unit as pence.
    return " ".join(strip_control(code).split())


def _finite(value: Decimal | float | int | None) -> Decimal | None:
    """Return the value as an exact decimal, or ``None`` when it has no finite value."""
    if value is None:
        return None
    if isinstance(value, float):
        # repr is the shortest text that round-trips, so 6.425 stays 6.425.
        return Decimal(repr(value)) if math.isfinite(value) else None
    number = Decimal(value)
    if not number.is_finite() or number.adjusted() > _LARGEST_ADJUSTED:
        return None
    return number


def _spelled(rounded: Decimal) -> str:
    """Spell a rounded figure; a value that rounded to zero never shows a minus sign."""
    return format(abs(rounded) if rounded == 0 else rounded, "f")


def _fixed(number: Decimal, places: Decimal) -> str:
    """Round half up to ``places`` and spell it, never as a negative zero."""
    return _spelled(_CONTEXT.quantize(number, places))


def _scaled(number: Decimal, whole_places: Decimal) -> str:
    """Spell ``number`` in K, M, B or T; a figure below 1,000 has no letter.

    Args:
        number: The figure.
        whole_places: The places of a figure below 1,000.
    """
    scale = min(max(number.adjusted() // _DIGITS_PER_SCALE, 0), _LAST_SCALE)
    shown = _rounded_at(number, scale, whole_places)
    # Rounding can carry into the next scale: 999,950 is 1.0M, never 1000.0K.
    if abs(shown) >= _NEXT_SCALE_AT and scale < _LAST_SCALE:
        scale += 1
        shown = _rounded_at(number, scale, whole_places)
    text = _spelled(shown)
    if scale == 0 and "." in text:
        text = text.rstrip("0").rstrip(".")
    return text + _SCALE_LETTERS[scale]


def _rounded_at(number: Decimal, scale: int, whole_places: Decimal) -> Decimal:
    """Divide by the scale's power of a thousand and round to the scale's places."""
    places = whole_places if scale == 0 else _ONE_DECIMAL
    shifted = number.scaleb(-_DIGITS_PER_SCALE * scale, _CONTEXT)
    return _CONTEXT.quantize(shifted, places)


def _with_currency(text: str, currency: str | None) -> str:
    label = currency_label(currency)
    return f"{text} {label}" if label else text


def _money(number: Decimal, currency: str | None) -> str:
    return _with_currency(_scaled(number, _TWO_DECIMALS), currency)


def _per_share(number: Decimal, currency: str | None) -> str:
    return _with_currency(_fixed(number, _TWO_DECIMALS), currency)


def _count(number: Decimal, _currency: str | None) -> str:
    return _scaled(number, _WHOLE)


def _ratio(number: Decimal, _currency: str | None) -> str:
    return _fixed(number, _TWO_DECIMALS)


def _percent(number: Decimal, _currency: str | None) -> str:
    return _fraction_as_percent(number, _ONE_DECIMAL)


def _percent_fine(number: Decimal, _currency: str | None) -> str:
    return _fraction_as_percent(number, _TWO_DECIMALS)


def _percent_trimmed(number: Decimal, currency: str | None) -> str:
    return _percent(number, currency).replace(".0%", "%")


def _fraction_as_percent(number: Decimal, places: Decimal) -> str:
    return _fixed(_CONTEXT.multiply(number, _PERCENT_FACTOR), places) + "%"


def _percent_points(number: Decimal, _currency: str | None) -> str:
    return _fixed(number, _ONE_DECIMAL) + "%"


def _plain(number: Decimal, _currency: str | None) -> str:
    if number == 0:
        return "0"
    return format(number.normalize(_CONTEXT), "f")


_SPELLERS: dict[UnitKind, Callable[[Decimal, str | None], str]] = {
    UnitKind.MONEY: _money,
    UnitKind.PER_SHARE: _per_share,
    UnitKind.COUNT: _count,
    UnitKind.RATIO: _ratio,
    UnitKind.PERCENT: _percent,
    UnitKind.PERCENT_FINE: _percent_fine,
    UnitKind.PERCENT_TRIMMED: _percent_trimmed,
    UnitKind.PERCENT_POINTS: _percent_points,
    UnitKind.UNKNOWN: _plain,
}
