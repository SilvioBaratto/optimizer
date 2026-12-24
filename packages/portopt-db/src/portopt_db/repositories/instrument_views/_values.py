"""Value conversions shared by the instrument-screen readers."""

from __future__ import annotations

import math
from decimal import Decimal


def to_decimal(value: float | int | None) -> Decimal | None:
    """Convert a stored number to a ``Decimal`` for a screen's result type.

    The conversion goes through ``str`` so 0.1 stays 0.1 instead of its binary
    expansion, and a stored ``Decimal`` keeps its digits.

    Args:
        value: The number as the column returned it, or ``None`` for a missing one.

    Returns:
        The number as a ``Decimal``, or ``None`` when it is missing or not finite, so
        no screen has to render ``nan`` or ``inf``.
    """
    if value is None or (isinstance(value, float) and not math.isfinite(value)):
        return None
    return Decimal(str(value))


def to_float(value: Decimal | float | int | None) -> float | None:
    """Convert a stored number to a ``float`` for a screen's result type.

    Args:
        value: The number as the column returned it, or ``None`` for a missing one.

    Returns:
        The number as a ``float``, or ``None`` when it is missing or not finite
        (PostgreSQL's ``numeric`` can hold ``NaN``), so no screen has to render
        ``nan`` or ``inf``.
    """
    if value is None:
        return None
    number = float(value)
    return number if math.isfinite(number) else None
