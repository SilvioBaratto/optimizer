"""Limits and types of the named instrument lists and the views typed on them.

Standard library only, so the screens' text models and the list store can use them
without loading pandas or skfolio.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from enum import Enum

__all__ = [
    "MAX_LIST_NAMES",
    "InstrumentList",
    "ListFull",
    "Relation",
    "Subject",
    "View",
    "ViewKind",
]

MAX_LIST_NAMES = 200


class ViewKind(str, Enum):
    """The figure a view is about."""

    RETURN = "return"
    VOLATILITY = "volatility"
    CORRELATION = "correlation"
    SKEW = "skew"
    KURTOSIS = "kurtosis"
    VALUE_AT_RISK = "value_at_risk"
    SHORTFALL = "shortfall"


class Relation(str, Enum):
    """How a view holds the figure to the value typed."""

    IS = "is"
    AT_LEAST = "at_least"
    AT_MOST = "at_most"


# Named for the state a caller handles, without the usual ``Error`` suffix.
class ListFull(ValueError):  # noqa: N818
    """A name was added to a list that already holds ``MAX_LIST_NAMES``."""


@dataclass(frozen=True)
class Subject:
    """What one side of a view is about.

    Attributes:
        name: A ticker, or a sector's name when ``is_sector``.
        is_sector: Whether ``name`` stands for every name of a sector.
    """

    name: str
    is_sector: bool = False


@dataclass(frozen=True)
class View:
    """One statement the user makes about a figure.

    Attributes:
        kind: The figure the view is about.
        subject: Whose figure it is.
        relation: Whether the figure is, is at least or is at most ``value``.
        value: The figure typed, or the multiple when ``times_current``.
        other: What ``subject`` is compared or correlated with; ``None`` for a view
            on ``subject`` alone.
        times_current: Whether ``value`` multiplies the figure as it stands without
            the view.
    """

    kind: ViewKind
    subject: Subject
    relation: Relation
    value: float
    other: Subject | None = None
    times_current: bool = False


@dataclass(frozen=True)
class InstrumentList:
    """A named set of instruments with the views typed on it.

    Attributes:
        name: The list's name, which is also how it is kept.
        tickers: The instruments, in the order they were added.
        views: The views kept with the list. A view may name a ticker the list no
            longer holds.
    """

    name: str
    tickers: tuple[str, ...]
    views: tuple[View, ...] = ()

    def adding(self, ticker: str) -> InstrumentList:
        """Return the list with ``ticker`` at its end.

        Args:
            ticker: The instrument to add; one already held changes nothing.

        Raises:
            ListFull: The list holds ``MAX_LIST_NAMES`` other names.
        """
        if ticker in self.tickers:
            return self
        if len(self.tickers) >= MAX_LIST_NAMES:
            raise ListFull(f"a list holds at most {MAX_LIST_NAMES} names")
        return replace(self, tickers=(*self.tickers, ticker))

    def removing(self, ticker: str) -> InstrumentList:
        """Return the list without ``ticker``, its views unchanged.

        Args:
            ticker: The instrument to remove; one not held changes nothing.
        """
        kept = tuple(held for held in self.tickers if held != ticker)
        return replace(self, tickers=kept)
