"""In-memory macro readers for the observe and cockpit tests.

:class:`FakeMacroWorld` extends :class:`_etf_fakes.FakeEtfWorld` with a fake of each
Macro port (``EconomicReader`` and ``FxBoardReader``), so a test needs no database and a
cockpit test still has listings to open. A reader answers as the real one does when
nothing is stored: an empty tuple. :meth:`FakeMacroWorld.install` swaps the
``fund.readers`` factories for the fakes.

Each reader method is recorded, and can be made to fail, under its own name:
``economic_levels``, ``economic_history``, ``fx_pairs`` and ``fx_history``.

What it does not model: the read-only transaction, the statement limit, the row caps and
the ordering of the real readers; it serves whatever it was given.
"""

from __future__ import annotations

import datetime as dt
from collections.abc import Sequence
from typing import Any

import pytest
from _etf_fakes import FakeEtfWorld
from portopt_db.macro_views import PairLevel, SeriesLevel, SeriesPoint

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


class FakeMacroWorld(FakeEtfWorld):
    """Listings, plus what is stored of the economic series and currency rates.

    Attributes:
        levels: The level by series id; a series without one has nothing stored.
        series_points: The observations by series id.
        series_asked: The ids of every ``levels`` read, in order.
        pairs: The stored pairs.
        pair_points: The rates by base and quote code.
    """

    def __init__(self) -> None:
        """Start with no listings and nothing stored."""
        super().__init__()
        self.levels: dict[str, SeriesLevel] = {}
        self.series_points: dict[str, tuple[SeriesPoint, ...]] = {}
        self.series_asked: list[tuple[str, ...]] = []
        self.pairs: tuple[PairLevel, ...] = ()
        self.pair_points: dict[tuple[str, str], tuple[SeriesPoint, ...]] = {}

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
