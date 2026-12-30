"""What the tests of CORR share: names that move in sectors and the screen's readers.

Twelve names follow one of three independent factors closely, so the grouping tree has
three clear groups. ``TWIN`` is a second listing of ``BNK1``, ``FLAT`` never moves and
``YNG`` is too young to share 20 days with the others.
"""

from __future__ import annotations

import datetime as dt
from typing import Any

import numpy as np
import pandas as pd
from _list_helpers import OTHER, PID, TODAY, message, shows
from _workspace_helpers import open_view, waited_until
from test_observe_analysis import _listing, _mandate
from textual.pilot import Pilot
from textual.widgets import Static

from fund.tui._views.corr import CorrelationView
from fund.tui._views.tree_heatmap import TreeHeatmap
from fund.tui.app import ShellApp

BANKS = ("BNK1", "BNK2", "BNK3", "BNK4")
TECH = ("TEC1", "TEC2", "TEC3", "TEC4")
UTILITIES = ("UTL1", "UTL2", "UTL3", "UTL4")
SECTORS = (BANKS, TECH, UTILITIES)
TWELVE = (*BANKS, *TECH, *UTILITIES)
MARKUP = "[red]Z"
DAYS = 200
_YOUNG_DAYS = 10
_FACTOR_SCALE, _OWN_SCALE = 0.01, 0.003


def _closes(returns: np.ndarray) -> dict[dt.date, float]:
    calendar = pd.bdate_range(end=TODAY, periods=len(returns))
    closes = 100.0 * np.cumprod(1.0 + returns)
    return {
        day.date(): float(close) for day, close in zip(calendar, closes, strict=True)
    }


def _series() -> dict[str, dict[dt.date, float]]:
    draws = np.random.default_rng(7)
    factors = draws.normal(0.0, _FACTOR_SCALE, (len(SECTORS), DAYS))
    returns = {
        name: factors[at] + draws.normal(0.0, _OWN_SCALE, DAYS)
        for at, sector in enumerate(SECTORS)
        for name in sector
    }
    series = {name: _closes(values) for name, values in returns.items()}
    series["TWIN"] = series["BNK1"]
    series[MARKUP] = _closes(-returns["BNK2"])
    series["FLAT"] = _closes(np.zeros(DAYS))
    series["YNG"] = _closes(draws.normal(0.0, _FACTOR_SCALE, _YOUNG_DAYS))
    return series


def seeded(env: Any) -> Any:
    """Add the listings and two portfolios with a mandate to a shell environment."""
    with env.get_session() as session:
        for ticker, closes in _series().items():
            _listing(session, ticker, closes)
        _mandate(session, PID)
        _mandate(session, OTHER)
        session.commit()
    return env


def _text(view: CorrelationView, selector: str) -> str:
    widget = view.query_one(selector, Static)
    return str(widget.render()) if widget.display else ""


def settings(view: CorrelationView) -> str:
    """The line of the figure, the similarity and the grouping."""
    return _text(view, "#corr-settings") if view.body_shown else ""


def notes(view: CorrelationView) -> str:
    """The lines about greyed methods, names without movement and an open group."""
    if not view.body_shown:
        return ""
    found = (_text(view, "#corr-notes"), _text(view, "#corr-group"))
    return "\n".join(line for line in found if line)


def readout(view: CorrelationView) -> str:
    """The line about the chosen cell."""
    return _text(view, "#corr-readout") if view.body_shown else ""


def heatmap(view: CorrelationView) -> TreeHeatmap:
    """The heatmap widget."""
    return view.query_one(TreeHeatmap)


def grid(view: CorrelationView) -> str:
    """The heatmap on screen, or nothing while the body is hidden."""
    return str(heatmap(view).render()) if view.body_shown else ""


def rows(view: CorrelationView) -> list[str]:
    """The lines of the heatmap under the column marks."""
    return grid(view).splitlines()[1:]


def labels(view: CorrelationView) -> list[str]:
    """The first ticker of each row."""
    found = []
    for line in rows(view):
        words = line.replace("▸", " ").split()
        found.append(next(w for w in words if w.strip("┌┐└┘├┤┬┴┼─│")))
    return found


async def open_corr(app: ShellApp, pilot: Pilot) -> CorrelationView:
    """Open CORR."""
    view = await open_view(app, "corr", pilot)
    assert isinstance(view, CorrelationView)
    return view


def settled(view: CorrelationView) -> bool:
    """Whether the figures shown are those of the count the layout was measured for."""
    return view._room is not None and view._analysis() is not None


async def drawn(app: ShellApp, pilot: Pilot, ticker: str) -> CorrelationView:
    """Open CORR and wait until the settled heatmap names ``ticker``.

    The first drawing of a small screen is made again for the rows its layout leaves,
    and a key pressed in between would find no heatmap.
    """
    view = await open_corr(app, pilot)
    await until(
        pilot,
        lambda: settled(view) and ticker in grid(view),
        f"a settled heatmap with {ticker!r}",
    )
    return view


async def says(pilot: Pilot, view: CorrelationView, words: str) -> None:
    """Wait until the sentence about what is missing holds ``words``."""
    await shows(pilot, lambda: message(view), words)


async def until(pilot: Pilot, reached: Any, what: str) -> None:
    """Wait until ``reached`` is true."""
    await waited_until(pilot, reached, what)
