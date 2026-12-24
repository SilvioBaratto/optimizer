"""The ECO screen: the stored economic series, grouped, with a chart for each.

``EcoView`` is a :class:`~fund.tui._views.series_board.SeriesBoard`, which owns the
list, its row cursor and the chart. It adds the two reads, ``observe.economic_levels``
for every series of ``eco_catalogue`` and ``observe.economic_history`` for the chosen
one; the text is made by :mod:`fund.tui._views.eco_model`.

At module scope this imports the pure modules and the agent-stack-free ``fund.observe``,
so ``import fund.tui.app`` stays light.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, ClassVar

from fund import observe
from fund.tui._views.eco_catalogue import SERIES
from fund.tui._views.eco_model import build_eco_text
from fund.tui._views.series_board import SeriesBoard

if TYPE_CHECKING:
    import datetime as dt

    from portopt_db.macro_views import SeriesPoint
    from sqlalchemy.orm import Session

    from fund.tui._views.board_model import BoardText

__all__ = ["EcoView"]


class EcoView(SeriesBoard):
    """The economic series with their latest values, and the chart of a chosen one."""

    what: ClassVar[str] = "economic series"

    def read_board(self, session: Session) -> Any:
        """Read where each series of the catalogue stands, on a worker thread.

        Args:
            session: A short read-only session, rolled back by the caller.

        Returns:
            The level of each series that has a value.
        """
        return observe.economic_levels(session, [info.series_id for info in SERIES])

    def board_text(self, content: Any, now: dt.datetime, width: int) -> BoardText:
        """Lay the levels out as the grouped list.

        Args:
            content: The levels :meth:`read_board` returned.
            now: The current time.
            width: The width of a line.

        Returns:
            The text; no rows when no series has a value.
        """
        return build_eco_text(content, now, width)

    def read_history(self, session: Session, key: str) -> tuple[SeriesPoint, ...]:
        """Read one series' newest observations, on a worker thread.

        Args:
            session: A short read-only session, rolled back by the caller.
            key: The series id.

        Returns:
            The observations, oldest first.
        """
        return observe.economic_history(session, key)
