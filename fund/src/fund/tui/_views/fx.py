"""The FX screen: the stored currency pairs, with a chart for each.

``FxView`` is a :class:`~fund.tui._views.series_board.SeriesBoard`, which owns the list,
its row cursor and the chart. It adds the two reads, ``observe.fx_pairs`` and
``observe.fx_history`` for the chosen pair; the text is made by
:mod:`fund.tui._views.fx_model`.

At module scope this imports the pure modules and the agent-stack-free ``fund.observe``,
so ``import fund.tui.app`` stays light.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, ClassVar

from fund import observe
from fund.tui._views.fx_model import build_fx_text
from fund.tui._views.series_board import SeriesBoard

if TYPE_CHECKING:
    import datetime as dt

    from portopt_db.macro_views import SeriesPoint
    from sqlalchemy.orm import Session

    from fund.tui._views.board_model import BoardText

__all__ = ["FxView"]


class FxView(SeriesBoard):
    """The currency pairs with their latest rates, and the chart of a chosen one."""

    what: ClassVar[str] = "currency pairs"

    def read_board(self, session: Session) -> Any:
        """Read where each stored pair stands, on a worker thread.

        Args:
            session: A short read-only session, rolled back by the caller.

        Returns:
            The pairs.
        """
        return observe.fx_pairs(session)

    def board_text(self, content: Any, now: dt.datetime, width: int) -> BoardText:
        """Lay the pairs out as the list.

        Args:
            content: The pairs :meth:`read_board` returned.
            now: The current time.
            width: The width of a line.

        Returns:
            The text; no rows when no pair is stored.
        """
        return build_fx_text(content, now, width)

    def read_history(self, session: Session, key: str) -> tuple[SeriesPoint, ...]:
        """Read one pair's newest rates, on a worker thread.

        Args:
            session: A short read-only session, rolled back by the caller.
            key: The pair as ``BASE/QUOTE``, the codes as stored.

        Returns:
            The rates, base units per one quote unit, oldest first.
        """
        base, quote = key.split("/", 1)
        return observe.fx_history(session, base, quote)
