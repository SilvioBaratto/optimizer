"""The contract a cockpit view meets to follow the workspace's linked ticker.

The workspace holds one instrument ticker and hands it to every panel whose link flag
is on. A view opts in by defining ``set_ticker``; a view that does not is left alone, so
the ten original views need no change. The check is structural, so a view never has to
import this module.
"""

from __future__ import annotations

from typing import Protocol, runtime_checkable


@runtime_checkable
class TickerAware(Protocol):
    """A view that can point itself at one instrument.

    The workspace calls :meth:`set_ticker` while the view may be hidden, so an
    implementation should record the symbol and repaint on its next refresh rather than
    rely on being visible or focused.
    """

    def set_ticker(self, symbol: str | None) -> None:
        """Point the view at an instrument, or at none.

        Args:
            symbol: The instrument's upper-case ticker, already cleaned of control
                characters and clipped, or ``None`` when the workspace has no ticker.
        """
        ...
