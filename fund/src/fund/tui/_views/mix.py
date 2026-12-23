"""The MIX screen: an ETF's asset, sector, valuation and bond mix.

``ExposureView`` is an :class:`~fund.tui._views.etf_screen.EtfScreen`, so it follows the
linked ticker, stays on the fund it drew while a share is linked and says why it has
nothing to show. It adds one read, ``observe.instrument_mix``, and the drawing of the
answer: a pinned header over a scrolling body of the dated sections, of which an empty
one takes no room.

The text of every section is made by :mod:`fund.tui._views.mix_model`; this module only
puts it into widgets. At module scope it imports Textual, the stdlib, the pure modules
and the agent-stack-free ``fund.observe``, so ``import fund.tui.app`` stays light.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, ClassVar

from textual.app import ComposeResult
from textual.containers import VerticalScroll
from textual.widgets import Static

from fund import observe
from fund.tui._views.etf_screen import EtfScreen, fund_content
from fund.tui._views.mix_model import build_mix_text, is_blank_mix
from fund.tui._views.table_widgets import set_line

if TYPE_CHECKING:
    from portopt_db.etf_views import MixView
    from sqlalchemy.orm import Session

__all__ = ["ExposureView"]

_HEADER_ID = "mix-header"
_SCROLL_ID = "mix-scroll"
_SECTION_IDS = ("mix-assets", "mix-sectors", "mix-valuation", "mix-bonds")


class ExposureView(EtfScreen):
    """What the linked ETF is made of, each part under the date it was stored.

    At 80 columns the body can be taller than the panel, so it scrolls with the mouse
    wheel and the arrow, page, home and end keys; another fund starts at the top.
    """

    BODY_SCROLL_ID = _SCROLL_ID
    what: ClassVar[str] = "exposure data"
    blank_what: ClassVar[str] = "exposure figures"

    DEFAULT_CSS = f"""
    ExposureView #{_HEADER_ID} {{ height: auto; text-style: bold; }}
    ExposureView #{_SCROLL_ID} {{ height: 1fr; }}
    ExposureView #{_SCROLL_ID} Static {{ height: auto; }}
    """

    def compose_fund(self) -> ComposeResult:
        """Yield the header and the scrolling body of sections."""
        yield Static("", id=_HEADER_ID, markup=False)
        with VerticalScroll(id=_SCROLL_ID, can_focus=False):
            for section_id in _SECTION_IDS:
                yield Static("", id=section_id, markup=False)

    def fetch(
        self, session: Session, symbol: str
    ) -> observe.InstrumentRead[observe.EtfRead[MixView]]:
        """Read what one listing is made of, on a worker thread.

        Args:
            session: A short read-only session, rolled back by the caller.
            symbol: The Yahoo symbol to read, spelled as stored.

        Returns:
            The mix read; its content is ``None`` for a listing that is not an ETF or a
            fund with nothing of the mix stored.
        """
        return observe.instrument_mix(session, symbol)

    def is_blank(self, content: MixView) -> bool:
        """Say whether no section of a stored mix would be shown.

        Args:
            content: The fund's mix.
        """
        return is_blank_mix(content)

    def draw(self, result: observe.InstrumentRead[Any]) -> None:
        """Draw the sections of a fund's mix.

        Args:
            result: The read of the linked listing; its view holds the mix.
        """
        mix: MixView = fund_content(result)
        text = build_mix_text(self.fund_symbol, result.name, mix, self._now())
        self.query_one(f"#{_HEADER_ID}", Static).update(text.header)
        sections = (text.assets, text.sectors, text.valuation, text.bonds)
        for section_id, section in zip(_SECTION_IDS, sections, strict=True):
            set_line(self.query_one(f"#{section_id}", Static), section)
