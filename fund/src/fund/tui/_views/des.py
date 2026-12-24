"""The DES screen: one listing's stored profile in a header and its blocks.

``DesView`` is an :class:`~fund.tui._views.instrument_view.InstrumentView`, so the
sentences for no link, an unknown symbol, a delisted listing and a failed read, the
``Reload`` control and the rule that a read starts only for a symbol it has not read are
the base's. It adds the read ``observe.instrument_profile``, and for a fund also
``observe.instrument_facts``, and the drawing of the answer: a pinned header (symbol,
name, exchange, currency, update stamp with its stale flag and age) over a scrolling
body of the identity, ETF facts (funds only), quote and valuation, ownership and risk,
and business summary blocks.

The text of every block is made by :mod:`fund.tui._views.des_model`; this module only
puts it into widgets. At module scope it imports Textual, the stdlib, the pure modules
and the agent-stack-free ``fund.observe``, so ``import fund.tui.app`` stays light.
"""

from __future__ import annotations

import dataclasses
from typing import TYPE_CHECKING, Any

from textual.app import ComposeResult
from textual.containers import VerticalScroll
from textual.widgets import Static

from fund import observe
from fund.tui._views.des_model import DesText, build_des_text
from fund.tui._views.instrument_text import is_fund, no_data
from fund.tui._views.instrument_view import InstrumentView

if TYPE_CHECKING:
    from portopt_db.etf_views import EtfFacts
    from portopt_db.instrument_views import ProfileView
    from sqlalchemy.orm import Session

__all__ = ["DesView"]

_HEADER_ID = "des-header"
_EMPTY_ID = "des-empty"
_SCROLL_ID = "des-scroll"
_IDENTITY_ID = "des-identity"
_ETF_ID = "des-etf"
_QUOTE_ID = "des-quote"
_OWNERSHIP_ID = "des-ownership"
_SUMMARY_ID = "des-summary"
_BODY_IDS = (_IDENTITY_ID, _ETF_ID, _QUOTE_ID, _OWNERSHIP_ID, _SUMMARY_ID)


@dataclasses.dataclass(frozen=True)
class _DesData:
    """What DES draws: the stored profile and, for a fund, its stored facts."""

    profile: ProfileView
    facts: EtfFacts | None


class DesView(InstrumentView):
    """The description of the linked listing: who it is, its quote and what it holds.

    A fund also shows its fees and size. The profile is read once for each symbol and
    again on ``Reload``. At 80 columns the body is taller than the panel, so it scrolls
    with the mouse wheel and the arrow, page, home and end keys; a new symbol starts at
    the top. A listing with no stored profile shows one sentence instead of the blocks,
    and a delisted one shows the data it has under the base's delisted line.
    """

    BODY_SCROLL_ID = _SCROLL_ID

    DEFAULT_CSS = f"""
    DesView #{_HEADER_ID} {{ height: auto; text-style: bold; }}
    DesView #{_EMPTY_ID} {{ height: auto; }}
    DesView #{_SCROLL_ID} {{ height: 1fr; }}
    DesView #{_SCROLL_ID} Static {{ height: auto; }}
    """

    def compose_content(self) -> ComposeResult:
        """Yield the header, the sentence for no profile and the scrolling body."""
        yield Static("", id=_HEADER_ID, markup=False)
        yield Static("", id=_EMPTY_ID, markup=False)
        with VerticalScroll(id=_SCROLL_ID, can_focus=False):
            for body_id in _BODY_IDS:
                yield Static("", id=body_id, markup=False)

    def read(self, session: Session, symbol: str) -> observe.InstrumentRead[_DesData]:
        """Read the stored profile of the linked listing, on a worker thread.

        Args:
            session: A short read-only session, rolled back by the caller.
            symbol: The linked symbol, exactly as handed over.

        Returns:
            The profile read with its view replaced by the profile and, for a fund,
            its facts; the view is ``None`` for a listing with no profile row. A share
            costs no fund read.
        """
        answer: observe.InstrumentRead[Any] = observe.instrument_profile(
            session, symbol
        )
        if answer.view is None:
            return answer
        described = _DesData(answer.view, _fund_facts(session, symbol, answer.view))
        return dataclasses.replace(answer, view=described)

    def paint(self, result: observe.InstrumentRead[Any]) -> None:
        """Draw the profile of a listing, or say that none is stored.

        Args:
            result: The read of the symbol on screen; its status is ``OK``, ``DELISTED``
                or ``NO_DATA``.
        """
        described = result.view
        if described is None:
            self._show_missing(result.symbol)
            self._settle_body_scroll(None)
            return
        text = build_des_text(
            result.symbol,
            result.name,
            described.profile,
            self._now(),
            described.facts,
        )
        self._show_profile(text)
        self._settle_body_scroll(result.symbol)

    def _show_profile(self, text: DesText) -> None:
        parts = (
            text.header,
            text.identity,
            text.etf,
            text.quote,
            text.ownership,
            text.summary,
        )
        for widget_id, part in zip((_HEADER_ID, *_BODY_IDS), parts, strict=True):
            self.query_one(f"#{widget_id}", Static).update(part)
        self.query_one(f"#{_ETF_ID}").display = bool(text.etf)
        self._set_blocks_shown(True)

    def _show_missing(self, symbol: str) -> None:
        self.query_one(f"#{_EMPTY_ID}", Static).update(no_data("profile", symbol))
        self._set_blocks_shown(False)

    def _set_blocks_shown(self, shown: bool) -> None:
        self.query_one(f"#{_HEADER_ID}").display = shown
        self.query_one(f"#{_SCROLL_ID}").display = shown
        self.query_one(f"#{_EMPTY_ID}").display = not shown


def _fund_facts(session: Session, symbol: str, profile: ProfileView) -> EtfFacts | None:
    if not is_fund(profile.instrument_type):
        return None
    answer = observe.instrument_facts(session, symbol).view
    return None if answer is None else answer.content
