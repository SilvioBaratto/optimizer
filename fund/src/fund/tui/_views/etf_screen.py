"""The base of the screens of one fund: HOLD and MIX.

``EtfScreen`` is an :class:`~fund.tui._views.instrument_view.InstrumentView`, so the
sentences for no link, an unknown symbol, a delisted listing and a failed read, the
``Reload`` control and the rule that a read starts only for a symbol it has not read are
the base's. On top of it, a screen of a fund keeps the fund it last drew while a listing
that is not an ETF is linked, so that what a fund holds can be walked while DES or the
chart follows beside it. A note then names the linked listing, and the kept fund is read
again for it, so ``Reload`` still refreshes what is on screen. With no fund drawn yet
the screen says the listing is not an ETF, and a fund with nothing stored says so.

A screen supplies ``what``, the hooks ``compose_fund``, ``fetch`` and ``draw``, and
``is_blank`` with ``blank_what`` when stored content can still hold nothing to draw.

At module scope this imports Textual, the stdlib, the pure modules and the
agent-stack-free ``fund.observe``, so ``import fund.tui.app`` stays light.
"""

from __future__ import annotations

import dataclasses
from typing import TYPE_CHECKING, Any, ClassVar

from textual.app import ComposeResult
from textual.containers import Vertical
from textual.widgets import Static

from fund import observe
from fund.tui._views.instrument_text import (
    delisted_banner,
    is_fund,
    linked_not_an_etf,
    none_for,
    none_stored_for,
    not_an_etf,
)
from fund.tui._views.instrument_view import InstrumentView
from fund.tui._views.table_widgets import set_line

if TYPE_CHECKING:
    from sqlalchemy.orm import Session

__all__ = ["EtfScreen", "fund_content"]

_NOTE_ID = "etf-note"
_SENTENCE_ID = "etf-sentence"
_BODY_ID = "etf-body"


def fund_content(result: observe.InstrumentRead[Any]) -> Any:
    """Return what a read holds for its fund.

    Args:
        result: A read of :meth:`EtfScreen.fetch`.

    Returns:
        The stored content, or ``None`` when the read holds none.
    """
    view = result.view
    return None if view is None else view.content


def _kept_note(view: observe.EtfRead[Any], result: observe.InstrumentRead[Any]) -> str:
    """Note the linked listing, and the kept fund's delisting, over a kept fund."""
    if not view.kept_etf:
        return ""
    note = linked_not_an_etf(result.symbol)
    if result.delisted_at is None:
        return note
    return f"{note}\n{delisted_banner(view.kept_etf, result.delisted_at)}"


def _without_delisting(
    answer: observe.InstrumentRead[Any],
) -> observe.InstrumentRead[Any]:
    """Answer for a listing of which nothing stored is shown, delisted or not."""
    if answer.status is not observe.InstrumentStatus.DELISTED:
        return answer
    # The base's delisted banner says that what was last stored is being shown.
    return dataclasses.replace(answer, status=observe.InstrumentStatus.NO_DATA)


class EtfScreen(InstrumentView):
    """A screen of one fund's stored data that stays on it while a share is linked.

    Attributes:
        what: A plain noun phrase for what the screen shows, used in its sentences.
        blank_what: The noun phrase for a fund whose stored content holds nothing to
            draw, which ``is_blank`` decides.
        fund_symbol: The fund the screen last drew, which a subclass names in its
            header; empty before one was drawn.
    """

    what: ClassVar[str] = "fund data"
    blank_what: ClassVar[str] = "fund figures"

    DEFAULT_CSS = f"""
    EtfScreen #{_NOTE_ID} {{ height: auto; color: $warning; }}
    EtfScreen #{_SENTENCE_ID} {{ height: auto; }}
    EtfScreen #{_BODY_ID} {{ height: 1fr; }}
    """

    def __init__(self, view_key: str, view_title: str, **kwargs: Any) -> None:
        super().__init__(view_key, view_title, **kwargs)
        self.fund_symbol = ""
        self._drawn_for: str | None = None

    def compose_content(self) -> ComposeResult:
        """Yield the note, the sentence and the body the screen draws into."""
        yield Static("", id=_NOTE_ID, markup=False)
        yield Static("", id=_SENTENCE_ID, markup=False)
        with Vertical(id=_BODY_ID):
            yield from self.compose_fund()

    def compose_fund(self) -> ComposeResult:
        """Yield the widgets a fund is drawn into.

        Returns:
            The widgets, none by default.
        """
        return iter(())

    def fetch(self, session: Session, symbol: str) -> observe.InstrumentRead[Any]:
        """Read what the screen shows about one listing, on a worker thread.

        The rules of :meth:`~InstrumentView.read` hold: no DOM and no ``self.app``.

        Args:
            session: A short read-only session, rolled back by the caller.
            symbol: The Yahoo symbol to read, spelled as stored.

        Returns:
            The read, its view a :class:`~fund.observe.EtfRead`.

        Raises:
            NotImplementedError: A screen must supply it.
        """
        raise NotImplementedError

    def draw(self, result: observe.InstrumentRead[Any]) -> None:
        """Draw a fund that has something to show, on the event loop.

        :attr:`fund_symbol` already names the fund, which is not the read's symbol
        while another listing is linked.

        Args:
            result: The read of the linked listing; its view holds the fund's content.

        Raises:
            NotImplementedError: A screen must supply it.
        """
        raise NotImplementedError

    def is_blank(self, content: Any) -> bool:
        """Say whether stored content holds nothing the screen would draw.

        Args:
            content: The content of a fund's read.

        Returns:
            ``False`` unless a screen knows better.
        """
        return False

    @property
    def is_drawn(self) -> bool:
        """Whether a fund drawn for the linked listing is on screen."""
        return self._drawn_for is not None and self._drawn_for == self.shown_symbol

    def read(self, session: Session, symbol: str) -> observe.InstrumentRead[Any]:
        """Read the linked listing, or the kept fund when it is not an ETF.

        Args:
            session: A short read-only session, rolled back by the caller.
            symbol: The linked symbol, exactly as handed over.

        Returns:
            The read of the listing. For a listing that is not an ETF, once a fund was
            drawn, that fund's read under the linked symbol, with ``kept_etf`` naming
            it. Its status is ``OK``, while its name and delisting date stay the kept
            fund's. With no fund to keep, a delisted listing that is not an ETF reads
            as ``NO_DATA``.
        """
        answer = self.fetch(session, symbol)
        # An unknown symbol has no view, and the base says that itself.
        if answer.view is None or is_fund(answer.view.instrument_type):
            return answer
        kept = self.fetch(session, self.fund_symbol) if self.fund_symbol else None
        if kept is None or kept.view is None or not is_fund(kept.view.instrument_type):
            return _without_delisting(answer)
        # The base drops an answer for any symbol but the linked one.
        return dataclasses.replace(
            kept,
            symbol=symbol,
            # Not ``DELISTED``: the base's banner would name the linked listing.
            status=observe.InstrumentStatus.OK,
            view=dataclasses.replace(kept.view, kept_etf=self.fund_symbol),
        )

    def paint(self, result: observe.InstrumentRead[Any]) -> None:
        """Draw a fund, or say why the screen has nothing to show.

        Args:
            result: The read of the symbol on screen; its status is ``OK``, ``DELISTED``
                or ``NO_DATA``.
        """
        view: observe.EtfRead[Any] | None = result.view
        if view is None:
            return
        symbol = view.kept_etf or result.symbol
        sentence = self._sentence(view, symbol)
        set_line(self.query_one(f"#{_NOTE_ID}", Static), _kept_note(view, result))
        set_line(self.query_one(f"#{_SENTENCE_ID}", Static), sentence)
        self.query_one(f"#{_BODY_ID}").display = not sentence
        self._drawn_for = None if sentence else result.symbol
        if sentence:
            self._settle_body_scroll(None)
            return
        self.fund_symbol = symbol
        self.draw(result)
        self._settle_body_scroll(symbol)

    def _sentence(self, view: observe.EtfRead[Any], symbol: str) -> str:
        if not is_fund(view.instrument_type):
            return not_an_etf(symbol, self.view_key.upper(), self.what)
        if view.content is None:
            return none_stored_for(self.what, symbol)
        if self.is_blank(view.content):
            return none_for(self.blank_what, symbol)
        return ""
