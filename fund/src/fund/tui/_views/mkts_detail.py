"""The pane of one sector on the MKTS screen: its industries and largest companies.

``SectorDetailPane`` is opened on one sector row and reads its lists on a worker. An
answer that comes back after another sector was chosen, or after the pane closed, is
dropped; a failed read says so in one sentence with no cause in it and waits for
``Reload``. The companies have a row cursor of their own: choosing one that the
universe lists posts :class:`~fund.tui._views.open_instrument.OpenInstrument`, choosing
another says that it is not in the universe.

At module scope this imports Textual, the stdlib, the pure modules and the
agent-stack-free ``fund.observe``, so ``import fund.tui.app`` stays light.
"""

from __future__ import annotations

from contextlib import suppress
from functools import partial
from typing import TYPE_CHECKING, Any, NamedTuple

from textual.containers import Vertical, VerticalScroll
from textual.widgets import Static

from fund import observe
from fund.tui._views.cal_model import not_in_universe
from fund.tui._views.instrument_detail import (
    DetailChannel,
    DetailIdentity,
    DetailStatus,
    make_detail_read,
)
from fund.tui._views.mkts_model import build_detail_text
from fund.tui._views.open_instrument import OpenInstrument
from fund.tui._views.pick_list import PickList
from fund.tui._views.shell import _short_session
from fund.tui._views.stored_text import layout_width, with_cursor
from fund.tui._views.table_failures import FailureLog
from fund.tui._views.table_widgets import set_line

if TYPE_CHECKING:
    from collections.abc import Callable, Hashable

    from portopt_db.macro_views import SectorDetail
    from sqlalchemy.orm import Session
    from textual.app import ComposeResult

    from fund.tui._views.instrument_detail import DetailAnswer
    from fund.tui._views.shell import ShellView

__all__ = ["SectorDetailPane"]

_GROUP = "sector-detail"
_TITLE_ID = "mkts-detail-title"
_MESSAGE_ID = "mkts-detail-message"
_INDUSTRY_SCROLL_ID = "mkts-industries-scroll"
_INDUSTRY_ID = "mkts-industries"
_COMPANIES_ID = "mkts-companies"
_COMPANY_SCROLL_ID = "mkts-companies-scroll"
_FOOTNOTE_ID = "mkts-detail-footnote"
_NOTE_ID = "mkts-detail-note"

_READING = "reading the sector…"
_UNREAD = "could not read the sector; press r to try again"
_NOT_REFRESHED = "could not refresh the sector; showing the last read"


class _Chosen(NamedTuple):
    """The sector the pane is open on, and the name its row shows."""

    sector_key: str
    region: str
    name: str


def _read_detail(session: Session, sector_key: str, region: Hashable) -> SectorDetail:
    return observe.market_sector_detail(session, sector_key, str(region))


class SectorDetailPane(Vertical):
    """The industries and companies of one chosen sector, hidden until one is chosen."""

    DEFAULT_CSS = f"""
    SectorDetailPane #{_TITLE_ID} {{ height: auto; text-style: bold; }}
    SectorDetailPane #{_MESSAGE_ID} {{ height: auto; }}
    /* A long list of industries must not push the companies out of the panel. */
    SectorDetailPane #{_INDUSTRY_SCROLL_ID} {{ height: auto; max-height: 25%; }}
    SectorDetailPane #{_INDUSTRY_ID} {{ height: auto; }}
    SectorDetailPane #{_FOOTNOTE_ID} {{ height: auto; }}
    SectorDetailPane #{_NOTE_ID} {{ height: auto; color: $warning; }}
    """

    def __init__(self, host: ShellView, **kwargs: Any) -> None:
        """Build a closed pane.

        Args:
            host: The view whose session the reads use.
            **kwargs: Passed to the widget, such as ``id``.
        """
        super().__init__(**kwargs)
        self._host = host
        self._chosen: _Chosen | None = None
        self._detail: tuple[DetailIdentity, SectorDetail] | None = None
        self._cursor = 0
        self._channel = DetailChannel(host.view_key, FailureLog("read", "screen"))

    def compose(self) -> ComposeResult:
        """Yield the title, the industries and the table of companies."""
        yield Static("", id=_TITLE_ID, markup=False)
        yield Static("", id=_MESSAGE_ID, markup=False)
        with VerticalScroll(id=_INDUSTRY_SCROLL_ID, can_focus=False):
            yield Static("", id=_INDUSTRY_ID, markup=False)
        yield PickList(_COMPANY_SCROLL_ID, id=_COMPANIES_ID)
        yield Static("", id=_FOOTNOTE_ID, markup=False)
        yield Static("", id=_NOTE_ID, markup=False)

    @property
    def key(self) -> str | None:
        """The sector the pane is open on, or ``None`` while it is closed."""
        return None if self._chosen is None else self._chosen.sector_key

    def open(self, sector_key: str, region: str, name: str) -> None:
        """Show one sector and read its lists, unless they were just asked for.

        Args:
            sector_key: Yahoo's sector slug.
            region: ISO 3166 alpha-2 code.
            name: The sector's name, as its row shows it.
        """
        chosen = _Chosen(sector_key, region, name)
        if chosen != self._chosen:
            self._chosen = chosen
            self._cursor = 0
            self._say("")
        self.display = True
        self._read()

    def reload(self) -> None:
        """Read the open sector again; a read still out is dropped."""
        self._channel.reset()
        self._read()

    def close(self) -> None:
        """Hide the pane and drop what it read and any read still out."""
        self._chosen = self._detail = None
        self._channel.reset()
        self.display = False

    def move_cursor(self, step: int) -> None:
        """Move the company cursor; it stops at the first and the last company.

        Args:
            step: ``1`` for the next company, ``-1`` for the previous.
        """
        self._seat(self._cursor + step)

    def choose(self) -> None:
        """Open the company under the cursor, or say it is not in the universe."""
        detail = self._content()
        if detail is None or not detail.companies:
            return
        company = detail.companies[self._cursor]
        if not company.known:
            self._say(not_in_universe(company.symbol))
            return
        self._say("")
        self.post_message(OpenInstrument(company.symbol, self._host.view_key))

    def on_pick_list_clicked(self, message: PickList.Clicked) -> None:
        """Move the cursor to the company that was clicked and choose it."""
        message.stop()
        if self._seat(message.row):
            self.choose()

    def redraw(self) -> None:
        """Lay the text out again for the pane's current width."""
        chosen = self._chosen
        if chosen is None:
            return
        detail = self._content()
        failed = self._channel.failed == self._identity()
        self.query_one(f"#{_INDUSTRY_SCROLL_ID}").display = detail is not None
        self.query_one(f"#{_COMPANIES_ID}").display = detail is not None
        if detail is None:
            self._set_line(_TITLE_ID, f"{chosen.name}, {chosen.region}")
            self._set_line(_MESSAGE_ID, _UNREAD if failed else _READING)
            self._set_line(_FOOTNOTE_ID, "")
            return
        self._set_line(_MESSAGE_ID, _NOT_REFRESHED if failed else "")
        self._draw(detail, chosen.name)

    def _draw(self, detail: SectorDetail, name: str) -> None:
        text = build_detail_text(detail, name, layout_width(self.size.width))
        self._set_line(_TITLE_ID, text.title)
        self._set_line(_INDUSTRY_ID, text.industries)
        self._set_line(_FOOTNOTE_ID, text.footnote)
        lines = text.table.split("\n")
        # A sentence that stands for the table has no heading and takes no cursor.
        table = with_cursor(lines, self._cursor) if detail.companies else lines
        picks = self.query_one(f"#{_COMPANIES_ID}", PickList)
        picks.show("\n".join(table), self._cursor)

    def _identity(self) -> DetailIdentity | None:
        if self._chosen is None:
            return None
        # The first field is what the failure log names.
        return DetailIdentity(self._chosen.sector_key, "sector", self._chosen.region)

    def _content(self) -> SectorDetail | None:
        if self._detail is None or self._detail[0] != self._identity():
            return None
        return self._detail[1]

    def _read(self) -> None:
        identity = self._identity()
        if identity is not None and self._channel.wants(identity):
            request = self._channel.begin(identity)
            scope = partial(_short_session, self._host.shell._session_factory)
            read = make_detail_read(request, identity, scope, _read_detail)
            self.run_worker(
                partial(self._fetch, read), thread=True, group=_GROUP, exclusive=True
            )
        self.redraw()

    def _fetch(self, read: Callable[[], DetailAnswer]) -> None:
        answer = read()
        # The loop is gone once the app has exited while a read was still running.
        with suppress(RuntimeError):
            self.app.call_from_thread(self._apply, answer)

    def _apply(self, answer: DetailAnswer) -> None:
        outcome = self._channel.accept(
            answer.request, answer.identity, answer.outcome, self._identity()
        )
        if outcome.status is DetailStatus.STALE:
            return
        if outcome.status is DetailStatus.PAINT:
            self._detail = (answer.identity, outcome.value)
            self._cursor = max(min(self._cursor, len(outcome.value.companies) - 1), 0)
        self.redraw()

    def _seat(self, position: int) -> bool:
        detail = self._content()
        if detail is None or not 0 <= position < len(detail.companies):
            return False
        self._cursor = position
        self._say("")
        self.redraw()
        return True

    def _say(self, sentence: str) -> None:
        self._set_line(_NOTE_ID, sentence)

    def _set_line(self, line_id: str, text: str) -> None:
        set_line(self.query_one(f"#{line_id}", Static), text)
