"""The frame of the RISK and PORT screens.

``AnalysisView`` follows the header portfolio and the choice the two screens share
(source, window and left-out holdings, held by the app). It does its work in two steps,
each on a worker thread: it reads the portfolio's sources and the chosen one's book,
when first shown, on another portfolio or source and on ``Reload``; then it computes the
figures from that book, again on every change of window or of what is left out, without
reading. A poll tick starts neither. While either runs the screen says so and shows no
figure of another choice; an answer for a choice left behind is dropped and a failure is
one sentence without its cause.

A screen supplies its body through ``compose_body`` and ``draw_body`` and, when it
computes something of its own, ``figure_options``. The text is made by
:mod:`fund.tui._views.analysis_model`.

At module scope this imports Textual, the stdlib, the pure modules and the light
``fund.observe_analysis``, so ``import fund.tui.app`` stays light.
"""

from __future__ import annotations

import datetime as dt
import uuid
from functools import partial
from typing import TYPE_CHECKING, Any, ClassVar, Protocol, cast

from textual.app import ComposeResult
from textual.binding import Binding
from textual.containers import Horizontal, Vertical, VerticalScroll
from textual.events import Resize
from textual.widgets import Button, Static

from fund.tui._views.analysis_chips import AnalysisChips
from fund.tui._views.analysis_model import (
    figures_sentence,
    header_lines,
    next_source,
    next_window,
    nothing_to_analyse,
    resolve_source,
    source_note_line,
)
from fund.tui._views.analysis_reads import (
    FiguresKey,
    make_book_read,
    make_figures_read,
)
from fund.tui._views.detail_worker import start_detail_read
from fund.tui._views.instrument_detail import (
    DetailChannel,
    DetailIdentity,
    DetailStatus,
)
from fund.tui._views.scroll_keys import SCROLL_BINDINGS
from fund.tui._views.shell import ShellView, _short_session
from fund.tui._views.table_failures import FailureLog
from fund.tui._views.table_widgets import set_line, toolbar_button

if TYPE_CHECKING:
    from collections.abc import Callable
    from contextlib import AbstractContextManager

    from sqlalchemy.orm import Session
    from textual.binding import BindingType

    from fund.analysis_types import Analysis, AnalysisSource, Book, SourceOption
    from fund.tui._views.analysis_model import AnalysisSelection
    from fund.tui._views.analysis_reads import SourceRead
    from fund.tui._views.instrument_detail import DetailAnswer

__all__ = ["FIGURES_ID", "AnalysisView"]

# The line of figures a screen's body writes its text into.
FIGURES_ID = "analysis-figures"

_CHIPS_ID = "analysis-chips"
_NOTES_ID = "analysis-notes"
_HEADER_ID = "analysis-header"
_OFFERS_ID = "analysis-offers"
_LEAVE_ID = "analysis-leave"
_BACK_ID = "analysis-back"
_MESSAGE_ID = "analysis-message"
_BODY_ID = "analysis-body"
_BOOK_READ = "book"
_BOOK_GROUP = "analysis-book"
_FIGURES_GROUP = "analysis-figures"
# A screen shorter than this has no room for a chart under its figures.
_CHART_VIEW_ROWS = 24
_CHART_MIN_ROWS = 8
_CHART_SHARE = 0.4

_NO_PORTFOLIO = "(no portfolio focused — pick one in the header)"
_CALCULATING = "calculating…"
_UNREAD = "could not read the portfolio's prices; press r to try again"
_UNCONVERTIBLE = "the prices cannot be converted to the portfolio's base currency"
_UNCOMPUTED = "could not work out the figures; press r to try again"


class _AnalysisShell(Protocol):
    """What the screens need of the app, beyond what every view reads."""

    _portfolio_id: uuid.UUID | None
    _session_factory: Callable[[], AbstractContextManager[Session]]
    analysis_selection: AnalysisSelection

    def choose_analysis(self, selection: AnalysisSelection) -> None:
        """Replace the shared choice and let every visible screen follow it."""
        ...

    def _refresh_chips(self) -> None: ...


class AnalysisView(ShellView):
    """The risk or the behaviour of the header portfolio, or of a run's candidate.

    ``s`` moves to the next source, ``w`` to the next window, ``x`` leaves out the
    holdings that limit the history, ``X`` puts them all back and ``r`` reads again. The
    source and window chips and the two buttons do the same with a click. The arrow and
    page keys scroll the part of the body a screen names.

    Attributes:
        BODY_SCROLL_ID: Id of the ``VerticalScroll`` a screen composes into its body.
    """

    BODY_SCROLL_ID: ClassVar[str | None] = None

    can_focus = True

    BINDINGS: ClassVar[list[BindingType]] = [
        Binding("s", "next_source", "Source"),
        Binding("w", "next_window", "Window"),
        Binding("x", "leave_out", "Leave it out"),
        Binding("X", "put_back", "Put all back"),
        Binding("r", "reload", "Reload"),
        *SCROLL_BINDINGS,
    ]

    DEFAULT_CSS = f"""
    AnalysisView #{_CHIPS_ID} {{ height: auto; }}
    AnalysisView #{_NOTES_ID} {{ height: auto; }}
    AnalysisView #{_HEADER_ID} {{ height: auto; }}
    AnalysisView #{_OFFERS_ID} {{ height: auto; }}
    AnalysisView #{_OFFERS_ID} Button {{ width: auto; min-width: 8; margin-right: 1; }}
    AnalysisView #{_MESSAGE_ID} {{ height: auto; }}
    AnalysisView #{_BODY_ID} {{ height: 1fr; }}
    """

    def __init__(self, view_key: str, view_title: str, **kwargs: Any) -> None:
        super().__init__(view_key, view_title, **kwargs)
        self._books = DetailChannel(view_key, FailureLog("read", "screen"))
        self._figures = DetailChannel(view_key, FailureLog("computation", "screen"))
        self._loaded: tuple[DetailIdentity, SourceRead] | None = None
        self._answer: tuple[DetailIdentity, Analysis] | None = None
        # The sources outlive their read, so the chips stay while another source is
        # read.
        self._options: tuple[SourceOption, ...] = ()
        self._options_symbol = ""
        self._book_serial = 0
        self._failure = ""
        # Bumped by every start and answer, so a tick with neither repaints nothing.
        self._version = 0
        self._painted: tuple[Any, ...] | None = None

    def compose(self) -> ComposeResult:
        """Yield the chips, the header, the two offers, the sentence and the body."""
        yield AnalysisChips(id=_CHIPS_ID)
        yield Static("", id=_NOTES_ID, markup=False)
        yield Static("", id=_HEADER_ID, markup=False)
        with Horizontal(id=_OFFERS_ID):
            yield toolbar_button("Leave it out", _LEAVE_ID)
            yield toolbar_button("Put all back", _BACK_ID)
        yield Static("", id=_MESSAGE_ID, markup=False)
        with Vertical(id=_BODY_ID):
            yield from self.compose_body()

    # --- what a screen supplies ----------------------------------------------------

    def compose_body(self) -> ComposeResult:
        """Yield the widgets the figures are drawn into.

        Returns:
            By default one line of text under :data:`FIGURES_ID`.
        """
        yield Static("", id=FIGURES_ID, markup=False)

    def figure_options(self) -> dict[str, Any]:
        """Return the screen's own arguments of ``analysis_figures``.

        A screen that changes one calls :meth:`update_analysis`, which computes again.

        Returns:
            Keyword arguments with hashable values; none by default.
        """
        return {}

    def draw_body(self, analysis: Analysis, book: Book) -> None:
        """Fill the body with the figures of the choice now shown.

        Called on the event loop, only when there are figures: after an answer, after a
        resize and after :meth:`redraw`.

        Args:
            analysis: The figures; ``risk`` and ``behaviour`` are not ``None``.
            book: What they were computed from.

        Raises:
            NotImplementedError: A screen must supply it.
        """
        raise NotImplementedError

    def chart_rows(self, share: float = _CHART_SHARE) -> int:
        """Return the rows a chart takes at the screen's size now.

        Args:
            share: The fraction of the screen's height the chart asks for.

        Returns:
            That part of the height, with room enough to read, or ``0`` when the
            screen is too short for a chart and a line has to stand in.
        """
        if self.size.height < _CHART_VIEW_ROWS:
            return 0
        return max(_CHART_MIN_ROWS, round(self.size.height * share))

    # --- the workspace and the poll loop -------------------------------------------

    def refresh_view(self) -> None:
        """Follow the header portfolio and the shared choice, then repaint."""
        self.render_count += 1
        self.update_analysis()

    def update_analysis(self) -> None:
        """Start the read or the computation the choice lacks, and repaint if changed.

        A hidden screen starts neither; it catches up when it is shown again.
        """
        # An answer can arrive while the cockpit is closing and its widgets go.
        if not self.app.is_running:
            return
        if self.display:
            self._request_missing()
        self._paint()

    def redraw(self) -> None:
        """Paint the held figures again, for a change of how they are shown."""
        self._painted = None
        self._paint()

    # --- keys and clicks -----------------------------------------------------------

    def action_next_source(self) -> None:
        """Analyse the next source that can be analysed."""
        source = self._next_source()
        if source is not None:
            self._pick_source(source)

    def action_next_window(self) -> None:
        """Reach back over the next window."""
        selection = self._shell.analysis_selection
        self._shell.choose_analysis(
            selection.with_window(next_window(selection.window))
        )

    def action_leave_out(self) -> None:
        """Leave out the holdings that limit the history."""
        limiters = self._limiters()
        if limiters:
            selection = self._shell.analysis_selection
            self._shell.choose_analysis(selection.leaving_out(limiters))

    def action_put_back(self) -> None:
        """Put back every holding the user left out."""
        selection = self._shell.analysis_selection
        self._shell.choose_analysis(selection.putting_all_back())

    def action_reload(self) -> None:
        """Read the portfolio again."""
        self._books.reset()
        self.update_analysis()

    def action_scroll_body(self, scroll_action: str) -> None:
        """Scroll the body, since the view and not the container holds the focus.

        Args:
            scroll_action: Name of the ``VerticalScroll`` action to run, such as
                ``"page_down"`` or ``"scroll_end"``.
        """
        if self.BODY_SCROLL_ID is None:
            return
        body = self.query_one(f"#{self.BODY_SCROLL_ID}", VerticalScroll)
        getattr(body, f"action_{scroll_action}")()

    def check_action(self, action: str, parameters: tuple[object, ...]) -> bool:
        """Say whether a key would do anything now, which greys out its chip."""
        if action == "next_source":
            return self._next_source() is not None
        if action == "leave_out":
            return bool(self._limiters())
        if action == "put_back":
            return bool(self._shell.analysis_selection.dropped)
        return True

    def on_analysis_chips_source_picked(
        self, message: AnalysisChips.SourcePicked
    ) -> None:
        """Analyse the source that was clicked."""
        message.stop()
        self._pick_source(message.source)

    def on_analysis_chips_window_picked(
        self, message: AnalysisChips.WindowPicked
    ) -> None:
        """Reach back over the window that was clicked."""
        message.stop()
        selection = self._shell.analysis_selection
        self._shell.choose_analysis(selection.with_window(message.window))

    def on_button_pressed(self, event: Button.Pressed) -> None:
        """Leave out or put back, as the button says."""
        if event.button.id == _LEAVE_ID:
            event.stop()
            self.action_leave_out()
        elif event.button.id == _BACK_ID:
            event.stop()
            self.action_put_back()

    def on_resize(self, event: Resize) -> None:
        """Lay the screen out again for the new size."""
        self._paint()

    # --- what is held --------------------------------------------------------------

    @property
    def _shell(self) -> _AnalysisShell:
        return cast("_AnalysisShell", self.app)

    def _today(self) -> dt.date:
        return dt.date.today()

    def _book_identity(self) -> DetailIdentity | None:
        portfolio_id = self._shell._portfolio_id
        if portfolio_id is None:
            return None
        source = self._shell.analysis_selection.source
        return DetailIdentity(str(portfolio_id), _BOOK_READ, source)

    def _held(self) -> SourceRead | None:
        """What was read for the portfolio and source now chosen, or ``None``."""
        if self._loaded is None or self._loaded[0] != self._book_identity():
            return None
        return self._loaded[1]

    def _figures_task(self) -> tuple[DetailIdentity, Book] | None:
        """What the figures of the choice now made are computed for, and from."""
        held, identity = self._held(), self._book_identity()
        if held is None or identity is None or held.book is None:
            return None
        selection = self._shell.analysis_selection
        options = tuple(sorted(self.figure_options().items()))
        key = FiguresKey(selection.window, selection.dropped, options)
        return DetailIdentity(identity.symbol, self._book_serial, key), held.book

    def _analysis(self) -> Analysis | None:
        task = self._figures_task()
        if task is None or self._answer is None or self._answer[0] != task[0]:
            return None
        return self._answer[1]

    def _limiters(self) -> tuple[str, ...]:
        analysis = self._analysis()
        return () if analysis is None else analysis.period.limiters

    def _shown_sources(
        self,
    ) -> tuple[tuple[SourceOption, ...], AnalysisSource | None]:
        """The sources on the chips and the one marked."""
        if str(self._shell._portfolio_id) != self._options_symbol:
            return (), None
        held = self._held()
        if held is not None and held.option is not None:
            return self._options, held.option.source
        wanted = self._shell.analysis_selection.source
        return self._options, resolve_source(self._options, wanted)

    def _next_source(self) -> AnalysisSource | None:
        return next_source(*self._shown_sources())

    def _pick_source(self, source: AnalysisSource) -> None:
        # Picking the source already shown must not clear what is left out.
        if source is not self._shown_sources()[1]:
            selection = self._shell.analysis_selection
            self._shell.choose_analysis(selection.with_source(source))

    # --- reading and computing -----------------------------------------------------

    def _request_missing(self) -> None:
        identity = self._book_identity()
        if identity is None:
            return
        if self._books.wants(identity):
            self._start_book_read(identity)
            return
        task = self._figures_task()
        if task is not None and self._figures.wants(task[0]):
            self._start_figures(*task)

    def _start_book_read(self, identity: DetailIdentity) -> None:
        self._loaded, self._failure = None, ""
        self._version += 1
        read = make_book_read(
            self._books.begin(identity),
            identity,
            partial(_short_session, self._shell._session_factory),
            portfolio_id=uuid.UUID(identity.symbol),
            today=self._today(),
        )
        start_detail_read(self, _BOOK_GROUP, read, self._apply_book)

    def _start_figures(self, identity: DetailIdentity, book: Book) -> None:
        self._failure = ""
        self._version += 1
        compute = make_figures_read(self._figures.begin(identity), identity, book)
        start_detail_read(self, _FIGURES_GROUP, compute, self._apply_figures)

    def _apply_book(self, answer: DetailAnswer) -> None:
        outcome = self._books.accept(
            answer.request, answer.identity, answer.outcome, self._book_identity()
        )
        if outcome.status is DetailStatus.PAINT:
            self._loaded = (answer.identity, outcome.value)
            self._options = outcome.value.options
            self._options_symbol = answer.identity.symbol
            self._book_serial += 1
        elif outcome.status is DetailStatus.FAILED:
            self._failure = _UNREAD
        self._version += 1
        self.update_analysis()

    def _apply_figures(self, answer: DetailAnswer) -> None:
        task = self._figures_task()
        current = None if task is None else task[0]
        outcome = self._figures.accept(
            answer.request, answer.identity, answer.outcome, current
        )
        if outcome.status is DetailStatus.PAINT:
            self._answer = (answer.identity, outcome.value)
        elif outcome.status is DetailStatus.FAILED:
            self._failure = _UNCOMPUTED
        self._version += 1
        self.update_analysis()

    # --- painting ------------------------------------------------------------------

    def _paint(self) -> None:
        state = (
            self._book_identity(),
            self._shell.analysis_selection,
            tuple(sorted(self.figure_options().items())),
            self._version,
            # The height too: a body may give a chart up for a line when it is short.
            self.size,
        )
        if state == self._painted:
            return
        self._painted = state
        held, analysis = self._held(), self._analysis()
        options, chosen = self._shown_sources()
        window = self._shell.analysis_selection.window
        chips = self.query_one(AnalysisChips)
        chips.show(options, chosen, window, self.size.width)
        self._paint_text(held, analysis)
        self._paint_offers(held)
        self._paint_body(held, analysis)
        self._shell._refresh_chips()

    def _paint_text(self, held: SourceRead | None, analysis: Analysis | None) -> None:
        notes, header = "", ""
        if held is not None and held.option is not None:
            notes = source_note_line(held.options)
            if held.book is not None and analysis is not None:
                lines = header_lines(
                    held.book, analysis, today=self._today(), option=held.option
                )
                header = "\n".join(lines)
        set_line(self.query_one(f"#{_NOTES_ID}", Static), notes)
        set_line(self.query_one(f"#{_HEADER_ID}", Static), header)
        sentence = self._sentence(held, analysis)
        set_line(self.query_one(f"#{_MESSAGE_ID}", Static), sentence)

    def _sentence(self, held: SourceRead | None, analysis: Analysis | None) -> str:
        if self._shell._portfolio_id is None:
            return _NO_PORTFOLIO
        if self._failure:
            return self._failure
        if held is None:
            return _CALCULATING
        if held.option is None:
            return nothing_to_analyse(held.options)
        if held.book is None:
            return _UNCONVERTIBLE
        if analysis is None:
            return _CALCULATING
        return figures_sentence(held.book, analysis)

    def _paint_offers(self, held: SourceRead | None) -> None:
        dropped = held is not None and self._shell.analysis_selection.dropped
        self.query_one(f"#{_LEAVE_ID}", Button).display = bool(self._limiters())
        self.query_one(f"#{_BACK_ID}", Button).display = bool(dropped)

    def _paint_body(self, held: SourceRead | None, analysis: Analysis | None) -> None:
        body = self.query_one(f"#{_BODY_ID}", Vertical)
        book = None if held is None else held.book
        if book is None or analysis is None or analysis.risk is None:
            body.display = False
            return
        body.display = True
        self.draw_body(analysis, book)
