"""The frame of the analysis screens: a chosen source, read once and computed on.

``SourcedView`` does its work in two steps, each on a worker thread: it reads what the
chosen source holds, when first shown, on another identity of that read and on
``Reload``; then it computes the screen's figures from that, again on every change of
window, of what is left out or of the screen's own options, without reading. A poll tick
starts neither. While either runs the screen says so and shows no figure of another
choice; an answer for a choice left behind is dropped and a failure is one sentence
without its cause.

A screen must supply its choice (``selection`` and ``choose``), its read
(``book_identity`` and ``book_read``), its computation (``compute``), its words
(``header_lines``) and its body (``draw_body``). Every other hook has a default.

At module scope this imports Textual, the stdlib and pure or light modules, so
``import fund.tui.app`` stays light.
"""

from __future__ import annotations

import datetime as dt
from typing import TYPE_CHECKING, Any, ClassVar, Protocol, cast

from textual.app import ComposeResult
from textual.binding import Binding
from textual.containers import Horizontal, Vertical, VerticalScroll
from textual.events import Resize
from textual.widgets import Button, Static

from fund.tui._views.analysis_chips import AnalysisChips
from fund.tui._views.analysis_model import (
    next_source,
    next_window,
    nothing_to_analyse,
    resolve_source,
    source_note_line,
)
from fund.tui._views.analysis_reads import FiguresKey
from fund.tui._views.detail_worker import start_detail_read
from fund.tui._views.instrument_detail import (
    DetailChannel,
    DetailIdentity,
    DetailStatus,
)
from fund.tui._views.scroll_keys import SCROLL_BINDINGS
from fund.tui._views.shell import ShellView
from fund.tui._views.table_failures import FailureLog
from fund.tui._views.table_widgets import set_line, toolbar_button

if TYPE_CHECKING:
    import uuid
    from collections.abc import Callable, Iterable, Sequence
    from contextlib import AbstractContextManager

    from sqlalchemy.orm import Session
    from textual.binding import BindingType

    from fund.analysis_types import AnalysisSource, SourceOption, Window
    from fund.tui._views.instrument_detail import DetailAnswer, DetailOutcome

__all__ = [
    "CHIPS_ID",
    "FIGURES_ID",
    "LEAVE_OUT_BINDINGS",
    "SourceChoice",
    "SourcedRead",
    "SourcedShell",
    "SourcedView",
]

# The line of figures a screen's body writes its text into.
FIGURES_ID = "analysis-figures"
# The row of chips; a screen that composes its own chips keeps the frame's styling.
CHIPS_ID = "analysis-chips"
# Declared by the screens that offer leave-out, so that no other screen has the keys.
LEAVE_OUT_BINDINGS: tuple[Binding, ...] = (
    Binding("x", "leave_out", "Leave it out"),
    Binding("X", "put_back", "Put all back"),
)

_NOTES_ID = "analysis-notes"
_HEADER_ID = "analysis-header"
_OFFERS_ID = "analysis-offers"
_LEAVE_ID = "analysis-leave"
_BACK_ID = "analysis-back"
_MESSAGE_ID = "analysis-message"
_BODY_ID = "analysis-body"
_BOOK_GROUP = "analysis-book"
_FIGURES_GROUP = "analysis-figures"
# A screen shorter than this has no room for a chart under its figures.
_CHART_VIEW_ROWS = 24
_CHART_MIN_ROWS = 8
_CHART_SHARE = 0.4

_CALCULATING = "calculating…"
_UNCONVERTIBLE = "the prices cannot be converted to the portfolio's base currency"
_UNCOMPUTED = "could not work out the figures; press r to try again"


class SourceChoice(Protocol):
    """What the frame reads and changes of a screen's choice of what to analyse."""

    @property
    def source(self) -> Any:
        """The source picked, or ``None``."""
        ...

    @property
    def window(self) -> Window:
        """How far back the history reaches."""
        ...

    @property
    def dropped(self) -> frozenset[str]:
        """The names the user left out."""
        ...

    def with_source(self, source: AnalysisSource) -> SourceChoice:
        """Return the choice with another source."""
        ...

    def with_window(self, window: Window) -> SourceChoice:
        """Return the choice with another window."""
        ...

    def leaving_out(self, tickers: Iterable[str]) -> SourceChoice:
        """Return the choice with more names left out."""
        ...

    def putting_all_back(self) -> SourceChoice:
        """Return the choice with nothing left out."""
        ...


class SourcedRead(Protocol):
    """What the frame itself needs of a screen's read."""

    @property
    def options(self) -> tuple[SourceOption, ...]:
        """Every source on the chips, available or not."""
        ...

    @property
    def option(self) -> SourceOption | None:
        """The one analysed; ``None`` when the read took none of them."""
        ...

    @property
    def book(self) -> object | None:
        """What the figures are computed from; ``None`` when there is nothing."""
        ...


class SourcedShell(Protocol):
    """What the screens need of the app, beyond what every view reads."""

    _portfolio_id: uuid.UUID | None
    _session_factory: Callable[[], AbstractContextManager[Session]]

    def _refresh_chips(self) -> None: ...


class SourcedView(ShellView):
    """A screen over one chosen source: its chips, reads, computation and painting.

    ``s`` moves to the next source, ``w`` to the next window and ``r`` reads again. A
    screen that offers leave-out declares :data:`LEAVE_OUT_BINDINGS`: ``x`` leaves out
    the names that limit the history and ``X`` puts them all back. The source and window
    chips and the two buttons do the same with a click. The arrow and page keys scroll
    the part of the body a screen names; a screen with a row cursor binds those keys
    itself, which replaces these.

    Attributes:
        BODY_SCROLL_ID: Id of the ``VerticalScroll`` a screen composes into its body.
        UNIDENTIFIED_SENTENCE: Said while ``book_identity`` has nothing to read.
        UNREAD_SENTENCE: Said when the read failed.
    """

    BODY_SCROLL_ID: ClassVar[str | None] = None
    UNIDENTIFIED_SENTENCE: ClassVar[str] = (
        "(no portfolio focused — pick one in the header)"
    )
    UNREAD_SENTENCE: ClassVar[str] = (
        "could not read the portfolio's prices; press r to try again"
    )

    can_focus = True

    BINDINGS: ClassVar[list[BindingType]] = [
        Binding("s", "next_source", "Source"),
        Binding("w", "next_window", "Window"),
        Binding("r", "reload", "Reload"),
        *SCROLL_BINDINGS,
    ]

    DEFAULT_CSS = f"""
    SourcedView #{CHIPS_ID} {{ height: auto; }}
    SourcedView #{_NOTES_ID} {{ height: auto; }}
    SourcedView #{_HEADER_ID} {{ height: auto; }}
    SourcedView #{_OFFERS_ID} {{ height: auto; }}
    SourcedView #{_OFFERS_ID} Button {{ width: auto; min-width: 8; margin-right: 1; }}
    SourcedView #{_MESSAGE_ID} {{ height: auto; }}
    SourcedView #{_BODY_ID} {{ height: 1fr; }}
    """

    def __init__(self, view_key: str, view_title: str, **kwargs: Any) -> None:
        super().__init__(view_key, view_title, **kwargs)
        self._books = DetailChannel(view_key, FailureLog("read", "screen"))
        self._figures = DetailChannel(view_key, FailureLog("computation", "screen"))
        self._loaded: tuple[DetailIdentity, SourcedRead] | None = None
        self._answer: tuple[DetailIdentity, Any] | None = None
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
        yield from self.compose_chips()
        yield Static("", id=_NOTES_ID, markup=False)
        yield Static("", id=_HEADER_ID, markup=False)
        with Horizontal(id=_OFFERS_ID):
            yield toolbar_button("Leave it out", _LEAVE_ID)
            yield toolbar_button("Put all back", _BACK_ID)
        yield Static("", id=_MESSAGE_ID, markup=False)
        with Vertical(id=_BODY_ID):
            yield from self.compose_body()

    # --- what a screen must supply -------------------------------------------------

    def selection(self) -> SourceChoice:
        """Return what the screen analyses now.

        Returns:
            The choice, which is equal to an earlier one only when nothing changed.

        Raises:
            NotImplementedError: A screen must supply it.
        """
        raise NotImplementedError

    def choose(self, selection: Any) -> None:
        """Replace the choice and bring every screen that shares it up to date.

        Args:
            selection: A choice derived from :meth:`selection`.

        Raises:
            NotImplementedError: A screen must supply it.
        """
        raise NotImplementedError

    def book_identity(self) -> DetailIdentity | None:
        """Say what the read of the present choice is for, so that it is made once.

        Returns:
            An identity whose ``symbol`` names whom the source chips belong to and
            whose ``detail_key`` names what is read, or ``None`` when there is nothing
            to read.

        Raises:
            NotImplementedError: A screen must supply it.
        """
        raise NotImplementedError

    def book_read(
        self, request: int, identity: DetailIdentity
    ) -> Callable[[], DetailAnswer]:
        """Build the read of one identity, which runs on a worker thread.

        Args:
            request: The number to stamp on the answer.
            identity: What :meth:`book_identity` returned.

        Returns:
            A function that never raises; its answer's outcome is a
            :class:`SourcedRead` or the exception.

        Raises:
            NotImplementedError: A screen must supply it.
        """
        raise NotImplementedError

    def compute(
        self, request: int, identity: DetailIdentity, book: Any
    ) -> Callable[[], DetailAnswer]:
        """Build the computation of a book's figures, which runs on a worker thread.

        Args:
            request: The number to stamp on the answer.
            identity: What :meth:`figures_task` returned.
            book: The ``book`` of the held read.

        Returns:
            A function that never raises; its answer's outcome is the figures or the
            exception.

        Raises:
            NotImplementedError: A screen must supply it.
        """
        raise NotImplementedError

    def header_lines(self, read: Any, analysis: Any) -> Sequence[str]:
        """Say which history the figures cover.

        Args:
            read: The held read; its ``book`` is not ``None``.
            analysis: The figures of the choice now shown.

        Returns:
            One sentence per line.

        Raises:
            NotImplementedError: A screen must supply it.
        """
        raise NotImplementedError

    def draw_body(self, analysis: Any, book: Any) -> None:
        """Fill the body with the figures of the choice now shown.

        Called on the event loop, only when there are figures and :meth:`can_draw`
        allows: after an answer, after a resize and after :meth:`redraw`.

        Args:
            analysis: The figures.
            book: What they were computed from.

        Raises:
            NotImplementedError: A screen must supply it.
        """
        raise NotImplementedError

    # --- what a screen may replace -------------------------------------------------

    def compose_body(self) -> ComposeResult:
        """Yield the widgets the figures are drawn into.

        Returns:
            By default one line of text under :data:`FIGURES_ID`.
        """
        yield Static("", id=FIGURES_ID, markup=False)

    def compose_chips(self) -> ComposeResult:
        """Yield the row of chips at the top of the screen.

        Returns:
            By default the source and window chips. A screen that yields another widget
            replaces :meth:`show_chips` too.
        """
        yield AnalysisChips(id=CHIPS_ID)

    def show_chips(
        self, options: tuple[SourceOption, ...], chosen: AnalysisSource | None
    ) -> None:
        """Draw the chips of the sources last read and of the window.

        Args:
            options: The sources, empty before the first read.
            chosen: The source to mark, or ``None``.
        """
        window = self.selection().window
        chips = self.query_one(AnalysisChips)
        chips.show(options, chosen, window, self.size.width)

    def marked_source(
        self, options: tuple[SourceOption, ...], read: Any
    ) -> AnalysisSource | None:
        """Say which source chip carries the mark.

        Args:
            options: The sources on the chips.
            read: The read of the present choice, or ``None`` while it is being made.

        Returns:
            The source that was analysed or, before its read, the one that will be.
        """
        if read is not None and read.option is not None:
            return read.option.source
        return resolve_source(options, self.selection().source)

    def figure_options(self) -> dict[str, Any]:
        """Return the screen's own arguments of its computation.

        A screen that changes one calls :meth:`update_analysis`, which computes again.

        Returns:
            Keyword arguments with hashable values; none by default.
        """
        return {}

    def figures_task(self) -> tuple[DetailIdentity, Any] | None:
        """Say what the figures of the present choice are computed for, and from.

        Returns:
            The identity, whose ``detail_key`` is a
            :class:`~fund.tui._views.analysis_reads.FiguresKey`, and the book; ``None``
            without a held book.
        """
        held, identity = self._held(), self.book_identity()
        if held is None or identity is None or held.book is None:
            return None
        options = tuple(sorted(self.figure_options().items()))
        key = FiguresKey(self.selection().window, self.dropped_names(), options)
        return DetailIdentity(identity.symbol, self._book_serial, key), held.book

    def figures_now(self) -> Any:
        """Return the figures of the choice now made.

        A screen that computes its figures in several steps returns what it has.

        Returns:
            What was computed for :meth:`figures_task` as it stands, or ``None``
            while there is nothing to show.
        """
        return self._analysis()

    def take_figures(self, identity: DetailIdentity, outcome: DetailOutcome) -> None:
        """Take an answer that is still wanted, before the screen is painted again.

        A screen that computes its figures in several steps keeps each one here.

        Args:
            identity: What was computed.
            outcome: The figures, or that the computation failed.
        """

    def dropped_names(self) -> frozenset[str]:
        """Return the names left out; a screen without leave-out returns none."""
        return self.selection().dropped

    def limiters(self, analysis: Any) -> tuple[str, ...]:
        """Name what cuts the history short and can be left out.

        Args:
            analysis: The figures of the choice now shown.

        Returns:
            The names; none by default, which offers no leave-out.
        """
        return ()

    def can_draw(self, analysis: Any) -> bool:
        """Say whether there are figures to fill the body with.

        Args:
            analysis: The figures of the choice now shown.

        Returns:
            ``False`` hides the body; ``True`` by default.
        """
        return True

    def notes_line(self, read: Any) -> str:
        """Say what there is to know about the sources.

        Args:
            read: The read of the present choice.

        Returns:
            The line above the header, or an empty string.
        """
        return source_note_line(read.options) if read.option is not None else ""

    def bookless_sentence(self, read: Any) -> str:
        """Say why a read brought back nothing to compute from.

        Args:
            read: A read whose ``book`` is ``None``.

        Returns:
            The sentence.
        """
        if read.option is None:
            return nothing_to_analyse(read.options)
        return _UNCONVERTIBLE

    def figures_sentence(self, book: Any, analysis: Any) -> str:
        """Say what is missing from the figures.

        Args:
            book: What was read.
            analysis: The figures computed from it.

        Returns:
            The sentence, or an empty string when nothing is missing.
        """
        return ""

    def working_sentence(self, book: Any) -> str:
        """Say what is being worked out while there are no figures yet.

        Args:
            book: What was read about the source.

        Returns:
            The sentence; ``calculating…`` by default.
        """
        return _CALCULATING

    def after_repaint(self) -> None:
        """Follow up a repaint, for a screen with more to keep in step than it paints.

        Nothing by default.
        """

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
        """Follow the header portfolio and the choice, then repaint."""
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

    @property
    def body_shown(self) -> bool:
        """Whether the figures of the choice now made are on screen."""
        return self.query_one(f"#{_BODY_ID}", Vertical).display

    # --- keys and clicks -----------------------------------------------------------

    def action_next_source(self) -> None:
        """Analyse the next source that can be analysed."""
        source = self._next_source()
        if source is not None:
            self._pick_source(source)

    def action_next_window(self) -> None:
        """Reach back over the next window."""
        selection = self.selection()
        self.choose(selection.with_window(next_window(selection.window)))

    def action_leave_out(self) -> None:
        """Leave out the names that limit the history."""
        limiters = self._limiters()
        if limiters:
            self.choose(self.selection().leaving_out(limiters))

    def action_put_back(self) -> None:
        """Put back every name the user left out."""
        self.choose(self.selection().putting_all_back())

    def action_reload(self) -> None:
        """Read the source again."""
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
            return bool(self.dropped_names())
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
        self.choose(self.selection().with_window(message.window))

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
    def _shell(self) -> SourcedShell:
        return cast("SourcedShell", self.app)

    def _today(self) -> dt.date:
        return dt.date.today()

    def _held(self) -> SourcedRead | None:
        """What was read for the choice now made, or ``None``."""
        if self._loaded is None or self._loaded[0] != self.book_identity():
            return None
        return self._loaded[1]

    def _analysis(self) -> Any:
        task = self.figures_task()
        if task is None or self._answer is None or self._answer[0] != task[0]:
            return None
        return self._answer[1]

    def _limiters(self) -> tuple[str, ...]:
        analysis = self.figures_now()
        return () if analysis is None else self.limiters(analysis)

    def _shown_sources(
        self,
    ) -> tuple[tuple[SourceOption, ...], AnalysisSource | None]:
        """The sources on the chips and the one marked."""
        identity = self.book_identity()
        if identity is None or identity.symbol != self._options_symbol:
            return (), None
        return self._options, self.marked_source(self._options, self._held())

    def _next_source(self) -> AnalysisSource | None:
        return next_source(*self._shown_sources())

    def _pick_source(self, source: AnalysisSource) -> None:
        # Picking the source already shown must not clear what is left out.
        if source is not self._shown_sources()[1]:
            self.choose(self.selection().with_source(source))

    # --- reading and computing -----------------------------------------------------

    def _request_missing(self) -> None:
        identity = self.book_identity()
        if identity is None:
            return
        if self._books.wants(identity):
            self._start_book_read(identity)
            return
        task = self.figures_task()
        if task is not None and self._figures.wants(task[0]):
            self._start_figures(*task)

    def _start_book_read(self, identity: DetailIdentity) -> None:
        self._loaded, self._failure = None, ""
        self._version += 1
        read = self.book_read(self._books.begin(identity), identity)
        start_detail_read(self, _BOOK_GROUP, read, self._apply_book)

    def _start_figures(self, identity: DetailIdentity, book: Any) -> None:
        self._failure = ""
        self._version += 1
        computation = self.compute(self._figures.begin(identity), identity, book)
        start_detail_read(self, _FIGURES_GROUP, computation, self._apply_figures)

    def _apply_book(self, answer: DetailAnswer) -> None:
        outcome = self._books.accept(
            answer.request, answer.identity, answer.outcome, self.book_identity()
        )
        if outcome.status is DetailStatus.PAINT:
            self._loaded = (answer.identity, outcome.value)
            self._options = outcome.value.options
            self._options_symbol = answer.identity.symbol
            self._book_serial += 1
        elif outcome.status is DetailStatus.FAILED:
            self._failure = self.UNREAD_SENTENCE
        self._version += 1
        self.update_analysis()

    def _apply_figures(self, answer: DetailAnswer) -> None:
        task = self.figures_task()
        current = None if task is None else task[0]
        outcome = self._figures.accept(
            answer.request, answer.identity, answer.outcome, current
        )
        if outcome.status is DetailStatus.PAINT:
            self._answer = (answer.identity, outcome.value)
        elif outcome.status is DetailStatus.FAILED:
            self._failure = _UNCOMPUTED
        if outcome.status is not DetailStatus.STALE:
            self.take_figures(answer.identity, outcome)
        self._version += 1
        self.update_analysis()

    # --- painting ------------------------------------------------------------------

    def _paint(self) -> None:
        state = (
            self.book_identity(),
            self.selection(),
            tuple(sorted(self.figure_options().items())),
            self._version,
            # The height too: a body may give a chart up for a line when it is short.
            self.size,
        )
        if state == self._painted:
            return
        self._painted = state
        held, analysis = self._held(), self.figures_now()
        self.show_chips(*self._shown_sources())
        self._paint_text(held, analysis)
        self._paint_offers(held)
        self._paint_body(held, analysis)
        self._shell._refresh_chips()
        self.after_repaint()

    def _paint_text(self, held: SourcedRead | None, analysis: Any) -> None:
        notes = "" if held is None else self.notes_line(held)
        lines = () if analysis is None else self.header_lines(held, analysis)
        set_line(self.query_one(f"#{_NOTES_ID}", Static), notes)
        set_line(self.query_one(f"#{_HEADER_ID}", Static), "\n".join(lines))
        sentence = self._sentence(held, analysis)
        set_line(self.query_one(f"#{_MESSAGE_ID}", Static), sentence)

    def _sentence(self, held: SourcedRead | None, analysis: Any) -> str:
        if self.book_identity() is None:
            return self.UNIDENTIFIED_SENTENCE
        if self._failure:
            return self._failure
        if held is None:
            return _CALCULATING
        if held.book is None:
            return self.bookless_sentence(held)
        if analysis is None:
            return self.working_sentence(held.book)
        return self.figures_sentence(held.book, analysis)

    def _paint_offers(self, held: SourcedRead | None) -> None:
        dropped = held is not None and self.dropped_names()
        self.query_one(f"#{_LEAVE_ID}", Button).display = bool(self._limiters())
        self.query_one(f"#{_BACK_ID}", Button).display = bool(dropped)

    def _paint_body(self, held: SourcedRead | None, analysis: Any) -> None:
        body = self.query_one(f"#{_BODY_ID}", Vertical)
        book = None if held is None else held.book
        if book is None or analysis is None or not self.can_draw(analysis):
            body.display = False
            return
        body.display = True
        self.draw_body(analysis, book)
