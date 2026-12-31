"""The frame of the list screens: one saved list, the holdings or a candidate.

``LabView`` puts the shared choice of these screens on the frame of
:class:`~fund.tui._views.sourced_view.SourcedView`: the chip of a saved list beside the
other sources, its chooser on ``l``, the opening order, and the read of the saved lists
before the read of a source. Its header, its leave-out and its sentences are those of a
period the names share; a screen that describes each name alone replaces them.

At module scope this imports Textual, the stdlib and pure or light modules, so
``import fund.tui.app`` stays light.
"""

from __future__ import annotations

from functools import partial
from typing import TYPE_CHECKING, Any, ClassVar, Protocol, cast

from textual.binding import Binding

from fund.tui._views.analysis_chips import LabChips, ListChip
from fund.tui._views.analysis_model import resolve_source, source_note_line
from fund.tui._views.instrument_detail import DetailIdentity
from fund.tui._views.lab_model import (
    next_lab_source,
    nothing_to_show,
    offered_list,
    shared_header_lines,
    shared_sentence,
)
from fund.tui._views.lab_reads import lab_read_key, make_lab_read
from fund.tui._views.list_dialogs import ChooseListScreen
from fund.tui._views.shell import _short_session
from fund.tui._views.sourced_view import CHIPS_ID, SourcedView

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    from textual.app import ComposeResult
    from textual.binding import BindingType

    from fund.analysis_types import AnalysisSource, SourceOption
    from fund.lab_types import LabSource
    from fund.tui._views.instrument_detail import DetailAnswer
    from fund.tui._views.lab_model import LabSelection, SavedLists
    from fund.tui._views.lab_reads import LabRead

__all__ = ["LabShell", "LabView"]

# The key of the read; the portfolio is the identity's symbol.
_READ = "lab"
_NOT_SAVED = "Lists are not saved: the store cannot be reached."
_UNCONVERTIBLE = "the prices cannot be converted to the base currency"
# The results kept by what they were computed for: going back and forth costs nothing,
# and a screen resized many times does not keep them all.
_KEPT_RESULTS = 16


class LabShell(Protocol):
    """What the screens need of the app, beyond what every sourced view reads."""

    lab_selection: LabSelection
    instrument_lists: SavedLists | None
    last_list: str | None

    def choose_lab(self, selection: LabSelection) -> None:
        """Replace the shared choice."""
        ...

    def read_instrument_lists(self) -> None:
        """Read the saved lists again."""
        ...

    def want_instrument_lists(self) -> None:
        """Read the saved lists unless they were already asked for."""
        ...


class LabView(SourcedView):
    """A screen over the shared source of the list screens.

    ``l``, or a click on the list chip, picks a saved list; ``r`` reads the lists and
    the source again. The other keys are those of the frame. Until the saved lists have
    arrived nothing else is read, since they take part in the opening order.

    A screen supplies ``compute`` and ``draw_body``. The figures of its computation
    must have a ``period``, a :class:`~fund.analysis_types.Period`, unless it replaces
    ``header_lines``, ``limiters`` and ``figures_sentence``. A screen that compares
    names declares :data:`~fund.tui._views.sourced_view.LEAVE_OUT_BINDINGS` to offer
    leave-out. One whose computation is worth keeping calls :meth:`keep_figures` in
    ``draw_body`` and wraps its computation in :meth:`reusing`.
    """

    UNIDENTIFIED_SENTENCE: ClassVar[str] = "reading the saved lists…"
    UNREAD_SENTENCE: ClassVar[str] = "could not read the prices; press r to try again"

    BINDINGS: ClassVar[list[BindingType]] = [Binding("l", "choose_list", "List")]

    def __init__(self, view_key: str, view_title: str, **kwargs: Any) -> None:
        super().__init__(view_key, view_title, **kwargs)
        self._kept: dict[DetailIdentity, Any] = {}

    # --- results by their inputs ----------------------------------------------------

    def keep_figures(self, analysis: Any) -> None:
        """Keep the figures of the choice now made, dropping the oldest kept.

        Args:
            analysis: The figures of the choice shown.
        """
        task = self.figures_task()
        if task is None:
            return
        self._kept[task[0]] = analysis
        while len(self._kept) > _KEPT_RESULTS:
            del self._kept[next(iter(self._kept))]

    def reusing(
        self, identity: DetailIdentity, work: Callable[[], Any]
    ) -> Callable[[], Any]:
        """Return ``work``, or what was already worked out for ``identity``.

        Args:
            identity: What the figures are for.
            work: Works them out.

        Returns:
            A function returning the figures.
        """
        kept = self._kept.get(identity)
        return work if kept is None else lambda: kept

    def analysed_names(self) -> int:
        """Count the names with prices that are not left out; 0 before they are read."""
        held = cast("LabRead | None", self._held())
        if held is None or held.book is None:
            return 0
        dropped = self.dropped_names()
        return sum(1 for ticker in held.book.prices.columns if ticker not in dropped)

    # --- the frame's choice and read ------------------------------------------------

    def selection(self) -> LabSelection:
        """Return the choice every list screen shares."""
        return self._lab.lab_selection

    def choose(self, selection: Any) -> None:
        """Replace the shared choice.

        Args:
            selection: A :class:`~fund.tui._views.lab_model.LabSelection`.
        """
        self._lab.choose_lab(selection)

    def book_identity(self) -> DetailIdentity | None:
        """Say what the read is for; ``None`` until the saved lists have arrived."""
        lists = self._lab.instrument_lists
        if lists is None:
            return None
        portfolio = str(self._shell._portfolio_id or "")
        key = lab_read_key(self.selection().source, lists, self._lab.last_list)
        return DetailIdentity(portfolio, _READ, key)

    def book_read(
        self, request: int, identity: DetailIdentity
    ) -> Callable[[], DetailAnswer]:
        """Build the read of the source to show.

        Args:
            request: The number to stamp on the answer.
            identity: What :meth:`book_identity` returned.

        Returns:
            A function that never raises; its answer's outcome is a
            :class:`~fund.tui._views.lab_reads.LabRead` or the exception.
        """
        return make_lab_read(
            request,
            identity,
            partial(_short_session, self._shell._session_factory),
            portfolio_id=self._shell._portfolio_id,
            today=self._today(),
        )

    # --- chips and words ------------------------------------------------------------

    def compose_chips(self) -> ComposeResult:
        """Yield the source, list and window chips."""
        yield LabChips(id=CHIPS_ID)

    def show_chips(
        self, options: tuple[SourceOption, ...], chosen: AnalysisSource | None
    ) -> None:
        """Draw the chips, with that of the saved lists once they were read.

        Args:
            options: The holdings and candidates, empty without a portfolio.
            chosen: The source to mark, or ``None`` for a list or none.
        """
        chips = self.query_one(LabChips)
        lists = self._lab.instrument_lists
        if lists is not None:
            chips.offer_list(self._list_chip(lists))
        chips.show(options, chosen, self.selection().window, self.size.width)

    def marked_source(
        self, options: tuple[SourceOption, ...], read: Any
    ) -> AnalysisSource | None:
        """Say which holdings or candidate chip carries the mark.

        Args:
            options: The holdings and candidates on the chips.
            read: The read of the present choice, or ``None`` while it is being made.

        Returns:
            The source shown, or the one that will be; ``None`` for a list.
        """
        if read is not None:
            return None if read.source is None else read.source.analysis
        wanted = self.selection().source
        if wanted is not None and wanted.list_name is not None:
            return None
        return resolve_source(options, None if wanted is None else wanted.analysis)

    def notes_line(self, read: LabRead) -> str:
        """Say that lists are not kept, and which sources cannot be shown.

        Args:
            read: The read of the present choice.

        Returns:
            The line above the header, or an empty string.
        """
        lists = self._lab.instrument_lists
        unsaved = "" if lists is None or lists.readable else _NOT_SAVED
        unavailable = "" if read.source is None else source_note_line(read.options)
        return " ".join(part for part in (unsaved, unavailable) if part)

    def bookless_sentence(self, read: LabRead) -> str:
        """Say why there is no source, or why its prices cannot be used.

        Args:
            read: A read without a book.

        Returns:
            The sentence.
        """
        lists = self._lab.instrument_lists
        if read.source is None and lists is not None:
            return nothing_to_show(read.options, self.selection().source, lists)
        return _UNCONVERTIBLE

    # --- the shared period, for the screens that compare names ----------------------

    def header_lines(self, read: Any, analysis: Any) -> Sequence[str]:
        """Say which shared history the figures cover.

        Args:
            read: The held read.
            analysis: Figures with a ``period``.

        Returns:
            One sentence per line.
        """
        return shared_header_lines(
            read.book, analysis.period, today=self._today(), option=read.option
        )

    def limiters(self, analysis: Any) -> tuple[str, ...]:
        """Name the names that cut the shared history short.

        Args:
            analysis: Figures with a ``period``.

        Returns:
            The names, which the screen offers to leave out.
        """
        return analysis.period.limiters

    def figures_sentence(self, book: Any, analysis: Any) -> str:
        """Say why the shared history gives no figures.

        Args:
            book: What was read.
            analysis: Figures with a ``period``.

        Returns:
            The sentence, or an empty string when there are figures.
        """
        return shared_sentence(book, analysis.period)

    # --- keys and clicks ------------------------------------------------------------

    def action_choose_list(self) -> None:
        """Ask which saved list to show."""
        lists = self._lab.instrument_lists
        if lists is not None and lists.names:
            self.app.push_screen(ChooseListScreen(lists.names), self._list_chosen)

    def action_next_source(self) -> None:
        """Show the next source: the holdings, the candidates and the list in turn."""
        source = self._following_source()
        if source is not None:
            self.choose(self.selection().picking(source))

    def action_reload(self) -> None:
        """Read the saved lists and the source again."""
        self._lab.read_instrument_lists()
        super().action_reload()

    def check_action(self, action: str, parameters: tuple[object, ...]) -> bool:
        """Say whether a key would do anything now, which greys out its chip."""
        if action == "choose_list":
            lists = self._lab.instrument_lists
            return lists is not None and bool(lists.names)
        if action == "next_source":
            return self._following_source() is not None
        return super().check_action(action, parameters)

    def on_lab_chips_list_picked(self, message: LabChips.ListPicked) -> None:
        """Ask which saved list to show."""
        message.stop()
        self.action_choose_list()

    def update_analysis(self) -> None:
        """Ask for the saved lists when first shown, then read and compute."""
        if self.app.is_running and self.display:
            self._lab.want_instrument_lists()
        super().update_analysis()

    # --- what is held ---------------------------------------------------------------

    @property
    def _lab(self) -> LabShell:
        return cast("LabShell", self.app)

    def _list_chosen(self, name: str | None) -> None:
        if name is not None:
            self.choose(self.selection().with_list(name))

    def _list_chip(self, lists: SavedLists) -> ListChip:
        held = cast("LabRead | None", self._held())
        wanted = self.selection().source
        offered = offered_list(lists.names, wanted, self._lab.last_list)
        shown = wanted if held is None else held.source
        listed = None if shown is None else shown.list_name
        chosen = listed is not None and listed == offered
        return ListChip(offered, chosen, bool(lists.names))

    def _following_source(self) -> LabSource | None:
        lists = self._lab.instrument_lists
        if lists is None:
            return None
        held = cast("LabRead | None", self._held())
        wanted = self.selection().source
        offered = offered_list(lists.names, wanted, self._lab.last_list)
        current = wanted if held is None else held.source
        return next_lab_source(self._shown_sources()[0], offered, current)
