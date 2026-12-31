"""The CORR screen: how the names of a saved list, the holdings or a candidate moved.

``CorrelationView`` shares its source, window and left-out names with LIST. It draws a
heatmap of correlation or covariance over the days the names share, in the order of a
grouping tree, and reads out the chosen cell. When the names outnumber the rows the
screen can draw, each row is a group, which can be opened. What is computed follows from
the screen's choices, its width and the rows its other lines leave for the heatmap, as
laid out; a level already worked out for the same inputs is kept and not computed again.
The words are made by :mod:`fund.tui._views.corr_model`.

At module scope this imports Textual, the stdlib and pure or light modules; the figures
are computed by a module imported on the worker thread.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, ClassVar, cast

from textual.binding import Binding
from textual.containers import VerticalScroll
from textual.widgets import Static

from fund.lab_types import CorrFigure, Grouping, Similarity
from fund.tui._views.analysis_model import next_member
from fund.tui._views.analysis_reads import answering
from fund.tui._views.corr_model import (
    effective_similarity,
    flat_line,
    group_line,
    group_lines,
    heat_rows,
    missing_sentence,
    next_similarity,
    readout,
    readout_lines,
    rows_that_fit,
    settings_line,
    similarity_notes,
    tree_width,
)
from fund.tui._views.corr_model import working_sentence as computation_words
from fund.tui._views.lab_view import LabView
from fund.tui._views.sourced_view import LEAVE_OUT_BINDINGS
from fund.tui._views.table_widgets import set_line
from fund.tui._views.tree_heatmap import LINES_ABOVE, TreeHeatmap

if TYPE_CHECKING:
    from collections.abc import Callable

    from textual.app import ComposeResult
    from textual.binding import BindingType
    from textual.events import Resize

    from fund.lab_types import CorrAnalysis, CorrView, LabBook
    from fund.tui._views.analysis_reads import FiguresKey
    from fund.tui._views.instrument_detail import DetailAnswer, DetailIdentity
    from fund.tui._views.lab_reads import LabRead

__all__ = ["CorrelationView"]

_SETTINGS_ID = "corr-settings"
_NOTES_ID = "corr-notes"
_GROUP_ID = "corr-group"
_READOUT_ID = "corr-readout"
_SCROLL_ID = "corr-scroll"
# The levels worked out that are kept: going back and forth costs nothing, and a
# screen resized many times does not keep them all.
_KEPT_LEVELS = 16
# Only until the screen is first laid out and measured: the chips, one header line, the
# settings, the readout and the column marks are taken to be beside the rows.
_FIRST_GUESS_BESIDE = 6


class CorrelationView(LabView):
    """The heatmap of the source, its tree and its groups.

    The arrows move the chosen cell and ``enter`` opens the group of its row, from which
    ``backspace`` returns. ``v`` switches between correlation and covariance, ``m``
    takes the next similarity and ``h`` the next grouping. ``x`` and ``X`` leave out the
    names that limit the history and put them back.
    """

    BODY_SCROLL_ID: ClassVar[str | None] = _SCROLL_ID

    BINDINGS: ClassVar[list[BindingType]] = [
        *LEAVE_OUT_BINDINGS,
        Binding("v", "next_figure", "Figure"),
        Binding("m", "next_similarity", "Similarity"),
        Binding("h", "next_grouping", "Grouping"),
        Binding("enter", "open_group", "Open group"),
        Binding("backspace", "close_group", "Back"),
        Binding("up", "move_cursor(-1, 0)", "Up", show=False),
        Binding("down", "move_cursor(1, 0)", "Down", show=False),
        Binding("left", "move_cursor(0, -1)", "Left", show=False),
        Binding("right", "move_cursor(0, 1)", "Right", show=False),
    ]

    DEFAULT_CSS = f"""
    CorrelationView #{_SETTINGS_ID} {{ height: auto; }}
    CorrelationView #{_NOTES_ID} {{ height: auto; color: $text-muted; }}
    CorrelationView #{_GROUP_ID} {{ height: auto; color: $text-muted; }}
    CorrelationView #{_READOUT_ID} {{ height: auto; text-style: bold; }}
    CorrelationView #{_SCROLL_ID} {{ height: 1fr; }}
    """

    def __init__(self, view_key: str, view_title: str, **kwargs: Any) -> None:
        super().__init__(view_key, view_title, **kwargs)
        self._shown_figure = CorrFigure.CORRELATION
        self._similarity = Similarity.PEARSON
        self._grouping = Grouping.WARD
        # The rows opened are numbers of rows, so they hold only for the inputs that
        # made the tree.
        self._opened: tuple[int, ...] = ()
        self._opened_basis: tuple[object, ...] | None = None
        self._levels: dict[DetailIdentity, CorrAnalysis] = {}
        self._drawn_members: tuple[tuple[str, ...], ...] = ()
        self._next_cursor: tuple[int, int] | None = None
        # The rows the laid-out screen leaves for the heatmap; None before the first
        # layout with figures.
        self._room: int | None = None

    def compose_body(self) -> ComposeResult:
        """Yield the settings, the notes, the readout and the heatmap."""
        yield Static("", id=_SETTINGS_ID, markup=False)
        yield Static("", id=_NOTES_ID, markup=False)
        yield Static("", id=_GROUP_ID, markup=False)
        yield Static("", id=_READOUT_ID, markup=False)
        with VerticalScroll(id=_SCROLL_ID, can_focus=False):
            yield TreeHeatmap()

    # --- the frame's computation and words ------------------------------------------

    def figure_options(self) -> dict[str, Any]:
        """Return the choices of this screen and what fits on it."""
        rows, open_rows = self._rows_fitting()
        return {
            "figure": self._shown_figure,
            "similarity": self._similarity_used(),
            "grouping": self._grouping,
            "max_rows": rows,
            "open_rows": open_rows,
            "tree_width": tree_width(self.size.width),
            "path": self._opened,
        }

    def figures_task(self) -> tuple[DetailIdentity, Any] | None:
        """Compute nothing before the screen's size says how many rows fit."""
        return super().figures_task() if self.size.height else None

    def compute(
        self, request: int, identity: DetailIdentity, book: LabBook
    ) -> Callable[[], DetailAnswer]:
        """Build the computation of one level of the heatmap.

        Args:
            request: The number to stamp on the answer.
            identity: What the computation is for.
            book: What was read about the source.

        Returns:
            A function that never raises; its answer's outcome is a ``CorrAnalysis``
            or the exception.
        """
        key = cast("FiguresKey", identity.detail_key)
        options = dict(key.options)
        kept = self._levels.get(identity)

        def work() -> CorrAnalysis:
            if kept is not None:
                return kept
            # skfolio and scipy are loaded here, so the cockpit's import stays light.
            from fund.lab_correlation import book_correlation

            return book_correlation(
                book, window=key.window, dropped=key.dropped, **options
            )

        return answering(request, identity, work)

    def working_sentence(self, book: LabBook) -> str:
        """Say what is being worked out.

        Args:
            book: What was read about the source.

        Returns:
            The sentence.
        """
        return computation_words(
            self._names(), self._shown_figure, self._similarity_used(), self._grouping
        )

    def figures_sentence(self, book: Any, analysis: Any) -> str:
        """Say why there is no heatmap."""
        return missing_sentence(book, analysis)

    def can_draw(self, analysis: CorrAnalysis) -> bool:
        """Say whether two rows can be compared.

        Args:
            analysis: The figures of the choice now shown.

        Returns:
            ``False`` without two rows.
        """
        return analysis.view is not None and len(analysis.view.labels) > 1

    def draw_body(self, analysis: CorrAnalysis, book: Any) -> None:
        """Draw the level, keeping the cursor while the names are the same.

        Args:
            analysis: The figures of the choice shown.
            book: What they were computed from.
        """
        self._keep(analysis)
        # The frame asks only when :meth:`can_draw` allows, which needs a view.
        view = cast("CorrView", analysis.view)
        heatmap = self.query_one(TreeHeatmap)
        cursor = heatmap.cursor_cell
        if view.members != self._drawn_members:
            self._drawn_members = view.members
            cursor, self._next_cursor = self._next_cursor or (0, 1), None
        heatmap.show_rows(heat_rows(view, self._shown_figure), cursor)
        settings = settings_line(
            self._shown_figure,
            self._similarity_used(),
            self._grouping,
            self.content_size.width,
        )
        notes = (
            *similarity_notes(self._similarity, analysis.names),
            flat_line(view.flat),
        )
        self._say(_SETTINGS_ID, settings)
        self._say(_NOTES_ID, "\n".join(line for line in notes if line))
        self._say(_GROUP_ID, group_line(view))
        self._read_out(view)

    # --- the workspace --------------------------------------------------------------

    def on_mount(self) -> None:
        """Measure the room for the rows after every layout of the screen."""
        # Not only on a resize: a line above the heatmap can come, go or wrap.
        self.screen.screen_layout_refresh_signal.subscribe(
            self, self._measure_room, immediate=True
        )

    def update_analysis(self) -> None:
        """Leave the opened groups when their tree changes, then follow the frame."""
        basis = (
            self._book_serial,
            self.selection().window,
            self.dropped_names(),
            self._similarity_used(),
            self._grouping,
            self._rows_fitting(),
        )
        if basis != self._opened_basis:
            self._opened, self._opened_basis = (), basis
        super().update_analysis()

    def on_resize(self, event: Resize) -> None:
        """Compute again when another number of rows or another tree fits."""
        self.update_analysis()

    # --- keys and clicks ------------------------------------------------------------

    def action_next_figure(self) -> None:
        """Switch between correlation and covariance."""
        self._shown_figure = next_member(self._shown_figure)
        self.update_analysis()

    def action_next_similarity(self) -> None:
        """Order the names by the next similarity that is quick enough."""
        self._similarity = next_similarity(self._similarity_used(), self._names())
        self.update_analysis()

    def action_next_grouping(self) -> None:
        """Join the tree the next way."""
        self._grouping = next_member(self._grouping)
        self.update_analysis()

    def action_move_cursor(self, down: int, right: int) -> None:
        """Move the chosen cell.

        Args:
            down: Rows to move down, negative to move up.
            right: Columns to move right, negative to move left.
        """
        if self.body_shown:
            self.query_one(TreeHeatmap).move_cursor(down, right)

    def action_open_group(self) -> None:
        """Show the names of the group of the cursor's row."""
        if self.body_shown:
            self.query_one(TreeHeatmap).open_row()

    def action_close_group(self) -> None:
        """Return to the level the open group is part of."""
        if not self._opened:
            return
        row = self._opened[-1]
        self._opened, self._next_cursor = self._opened[:-1], (row, row)
        self.update_analysis()

    def check_action(self, action: str, parameters: tuple[object, ...]) -> bool:
        """Say whether a key would do anything now, which greys out its chip."""
        if action == "open_group":
            return self.body_shown and self.query_one(TreeHeatmap).on_group
        if action == "close_group":
            return bool(self._opened)
        return super().check_action(action, parameters)

    def on_tree_heatmap_cell_chosen(self, message: TreeHeatmap.CellChosen) -> None:
        """Read out the cell now chosen."""
        message.stop()
        view = self._view_shown()
        if view is not None:
            self._read_out(view)
        self._shell._refresh_chips()

    def on_tree_heatmap_group_opened(self, message: TreeHeatmap.GroupOpened) -> None:
        """Open the group that was asked for."""
        message.stop()
        view = self._view_shown()
        if view is not None:
            self._opened = (*view.path, message.row)
            self.update_analysis()

    # --- the room for the rows ------------------------------------------------------

    def _rows_fitting(self) -> tuple[int, int]:
        """The rows the top level can have, and those an open group can."""
        width, names = self.size.width, self._names()
        room = self._room
        if room is None:
            room = self.size.height - _FIRST_GUESS_BESIDE
        return (
            rows_that_fit(room, width, names),
            rows_that_fit(room - group_lines(width), width, names),
        )

    def _measure_room(self, _screen: object) -> None:
        # A hidden screen, or one without figures, has no sizes to go by.
        if not (self.display and self.region and self.body_shown):
            return
        room = self._room_laid_out()
        if room != self._room:
            self._room = room
            # The layout is still under way: the screen is changed after it.
            self.call_next(self.update_analysis)

    def _room_laid_out(self) -> int:
        """The screen rows the present layout leaves for the rows of the heatmap."""
        # The note about an open group and the readout follow what is on screen, and so
        # the grouping: their lines are counted as free and a number that does not
        # follow it is kept for the readout, or the grouping would never settle.
        free = self.query_one(f"#{_SCROLL_ID}").outer_size.height
        for line_id in (_GROUP_ID, _READOUT_ID):
            line = self.query_one(f"#{line_id}", Static)
            free += line.outer_size.height if line.display else 0
        return free - readout_lines(self.size.width) - LINES_ABOVE

    # --- what is held ---------------------------------------------------------------

    def _names(self) -> int:
        """How many names with prices are analysed; 0 before they are read."""
        held = cast("LabRead | None", self._held())
        if held is None or held.book is None:
            return 0
        dropped = self.dropped_names()
        return sum(1 for ticker in held.book.prices.columns if ticker not in dropped)

    def _similarity_used(self) -> Similarity:
        return effective_similarity(self._similarity, self._names())

    def _view_shown(self) -> CorrView | None:
        analysis = cast("CorrAnalysis | None", self._analysis())
        return None if analysis is None else analysis.view

    def _keep(self, analysis: CorrAnalysis) -> None:
        task = self.figures_task()
        if task is None:
            return
        self._levels[task[0]] = analysis
        while len(self._levels) > _KEPT_LEVELS:
            del self._levels[next(iter(self._levels))]

    def _read_out(self, view: CorrView) -> None:
        row, column = self.query_one(TreeHeatmap).cursor_cell
        self._say(_READOUT_ID, readout(view, row, column, self._shown_figure))

    def _say(self, widget_id: str, text: str) -> None:
        set_line(self.query_one(f"#{widget_id}", Static), text)
