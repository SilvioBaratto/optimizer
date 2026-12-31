"""The VIEWS screen: typed views and what they do to each name's return and risk.

``TypedViewsView`` shares its source, window and left-out names with LIST, CORR and
EST. Under the source chips come the method, Black-Litterman's starting point and the
typed views, then each name's figures before and after. ``c`` types a view in a form,
``d`` removes the one under the cursor, ``m`` switches the method and ``z`` the starting
point. The figures are kept by their inputs, so only a change of those or of the views
computes again. The words are made by :mod:`fund.tui._views.views_model`.

At module scope this imports Textual, Rich, the stdlib and pure or light modules; the
figures are computed by a module imported on the worker thread.
"""

from __future__ import annotations

from functools import partial
from typing import TYPE_CHECKING, Any, ClassVar, Protocol, cast

from rich.style import Style
from rich.text import Text
from textual.binding import Binding
from textual.containers import VerticalScroll
from textual.geometry import Region
from textual.message import Message
from textual.widgets import Static

from fund.lab_types import ViewMethod, ViewStart, black_litterman_allows
from fund.tui._views.analysis_chips import ViewChips
from fund.tui._views.analysis_reads import answering
from fund.tui._views.lab_view import LabView
from fund.tui._views.sourced_view import FIGURES_ID, LEAVE_OUT_BINDINGS
from fund.tui._views.views_dialogs import AddViewScreen
from fund.tui._views.views_form_model import form_names
from fund.tui._views.views_model import (
    figure_lines,
    footnotes,
    missing_sentence,
    view_lines,
)
from fund.tui._views.views_model import working_sentence as computation_words

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    from textual import events
    from textual.app import ComposeResult
    from textual.binding import BindingType

    from fund.analysis_types import AnalysisSource, SourceOption
    from fund.lab_types import LabBook, LabSource, View
    from fund.lab_views_book import ViewsAnalysis
    from fund.tui._views.analysis_reads import FiguresKey
    from fund.tui._views.instrument_detail import DetailAnswer, DetailIdentity
    from fund.tui._views.lab_reads import LabRead
    from fund.tui._views.views_form_model import FormNames
    from fund.tui._views.views_model import ViewLine

__all__ = ["TypedViewsView", "ViewList", "ViewShell"]

_CHIPS_ID = "views-chips"
_LIST_ID = "views-list"
_SCROLL_ID = "views-scroll"
_SCROLLBAR_COLUMNS = 2
_DIM = Style(dim=True)


class ViewShell(Protocol):
    """What the screen needs of the app, beyond what every list screen reads."""

    def views_of(self, source: LabSource) -> tuple[View, ...]:
        """Return the views typed on ``source``."""
        ...

    def add_view(self, source: LabSource, view: View) -> None:
        """Keep a view with ``source``."""
        ...

    def remove_view(self, source: LabSource, view: View) -> None:
        """Take a view off ``source``."""
        ...


class ViewList(Static):
    """The typed views, one block of lines each; a click picks a view."""

    class Picked(Message):
        """The user clicked a view.

        Attributes:
            view: Its position among the views.
        """

        def __init__(self, view: int) -> None:
            super().__init__()
            self.view = view

    def __init__(self, **kwargs: Any) -> None:
        """Build an empty list.

        Args:
            **kwargs: Passed to the widget.
        """
        super().__init__("", markup=False, **kwargs)
        self._lines: tuple[ViewLine, ...] = ()

    def show(self, lines: Sequence[ViewLine]) -> None:
        """Draw the lines, the views not applied dimmed.

        Args:
            lines: The lines, each already narrow enough for one row.
        """
        self._lines = tuple(lines)
        drawn = (
            Text(line.text, style=_DIM if line.dim else "") for line in self._lines
        )
        self.update(Text("\n").join(drawn))

    def region_of(self, view: int) -> Region:
        """Return the rows that show a view, with the heading for the first one.

        Args:
            view: The position of a view.

        Returns:
            The rows, or the top row when the view is not drawn.
        """
        rows = [row for row, line in enumerate(self._lines) if line.view == view]
        if not rows:
            return Region(0, 0, 1, 1)
        top = 0 if view == 0 else rows[0]
        return Region(0, top, 1, rows[-1] - top + 1)

    def on_click(self, event: events.Click) -> None:
        """Pick the view under the pointer."""
        if 0 <= event.y < len(self._lines):
            view = self._lines[event.y].view
            if view is not None:
                event.stop()
                self.post_message(self.Picked(view))


class TypedViewsView(LabView):
    """Typed views on the names of the source, and each name's figures under them.

    ``x`` and ``X`` leave out the names that limit the history and put them back. The
    arrow keys move among the views and, past the first and the last, scroll the
    figures.
    """

    BODY_SCROLL_ID: ClassVar[str | None] = _SCROLL_ID

    BINDINGS: ClassVar[list[BindingType]] = [
        *LEAVE_OUT_BINDINGS,
        Binding("c", "add_view", "Add view"),
        Binding("d", "remove_view", "Remove view"),
        Binding("m", "next_method", "Method"),
        Binding("z", "next_start", "Start from"),
        Binding("up", "view_cursor(-1)", "Up", show=False),
        Binding("down", "view_cursor(1)", "Down", show=False),
    ]

    DEFAULT_CSS = f"""
    TypedViewsView #{_CHIPS_ID} {{ height: auto; }}
    TypedViewsView #{_LIST_ID} {{ height: auto; max-height: 6; }}
    TypedViewsView #{_SCROLL_ID} {{ height: 1fr; }}
    TypedViewsView #{FIGURES_ID} {{ height: auto; }}
    """

    def __init__(self, view_key: str, view_title: str, **kwargs: Any) -> None:
        super().__init__(view_key, view_title, **kwargs)
        self._method = ViewMethod.ENTROPY_POOLING
        self._start = ViewStart.CANDIDATES
        self._cursor = 0

    def compose_chips(self) -> ComposeResult:
        """Yield the source chips, the method chips and the typed views."""
        yield from super().compose_chips()
        yield ViewChips(id=_CHIPS_ID)
        with VerticalScroll(id=_LIST_ID, can_focus=False):
            yield ViewList()

    def compose_body(self) -> ComposeResult:
        """Yield the figures and the notes, which scroll."""
        with VerticalScroll(id=_SCROLL_ID, can_focus=False):
            yield Static("", id=FIGURES_ID, markup=False)

    # --- the frame's computation and words ------------------------------------------

    def figure_options(self) -> dict[str, Any]:
        """Return the method, the starting point and the views of the source."""
        blending = self._method is ViewMethod.BLACK_LITTERMAN
        return {
            "method": self._method,
            # Entropy pooling ignores the start, which must not make it compute again.
            "start": self._start if blending else ViewStart.CANDIDATES,
            "views": self._views(),
        }

    def compute(
        self, request: int, identity: DetailIdentity, book: LabBook
    ) -> Callable[[], DetailAnswer]:
        """Build the computation of the figures under the views.

        Args:
            request: The number to stamp on the answer.
            identity: What the computation is for.
            book: What was read about the source.

        Returns:
            A function that never raises; its answer's outcome is a ``ViewsAnalysis``
            or the exception.
        """
        key = cast("FiguresKey", identity.detail_key)
        options = dict(key.options)

        def work() -> ViewsAnalysis:
            # skfolio is loaded here, so the cockpit's import stays light.
            from fund.lab_views_book import book_views

            return book_views(book, window=key.window, dropped=key.dropped, **options)

        return answering(request, identity, self.reusing(identity, work))

    def working_sentence(self, book: LabBook) -> str:
        """Say what is being worked out.

        Args:
            book: What was read about the source.

        Returns:
            The sentence.
        """
        return computation_words(
            self.analysed_names(), len(self._views()), self._method
        )

    def figures_sentence(self, book: Any, analysis: Any) -> str:
        """Say why figures are missing, naming the views concerned."""
        return missing_sentence(book, analysis)

    def can_draw(self, analysis: ViewsAnalysis) -> bool:
        """Say whether there are figures, at least those before the views.

        Args:
            analysis: The figures of the choice now shown.

        Returns:
            ``False`` without a single figure.
        """
        result = analysis.result
        return result is not None and bool(result.before) and bool(analysis.names)

    def draw_body(self, analysis: ViewsAnalysis, book: LabBook) -> None:
        """Draw the figures and what there is to know about them.

        Args:
            analysis: The figures of the choice shown.
            book: What they were computed from.
        """
        self.keep_figures(analysis)
        # Loads numpy and pandas, which the read of the book already has.
        from fund.lab_estimates import candidate_marks

        table = figure_lines(analysis, width=self.size.width - _SCROLLBAR_COLUMNS)
        notes = footnotes(
            analysis,
            candidate_marks(book.candidate_method),
            listed=book.weights is None,
        )
        self.query_one(f"#{FIGURES_ID}", Static).update("\n".join((*table, "", *notes)))

    # --- the chips and the list of views --------------------------------------------

    def show_chips(
        self, options: tuple[SourceOption, ...], chosen: AnalysisSource | None
    ) -> None:
        """Draw the source chips, the method chips and the typed views.

        Args:
            options: The holdings and candidates, empty without a portfolio.
            chosen: The source to mark, or ``None`` for a list or none.
        """
        super().show_chips(options, chosen)
        self.query_one(ViewChips).show(
            self._method,
            self._start,
            blendable=self._blendable(),
            width=self.size.width,
        )
        self._show_views()

    def _show_views(self) -> None:
        scroll = self.query_one(f"#{_LIST_ID}", VerticalScroll)
        source = self._held_source()
        scroll.display = source is not None
        if source is None:
            return
        # A source is only held once its book has been read.
        book = cast("LabBook", cast("LabRead", self._held()).book)
        views = self._views()
        lines = view_lines(
            views,
            self._analysis(),
            book.sectors,
            cursor=self._at(views),
            width=self.size.width - _SCROLLBAR_COLUMNS,
            saved=source.list_name is not None,
            unpriced=frozenset(ticker for ticker, _ in book.left_out),
        )
        drawn = scroll.query_one(ViewList)
        drawn.show(lines)
        if views:
            # The new rows have no place until the list has been laid out again.
            self.call_after_refresh(
                scroll.scroll_to_region,
                drawn.region_of(self._at(views)),
                animate=False,
            )

    # --- keys and clicks ------------------------------------------------------------

    def action_add_view(self) -> None:
        """Ask for a view on the names of the source."""
        source, names = self._held_source(), self._form_source()
        if source is not None and names is not None:
            self.app.push_screen(
                AddViewScreen(names), partial(self._view_typed, source)
            )

    def action_remove_view(self) -> None:
        """Take off the view under the cursor."""
        source, views = self._held_source(), self._views()
        if source is not None and views:
            self._viewer.remove_view(source, views[self._at(views)])

    def action_next_method(self) -> None:
        """Apply the views the other way."""
        other = (
            ViewMethod.ENTROPY_POOLING
            if self._method is ViewMethod.BLACK_LITTERMAN
            else ViewMethod.BLACK_LITTERMAN
        )
        self._choose_method(other)

    def action_next_start(self) -> None:
        """Start Black-Litterman from the other estimates."""
        other = (
            ViewStart.CANDIDATES
            if self._start is ViewStart.EQUILIBRIUM
            else ViewStart.EQUILIBRIUM
        )
        self._choose_start(other)

    def action_view_cursor(self, step: int) -> None:
        """Move among the views, scrolling the figures past the first and the last.

        Args:
            step: ``-1`` for the view above, ``1`` for the one below.
        """
        views = self._views()
        moved = self._at(views) + step
        if views and 0 <= moved < len(views):
            self._cursor = moved
            self.redraw()
        else:
            self.action_scroll_body("scroll_up" if step < 0 else "scroll_down")

    def check_action(self, action: str, parameters: tuple[object, ...]) -> bool:
        """Say whether a key would do anything now, which greys out its chip."""
        if action == "add_view":
            return self._form_source() is not None
        if action == "remove_view":
            return bool(self._views())
        if action == "next_method":
            return self._method is ViewMethod.BLACK_LITTERMAN or self._blendable()
        if action == "next_start":
            return self._method is ViewMethod.BLACK_LITTERMAN
        return super().check_action(action, parameters)

    def on_view_chips_method_picked(self, message: ViewChips.MethodPicked) -> None:
        """Apply the views the way that was clicked."""
        message.stop()
        self._choose_method(message.method)

    def on_view_chips_start_picked(self, message: ViewChips.StartPicked) -> None:
        """Start from the estimates that were clicked."""
        message.stop()
        self._choose_start(message.start)

    def on_view_list_picked(self, message: ViewList.Picked) -> None:
        """Put the cursor on the view that was clicked."""
        message.stop()
        self._cursor = message.view
        self.redraw()

    # --- what is held ---------------------------------------------------------------

    @property
    def _viewer(self) -> ViewShell:
        return cast("ViewShell", self.app)

    def _held_source(self) -> LabSource | None:
        held = cast("LabRead | None", self._held())
        return None if held is None or held.book is None else held.source

    def _views(self) -> tuple[View, ...]:
        source = self._held_source()
        return () if source is None else self._viewer.views_of(source)

    def _at(self, views: Sequence[View]) -> int:
        # A view removed, or another source, can leave the cursor past the end.
        return max(0, min(self._cursor, len(views) - 1))

    def _form_source(self) -> FormNames | None:
        """What a view can be typed on now; ``None`` when nothing can."""
        held = cast("LabRead | None", self._held())
        if held is None or held.book is None:
            return None
        analysis = cast("ViewsAnalysis | None", self._analysis())
        if analysis is None:
            dropped = self.dropped_names()
            columns = held.book.prices.columns
            names = tuple(str(name) for name in columns if name not in dropped)
        else:
            names = () if analysis.result is None else analysis.names
        return form_names(names, held.book.sectors) if names else None

    def _blendable(self) -> bool:
        """Whether Black-Litterman takes every view that is applied."""
        views = self._views()
        analysis = cast("ViewsAnalysis | None", self._analysis())
        if analysis is not None and analysis.result is not None:
            inactive = analysis.result.inactive
            views = tuple(v for i, v in enumerate(views) if i not in inactive)
        return black_litterman_allows(views)

    def _choose_method(self, method: ViewMethod) -> None:
        if (
            method is ViewMethod.ENTROPY_POOLING
            or method is self._method
            or self._blendable()
        ):
            self._method = method
            self.update_analysis()

    def _choose_start(self, start: ViewStart) -> None:
        if self._method is ViewMethod.BLACK_LITTERMAN:
            self._start = start
            self.update_analysis()

    def _view_typed(self, source: LabSource, view: View | None) -> None:
        if view is not None:
            self._cursor = len(self._viewer.views_of(source))
            self._viewer.add_view(source, view)
