"""The EST screen: each name's return and volatility under each estimation method.

``EstimatesView`` shares its source, window and left-out names with LIST and CORR. Under
the source chips it has one chip per method, switched on and off by a click or in the
chooser on ``m``; a risk method too slow for so many names is greyed with the reason.
The figures are of the days the names share, and are kept by their inputs, so only a
change of those computes again. The words are made by
:mod:`fund.tui._views.est_model`.

At module scope this imports Textual, the stdlib and pure or light modules; the figures
are computed by a module imported on the worker thread.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, ClassVar, cast

from textual.binding import Binding
from textual.containers import VerticalScroll
from textual.widgets import Static

from fund.lab_types import RETURN_METHODS, RISK_METHODS
from fund.tui._views.analysis_chips import MethodChip, MethodChips
from fund.tui._views.analysis_reads import answering
from fund.tui._views.est_dialogs import ChooseMethodsScreen
from fund.tui._views.est_model import (
    MethodChoice,
    estimate_rows,
    figure_notes,
    greyed_methods,
    greyed_notes,
    mark_note,
    method_label,
    missing_sentence,
)
from fund.tui._views.est_model import working_sentence as computation_words
from fund.tui._views.lab_view import LabView
from fund.tui._views.sourced_view import FIGURES_ID, LEAVE_OUT_BINDINGS

if TYPE_CHECKING:
    from collections.abc import Callable, Collection, Sequence

    from textual.app import ComposeResult
    from textual.binding import BindingType

    from fund.analysis_types import AnalysisSource, SourceOption
    from fund.lab_types import EstAnalysis, Estimates, LabBook
    from fund.tui._views.analysis_reads import FiguresKey
    from fund.tui._views.instrument_detail import DetailAnswer, DetailIdentity
    from fund.tui._views.lab_reads import LabRead

__all__ = ["EstimatesView"]

_METHODS_ID = "est-methods"
_SCROLL_ID = "est-scroll"
_SCROLLBAR_COLUMNS = 2
# Marks no method, before it is known what the source's run used.
_UNMARKED = ("", "", True)


class EstimatesView(LabView):
    """The methods side by side for the names of the source.

    ``m`` chooses the methods, as a click on a method's chip switches one. ``x`` and
    ``X`` leave out the names that limit the history and put them back.
    """

    BODY_SCROLL_ID: ClassVar[str | None] = _SCROLL_ID

    BINDINGS: ClassVar[list[BindingType]] = [
        *LEAVE_OUT_BINDINGS,
        Binding("m", "choose_methods", "Methods"),
    ]

    DEFAULT_CSS = f"""
    EstimatesView #{_METHODS_ID} {{ height: auto; }}
    EstimatesView #{_SCROLL_ID} {{ height: 1fr; }}
    EstimatesView #{FIGURES_ID} {{ height: auto; }}
    """

    def __init__(self, view_key: str, view_title: str, **kwargs: Any) -> None:
        super().__init__(view_key, view_title, **kwargs)
        self._choice = MethodChoice()

    def compose_chips(self) -> ComposeResult:
        """Yield the source chips and, under them, the method chips."""
        yield from super().compose_chips()
        yield MethodChips(id=_METHODS_ID)

    def compose_body(self) -> ComposeResult:
        """Yield the notes and tables, which scroll."""
        with VerticalScroll(id=_SCROLL_ID, can_focus=False):
            yield Static("", id=FIGURES_ID, markup=False)

    # --- the frame's computation and words ------------------------------------------

    def figure_options(self) -> dict[str, Any]:
        """Return the methods to compute: those switched on that are quick enough."""
        greyed = greyed_methods(self.analysed_names())
        return {
            "return_methods": self._choice.returns,
            "risk_methods": tuple(
                method for method in self._choice.risks if method not in greyed
            ),
        }

    def compute(
        self, request: int, identity: DetailIdentity, book: LabBook
    ) -> Callable[[], DetailAnswer]:
        """Build the computation of the estimates.

        Args:
            request: The number to stamp on the answer.
            identity: What the computation is for.
            book: What was read about the source.

        Returns:
            A function that never raises; its answer's outcome is an ``EstAnalysis``
            or the exception.
        """
        key = cast("FiguresKey", identity.detail_key)
        options = dict(key.options)

        def work() -> EstAnalysis:
            # skfolio is loaded here, so the cockpit's import stays light.
            from fund.lab_estimates import book_estimates

            return book_estimates(
                book, window=key.window, dropped=key.dropped, **options
            )

        return answering(request, identity, self.reusing(identity, work))

    def working_sentence(self, book: LabBook) -> str:
        """Say what is being worked out.

        Args:
            book: What was read about the source.

        Returns:
            The sentence.
        """
        methods = sum(len(chosen) for chosen in self.figure_options().values())
        return computation_words(self.analysed_names(), methods)

    def figures_sentence(self, book: Any, analysis: Any) -> str:
        """Say why there are no tables."""
        return missing_sentence(book, analysis)

    def can_draw(self, analysis: EstAnalysis) -> bool:
        """Say whether any method has a column.

        Args:
            analysis: The figures of the choice now shown.

        Returns:
            ``False`` without figures, or with no method switched on.
        """
        figures = analysis.figures
        if figures is None:
            return False
        columns = (
            figures.returns_by_method,
            figures.volatility_by_method,
            figures.failed,
        )
        return any(columns)

    def draw_body(self, analysis: EstAnalysis, book: LabBook) -> None:
        """Draw the notes and the two tables.

        Args:
            analysis: The figures of the choice shown.
            book: What they were computed from.
        """
        self.keep_figures(analysis)
        # The frame asks only when :meth:`can_draw` allows, which needs figures.
        figures = cast("Estimates", analysis.figures)
        notes = figure_notes(figures, listed=book.weights is None)
        rows = estimate_rows(
            figures, self._marks(book), width=self.size.width - _SCROLLBAR_COLUMNS
        )
        lines = (*notes, "", *rows) if notes else rows
        self.query_one(f"#{FIGURES_ID}", Static).update("\n".join(lines))

    # --- the method chips -----------------------------------------------------------

    def show_chips(
        self, options: tuple[SourceOption, ...], chosen: AnalysisSource | None
    ) -> None:
        """Draw the source chips and the method chips.

        Args:
            options: The holdings and candidates, empty without a portfolio.
            chosen: The source to mark, or ``None`` for a list or none.
        """
        super().show_chips(options, chosen)
        held = cast("LabRead | None", self._held())
        book = None if held is None else held.book
        marks = _UNMARKED if book is None else self._marks(book)
        names = self.analysed_names()
        greyed = greyed_methods(names)
        choice = self._choice
        self.query_one(MethodChips).show(
            _method_chips(RETURN_METHODS, choice.returns, (), marks, risk=False),
            _method_chips(RISK_METHODS, choice.risks, greyed, marks, risk=True),
            legend="" if book is None else mark_note(marks[2]),
            notes=greyed_notes(names),
            width=self.size.width,
        )

    # --- keys and clicks ------------------------------------------------------------

    def action_choose_methods(self) -> None:
        """Ask which methods to compare."""
        greyed = greyed_methods(self.analysed_names())
        self.app.push_screen(
            ChooseMethodsScreen(self._choice, greyed), self._methods_chosen
        )

    def on_method_chips_toggled(self, message: MethodChips.Toggled) -> None:
        """Switch the method that was clicked."""
        message.stop()
        self._methods_chosen(self._choice.toggling(message.method, risk=message.risk))

    # --- what is held ---------------------------------------------------------------

    def _methods_chosen(self, choice: MethodChoice | None) -> None:
        if choice is not None:
            self._choice = choice
            self.update_analysis()

    def _marks(self, book: LabBook) -> tuple[str, str, bool]:
        # Loads numpy and pandas, which the read of the book already has.
        from fund.lab_estimates import candidate_marks

        return candidate_marks(book.candidate_method)


def _method_chips(
    methods: Sequence[str],
    chosen: Collection[str],
    greyed: Collection[str],
    marks: tuple[str, str, bool],
    *,
    risk: bool,
) -> tuple[MethodChip, ...]:
    return tuple(
        MethodChip(
            method,
            method_label(method, risk=risk, marks=marks),
            method in chosen and method not in greyed,
            method in greyed,
        )
        for method in methods
    )
