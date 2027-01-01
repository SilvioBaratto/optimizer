"""The frame of the RISK and PORT screens.

``AnalysisView`` is a :class:`~fund.tui._views.sourced_view.SourcedView` over the header
portfolio and the choice the two screens share (source, window and left-out holdings,
held by the app), with the OPT copy the app holds as one more source, with or without a
portfolio. It reads the sources and the chosen one's book, computes
``analysis_figures`` from it and words the header.

A screen supplies its body through ``compose_body`` and ``draw_body`` and, when it
computes something of its own, ``figure_options``. The text is made by
:mod:`fund.tui._views.analysis_model`.

At module scope this imports Textual, the stdlib, the pure modules and the light
``fund.observe_analysis``, so ``import fund.tui.app`` stays light.
"""

from __future__ import annotations

from functools import partial
from typing import TYPE_CHECKING, ClassVar, Protocol, cast

from fund.analysis_types import AnalysisSource
from fund.tui._views.analysis_model import figures_sentence as missing_figures_sentence
from fund.tui._views.analysis_model import fitted_line
from fund.tui._views.analysis_model import header_lines as history_lines
from fund.tui._views.analysis_reads import (
    BookKey,
    make_book_read,
    make_figures_read,
)
from fund.tui._views.instrument_detail import DetailIdentity
from fund.tui._views.shell import _short_session
from fund.tui._views.sourced_view import (
    FIGURES_ID,
    LEAVE_OUT_BINDINGS,
    SourcedShell,
    SourcedView,
)

if TYPE_CHECKING:
    from collections.abc import Callable

    from textual.binding import BindingType

    from fund.analysis_types import Analysis, Book, OptCopy
    from fund.tui._views.analysis_model import AnalysisSelection
    from fund.tui._views.analysis_reads import SourceRead
    from fund.tui._views.instrument_detail import DetailAnswer

__all__ = ["FIGURES_ID", "AnalysisView"]

_BOOK_READ = "book"


class _AnalysisShell(SourcedShell, Protocol):
    """What RISK and PORT need of the app: the choice they share and the copy held."""

    analysis_selection: AnalysisSelection
    opt_copy: OptCopy | None

    def choose_analysis(self, selection: AnalysisSelection) -> None:
        """Replace the shared choice and let every visible screen follow it."""
        ...


class AnalysisView(SourcedView):
    """The risk or the behaviour of the header portfolio, or of a run's candidate.

    The keys, the chips and the two buttons are those of :class:`~fund.tui._views.
    sourced_view.SourcedView`; what they change is shared by RISK and PORT.
    """

    BINDINGS: ClassVar[list[BindingType]] = [*LEAVE_OUT_BINDINGS]

    @property
    def _shell(self) -> _AnalysisShell:
        return cast("_AnalysisShell", self.app)

    def selection(self) -> AnalysisSelection:
        """Return the choice the two screens share."""
        return self._shell.analysis_selection

    def choose(self, selection: AnalysisSelection) -> None:
        """Replace the shared choice, which the other screen follows.

        Args:
            selection: The new choice.
        """
        self._shell.choose_analysis(selection)

    def book_identity(self) -> DetailIdentity | None:
        """Identify the read by the header portfolio, the source picked and the copy.

        Returns:
            The identity, or ``None`` without a header portfolio and without a copy.
        """
        portfolio_id, copy = self._shell._portfolio_id, self._shell.opt_copy
        if portfolio_id is None and copy is None:
            return None
        symbol = "" if portfolio_id is None else str(portfolio_id)
        key = BookKey(self.selection().source, copy)
        return DetailIdentity(symbol, _BOOK_READ, key)

    def book_read(
        self, request: int, identity: DetailIdentity
    ) -> Callable[[], DetailAnswer]:
        """Build the read of the sources on offer and of the one to analyse.

        Args:
            request: The number to stamp on the answer.
            identity: What :meth:`book_identity` returned.

        Returns:
            The read; its answer's outcome is a ``SourceRead`` or the exception.
        """
        return make_book_read(
            request,
            identity,
            partial(_short_session, self._shell._session_factory),
            portfolio_id=self._shell._portfolio_id,
            today=self._today(),
        )

    def compute(
        self, request: int, identity: DetailIdentity, book: Book
    ) -> Callable[[], DetailAnswer]:
        """Build the computation of the risk and behaviour figures of a book.

        Args:
            request: The number to stamp on the answer.
            identity: What :meth:`figures_task` returned.
            book: What was read about the source.

        Returns:
            The computation; its answer's outcome is an ``Analysis`` or the exception.
        """
        return make_figures_read(request, identity, book)

    def header_lines(self, read: SourceRead, analysis: Analysis) -> tuple[str, ...]:
        """Say which history the figures cover and what they leave out.

        Args:
            read: The held read, with a book.
            analysis: The figures computed from that book.

        Returns:
            One sentence per line.
        """
        # The frame asks only once there are figures, which need a book.
        book = cast("Book", read.book)
        lines = history_lines(book, analysis, today=self._today(), option=read.option)
        copy = self._shell.opt_copy
        if book.source is not AnalysisSource.OPT or copy is None:
            return lines
        return (fitted_line(copy.label), *lines)

    def limiters(self, analysis: Analysis) -> tuple[str, ...]:
        """Name the holdings that cut the shared history short.

        Args:
            analysis: The figures of the choice now shown.

        Returns:
            Their tickers.
        """
        return analysis.period.limiters

    def can_draw(self, analysis: Analysis) -> bool:
        """Say whether there was history enough for figures.

        Args:
            analysis: The figures of the choice now shown.

        Returns:
            ``False`` when there are none.
        """
        return analysis.risk is not None

    def figures_sentence(self, book: Book, analysis: Analysis) -> str:
        """Say why the source has no figures.

        Args:
            book: What was read about the source.
            analysis: The figures computed from it.

        Returns:
            The sentence, or an empty string when there are figures.
        """
        return missing_figures_sentence(book, analysis)
