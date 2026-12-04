"""The shell's workspace: the header layout selector, ticker label and size refit."""

from __future__ import annotations

from typing import TYPE_CHECKING

from textual.css.query import NoMatches
from textual.widgets import Select, Static

from fund.tui._mixins.host import ShellHost
from fund.tui.workspace import Arrangement, Workspace

if TYPE_CHECKING:
    from textual.geometry import Size

# Labels the header selector offers, in the order they are listed.
LAYOUT_OPTIONS: tuple[tuple[str, Arrangement], ...] = (
    ("One panel", Arrangement.ONE),
    ("Two side by side", Arrangement.SIDE_BY_SIDE),
    ("Two stacked", Arrangement.STACKED),
    ("Four panels", Arrangement.FOUR),
)


def layout_selector() -> Select[Arrangement]:
    """Build the header selector that picks the workspace arrangement.

    Returns:
        A ``Select`` with id ``hdr-layout`` offering :data:`LAYOUT_OPTIONS`, one panel
        selected and no blank choice.
    """
    return Select(
        LAYOUT_OPTIONS,
        id="hdr-layout",
        classes="hdr-picker",
        allow_blank=False,
        value=Arrangement.ONE,
    )


def ticker_text(symbol: str | None) -> str:
    """Return the header text for the workspace ticker.

    Args:
        symbol: The workspace ticker, or ``None`` when it has none.

    Returns:
        ``ticker: <SYMBOL>``, or ``ticker: -`` for none. The words carry the meaning, so
        an unset ticker is never shown only by an empty or dimmed label.
    """
    return f"ticker: {symbol or '-'}"


def ticker_indicator() -> Static:
    """Build the header label that shows the workspace ticker.

    Returns:
        A ``Static`` with id ``hdr-ticker`` reading ``ticker: -``. Markup is off because
        the ticker is text the user or a stored layout supplied, and ``[`` in it must
        not be read as a tag.
    """
    return Static(ticker_text(None), id="hdr-ticker", markup=False)


class WorkspaceMixin(ShellHost):
    """Which panels the workspace shows: the layout selector, ticker label and refit.

    The selector shows the arrangement the user asked for, not the one the terminal
    size forced, so a narrow terminal never overwrites the request that a wider one
    restores. Mixed into :class:`~fund.tui.app.ShellApp`.
    """

    def on_select_changed(self, event: Select.Changed) -> None:
        """Request the arrangement picked in the header layout selector.

        Textual calls this beside ``ShellApp.on_select_changed``, which answers only
        the portfolio picker; each ignores the other's ``Select``. A pick that
        reveals panels repaints them at once instead of leaving them stale until the
        next tick.
        """
        if event.select.id != "hdr-layout" or not isinstance(event.value, Arrangement):
            return
        # Textual posts a change for the initial value at mount; once the selector has
        # since followed a restored layout, that message is stale and must not undo it.
        if event.value is not event.select.value:
            return
        workspace = self.workspace
        shown_before = workspace.visible_keys()
        workspace.set_arrangement(
            event.value, width=self.size.width, height=self.size.height
        )
        self._repaint_if_reshaped(shown_before)

    def refit_workspace(self, size: Size) -> None:
        """Fit the workspace's requested arrangement to a new terminal size.

        A no-op before the workspace is mounted, which a resize can precede.

        Args:
            size: The new terminal size in columns and rows.
        """
        try:
            workspace = self.workspace
        except NoMatches:
            return
        shown_before = workspace.visible_keys()
        workspace.refit(size.width, size.height)
        self._repaint_if_reshaped(shown_before)

    def on_workspace_changed(self, message: Workspace.Changed) -> None:
        """Keep the header in step with the workspace after it changed.

        Closing a panel of four narrows the request itself, so the layout selector has
        to follow. The echo of that assignment is not a pick: it is prevented, and the
        layout handler would ignore it anyway as it asks for what is already
        requested. The ticker label shows the workspace ticker.
        """
        self._follow_layout_in_selector()
        self._follow_ticker_in_label()

    def _follow_layout_in_selector(self) -> None:
        try:
            select = self.query_one("#hdr-layout", Select)
            requested = self.workspace.snapshot().arrangement
        except NoMatches:
            return
        if select.value is not requested:
            with select.prevent(Select.Changed):
                select.value = requested

    def _follow_ticker_in_label(self) -> None:
        try:
            label = self.query_one("#hdr-ticker", Static)
            symbol = self.workspace.ticker
        except NoMatches:
            return
        label.update(ticker_text(symbol))

    def _repaint_if_reshaped(self, shown_before: tuple[str, ...]) -> None:
        """Repaint every visible view when the set of visible panels changed."""
        if self.workspace.visible_keys() != shown_before:
            self._refresh()
