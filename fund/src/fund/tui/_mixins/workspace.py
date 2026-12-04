"""The shell's workspace layout: the header selector and the terminal-size refit."""

from __future__ import annotations

from typing import TYPE_CHECKING

from textual.css.query import NoMatches
from textual.widgets import Select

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


class WorkspaceMixin(ShellHost):
    """Which panels the workspace shows: the layout selector and the resize refit.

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
        """Show the requested arrangement in the selector after the workspace changed.

        Closing a panel of four narrows the request itself, so the selector has to
        follow. The echo of that assignment is not a pick: it is prevented, and the
        layout handler would ignore it anyway as it asks for what is already
        requested.
        """
        try:
            select = self.query_one("#hdr-layout", Select)
            requested = self.workspace.snapshot().arrangement
        except NoMatches:
            return
        if select.value is not requested:
            with select.prevent(Select.Changed):
                select.value = requested

    def _repaint_if_reshaped(self, shown_before: tuple[str, ...]) -> None:
        """Repaint every visible view when the set of visible panels changed."""
        if self.workspace.visible_keys() != shown_before:
            self._refresh()
