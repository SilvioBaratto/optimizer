"""Helper for the cockpit tests that need one view open in a running shell."""

from __future__ import annotations

from typing import TYPE_CHECKING

from textual.pilot import Pilot
from textual.widgets import ListView

if TYPE_CHECKING:
    from fund.tui.app import ShellApp
    from fund.tui.views import ShellView


async def open_view(app: ShellApp, key: str, pilot: Pilot | None = None) -> ShellView:
    """Open ``key`` the way a user does, through its sidebar item, and let it settle.

    Highlights ``#nav-<key>`` in the rail and selects it, which shows the view in the
    workspace, repaints it and moves focus into it. The rail never has to be focused
    or visible, so the helper also works at a width where it collapses.

    Args:
        app: A shell that is running under ``run_test``.
        key: The function to open, one of the sidebar keys.
        pilot: The pilot of the run; one is built over ``app`` when omitted.

    Returns:
        The view of ``key``, now the active panel.
    """
    settle = pilot or Pilot(app)
    await settle.pause()
    sidebar = app.query_one("#sidebar", ListView)
    sidebar.index = sidebar.children.index(app.query_one(f"#nav-{key}"))
    sidebar.action_select_cursor()
    # The pick is handled on a later loop turn than the one that posts it, and the
    # shown view sizes its table on the turn after that; a test that scrolls right
    # away would otherwise clamp against a table that has not laid out yet.
    await settle.pause()
    await settle.pause()
    return app.workspace.view(key)
