"""Helpers for the cockpit tests that need one view open in a running shell."""

from __future__ import annotations

import time
from typing import TYPE_CHECKING

import pytest
from textual.pilot import Pilot
from textual.widgets import Button, OptionList

from fund.tui.workspace import MenuBar, get_function

if TYPE_CHECKING:
    from collections.abc import Callable

    from textual.containers import VerticalScroll

    from fund.tui.app import ShellApp
    from fund.tui.views import ShellView

# The popup's border takes its first line, and a row is one line high.
POPUP_FIRST_ROW = 1
POPUP_ROW_COLUMN = 3
# A scroll that Textual defers runs within a few frames; a test that waits longer than
# this has a scroll that is never going to happen.
SCROLL_SETTLE_SECONDS = 2.0


async def scrolled_until(
    pilot: Pilot, scroll: VerticalScroll, reached: Callable[[], bool]
) -> None:
    """Pause until a scroll that Textual defers has happened, then let it repaint.

    ``scroll_end``, ``scroll_home``, ``scroll_to`` and the scroll keys post their move
    to run after the next screen refresh, so one ``pilot.pause()`` can return before the
    move and a test that reads ``scroll_y`` then sees the place it had before. The wait
    is a bounded loop of pauses, never a sleep.

    Args:
        pilot: The pilot of the run.
        scroll: The scrolling widget, named in the failure message.
        reached: Says whether the scroll the test asked for has happened.

    Raises:
        pytest.fail.Exception: ``reached`` still false after
            :data:`SCROLL_SETTLE_SECONDS`.
    """
    deadline = time.monotonic() + SCROLL_SETTLE_SECONDS
    while not reached():
        if time.monotonic() > deadline:
            pytest.fail(
                f"the scroll did not happen within {SCROLL_SETTLE_SECONDS} s: "
                f"scroll_y={scroll.scroll_y}, max_scroll_y={scroll.max_scroll_y}"
            )
        await pilot.pause()
    await pilot.pause()


async def open_view(app: ShellApp, key: str, pilot: Pilot | None = None) -> ShellView:
    """Open ``key`` the way the menu bar does, without a click, and let it settle.

    Posts the ``FunctionChosen`` message a menu choice posts, which shows the view in
    the active panel, repaints it and moves focus into it. The click path itself is
    covered by the menu bar tests and by :func:`pick_from_menu`; this helper is for the
    tests that only need the view open, and it works at any terminal width.

    Args:
        app: A shell that is running under ``run_test``.
        key: The function to open, one of the registered view keys.
        pilot: The pilot of the run; one is built over ``app`` when omitted.

    Returns:
        The view of ``key``, now the active panel.
    """
    settle = pilot or Pilot(app)
    await settle.pause()
    app.query_one(MenuBar).post_message(MenuBar.FunctionChosen(get_function(key)))
    # The choice is handled on a later loop turn than the one that posts it, and the
    # shown view sizes its table on the turn after that; a test that scrolls right
    # away would otherwise clamp against a table that has not laid out yet.
    await settle.pause()
    await settle.pause()
    return app.workspace.view(key)


async def pick_from_menu(app: ShellApp, key: str, pilot: Pilot) -> ShellView:
    """Open ``key`` with the mouse: click its menu title, then its row in the list.

    The title is the function's group button, or the single ``Menu`` button while the
    groups are folded because the terminal is narrow.

    Args:
        app: A shell that is running under ``run_test``.
        key: The function to open, one of the registered view keys.
        pilot: The pilot of the run.

    Returns:
        The view of ``key``, now the active panel.
    """
    function = get_function(key)
    await pilot.pause()
    title = f"#menu-{function.group.lower()}"
    if not app.query_one(title, Button).display:
        title = "#menu-menu"
    await pilot.click(title)
    await pilot.pause()
    row = f"{function.code}  {function.title}"
    options = app.query_one("#menu-popup", OptionList).options
    index = next(at for at, option in enumerate(options) if str(option.prompt) == row)
    await pilot.click("#menu-popup", offset=(POPUP_ROW_COLUMN, index + POPUP_FIRST_ROW))
    await pilot.pause()
    return app.workspace.view(key)
