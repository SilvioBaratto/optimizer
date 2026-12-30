"""The keys that scroll a screen's body while the screen itself holds the focus.

A screen that binds them answers ``action_scroll_body`` with the name of the
``VerticalScroll`` action to run.
"""

from __future__ import annotations

from textual.binding import Binding

__all__ = ["SCROLL_BINDINGS"]

SCROLL_BINDINGS: tuple[Binding, ...] = (
    Binding("up", "scroll_body('scroll_up')", "Scroll up", show=False),
    Binding("down", "scroll_body('scroll_down')", "Scroll down", show=False),
    Binding("pageup", "scroll_body('page_up')", "Page up", show=False),
    Binding("pagedown", "scroll_body('page_down')", "Page down", show=False),
    Binding("home", "scroll_body('scroll_home')", "Top", show=False),
    Binding("end", "scroll_body('scroll_end')", "Bottom", show=False),
)
