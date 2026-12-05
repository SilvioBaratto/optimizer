"""The panel: a title bar and a row of action chips over exactly one cockpit view.

A panel wraps its view for the panel's whole life. The workspace moves and hides panels
but never remounts the view inside, so the view keeps its state and its ``view-<key>``
id. Only Textual and the shell view base are imported, which keeps
``fund.tui.workspace`` free of ``deepagents``, ``langgraph``, ``optimizer`` and
``skfolio``.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from textual import events
from textual.app import ComposeResult
from textual.containers import Horizontal, Vertical
from textual.message import Message
from textual.widgets import Button, Static

from fund.tui._views.shell import ShellView
from fund.tui.workspace.chips import ChipBar, ChipButton

if TYPE_CHECKING:
    from collections.abc import Callable

    from fund.tui.workspace.registry import ActionChip

_MARKER_ACTIVE = "▸"
_MARKER_IDLE = " "
_LINK_LABELS = {True: "● linked", False: "○ unlinked"}
_LINK_TIPS = {
    True: "Follows the workspace ticker. Click to stop following.",
    False: "Keeps its own ticker. Click to follow the workspace ticker.",
}


class Panel(Vertical):
    """A title bar (title, link toggle, close) above one view.

    The title bar marks the active panel with a ``▸`` as well as a colour, so the state
    never rests on colour alone. Both buttons refuse focus so a click on them leaves
    the keyboard focus inside the view.

    Attributes:
        key: The wrapped view's function key.
        view: The wrapped view, mounted once and kept for the panel's life.
    """

    DEFAULT_CSS = """
    Panel {
        width: 1fr;
        height: 1fr;
    }
    Panel > #panel-titlebar {
        height: 1;
        background: $panel;
    }
    Panel.-active > #panel-titlebar {
        background: $primary;
        color: $text;
        text-style: bold;
    }
    Panel #panel-marker {
        width: 2;
        padding: 0 0 0 1;
    }
    Panel #panel-title {
        width: 1fr;
    }
    Panel #panel-titlebar Button {
        width: auto;
        min-width: 0;
        height: 1;
        padding: 0 1;
    }
    """

    class Activated(Message):
        """The user clicked the panel's title bar; the panel asks to be the active one.

        Attributes:
            panel: The panel whose title bar was clicked.
        """

        def __init__(self, panel: Panel) -> None:
            super().__init__()
            self.panel = panel

    class CloseRequested(Message):
        """The user pressed the close button.

        Attributes:
            panel: The panel that asks to be hidden.
        """

        def __init__(self, panel: Panel) -> None:
            super().__init__()
            self.panel = panel

    class LinkToggled(Message):
        """The user flipped the panel's link toggle; :attr:`Panel.linked` already holds
        the new value.

        Attributes:
            panel: The panel whose link flag changed.
        """

        def __init__(self, panel: Panel) -> None:
            super().__init__()
            self.panel = panel

    class ChipPressed(Message):
        """The user pressed one of the panel's action chips.

        The message names the action and nothing else: whoever handles it activates the
        panel and runs the action through the checks the key goes through.

        Attributes:
            panel: The panel whose chip was pressed.
            chip: The chip that was pressed.
        """

        def __init__(self, panel: Panel, chip: ActionChip) -> None:
            super().__init__()
            self.panel = panel
            self.chip = chip

    def __init__(
        self,
        view: ShellView,
        *,
        linked: bool = True,
        chips: tuple[ActionChip, ...] = (),
    ) -> None:
        """Wrap ``view`` for the life of the panel.

        Args:
            view: The view to host. Its ``view_key`` becomes the panel's key and the
                id fragment of the panel (``panel-<key>``).
            linked: Whether the panel starts out following the workspace ticker.
            chips: The action chips to show under the title bar. With none, the panel
                has no chip row at all, so the view sits directly under the title bar.
        """
        super().__init__(id=f"panel-{view.view_key}")
        self.key = view.view_key
        self.view = view
        self._linked = linked
        self._chip_bar = ChipBar(chips) if chips else None
        self._marker = Static(_MARKER_IDLE, id="panel-marker", markup=False)
        self._title = Static(view.view_title, id="panel-title", markup=False)
        self._link_button = self._title_button(_LINK_LABELS[linked], "panel-link")
        self._link_button.tooltip = _LINK_TIPS[linked]
        self._close_button = self._title_button("✕", "panel-close")
        self._close_button.tooltip = "Close this panel"

    @staticmethod
    def _title_button(label: str, button_id: str) -> Button:
        button = Button(label, id=button_id, compact=True)
        # A click must not pull focus out of the view the user is working in.
        button.can_focus = False
        return button

    @property
    def linked(self) -> bool:
        """Whether the panel follows the workspace ticker."""
        return self._linked

    @linked.setter
    def linked(self, value: bool) -> None:
        self._linked = value
        self._link_button.label = _LINK_LABELS[value]
        self._link_button.tooltip = _LINK_TIPS[value]

    def compose(self) -> ComposeResult:
        """Yield the title bar, the chip row if the function has one, then the view."""
        with Horizontal(id="panel-titlebar"):
            yield self._marker
            yield self._title
            yield self._link_button
            yield self._close_button
        if self._chip_bar is not None:
            yield self._chip_bar
        yield self.view

    def sync_chips(self, allowed: Callable[[ActionChip], bool], reason: str) -> None:
        """Grey out the chips the app would not run now, with ``reason`` as tooltip.

        Args:
            allowed: Whether the app would run a chip's action now.
            reason: The tooltip of a chip that is not allowed.
        """
        if self._chip_bar is not None:
            self._chip_bar.sync(allowed, reason)

    def set_active(self, active: bool) -> None:
        """Mark the panel as the active one, or clear the mark.

        Args:
            active: True to draw the active title bar.
        """
        self.set_class(active, "-active")
        self._marker.update(_MARKER_ACTIVE if active else _MARKER_IDLE)

    def on_click(self, event: events.Click) -> None:
        """Post :class:`Activated` when the click landed on the title bar."""
        clicked = event.widget
        if clicked is None:
            return
        if any(node.id == "panel-titlebar" for node in clicked.ancestors_with_self):
            self.post_message(self.Activated(self))

    def on_button_pressed(self, event: Button.Pressed) -> None:
        """Turn a title-bar or chip button press into the message it stands for."""
        # Only this panel's own buttons are consumed here: a button inside the hosted
        # view must still reach the app's handlers, as it did under the ContentSwitcher.
        if event.button is self._link_button:
            event.stop()
            self.linked = not self._linked
            self.post_message(self.LinkToggled(self))
        elif event.button is self._close_button:
            event.stop()
            self.post_message(self.CloseRequested(self))
        elif isinstance(event.button, ChipButton):
            event.stop()
            self.post_message(self.ChipPressed(self, event.button.chip))
