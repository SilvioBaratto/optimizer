"""The menu bar: one button per group of functions, and a Layout menu.

A click on a button opens one shared popup list under it. Choosing a row only reports
the choice (:class:`MenuBar.FunctionChosen`, :class:`MenuBar.LayoutChosen`,
:class:`MenuBar.SaveLayoutRequested`, :class:`MenuBar.OpenLayoutRequested`); the shell
decides what it changes. The bar reads and writes nothing itself.

Below :data:`COLLAPSE_BELOW_WIDTH` columns the groups fold into one ``Menu`` button, so
the bar and the command bar still fit one row of a narrow terminal.

Textual and the workspace grammar only, so the package stays free of ``deepagents``,
``langgraph``, ``optimizer`` and ``skfolio`` (guard:
``test_import_workspace_is_light``).
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from functools import partial
from typing import TYPE_CHECKING, ClassVar

from rich.text import Text
from textual.binding import Binding
from textual.containers import Horizontal
from textual.geometry import Offset
from textual.message import Message
from textual.widget import Widget
from textual.widgets import Button, OptionList
from textual.widgets.option_list import Option

from fund.tui.workspace.layout import Arrangement, clean_label
from fund.tui.workspace.registry import FunctionSpec, functions_by_group

if TYPE_CHECKING:
    from textual import events
    from textual.app import ComposeResult
    from textual.binding import BindingType

__all__ = [
    "COLLAPSE_BELOW_WIDTH",
    "OPEN_LAYOUT_LABEL",
    "SAVE_LAYOUT_LABEL",
    "MenuBar",
]

# Below this terminal width the menu bar and the command bar no longer fit one row side
# by side, so the group buttons give way to a single one.
COLLAPSE_BELOW_WIDTH = 80
SAVE_LAYOUT_LABEL = "Save layout..."
OPEN_LAYOUT_LABEL = "Open layout..."

_ARROW = " ▾"
_GROUP_CHARS = 24
_NAME_CHARS = 60
_FIELD_GAP = "  "
_COLLAPSED_CLASS = "-collapsed"
_ALL_GROUPS_LABEL = "Menu"
_LAYOUT_LABEL = "Layout"
_POPUP_ID = "menu-popup"
_POPUP_BORDER_ROWS = 2
# The narrowest input the command bar is still comfortable to type a function into.
_COMMAND_MIN_WIDTH = 20
# Textual pads a button's label by one cell on each side.
_BUTTON_PADDING = 2
# Below this terminal width the titles drop their arrows, which leaves the command bar
# its room on the same row.
_ARROWS_FROM_WIDTH = _COMMAND_MIN_WIDTH + sum(
    len(title) + len(_ARROW) + _BUTTON_PADDING
    for title in (*functions_by_group(), _LAYOUT_LABEL)
)
# The folded menu lists every group heading and every function, the longest list the
# popup shows. It is capped lower only when the screen has no room for it, see
# ``_popup_room``.
_POPUP_MAX_HEIGHT = (
    sum(1 + len(members) for members in functions_by_group().values())
    + _POPUP_BORDER_ROWS
)
_POPUP_MIN_HEIGHT = _POPUP_BORDER_ROWS + 1


@dataclass(frozen=True)
class _Row:
    """One row of the popup: what it shows and the message choosing it posts.

    Attributes:
        prompt: The row as plain text, so nothing in it is read as markup.
        action: Builds the message a choice posts; ``None`` for a heading, which cannot
            be chosen.
    """

    prompt: Text
    action: Callable[[], Message] | None


class _MenuButton(Button):
    """A menu title.

    A click leaves the keyboard where it was, as a desktop menu bar does, so choosing
    nothing gives the user the same widget back. The button is still reachable with
    ``Tab`` and opens with ``Enter``.
    """

    def __init__(
        self,
        label: str,
        rows: Callable[[], list[_Row]],
        *,
        id: str,
        classes: str | None = None,
    ) -> None:
        super().__init__(f"{label}{_ARROW}", id=id, classes=classes, compact=True)
        self.rows = rows
        self._title = label
        # Button drops every click that lands while its 0.2 s press flash runs, so a
        # second click on an open title could leave the popup open; the popup is the
        # feedback, so the flash goes.
        self.active_effect_duration = 0

    def show_arrow(self, shown: bool) -> None:
        """Write the title with its arrow, or alone on a narrow terminal.

        Args:
            shown: Whether the arrow follows the title.
        """
        self.label = f"{self._title}{_ARROW}" if shown else self._title

    def focus_on_click(self) -> bool:
        """Never take focus from a click."""
        return False


class _Popup(OptionList):
    """The shared popup list."""

    def on_key(self, event: events.Key) -> None:
        """Swallow printable keys.

        The app-level keys (approve, reject, killswitch, the command bar's ``/``) are
        single characters, and none of them may act on the active panel while a menu is
        open and the user is only looking for a row. ``check_consume_key`` cannot do
        this: it has no character for ``/``, so that binding would still fire.
        """
        if event.is_printable:
            event.stop()
            event.prevent_default()


def _can_take_focus(widget: Widget) -> bool:
    """Whether ``widget`` is mounted, shown with every ancestor, and focusable."""
    shown = all(
        node.display for node in widget.ancestors_with_self if isinstance(node, Widget)
    )
    return widget.is_attached and shown and widget.focusable


def _function_row(function: FunctionSpec, action: Callable[[], Message]) -> _Row:
    prompt = Text.assemble(
        (clean_label(function.code, _NAME_CHARS), "bold"),
        _FIELD_GAP,
        clean_label(function.title, _NAME_CHARS),
    )
    return _Row(prompt, action)


class MenuBar(Horizontal):
    """A row of menu titles that open one shared popup list under them.

    There is one title per group of functions that has any, then ``Layout``. A click
    opens the popup under the title; clicking the same title again, ``Escape``, a click
    elsewhere or a loss of focus closes it with no choice, and focus goes back to where
    it was. ``Up``, ``Down`` and ``Enter`` work in the popup. At most one popup is open.
    """

    DEFAULT_CSS = f"""
    MenuBar {{
        width: auto;
        height: 1;
    }}
    MenuBar > Button {{
        width: auto;
        min-width: 0;
        height: 1;
        /* A button already pads its label by one cell; more would leave the command
           bar no room beside the titles at 80 columns. */
        padding: 0;
    }}
    MenuBar > .menu-collapsed {{
        display: none;
    }}
    MenuBar.{_COLLAPSED_CLASS} > .menu-group {{
        display: none;
    }}
    MenuBar.{_COLLAPSED_CLASS} > .menu-collapsed {{
        display: block;
    }}
    MenuBar > #{_POPUP_ID} {{
        display: none;
        overlay: screen;
        constrain: inside inside;
        width: auto;
        min-width: 24;
        max-width: 60;
        height: auto;
        max-height: {_POPUP_MAX_HEIGHT};
        border: round $accent;
        background: $surface;
    }}
    """

    BINDINGS: ClassVar[list[BindingType]] = [
        Binding("escape", "close_menu", "Close menu", show=False)
    ]

    class FunctionChosen(Message):
        """The user chose a function to open.

        Attributes:
            spec: The function chosen.
        """

        def __init__(self, spec: FunctionSpec) -> None:
            super().__init__()
            self.spec = spec

    class LayoutChosen(Message):
        """The user chose an arrangement of panels.

        Attributes:
            arrangement: The arrangement asked for, before the terminal size fits it.
        """

        def __init__(self, arrangement: Arrangement) -> None:
            super().__init__()
            self.arrangement = arrangement

    class SaveLayoutRequested(Message):
        """The user asked to keep the panels on screen under a name."""

    class OpenLayoutRequested(Message):
        """The user asked to open or delete a layout kept under a name."""

    def __init__(
        self, layouts: Sequence[tuple[str, Arrangement]], *, id: str | None = None
    ) -> None:
        """Build the bar.

        Args:
            layouts: The arrangements the Layout menu offers, as ``(label,
                arrangement)`` in the order they are listed. Passed in so the header
                selector and the menu show the same labels from one definition.
            id: DOM id of the bar.
        """
        super().__init__(id=id)
        self._layouts = tuple(layouts)
        self._popup = _Popup(id=_POPUP_ID, markup=False)
        self._actions: list[Callable[[], Message] | None] = []
        self._opener: _MenuButton | None = None
        self._return_to: Widget | None = None

    @property
    def popup_open(self) -> bool:
        """Whether the popup list is showing."""
        return self._opener is not None

    def compose(self) -> ComposeResult:
        """Yield a title per group, the collapsed ``Menu`` title, Layout, the popup."""
        for group in functions_by_group():
            yield _MenuButton(
                clean_label(group, _GROUP_CHARS),
                partial(self._function_rows, group),
                id=f"menu-{group.lower()}",
                classes="menu-group",
            )
        yield _MenuButton(
            _ALL_GROUPS_LABEL,
            self._all_function_rows,
            id=f"menu-{_ALL_GROUPS_LABEL.lower()}",
            classes="menu-collapsed",
        )
        yield _MenuButton(
            _LAYOUT_LABEL, self._layout_rows, id=f"menu-{_LAYOUT_LABEL.lower()}"
        )
        yield self._popup

    def on_mount(self) -> None:
        """Fit the bar to the terminal it opens in."""
        self.fit_width(self.app.size.width)

    def fit_width(self, width: int) -> None:
        """Show the group titles, or fold them into one ``Menu`` title when too narrow.

        A terminal too narrow for the titles and a usable command bar first drops the
        arrows of the titles. An open popup is closed when the groups fold or unfold,
        because the title it hangs from is gone.

        Args:
            width: Terminal width in columns.
        """
        for child in self.children:
            if isinstance(child, _MenuButton):
                child.show_arrow(width >= _ARROWS_FROM_WIDTH)
        collapsed = width < COLLAPSE_BELOW_WIDTH
        if collapsed is self.has_class(_COLLAPSED_CLASS):
            return
        self.close_popup()
        self.set_class(collapsed, _COLLAPSED_CLASS)

    def close_popup(self) -> None:
        """Hide the popup without choosing, if it is open.

        Focus goes back to where it was only when the popup still holds it: a click that
        moved focus to another widget keeps what the user chose.
        """
        if self._opener is None:
            return
        self._opener = None
        holds_focus = self.app.focused in (None, self._popup)
        target, self._return_to = self._return_to, None
        self._popup.display = False
        if not holds_focus:
            return
        if target is not None and _can_take_focus(target):
            target.focus()
        else:
            self.screen.set_focus(None)

    def close_for_click(self, clicked: Widget | None) -> None:
        """Close the popup for a click that landed outside the bar and its popup.

        Args:
            clicked: The widget under the mouse, or ``None`` when there is none.
        """
        if clicked is not None and self in clicked.ancestors_with_self:
            return
        self.close_popup()

    def focus_first_title(self) -> None:
        """Give the keyboard to the first title on screen.

        That is the first group while the groups show and the ``Menu`` title while they
        are folded, so the shell can hand the keyboard to the bar from a view.
        """
        for child in self.children:
            if isinstance(child, _MenuButton) and child.display:
                child.focus()
                return

    def check_action(self, action: str, parameters: tuple[object, ...]) -> bool | None:
        """Let ``Escape`` pass on to the app while there is no popup to close."""
        if action == "close_menu":
            return self.popup_open
        return True

    def action_close_menu(self) -> None:
        """Close the popup (bound to ``Escape``)."""
        self.close_popup()

    def on_button_pressed(self, event: Button.Pressed) -> None:
        """Open the popup under the pressed title, or close it when it hangs from it."""
        event.stop()
        button = event.button
        if not isinstance(button, _MenuButton):
            return
        if self._opener is button:
            self.close_popup()
        else:
            self._open_under(button)

    def on_option_list_option_selected(self, event: OptionList.OptionSelected) -> None:
        """Close the popup and report the row that was chosen."""
        event.stop()
        action = self._actions[event.option_index]
        if action is None:
            return
        self.close_popup()
        self.post_message(action())

    def on_descendant_blur(self, event: events.DescendantBlur) -> None:
        """Close the popup when it loses the keyboard."""
        if event.widget is self._popup:
            self.close_popup()

    def _open_under(self, button: _MenuButton) -> None:
        if self._opener is None:
            self._return_to = self.app.focused
        rows = button.rows()
        self._actions = [row.action for row in rows]
        self._popup.clear_options()
        self._popup.add_options(
            [Option(row.prompt, disabled=row.action is None) for row in rows]
        )
        self._opener = button
        self._popup.absolute_offset = Offset(button.region.x, button.region.bottom)
        self._popup.styles.max_height = self._popup_room(button.region.bottom)
        self._popup.display = True
        # A heading cannot be chosen, so the cursor starts on the first row that can.
        self._popup.highlighted = next(
            (at for at, action in enumerate(self._actions) if action is not None), None
        )
        self._popup.focus()

    def _popup_room(self, top: int) -> int:
        # A list taller than the rest of the screen would run off its bottom edge, where
        # the last rows can be neither seen nor clicked; it scrolls inside the popup.
        return max(
            min(_POPUP_MAX_HEIGHT, self.screen.size.height - top), _POPUP_MIN_HEIGHT
        )

    def _function_rows(self, group: str) -> list[_Row]:
        return [
            _function_row(function, partial(self.FunctionChosen, function))
            for function in functions_by_group()[group]
        ]

    def _all_function_rows(self) -> list[_Row]:
        rows: list[_Row] = []
        for group in functions_by_group():
            rows.append(_Row(Text(clean_label(group, _GROUP_CHARS), "bold"), None))
            rows.extend(self._function_rows(group))
        return rows

    def _layout_rows(self) -> list[_Row]:
        rows = [
            _Row(Text(label), partial(self.LayoutChosen, arrangement))
            for label, arrangement in self._layouts
        ]
        rows.append(_Row(Text(SAVE_LAYOUT_LABEL), self.SaveLayoutRequested))
        rows.append(_Row(Text(OPEN_LAYOUT_LABEL), self.OpenLayoutRequested))
        return rows
