"""The controls of the CAL screen: the chips that choose a calendar and a window.

:class:`CalControls` holds ``Reload``, the three window chips and the four calendar
chips; :class:`CalPager` holds ``Previous``, ``Next`` and the status line. Neither
keeps what the user chose or decides anything: each draws the state the screen hands it
and posts a message when a button is pressed, so the screen stays the one place that
changes state and the keys and the buttons cannot disagree.

At module scope this imports Textual, the stdlib and the pure calendar model, so
``import fund.tui.app`` stays light.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from textual.containers import Horizontal, Vertical
from textual.message import Message
from textual.widgets import Button, Static

from fund.tui._views.cal_model import (
    CALENDARS,
    WINDOWS,
    CalPage,
    CalState,
    kind_chip_text,
    window_chip_text,
)
from fund.tui._views.table_widgets import set_line, toolbar_button

if TYPE_CHECKING:
    from portopt_db.stored_views import CalendarKind
    from textual.app import ComposeResult

    from fund.tui._views.cal_model import Window

__all__ = ["CalControls", "CalPager"]

_RELOAD_ID = "cal-reload"
_TOOLBAR_ID = "cal-toolbar"
_WINDOW_LABEL_ID = "cal-window-label"
_WINDOW_PREFIX = "cal-window-"
_KINDS_ID = "cal-kinds"
_KIND_PREFIX = "cal-kind-"
_PREVIOUS_ID = "cal-previous"
_NEXT_ID = "cal-next"
_STATUS_ID = "cal-status"
_WINDOW_LABEL = "window (w):"
_PREVIOUS_LABEL = "Previous (p)"
_NEXT_LABEL = "Next (n)"
_CHOSEN_VARIANT = "primary"
_OTHER_VARIANT = "default"
_PAGE_STEP = 1


class CalControls(Vertical):
    """``Reload``, the window chips and the calendar chips, two lines in all."""

    DEFAULT_CSS = f"""
    CalControls {{ height: auto; }}
    CalControls Horizontal {{ height: 1; }}
    CalControls Button {{ width: auto; min-width: 8; margin-right: 1; }}
    CalControls #{_WINDOW_LABEL_ID} {{ width: auto; padding: 0 1; }}
    """

    class Picked(Message):
        """The user pressed a control.

        Exactly one of the fields says which.

        Attributes:
            kind: The calendar whose chip was pressed, or ``None``.
            window: The window whose chip was pressed, or ``None``.
            reload: Whether ``Reload`` was pressed.
        """

        def __init__(
            self,
            *,
            kind: CalendarKind | None = None,
            window: Window | None = None,
            reload: bool = False,
        ) -> None:
            super().__init__()
            self.kind = kind
            self.window = window
            self.reload = reload

    def __init__(self, state: CalState, **kwargs: Any) -> None:
        """Build the controls showing a state.

        Args:
            state: What is chosen when the screen opens.
            **kwargs: Passed to the widget, such as ``id``.
        """
        super().__init__(**kwargs)
        self._opening = state

    def compose(self) -> ComposeResult:
        """Yield the toolbar line and the line of calendar chips."""
        with Horizontal(id=_TOOLBAR_ID):
            yield toolbar_button("Reload", _RELOAD_ID)
            yield Static(_WINDOW_LABEL, id=_WINDOW_LABEL_ID, markup=False)
            for position, window in enumerate(WINDOWS):
                chosen = window is self._opening.window
                yield toolbar_button(
                    window_chip_text(window, chosen=chosen),
                    f"{_WINDOW_PREFIX}{position}",
                )
        with Horizontal(id=_KINDS_ID):
            for position, kind in enumerate(CALENDARS):
                chosen = kind is self._opening.kind
                yield toolbar_button(
                    kind_chip_text(position + 1, kind, chosen=chosen),
                    f"{_KIND_PREFIX}{position}",
                )

    def show(self, state: CalState) -> None:
        """Mark the chips of the calendar and the window that are chosen.

        Args:
            state: What the user chose.
        """
        for position, window in enumerate(WINDOWS):
            button = self.query_one(f"#{_WINDOW_PREFIX}{position}", Button)
            chosen = window is state.window
            button.label = window_chip_text(window, chosen=chosen)
            button.variant = _CHOSEN_VARIANT if chosen else _OTHER_VARIANT
        for position, kind in enumerate(CALENDARS):
            button = self.query_one(f"#{_KIND_PREFIX}{position}", Button)
            chosen = kind is state.kind
            button.label = kind_chip_text(position + 1, kind, chosen=chosen)
            button.variant = _CHOSEN_VARIANT if chosen else _OTHER_VARIANT

    def on_mount(self) -> None:
        """Colour the chips of the opening state, whose labels were composed already."""
        self.show(self._opening)

    def on_button_pressed(self, event: Button.Pressed) -> None:
        """Tell the screen which control was pressed."""
        button_id = event.button.id or ""
        event.stop()
        if button_id == _RELOAD_ID:
            self.post_message(self.Picked(reload=True))
        elif button_id.startswith(_WINDOW_PREFIX):
            position = int(button_id.removeprefix(_WINDOW_PREFIX))
            self.post_message(self.Picked(window=WINDOWS[position]))
        elif button_id.startswith(_KIND_PREFIX):
            position = int(button_id.removeprefix(_KIND_PREFIX))
            self.post_message(self.Picked(kind=CALENDARS[position]))


class CalPager(Horizontal):
    """``Previous``, ``Next`` and the status line of the page that is shown."""

    DEFAULT_CSS = f"""
    CalPager {{ height: auto; min-height: 1; }}
    CalPager Button {{ width: auto; min-width: 10; }}
    CalPager #{_STATUS_ID} {{ width: 1fr; height: auto; padding: 0 1; }}
    """

    class Turned(Message):
        """The user pressed ``Previous`` or ``Next``.

        Attributes:
            step: ``-1`` for the previous page and ``1`` for the next.
        """

        def __init__(self, step: int) -> None:
            super().__init__()
            self.step = step

    def compose(self) -> ComposeResult:
        """Yield the two buttons and the status line."""
        yield toolbar_button(_PREVIOUS_LABEL, _PREVIOUS_ID)
        yield toolbar_button(_NEXT_LABEL, _NEXT_ID)
        yield Static("", id=_STATUS_ID, markup=False)

    def show(self, page: CalPage) -> None:
        """Draw the status of a page and disable the button that cannot turn.

        Args:
            page: The page on screen; a page with no status hides the whole pager.
        """
        self.query_one(f"#{_PREVIOUS_ID}", Button).disabled = page.page == 0
        self.query_one(f"#{_NEXT_ID}", Button).disabled = page.page >= page.pages - 1
        set_line(self.query_one(f"#{_STATUS_ID}", Static), page.status)
        self.display = bool(page.status)

    def on_button_pressed(self, event: Button.Pressed) -> None:
        """Tell the screen to turn the page."""
        event.stop()
        step = _PAGE_STEP if event.button.id == _NEXT_ID else -_PAGE_STEP
        self.post_message(self.Turned(step))
