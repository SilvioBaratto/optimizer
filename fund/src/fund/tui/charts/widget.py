"""``ChartView``: the interactive widget that hosts the chart engine.

The widget owns a :class:`~fund.tui.charts.controller.ChartController` and paints what
it says. From the top it holds a row of range buttons, a row of toggle buttons when
toggles are set, the plot and a readout line. The buttons are child widgets docked on
top; the rest is drawn by :meth:`ChartView.render_line`, so its row numbers are the
pointer's row numbers.

Input only marks the widget dirty. A timer calls :meth:`ChartView.flush`, which builds
the plot rows again when their inputs changed and otherwise repaints just the crosshair
column and the readout line, so a flood of mouse moves costs one repaint per tick.
Import-light like the rest of the package: Textual and Rich only.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import ClassVar

from textual import events
from textual.app import ComposeResult
from textual.binding import Binding, BindingType
from textual.message import Message
from textual.strip import Strip
from textual.widget import Widget
from textual.widgets import Button

from fund.tui.charts.buttons import (
    ChartButtons,
    RangeButton,
    ToggleButton,
    ToggleSpec,
)
from fund.tui.charts.controller import ChartController, RangeKey
from fund.tui.charts.frame import Geometry, clean_text
from fund.tui.charts.model import ChartSpec, XAxis
from fund.tui.charts.overlay import (
    KEY_HINTS,
    NO_OVERLAY,
    POINTER_HINTS,
    Overlay,
    build_overlay,
    readout_strip,
    stale_regions,
    with_crosshair,
)
from fund.tui.charts.static_rows import (
    NO_ROWS,
    RowsKey,
    StaticRows,
    build_static_rows,
)

__all__ = ["ChartView", "ToggleSpec"]

_EMPTY_SPEC = ChartSpec(panes=())
_ZOOM_IN = 0.8
_ZOOM_OUT = 1.25
# Two columns of travel tell a drag from a click that wobbled.
_DRAG_THRESHOLD = 2
_LEFT_BUTTON = 1
_READOUT_ROWS = 1
_MESSAGE_LIMIT = 300


@dataclass
class _Drag:
    start: int
    start_x: float
    last: int
    panning: bool = False


class ChartView(Widget, can_focus=True):
    """A chart you can look at with the mouse or the keyboard.

    Hover moves the crosshair, the wheel zooms about the pointer, a drag pans, a click
    pins the crosshair and a second click unpins it. ``left`` and ``right`` step the
    crosshair, ``plus`` and ``minus`` zoom, ``0`` shows everything and ``escape``
    unpins. The range buttons post :class:`RangeChosen` and the toggle buttons post
    :class:`ToggleChanged`, both after the view applied the change, and a click on the
    plot posts :class:`Clicked`. A chart of a number axis offers ``MAX`` alone, as
    the other ranges are measured in days.

    A host that keeps a selection of its own, such as a point on a curve, builds the
    view with ``host_selects``: the view then never takes the keyboard, so the keys
    reach the host, and a click pins nothing.

    Attributes:
        controller: The interaction state. Drive it through the view's input: a change
            made behind the view's back is not painted until something else marks it.
        paint_count: How many times :meth:`flush` painted, for tests.
    """

    DEFAULT_CSS = """
    ChartView {
        width: 1fr;
        height: 1fr;
        padding: 0;
        overflow: hidden hidden;
    }
    """

    BINDINGS: ClassVar[list[BindingType]] = [
        Binding("left", "step_cursor(-1)", "Previous point", show=False),
        Binding("right", "step_cursor(1)", "Next point", show=False),
        Binding("plus,equals_sign", f"zoom_by({_ZOOM_IN})", "Zoom in", show=False),
        Binding("minus", f"zoom_by({_ZOOM_OUT})", "Zoom out", show=False),
        Binding("0", "reset_view", "Show everything", show=False),
        Binding("escape", "clear_pin", "Unpin", show=False),
    ]

    REDRAW_INTERVAL: ClassVar[float] = 1 / 30

    class RangeChosen(Message):
        """A range button was pressed and the controller already applied it.

        Attributes:
            key: The range. A host that holds only part of the history can read more of
                it when this is ``MAX``.
        """

        def __init__(self, key: RangeKey) -> None:
            super().__init__()
            self.key = key

    class Clicked(Message):
        """The plot was pressed and released without panning it.

        Attributes:
            x: The position under the pointer, not snapped to any data point.
        """

        def __init__(self, x: float) -> None:
            super().__init__()
            self.x = x

    class ToggleChanged(Message):
        """A toggle button was pressed and has flipped.

        Attributes:
            key: The :attr:`ToggleSpec.key` of the toggle.
            on: The state it has now.
        """

        def __init__(self, key: str, on: bool) -> None:
            super().__init__()
            self.key = key
            self.on = on

    def __init__(
        self,
        *,
        name: str | None = None,
        id: str | None = None,
        classes: str | None = None,
        host_selects: bool = False,
    ) -> None:
        """Start with no chart, no message, no toggles and the whole range shown.

        Args:
            name: Textual widget name.
            id: Textual widget id.
            classes: Textual CSS classes.
            host_selects: Whether the host owns the selection. The view then takes no
                focus, a click only posts :class:`Clicked`, and the hint line names
                the mouse alone.
        """
        super().__init__(name=name, id=id, classes=classes)
        self._host_selects = host_selects
        self.can_focus = not host_selects
        self.controller = ChartController(_EMPTY_SPEC)
        self.paint_count = 0
        self._message: str | None = ""
        self._dirty = True
        self._range_key = RangeKey.MAX
        self._range_window = self.controller.window
        self._buttons = ChartButtons()
        self._key: RowsKey | None = None
        # Holding the spec the key's id belongs to keeps that id from being reused.
        self._built_spec = _EMPTY_SPEC
        self._rows: StaticRows = NO_ROWS
        self._painted: Overlay = NO_OVERLAY
        self._drag: _Drag | None = None

    @property
    def plot_top(self) -> int:
        """The row of the widget where the plot starts, under the button rows."""
        return self._buttons.row_count

    @property
    def plot_geometry(self) -> Geometry | None:
        """Where the plot columns sit in the chart on screen, or ``None`` if none."""
        frame = self._rows.frame
        return frame.geometry if frame is not None else None

    def compose(self) -> ComposeResult:
        """Yield the docked button rows."""
        yield self._buttons

    def on_mount(self) -> None:
        """Start the redraw timer."""
        self.set_interval(self.REDRAW_INTERVAL, self.flush)

    def set_spec(self, spec: ChartSpec | None, *, message: str = "") -> None:
        """Show a chart, or a message in its place.

        Args:
            spec: The chart. The window stays where the user left it when it still
                overlaps the new data. ``None`` shows ``message`` instead.
            message: Text for the empty plot, such as the reason there is no data. It is
                cleaned of control characters and drawn as plain text, never as markup.
        """
        following = self.controller.window == self._range_window
        if spec is None:
            self._message = clean_text(message, _MESSAGE_LIMIT)
            self.controller.set_spec(_EMPTY_SPEC)
            self._range_key, following = RangeKey.MAX, True
        else:
            self._message = None
            self.controller.set_spec(spec)
            self._buttons.offer_date_ranges(spec.x_axis is XAxis.DATE)
        if following:
            self._range_window = self.controller.window
        self._sync_toggles()
        self._touched()

    def set_toggles(self, toggles: Sequence[ToggleSpec]) -> None:
        """Replace the toggle buttons.

        Args:
            toggles: One button each, in order; empty removes the row. A toggle whose
                key is a series label hides that series while it is off.
        """
        self._buttons.set_toggles(toggles)
        self._sync_toggles()
        self._touched()

    def show_range(self, key: RangeKey) -> None:
        """Show a trailing range and mark its button, as if the user had pressed it.

        Unlike a press this posts no :class:`RangeChosen`, so a host that opens its
        chart on a range does not take its own choice for the user's.

        Args:
            key: The range, with the meaning it has for the controller's
                :meth:`~fund.tui.charts.controller.ChartController.set_range`.
        """
        self.controller.set_range(key)
        self._range_key, self._range_window = key, self.controller.window
        self._touched()

    def flush(self) -> None:
        """Paint what input changed since the last call; do nothing when nothing did.

        A change to the data, window, size or hidden series builds the plot rows again
        and repaints the widget. Otherwise only the crosshair column and the readout
        line are repainted.
        """
        if not self._dirty:
            return
        self._dirty = False
        self.paint_count += 1
        key = self._current_key()
        if key == self._key:
            self._repaint_overlay()
            return
        self._key = key
        self._built_spec = self.controller.spec
        self._rows = build_static_rows(
            self.controller.visible_spec(),
            self.controller.window,
            self._message,
            key.size,
        )
        self._painted = self._overlay()
        self.refresh()

    def render_line(self, y: int) -> Strip:
        """Return one row of the widget's own content.

        Args:
            y: Row within the widget; the rows under the buttons belong to the plot.

        Returns:
            The plot row with the crosshair over it, the readout line, or a blank row.
        """
        return self._content_line(y).apply_style(self.visual_style.rich_style)

    def check_action(self, action: str, parameters: tuple[object, ...]) -> bool | None:
        """Let ``escape`` through to the rest of the app while nothing is pinned."""
        if action == "clear_pin":
            return self.controller.pinned_x is not None
        return super().check_action(action, parameters)

    def action_step_cursor(self, direction: int) -> None:
        """Move the crosshair one point along the data."""
        self.controller.step_cursor(direction)
        self._touched()

    def action_zoom_by(self, factor: float) -> None:
        """Scale the window about its centre."""
        self.controller.zoom(factor, None)
        self._touched()

    def action_reset_view(self) -> None:
        """Show the whole data again."""
        self.controller.reset()
        self._range_key, self._range_window = RangeKey.MAX, self.controller.window
        self._touched()

    def action_clear_pin(self) -> None:
        """Remove the pinned crosshair."""
        self.controller.pinned_x = None
        self._touched()

    def on_button_pressed(self, event: Button.Pressed) -> None:
        """Apply a range or toggle button and tell the host."""
        button = event.button
        if isinstance(button, RangeButton):
            self._choose_range(button.range_key)
        elif isinstance(button, ToggleButton):
            self._flip_toggle(button)
        else:
            return
        event.stop()

    def on_resize(self, event: events.Resize) -> None:
        """Build the plot rows again for the new size at the next flush."""
        self._dirty = True

    def on_leave(self, event: events.Leave) -> None:
        """Forget the hover when the pointer leaves the widget."""
        if self._drag is None:
            self.controller.hover(None)
            self._touched()

    def on_mouse_move(self, event: events.MouseMove) -> None:
        """Move the hover crosshair, or pan while a drag is on."""
        column, row = self._plot_point(event)
        if self._drag is None:
            self.controller.hover(self._x_at(column, row))
        else:
            self._drag_to(column)
        self._touched()

    def on_mouse_scroll_up(self, event: events.MouseScrollUp) -> None:
        """Zoom in about the pointer."""
        self._wheel(event, _ZOOM_IN)

    def on_mouse_scroll_down(self, event: events.MouseScrollDown) -> None:
        """Zoom out about the pointer."""
        self._wheel(event, _ZOOM_OUT)

    def on_mouse_down(self, event: events.MouseDown) -> None:
        """Start a drag on the plot; whether it was a click is known on release."""
        column, row = self._plot_point(event)
        x = self._x_at(column, row)
        if event.button != _LEFT_BUTTON or x is None:
            return
        self._drag = _Drag(column, x, column)
        self.controller.hover(None)
        self.capture_mouse()
        self._touched()
        event.stop()

    def on_mouse_up(self, event: events.MouseUp) -> None:
        """End a drag; one that never travelled is a click where it started."""
        drag, self._drag = self._drag, None
        if drag is None:
            return
        self.release_mouse()
        if not drag.panning:
            self._click(drag.start_x)
        self._touched()
        event.stop()

    def on_mouse_release(self, event: events.MouseRelease) -> None:
        """Drop a drag whose mouse capture something else took over."""
        self._drag = None

    def _click(self, x: float) -> None:
        # A pin would be a second selection beside the host's, at a point of its own.
        if not self._host_selects:
            self.controller.toggle_pin(x)
        self.post_message(self.Clicked(x))

    def _wheel(self, event: events.MouseEvent, factor: float) -> None:
        column, row = self._plot_point(event)
        self.controller.zoom(factor, self._x_at(column, row))
        self._touched()
        event.stop()

    def _drag_to(self, column: int) -> None:
        drag, geometry = self._drag, self.plot_geometry
        if drag is None or geometry is None:
            return
        if not drag.panning and abs(column - drag.start) < _DRAG_THRESHOLD:
            return
        drag.panning = True
        window = self.controller.window
        per_column = (window.x1 - window.x0) / max(1, geometry.plot_width)
        self.controller.pan((drag.last - column) * per_column)
        drag.last = column

    def _plot_point(self, event: events.MouseEvent) -> tuple[int, int]:
        # Screen coordinates, because an event that bubbled up from a button still
        # carries the button's own coordinates.
        origin = self.content_region.offset
        return (
            event.screen_x - origin.x,
            event.screen_y - origin.y - self.plot_top,
        )

    def _x_at(self, column: int, row: int) -> float | None:
        geometry = self.plot_geometry
        if geometry is None or not 0 <= row < len(self._rows.strips):
            return None
        return geometry.x_at(column)

    def _touched(self) -> None:
        self._dirty = True
        self._sync_range_mark()

    def _choose_range(self, key: RangeKey) -> None:
        if key is RangeKey.MAX:
            self.controller.pinned_x = None
        self.show_range(key)
        self.post_message(self.RangeChosen(key))

    def _flip_toggle(self, button: ToggleButton) -> None:
        button.flip()
        self._apply_toggle(button.toggle)
        self._touched()
        self.post_message(self.ToggleChanged(button.toggle.key, button.toggle.on))

    def _apply_toggle(self, toggle: ToggleSpec) -> None:
        if (toggle.key in self.controller.hidden) == toggle.on:
            self.controller.toggle_series(toggle.key)

    def _sync_toggles(self) -> None:
        for button in self._buttons.toggles:
            self._apply_toggle(button.toggle)

    def _sync_range_mark(self) -> None:
        window_is_the_range = self.controller.window == self._range_window
        self._buttons.mark_range(self._range_key if window_is_the_range else None)

    def _current_key(self) -> RowsKey:
        controller, size = self.controller, self.size
        plot_rows = max(0, size.height - self.plot_top - _READOUT_ROWS)
        return RowsKey(
            id(controller.spec),
            controller.window,
            (size.width, plot_rows),
            controller.hidden,
            self._message,
        )

    def _overlay(self) -> Overlay:
        if self._message is not None:
            return NO_OVERLAY
        hints = POINTER_HINTS if self._host_selects else KEY_HINTS
        return build_overlay(self.controller, self.plot_geometry, hints)

    def _repaint_overlay(self) -> None:
        before, self._painted = self._painted, self._overlay()
        size = self.size
        regions = stale_regions(
            before,
            self._painted,
            plot_top=self.plot_top,
            rows=self._rows,
            size=(size.width, size.height),
        )
        if regions:
            self.refresh(*regions)

    def _content_line(self, y: int) -> Strip:
        width = self.size.width
        row = y - self.plot_top
        if row < 0 or width < 1:
            return Strip.blank(max(0, width))
        if y == self.size.height - 1:
            return readout_strip(self._painted, width)
        if row < len(self._rows.strips):
            strip = self._rows.strips[row]
            return with_crosshair(strip, row, self._painted, self._rows)
        return Strip.blank(width)
