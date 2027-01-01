"""The workspace: the grid host that shows one to four panels of cockpit views.

It generalises what ``ContentSwitcher`` did for the cockpit. Every view is composed once
inside its own :class:`~fund.tui.workspace.panel.Panel` and stays mounted for the life
of the app; showing or hiding a function only toggles ``display``. A view that is hidden
therefore keeps its state, its ``view-<key>`` id and its place in the DOM.

The workspace remembers up to four slot keys even while the arrangement that fits the
terminal shows fewer, so widening the terminal restores the panels that narrowing hid.

It also carries one instrument ticker. Every panel whose link flag is on hands the
ticker to its view when it changes, provided the view implements
:class:`~fund.tui.workspace.ticker.TickerAware`.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from typing import TYPE_CHECKING

from textual import events
from textual.app import ComposeResult
from textual.containers import Container
from textual.message import Message

from fund.tui._views.open_instrument import OpenInstrument
from fund.tui._views.shell import ShellView
from fund.tui.workspace.layout import (
    SLOT_COUNT,
    TICKER_CHARS,
    Arrangement,
    LayoutSpec,
    clean_label,
    fit_arrangement,
)
from fund.tui.workspace.panel import Panel
from fund.tui.workspace.registry import LEGACY_KEYS, chips_for
from fund.tui.workspace.ticker import TickerAware

if TYPE_CHECKING:
    from fund.tui._views.news_article_pane import SiblingChips
    from fund.tui._views.sec import SecView
    from fund.tui._views.table_widgets import GridTable

_DESCRIPTION_KEY = "des"

_ARRANGEMENT_CLASS: dict[Arrangement, str] = {
    Arrangement.ONE: "-one",
    Arrangement.SIDE_BY_SIDE: "-side",
    Arrangement.STACKED: "-stacked",
    Arrangement.FOUR: "-four",
}


def _clean_ticker(symbol: str | None) -> str | None:
    # Upper-casing can lengthen text ("ß" becomes "SS"), so the bound is applied again
    # after it; the first clip only keeps upper() away from an unbounded string.
    return clean_label(symbol, TICKER_CHARS).upper()[:TICKER_CHARS] or None


class Workspace(Container):
    """Lays out the visible panels in a grid and keeps the hidden ones mounted.

    The arrangement class on the workspace picks Textual's ``grid-size`` (1x1, 2x1
    side by side, 1x2 stacked, 2x2 four). The visible panels are kept in slot order
    in the DOM so the grid places slot 0 first, then slot 1, and so on.
    """

    DEFAULT_CSS = """
    Workspace {
        layout: grid;
        grid-size: 1 1;
        grid-gutter: 0 1;
    }
    Workspace.-side {
        grid-size: 2 1;
    }
    Workspace.-stacked {
        grid-size: 1 2;
    }
    Workspace.-four {
        grid-size: 2 2;
    }
    """

    class Changed(Message):
        """The visible set, slot order, arrangement, a link flag or the ticker changed.

        Read the new state with :meth:`Workspace.snapshot`. Moving the active panel
        alone does not post it.
        """

    def __init__(
        self, views: Sequence[ShellView], *, initial: str, id: str | None = None
    ) -> None:
        """Host ``views``, showing only ``initial`` in a single panel.

        Args:
            views: Every view the workspace can show, composed once. Keys must be
                distinct.
            initial: Key of the view shown first.
            id: DOM id of the workspace (``content`` in the cockpit).

        Raises:
            ValueError: When two views share a key, or ``initial`` names none of them.
        """
        super().__init__(id=id)
        keys = [view.view_key for view in views]
        if len(set(keys)) != len(keys):
            raise ValueError("workspace views must have distinct keys")
        if initial not in keys:
            raise ValueError(f"unknown function: {initial}")
        self._panels = {
            view.view_key: Panel(view, chips=chips_for(view.view_key)) for view in views
        }
        self._slots: list[str] = [initial]
        self._requested = Arrangement.ONE
        self._effective = Arrangement.ONE
        self._active = initial
        self._ticker: str | None = None
        self._last_size: tuple[int, int] | None = None
        self._paint()

    def compose(self) -> ComposeResult:
        """Yield the visible panels in slot order, then the hidden ones."""
        visible = self.visible_keys()
        hidden = [key for key in self._panels if key not in visible]
        for key in (*visible, *hidden):
            yield self._panels[key]

    # --- reading ------------------------------------------------------------

    def view(self, key: str) -> ShellView:
        """Return the view hosted under ``key``, shown or not.

        Args:
            key: A function key the workspace hosts.

        Returns:
            The one view instance, the same object for the life of the workspace.

        Raises:
            ValueError: When the workspace hosts no such function.
        """
        return self._panel(key).view

    def visible_keys(self) -> tuple[str, ...]:
        """Return the keys of the visible panels, in slot order."""
        return tuple(self._slots[: SLOT_COUNT[self._effective]])

    def panels(self) -> tuple[Panel, ...]:
        """Return every panel the workspace hosts, shown or hidden."""
        return tuple(self._panels.values())

    @property
    def active_key(self) -> str | None:
        """Key of the active panel: the last one focused, clicked or shown.

        Falls back to the first visible slot when the remembered one is hidden.
        """
        visible = self.visible_keys()
        if self._active in visible:
            return self._active
        return visible[0] if visible else None

    @property
    def ticker(self) -> str | None:
        """The instrument ticker the linked panels follow, or ``None`` for none."""
        return self._ticker

    def snapshot(self, name: str = "last") -> LayoutSpec:
        """Capture the workspace as a layout that can be stored and applied later.

        Args:
            name: Label for the layout.

        Returns:
            A layout with the requested arrangement (not the one the terminal size
            forced), one slot per panel of it, each panel's link flag, and the
            workspace ticker.
        """
        slots = tuple(self._slots[: SLOT_COUNT[self._requested]])
        return LayoutSpec(
            name=name,
            arrangement=self._requested,
            slots=slots,
            linked=tuple(self._panels[key].linked for key in slots),
            ticker=self._ticker,
        )

    # --- changing -----------------------------------------------------------

    def show(self, key: str, *, slot: int | None = None) -> Panel:
        """Show a function in a slot, or activate it when it is already visible.

        A function that is open in no visible slot takes ``slot`` and the panel that
        was there is hidden but keeps its state. A function remembered in a hidden slot
        swaps places with the one it replaces, so no function is ever open twice.

        Args:
            key: The function to show.
            slot: Index of the visible slot to fill. Defaults to the active panel's.

        Returns:
            The panel now showing the function.

        Raises:
            ValueError: When ``key`` is not hosted, or ``slot`` is not a visible slot.
        """
        panel = self._panel(key)
        if key in self.visible_keys():
            self._set_active(key)
            return panel
        target = self._slot_for(slot)
        self._put_in_slot(key, target)
        self._active = key
        self._commit()
        return panel

    def open_beside(self, key: str, source: str) -> None:
        """Show ``key`` next to the screen ``source`` and move focus into it.

        With several panels visible it opens in the slot that follows ``source``'s,
        wrapping from the last slot to the first. With one panel it takes that screen's
        own slot, so the screen is replaced and keeps its state. A function that is
        already visible is only made active. It is repainted before focus moves, which
        starts its read, as the menu bar's route does through the app's refresh.

        Args:
            key: The function to show.
            source: The function key of the screen that asked; one that is not visible
                leaves the choice of slot to :meth:`show`.

        Raises:
            ValueError: When ``key`` is not hosted.
        """
        panel = self.show(key, slot=self._slot_after(source))
        panel.view.refresh_view()
        panel.view.focus_primary()

    def hide(self, key: str) -> bool:
        """Hide a visible panel, shrinking the arrangement to what is left.

        There is no three-panel arrangement, so closing a panel of four leaves two side
        by side; the others are remembered in hidden slots and return when the
        arrangement is widened again.

        Args:
            key: The function to hide.

        Returns:
            False, and nothing changes, when ``key`` is not visible or is the last
            visible panel; True once it is hidden.
        """
        visible = self.visible_keys()
        if key not in visible or len(visible) == 1:
            return False
        remaining = [shown for shown in visible if shown != key]
        parked = self._slots[len(visible) :]
        self._slots = [*remaining, *parked, key]
        self._requested = (
            Arrangement.ONE if len(remaining) == 1 else Arrangement.SIDE_BY_SIDE
        )
        self._effective = self._fit(self._requested)
        self._commit()
        return True

    def activate(self, key: str) -> None:
        """Make a visible panel the active one.

        Args:
            key: The function whose panel becomes active.

        Raises:
            ValueError: When ``key`` is unknown or not visible.
        """
        self._panel(key)
        if key not in self.visible_keys():
            raise ValueError(f"function '{key}' is not visible")
        self._set_active(key)

    def set_arrangement(
        self, requested: Arrangement, *, width: int, height: int
    ) -> Arrangement:
        """Request an arrangement and fit it to the terminal.

        The request is remembered even when the terminal is too small to show it, so
        calling this again after a resize restores it. Slots the request needs and the
        workspace does not yet remember are filled with the first legacy functions not
        in use.

        Args:
            requested: The arrangement the user asked for.
            width: Terminal width in columns.
            height: Terminal height in rows.

        Returns:
            The arrangement actually shown.

        Raises:
            ValueError: When the workspace hosts fewer functions than the request needs.
        """
        if SLOT_COUNT[requested] > len(self._panels):
            raise ValueError(f"cannot fill {SLOT_COUNT[requested]} panels")
        self._last_size = (width, height)
        effective = fit_arrangement(requested, width, height)
        if requested is self._requested and effective is self._effective:
            return effective
        self._requested = requested
        self._effective = effective
        self._fill_slots(SLOT_COUNT[requested])
        self._commit()
        return effective

    def refit(self, width: int, height: int) -> Arrangement:
        """Fit the remembered request to a new terminal size.

        Narrowing shows fewer panels and widening brings the remembered ones back, so
        the request, not the arrangement on screen, is what is fitted.

        Args:
            width: Terminal width in columns.
            height: Terminal height in rows.

        Returns:
            The arrangement now shown.
        """
        return self.set_arrangement(self._requested, width=width, height=height)

    def apply(self, layout: LayoutSpec) -> None:
        """Restore a layout that ``layout_from_record`` has already repaired.

        The arrangement is fitted to the last terminal size given to
        :meth:`set_arrangement`, or shown as requested when none was given yet.

        Args:
            layout: The layout to show. Its ticker becomes the workspace ticker and is
                handed to every linked view, whether or not the ticker changed, because
                the link flags may have.

        Raises:
            ValueError: When a slot names a function the workspace does not host, a
                function appears twice, or the slot count does not fit the arrangement.
        """
        self._check_layout(layout)
        self._requested = layout.arrangement
        self._effective = self._fit(layout.arrangement)
        self._slots = list(layout.slots)
        for key, linked in zip(layout.slots, layout.linked, strict=True):
            self._panels[key].linked = linked
        self._ticker = _clean_ticker(layout.ticker)
        self._hand_ticker_to(self._panels.values())
        self._commit()

    def set_ticker(self, symbol: str | None) -> None:
        """Point every linked panel at an instrument, or at none.

        The symbol is cleaned as a stored layout's ticker is (control characters
        removed, whitespace collapsed, cut to the layout's ticker bound) and then
        upper-cased. A symbol that is empty once cleaned means no ticker. Every linked
        panel's view gets it, shown or hidden, so a view brought on screen later is
        already current. Views that do not implement
        :class:`~fund.tui.workspace.ticker.TickerAware` are skipped, and so are
        unlinked panels. Does nothing, and posts nothing, when the cleaned symbol is the
        one the workspace already holds.

        Args:
            symbol: The instrument ticker, or ``None`` to clear it.
        """
        cleaned = _clean_ticker(symbol)
        if cleaned == self._ticker:
            return
        self._ticker = cleaned
        self._hand_ticker_to(self._panels.values())
        self.post_message(self.Changed())

    # --- events -------------------------------------------------------------

    def on_descendant_focus(self, event: events.DescendantFocus) -> None:
        """Make the panel that holds the newly focused widget the active one."""
        for node in event.widget.ancestors_with_self:
            if isinstance(node, Panel) and node.key in self.visible_keys():
                self._set_active(node.key)
                return

    def on_panel_activated(self, message: Panel.Activated) -> None:
        """Make the panel whose title bar was clicked the active one."""
        if message.panel.key in self.visible_keys():
            self._set_active(message.panel.key)

    def on_panel_close_requested(self, message: Panel.CloseRequested) -> None:
        """Hide the panel whose close button was pressed, unless it is the last."""
        message.stop()
        self.hide(message.panel.key)

    def on_grid_table_instrument_chosen(
        self, message: GridTable.InstrumentChosen
    ) -> None:
        """Load the instrument of a clicked table cell or calendar row everywhere."""
        message.stop()
        self.set_ticker(message.symbol)

    def on_sibling_chips_chosen(self, message: SiblingChips.Chosen) -> None:
        """Load the instrument of a clicked "also in" chip into the whole workspace."""
        message.stop()
        self.set_ticker(message.symbol)

    def on_sec_view_selected(self, message: SecView.Selected) -> None:
        """Open the function a row of the SEC hub names, and move focus into it.

        The function opens as :meth:`open_beside` places it. The workspace ticker
        needs no handing over: every linked panel, shown or hidden, already holds it.
        """
        message.stop()
        self.open_beside(message.key, message.hub)

    def on_open_instrument(self, message: OpenInstrument) -> None:
        """Link the instrument a screen lists and show its description.

        The description opens as :meth:`open_beside` places it, so the screen that
        asked stays visible whenever a second panel is on screen. A description panel
        that does not follow the ticker is handed the instrument all the same, because
        the user asked to see this one, and it stays unlinked.
        """
        message.stop()
        self.set_ticker(message.symbol)
        description = self._panel(_DESCRIPTION_KEY)
        if not description.linked and isinstance(description.view, TickerAware):
            description.view.set_ticker(self._ticker)
        self.open_beside(_DESCRIPTION_KEY, message.source)

    def on_panel_link_toggled(self, message: Panel.LinkToggled) -> None:
        """Announce a link flip; the panel has already stored the new value.

        A panel that follows the ticker again is brought to it at once, so it does not
        keep showing an instrument the workspace has moved on from.
        """
        message.stop()
        self._hand_ticker_to((message.panel,))
        self.post_message(self.Changed())

    # --- internals ----------------------------------------------------------

    def _panel(self, key: str) -> Panel:
        try:
            return self._panels[key]
        except KeyError:
            raise ValueError(f"unknown function: {key}") from None

    def _hand_ticker_to(self, panels: Iterable[Panel]) -> None:
        for panel in panels:
            if panel.linked and isinstance(panel.view, TickerAware):
                panel.view.set_ticker(self._ticker)

    def _fit(self, requested: Arrangement) -> Arrangement:
        # Before the app reports a size there is nothing to fit against, and a size of
        # zero would force one panel on a layout that was loaded at startup.
        if self._last_size is None:
            return requested
        return fit_arrangement(requested, *self._last_size)

    def _slot_for(self, slot: int | None) -> int:
        visible = self.visible_keys()
        if slot is None:
            return visible.index(self.active_key) if self.active_key else 0
        if not 0 <= slot < len(visible):
            raise ValueError(f"slot {slot} is not one of the {len(visible)} visible")
        return slot

    def _slot_after(self, key: str) -> int | None:
        """The visible slot after ``key``'s, wrapping; ``None`` when it is hidden."""
        visible = self.visible_keys()
        if key not in visible:
            return None
        return (visible.index(key) + 1) % len(visible)

    def _put_in_slot(self, key: str, target: int) -> None:
        if key in self._slots:
            self._slots[self._slots.index(key)] = self._slots[target]
        self._slots[target] = key

    def _fill_slots(self, count: int) -> None:
        legacy = (key for key in LEGACY_KEYS if key in self._panels)
        others = (key for key in self._panels if key not in LEGACY_KEYS)
        spare = (key for key in (*legacy, *others) if key not in self._slots)
        while len(self._slots) < count:
            self._slots.append(next(spare))

    def _check_layout(self, layout: LayoutSpec) -> None:
        for key in layout.slots:
            self._panel(key)
        if len(set(layout.slots)) != len(layout.slots):
            raise ValueError("a function cannot fill two slots")
        expected = SLOT_COUNT[layout.arrangement]
        if len(layout.slots) != expected or len(layout.linked) != expected:
            raise ValueError(f"{layout.arrangement.value} needs {expected} slots")

    def _set_active(self, key: str) -> None:
        if key == self._active:
            return
        self._active = key
        self._paint_active()

    def _paint_active(self) -> None:
        for key, panel in self._panels.items():
            panel.set_active(key == self.active_key)

    def _paint(self) -> None:
        visible = self.visible_keys()
        for key, panel in self._panels.items():
            shown = key in visible
            panel.display = shown
            panel.view.display = shown
        for arrangement, name in _ARRANGEMENT_CLASS.items():
            self.set_class(arrangement is self._effective, name)
        self._paint_active()

    def _reorder(self) -> None:
        if not self.is_mounted:
            return
        visible = self.visible_keys()
        order = (*visible, *(key for key in self._panels if key not in visible))
        for position, key in enumerate(order):
            self.move_child(self._panels[key], before=position)

    def _commit(self) -> None:
        self._paint()
        self._reorder()
        self.post_message(self.Changed())
