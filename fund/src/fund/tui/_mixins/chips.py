"""Action chips of the shell: a chip runs and greys out exactly as its key does.

A chip carries only the name of an action. Pressing one makes its panel the active one,
because every app-level key acts on the active panel only, and then runs the action
through ``run_action``, which asks ``check_action`` first and then calls the same action
method the key calls. Nothing here decides, approves or writes: every confirm dialog and
the selected-candidate rule are the action's own.
"""

from __future__ import annotations

from functools import partial

from textual.actions import parse
from textual.css.query import NoMatches

from fund.tui._mixins.host import ShellHost
from fund.tui.workspace import ActionChip, Panel

# Said only when a chip is greyed out for a reason other than the database gate.
_UNAVAILABLE = "not available right now"


class ChipsMixin(ShellHost):
    """Press and enablement of the action chips under each panel's title bar.

    Mixed into :class:`~fund.tui.app.ShellApp`. The poll tick's database gate calls
    :meth:`_refresh_chips` when it flips. A screen whose ``check_action`` also depends
    on what it holds calls it after painting.
    """

    async def on_panel_chip_pressed(self, message: Panel.ChipPressed) -> None:
        """Activate the pressed chip's panel, then run the action it names.

        A chip of a panel that is not on screen does nothing, so a press can never
        reach another panel's view.

        Args:
            message: The press, naming the panel and the chip.
        """
        message.stop()
        panel = message.panel
        workspace = self.workspace
        if panel.key not in workspace.visible_keys():
            return
        workspace.activate(panel.key)
        self._keep_keyboard_in(panel)
        await self.run_action(message.chip.action, default_namespace=panel.view)

    def _keep_keyboard_in(self, panel: Panel) -> None:
        """Move the keyboard into ``panel`` unless it is already there.

        A dialog the action opens hands the keyboard back to what had it before. Left in
        another panel, it would return there, and the next Tab or click would make that
        panel the active one again.
        """
        focused = self.focused
        if focused is None or panel not in focused.ancestors_with_self:
            panel.view.focus_primary()

    def _refresh_chips(self) -> None:
        """Grey out every chip whose action ``check_action`` refuses, and say why."""
        try:
            workspace = self.workspace
        except NoMatches:
            return
        reason = self._db_write_refusal() or _UNAVAILABLE
        for panel in workspace.panels():
            panel.sync_chips(partial(self._chip_allowed, panel), reason)

    def _chip_allowed(self, panel: Panel, chip: ActionChip) -> bool:
        """Whether ``run_action`` would run ``chip``: the check the key goes through."""
        namespace, name, parameters = parse(chip.action)
        target = self if namespace == "app" else panel.view
        return bool(target.check_action(name, parameters))
