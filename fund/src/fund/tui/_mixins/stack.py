"""Stack actions of the shell: ask ``optimizer`` to run a stack command on the host.

The cockpit runs in the fund container and cannot start, stop, migrate, set up or check
the stack itself. Each action here confirms with the user, records a request through
:func:`fund.tui.handoff.write_request` and exits with the reserved status, so the host
``optimizer`` command runs the matching ``portopt`` command in this terminal and then
reopens the cockpit on the same view and portfolio. The Stack view binds one key to each
action: ``s`` start, ``h`` stop, ``m`` migrate, ``c`` setup and ``i`` status.

Every action confirms, because closing the cockpit ends whatever it is doing: the
dialog names a run or an Ask question in flight. A gate-mutating action that holds the
action lock is not confirmed over at all, since it may be mid-commit.
"""

from __future__ import annotations

import logging

from fund.tui._mixins.flight import _ACTION_BUSY
from fund.tui._mixins.host import ShellHost
from fund.tui.exports import export_path
from fund.tui.handoff import (
    HANDOFF_EXIT_STATUS,
    REQUEST_FILENAME,
    HandoffUnavailable,
    launched_by_optimizer,
    write_request,
)
from fund.tui.screens import ConfirmScreen, ScopePickScreen
from fund.tui.workspace import LEGACY_KEYS

logger = logging.getLogger(__name__)

# The host action names, as `fund.tui.handoff.HOST_ACTION_NAMES` spells them.
_START = "stack.start"
_STOP = "stack.stop"
_STOP_ALL = "stack.stop_all"
_MIGRATE = "stack.migrate"
_SETUP = "stack.setup"
_STATUS = "stack.status"

# What the host runs for each action, as a person would type it in a terminal.
_COMMANDS = {
    _START: "portopt start",
    _STOP: "portopt stop",
    _STOP_ALL: "portopt stop --all",
    _MIGRATE: "portopt migrate",
    _SETUP: "portopt setup --reconfigure",
    _STATUS: "portopt status",
}
# The stop key offers both stops, so the line shown outside optimizer names both.
_RUN_INSTEAD = {
    **_COMMANDS,
    _STOP: f"{_COMMANDS[_STOP]} or {_COMMANDS[_STOP_ALL]}",
}

# The stop dialog's buttons: (label, value). A value maps to its host action below.
_STOP_CHOICES = [("Fund engine", "stop"), ("Whole stack", "stop_all")]
_STOP_ACTIONS = {"stop": _STOP, "stop_all": _STOP_ALL}

_NOT_FROM_OPTIMIZER = (
    "the cockpit was not started by optimizer, so run {command} in a terminal instead"
)
_WRITE_FAILED = (
    "could not record the request for optimizer: nothing was run and the cockpit "
    "stays open"
)
_WRITE_FAILED_LOG = "host request not written (%s)"
_CANCELLED = "stack action cancelled"

_CONFIRM_PROMPT = (
    "Run {command}?\n\n"
    "The cockpit closes, {command} runs in this terminal, and the cockpit reopens "
    "here afterwards if the fund engine is running."
)
_STOP_PROMPT = (
    f"Stop the fund engine ({_COMMANDS[_STOP]}) or the whole stack "
    f"({_COMMANDS[_STOP_ALL]})?\n\n"
    "The cockpit closes and the command runs in this terminal. "
    "The cockpit does not reopen after a stop."
)
_IN_FLIGHT_LEAD = "Closing the cockpit ends what is still in progress: "
_RUN_IN_FLIGHT = "a run or an inputs save"
_ASK_IN_FLIGHT = "an Ask question"


def _not_started_by_optimizer(action: str) -> str:
    return _NOT_FROM_OPTIMIZER.format(command=_RUN_INSTEAD[action])


def _with_in_flight(prompt: str, in_flight: str | None) -> str:
    """Append what closing the cockpit would end, or return the prompt unchanged."""
    if in_flight is None:
        return prompt
    return f"{prompt}\n\n{_IN_FLIGHT_LEAD}{in_flight}."


class StackMixin(ShellHost):
    """Stack actions: confirm, record a host request and exit for ``optimizer``.

    Mixed into :class:`~fund.tui.app.ShellApp`. The five ``action_stack_*`` methods
    are the actions the keys of the Stack view call.
    """

    def stack_in_flight(self) -> str | None:
        """Name the work that closing the cockpit would end.

        Returns:
            The names of a run or inputs save in flight and of an Ask question not yet
            answered, joined with commas, or ``None`` when nothing is running.
        """
        names = []
        if self._round_in_flight():
            names.append(_RUN_IN_FLIGHT)
        if self._ask_busy():
            names.append(_ASK_IN_FLIGHT)
        return ", ".join(names) or None

    def action_stack_start(self) -> None:
        """Ask the host to start the stack, after a confirm."""
        self._confirm_host_action(_START)

    def action_stack_migrate(self) -> None:
        """Ask the host to back up and migrate the database, after a confirm."""
        self._confirm_host_action(_MIGRATE)

    def action_stack_setup(self) -> None:
        """Ask the host to run the setup again, after a confirm."""
        self._confirm_host_action(_SETUP)

    def action_stack_status(self) -> None:
        """Ask the host to print the stack status, after a confirm."""
        self._confirm_host_action(_STATUS)

    def action_stack_stop(self) -> None:
        """Ask the host to stop the fund engine or the whole stack.

        One dialog offers both stops, and picking one is the confirm; Cancel and
        ``escape`` record nothing.
        """
        if self._refuse_stack_action(_STOP):
            return
        prompt = _with_in_flight(_STOP_PROMPT, self.stack_in_flight())

        def _picked(scope: str | None) -> None:
            if scope is None:
                self._set_status(_CANCELLED)
            else:
                self._request_host_action(_STOP_ACTIONS[scope])

        self.push_screen(ScopePickScreen(prompt, _STOP_CHOICES), _picked)

    def _confirm_host_action(self, action: str) -> None:
        """Confirm ``action`` with the user, then record it for the host."""
        if self._refuse_stack_action(action):
            return
        prompt = _with_in_flight(
            _CONFIRM_PROMPT.format(command=_COMMANDS[action]), self.stack_in_flight()
        )

        def _confirmed(confirmed: bool | None) -> None:
            if confirmed:
                self._request_host_action(action)
            else:
                self._set_status(_CANCELLED)

        self.push_screen(ConfirmScreen(prompt), _confirmed)

    def _refuse_stack_action(self, action: str) -> bool:
        """Say why ``action`` cannot run now, if it cannot.

        Returns:
            ``True`` after putting the reason on the status line: the cockpit was not
            started by ``optimizer``, or a gate-mutating action holds the action lock.
        """
        if not launched_by_optimizer():
            self._set_status(_not_started_by_optimizer(action))
            return True
        if self._action_lock.locked():
            self._set_status(_ACTION_BUSY)
            return True
        return False

    def _request_host_action(self, action: str) -> None:
        """Record the host request and exit for ``optimizer`` to run it.

        Checks again what the dialog checked, because the user may have taken a while
        to answer. A request that cannot be written leaves the cockpit open. Once it is
        written, the workspace layout is stored (a bounded wait) so the reopened cockpit
        shows the same panels; a store that cannot take it does not stop the exit.
        """
        if self._refuse_stack_action(action):
            return
        try:
            write_request(
                export_path(REQUEST_FILENAME).parent,
                action,
                self._current_view_key(),
                self._portfolio_id,
            )
        except HandoffUnavailable:
            self._set_status(_not_started_by_optimizer(action))
            return
        except (OSError, ValueError) as exc:
            # The class name only: the message can quote a path or request values.
            logger.warning(_WRITE_FAILED_LOG, type(exc).__name__)
            self._set_status(_WRITE_FAILED)
            return
        self._save_layout_now()
        # Through `exit` so the app's own unmount cleanup runs.
        self.exit(return_code=HANDOFF_EXIT_STATUS)

    def _current_view_key(self) -> str:
        """The key of the view the host reopens the cockpit on.

        The active panel's key when it is one of the ten views the host can name. For
        any other function, the legacy view shown last, which is Posture when none was.
        """
        key = self.workspace.active_key
        return key if key in LEGACY_KEYS else self._last_legacy_view
