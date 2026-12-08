"""Data actions of the shell: ask the scheduler to run an ingestion data job.

The Data view binds ``l`` to :meth:`DataMixin.action_data_launch` and ``d`` to
:meth:`DataMixin.action_data_add_instrument`. Each asks first, with a form for a job
that takes arguments and then a confirm that names the command, and then leaves a
``data_request:<name>`` row through ``apply_action("data_job")`` on a worker thread;
the scheduler's request poller starts the job. Unlike the Stack actions this closes
nothing and hands nothing to the host: the cockpit stays open and the job runs in the
scheduler, so the keys work however the cockpit was launched.

Both keys write the database, so they are write actions: the database write gate greys
them out while its breaker is open (``DB_WRITE_ACTIONS`` in ``dbgate``) and each
handler checks the gate itself, as the Ask mixin does for its decision verbs. A
request needs no cockpit-side lock, so the action lock is not taken, but a launch is
refused while another action holds it.
"""

from __future__ import annotations

import shlex
import uuid
from typing import TYPE_CHECKING

from portopt_db.data_jobs import build_argv, get_job
from textual import work

from fund.tui._mixins.flight import _ACTION_BUSY
from fund.tui._mixins.host import ShellHost
from fund.tui.safe_text import describe_error
from fund.tui.screens import ADD_INSTRUMENT_JOB, ConfirmScreen, DataJobFormScreen
from fund.tui.views import DataView

if TYPE_CHECKING:
    from collections.abc import Mapping

_ACTOR = "cockpit"
_SOURCE = "fund-tui"
_KEY_PREFIX = "data-job:"
_VIEW_SELECTOR = "#view-data"

_CANCELLED = "data job cancelled"
_NO_JOB_SELECTED = "select a job in the table first"
_REQUEST_FAILED = "data job request failed: {reason}"
_BACKGROUND_NOTE = (
    "It runs in the background, in the scheduler, and the cockpit stays open."
)
_LONG_RUN_NOTE = "A first full run of daily or yfinance can take many hours."
_LONG_RUNNING_JOBS = frozenset({"daily", "refetch-all", "yfinance"})


def _confirm_prompt(name: str, arguments: Mapping[str, object]) -> str:
    """Name the command a request runs, and what starting it means.

    The command is built by the same argv builder the scheduler runs, so the confirm
    shows what the user would otherwise type.
    """
    command = shlex.join(["portopt", *build_argv(name, arguments)])
    paragraphs = [f"Run {command}?", _BACKGROUND_NOTE]
    if name in _LONG_RUNNING_JOBS:
        paragraphs.append(_LONG_RUN_NOTE)
    return "\n\n".join(paragraphs)


class DataMixin(ShellHost):
    """Data actions: ask, leave a start request and report it, without closing.

    Mixed into :class:`~fund.tui.app.ShellApp`. The two ``action_data_*`` methods are
    the actions the keys of the Data view call.
    """

    def action_data_launch(self) -> None:
        """Start the job under the Data table's cursor, after asking."""
        if self._data_refused():
            return
        name = self.query_one(_VIEW_SELECTOR, DataView).selected_job()
        if name is None:
            self._set_status(_NO_JOB_SELECTED)
            return
        self._ask_data_job(name)

    def action_data_add_instrument(self) -> None:
        """Add one instrument by hand through the add-instrument job, after asking."""
        if self._data_refused():
            return
        self._ask_data_job(ADD_INSTRUMENT_JOB)

    def _data_refused(self) -> bool:
        """Say why a data job cannot start now, if it cannot.

        Returns:
            ``True`` after putting the reason on the status line: the database write
            gate is shut, or a gate-mutating action holds the action lock.
        """
        reason = self._db_write_refusal()
        if reason is None and self._action_lock.locked():
            reason = _ACTION_BUSY
        if reason is None:
            return False
        self._set_status(reason)
        return True

    def _ask_data_job(self, name: str) -> None:
        """Open the job's form when it takes arguments, else go to its confirm."""
        job = get_job(name)
        if not job.args:
            self._confirm_data_job(name, {})
            return

        def _filled(arguments: dict[str, object] | None) -> None:
            if arguments is None:
                self._set_status(_CANCELLED)
            elif not self._data_refused():
                self._confirm_data_job(name, arguments)

        self.push_screen(DataJobFormScreen(job), _filled)

    def _confirm_data_job(self, name: str, arguments: Mapping[str, object]) -> None:
        """Confirm the command with the user, then leave the request."""

        def _confirmed(confirmed: bool | None) -> None:
            if not confirmed:
                self._set_status(_CANCELLED)
            elif not self._data_refused():
                # Checked again: the breaker or another action may have changed
                # while the dialog was open.
                self.last_worker = self._data_job_worker(name, arguments)

        self.push_screen(ConfirmScreen(_confirm_prompt(name, arguments)), _confirmed)

    @work(thread=True, group="data")
    def _data_job_worker(self, name: str, arguments: Mapping[str, object]) -> None:
        """Leave the start request through the unified action path, off the loop.

        Dispatches ``apply_action("data_job")`` on a short session and commits. A
        request refused for its job, its arguments or a request already waiting puts
        the refusal's own message on the status line; any other failure puts a
        one-line description of it there. Each submit carries a fresh idempotency key,
        since a reused key would replay the first result and write nothing.
        """
        from fund.actions import apply_action

        try:
            with self._session_factory() as session:
                result = apply_action(
                    "data_job",
                    session=session,
                    target=name,
                    new_value=dict(arguments),
                    actor=_ACTOR,
                    source=_SOURCE,
                    idempotency_key=f"{_KEY_PREFIX}{uuid.uuid4()}",
                )
                session.commit()
        except ValueError as refusal:
            self.call_from_thread(self._set_status, str(refusal))
            return
        except Exception as exc:  # surface a clean message, never crash the App
            reason = describe_error(exc)
            self.call_from_thread(
                self._set_status, _REQUEST_FAILED.format(reason=reason)
            )
            return
        self.call_from_thread(self._after_data_job, result.message)

    def _after_data_job(self, message: str) -> None:
        """On the event loop once the request committed: report it and repaint."""
        self._set_status(message)
        self._refresh()
