"""The cockpit side of the request channel to the host ``optimizer`` command.

The cockpit runs inside the fund container and cannot run host commands. To ask for
one (start, stop, migrate, set up or check the stack) it writes a small JSON request
into the exports directory, which the compose file bind-mounts from the host, and then
exits with ``HANDOFF_EXIT_STATUS``. ``optimizer`` validates the file, runs the matching
``portopt`` command and reopens the cockpit.

The request carries no credential: the action name selects a fixed host command, the
view and portfolio say where to reopen, and the nonce, a token issued for each launch,
proves the cockpit was started by the ``optimizer`` that reads the file. The nonce is
kept out of the logs. A cockpit started any other way has no nonce and therefore cannot
record a request. Stdlib only, so the TUI import stays light.
"""

from __future__ import annotations

import json
import logging
import os
import re
import tempfile
import uuid
from pathlib import Path

logger = logging.getLogger(__name__)

# The constants and action names below repeat the host's in
# `ingestion/app/handoff.py`: the import guards forbid `fund` and `app` from sharing a
# module, and `tests/test_handoff_protocol_in_step.py` pins them equal.
HANDOFF_EXIT_STATUS = 75
REQUEST_FILENAME = ".handoff-request.json"
NONCE_ENV = "PORTOPT_HANDOFF_NONCE"
PROTOCOL_VERSION = 1
MAX_REQUEST_BYTES = 4096
REQUEST_KEYS = ("version", "nonce", "action", "view", "portfolio")

HOST_ACTION_NAMES = frozenset(
    {
        "stack.start",
        "stack.stop",
        "stack.stop_all",
        "stack.migrate",
        "stack.setup",
        "stack.status",
    }
)

# `new_nonce` on the host issues 16 random bytes as lowercase hex.
_NONCE_PATTERN = re.compile(r"[0-9a-f]{32}")
_TEMP_PREFIX = ".handoff-request-"


# A state the Stack view reports to the user ("not started by optimizer"), not a
# fault, so it is named for the state and carries no Error suffix.
class HandoffUnavailable(RuntimeError):  # noqa: N818
    """The cockpit was not started by ``optimizer``, so it cannot ask the host."""


def launched_by_optimizer() -> bool:
    """Tell whether ``optimizer`` started this cockpit and can read its requests.

    Returns:
        ``True`` when the nonce variable holds 32 lowercase hex digits. ``False`` when
        it is unset, empty or malformed, as in a cockpit opened with
        ``docker compose exec fund fund-tui``.
    """
    return _NONCE_PATTERN.fullmatch(os.environ.get(NONCE_ENV, "")) is not None


def write_request(
    directory: Path, action: str, view: str, portfolio: uuid.UUID | None
) -> None:
    """Record a host request for ``optimizer`` to run after the cockpit exits.

    The request is written to a temporary file in ``directory`` and renamed onto
    ``REQUEST_FILENAME``, so the host never reads a half-written file and a failed
    write leaves nothing behind. The caller exits with ``HANDOFF_EXIT_STATUS`` after
    this returns.

    Args:
        directory: The exports directory, ``fund.tui.exports.export_directory()``. It
            must already exist.
        action: One of ``HOST_ACTION_NAMES``.
        view: The key of the cockpit view to reopen on.
        portfolio: The portfolio the cockpit is focused on, or ``None`` for the
            fund-wide cockpit.

    Raises:
        ValueError: ``action`` is not one of ``HOST_ACTION_NAMES``, or the request
            would exceed ``MAX_REQUEST_BYTES``, which the host refuses.
        HandoffUnavailable: ``optimizer`` did not start this cockpit.
        OSError: The request could not be written.
    """
    if action not in HOST_ACTION_NAMES:
        raise ValueError("action is not one of the fixed host actions")
    if not launched_by_optimizer():
        raise HandoffUnavailable(
            "this cockpit was not started by optimizer, so it cannot ask the host"
        )
    payload = {
        "version": PROTOCOL_VERSION,
        "nonce": os.environ[NONCE_ENV],
        "action": action,
        "view": view,
        "portfolio": None if portfolio is None else str(portfolio),
    }
    body = json.dumps(payload).encode("utf-8")
    if len(body) > MAX_REQUEST_BYTES:
        raise ValueError("the request is larger than the host accepts")
    _replace_request(directory, body)


def _replace_request(directory: Path, body: bytes) -> None:
    # `mkstemp` creates the file owner-only whatever the umask, and in `directory`
    # itself because a rename across filesystems is not atomic.
    descriptor, temp_name = tempfile.mkstemp(dir=directory, prefix=_TEMP_PREFIX)
    temp_path = Path(temp_name)
    try:
        with os.fdopen(descriptor, "wb") as handle:
            handle.write(body)
        temp_path.replace(directory / REQUEST_FILENAME)
    except BaseException:
        _remove_temp(temp_path)
        raise


def _remove_temp(temp_path: Path) -> None:
    try:
        temp_path.unlink()
    except FileNotFoundError:
        return
    except OSError as exc:
        # The class name only, as on the host: nothing taken from the shared exports
        # directory goes into a log line.
        logger.warning(
            "could not remove the temporary request file (%s)", type(exc).__name__
        )
