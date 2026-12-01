"""The host side of the cockpit's request channel.

The cockpit runs inside the fund container and cannot run host commands itself. To ask
for one it writes a small JSON file into the ``./exports`` directory that the compose
file bind-mounts, then exits with ``HANDOFF_EXIT_STATUS``. ``optimizer`` reads that
file here, runs the matching ``portopt`` command and reopens the cockpit.

Everything in the file is untrusted: the container can write any bytes under that name.
The host therefore runs only an action name from ``HOST_ACTIONS``, each mapped to one
fixed argv, and never a string, a path or a view taken from the file. A request is
valid only for the cockpit launch that was given its nonce, so a file left by an
earlier or crashed session cannot run.

This module shares no code with the cockpit side (``fund.tui.handoff``): the import
guards keep ``fund`` and ``app`` apart, so both carry the same constants and a static
test pins them equal.
"""

from __future__ import annotations

import contextlib
import hmac
import json
import os
import secrets
import stat
import uuid
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType

from app.setup import lifecycle

# The BSD `EX_TEMPFAIL`: "ask again later". No stack command or Textual exit returns
# it, so a cockpit that exits with it can only mean "run my request and reopen me".
HANDOFF_EXIT_STATUS = 75
REQUEST_FILENAME = ".handoff-request.json"
NONCE_ENV = "PORTOPT_HANDOFF_NONCE"
PROTOCOL_VERSION = 1
MAX_REQUEST_BYTES = 4096
REQUEST_KEYS = ("version", "nonce", "action", "view", "portfolio")

HOST_ACTIONS: Mapping[str, tuple[str, ...]] = MappingProxyType(
    {
        "stack.start": ("start",),
        "stack.stop": ("stop",),
        "stack.stop_all": ("stop", "--all"),
        "stack.migrate": ("migrate",),
        "stack.setup": ("setup", "--reconfigure"),
        "stack.status": ("status",),
    }
)

VIEW_KEYS = frozenset(
    {
        "posture",
        "deliberation",
        "decisions",
        "mandate",
        "audit",
        "performance",
        "ask",
        "brief",
        "stack",
    }
)

_NONCE_BYTES = 16
# `O_NONBLOCK`: opening a FIFO the container planted under the request name would
# otherwise wait for a writer that never comes and hang the supervisor.
# `O_NOFOLLOW` is missing on Windows, where the `lstat` in `_read_bytes` is the check.
_OPEN_FLAGS = (
    os.O_RDONLY
    | getattr(os, "O_NOFOLLOW", 0)
    | getattr(os, "O_NONBLOCK", 0)
    | getattr(os, "O_BINARY", 0)
)


@dataclass(frozen=True)
class HandoffRequest:
    """A cockpit request that passed every check in ``read_request``.

    Attributes:
        action: A key of ``HOST_ACTIONS``.
        view: A cockpit view key, so the reopened cockpit lands where it was left.
        portfolio: The canonical lowercase UUID the cockpit was focused on, or
            ``None`` for the fund-wide cockpit.
    """

    action: str
    view: str
    portfolio: str | None


def new_nonce() -> str:
    """Return a fresh nonce for one cockpit launch.

    Returns:
        32 lowercase hex digits from the operating system's random source.
    """
    return secrets.token_hex(_NONCE_BYTES)


def exports_directory(repo: Path) -> Path:
    """Return the directory the fund service bind-mounts, where requests are written.

    Args:
        repo: The checkout that holds ``docker-compose.yml``.

    Returns:
        The ``exports`` directory under the checkout.
    """
    return repo / lifecycle.EXPORTS_DIRNAME


def discard_request(directory: Path) -> None:
    """Remove the request file, if there is one.

    A symlink is removed itself and its target is left alone.

    Args:
        directory: The exports directory.
    """
    # Absent is the usual case. Anything else (a directory under that name) cannot be
    # run either, and the supervisor has nothing better to do than carry on.
    with contextlib.suppress(OSError):
        (directory / REQUEST_FILENAME).unlink()


def read_request(directory: Path, nonce: str) -> HandoffRequest | None:
    """Consume the cockpit's request file and return it when it is valid.

    The file is removed whatever the outcome, so a refused request cannot be replayed
    by a later call and a valid one runs at most once.

    Args:
        directory: The exports directory.
        nonce: The nonce issued to the cockpit launch that has just exited.

    Returns:
        The request, or ``None`` when there is no file or it fails any check: not a
        regular file, not a symlink, at most ``MAX_REQUEST_BYTES``, a JSON object with
        exactly ``REQUEST_KEYS``, version ``PROTOCOL_VERSION``, the given nonce, an
        action of ``HOST_ACTIONS``, a view of ``VIEW_KEYS`` and a canonical UUID or
        null portfolio. Bad input never raises.
    """
    try:
        payload = _load_payload(directory / REQUEST_FILENAME)
    finally:
        discard_request(directory)
    return _validated(payload, nonce)


def host_argv(request: HandoffRequest) -> tuple[str, ...]:
    """Return the ``portopt`` arguments that run a request.

    Args:
        request: A request returned by ``read_request``.

    Returns:
        The fixed argument tuple of the request's action, without the program name.

    Raises:
        KeyError: The action is not in ``HOST_ACTIONS``. A request from
            ``read_request`` never raises it.
    """
    return HOST_ACTIONS[request.action]


def _load_payload(path: Path) -> object:
    try:
        raw = _read_bytes(path)
        if raw is None or len(raw) > MAX_REQUEST_BYTES:
            return None
        return json.loads(raw.decode("utf-8"))
    except (OSError, ValueError, RecursionError):
        # ValueError covers both bad UTF-8 and bad JSON; a deeply nested list within
        # the size cap raises RecursionError.
        return None


def _read_bytes(path: Path) -> bytes | None:
    if not stat.S_ISREG(path.lstat().st_mode):
        return None
    descriptor = os.open(path, _OPEN_FLAGS)
    with os.fdopen(descriptor, "rb") as handle:
        if not stat.S_ISREG(os.fstat(handle.fileno()).st_mode):
            return None
        return handle.read(MAX_REQUEST_BYTES + 1)


def _validated(payload: object, nonce: str) -> HandoffRequest | None:
    if not isinstance(payload, dict) or set(payload) != set(REQUEST_KEYS):
        return None
    # `type(...) is int`: `True == 1` and `1.0 == 1` would otherwise pass.
    if type(payload["version"]) is not int or payload["version"] != PROTOCOL_VERSION:
        return None
    if not _is_expected_nonce(payload["nonce"], nonce):
        return None
    action, view, portfolio = payload["action"], payload["view"], payload["portfolio"]
    if not isinstance(action, str) or action not in HOST_ACTIONS:
        return None
    if not isinstance(view, str) or view not in VIEW_KEYS:
        return None
    if portfolio is not None and not _is_canonical_uuid(portfolio):
        return None
    return HandoffRequest(action=action, view=view, portfolio=portfolio)


def _is_expected_nonce(received: object, expected: str) -> bool:
    if not isinstance(received, str) or not expected:
        return False
    # "surrogatepass": JSON can carry a lone surrogate, which strict UTF-8 refuses to
    # encode, and a comparison that raises would be a crash on hostile input.
    return hmac.compare_digest(
        received.encode("utf-8", "surrogatepass"),
        expected.encode("utf-8", "surrogatepass"),
    )


def _is_canonical_uuid(value: object) -> bool:
    # `uuid.UUID` alone also accepts braces, `urn:uuid:`, no hyphens and a leading
    # hyphen; comparing the round trip admits only the one spelling the host passes
    # on to `fund-tui`, where a leading hyphen would be read as an option.
    if not isinstance(value, str):
        return False
    try:
        return str(uuid.UUID(value)) == value
    except ValueError:
        return False
