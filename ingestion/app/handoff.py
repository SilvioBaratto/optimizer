"""The host side of the cockpit's request channel.

The cockpit runs inside the fund container and cannot run host commands itself. To ask
for one it writes a small JSON file into the ``./exports`` directory that the compose
file bind-mounts, then exits with ``HANDOFF_EXIT_STATUS``. ``optimizer`` reads that
file here, runs the matching ``portopt`` command and reopens the cockpit.

Everything in the file is untrusted: the container can write any bytes under that name.
The host therefore runs only the argv that ``HOST_ACTIONS`` maps an action name to, and
passes on only a view key from ``VIEW_KEYS`` and a canonical UUID. The one other argv it
runs is a stop that was refused because fund commands are still running and that the
person then agrees, on the terminal, to run again: ``FORCED_HOST_ACTIONS`` holds it for
each stop action. No other string, path or value in the file is ever used. A request is
valid only for the cockpit launch that was given its nonce, so a file left by an earlier
or crashed session cannot run.

Each refusal and each failure to remove the file is logged with a fixed reason and
never with a value taken from the file or the nonce.

The cockpit side is ``fund.tui.handoff``. The import guards keep ``fund`` and ``app``
apart, so that module repeats the exit status, file name, nonce variable, protocol
version, size cap, request keys and action names, and
``tests/test_handoff_protocol_in_step.py`` pins each of them equal on both sides.
"""

from __future__ import annotations

import hmac
import json
import logging
import os
import secrets
import stat
import subprocess
import sys
import uuid
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType

from app.setup import lifecycle

logger = logging.getLogger(__name__)

# The BSD `EX_TEMPFAIL`: "ask again later". No stack command or Textual exit returns
# it, so a cockpit that exits with it can only mean "run my request and reopen me".
HANDOFF_EXIT_STATUS = 75
REQUEST_FILENAME = ".handoff-request.json"
NONCE_ENV = "PORTOPT_HANDOFF_NONCE"
PROTOCOL_VERSION = 1
MAX_REQUEST_BYTES = 4096
REQUEST_KEYS = ("version", "nonce", "action", "view", "portfolio")

# The shell convention (128 + SIGINT) that `docker_bootstrap.run_interactive` reports
# on Ctrl-C too, so the supervisor reads one number for "the person interrupted".
INTERRUPTED_STATUS = 130
# `python -m app.cli`: the stack commands run as this interpreter's module, which needs
# no `portopt` on PATH and cannot pick up another interpreter.
_STACK_CLI_MODULE_ARGS = ("-m", "app.cli")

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

# A stop is refused while a fund run, approval or cockpit still works in the fund
# container, and `--force` kills it. These entries are what a refused stop runs again
# as, once the person agrees: each is the entry of the same name in HOST_ACTIONS with
# `--force` added, kept here so the supervisor never builds an argv itself.
FORCED_HOST_ACTIONS: Mapping[str, tuple[str, ...]] = MappingProxyType(
    {
        "stack.stop": ("stop", "--force"),
        "stack.stop_all": ("stop", "--all", "--force"),
    }
)
# The actions that stop the stack are exactly the ones a refusal can be forced for.
STOP_ACTIONS = frozenset(FORCED_HOST_ACTIONS)
# `migrate` stops the scheduler and the fund engine and leaves them stopped once it has
# upgraded the database, so the supervisor starts the stack again after it.
MIGRATE_ACTION = "stack.migrate"
# `setup --reconfigure` writes the new configuration and never restarts anything, so a
# fund container that keeps running still holds the old provider and secrets until the
# supervisor starts the stack again.
SETUP_ACTION = "stack.setup"
# The actions meant to leave the fund engine running: after one of them an engine that
# is off points at the model backend or at the daemons `migrate` stopped.
START_ACTIONS = frozenset({SETUP_ACTION, "stack.start", MIGRATE_ACTION})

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
        "data",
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

# What is logged on a refusal. Fixed texts only: the file is written by the container,
# so quoting any of it would let a request forge log lines. The nonce is no secret (it
# is on the `docker compose exec` command line, visible in `ps`): it only tells a
# request written for this launch from one that is left over or copied.
_NOT_REGULAR = "the request path is not a regular file"
_TOO_LARGE = "the request file is larger than the size cap"
_NOT_JSON = "the request is not valid UTF-8 JSON"
_WRONG_SHAPE = "the request is not a JSON object with exactly the expected keys"
_WRONG_VERSION = (
    f"the request's protocol version is not the host's ({PROTOCOL_VERSION})"
)
_WRONG_NONCE = "the request's nonce is not the one issued for this launch"
_WRONG_ACTION = "the request's action is not in the fixed table"
_WRONG_VIEW = "the request's view is not a cockpit view"
_WRONG_PORTFOLIO = "the request's portfolio is not a canonical UUID or null"
_NOT_REMOVED = "the request file could not be removed, so it is not run"


class _Refusal(Exception):
    """A request that must not run.

    Attributes:
        reason: A fixed text that is safe to log.
    """

    def __init__(self, reason: str) -> None:
        super().__init__(reason)
        self.reason = reason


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


def discard_request(directory: Path) -> bool:
    """Remove the request file, if there is one.

    A symlink is removed itself and its target is left alone. A failure other than
    "no such file" is logged and not raised.

    Args:
        directory: The exports directory.

    Returns:
        ``True`` when no request file is left, ``False`` when it could not be removed
        (for example a directory planted under the request name).
    """
    try:
        (directory / REQUEST_FILENAME).unlink()
    except FileNotFoundError:
        return True
    except OSError as exc:
        logger.warning(
            "could not remove the cockpit request file (%s)", type(exc).__name__
        )
        return False
    return True


def read_request(directory: Path, nonce: str) -> HandoffRequest | None:
    """Consume the cockpit's request file and return it when it is valid.

    Removal of the file is attempted whatever the outcome, so a refused request cannot
    be replayed by a later call and a valid one runs at most once. A valid request
    whose file could not be removed is refused too, because the next call would
    otherwise return it again. Every refusal is logged with a fixed reason.

    Args:
        directory: The exports directory.
        nonce: The nonce issued to the cockpit launch that has just exited.

    Returns:
        The request. ``None`` when there is no file, or when the file is not all of: a
        regular file (not a symlink), at most ``MAX_REQUEST_BYTES``, a JSON object with
        exactly ``REQUEST_KEYS``, version ``PROTOCOL_VERSION``, the given nonce, an
        action of ``HOST_ACTIONS``, a view of ``VIEW_KEYS`` and a canonical UUID or
        null portfolio, and removed afterwards. Bad input never raises.
    """
    request: HandoffRequest | None = None
    try:
        request = _read_and_validate(directory / REQUEST_FILENAME, nonce)
    except _Refusal as refusal:
        logger.warning("cockpit request refused: %s", refusal.reason)
    finally:
        removed = discard_request(directory)
    if request is not None and not removed:
        logger.warning("cockpit request refused: %s", _NOT_REMOVED)
        return None
    return request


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


def forced_host_argv(request: HandoffRequest) -> tuple[str, ...] | None:
    """Return the ``portopt`` arguments that run a refused stop again with ``--force``.

    Args:
        request: A request returned by ``read_request``.

    Returns:
        The entry of ``FORCED_HOST_ACTIONS`` for the request's action, or ``None``
        when the action has no forced variant, which is every action but a stop.
        Running it kills the fund processes a stop refused over, so the caller asks
        the person first.
    """
    return FORCED_HOST_ACTIONS.get(request.action)


def run_host_action(argv: Sequence[str]) -> int:
    """Run ``portopt <argv>`` with this terminal handed to the command.

    The command is this interpreter running ``app.cli``, started without a shell, so
    ``argv`` is never parsed by one. It reads this process's stdin and writes its
    stdout and stderr, so a prompt or progress display of ``setup`` or ``migrate``
    reaches the person, and no timeout cuts a long migration short.

    Ctrl-C reaches the command as well as this process, because both are in the
    terminal's foreground group. The command is waited for until it has finished, never
    killed: ``portopt migrate`` answers an interrupt by restarting the daemons it
    stopped and removing its partial dump, and a kill would skip that.

    Args:
        argv: The arguments after the program name. Callers pass an entry of
            ``HOST_ACTIONS`` (see ``host_argv``) or, for a refused stop the person
            agreed to force, of ``FORCED_HOST_ACTIONS`` (see ``forced_host_argv``),
            never text from the request file.

    Returns:
        The command's exit status, or 130 when the person interrupted with Ctrl-C at
        any time while it ran, whatever status it ended with.
    """
    # `subprocess.run` would kill the child 0.25 s after the first interrupt.
    process = subprocess.Popen(  # noqa: S603 - fixed argv, this interpreter, no shell
        [sys.executable, *_STACK_CLI_MODULE_ARGS, *argv]
    )
    interrupted = False
    while True:
        try:
            status = process.wait()
        except KeyboardInterrupt:
            interrupted = True
            continue
        return INTERRUPTED_STATUS if interrupted else status


def _read_and_validate(path: Path, nonce: str) -> HandoffRequest | None:
    raw = _read_bytes(path)
    if raw is None:
        return None
    return _validated(_decode(raw), nonce)


def _read_bytes(path: Path) -> bytes | None:
    try:
        if not stat.S_ISREG(path.lstat().st_mode):
            raise _Refusal(_NOT_REGULAR)
        raw = _read_descriptor(os.open(path, _OPEN_FLAGS))
    except FileNotFoundError:
        return None
    except OSError as exc:
        raise _Refusal(
            f"the request file could not be read ({type(exc).__name__})"
        ) from exc
    if len(raw) > MAX_REQUEST_BYTES:
        raise _Refusal(_TOO_LARGE)
    return raw


def _read_descriptor(descriptor: int) -> bytes:
    # The descriptor is closed here, not by `os.fdopen`: a container that swaps a
    # directory in after the `lstat` makes the open succeed and `fdopen` refuse it,
    # which would leave the descriptor open. One more byte than the cap is read so an
    # oversized file is told apart without reading all of it.
    try:
        if not stat.S_ISREG(os.fstat(descriptor).st_mode):
            raise _Refusal(_NOT_REGULAR)
        with os.fdopen(descriptor, "rb", closefd=False) as handle:
            return handle.read(MAX_REQUEST_BYTES + 1)
    finally:
        os.close(descriptor)


def _decode(raw: bytes) -> object:
    try:
        return json.loads(raw.decode("utf-8"))
    except (ValueError, RecursionError) as exc:
        # ValueError covers both bad UTF-8 and bad JSON. RecursionError is kept in case
        # a deeper parse or a larger cap reaches the interpreter's recursion limit.
        raise _Refusal(_NOT_JSON) from exc


def _validated(payload: object, nonce: str) -> HandoffRequest:
    if not isinstance(payload, dict) or set(payload) != set(REQUEST_KEYS):
        raise _Refusal(_WRONG_SHAPE)
    # `type(...) is int`: `True == 1` and `1.0 == 1` would otherwise pass.
    if type(payload["version"]) is not int or payload["version"] != PROTOCOL_VERSION:
        raise _Refusal(_WRONG_VERSION)
    if not _is_expected_nonce(payload["nonce"], nonce):
        raise _Refusal(_WRONG_NONCE)
    action, view, portfolio = payload["action"], payload["view"], payload["portfolio"]
    if not isinstance(action, str) or action not in HOST_ACTIONS:
        raise _Refusal(_WRONG_ACTION)
    if not isinstance(view, str) or view not in VIEW_KEYS:
        raise _Refusal(_WRONG_VIEW)
    if portfolio is not None and not _is_canonical_uuid(portfolio):
        raise _Refusal(_WRONG_PORTFOLIO)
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
