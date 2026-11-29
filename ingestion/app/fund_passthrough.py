"""The ``portopt fund`` command: run a fund command in the fund container.

The ``fund`` CLI exists only inside the fund container; the host tool installs
``portopt`` alone. ``portopt fund <args>`` runs ``fund <args>`` there and hands back
its exit status, so every fund command is reachable from the host without a shell
into the container.

Exit codes: the command's own status after it ran, 1 when it could not be run (no
checkout, the fund engine stopped, Docker unusable), 130 on Ctrl-C.
"""

from __future__ import annotations

import sys
from collections.abc import Sequence

from app.setup import docker_bootstrap, path_install

_EXIT_FAILURE = 1
# The shell convention (128 + SIGINT) that `run_interactive` also reports on Ctrl-C.
_EXIT_INTERRUPTED = 130

_FUND_SERVICE = "fund"
_FUND_COMMAND = "fund"
_NO_TERMINAL_FLAG = "-T"

_NO_CHECKOUT_MESSAGE = "cannot locate the repo (set OPTIMIZER_REPO)"
_FUND_STOPPED_LINES = (
    "portopt fund: the fund engine is not running.",
    "Run `portopt start` to start it. It starts only when a model backend is "
    "configured (`portopt setup --reconfigure`).",
)


def _report(*lines: str) -> None:
    for line in lines:
        print(line, file=sys.stderr)


def _compose_exec_args(args: Sequence[str], *, terminal: bool) -> tuple[str, ...]:
    """Return the ``docker compose`` arguments that run ``fund <args>``.

    Args:
        args: The fund command and its arguments, forwarded as given.
        terminal: Whether the container may allocate a terminal for the command.
    """
    # Without -T, compose allocates a pseudo-terminal for the exec, which turns
    # every newline on a piped stdout into a carriage return and a newline and
    # fails outright when stdin is not a terminal.
    flags = () if terminal else (_NO_TERMINAL_FLAG,)
    return (
        "--profile",
        _FUND_SERVICE,
        "exec",
        *flags,
        _FUND_SERVICE,
        _FUND_COMMAND,
        *args,
    )


def run_fund(args: Sequence[str], *, stdin_is_tty: bool, stdout_is_tty: bool) -> int:
    """Run ``fund <args>`` in the fund container and return its exit status.

    Args:
        args: The arguments after ``portopt fund``, passed on untouched: no
            shell, no splitting, and an option such as ``--help`` is the fund
            command's, not portopt's.
        stdin_is_tty: Whether this process's stdin is a terminal.
        stdout_is_tty: Whether this process's stdout is a terminal. A terminal is
            allocated in the container only when both ends are terminals, so a
            CSV piped from a fund command carries no carriage returns.

    Returns:
        The command's own exit status. 1 when no checkout can be found, the fund
        engine is not running or Docker cannot be run; 130 when the person
        interrupts the check with Ctrl-C.
    """
    repo = path_install.locate_repo()
    if repo is None:
        _report(f"portopt fund: {_NO_CHECKOUT_MESSAGE}")
        return _EXIT_FAILURE
    terminal = stdin_is_tty and stdout_is_tty
    try:
        # `run_interactive` checks neither Docker nor the service, and an exec into
        # a stopped one would fail with an opaque message.
        if _FUND_SERVICE not in docker_bootstrap.running_services(repo=repo):
            _report(*_FUND_STOPPED_LINES)
            return _EXIT_FAILURE
        return docker_bootstrap.run_interactive(
            *_compose_exec_args(args, terminal=terminal),
            repo=repo,
            winpty=terminal,
        )
    except OSError as exc:
        # A host with no `docker` on PATH raises here instead of answering.
        _report(f"portopt fund: cannot run docker: {exc}")
        return _EXIT_FAILURE
    except KeyboardInterrupt:
        _report("portopt fund: interrupted")
        return _EXIT_INTERRUPTED
