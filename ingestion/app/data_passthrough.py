"""``portopt <job>``: run a data command in the scheduler container.

The 13 ingestion commands (``daily``, ``yfinance``, ``fx``, ...) need the database
coordinates, the secrets and the job slots that only the scheduler container holds.
Typed on the host, ``portopt <job> <args>`` runs ``python -m app.cli <job> <args>``
there in the foreground and hands back its exit status, the way ``portopt fund``
reaches the fund container. A command typed with ``--detach`` is not forwarded: the
host leaves a start request for the scheduler's poller instead (``app.data_detach``).

Exit codes: the command's own status after it ran, 1 when it could not be run (no
checkout, the scheduler stopped, Docker unusable), 130 on Ctrl-C.
"""

from __future__ import annotations

import sys
from collections.abc import Mapping, Sequence

from portopt_db.data_jobs import DATA_JOB_NAMES

from app.setup import docker_bootstrap, path_install

# Set on the scheduler service in docker-compose.yml: inside the container the
# command must run the step itself, and there is no Docker to look for.
RUN_LOCAL_ENV = "PORTOPT_RUN_LOCAL"

_RUN_LOCAL_VALUES = frozenset({"1", "true", "yes"})
# Kept on the host: `--help` is Typer's own, `-h` is no option of the app and Typer
# refuses it with a usage error that needs no Docker, and `--detach` hands the run to
# the scheduler through a request row instead of following it in the container.
_HOST_OPTIONS = frozenset({"--help", "-h", "--detach"})

_EXIT_FAILURE = 1
# The shell convention (128 + SIGINT) that `run_interactive` also reports on Ctrl-C.
_EXIT_INTERRUPTED = 130

_SCHEDULER_SERVICE = "scheduler"
_INGESTION_PROFILE = "ingestion"
_NO_TERMINAL_FLAG = "-T"

_NO_CHECKOUT_MESSAGE = "cannot locate the repo (set OPTIMIZER_REPO)"
_SCHEDULER_STOPPED_MESSAGE = "the scheduler is not running."
_START_HINT = "Run `portopt start` to start it."


def should_forward(argv: Sequence[str], environ: Mapping[str, str]) -> bool:
    """Tell whether ``portopt <argv>`` belongs in the scheduler container.

    Args:
        argv: The arguments after the program name.
        environ: The process environment, read for ``PORTOPT_RUN_LOCAL``.

    Returns:
        True when the first argument is a data job, no help or ``--detach`` option is
        among the arguments and ``PORTOPT_RUN_LOCAL`` is not switched on (``1``,
        ``true`` or ``yes``, in any case).
    """
    if not argv or argv[0] not in DATA_JOB_NAMES:
        return False
    if _HOST_OPTIONS.intersection(argv):
        return False
    return environ.get(RUN_LOCAL_ENV, "").lower() not in _RUN_LOCAL_VALUES


def _report(*lines: str) -> None:
    for line in lines:
        print(line, file=sys.stderr)


def _compose_exec_args(argv: Sequence[str], *, terminal: bool) -> tuple[str, ...]:
    # Without -T, compose allocates a pseudo-terminal for the exec, which turns
    # every newline on a piped stdout into a carriage return and a newline and
    # fails outright when stdin is not a terminal.
    flags = () if terminal else (_NO_TERMINAL_FLAG,)
    return (
        "--profile",
        _INGESTION_PROFILE,
        "exec",
        *flags,
        _SCHEDULER_SERVICE,
        "python",
        "-m",
        "app.cli",
        *argv,
    )


def run_data_job(
    argv: Sequence[str], *, stdin_is_tty: bool, stdout_is_tty: bool
) -> int:
    """Run a data command in the scheduler container and return its exit status.

    Args:
        argv: The command and its arguments as typed, passed on untouched: no shell,
            no splitting, and an option whose value starts with a dash stays intact.
            The first element is a name from ``DATA_JOB_NAMES``.
        stdin_is_tty: Whether this process's stdin is a terminal.
        stdout_is_tty: Whether this process's stdout is a terminal. A terminal is
            allocated in the container only when both ends are terminals, so output
            piped from a command carries no carriage returns.

    Returns:
        The command's own exit status. 1 when no checkout can be found, the scheduler
        is not running or Docker cannot be run; 130 when the person interrupts with
        Ctrl-C.
    """
    prefix = f"portopt {argv[0]}:"
    repo = path_install.locate_repo()
    if repo is None:
        _report(f"{prefix} {_NO_CHECKOUT_MESSAGE}")
        return _EXIT_FAILURE
    terminal = stdin_is_tty and stdout_is_tty
    try:
        # `run_interactive` checks neither Docker nor the service, and an exec into
        # a stopped one would fail with an opaque message.
        if _SCHEDULER_SERVICE not in docker_bootstrap.running_services(repo=repo):
            _report(f"{prefix} {_SCHEDULER_STOPPED_MESSAGE}", _START_HINT)
            return _EXIT_FAILURE
        return docker_bootstrap.run_interactive(
            *_compose_exec_args(argv, terminal=terminal),
            repo=repo,
            winpty=terminal,
        )
    except OSError as exc:
        # A host with no `docker` on PATH raises here instead of answering.
        _report(f"{prefix} cannot run docker: {exc}")
        return _EXIT_FAILURE
    except KeyboardInterrupt:
        _report(f"{prefix} interrupted")
        return _EXIT_INTERRUPTED
