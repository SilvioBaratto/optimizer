"""The ``optimizer`` command: start the stack, then open the cockpit inside it.

``optimizer`` brings the stack up exactly as ``portopt start`` does and attaches the
Textual cockpit (``fund-tui``) running in the fund container, fund-wide or focused on
one portfolio. Everything else about the stack is a ``portopt`` command.

Exit codes: 0 or the cockpit's own status after a session, 1 when the stack could
not be started or the cockpit cannot be reached, 2 for a usage error, 130 when the
person interrupts the start with Ctrl-C.
"""

from __future__ import annotations

import os
import re
import sys
from collections.abc import Sequence
from pathlib import Path

import typer

from app.setup import docker_bootstrap, path_install

_EXIT_FAILURE = 1
_EXIT_USAGE = 2
# The shell convention (128 + SIGINT) that `run_interactive` also reports on Ctrl-C.
_EXIT_INTERRUPTED = 130

# Exported before `app.cli` is imported: that import runs `load_dotenv`, which never
# overrides a variable already set, so a `.env` that names another checkout cannot win
# over the one resolved here. `path_install.resolve_repo` and the host Alembic upgrade
# of `portopt start` (`docker_bootstrap._find_db_package`) read the same variable.
_REPO_ENV = "OPTIMIZER_REPO"

_FUND_SERVICE = "fund"
_COCKPIT_COMPOSE_ARGS = ("--profile", _FUND_SERVICE, "exec", _FUND_SERVICE, "fund-tui")

# Both accepted shapes are spelled out in full. Stripping the hyphens and counting
# digits would also let `-<32 hex>` through, which fund-tui's parser reads as an
# option, after the stack has already started. `fullmatch` rather than `$`, which
# would also accept a trailing newline.
_CANONICAL_ID = re.compile(r"[0-9a-fA-F]{8}(-[0-9a-fA-F]{4}){3}-[0-9a-fA-F]{12}")
_COMPACT_ID = re.compile(r"[0-9a-fA-F]{32}")

_USAGE_LINES = (
    "Run `optimizer` for the fund-wide cockpit, or `optimizer <portfolio-uuid>` "
    "to focus one portfolio.",
    "The stack commands (setup, start, stop, status, migrate) are `portopt <command>`.",
)
_NO_CHECKOUT_MESSAGE = "cannot locate the repo (set OPTIMIZER_REPO)"
_FUND_STOPPED_LINES = (
    "optimizer: the fund engine is not running, so there is no cockpit to attach to.",
    "Configure an LLM backend with `portopt setup --reconfigure`, then run optimizer "
    "again.",
)


class OptimizerUsageError(Exception):
    """The command line is not ``optimizer [<portfolio-uuid>]``.

    Attributes:
        message: What is wrong with the arguments, as the first line shown.
    """

    def __init__(self, message: str) -> None:
        super().__init__(message)
        self.message = message


def _is_portfolio_id(value: str) -> bool:
    return bool(_CANONICAL_ID.fullmatch(value) or _COMPACT_ID.fullmatch(value))


def parse_portfolio_id(args: Sequence[str]) -> str | None:
    """Return the portfolio id named on the command line, or ``None`` for none.

    Args:
        args: The command-line arguments after the program name.

    Returns:
        The single argument unchanged (fund-tui takes the id as written), or
        ``None`` when there are no arguments.

    Raises:
        OptimizerUsageError: There is more than one argument, or the argument is not
            a UUID in canonical (hyphenated) or compact (32 hex digits) form. An
            option such as ``--help`` or a word meant for ``portopt`` is refused
            here, before the stack starts and the passphrase is asked for.
    """
    if len(args) > 1:
        raise OptimizerUsageError(
            f"expected at most one portfolio id, got {len(args)}."
        )
    if not args:
        return None
    if not _is_portfolio_id(args[0]):
        # repr, not the raw text: the argument is untrusted and may carry escape
        # sequences that would otherwise reach the terminal.
        raise OptimizerUsageError(
            f"{args[0]!r} is not a portfolio id (expected a UUID)."
        )
    return args[0]


def _report(*lines: str) -> None:
    for line in lines:
        print(line, file=sys.stderr)


def _start_stack() -> int | None:
    """Run ``portopt start``; return its exit status when it failed, else ``None``."""
    # Imported here because app.cli loads `.env` at import time and `start` must
    # configure lifecycle logging before Alembic is imported, as `portopt start` does.
    from app import cli

    try:
        cli.start(rebuild=False)
    except typer.Exit as exc:
        # `typer.Exit(0)` is a start that ended early, not a failure: the stack is up,
        # so the cockpit still opens.
        return exc.exit_code or None
    return None


def _attach_cockpit(repo: Path, portfolio_id: str | None) -> int:
    """Open the cockpit in the fund container; return its exit status."""
    # `portopt start` leaves the fund engine off, and still exits 0, when no LLM
    # backend is configured; an exec into it would fail with an opaque message.
    if _FUND_SERVICE not in docker_bootstrap.running_services(repo=repo):
        _report(*_FUND_STOPPED_LINES)
        return _EXIT_FAILURE
    forwarded = () if portfolio_id is None else (portfolio_id,)
    return docker_bootstrap.run_interactive(
        *_COCKPIT_COMPOSE_ARGS, *forwarded, repo=repo
    )


def _run_session(repo: Path, portfolio_id: str | None) -> int:
    """Start the stack on ``repo``, then attach the cockpit; return the exit status."""
    try:
        failed = _start_stack()
        if failed is not None:
            return failed
        return _attach_cockpit(repo, portfolio_id)
    except docker_bootstrap.DockerError as exc:
        _report(f"optimizer: {exc}")
        return _EXIT_FAILURE
    except KeyboardInterrupt:
        _report("optimizer: interrupted")
        return _EXIT_INTERRUPTED


def main(argv: Sequence[str] | None = None) -> int:
    """Start the stack and open the fund cockpit, fund-wide or on one portfolio.

    Side effects on the calling process: sets ``os.environ["OPTIMIZER_REPO"]`` to the
    absolute checkout and changes the working directory into it, and leaves both
    changed when it returns. A caller that runs it in-process and needs either one
    back must save and restore them.

    Args:
        argv: The arguments after the program name; ``sys.argv[1:]`` when omitted.

    Returns:
        0, or the cockpit's own exit status, after a session. 1 when no checkout can
        be found, the stack does not start, the fund engine is not running or Docker
        fails; the status `portopt start` exits with, when it fails. 130 when the
        person interrupts the start with Ctrl-C. 2 when the arguments are not one
        optional portfolio id.
    """
    args = sys.argv[1:] if argv is None else list(argv)
    try:
        portfolio_id = parse_portfolio_id(args)
    except OptimizerUsageError as exc:
        _report(f"optimizer: {exc.message}", *_USAGE_LINES)
        return _EXIT_USAGE

    repo = path_install.locate_repo()
    if repo is None:
        _report(f"optimizer: {_NO_CHECKOUT_MESSAGE}")
        return _EXIT_FAILURE
    # A relative `OPTIMIZER_REPO` is read against the directory the command was typed
    # in; once the working directory moves into the checkout it would point at nothing.
    repo = repo.absolute()
    os.environ[_REPO_ENV] = str(repo)
    # `app.cli` loads the `.env` found from the working directory when it is imported,
    # and that file holds the passphrase, auto-migrate, Yahoo terms and log settings
    # `portopt start` reads. Run from the checkout, wherever the command was typed.
    os.chdir(repo)
    return _run_session(repo, portfolio_id)


if __name__ == "__main__":
    sys.exit(main())
