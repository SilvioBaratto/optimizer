"""The ``optimizer`` command: start the stack, then open the cockpit inside it.

``optimizer`` brings the stack up exactly as ``portopt start`` does and attaches the
Textual cockpit (``fund-tui``) running in the fund container, fund-wide or focused on
one portfolio. Everything else about the stack is a ``portopt`` command.

The cockpit cannot run a host command itself. It can record a request in the exports
directory (``app.handoff``) and exit with ``HANDOFF_EXIT_STATUS``. ``optimizer`` then
runs the matching ``portopt`` command in the person's terminal and opens the cockpit
again on the view and portfolio the request names. Each cockpit launch is given a
fresh nonce and only a request carrying it is run, so a request that is left over,
forged or malformed runs nothing.

Exit codes: 0 or the cockpit's own status after a session, 1 when the stack could
not be started, the cockpit cannot be reached or a request was refused, 2 for a usage
error, 130 when the person interrupts the start or a requested command with Ctrl-C.
"""

from __future__ import annotations

import os
import re
import sys
from collections.abc import Sequence
from pathlib import Path

import typer

from app import handoff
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
_EXEC_COMPOSE_ARGS = ("--profile", _FUND_SERVICE, "exec")
# A stop is the one action whose refusal is offered again: it is refused while a fund
# run, approval or cockpit is still working in the container, and `--force` kills them.
_STOP_ACTIONS = frozenset({"stack.stop", "stack.stop_all"})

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
_STOPPED_LINES = (
    "optimizer: the fund engine is stopped, so the cockpit is not reopened.",
    "Run `optimizer` again to start the stack.",
)
# Fixed texts: the request file is written by the container, so nothing from it is
# quoted back to the terminal.
_NOT_VALID_LINE = "optimizer: the cockpit's request was not valid, so nothing was run."
_NOT_REMOVABLE_LINE = (
    "optimizer: the old cockpit request file in exports/ cannot be removed, so "
    "requests from the cockpit are refused until it is."
)
_INTERRUPTED_LINE = "optimizer: interrupted"
_NO_INPUT_LINE = "optimizer: no input, carrying on."
_FORCE_PROMPT = "Stop anyway? What is still running is killed mid-flight. [y/N] "
_ENTER_PROMPT = "Press Enter to reopen the cockpit. "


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


def _fund_engine_runs(repo: Path) -> bool:
    """Say whether the fund service runs, and print why there is no cockpit if not."""
    # `portopt start` leaves the fund engine off, and still exits 0, when no LLM
    # backend is configured; an exec into it would fail with an opaque message.
    if _FUND_SERVICE in docker_bootstrap.running_services(repo=repo):
        return True
    _report(*_FUND_STOPPED_LINES)
    return False


def _cockpit_args(
    portfolio_id: str | None, view: str | None, nonce: str
) -> tuple[str, ...]:
    """Return the ``docker compose`` arguments that open ``fund-tui``.

    The nonce is passed with ``-e``, which has to come before the service name; it
    reaches the cockpit as the variable ``fund.tui.handoff`` reads.
    """
    focus = () if portfolio_id is None else (portfolio_id,)
    shown = () if view is None else ("--view", view)
    return (
        *_EXEC_COMPOSE_ARGS,
        "-e",
        f"{handoff.NONCE_ENV}={nonce}",
        _FUND_SERVICE,
        "fund-tui",
        *focus,
        *shown,
    )


def _attach_cockpit(
    repo: Path, portfolio_id: str | None, view: str | None, nonce: str
) -> int:
    """Open the cockpit in the fund container; return its exit status.

    Args:
        repo: The checkout whose compose project runs the stack.
        portfolio_id: The portfolio to focus, or ``None`` for the fund-wide cockpit.
        view: The cockpit view key to open on, or ``None`` for its default view.
        nonce: The token issued for this launch, which a request must carry.
    """
    if not _fund_engine_runs(repo):
        return _EXIT_FAILURE
    return docker_bootstrap.run_interactive(
        *_cockpit_args(portfolio_id, view, nonce), repo=repo
    )


def _on_terminal() -> bool:
    return sys.stdin.isatty() and sys.stdout.isatty()


def _read_answer(prompt: str) -> str | None:
    """Ask on the terminal; return ``None`` when there is no terminal or no input."""
    if not _on_terminal():
        return None
    try:
        return input(prompt)
    except EOFError:
        # The prompt was written without a newline: end its line before the message.
        print()
        _report(_NO_INPUT_LINE)
        return None


def _agrees_to_force() -> bool:
    answer = _read_answer(_FORCE_PROMPT)
    return answer is not None and answer.strip().lower() in {"y", "yes"}


def _force_is_wanted(repo: Path, status: int) -> bool:
    """Say whether a refused stop should be run again with ``--force``.

    The refusal is told apart from any other failure of ``portopt stop`` by a fund
    process still running in the container, which is what ``stop`` refuses over.
    """
    if status in (0, _EXIT_INTERRUPTED) or not _on_terminal():
        return False
    return bool(docker_bootstrap.fund_drivers(repo=repo)) and _agrees_to_force()


def _run_request(repo: Path, request: handoff.HandoffRequest) -> int:
    """Run the request's fixed ``portopt`` arguments; return the command's status."""
    argv = handoff.host_argv(request)
    status = handoff.run_host_action(argv)
    if request.action in _STOP_ACTIONS and _force_is_wanted(repo, status):
        return handoff.run_host_action((*argv, "--force"))
    return status


def _serve(repo: Path, request: handoff.HandoffRequest) -> int | None:
    """Run a valid request; return the status that ends the session, else ``None``.

    ``None`` means the cockpit is to be opened again.
    """
    status = _run_request(repo, request)
    if status == _EXIT_INTERRUPTED:
        _report(_INTERRUPTED_LINE)
        return _EXIT_INTERRUPTED
    if status == 0 and request.action in _STOP_ACTIONS:
        _report(*_STOPPED_LINES)
        return 0
    if not _fund_engine_runs(repo):
        return _EXIT_FAILURE
    # The command's output is the only trace of what it did; a cockpit that opens at
    # once would draw over it.
    _read_answer(_ENTER_PROMPT)
    return None


def _clear_stale_request(directory: Path) -> None:
    if not handoff.discard_request(directory):
        _report(_NOT_REMOVABLE_LINE)


def _cockpit_loop(repo: Path, portfolio_id: str | None) -> int:
    """Open the cockpit, run the host requests it records, and reopen it each time.

    Args:
        repo: The checkout whose compose project runs the stack.
        portfolio_id: The portfolio the first cockpit focuses, or ``None``.

    Returns:
        The cockpit's exit status once it ends without a request; 1 when the engine
        is not running or a request was refused; 130 when the person interrupts a
        command; 0 after a stop.
    """
    directory = handoff.exports_directory(repo)
    view: str | None = None
    while True:
        _clear_stale_request(directory)
        # A new nonce for every launch: a request is valid only for the cockpit it
        # was issued to, so an old or copied one cannot run again.
        nonce = handoff.new_nonce()
        status = _attach_cockpit(repo, portfolio_id, view, nonce)
        if status != handoff.HANDOFF_EXIT_STATUS:
            handoff.discard_request(directory)
            return status
        request = handoff.read_request(directory, nonce)
        if request is None:
            _report(_NOT_VALID_LINE)
            return _EXIT_FAILURE
        ended = _serve(repo, request)
        if ended is not None:
            return ended
        portfolio_id, view = request.portfolio, request.view


def _run_session(repo: Path, portfolio_id: str | None) -> int:
    """Start the stack on ``repo``, then run the cockpit; return the exit status."""
    try:
        failed = _start_stack()
        if failed is not None:
            return failed
        return _cockpit_loop(repo, portfolio_id)
    except docker_bootstrap.DockerError as exc:
        _report(f"optimizer: {exc}")
        return _EXIT_FAILURE
    except KeyboardInterrupt:
        _report(_INTERRUPTED_LINE)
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
        0, or the cockpit's own exit status, after a session; 0 also after a requested
        stop. 1 when no checkout can be found, the stack does not start, the fund
        engine is not running, a cockpit request is refused or Docker fails; the
        status `portopt start` exits with, when it fails. 130 when the person
        interrupts the start or a requested command with Ctrl-C. 2 when the
        arguments are not one optional portfolio id.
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
