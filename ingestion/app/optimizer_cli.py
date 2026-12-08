"""The ``optimizer`` command: start the stack, then open the cockpit inside it.

``optimizer`` brings the stack up exactly as ``portopt start`` does and attaches the
Textual cockpit (``fund-tui``) running in the fund container, fund-wide or focused on
one portfolio. Everything else about the stack is a ``portopt`` command. When no stack
is running and the command runs on a terminal, it asks before it starts one; off a
terminal it starts as before.

The cockpit cannot run a host command itself. It can record a request in the exports
directory (``app.handoff``) and exit with ``HANDOFF_EXIT_STATUS``. ``optimizer`` then
runs the matching ``portopt`` command in the person's terminal and opens the cockpit
again on the view and portfolio the request names. Each cockpit launch is given a
fresh nonce and only a request carrying it is run, so a request that is left over,
written without this launch's nonce or malformed runs nothing. ``portopt migrate``
leaves the daemons stopped and ``portopt setup`` restarts nothing, so after a migrate
or a setup that succeeded ``optimizer`` starts the stack again, as it does at launch,
before it reopens the cockpit.

Exit codes: 0 or the cockpit's own status after a session, 1 when the stack could
not be started or the person declined to start it, the cockpit cannot be reached or a
request was refused, 2 for a usage error, 130 when the person interrupts the question,
the start or a requested command with Ctrl-C.
"""

from __future__ import annotations

import logging
import os
import re
import sys
from collections.abc import Sequence
from pathlib import Path

import typer

from app import handoff
from app.setup import docker_bootstrap, path_install

logger = logging.getLogger(__name__)

_EXIT_FAILURE = 1
_EXIT_USAGE = 2

# Exported before `app.cli` is imported: that import runs `load_dotenv`, which never
# overrides a variable already set, so a `.env` that names another checkout cannot win
# over the one resolved here. `path_install.resolve_repo` and the host Alembic upgrade
# of `portopt start` (`docker_bootstrap._find_db_package`) read the same variable.
_REPO_ENV = "OPTIMIZER_REPO"

_FUND_SERVICE = "fund"
_DATABASE_SERVICE = "db"
_EXEC_COMPOSE_ARGS = ("--profile", _FUND_SERVICE, "exec")
# `docker compose exec` reads its options before the service name.
_ENV_OPTION = "-e"
_COCKPIT_PROGRAM = "fund-tui"
_VIEW_OPTION = "--view"
_YES_ANSWERS = frozenset({"y", "yes"})
# Enter alone takes the capitalised default of the `[Y/n]` question.
_START_ANSWERS = _YES_ANSWERS | frozenset({""})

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
_NOT_RUNNING_LINES = (
    "optimizer: the fund engine is not running, so the cockpit is not reopened.",
    "Run `optimizer` again to start the stack.",
)
_NOT_VALID_LINE = "optimizer: the cockpit's request was not valid, so nothing was run."
_NOT_REMOVABLE_LINE = (
    "optimizer: the old cockpit request file in exports/ cannot be removed, so "
    "requests from the cockpit are refused until it is."
)
_INTERRUPTED_LINE = "optimizer: interrupted"
_NO_INPUT_LINE = "optimizer: no input, carrying on."
_FORCE_PROMPT = "Stop anyway? What is still running is killed mid-flight. [y/N] "
_START_PROMPT = "The stack is not running. Start it now? [Y/n] "
_NOT_STARTED_LINE = "optimizer: not started."
_ENTER_PROMPT = "Press Enter to reopen the cockpit. "
# Log messages: only a key of the fixed action table and the exit status are formatted
# in, never a value of the request file, which the container writes.
_RAN_LOG = "host action %s exited with status %d"
_FORCED_LOG = "host action %s run again with --force exited with status %d"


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
    return _FUND_SERVICE in docker_bootstrap.running_services(repo=repo)


def _cockpit_args(
    portfolio_id: str | None, view: str | None, nonce: str
) -> tuple[str, ...]:
    """Return the ``docker compose`` arguments that open ``fund-tui``.

    The nonce is passed with ``-e``, which has to come before the service name; it
    reaches the cockpit as the variable ``fund.tui.handoff`` reads.
    """
    focus = () if portfolio_id is None else (portfolio_id,)
    shown = () if view is None else (_VIEW_OPTION, view)
    return (
        *_EXEC_COMPOSE_ARGS,
        _ENV_OPTION,
        f"{handoff.NONCE_ENV}={nonce}",
        _FUND_SERVICE,
        _COCKPIT_PROGRAM,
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
    # `portopt start` leaves the fund engine off, and still exits 0, when no LLM
    # backend is configured; an exec into it would fail with an opaque message.
    if not _fund_engine_runs(repo):
        _report(*_FUND_STOPPED_LINES)
        return _EXIT_FAILURE
    return docker_bootstrap.run_interactive(
        *_cockpit_args(portfolio_id, view, nonce), repo=repo
    )


def _on_terminal() -> bool:
    return sys.stdin.isatty() and sys.stdout.isatty()


def _ask(prompt: str) -> str | None:
    """Put a question to the person; return ``None`` at end of input."""
    try:
        return input(prompt)
    except EOFError:
        # The prompt was written without a newline: end its line before anything else.
        print()
        return None


def _read_answer(prompt: str) -> str | None:
    """Ask on the terminal; return ``None`` when there is no terminal or no input."""
    if not _on_terminal():
        return None
    answer = _ask(prompt)
    if answer is None:
        _report(_NO_INPUT_LINE)
    return answer


def _agrees_to_force() -> bool:
    answer = _read_answer(_FORCE_PROMPT)
    return answer is not None and answer.strip().lower() in _YES_ANSWERS


def _force_is_wanted(repo: Path, status: int) -> bool:
    """Say whether a refused stop should be run again with ``--force``.

    The refusal is told apart from any other failure of ``portopt stop`` by a fund
    process still running in the container, which is what ``stop`` refuses over.
    """
    if status in (0, handoff.INTERRUPTED_STATUS) or not _on_terminal():
        return False
    return bool(docker_bootstrap.fund_drivers(repo=repo)) and _agrees_to_force()


def _run_action(action: str, argv: tuple[str, ...], *, forced: bool = False) -> int:
    """Run one fixed ``portopt`` argument list and log it; return its status.

    A forced run is logged as a warning: it kills what was still running in the fund
    container, which the terminal alone would not leave a record of.
    """
    status = handoff.run_host_action(argv)
    if forced:
        logger.warning(_FORCED_LOG, action, status)
    else:
        # Debug, not info: `cli.start` configures root logging at INFO in this process,
        # so an info line would print between the command's output and the Enter prompt.
        logger.debug(_RAN_LOG, action, status)
    return status


def _run_request(repo: Path, request: handoff.HandoffRequest) -> int:
    """Run the request's fixed ``portopt`` arguments; return the command's status."""
    status = _run_action(request.action, handoff.host_argv(request))
    forced = handoff.forced_host_argv(request)
    if forced is not None and _force_is_wanted(repo, status):
        return _run_action(request.action, forced, forced=True)
    return status


def _start_after_setup(request: handoff.HandoffRequest, status: int) -> int | None:
    """Start the stack again after a setup that succeeded.

    ``portopt setup --reconfigure`` restarts nothing, so a fund container that is still
    running holds the old provider and secrets. ``portopt start`` renders the new
    configuration and recreates the container, or stops it when no LLM backend is
    configured; it runs whether the engine runs or not. A setup the person aborted
    changed nothing and starts nothing.

    Returns:
        ``None`` when nothing failed; otherwise the status of the failed start.
    """
    if request.action == handoff.SETUP_ACTION and status == 0:
        return _start_stack()
    return None


def _advice_for_stopped_engine(
    request: handoff.HandoffRequest, status: int
) -> tuple[str, ...]:
    """Return what to tell the person about a fund engine that is off.

    The LLM backend is the cause only for an action that was meant to leave the engine
    running and exited 0; after a failure the output above says what went wrong.
    """
    if status == 0 and request.action in handoff.START_ACTIONS:
        return _FUND_STOPPED_LINES
    return _NOT_RUNNING_LINES


def _ensure_engine_runs(
    repo: Path, request: handoff.HandoffRequest, status: int
) -> int | None:
    """Check the fund engine runs before the cockpit reopens, starting it if need be.

    A setup that succeeded starts the stack so the engine runs on the new
    configuration. A migrate that succeeded has stopped the daemons, so the stack is
    started again the way the first launch starts it. An engine that is still off is
    explained by what the action was for (see ``_advice_for_stopped_engine``).

    Returns:
        ``None`` when the engine runs; otherwise the status that ends the session.
    """
    failed = _start_after_setup(request, status)
    if failed is not None:
        return failed
    running = _fund_engine_runs(repo)
    if not running and request.action == handoff.MIGRATE_ACTION and status == 0:
        failed = _start_stack()
        if failed is not None:
            return failed
        running = _fund_engine_runs(repo)
    if running:
        return None
    _report(*_advice_for_stopped_engine(request, status))
    return _EXIT_FAILURE


def _serve(repo: Path, request: handoff.HandoffRequest) -> int | None:
    """Run a valid request; return the status that ends the session, else ``None``.

    ``None`` means the cockpit is to be opened again.
    """
    status = _run_request(repo, request)
    if status == handoff.INTERRUPTED_STATUS:
        _report(_INTERRUPTED_LINE)
        return handoff.INTERRUPTED_STATUS
    if status == 0 and request.action in handoff.STOP_ACTIONS:
        _report(*_STOPPED_LINES)
        return 0
    ended = _ensure_engine_runs(repo, request, status)
    if ended is not None:
        return ended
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
        command; 0 after a stop; the status of `portopt start` when the start that
        follows a migrate or a setup fails.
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


def _stack_is_down(repo: Path) -> bool:
    """Say whether the stack is stopped, judged by its database service.

    Every other service waits on the database, so one that runs means a stack the
    person already started: `portopt start` then only brings up what is missing and
    needs no question. A Docker error counts as down because the stack cannot be shown
    to run; the start that follows reports Docker's own failure.
    """
    try:
        return _DATABASE_SERVICE not in docker_bootstrap.running_services(repo=repo)
    except docker_bootstrap.DockerError:
        return True


def _confirm_start() -> bool:
    """Ask whether to start the stack; true off a terminal, where nobody can answer."""
    if not _on_terminal():
        return True
    answer = _ask(_START_PROMPT)
    return answer is not None and answer.strip().lower() in _START_ANSWERS


def _launch_stack(repo: Path) -> int | None:
    """Start the stack, asking first when it is stopped.

    Only the first start of a session goes through here: the start that follows a
    migrate calls ``_start_stack`` directly, so a session asks at most once.

    Returns:
        ``None`` when the stack is up; otherwise the status that ends the session.
    """
    if _stack_is_down(repo) and not _confirm_start():
        _report(_NOT_STARTED_LINE)
        return _EXIT_FAILURE
    return _start_stack()


def _run_session(repo: Path, portfolio_id: str | None) -> int:
    """Start the stack on ``repo``, then run the cockpit; return the exit status."""
    try:
        failed = _launch_stack(repo)
        if failed is not None:
            return failed
        return _cockpit_loop(repo, portfolio_id)
    except docker_bootstrap.DockerError as exc:
        _report(f"optimizer: {exc}")
        return _EXIT_FAILURE
    except KeyboardInterrupt:
        _report(_INTERRUPTED_LINE)
        return handoff.INTERRUPTED_STATUS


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
        stop. 1 when no checkout can be found, the person declines to start a stopped
        stack, the stack does not start, the fund engine is not running, a cockpit
        request is refused or Docker fails; the status `portopt start` exits with,
        when it fails. 130 when the person interrupts the question, the start or a
        requested command with Ctrl-C. 2 when the arguments are not one optional
        portfolio id.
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
