"""The ``optimizer`` command: start the stack, then open the in-container cockpit."""

from __future__ import annotations

import io
import json
import logging
import os
import re
import subprocess
import sys
from collections.abc import Callable, Sequence
from pathlib import Path
from types import MappingProxyType

import pytest
import typer

from app import cli, handoff, optimizer_cli
from app.setup import docker_bootstrap, lifecycle, path_install

_CANONICAL_ID = "12345678-1234-1234-1234-123456789012"
_COMPACT_ID = "12345678123412341234123456789012"
_NONCE_PLACEHOLDER = "PORTOPT_HANDOFF_NONCE=<nonce>"
_ATTACH_ARGS = (
    "--profile",
    "fund",
    "exec",
    "-e",
    _NONCE_PLACEHOLDER,
    "fund",
    "fund-tui",
)
_NONCE_OPTION = re.compile(r"PORTOPT_HANDOFF_NONCE=([0-9a-f]{32})")
_USAGE_LINES = [
    "Run `optimizer` for the fund-wide cockpit, or `optimizer <portfolio-uuid>` "
    "to focus one portfolio.",
    "The stack commands (setup, start, stop, status, migrate) are `portopt <command>`.",
]
_FUND_OFF_LINES = [
    "optimizer: the fund engine is not running, so there is no cockpit to attach to.",
    "Configure an LLM backend with `portopt setup --reconfigure`, then run "
    "optimizer again.",
]
_NOT_RUNNING_LINES = [
    "optimizer: the fund engine is not running, so the cockpit is not reopened.",
    "Run `optimizer` again to start the stack.",
]
_STOPPED_LINES = [
    "optimizer: the fund engine is stopped, so the cockpit is not reopened.",
    "Run `optimizer` again to start the stack.",
]
_NOT_VALID_LINE = "optimizer: the cockpit's request was not valid, so nothing was run."
_NOT_REMOVABLE_LINE = (
    "optimizer: the old cockpit request file in exports/ cannot be removed, so "
    "requests from the cockpit are refused until it is."
)
_INTERRUPTED_LINE = "optimizer: interrupted"
_NO_INPUT_LINE = "optimizer: no input, carrying on."
_NOT_STARTED_LINE = "optimizer: not started."
_START_QUESTION = "The stack is not running. Start it now? [Y/n] "
_ALL_SERVICES = frozenset({"db", "scheduler", "fund"})

# Writes what the cockpit would leave in the exports directory when it exits; the
# arguments are that directory and the nonce the supervisor gave this launch.
_RequestWriter = Callable[[Path, str], None]


def _nonce_of(args: Sequence[str]) -> str:
    """Return the nonce an attach carries, after checking its shape."""
    match = _NONCE_OPTION.fullmatch(args[4])
    assert match is not None, args
    return match.group(1)


def _shape(args: Sequence[str]) -> tuple[str, ...]:
    """Return an attach argv with the nonce replaced by a fixed placeholder."""
    _nonce_of(args)
    return (*args[:4], _NONCE_PLACEHOLDER, *args[5:])


def _payload(launch_nonce: str, /, **overrides: object) -> dict[str, object]:
    """Return a valid request for the given launch, with some fields replaced."""
    return {
        "version": 1,
        "nonce": launch_nonce,
        "action": "stack.start",
        "view": "posture",
        "portfolio": None,
    } | overrides


def _request(**overrides: object) -> _RequestWriter:
    """Return a writer of a valid request, with some fields replaced."""

    def write(directory: Path, nonce: str) -> None:
        (directory / handoff.REQUEST_FILENAME).write_text(
            json.dumps(_payload(nonce, **overrides)), encoding="utf-8"
        )

    return write


def _symlink_to_a_host_file(directory: Path, nonce: str) -> None:
    host_file = directory.parent / "host-file.json"
    host_file.write_text(json.dumps(_payload(nonce)), encoding="utf-8")
    (directory / handoff.REQUEST_FILENAME).symlink_to(host_file)


def _oversized(directory: Path, nonce: str) -> None:
    text = json.dumps(_payload(nonce)) + " " * handoff.MAX_REQUEST_BYTES
    (directory / handoff.REQUEST_FILENAME).write_text(text, encoding="utf-8")


class _Stream(io.StringIO):
    """A text stream that says whether it is a terminal."""

    def __init__(self, text: str, tty: bool) -> None:
        super().__init__(text)
        self._tty = tty

    def isatty(self) -> bool:
        """Report what the test chose."""
        return self._tty


class _Terminal:
    """The person's terminal: what they type, and what the command shows them."""

    def __init__(self, answers: Sequence[str], tty: bool) -> None:
        self.stdin = _Stream("".join(f"{answer}\n" for answer in answers), tty)
        self.stdout = _Stream("", tty)

    @property
    def shown(self) -> str:
        """Everything written to the terminal's output."""
        return self.stdout.getvalue()


class _Collaborators:
    """Stand-ins for everything ``main`` reaches outside its own module."""

    def __init__(self, repo: Path) -> None:
        self.repo = repo
        self.exports = repo / lifecycle.EXPORTS_DIRNAME
        self.located: Path | None = repo
        self.start_error: BaseException | None = None
        self.restart_error: BaseException | None = None
        self.on_restart: Callable[[], None] | None = None
        self.running: set[str] = set(_ALL_SERVICES)
        self.running_failure: BaseException | None = None
        self.on_first_start: Callable[[], None] | None = None
        self.drivers: list[str] = []
        self.attach_status = 0
        self.attach_error: BaseException | None = None
        self.cockpit_script: list[tuple[int, _RequestWriter | None]] = []
        self.action_statuses: list[int] = []
        self.on_action: Callable[[tuple[str, ...]], None] | None = None
        self.events: list[str] = []
        self.start_calls: list[bool] = []
        self.repo_env_during_start: str | None = None
        self.cwd_during_start: Path | None = None
        self.running_calls: list[Path | None] = []
        self.attach_calls: list[tuple[tuple[str, ...], Path | None]] = []
        self.request_present_at_attach: list[bool] = []
        self.actions: list[tuple[str, ...]] = []

    def attach_shapes(self) -> list[tuple[tuple[str, ...], Path | None]]:
        """Return the attaches made, each with its nonce replaced by a placeholder."""
        return [(_shape(args), repo) for args, repo in self.attach_calls]

    def attach_nonces(self) -> list[str]:
        """Return the nonce each attach carried."""
        return [_nonce_of(args) for args, _ in self.attach_calls]

    def script_cockpit(self, *steps: tuple[int, _RequestWriter | None]) -> None:
        """Set, per attach, the exit status and what the cockpit leaves behind."""
        self.cockpit_script = list(steps)

    def locate_repo(self) -> Path | None:
        """Return the checkout the test chose, or ``None`` for "not found"."""
        self.events.append("locate")
        return self.located

    def start(self, rebuild: bool = False) -> None:
        """Record the call, the pinned checkout and the directory, then fail on cue."""
        self.events.append("start")
        self.start_calls.append(rebuild)
        self.repo_env_during_start = os.environ.get("OPTIMIZER_REPO")
        self.cwd_during_start = Path.cwd()
        if self.start_error is not None:
            raise self.start_error
        if len(self.start_calls) == 1 and self.on_first_start is not None:
            self.on_first_start()
        if len(self.start_calls) > 1:
            if self.on_restart is not None:
                self.on_restart()
            if self.restart_error is not None:
                raise self.restart_error

    def running_services(self, *, repo: Path | None = None) -> set[str]:
        """Return the services the test declared running, or fail once on cue."""
        self.events.append("running")
        self.running_calls.append(repo)
        if self.running_failure is not None:
            failure, self.running_failure = self.running_failure, None
            raise failure
        return self.running

    def fund_drivers(self, *, repo: Path | None = None) -> list[str]:
        """Return the fund processes the test declared running."""
        self.events.append("drivers")
        return list(self.drivers)

    def run_interactive(self, *args: str, repo: Path | None = None) -> int:
        """Record the compose argv, act as the cockpit would, return its status."""
        self.events.append("attach")
        self.attach_calls.append((args, repo))
        self.request_present_at_attach.append(
            os.path.lexists(self.exports / handoff.REQUEST_FILENAME)
        )
        if self.attach_error is not None:
            raise self.attach_error
        if not self.cockpit_script:
            return self.attach_status
        status, writer = self.cockpit_script.pop(0)
        if writer is not None:
            writer(self.exports, _nonce_of(args))
        return status

    def run_host_action(self, argv: Sequence[str]) -> int:
        """Record the `portopt` arguments instead of running them."""
        self.events.append("action")
        self.actions.append(tuple(argv))
        if self.on_action is not None:
            self.on_action(tuple(argv))
        return self.action_statuses.pop(0) if self.action_statuses else 0


def _seat_the_person(
    monkeypatch: pytest.MonkeyPatch, answers: Sequence[str], *, tty: bool
) -> _Terminal:
    person = _Terminal(answers, tty)
    monkeypatch.setattr(sys, "stdin", person.stdin)
    monkeypatch.setattr(sys, "stdout", person.stdout)
    return person


@pytest.fixture
def fakes(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> _Collaborators:
    """Replace the stack start, the compose calls and the checkout lookup.

    The command is started from a directory that is not the checkout, as when a
    person types it anywhere on the machine, and with its input and output piped, so
    that no test can block on a prompt it did not set up.
    """
    # `main` writes the pinned checkout into os.environ and changes the working
    # directory; going through monkeypatch first guarantees both are restored.
    monkeypatch.setenv("OPTIMIZER_REPO", "set-by-the-test")
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    monkeypatch.chdir(elsewhere)
    fake = _Collaborators(tmp_path)
    fake.exports.mkdir()
    monkeypatch.setattr(cli, "start", fake.start)
    monkeypatch.setattr(path_install, "locate_repo", fake.locate_repo)
    monkeypatch.setattr(docker_bootstrap, "running_services", fake.running_services)
    monkeypatch.setattr(docker_bootstrap, "fund_drivers", fake.fund_drivers)
    monkeypatch.setattr(docker_bootstrap, "run_interactive", fake.run_interactive)
    monkeypatch.setattr(handoff, "run_host_action", fake.run_host_action)
    _seat_the_person(monkeypatch, (), tty=False)
    return fake


@pytest.fixture
def terminal(monkeypatch: pytest.MonkeyPatch) -> Callable[..., _Terminal]:
    """Return a function that puts the person at a terminal, or at a pipe."""

    def attach(*answers: str, tty: bool = True) -> _Terminal:
        return _seat_the_person(monkeypatch, answers, tty=tty)

    return attach


@pytest.fixture
def stopped_stack(fakes: _Collaborators) -> _Collaborators:
    """``fakes`` with no service running, until ``portopt start`` brings them up."""
    fakes.running = set()
    fakes.on_first_start = lambda: fakes.running.update(_ALL_SERVICES)
    return fakes


@pytest.mark.criterion("REQ-ING-035")
class TestOpeningTheCockpit:
    """``optimizer`` starts the stack and attaches the cockpit in the fund container."""

    @pytest.mark.parametrize("status", [0, 4])
    def test_no_argument_opens_the_fund_wide_cockpit(
        self, fakes: _Collaborators, status: int
    ) -> None:
        """Validates optimizer_cli.main: no argument starts the stack once, attaches
        `fund-tui` on the located checkout and returns the cockpit's exit status."""
        fakes.attach_status = status

        assert optimizer_cli.main([]) == status

        assert fakes.start_calls == [False]
        assert fakes.attach_shapes() == [(_ATTACH_ARGS, fakes.repo)]

    @pytest.mark.parametrize(
        "portfolio_id",
        [_CANONICAL_ID, _COMPACT_ID, _CANONICAL_ID.upper()],
        ids=["canonical", "compact", "upper-case"],
    )
    def test_a_portfolio_id_is_forwarded_verbatim(
        self, fakes: _Collaborators, portfolio_id: str
    ) -> None:
        """Validates optimizer_cli.main: a canonical or compact id reaches `fund-tui`
        unchanged as the last argument."""
        assert optimizer_cli.main([portfolio_id]) == 0

        ((args, repo),) = fakes.attach_shapes()
        assert args == (*_ATTACH_ARGS, portfolio_id)
        assert repo == fakes.repo

    def test_the_stack_starts_before_the_attach(self, fakes: _Collaborators) -> None:
        """Validates optimizer_cli.main: locate the checkout, see whether the stack
        runs, start it, check the fund engine, then attach, in that order."""
        optimizer_cli.main([])

        assert fakes.events == ["locate", "running", "start", "running", "attach"]
        assert fakes.running_calls == [fakes.repo, fakes.repo]

    def test_the_resolved_checkout_is_pinned_for_the_children(
        self, fakes: _Collaborators
    ) -> None:
        """Validates optimizer_cli.main: `OPTIMIZER_REPO` names the resolved checkout
        before the stack starts, and so before `app.cli` is imported and its `.env`
        loaded, and stays set for the attach."""
        optimizer_cli.main([])

        assert fakes.repo_env_during_start == str(fakes.repo)
        assert os.environ["OPTIMIZER_REPO"] == str(fakes.repo)

    def test_the_stack_starts_from_inside_the_checkout(
        self, fakes: _Collaborators
    ) -> None:
        """Validates optimizer_cli.main: the working directory is the checkout while
        `portopt start` runs, so the checkout's `.env` is the one `app.cli` loads
        wherever the command was typed."""
        assert Path.cwd().resolve() != fakes.repo.resolve()

        optimizer_cli.main([])

        assert fakes.cwd_during_start is not None
        assert fakes.cwd_during_start.resolve() == fakes.repo.resolve()

    def test_a_relative_checkout_is_made_absolute_before_the_directory_changes(
        self, fakes: _Collaborators
    ) -> None:
        """Validates optimizer_cli.main: a relative checkout (a relative
        `OPTIMIZER_REPO` typed from the home directory) is made absolute before the
        working directory moves into it, so the compose calls that follow do not look
        for it relative to itself."""
        relative = Path("checkout")
        absolute = Path.cwd() / relative
        absolute.mkdir()
        fakes.located = relative

        assert optimizer_cli.main([]) == 0

        assert fakes.repo_env_during_start == str(absolute)
        assert fakes.running_calls == [absolute, absolute]
        assert fakes.attach_shapes() == [(_ATTACH_ARGS, absolute)]

    def test_a_start_that_exits_with_zero_still_opens_the_cockpit(
        self, fakes: _Collaborators
    ) -> None:
        """Validates optimizer_cli._start_stack: a `typer.Exit(0)` from `portopt start`
        is a start that ended early, not a failure, so the cockpit is still attached."""
        fakes.start_error = typer.Exit(0)

        assert optimizer_cli.main([]) == 0

        assert fakes.events == ["locate", "running", "start", "running", "attach"]


@pytest.mark.criterion("REQ-ING-035")
class TestRefusals:
    """``optimizer`` explains instead of failing deep inside the stack."""

    @pytest.mark.parametrize(
        ("args", "first_line"),
        [
            (["status"], "'status' is not a portfolio id (expected a UUID)."),
            (["--help"], "'--help' is not a portfolio id (expected a UUID)."),
            (
                ["-" + "a" * 32],
                f"'-{'a' * 32}' is not a portfolio id (expected a UUID).",
            ),
            (
                ["12345678-1234-1234-1234-12345678901"],
                "'12345678-1234-1234-1234-12345678901' is not a portfolio id "
                "(expected a UUID).",
            ),
            (
                [_CANONICAL_ID, _COMPACT_ID],
                "expected at most one portfolio id, got 2.",
            ),
        ],
        ids=["word", "help", "option-shaped", "short", "two-ids"],
    )
    def test_anything_else_is_a_usage_error_before_anything_starts(
        self,
        fakes: _Collaborators,
        capsys: pytest.CaptureFixture[str],
        args: list[str],
        first_line: str,
    ) -> None:
        """Validates optimizer_cli.main: a non-id argument or a second argument exits
        2 with the two usage lines, before the checkout is located or the stack
        starts."""
        assert optimizer_cli.main(args) == 2

        assert capsys.readouterr().err.splitlines() == [
            f"optimizer: {first_line}",
            *_USAGE_LINES,
        ]
        assert fakes.events == []

    def test_a_rejected_argument_cannot_inject_terminal_escapes(
        self, fakes: _Collaborators, capsys: pytest.CaptureFixture[str]
    ) -> None:
        """Validates optimizer_cli.main: a rejected argument is echoed in its repr, so
        an escape sequence typed or pasted into it never reaches the terminal."""
        assert optimizer_cli.main(["\x1b[31mred\x07"]) == 2

        err = capsys.readouterr().err
        assert "\x1b" not in err
        assert "\x07" not in err
        assert err.splitlines()[0] == (
            "optimizer: '\\x1b[31mred\\x07' is not a portfolio id (expected a UUID)."
        )
        assert fakes.events == []

    def test_a_trailing_newline_is_not_part_of_an_id(self) -> None:
        """Validates optimizer_cli.parse_portfolio_id: the id patterns match the whole
        argument, so a value ending in a newline is refused."""
        with pytest.raises(optimizer_cli.OptimizerUsageError):
            optimizer_cli.parse_portfolio_id([_CANONICAL_ID + "\n"])

    def test_no_checkout_is_a_plain_message(
        self, fakes: _Collaborators, capsys: pytest.CaptureFixture[str]
    ) -> None:
        """Validates optimizer_cli.main: with no checkout to be found the command says
        so, returns 1 and starts nothing."""
        fakes.located = None

        assert optimizer_cli.main([]) == 1

        assert (
            capsys.readouterr().err
            == "optimizer: cannot locate the repo (set OPTIMIZER_REPO)\n"
        )
        assert fakes.events == ["locate"]

    def test_a_failed_start_stops_everything(self, fakes: _Collaborators) -> None:
        """Validates optimizer_cli.main: when `portopt start` fails (it has already
        printed why) the command returns that status and attaches nothing."""
        fakes.start_error = typer.Exit(3)

        assert optimizer_cli.main([]) == 3

        assert fakes.events == ["locate", "running", "start"]

    def test_an_interrupted_start_is_a_plain_message(
        self, fakes: _Collaborators, capsys: pytest.CaptureFixture[str]
    ) -> None:
        """Validates optimizer_cli.main: Ctrl-C during the build or the wait for the
        services returns 130 with one plain line, attaches nothing and shows no
        traceback."""
        fakes.start_error = KeyboardInterrupt()

        assert optimizer_cli.main([]) == 130

        assert capsys.readouterr().err == "optimizer: interrupted\n"
        assert fakes.events == ["locate", "running", "start"]

    def test_a_stopped_fund_engine_gets_an_explanation(
        self, fakes: _Collaborators, capsys: pytest.CaptureFixture[str]
    ) -> None:
        """Validates optimizer_cli.main: with the fund service not running the command
        explains how to configure an LLM backend and does not try to attach."""
        fakes.running = {"db", "scheduler"}

        assert optimizer_cli.main([]) == 1

        assert capsys.readouterr().err.splitlines() == _FUND_OFF_LINES
        assert fakes.attach_calls == []

    def test_a_docker_failure_is_a_plain_message(
        self, fakes: _Collaborators, capsys: pytest.CaptureFixture[str]
    ) -> None:
        """Validates optimizer_cli.main: a Docker error while attaching prints its
        message and returns 1 instead of a traceback."""
        fakes.attach_error = docker_bootstrap.DockerError("compose is unavailable")

        assert optimizer_cli.main([]) == 1

        assert capsys.readouterr().err == "optimizer: compose is unavailable\n"


@pytest.mark.criterion("REQ-ING-046")
class TestAskBeforeStart:
    """A stack that is not running is started only once the person agrees."""

    @pytest.mark.parametrize(
        "answer", ["", "y", "Y", "YES"], ids=["enter", "y", "upper-y", "upper-yes"]
    )
    def test_enter_or_a_yes_starts_the_stack_and_opens_the_cockpit(
        self,
        stopped_stack: _Collaborators,
        terminal: Callable[..., _Terminal],
        capsys: pytest.CaptureFixture[str],
        answer: str,
    ) -> None:
        """Validates optimizer_cli.main: with no service running, on a terminal, the
        person is asked, and Enter, `y`, `Y` or `YES` starts the stack and opens the
        cockpit."""
        person = terminal(answer)

        assert optimizer_cli.main([]) == 0

        assert _START_QUESTION in person.shown
        assert stopped_stack.start_calls == [False]
        assert len(stopped_stack.attach_calls) == 1
        assert capsys.readouterr().err == ""

    @pytest.mark.parametrize(
        "answers",
        [("n",), ("no",), ("N",), ("maybe",), ()],
        ids=["n", "no", "upper-n", "unrelated-word", "end-of-input"],
    )
    def test_any_other_answer_starts_nothing_and_exits_1(
        self,
        stopped_stack: _Collaborators,
        terminal: Callable[..., _Terminal],
        capsys: pytest.CaptureFixture[str],
        answers: tuple[str, ...],
    ) -> None:
        """Validates optimizer_cli.main: `n`, `no`, a word that is not an answer and
        end of input leave the stack stopped, so nothing starts and no cockpit opens,
        one line says so and the command returns 1."""
        terminal(*answers)

        assert optimizer_cli.main([]) == 1

        assert capsys.readouterr().err == f"{_NOT_STARTED_LINE}\n"
        assert stopped_stack.events == ["locate", "running"]

    def test_ctrl_c_at_the_question_is_a_plain_message(
        self,
        stopped_stack: _Collaborators,
        terminal: Callable[..., _Terminal],
        monkeypatch: pytest.MonkeyPatch,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        """Validates optimizer_cli.main: Ctrl-C at the question returns 130 with the
        interrupted line and no traceback, and starts nothing."""

        def interrupted(_prompt: str) -> str:
            raise KeyboardInterrupt

        terminal()
        monkeypatch.setattr("builtins.input", interrupted)

        assert optimizer_cli.main([]) == 130

        assert capsys.readouterr().err == f"{_INTERRUPTED_LINE}\n"
        assert stopped_stack.events == ["locate", "running"]

    def test_off_a_terminal_the_stack_starts_without_asking(
        self,
        stopped_stack: _Collaborators,
        terminal: Callable[..., _Terminal],
    ) -> None:
        """Validates optimizer_cli.main: with input and output piped nobody can be
        asked, so the stack starts as before and the piped input is left unread."""
        person = terminal("n", tty=False)

        assert optimizer_cli.main([]) == 0

        assert person.shown == ""
        assert person.stdin.read() == "n\n"
        assert stopped_stack.start_calls == [False]
        assert len(stopped_stack.attach_calls) == 1

    def test_a_running_database_means_no_question(
        self, fakes: _Collaborators, terminal: Callable[..., _Terminal]
    ) -> None:
        """Validates optimizer_cli.main: with the `db` service running the person is
        not asked, even on a terminal, and the stack starts as before."""
        person = terminal("n")

        assert optimizer_cli.main([]) == 0

        assert person.shown == ""
        assert fakes.start_calls == [False]

    def test_an_unanswered_docker_query_counts_as_stopped_and_asks(
        self,
        stopped_stack: _Collaborators,
        terminal: Callable[..., _Terminal],
    ) -> None:
        """Validates optimizer_cli.main: when Docker cannot say what runs, the stack is
        taken to be stopped, so the person is asked and a yes starts it."""
        stopped_stack.running_failure = docker_bootstrap.DockerError("no daemon")
        person = terminal("y")

        assert optimizer_cli.main([]) == 0

        assert _START_QUESTION in person.shown
        assert stopped_stack.start_calls == [False]

    def test_the_question_is_asked_once_per_session(
        self,
        stopped_stack: _Collaborators,
        terminal: Callable[..., _Terminal],
    ) -> None:
        """Validates optimizer_cli.main: a stack that is down again after a cockpit
        action (a migrate stops the daemons) is started without a second question."""
        person = terminal("y", "")
        stopped_stack.on_action = lambda _argv: stopped_stack.running.clear()
        stopped_stack.on_restart = lambda: stopped_stack.running.update(_ALL_SERVICES)
        stopped_stack.script_cockpit(
            (75, _request(action="stack.migrate", view="stack")), (0, None)
        )

        assert optimizer_cli.main([]) == 0

        assert stopped_stack.start_calls == [False, False]
        assert person.shown.count(_START_QUESTION) == 1


@pytest.mark.criterion("REQ-ING-043")
class TestHandoffLoop:
    """The cockpit asks for a stack command; ``optimizer`` runs it and reopens it."""

    @pytest.mark.parametrize("status", [0, 3, 74, 76, 130])
    def test_a_normal_exit_ends_the_command_and_runs_nothing(
        self, fakes: _Collaborators, status: int
    ) -> None:
        """Validates optimizer_cli.main: every cockpit status but 75 is returned as it
        is, and a valid-looking request file the cockpit left behind is removed and
        never run."""
        fakes.script_cockpit((status, _request(action="stack.stop")))

        assert optimizer_cli.main([]) == status

        assert fakes.actions == []
        assert len(fakes.attach_calls) == 1
        assert not os.path.lexists(fakes.exports / handoff.REQUEST_FILENAME)

    def test_every_attach_carries_a_fresh_nonce(self, fakes: _Collaborators) -> None:
        """Validates optimizer_cli.main: each cockpit launch is given its own nonce, so
        a request can only be valid for the launch that wrote it."""
        fakes.script_cockpit((75, _request()), (75, _request()), (0, None))

        assert optimizer_cli.main([]) == 0

        nonces = fakes.attach_nonces()
        assert len(nonces) == 3
        assert len(set(nonces)) == 3

    @pytest.mark.parametrize(
        "portfolio", [_CANONICAL_ID, None], ids=["focused", "wide"]
    )
    def test_status_75_runs_the_action_then_reopens_on_the_same_view_and_portfolio(
        self, fakes: _Collaborators, portfolio: str | None
    ) -> None:
        """Validates optimizer_cli.main: a valid request runs its fixed `portopt`
        arguments, then the cockpit reopens on the request's view and portfolio, not on
        the ones the command line named."""
        fakes.script_cockpit(
            (
                75,
                _request(action="stack.status", view="stack", portfolio=portfolio),
            ),
            (0, None),
        )

        assert optimizer_cli.main([_COMPACT_ID]) == 0

        forwarded = () if portfolio is None else (portfolio,)
        assert fakes.actions == [("status",)]
        assert fakes.attach_shapes() == [
            ((*_ATTACH_ARGS, _COMPACT_ID), fakes.repo),
            ((*_ATTACH_ARGS, *forwarded, "--view", "stack"), fakes.repo),
        ]
        assert [event for event in fakes.events if event != "running"] == [
            "locate",
            "start",
            "attach",
            "action",
            "attach",
        ]

    @pytest.mark.parametrize(
        "portfolio", [_CANONICAL_ID, None], ids=["focused", "wide"]
    )
    def test_a_migrate_that_stopped_the_engine_starts_the_stack_then_reopens(
        self, fakes: _Collaborators, portfolio: str | None
    ) -> None:
        """Validates optimizer_cli.main: `portopt migrate` leaves the daemons stopped,
        so after one that succeeded the start path runs, as at launch, and the cockpit
        reopens on the request's view and portfolio."""
        fakes.on_action = lambda _argv: fakes.running.discard("fund")
        fakes.on_restart = lambda: fakes.running.add("fund")
        fakes.script_cockpit(
            (
                75,
                _request(action="stack.migrate", view="stack", portfolio=portfolio),
            ),
            (0, None),
        )

        assert optimizer_cli.main([]) == 0

        forwarded = () if portfolio is None else (portfolio,)
        assert fakes.actions == [("migrate",)]
        assert fakes.start_calls == [False, False]
        assert [event for event in fakes.events if event != "running"] == [
            "locate",
            "start",
            "attach",
            "action",
            "start",
            "attach",
        ]
        assert fakes.attach_shapes()[1] == (
            (*_ATTACH_ARGS, *forwarded, "--view", "stack"),
            fakes.repo,
        )

    def test_a_migrate_that_found_nothing_to_do_does_not_start_the_stack_again(
        self, fakes: _Collaborators
    ) -> None:
        """Validates optimizer_cli.main: a migrate that succeeded and left the fund
        engine running asks nothing more of the person, so the stack is not started
        again (its passphrase prompt) and the cockpit reopens."""
        fakes.script_cockpit((75, _request(action="stack.migrate")), (0, None))

        assert optimizer_cli.main([]) == 0

        assert fakes.actions == [("migrate",)]
        assert fakes.start_calls == [False]
        assert len(fakes.attach_calls) == 2

    def test_a_failed_migrate_does_not_start_the_stack(
        self, fakes: _Collaborators, capsys: pytest.CaptureFixture[str]
    ) -> None:
        """Validates optimizer_cli.main: when the migrate failed the database may be
        half-way, so the stack is not started on it; the person is told the engine is
        not running, not that a backend is missing, and the command exits 1."""
        fakes.action_statuses = [1]
        fakes.on_action = lambda _argv: fakes.running.discard("fund")
        fakes.script_cockpit((75, _request(action="stack.migrate")), (0, None))

        assert optimizer_cli.main([]) == 1

        assert fakes.start_calls == [False]
        assert capsys.readouterr().err.splitlines() == _NOT_RUNNING_LINES
        assert len(fakes.attach_calls) == 1

    def test_a_start_that_fails_after_a_migrate_ends_the_session_with_its_status(
        self, fakes: _Collaborators
    ) -> None:
        """Validates optimizer_cli.main: when the start that follows a migrate fails
        (it has printed why) its status is returned and the cockpit is not reopened."""
        fakes.on_action = lambda _argv: fakes.running.discard("fund")
        fakes.restart_error = typer.Exit(3)
        fakes.script_cockpit((75, _request(action="stack.migrate")), (0, None))

        assert optimizer_cli.main([]) == 3

        assert fakes.start_calls == [False, False]
        assert len(fakes.attach_calls) == 1

    def test_a_start_that_leaves_the_engine_off_after_a_migrate_explains_why(
        self, fakes: _Collaborators, capsys: pytest.CaptureFixture[str]
    ) -> None:
        """Validates optimizer_cli.main: a start that succeeds but leaves the fund
        engine off (no LLM backend) prints the fund-off lines and exits 1."""
        fakes.on_action = lambda _argv: fakes.running.discard("fund")
        fakes.script_cockpit((75, _request(action="stack.migrate")), (0, None))

        assert optimizer_cli.main([]) == 1

        assert fakes.start_calls == [False, False]
        assert capsys.readouterr().err.splitlines() == _FUND_OFF_LINES
        assert len(fakes.attach_calls) == 1

    @pytest.mark.parametrize(
        ("action", "argv"),
        [("stack.stop", ("stop",)), ("stack.stop_all", ("stop", "--all"))],
    )
    def test_stop_is_not_followed_by_a_reopen(
        self,
        fakes: _Collaborators,
        capsys: pytest.CaptureFixture[str],
        action: str,
        argv: tuple[str, ...],
    ) -> None:
        """Validates optimizer_cli.main: after a stop that succeeded the command says
        the fund engine is stopped and how to start it again, returns 0 and opens no
        second cockpit."""
        fakes.script_cockpit((75, _request(action=action)))

        assert optimizer_cli.main([]) == 0

        assert fakes.actions == [argv]
        assert capsys.readouterr().err.splitlines() == _STOPPED_LINES
        assert len(fakes.attach_calls) == 1
        assert fakes.events[-1] == "action"

    @pytest.mark.parametrize(
        ("action", "argv", "forced"),
        [
            ("stack.stop", ("stop",), ("stop", "--force")),
            ("stack.stop_all", ("stop", "--all"), ("stop", "--all", "--force")),
        ],
    )
    @pytest.mark.parametrize("answer", ["y", "Y", "yes"])
    def test_a_refused_stop_is_offered_again_with_force_when_the_person_agrees(
        self,
        fakes: _Collaborators,
        terminal: Callable[..., _Terminal],
        capsys: pytest.CaptureFixture[str],
        action: str,
        argv: tuple[str, ...],
        forced: tuple[str, ...],
        answer: str,
    ) -> None:
        """Validates optimizer_cli.main: a stop refused while fund commands run asks on
        the terminal, and a yes runs the same stop with `--force` and ends the session
        as a stop does."""
        person = terminal(answer)
        fakes.drivers = ["fund run 1234"]
        fakes.action_statuses = [1, 0]
        fakes.script_cockpit((75, _request(action=action)))

        assert optimizer_cli.main([]) == 0

        assert fakes.actions == [argv, forced]
        assert "[y/N]" in person.shown
        assert capsys.readouterr().err.splitlines() == _STOPPED_LINES
        assert len(fakes.attach_calls) == 1

    def test_the_forced_stop_is_the_table_entry_not_a_flag_the_supervisor_adds(
        self,
        fakes: _Collaborators,
        terminal: Callable[..., _Terminal],
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Validates optimizer_cli.main: the argv run again after the person agrees is
        the entry of `handoff.FORCED_HOST_ACTIONS` as it stands, so the supervisor
        appends nothing to an argv it runs."""
        monkeypatch.setattr(
            handoff,
            "FORCED_HOST_ACTIONS",
            MappingProxyType({"stack.stop": ("stop", "--from-the-table")}),
        )
        terminal("y")
        fakes.drivers = ["fund run 1234"]
        fakes.action_statuses = [1, 0]
        fakes.script_cockpit((75, _request(action="stack.stop")))

        assert optimizer_cli.main([]) == 0

        assert fakes.actions == [("stop",), ("stop", "--from-the-table")]

    def test_each_action_run_is_logged_with_its_key_and_status_only(
        self, fakes: _Collaborators, caplog: pytest.LogCaptureFixture
    ) -> None:
        """Validates optimizer_cli.main: a command run for the cockpit leaves one debug
        record with the fixed action key and the exit status, and nothing taken from
        the request, such as the portfolio. It is not an info record, which a session
        that configured logging would print above the Enter prompt."""
        caplog.set_level(logging.DEBUG, logger="app.optimizer_cli")
        fakes.action_statuses = [1]
        fakes.script_cockpit(
            (
                75,
                _request(action="stack.migrate", view="stack", portfolio=_CANONICAL_ID),
            ),
            (0, None),
        )

        assert optimizer_cli.main([]) == 0

        assert [
            (record.levelname, record.getMessage())
            for record in caplog.records
            if record.name == "app.optimizer_cli"
        ] == [("DEBUG", "host action stack.migrate exited with status 1")]

    def test_a_forced_stop_leaves_a_warning_in_the_log(
        self,
        fakes: _Collaborators,
        terminal: Callable[..., _Terminal],
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        """Validates optimizer_cli.main: a stop run again with `--force`, which kills
        what was still running, leaves a warning with the action key and the status
        next to the record of the refused stop."""
        caplog.set_level(logging.DEBUG, logger="app.optimizer_cli")
        terminal("y")
        fakes.drivers = ["fund run 1234"]
        fakes.action_statuses = [1, 0]
        fakes.script_cockpit((75, _request(action="stack.stop")))

        assert optimizer_cli.main([]) == 0

        assert [
            (record.levelname, record.getMessage())
            for record in caplog.records
            if record.name == "app.optimizer_cli"
        ] == [
            ("DEBUG", "host action stack.stop exited with status 1"),
            (
                "WARNING",
                "host action stack.stop run again with --force exited with status 0",
            ),
        ]

    @pytest.mark.parametrize(
        ("answers", "tty", "drivers", "offered"),
        [
            (("n", ""), True, ["fund run 1234"], True),
            (("", ""), True, ["fund run 1234"], True),
            ((), True, ["fund run 1234"], True),
            (("y",), False, ["fund run 1234"], False),
            (("y",), True, [], False),
        ],
        ids=["no", "enter-is-no", "end-of-input", "no-terminal", "no-fund-process"],
    )
    def test_a_refused_stop_is_left_alone_unless_the_person_agrees_on_a_terminal(
        self,
        fakes: _Collaborators,
        terminal: Callable[..., _Terminal],
        answers: tuple[str, ...],
        tty: bool,
        drivers: list[str],
        offered: bool,
    ) -> None:
        """Validates optimizer_cli.main: a stop that is refused is offered again with
        `--force` only on a terminal and only while a fund process runs; any other
        answer, end of input, a pipe or a refusal for another reason stops nothing and
        reopens the cockpit."""
        person = terminal(*answers, tty=tty)
        fakes.drivers = drivers
        fakes.action_statuses = [1]
        fakes.script_cockpit((75, _request(action="stack.stop")), (0, None))

        assert optimizer_cli.main([]) == 0

        assert fakes.actions == [("stop",)]
        assert ("[y/N]" in person.shown) is offered
        assert len(fakes.attach_calls) == 2

    @pytest.mark.parametrize(
        ("action", "argv"),
        [
            ("stack.start", ("start",)),
            ("stack.migrate", ("migrate",)),
            ("stack.status", ("status",)),
        ],
    )
    def test_a_failed_action_reopens_while_the_engine_runs(
        self,
        fakes: _Collaborators,
        terminal: Callable[..., _Terminal],
        action: str,
        argv: tuple[str, ...],
    ) -> None:
        """Validates optimizer_cli.main: a command that failed leaves the fund engine
        running, so the cockpit reopens once the person has read the output, and only a
        refused stop is ever offered again with `--force`."""
        person = terminal("y")
        fakes.drivers = ["fund run 1234"]
        fakes.action_statuses = [1]
        fakes.script_cockpit((75, _request(action=action)), (0, None))

        assert optimizer_cli.main([]) == 0

        assert fakes.actions == [argv]
        assert "[y/N]" not in person.shown
        assert len(fakes.attach_calls) == 2

    @pytest.mark.parametrize(
        ("action", "status", "lines"),
        [
            ("stack.start", 0, _FUND_OFF_LINES),
            ("stack.start", 1, _NOT_RUNNING_LINES),
            ("stack.migrate", 1, _NOT_RUNNING_LINES),
            ("stack.setup", 1, _NOT_RUNNING_LINES),
            ("stack.status", 0, _NOT_RUNNING_LINES),
            ("stack.stop", 1, _NOT_RUNNING_LINES),
        ],
        ids=[
            "start",
            "failed-start",
            "failed-migrate",
            "failed-setup",
            "status",
            "failed-stop",
        ],
    )
    def test_no_engine_after_an_action_prints_the_lines_for_its_cause_and_exits_1(
        self,
        fakes: _Collaborators,
        terminal: Callable[..., _Terminal],
        capsys: pytest.CaptureFixture[str],
        action: str,
        status: int,
        lines: list[str],
    ) -> None:
        """Validates optimizer_cli.main: with no fund engine after the command, a start
        that succeeded points at the LLM backend; a command that failed (start, migrate,
        setup, stop) or that does not start anything (status) says only that the engine
        is not running; either way the command exits 1 with no prompt, no second start
        and no cockpit to reopen."""
        person = terminal("")
        fakes.action_statuses = [status]
        fakes.on_action = lambda _argv: fakes.running.discard("fund")
        fakes.script_cockpit((75, _request(action=action)))

        assert optimizer_cli.main([]) == 1

        assert capsys.readouterr().err.splitlines() == lines
        assert person.shown == ""
        assert fakes.start_calls == [False]
        assert len(fakes.attach_calls) == 1

    @pytest.mark.parametrize(
        "portfolio", [_CANONICAL_ID, None], ids=["focused", "wide"]
    )
    def test_a_setup_that_succeeded_starts_the_stack_then_reopens(
        self, fakes: _Collaborators, portfolio: str | None
    ) -> None:
        """Validates optimizer_cli.main: `portopt setup --reconfigure` restarts nothing,
        so after one that succeeded the start path runs even though the engine still
        runs, and only then does the cockpit reopen on the request's view and
        portfolio."""
        fakes.script_cockpit(
            (
                75,
                _request(action="stack.setup", view="stack", portfolio=portfolio),
            ),
            (0, None),
        )

        assert optimizer_cli.main([]) == 0

        forwarded = () if portfolio is None else (portfolio,)
        assert fakes.actions == [("setup", "--reconfigure")]
        assert fakes.start_calls == [False, False]
        assert [event for event in fakes.events if event != "running"] == [
            "locate",
            "start",
            "attach",
            "action",
            "start",
            "attach",
        ]
        assert fakes.attach_shapes()[1] == (
            (*_ATTACH_ARGS, *forwarded, "--view", "stack"),
            fakes.repo,
        )

    def test_a_setup_that_leaves_no_llm_backend_prints_the_fund_off_lines(
        self, fakes: _Collaborators, capsys: pytest.CaptureFixture[str]
    ) -> None:
        """Validates optimizer_cli.main: a setup that succeeded whose start leaves the
        fund engine off (no LLM backend is configured) prints the fund-off lines, exits
        1 and does not reopen the cockpit on the old configuration."""
        fakes.on_restart = lambda: fakes.running.discard("fund")
        fakes.script_cockpit((75, _request(action="stack.setup")), (0, None))

        assert optimizer_cli.main([]) == 1

        assert fakes.start_calls == [False, False]
        assert capsys.readouterr().err.splitlines() == _FUND_OFF_LINES
        assert len(fakes.attach_calls) == 1

    def test_a_setup_the_person_aborted_does_not_start_the_stack(
        self, fakes: _Collaborators
    ) -> None:
        """Validates optimizer_cli.main: a setup that exited non-zero (the person
        aborted it) starts nothing, and the cockpit reopens because the engine runs."""
        fakes.action_statuses = [1]
        fakes.script_cockpit((75, _request(action="stack.setup")), (0, None))

        assert optimizer_cli.main([]) == 0

        assert fakes.actions == [("setup", "--reconfigure")]
        assert fakes.start_calls == [False]
        assert len(fakes.attach_calls) == 2

    def test_a_start_that_fails_after_a_setup_ends_the_session_with_its_status(
        self, fakes: _Collaborators
    ) -> None:
        """Validates optimizer_cli.main: when the start that follows a setup fails (it
        has printed why) its status is returned and the cockpit is not reopened."""
        fakes.restart_error = typer.Exit(3)
        fakes.script_cockpit((75, _request(action="stack.setup")), (0, None))

        assert optimizer_cli.main([]) == 3

        assert fakes.start_calls == [False, False]
        assert len(fakes.attach_calls) == 1

    @pytest.mark.parametrize(
        ("answers", "tty", "prompted", "stderr"),
        [
            (("",), True, True, []),
            ((), True, True, [_NO_INPUT_LINE]),
            (("",), False, False, []),
        ],
        ids=["enter", "end-of-input", "no-terminal"],
    )
    def test_the_enter_prompt_only_shows_on_a_terminal_and_eof_carries_on(
        self,
        fakes: _Collaborators,
        terminal: Callable[..., _Terminal],
        capsys: pytest.CaptureFixture[str],
        answers: tuple[str, ...],
        tty: bool,
        prompted: bool,
        stderr: list[str],
    ) -> None:
        """Validates optimizer_cli.main: before the cockpit reopens the person is asked
        to press Enter, on a terminal only, so the output of the command stays
        readable; end of input is reported and the cockpit still reopens."""
        person = terminal(*answers, tty=tty)
        fakes.script_cockpit((75, _request(action="stack.status")), (0, None))

        assert optimizer_cli.main([]) == 0

        assert ("Press Enter" in person.shown) is prompted
        assert capsys.readouterr().err.splitlines() == stderr
        assert len(fakes.attach_calls) == 2

    def test_ctrl_c_during_the_action_returns_130(
        self, fakes: _Collaborators, capsys: pytest.CaptureFixture[str]
    ) -> None:
        """Validates optimizer_cli.main: when the command is interrupted the session
        ends with 130 and one plain line, with no further engine check and no cockpit
        to reopen."""
        fakes.action_statuses = [130]
        fakes.script_cockpit((75, _request(action="stack.migrate")), (0, None))

        assert optimizer_cli.main([]) == 130

        assert capsys.readouterr().err == f"{_INTERRUPTED_LINE}\n"
        assert len(fakes.attach_calls) == 1
        # One check before the start and one before the attach; none after the action.
        assert fakes.running_calls == [fakes.repo, fakes.repo]


@pytest.mark.criterion("REQ-ING-041")
class TestRefusedRequests:
    """A request that is not valid for this launch runs nothing."""

    @pytest.mark.parametrize(
        "writer",
        [
            _symlink_to_a_host_file,
            _request(nonce="0" * 32),
            _request(action="stack.start; rm -rf ~"),
            _oversized,
            None,
        ],
        ids=["symlink", "wrong-nonce", "unknown-action", "oversized", "missing"],
    )
    def test_hostile_requests_run_nothing(
        self,
        fakes: _Collaborators,
        capsys: pytest.CaptureFixture[str],
        writer: _RequestWriter | None,
    ) -> None:
        """Validates optimizer_cli.main: a cockpit that exits 75 with a symlink, a
        nonce that is not the launch's, an action outside the fixed table, a file over
        the size cap or no file at all runs nothing, prints one plain line, exits 1,
        leaves no file behind and does not reopen the cockpit."""
        fakes.script_cockpit((75, writer), (0, None))

        assert optimizer_cli.main([]) == 1

        assert fakes.actions == []
        assert capsys.readouterr().err.splitlines() == [_NOT_VALID_LINE]
        assert len(fakes.attach_calls) == 1
        assert not os.path.lexists(fakes.exports / handoff.REQUEST_FILENAME)

    def test_a_request_left_by_an_earlier_session_is_removed_before_the_next_attach(
        self, fakes: _Collaborators, capsys: pytest.CaptureFixture[str]
    ) -> None:
        """Validates optimizer_cli.main: a request file a crashed session left is
        removed before the cockpit opens, so a cockpit that exits 75 without writing
        one cannot make the host run the old request."""
        _request(action="stack.stop_all")(fakes.exports, "f" * 32)
        fakes.script_cockpit((75, None))

        assert optimizer_cli.main([]) == 1

        assert fakes.request_present_at_attach == [False]
        assert fakes.actions == []
        assert capsys.readouterr().err.splitlines() == [_NOT_VALID_LINE]

    def test_a_request_file_that_cannot_be_removed_is_reported_and_runs_nothing(
        self, fakes: _Collaborators, capsys: pytest.CaptureFixture[str]
    ) -> None:
        """Validates optimizer_cli.main: when something that cannot be unlinked sits
        under the request name (a directory) the person is told before the cockpit
        opens, and a cockpit that then exits 75 is refused."""
        (fakes.exports / handoff.REQUEST_FILENAME).mkdir()
        fakes.script_cockpit((75, None))

        assert optimizer_cli.main([]) == 1

        assert fakes.actions == []
        assert capsys.readouterr().err.splitlines() == [
            _NOT_REMOVABLE_LINE,
            _NOT_VALID_LINE,
        ]


@pytest.mark.criterion("REQ-ING-035")
def test_importing_the_command_does_not_import_the_stack_cli() -> None:
    """Validates optimizer_cli's import of app.cli: it happens inside `main` only,
    because app.cli loads `.env` at import and `portopt start` must configure
    lifecycle logging before Alembic is imported."""
    probe = (
        "import sys, app.optimizer_cli; "
        "sys.exit(0 if 'app.cli' not in sys.modules else 1)"
    )

    result = subprocess.run(  # noqa: S603 - fixed argv, no shell
        [sys.executable, "-I", "-c", probe],
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )

    assert result.returncode == 0, result.stderr
