"""The ``optimizer`` command: start the stack, then open the in-container cockpit."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest
import typer

from app import cli, optimizer_cli
from app.setup import docker_bootstrap, path_install

_CANONICAL_ID = "12345678-1234-1234-1234-123456789012"
_COMPACT_ID = "12345678123412341234123456789012"
_ATTACH_ARGS = ("--profile", "fund", "exec", "fund", "fund-tui")
_USAGE_LINES = [
    "Run `optimizer` for the fund-wide cockpit, or `optimizer <portfolio-uuid>` "
    "to focus one portfolio.",
    "The stack commands (setup, start, stop, status, migrate) are `portopt <command>`.",
]


class _Collaborators:
    """Stand-ins for everything ``main`` reaches outside its own module."""

    def __init__(self, repo: Path) -> None:
        self.repo = repo
        self.located: Path | None = repo
        self.start_error: BaseException | None = None
        self.running: set[str] = {"db", "scheduler", "fund"}
        self.attach_status = 0
        self.attach_error: BaseException | None = None
        self.events: list[str] = []
        self.start_calls: list[bool] = []
        self.repo_env_during_start: str | None = None
        self.cwd_during_start: Path | None = None
        self.running_calls: list[Path | None] = []
        self.attach_calls: list[tuple[tuple[str, ...], Path | None]] = []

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

    def running_services(self, *, repo: Path | None = None) -> set[str]:
        """Return the services the test declared running."""
        self.events.append("running")
        self.running_calls.append(repo)
        return self.running

    def run_interactive(self, *args: str, repo: Path | None = None) -> int:
        """Record the compose argv, then return the cockpit status or fail."""
        self.events.append("attach")
        self.attach_calls.append((args, repo))
        if self.attach_error is not None:
            raise self.attach_error
        return self.attach_status


@pytest.fixture
def fakes(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> _Collaborators:
    """Replace the stack start, the compose calls and the checkout lookup.

    The command is started from a directory that is not the checkout, as when a
    person types it anywhere on the machine.
    """
    # `main` writes the pinned checkout into os.environ and changes the working
    # directory; going through monkeypatch first guarantees both are restored.
    monkeypatch.setenv("OPTIMIZER_REPO", "set-by-the-test")
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    monkeypatch.chdir(elsewhere)
    fake = _Collaborators(tmp_path)
    monkeypatch.setattr(cli, "start", fake.start)
    monkeypatch.setattr(path_install, "locate_repo", fake.locate_repo)
    monkeypatch.setattr(docker_bootstrap, "running_services", fake.running_services)
    monkeypatch.setattr(docker_bootstrap, "run_interactive", fake.run_interactive)
    return fake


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
        assert fakes.attach_calls == [(_ATTACH_ARGS, fakes.repo)]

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

        ((args, repo),) = fakes.attach_calls
        assert args == (*_ATTACH_ARGS, portfolio_id)
        assert repo == fakes.repo

    def test_the_stack_starts_before_the_attach(self, fakes: _Collaborators) -> None:
        """Validates optimizer_cli.main: locate the checkout, start the stack, check
        the fund engine, then attach, in that order."""
        optimizer_cli.main([])

        assert fakes.events == ["locate", "start", "running", "attach"]
        assert fakes.running_calls == [fakes.repo]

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
        assert fakes.running_calls == [absolute]
        assert fakes.attach_calls == [(_ATTACH_ARGS, absolute)]

    def test_a_start_that_exits_with_zero_still_opens_the_cockpit(
        self, fakes: _Collaborators
    ) -> None:
        """Validates optimizer_cli._start_stack: a `typer.Exit(0)` from `portopt start`
        is a start that ended early, not a failure, so the cockpit is still attached."""
        fakes.start_error = typer.Exit(0)

        assert optimizer_cli.main([]) == 0

        assert fakes.events == ["locate", "start", "running", "attach"]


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

        assert fakes.events == ["locate", "start"]

    def test_an_interrupted_start_is_a_plain_message(
        self, fakes: _Collaborators, capsys: pytest.CaptureFixture[str]
    ) -> None:
        """Validates optimizer_cli.main: Ctrl-C during the build or the wait for the
        services returns 130 with one plain line, attaches nothing and shows no
        traceback."""
        fakes.start_error = KeyboardInterrupt()

        assert optimizer_cli.main([]) == 130

        assert capsys.readouterr().err == "optimizer: interrupted\n"
        assert fakes.events == ["locate", "start"]

    def test_a_stopped_fund_engine_gets_an_explanation(
        self, fakes: _Collaborators, capsys: pytest.CaptureFixture[str]
    ) -> None:
        """Validates optimizer_cli.main: with the fund service not running the command
        explains how to configure an LLM backend and does not try to attach."""
        fakes.running = {"db", "scheduler"}

        assert optimizer_cli.main([]) == 1

        assert capsys.readouterr().err.splitlines() == [
            "optimizer: the fund engine is not running, so there is no cockpit to "
            "attach to.",
            "Configure an LLM backend with `portopt setup --reconfigure`, then run "
            "optimizer again.",
        ]
        assert fakes.attach_calls == []

    def test_a_docker_failure_is_a_plain_message(
        self, fakes: _Collaborators, capsys: pytest.CaptureFixture[str]
    ) -> None:
        """Validates optimizer_cli.main: a Docker error while attaching prints its
        message and returns 1 instead of a traceback."""
        fakes.attach_error = docker_bootstrap.DockerError("compose is unavailable")

        assert optimizer_cli.main([]) == 1

        assert capsys.readouterr().err == "optimizer: compose is unavailable\n"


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
