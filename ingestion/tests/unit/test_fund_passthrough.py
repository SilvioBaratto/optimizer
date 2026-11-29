"""``portopt fund``: run a fund command inside the fund container."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import typer.main
from typer.testing import CliRunner

from app import cli, fund_passthrough
from app.setup import docker_bootstrap, path_install

_PORTFOLIO_ID = "11111111-1111-1111-1111-111111111111"
_EXEC_PREFIX = ("--profile", "fund", "exec")
_TARGET = ("fund", "fund")

runner = CliRunner()


class _Collaborators:
    """Stand-ins for everything ``run_fund`` reaches outside its own module."""

    def __init__(self, repo: Path) -> None:
        self.repo = repo
        self.located: Path | None = repo
        self.running: set[str] = {"db", "scheduler", "fund"}
        self.status = 0
        self.running_error: BaseException | None = None
        self.events: list[str] = []
        self.running_calls: list[Path | None] = []
        self.exec_calls: list[tuple[tuple[str, ...], Path | None, bool]] = []

    def locate_repo(self) -> Path | None:
        """Return the checkout the test chose, or ``None`` for "not found"."""
        self.events.append("locate")
        return self.located

    def running_services(self, *, repo: Path | None = None) -> set[str]:
        """Return the services the test declared running, or fail on cue."""
        self.events.append("running")
        self.running_calls.append(repo)
        if self.running_error is not None:
            raise self.running_error
        return self.running

    def run_interactive(
        self, *args: str, repo: Path | None = None, winpty: bool = True
    ) -> int:
        """Record the compose argv, then return the status the test chose."""
        self.events.append("exec")
        self.exec_calls.append((args, repo, winpty))
        return self.status


@pytest.fixture
def fakes(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> _Collaborators:
    """Replace the checkout lookup and the two compose calls."""
    fake = _Collaborators(tmp_path)
    monkeypatch.setattr(path_install, "locate_repo", fake.locate_repo)
    monkeypatch.setattr(docker_bootstrap, "running_services", fake.running_services)
    monkeypatch.setattr(docker_bootstrap, "run_interactive", fake.run_interactive)
    return fake


def _run(args: list[str], *, stdin: bool = True, stdout: bool = True) -> int:
    return fund_passthrough.run_fund(args, stdin_is_tty=stdin, stdout_is_tty=stdout)


@pytest.mark.criterion("REQ-ING-036")
class TestForwardingTheCommand:
    """``run_fund`` execs ``fund <args>`` in the running fund container."""

    @pytest.mark.parametrize(
        "args",
        [
            ["approve", _PORTFOLIO_ID, "--candidate", "hrp"],
            ["mandate", "set", "--eligible", "IWDA.AS", "--note", "two words"],
            ["--help"],
            ["mandate", "set", "--note", "--", "-x", "$(id)", ""],
            [],
        ],
        ids=["approve", "quoted-value", "help", "separator-and-shell-text", "none"],
    )
    def test_arguments_arrive_untouched(
        self, fakes: _Collaborators, args: list[str]
    ) -> None:
        """Validates fund_passthrough.run_fund: the arguments follow `fund fund` in
        the compose argv equal and in order, whatever they look like."""
        assert _run(args) == 0

        assert fakes.exec_calls == [
            ((*_EXEC_PREFIX, *_TARGET, *args), fakes.repo, True)
        ]

    @pytest.mark.parametrize(
        ("stdin", "stdout", "flags"),
        [
            (True, True, ()),
            (False, True, ("-T",)),
            (True, False, ("-T",)),
            (False, False, ("-T",)),
        ],
        ids=["terminal", "piped-in", "piped-out", "both-piped"],
    )
    def test_a_terminal_is_allocated_only_when_both_ends_are_terminals(
        self,
        fakes: _Collaborators,
        stdin: bool,
        stdout: bool,
        flags: tuple[str, ...],
    ) -> None:
        """Validates fund_passthrough.run_fund: `-T` goes right after `exec` unless
        both stdin and stdout are terminals, so a CSV on stdout carries no carriage
        returns."""
        assert _run(["status"], stdin=stdin, stdout=stdout) == 0

        ((argv, _, _),) = fakes.exec_calls
        assert argv == (*_EXEC_PREFIX, *flags, *_TARGET, "status")

    @pytest.mark.parametrize(
        ("stdin", "stdout", "winpty"),
        [(True, True, True), (False, True, False), (True, False, False)],
        ids=["terminal", "piped-in", "piped-out"],
    )
    def test_winpty_is_used_only_with_a_terminal(
        self, fakes: _Collaborators, stdin: bool, stdout: bool, winpty: bool
    ) -> None:
        """Validates fund_passthrough.run_fund: a piped command is not wrapped in
        winpty, which needs a real console, while a terminal session may be."""
        _run(["status"], stdin=stdin, stdout=stdout)

        ((_, _, used),) = fakes.exec_calls
        assert used is winpty

    @pytest.mark.parametrize("status", [0, 1, 2, 130])
    def test_the_exit_status_is_the_commands(
        self, fakes: _Collaborators, status: int
    ) -> None:
        """Validates fund_passthrough.run_fund: the status of the command in the
        container comes back unchanged."""
        fakes.status = status

        assert _run(["status"]) == status

    def test_the_container_is_checked_before_anything_is_run(
        self, fakes: _Collaborators
    ) -> None:
        """Validates fund_passthrough.run_fund: the checkout is located, then the
        running services are read on it, then the command runs."""
        _run(["status"])

        assert fakes.events == ["locate", "running", "exec"]
        assert fakes.running_calls == [fakes.repo]


@pytest.mark.criterion("REQ-ING-036")
class TestRefusals:
    """``portopt fund`` explains instead of failing deep inside Docker."""

    def test_a_stopped_engine_is_explained(
        self, fakes: _Collaborators, capsys: pytest.CaptureFixture[str]
    ) -> None:
        """Validates fund_passthrough.run_fund: with the fund service not running it
        says so, names `portopt start`, returns 1 and executes nothing."""
        fakes.running = {"db", "scheduler"}

        assert _run(["status"]) == 1

        err = capsys.readouterr().err
        assert err.splitlines()[0] == "portopt fund: the fund engine is not running."
        assert "`portopt start`" in err
        assert fakes.exec_calls == []

    def test_no_checkout_is_explained(
        self, fakes: _Collaborators, capsys: pytest.CaptureFixture[str]
    ) -> None:
        """Validates fund_passthrough.run_fund: with no checkout to be found it says
        so, returns 1 and asks Docker nothing."""
        fakes.located = None

        assert _run(["status"]) == 1

        assert (
            capsys.readouterr().err
            == "portopt fund: cannot locate the repo (set OPTIMIZER_REPO)\n"
        )
        assert fakes.events == ["locate"]

    def test_a_missing_docker_cli_is_a_plain_message(
        self, fakes: _Collaborators, capsys: pytest.CaptureFixture[str]
    ) -> None:
        """Validates fund_passthrough.run_fund: an OS error while asking Docker for
        the running services prints one line and returns 1, with no traceback."""
        fakes.running_error = FileNotFoundError(2, "No such file or directory")

        assert _run(["status"]) == 1

        err = capsys.readouterr().err
        assert err.startswith("portopt fund: cannot run docker: ")
        assert err.count("\n") == 1
        assert fakes.exec_calls == []

    def test_an_interrupt_while_checking_is_a_plain_message(
        self, fakes: _Collaborators, capsys: pytest.CaptureFixture[str]
    ) -> None:
        """Validates fund_passthrough.run_fund: Ctrl-C while the services are read
        returns 130 with one line, not a traceback."""
        fakes.running_error = KeyboardInterrupt()

        assert _run(["status"]) == 130

        assert capsys.readouterr().err == "portopt fund: interrupted\n"
        assert fakes.exec_calls == []


class _Stream:
    """A stream that only knows whether it is a terminal."""

    def __init__(self, tty: bool) -> None:
        self._tty = tty

    def isatty(self) -> bool:
        """Return what the test declared."""
        return self._tty


@pytest.mark.criterion("REQ-ING-036")
class TestTheCommand:
    """The Typer command hands everything after ``fund`` to ``run_fund``."""

    @pytest.mark.parametrize(
        "args",
        [
            ["--help"],
            ["run", "--asof", "2026-01-02"],
            ["mandate", "set", "--note", "--", "-x"],
            ["-abc", "-T", "status"],
            ["approve", _PORTFOLIO_ID, "--candidate=hrp"],
            [],
        ],
        ids=["help", "unknown-option", "separator", "short-cluster", "equals", "none"],
    )
    def test_the_arguments_after_fund_are_forwarded_untouched(
        self, args: list[str]
    ) -> None:
        """Validates cli.fund: `--help`, unknown options and a lone `--` after `fund`
        reach `run_fund` as given instead of being read by portopt's own parser."""
        with patch("app.fund_passthrough.run_fund", return_value=0) as run_fund:
            result = runner.invoke(cli.app, ["fund", *args])

        assert result.exit_code == 0, result.output
        assert run_fund.call_args.args == (args,)

    def test_the_exit_status_of_the_container_is_the_exit_status_of_portopt(
        self,
    ) -> None:
        """Validates cli.fund: the status `run_fund` returns is the process exit
        status."""
        with patch("app.fund_passthrough.run_fund", return_value=7):
            result = runner.invoke(cli.app, ["fund", "status"])

        assert result.exit_code == 7

    @pytest.mark.parametrize(
        ("stdin", "stdout"), [(True, False), (False, True)], ids=["in", "out"]
    )
    def test_the_two_ends_are_not_swapped(
        self, monkeypatch: pytest.MonkeyPatch, stdin: bool, stdout: bool
    ) -> None:
        """Validates cli.fund: stdin's terminal state reaches `stdin_is_tty` and
        stdout's reaches `stdout_is_tty`."""
        monkeypatch.setattr(
            cli, "sys", SimpleNamespace(stdin=_Stream(stdin), stdout=_Stream(stdout))
        )

        with patch("app.fund_passthrough.run_fund", return_value=0) as run_fund:
            runner.invoke(cli.app, ["fund", "status"])

        assert run_fund.call_args.kwargs == {
            "stdin_is_tty": stdin,
            "stdout_is_tty": stdout,
        }

    def test_the_command_boots_neither_the_database_nor_yfinance(self) -> None:
        """Validates cli.fund: the command runs on the host and needs neither, so it
        never calls `_boot`."""
        with (
            patch("app.cli._boot") as boot,
            patch("app.fund_passthrough.run_fund", return_value=0),
        ):
            runner.invoke(cli.app, ["fund", "status"])

        boot.assert_not_called()

    def test_the_command_is_listed_in_the_fund_panel(self) -> None:
        """Validates cli.fund: `portopt --help` shows the command under the Fund
        panel."""
        command = typer.main.get_command(cli.app).commands["fund"]  # type: ignore[attr-defined]

        assert command.rich_help_panel == "Fund"
