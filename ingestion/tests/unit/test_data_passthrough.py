"""``portopt <job>``: run a data command inside the scheduler container."""

from __future__ import annotations

import runpy
from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
import typer
from portopt_db.data_jobs import DATA_JOB_NAMES

from app import cli, data_passthrough
from app.setup import docker_bootstrap, path_install

# unit -> tests -> ingestion -> repo root (docker-compose.yml owner).
_COMPOSE = Path(__file__).resolve().parents[3] / "docker-compose.yml"
_EXEC_PREFIX = ("--profile", "ingestion", "exec")
_TARGET = ("scheduler", "python", "-m", "app.cli")
_RUN_LOCAL = data_passthrough.RUN_LOCAL_ENV
_JOB = "fx"


class _Collaborators:
    """Stand-ins for everything ``run_data_job`` reaches outside its own module."""

    def __init__(self, repo: Path) -> None:
        self.repo = repo
        self.located: Path | None = repo
        self.running: set[str] = {"db", "scheduler", "fund"}
        self.status = 0
        self.running_error: BaseException | None = None
        self.events: list[str] = []
        self.running_repos: list[Path | None] = []
        self.exec_calls: list[tuple[tuple[str, ...], Path | None, bool]] = []

    def locate_repo(self) -> Path | None:
        """Return the checkout the test chose, or ``None`` for "not found"."""
        self.events.append("locate")
        return self.located

    def running_services(self, *, repo: Path | None = None) -> set[str]:
        """Return the services the test declared running, or fail on cue."""
        self.events.append("running")
        self.running_repos.append(repo)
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
    return data_passthrough.run_data_job(args, stdin_is_tty=stdin, stdout_is_tty=stdout)


class _Stream:
    """A stream that only knows whether it is a terminal."""

    def __init__(self, tty: bool) -> None:
        self._tty = tty

    def isatty(self) -> bool:
        """Return what the test declared."""
        return self._tty


def _fake_sys(argv: list[str], *, stdin: bool = True, stdout: bool = True) -> object:
    return SimpleNamespace(argv=argv, stdin=_Stream(stdin), stdout=_Stream(stdout))


@pytest.mark.criterion("REQ-ING-050")
class TestShouldForward:
    """``should_forward`` decides whether the host sends the command to the container."""

    @pytest.mark.parametrize("job", DATA_JOB_NAMES)
    def test_should_forward_for_each_job_name(self, job: str) -> None:
        """Validates data_passthrough.should_forward: each of the 13 data jobs is
        forwarded, with or without arguments."""
        assert data_passthrough.should_forward([job], {})
        assert data_passthrough.should_forward([job, "--some-option", "x"], {})

    @pytest.mark.parametrize(
        "argv",
        [
            ["yfinance", "--help"],
            ["yfinance", "-h"],
            [_JOB, "--detach"],
            ["start"],
            ["fund", "run"],
            [],
        ],
        ids=["help", "short-h", "detach", "stack-command", "fund", "no-command"],
    )
    def test_it_does_not_forward_help_detach_or_other_commands(
        self, argv: list[str]
    ) -> None:
        """Validates data_passthrough.should_forward: `--help` and `-h` (which Typer
        refuses as an unknown option) stay on the host, `--detach` is the host's own
        option that hands the run to the scheduler, and a stack or fund command is not
        a data job."""
        assert not data_passthrough.should_forward(argv, {})

    @pytest.mark.parametrize("value", ["1", "true", "YES", "True", "yes"])
    def test_the_run_local_variable_stops_forwarding(self, value: str) -> None:
        """Validates data_passthrough.should_forward: inside the container the
        variable makes `portopt <job>` run the step in-process, whatever the case."""
        assert not data_passthrough.should_forward([_JOB], {_RUN_LOCAL: value})

    @pytest.mark.parametrize("value", ["0", "", "false", "no"])
    def test_other_values_of_the_run_local_variable_keep_forwarding(
        self, value: str
    ) -> None:
        """Validates data_passthrough.should_forward: only the three truthy spellings
        switch forwarding off."""
        assert data_passthrough.should_forward([_JOB], {_RUN_LOCAL: value})


@pytest.mark.criterion("REQ-ING-050")
class TestRunDataJob:
    """``run_data_job`` execs ``python -m app.cli <argv>`` in the scheduler."""

    @pytest.mark.parametrize(
        "args",
        [
            [_JOB],
            ["yfinance", "--mode", "full", "--period", "5y"],
            ["add-instrument", "VWCE.DE", "--name", "-odd name", "--pin"],
            ["daily-events", "--backfill=2026-01-01:2026-01-31"],
        ],
        ids=["bare", "flags-verbatim", "dash-led-value", "equals-form"],
    )
    def test_run_data_job_execs_in_the_scheduler(
        self, fakes: _Collaborators, args: list[str]
    ) -> None:
        """Validates data_passthrough.run_data_job: with a terminal on both ends the
        arguments follow `python -m app.cli` equal and in order, with no `-T`."""
        assert _run(args) == 0

        expected = (*_EXEC_PREFIX, *_TARGET, *args)
        assert fakes.exec_calls == [(expected, fakes.repo, True)]

    @pytest.mark.parametrize(
        ("stdin", "stdout"),
        [(False, True), (True, False), (False, False)],
        ids=["piped-in", "piped-out", "both-piped"],
    )
    def test_run_data_job_allocates_no_terminal_when_a_stream_is_piped(
        self, fakes: _Collaborators, stdin: bool, stdout: bool
    ) -> None:
        """Validates data_passthrough.run_data_job: `-T` goes right after `exec` and
        winpty is off unless both stdin and stdout are terminals."""
        assert _run(["yfinance", "--mode", "full"], stdin=stdin, stdout=stdout) == 0

        expected = (*_EXEC_PREFIX, "-T", *_TARGET, "yfinance", "--mode", "full")
        assert fakes.exec_calls == [(expected, fakes.repo, False)]

    @pytest.mark.parametrize("status", [0, 1, 2, 130])
    def test_the_exit_status_is_the_commands(
        self, fakes: _Collaborators, status: int
    ) -> None:
        """Validates data_passthrough.run_data_job: the status of the command in the
        container comes back unchanged."""
        fakes.status = status

        assert _run([_JOB]) == status

    def test_the_scheduler_is_checked_before_anything_is_run(
        self, fakes: _Collaborators
    ) -> None:
        """Validates data_passthrough.run_data_job: the checkout is located, then the
        running services are read from that checkout, then the command runs."""
        _run([_JOB])

        assert fakes.events == ["locate", "running", "exec"]
        assert fakes.running_repos == [fakes.repo]


@pytest.mark.criterion("REQ-ING-050")
class TestRefusals:
    """``portopt <job>`` explains instead of failing deep inside Docker."""

    def test_a_stopped_scheduler_says_so_and_exits_1(
        self, fakes: _Collaborators, capsys: pytest.CaptureFixture[str]
    ) -> None:
        """Validates data_passthrough.run_data_job: with the scheduler not running it
        names the job, points at `portopt start`, returns 1 and executes nothing."""
        fakes.running = {"db", "fund"}

        assert _run([_JOB]) == 1

        assert capsys.readouterr().err == (
            f"portopt {_JOB}: the scheduler is not running.\n"
            "Run `portopt start` to start it.\n"
        )
        assert fakes.exec_calls == []

    def test_no_checkout_exits_1(
        self, fakes: _Collaborators, capsys: pytest.CaptureFixture[str]
    ) -> None:
        """Validates data_passthrough.run_data_job: with no checkout to be found it
        says so, returns 1 and asks Docker nothing."""
        fakes.located = None

        assert _run(["news"]) == 1

        assert (
            capsys.readouterr().err
            == "portopt news: cannot locate the repo (set OPTIMIZER_REPO)\n"
        )
        assert fakes.events == ["locate"]

    def test_docker_missing_exits_1(
        self, fakes: _Collaborators, capsys: pytest.CaptureFixture[str]
    ) -> None:
        """Validates data_passthrough.run_data_job: an OS error while asking Docker
        for the running services prints one line and returns 1, with no traceback."""
        fakes.running_error = FileNotFoundError(2, "No such file or directory")

        assert _run([_JOB]) == 1

        err = capsys.readouterr().err
        assert err.startswith(f"portopt {_JOB}: cannot run docker: ")
        assert err.count("\n") == 1
        assert fakes.exec_calls == []

    def test_ctrl_c_exits_130(
        self, fakes: _Collaborators, capsys: pytest.CaptureFixture[str]
    ) -> None:
        """Validates data_passthrough.run_data_job: Ctrl-C while the services are read
        returns 130 with one line, not a traceback."""
        fakes.running_error = KeyboardInterrupt()

        assert _run([_JOB]) == 130

        assert capsys.readouterr().err == f"portopt {_JOB}: interrupted\n"
        assert fakes.exec_calls == []


@pytest.fixture
def entry(monkeypatch: pytest.MonkeyPatch) -> Callable[..., None]:
    """Return a function that sets the argv and the two ends of ``cli.main``.

    The local switch is cleared first so a variable set in the developer's shell
    cannot change what the test sees.
    """
    monkeypatch.delenv(_RUN_LOCAL, raising=False)

    def arrange(argv: list[str], *, stdin: bool = True, stdout: bool = True) -> None:
        monkeypatch.setattr(cli, "sys", _fake_sys(argv, stdin=stdin, stdout=stdout))

    return arrange


@pytest.mark.criterion("REQ-ING-050")
class TestMain:
    """``cli.main`` is the console entry; ``cli.app`` stays the local path."""

    @pytest.mark.parametrize(
        ("stdin", "stdout"),
        [(True, True), (True, False), (False, True)],
        ids=["terminal", "piped-out", "piped-in"],
    )
    def test_main_forwards_a_data_command(
        self, entry: Callable[..., None], stdin: bool, stdout: bool
    ) -> None:
        """Validates cli.main: a data command typed as `portopt <job>` is handed to
        run_data_job with the arguments after the program name and the right terminal
        state for each end, and its status is the exit status."""
        entry(["portopt", _JOB, "--period", "5y"], stdin=stdin, stdout=stdout)

        with (
            patch("app.data_passthrough.run_data_job", return_value=7) as run_job,
            patch.object(cli, "app") as local_app,
            pytest.raises(SystemExit) as exited,
        ):
            cli.main()

        assert exited.value.code == 7
        assert run_job.call_args.args == ([_JOB, "--period", "5y"],)
        assert run_job.call_args.kwargs == {
            "stdin_is_tty": stdin,
            "stdout_is_tty": stdout,
        }
        local_app.assert_not_called()

    @pytest.mark.parametrize(
        ("argv", "environ"),
        [
            (["portopt", "start"], {}),
            (["portopt", "fund", "run"], {}),
            (["portopt", _JOB, "--help"], {}),
            (["portopt", _JOB], {_RUN_LOCAL: "1"}),
            (["portopt"], {}),
        ],
        ids=["stack", "fund", "help", "run-local", "bare"],
    )
    def test_main_runs_the_local_app_for_everything_else(
        self,
        entry: Callable[..., None],
        monkeypatch: pytest.MonkeyPatch,
        argv: list[str],
        environ: dict[str, str],
    ) -> None:
        """Validates cli.main: a stack or fund command, a help request, a bare
        `portopt` and any command under PORTOPT_RUN_LOCAL run the Typer app in this
        process."""
        entry(argv)
        for name, value in environ.items():
            monkeypatch.setenv(name, value)

        with (
            patch("app.data_passthrough.run_data_job") as run_job,
            patch.object(cli, "app") as local_app,
        ):
            cli.main()

        local_app.assert_called_once_with()
        run_job.assert_not_called()

    def test_main_leaves_python_dash_m_alone(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Validates the __main__ block of cli.py: `python -m app.cli fx`, which the
        container's poller and the scheduler shell wrappers use, runs the Typer app
        in-process and never forwards, even with the switch unset."""
        monkeypatch.delenv(_RUN_LOCAL, raising=False)
        monkeypatch.setattr("sys.argv", ["cli.py", _JOB])
        typer_call = MagicMock()

        with (
            patch("app.data_passthrough.run_data_job") as run_job,
            patch.object(typer.Typer, "__call__", typer_call),
        ):
            runpy.run_path(str(Path(cli.__file__)), run_name="__main__")

        typer_call.assert_called_once_with()
        run_job.assert_not_called()


@pytest.mark.criterion("REQ-ING-050")
def test_the_compose_scheduler_sets_run_local() -> None:
    """Validates docker-compose.yml: the scheduler service sets the variable to a
    value that makes the container's own `portopt <job>` run the step in-process
    instead of looking for Docker."""
    yaml = pytest.importorskip("yaml")
    document = yaml.safe_load(_COMPOSE.read_text(encoding="utf-8"))

    value = document["services"]["scheduler"]["environment"][_RUN_LOCAL]

    assert value == "1"
    assert not data_passthrough.should_forward([_JOB], {_RUN_LOCAL: value})
