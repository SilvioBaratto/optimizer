"""Tests for the manual-run CLI (``python -m app.cli``).

Every scheduler step function is patched out, so nothing fetches or touches a
database. What is asserted is the contract the shell drivers depend on:

- each command dispatches to the step the scheduler itself runs (so a manual
  run and a scheduled run take the same job-slot / heartbeat path)
- options reach that step with the right values
- single-step commands exit non-zero when the step did not complete, so a
  shell driver or CI can gate on the exit code
- the composite commands (``daily``, ``refetch-all``) exit 0 whatever their
  steps did, so ``scheduler/fetch.sh`` and ``scheduler/refetch_all.sh``, which
  wrap them, are not a failure signal
"""

from __future__ import annotations

import errno
import json
import logging
import os
import re
import signal
import subprocess
import sys
from datetime import date
from pathlib import Path
from unittest.mock import patch

import pytest
import typer.main
from typer.testing import CliRunner

from app.cli import _LIBRARY_LOGGERS, _MIGRATE_FAILED_EXIT, _SIGNAL_EXIT_BASE, app
from app.setup import terms

runner = CliRunner()

_REPO_ROOT = Path(__file__).resolve().parents[3]
_LIFECYCLE_COMMANDS = frozenset({"setup", "start", "stop", "status", "migrate", "fund"})

SCHED = "app.services.jobs.scheduler"


@pytest.fixture(autouse=True)
def _no_db():
    """``_boot`` builds a real engine — stub it out for every command."""
    with patch("app.cli.init_db"):
        yield


class TestSetupCommand:
    """`portopt setup` wires flags to the wizard and maps failures to exit 1."""

    def test_non_interactive_wires_flags(self) -> None:
        with patch("app.setup.wizard.run_setup_noninteractive") as mock_run:
            result = runner.invoke(
                app,
                [
                    "setup",
                    "--non-interactive",
                    "--fred-key",
                    "fk",
                ],
            )
        assert result.exit_code == 0
        kwargs = mock_run.call_args.kwargs
        assert kwargs["fred_key"] == "fk"

    def test_non_interactive_reads_credentials_from_env(self) -> None:
        """Env vars are a first-class channel so CI keeps keys out of argv.

        A flag value is visible in ``ps``, ``/proc/<pid>/cmdline`` and shell history,
        so the same names the interactive wizard auto-detects must also feed the
        non-interactive path.
        """
        env = {"FRED_API_KEY": "env-fk"}
        with patch("app.setup.wizard.run_setup_noninteractive") as mock_run:
            result = runner.invoke(app, ["setup", "--non-interactive"], env=env)
        assert result.exit_code == 0
        kwargs = mock_run.call_args.kwargs
        assert kwargs["fred_key"] == "env-fk"

    def test_non_interactive_flag_takes_precedence_over_env(self) -> None:
        """An explicit flag wins over an exported env var."""
        with patch("app.setup.wizard.run_setup_noninteractive") as mock_run:
            result = runner.invoke(
                app,
                ["setup", "--non-interactive", "--fred-key", "flag-fk"],
                env={"FRED_API_KEY": "env-fk"},
            )
        assert result.exit_code == 0
        assert mock_run.call_args.kwargs["fred_key"] == "flag-fk"

    def test_non_interactive_wires_llm_flags(self) -> None:
        with patch("app.setup.wizard.run_setup_noninteractive") as mock_run:
            result = runner.invoke(
                app,
                [
                    "setup",
                    "--non-interactive",
                    "--llm-provider",
                    "openai",
                    "--llm-model",
                    "gpt-4o",
                    "--llm-base-url",
                    "https://proxy.example/v1",
                    "--llm-key",
                    "sk-x",
                ],
            )
        assert result.exit_code == 0
        kwargs = mock_run.call_args.kwargs
        assert kwargs["llm_provider"] == "openai"
        assert kwargs["llm_model"] == "gpt-4o"
        assert kwargs["llm_base_url"] == "https://proxy.example/v1"
        assert kwargs["llm_key"] == "sk-x"

    def test_llm_clear_sentinel_reaches_the_wizard_untouched(self) -> None:
        """``-`` is the "clear the stored value" marker; the CLI must not eat it."""
        with patch("app.setup.wizard.run_setup_noninteractive") as mock_run:
            result = runner.invoke(
                app,
                [
                    "setup",
                    "--non-interactive",
                    "--llm-provider",
                    "ollama",
                    "--llm-base-url",
                    "-",
                    "--llm-model",
                    "none",
                ],
            )
        assert result.exit_code == 0
        kwargs = mock_run.call_args.kwargs
        assert kwargs["llm_base_url"] == "-"
        assert kwargs["llm_model"] == "none"

    def test_skip_path_install_forwarded(self) -> None:
        with patch("app.setup.wizard.run_setup_noninteractive") as mock_run:
            result = runner.invoke(
                app, ["setup", "--non-interactive", "--skip-path-install"]
            )
        assert result.exit_code == 0
        assert mock_run.call_args.kwargs["skip_path_install"] is True

    def test_non_interactive_skips_path_install_by_default(self) -> None:
        """CI/non-interactive never mutates the User PATH unless explicitly asked;
        `--non-interactive` implies skip_path_install even without the flag."""
        with patch("app.setup.wizard.run_setup_noninteractive") as mock_run:
            result = runner.invoke(app, ["setup", "--non-interactive"])
        assert result.exit_code == 0
        assert mock_run.call_args.kwargs["skip_path_install"] is True

    def test_non_interactive_failure_exits_nonzero(self) -> None:
        from app.setup.wizard import SetupError

        with patch(
            "app.setup.wizard.run_setup_noninteractive",
            side_effect=SetupError("bad key"),
        ):
            result = runner.invoke(
                app,
                [
                    "setup",
                    "--non-interactive",
                    "--fred-key",
                    "x",
                ],
            )
        assert result.exit_code == 1

    def test_wires_skip_validation_and_reconfigure_flags(self) -> None:
        """--skip-validation / --reconfigure forward to the wizard."""
        with patch("app.setup.wizard.run_setup_noninteractive") as mock_run:
            result = runner.invoke(
                app,
                ["setup", "--non-interactive", "--skip-validation", "--reconfigure"],
            )
        assert result.exit_code == 0
        kwargs = mock_run.call_args.kwargs
        assert kwargs["skip_validation"] is True
        assert kwargs["reconfigure"] is True

    @pytest.mark.parametrize(
        "failure_args",
        [
            ("app.setup.wizard.run_setup_noninteractive", ["--non-interactive"]),
            ("app.setup.wizard.run_setup_interactive", []),
        ],
    )
    def test_failed_rerun_keeps_files_the_running_stack_mounts(
        self,
        failure_args: tuple[str, list[str]],
        monkeypatch: pytest.MonkeyPatch,
        tmp_path,
    ) -> None:
        """A failed re-run must not delete the secret files `portopt start` rendered.

        The scheduler (restart: unless-stopped) keeps ./secrets and .env.fund
        bind-mounted, and setup renders nothing itself, so removing them on a
        mistyped passphrase leaves Docker to plant empty directories at the next
        restart and the daemon silently loses its API keys.
        """
        from app.setup import compose_env, compose_secrets
        from app.setup.wizard import SetupError

        monkeypatch.chdir(tmp_path)
        rendered = compose_secrets.render(
            {"fred_api_key": "live-key"}, secrets_dir=tmp_path / "secrets"
        )
        env_file = compose_env.render(
            {"llm_provider": "openai"}, path=tmp_path / ".env.fund"
        )
        target, flags = failure_args

        with (
            patch(target, side_effect=SetupError("could not be decrypted")),
            patch("app.setup.prompts.make_prompter"),
        ):
            result = runner.invoke(app, ["setup", *flags])

        assert result.exit_code == 1
        assert all(path.is_file() for path in rendered)
        assert (tmp_path / "secrets" / "fred_api_key").read_text() == "live-key"
        assert env_file.is_file()

    def test_failed_setup_leaves_the_checkouts_rendered_files_alone(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path
    ) -> None:
        """Rendered plaintext lives under the checkout and the running stack mounts
        it, so a failed setup run from another directory must not delete it."""
        from app.setup.wizard import SetupError

        repo = tmp_path / "checkout"
        (repo / "secrets").mkdir(parents=True)
        (repo / "docker-compose.yml").write_text("services: {}\n", encoding="utf-8")
        (repo / "secrets" / "fred_api_key").write_text("live", encoding="utf-8")
        (repo / ".env.fund").write_text("LLM_PROVIDER=x\n", encoding="utf-8")
        elsewhere = tmp_path / "elsewhere"
        elsewhere.mkdir()
        monkeypatch.setenv("OPTIMIZER_REPO", str(repo))
        monkeypatch.chdir(elsewhere)
        with patch(
            "app.setup.wizard.run_setup_noninteractive",
            side_effect=SetupError("bad key"),
        ):
            result = runner.invoke(
                app, ["setup", "--non-interactive", "--fred-key", "x"]
            )

        assert result.exit_code == 1
        assert (repo / "secrets" / "fred_api_key").read_text() == "live"
        assert (repo / ".env.fund").is_file()

    def test_success_prints_post_install_note(self) -> None:
        """A successful setup surfaces the passphrase-backup + reopen guidance (AC3)."""
        with patch("app.setup.wizard.run_setup_noninteractive"):
            result = runner.invoke(app, ["setup", "--non-interactive"])
        assert result.exit_code == 0
        assert "PORTOPT_PASSPHRASE" in result.stdout

    @pytest.mark.criterion("REQ-ING-038")
    def test_the_post_install_note_names_the_optimizer_command(self) -> None:
        """Validates ``app.cli._print_post_install_note``: the note says to open a new
        terminal and run ``optimizer``, and no longer mentions a portfolio id or
        ``hash -r``, because the command exists after every tool install."""
        with patch("app.setup.wizard.run_setup_noninteractive"):
            result = runner.invoke(app, ["setup", "--non-interactive"])

        note = " ".join(result.stdout.split())
        assert result.exit_code == 0
        assert "Open a new terminal and run `optimizer`" in note
        assert "<portfolio_id>" not in note
        assert "hash -r" not in note
        assert "launcher" not in note

    @pytest.mark.criterion("REQ-ING-038")
    def test_skip_path_install_help_says_the_checkout_is_still_recorded(self) -> None:
        """Validates ``app.cli.setup``: ``--skip-path-install`` says it skips the PATH
        edit and the removal of an old launcher link, and that the checkout
        (``repo_path``) is still recorded."""
        command = typer.main.get_command(app).commands["setup"]  # type: ignore[attr-defined]
        option = next(p for p in command.params if p.name == "skip_path_install")

        help_text = " ".join((option.help or "").split())
        assert "PATH" in help_text
        assert "launcher" in help_text
        assert "still recorded" in help_text
        assert "repo_path" in help_text

    def test_interactive_invokes_wizard(self) -> None:
        with (
            patch("app.setup.wizard.run_setup_interactive") as mock_run,
            patch("app.setup.prompts.make_prompter"),
        ):
            result = runner.invoke(app, ["setup"])
        assert result.exit_code == 0
        mock_run.assert_called_once()

    @pytest.mark.criterion("REQ-ING-026")
    @pytest.mark.parametrize(
        ("wizard_entry", "mode_flags"),
        [
            ("app.setup.wizard.run_setup_noninteractive", ["--non-interactive"]),
            ("app.setup.wizard.run_setup_interactive", []),
        ],
    )
    @pytest.mark.parametrize(
        ("accept_args", "accept_env", "accepted"),
        [
            ([], {}, False),
            ([terms.ACCEPT_FLAG], {}, True),
            ([], {terms.ACCEPT_ENV_VAR: "1"}, True),
        ],
    )
    def test_accept_yahoo_terms_reaches_the_wizard(
        self,
        wizard_entry: str,
        mode_flags: list[str],
        accept_args: list[str],
        accept_env: dict[str, str],
        accepted: bool,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Validates ``app.cli.setup``: the flag or its env var accepts the terms.

        Neither given means the wizard still has to ask (or, non-interactively,
        refuse).
        """
        monkeypatch.delenv(terms.ACCEPT_ENV_VAR, raising=False)
        with (
            patch(wizard_entry) as mock_run,
            patch("app.setup.prompts.make_prompter"),
        ):
            result = runner.invoke(
                app, ["setup", *mode_flags, *accept_args], env=accept_env
            )
        assert result.exit_code == 0
        assert mock_run.call_args.kwargs["accept_yahoo_terms"] is accepted

    @pytest.mark.criterion("REQ-ING-026")
    def test_declined_yahoo_terms_exit_nonzero_with_the_reason(self) -> None:
        """Validates ``app.cli.setup``: a refusal of the terms fails the command."""
        with (
            patch(
                "app.setup.wizard.run_setup_interactive",
                side_effect=terms.YahooTermsNotAcceptedError(terms.DECLINED_MESSAGE),
            ),
            patch("app.setup.prompts.make_prompter"),
        ):
            result = runner.invoke(app, ["setup"])
        assert result.exit_code != 0
        assert terms.DECLINED_MESSAGE in result.output
        assert "Setup complete." not in result.output

    def test_docker_down_exits_nonzero(self) -> None:
        from app.setup.docker_bootstrap import DockerError

        with (
            patch(
                "app.setup.wizard.run_setup_interactive",
                side_effect=DockerError("daemon down"),
            ),
            patch("app.setup.prompts.make_prompter"),
        ):
            result = runner.invoke(app, ["setup"])
        assert result.exit_code == 1

    def test_corp_ca_generates_bundle_and_sets_ssl_env(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path
    ) -> None:
        monkeypatch.delenv("SSL_CERT_FILE", raising=False)
        monkeypatch.delenv("REQUESTS_CA_BUNDLE", raising=False)
        bundle = tmp_path / "ca-bundle.pem"
        with (
            patch("app.setup.ca_bundle.generate", return_value=bundle) as mock_gen,
            patch("app.setup.wizard.run_setup_interactive") as mock_run,
            patch("app.setup.prompts.make_prompter"),
        ):
            result = runner.invoke(app, ["setup", "--corp-ca"])
        assert result.exit_code == 0
        mock_gen.assert_called_once()
        mock_run.assert_called_once()
        assert os.environ["SSL_CERT_FILE"] == str(bundle)
        assert os.environ["REQUESTS_CA_BUNDLE"] == str(bundle)

    def test_corp_ca_failure_exits_without_running_the_wizard(self) -> None:
        from app.setup.ca_bundle import CABundleError

        with (
            patch(
                "app.setup.ca_bundle.generate",
                side_effect=CABundleError("no powershell"),
            ),
            patch("app.setup.wizard.run_setup_interactive") as mock_run,
            patch("app.setup.prompts.make_prompter"),
        ):
            result = runner.invoke(app, ["setup", "--corp-ca"])
        assert result.exit_code == 1
        mock_run.assert_not_called()


class TestDotenvDiscovery:
    """The host CLI reads the `.env` of the directory it runs from."""

    def test_the_env_file_is_found_from_the_cwd_not_from_the_package_dir(
        self, tmp_path
    ) -> None:
        """Walking up from `ingestion/app` finds a leftover `ingestion/.env` before
        the checkout's own `.env`, so an operator running `portopt` from the
        checkout would get another file's values."""
        import subprocess
        import sys
        from pathlib import Path

        (tmp_path / ".env").write_text("PORTOPT_TEST_MARK=root\n", encoding="utf-8")
        workdir = tmp_path / "sub"
        workdir.mkdir()
        probe = tmp_path / "probe.py"
        probe.write_text(
            "import os\nimport app.cli\nprint(os.environ.get('PORTOPT_TEST_MARK'))\n",
            encoding="utf-8",
        )
        ingestion = Path(__file__).resolve().parents[2]

        result = subprocess.run(  # noqa: S603 - the test interpreter, a probe we wrote
            [sys.executable, str(probe)],
            cwd=workdir,
            env={"PYTHONPATH": str(ingestion), "PATH": "/usr/bin:/bin"},
            capture_output=True,
            text=True,
            check=False,
        )

        assert result.stdout.strip() == "root", result.stderr


class TestMigrateCommand:
    """`portopt migrate` wires its flags to ``migration.run_migrate``: 0 or 1."""

    @pytest.mark.criterion("REQ-ING-033")
    def test_defaults_ask_before_migrating_with_a_backup(self) -> None:
        """Validates app.cli.migrate with no flags."""
        from app.setup.migration import MigrateOptions

        with patch("app.setup.migration.run_migrate") as mock_run:
            result = runner.invoke(app, ["migrate"])

        assert result.exit_code == 0, result.output
        options = mock_run.call_args[0][0]
        assert options == MigrateOptions(backup_dir=None, no_backup=False)
        assert callable(mock_run.call_args.kwargs["confirm"])

    @pytest.mark.criterion("REQ-ING-033")
    def test_flags_reach_the_options(self, tmp_path: Path) -> None:
        """Validates app.cli.migrate with --backup-dir, --no-backup and --yes."""
        from app.setup.migration import MigrateOptions

        with patch("app.setup.migration.run_migrate") as mock_run:
            result = runner.invoke(
                app,
                ["migrate", "--backup-dir", str(tmp_path), "--no-backup", "--yes"],
            )

        assert result.exit_code == 0, result.output
        assert mock_run.call_args[0][0] == MigrateOptions(
            backup_dir=tmp_path, no_backup=True, assume_yes=True
        )

    @pytest.mark.criterion("REQ-ING-033")
    def test_a_refusal_or_failure_exits_one(self) -> None:
        """Validates app.cli.migrate's exit code on a ``MigrateError``."""
        from app.setup.migration import MigrateError

        with patch(
            "app.setup.migration.run_migrate",
            side_effect=MigrateError("The backup failed, so nothing was migrated."),
        ):
            result = runner.invoke(app, ["migrate", "--yes"])

        assert result.exit_code == _MIGRATE_FAILED_EXIT
        assert "Migrate failed: The backup failed" in result.output

    @pytest.mark.criterion("REQ-ING-033")
    @pytest.mark.parametrize("signum", [signal.SIGTERM, signal.SIGHUP])
    def test_a_terminating_signal_exits_with_its_conventional_status(
        self, signum: int
    ) -> None:
        """Validates app.cli.migrate when run_migrate ends on SIGTERM or SIGHUP: after
        its cleanup, the command exits with the shell's code for that signal and
        says what happened."""
        from app.setup.migration import TerminationSignal

        with patch(
            "app.setup.migration.run_migrate", side_effect=TerminationSignal(signum)
        ):
            result = runner.invoke(app, ["migrate", "--yes"])

        assert result.exit_code == _SIGNAL_EXIT_BASE + signum
        assert signal.Signals(signum).name in result.output

    @pytest.mark.criterion("REQ-ING-033")
    def test_a_hung_up_terminal_does_not_change_the_signal_exit_status(self) -> None:
        """Validates app.cli.migrate after SIGHUP: writing the note to a terminal that
        is gone raises EIO, which must not turn the signal's exit status into a
        crash."""
        from app.setup.migration import TerminationSignal

        with (
            patch(
                "app.setup.migration.run_migrate",
                side_effect=TerminationSignal(signal.SIGHUP),
            ),
            patch("typer.echo", side_effect=OSError(errno.EIO, os.strerror(errno.EIO))),
        ):
            result = runner.invoke(app, ["migrate", "--yes"])

        assert result.exit_code == _SIGNAL_EXIT_BASE + signal.SIGHUP

    @pytest.mark.criterion("REQ-ING-033")
    def test_the_prompt_defaults_to_no(self) -> None:
        """Validates app.cli.migrate's confirmation: Enter alone does not migrate."""
        seen: dict[str, object] = {}

        class _Prompter:
            def confirm(self, message: str, *, default: bool = False) -> bool:
                """Record the question and its default, then answer no."""
                seen.update(message=message, default=default)
                return False

        def _run(options: object, *, confirm) -> None:
            assert confirm("Proceed?") is False

        with (
            patch("app.setup.prompts.make_prompter", return_value=_Prompter()),
            patch("app.setup.migration.run_migrate", side_effect=_run),
        ):
            result = runner.invoke(app, ["migrate"])

        assert result.exit_code == 0, result.output
        assert seen == {"message": "Proceed?", "default": False}


class TestLifecycleCommands:
    """`portopt start/stop/status` wire to lifecycle and map health to exit codes."""

    def test_start_with_env_passphrase(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("PORTOPT_PASSPHRASE", "pw")
        with patch("app.setup.lifecycle.run_start") as mock_run:
            result = runner.invoke(app, ["start"])
        assert result.exit_code == 0
        mock_run.assert_called_once_with("pw", rebuild=False)

    def test_start_rebuild_flag_threads_through(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("PORTOPT_PASSPHRASE", "pw")
        with patch("app.setup.lifecycle.run_start") as mock_run:
            result = runner.invoke(app, ["start", "--rebuild"])
        assert result.exit_code == 0
        mock_run.assert_called_once_with("pw", rebuild=True)

    def test_start_failure_exits_nonzero(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("PORTOPT_PASSPHRASE", "pw")
        from app.setup.secret_store import InvalidPassphraseError

        with patch(
            "app.setup.lifecycle.run_start",
            side_effect=InvalidPassphraseError("wrong"),
        ):
            result = runner.invoke(app, ["start"])
        assert result.exit_code == 1

    def test_stop_invokes_lifecycle(self) -> None:
        with patch("app.setup.lifecycle.run_stop") as mock_run:
            result = runner.invoke(app, ["stop"])
        assert result.exit_code == 0
        mock_run.assert_called_once_with(all_services=False, force=False)

    def test_stop_all_flag_stops_the_whole_stack(self) -> None:
        with patch("app.setup.lifecycle.run_stop") as mock_run:
            result = runner.invoke(app, ["stop", "--all"])
        assert result.exit_code == 0
        mock_run.assert_called_once_with(all_services=True, force=False)

    def test_stop_force_flag_stops_despite_a_running_round(self) -> None:
        with patch("app.setup.lifecycle.run_stop") as mock_run:
            result = runner.invoke(app, ["stop", "--force"])
        assert result.exit_code == 0
        mock_run.assert_called_once_with(all_services=False, force=True)

    @pytest.mark.criterion("REQ-ING-037")
    def test_stop_force_help_says_cockpit_not_tui(self) -> None:
        """Validates ``app.cli.stop``: the ``--force`` help names the cockpit, the word
        the user sees, not the container's ``TUI``."""
        command = typer.main.get_command(app).commands["stop"]  # type: ignore[attr-defined]
        option = next(p for p in command.params if p.name == "force")

        help_text = " ".join((option.help or "").split())
        assert "cockpit" in help_text
        assert "TUI" not in help_text

    def test_stop_without_a_checkout_exits_nonzero(self) -> None:
        from app.setup.lifecycle import LifecycleError

        with patch(
            "app.setup.lifecycle.run_stop", side_effect=LifecycleError("no checkout")
        ):
            result = runner.invoke(app, ["stop"])
        assert result.exit_code == 1
        assert "no checkout" in result.output

    def test_status_without_a_checkout_exits_nonzero(self) -> None:
        from app.setup.lifecycle import LifecycleError

        with patch(
            "app.setup.lifecycle.run_status", side_effect=LifecycleError("no checkout")
        ):
            result = runner.invoke(app, ["status"])
        assert result.exit_code == 1
        assert "no checkout" in result.output

    def test_status_all_ok_exits_zero(self) -> None:
        with patch(
            "app.setup.lifecycle.run_status",
            return_value={"docker": "ok", "db": "ok", "scheduler": "ok", "fund": "ok"},
        ):
            result = runner.invoke(app, ["status"])
        assert result.exit_code == 0
        assert "fund: ok" in result.output

    def test_status_degraded_exits_nonzero(self) -> None:
        with patch(
            "app.setup.lifecycle.run_status",
            return_value={"docker": "ok", "db": "down", "scheduler": "down"},
        ):
            result = runner.invoke(app, ["status"])
        assert result.exit_code == 1
        assert "db: down" in result.output

    def test_status_names_an_unhealthy_service_instead_of_calling_it_ok(self) -> None:
        with patch(
            "app.setup.lifecycle.run_status",
            return_value={
                "docker": "ok",
                "db": "ok",
                "scheduler": "unhealthy",
                "fund": "restarting",
            },
        ):
            result = runner.invoke(app, ["status"])
        assert result.exit_code == 1
        assert "scheduler: unhealthy" in result.output
        assert "fund: restarting" in result.output

    def test_status_with_the_fund_off_by_design_exits_zero_and_explains_it(
        self,
    ) -> None:
        """A data-only install (no LLM backend) or a `portopt stop` is healthy."""
        with patch(
            "app.setup.lifecycle.run_status",
            return_value={
                "docker": "ok",
                "db": "ok",
                "scheduler": "ok",
                "fund": "disabled",
            },
        ):
            result = runner.invoke(app, ["status"])
        assert result.exit_code == 0
        assert "fund: disabled" in result.output
        assert "portopt start" in result.output


def _chatty_library_logs(*args: object, **kwargs: object) -> dict[str, str]:
    """Log what Alembic and SQLAlchemy say during a migration-state check."""
    logging.getLogger("alembic.runtime.migration").info("Context impl PostgresqlImpl.")
    logging.getLogger("alembic.runtime.plugins").info("setup plugin alembic.ext.x")
    logging.getLogger("sqlalchemy.engine.Engine").info("SELECT 1")
    logging.getLogger("alembic.runtime.migration").warning("a warning stays visible")
    return {"docker": "ok"}


def _library_messages(caplog: pytest.LogCaptureFixture) -> list[tuple[int, str]]:
    return [
        (record.levelno, record.getMessage())
        for record in caplog.records
        if record.name.startswith(_LIBRARY_LOGGERS)
    ]


class TestLibraryLogNoise:
    """The lifecycle commands print no Alembic or SQLAlchemy INFO lines.

    ``portopt start`` and ``setup`` read the database's migration state through
    Alembic, which logs each plugin it registers and its migration context at INFO;
    with the CLI's root logger at INFO those lines reached the operator's terminal.
    """

    @pytest.mark.criterion("REQ-ING-034")
    @pytest.mark.parametrize(
        ("argv", "target"),
        [
            (["start"], "app.setup.lifecycle.run_start"),
            (
                ["setup", "--non-interactive"],
                "app.setup.wizard.run_setup_noninteractive",
            ),
            (["stop"], "app.setup.lifecycle.run_stop"),
            (["status"], "app.setup.lifecycle.run_status"),
        ],
    )
    def test_lifecycle_commands_keep_library_info_off_the_console(
        self,
        argv: list[str],
        target: str,
        caplog: pytest.LogCaptureFixture,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Validates ``app.cli`` lifecycle commands: library INFO is dropped."""
        from app.cli import settings

        # The default level: a LOG_LEVEL=DEBUG in the shell or a `.env` keeps them.
        monkeypatch.setattr(settings, "log_level", "INFO")
        caplog.set_level(logging.INFO)

        with (
            patch(target, side_effect=_chatty_library_logs),
            patch.dict(os.environ, {"PORTOPT_PASSPHRASE": "pw"}),
        ):
            runner.invoke(app, argv)

        assert _library_messages(caplog) == [
            (logging.WARNING, "a warning stays visible")
        ]

    @pytest.mark.criterion("REQ-ING-034")
    def test_migrate_keeps_its_alembic_output(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        """Validates ``app.cli.migrate``: its log output is left as it was."""
        caplog.set_level(logging.INFO)

        with patch("app.setup.migration.run_migrate", side_effect=_chatty_library_logs):
            runner.invoke(app, ["migrate", "--yes"])

        assert (logging.INFO, "Context impl PostgresqlImpl.") in _library_messages(
            caplog
        )

    @pytest.mark.criterion("REQ-ING-034")
    def test_the_suite_restores_every_logger_the_commands_quiet(self) -> None:
        """Validates ``app.cli._LIBRARY_LOGGERS`` against the unit conftest's copy."""
        from tests.unit import conftest

        assert conftest._LIFECYCLE_QUIETED_LOGGERS == _LIBRARY_LOGGERS

    @pytest.mark.criterion("REQ-ING-034")
    def test_the_suite_restores_every_logger_a_detach_run_quiets(self) -> None:
        """Validates ``app.cli._DETACH_QUIET_LOGGERS`` against the unit conftest's copy."""
        from app.cli import _DETACH_QUIET_LOGGERS
        from tests.unit import conftest

        assert conftest._DETACH_QUIETED_LOGGERS == _DETACH_QUIET_LOGGERS

    @pytest.mark.criterion("REQ-ING-034")
    @pytest.mark.parametrize(
        ("argv", "target"),
        [
            (["start"], "app.setup.lifecycle.run_start"),
            (["status"], "app.setup.lifecycle.run_status"),
        ],
    )
    def test_debug_logging_keeps_the_library_info_lines(
        self,
        argv: list[str],
        target: str,
        caplog: pytest.LogCaptureFixture,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Validates ``app.cli._quiet_library_logs`` under ``LOG_LEVEL=DEBUG``."""
        from app.cli import settings

        monkeypatch.setattr(settings, "log_level", "DEBUG")
        caplog.set_level(logging.DEBUG)

        with (
            patch(target, side_effect=_chatty_library_logs),
            patch.dict(os.environ, {"PORTOPT_PASSPHRASE": "pw"}),
        ):
            runner.invoke(app, argv)

        assert (logging.INFO, "Context impl PostgresqlImpl.") in _library_messages(
            caplog
        )

    @pytest.mark.criterion("REQ-ING-034")
    def test_a_fresh_process_prints_no_alembic_lines_from_the_lifecycle_import(
        self, tmp_path: Path
    ) -> None:
        """Validates ``app.cli._boot_lifecycle_logging`` before the lifecycle import.

        Alembic registers its plugins, logging each at INFO, when ``start`` and
        ``setup`` first import the lifecycle modules; only a fresh interpreter
        imports them for the first time.
        """
        result = _run_logging_probe(tmp_path, log_level="INFO")

        assert result.returncode == 0, result.stderr
        assert "WARNING:alembic.runtime.migration:still shown" in result.stderr
        assert "INFO:alembic" not in result.stderr + result.stdout

    @pytest.mark.criterion("REQ-ING-034")
    def test_a_fresh_process_at_debug_prints_the_alembic_lines(
        self, tmp_path: Path
    ) -> None:
        """Validates ``app.cli._boot_lifecycle_logging`` under ``LOG_LEVEL=DEBUG``."""
        result = _run_logging_probe(tmp_path, log_level="DEBUG")

        assert result.returncode == 0, result.stderr
        assert "INFO:alembic.runtime.plugins:setup plugin" in result.stderr
        assert "INFO:alembic.runtime.migration:Context impl x." in result.stderr


_LOGGING_PROBE = (
    "import logging\n"
    "from app import cli\n"
    "cli._boot_lifecycle_logging()\n"
    "import app.setup.lifecycle\n"
    "logging.getLogger('alembic.runtime.migration').info('Context impl x.')\n"
    "logging.getLogger('alembic.runtime.migration').warning('still shown')\n"
)


def _run_logging_probe(
    tmp_path: Path, *, log_level: str
) -> subprocess.CompletedProcess[str]:
    """Set up lifecycle logging in a fresh interpreter, then import the lifecycle."""
    probe = tmp_path / "probe.py"
    probe.write_text(_LOGGING_PROBE, encoding="utf-8")
    ingestion = Path(__file__).resolve().parents[2]
    return subprocess.run(  # noqa: S603 - the test interpreter, a probe we wrote
        [sys.executable, str(probe)],
        cwd=tmp_path,
        env={
            "PYTHONPATH": str(ingestion),
            "PATH": "/usr/bin:/bin",
            "HOME": str(tmp_path),
            "LOG_LEVEL": log_level,
        },
        capture_output=True,
        text=True,
        check=False,
    )


class TestSingleStepCommands:
    @pytest.mark.parametrize(
        ("command", "step"),
        [
            ("news", "run_news_step"),
            ("universe", "run_universe_step"),
            ("market-structure", "run_market_structure_step"),
            ("calendars", "run_calendars_step"),
            ("market-summary", "run_market_summary_step"),
            ("options", "run_options_step"),
            ("daily-events", "run_daily_events_step"),
        ],
    )
    def test_command_invokes_matching_scheduler_step(
        self, command: str, step: str
    ) -> None:
        with patch(f"{SCHED}.{step}", return_value=True) as fn:
            result = runner.invoke(app, [command])

        assert result.exit_code == 0
        fn.assert_called_once()

    @pytest.mark.parametrize(
        ("command", "step"),
        [
            ("news", "run_news_step"),
            ("universe", "run_universe_step"),
            ("yfinance", "run_yfinance_step"),
            ("fred", "run_fred_step"),
            ("market-structure", "run_market_structure_step"),
            ("calendars", "run_calendars_step"),
            ("market-summary", "run_market_summary_step"),
            ("options", "run_options_step"),
            ("daily-events", "run_daily_events_step"),
        ],
    )
    def test_exits_nonzero_when_step_did_not_complete(
        self, command: str, step: str
    ) -> None:
        """Shell drivers gate on this — a silent 0 on failure would hide a dead fetch."""
        with patch(f"{SCHED}.{step}", return_value=False):
            result = runner.invoke(app, [command])

        assert result.exit_code == 1


class TestYfinanceOptions:
    def test_defaults_to_incremental(self) -> None:
        with patch(f"{SCHED}.run_yfinance_step", return_value=True) as fn:
            runner.invoke(app, ["yfinance"])

        assert fn.call_args.kwargs["mode"] == "incremental"

    def test_full_mode_and_period_forwarded(self) -> None:
        with patch(f"{SCHED}.run_yfinance_step", return_value=True) as fn:
            result = runner.invoke(
                app, ["yfinance", "--mode", "full", "--period", "10y", "--workers", "8"]
            )

        assert result.exit_code == 0
        assert fn.call_args.kwargs == {
            "mode": "full",
            "period": "10y",
            "workers": 8,
        }

    def test_invalid_mode_is_rejected(self) -> None:
        with patch(f"{SCHED}.run_yfinance_step", return_value=True) as fn:
            result = runner.invoke(app, ["yfinance", "--mode", "sideways"])

        assert result.exit_code != 0
        fn.assert_not_called()

    def test_workers_above_ceiling_is_rejected(self) -> None:
        with patch(f"{SCHED}.run_yfinance_step", return_value=True) as fn:
            result = runner.invoke(app, ["yfinance", "--workers", "99"])

        assert result.exit_code != 0
        fn.assert_not_called()

    @pytest.mark.parametrize("period", ["5yrs", "5", "0y", "MAX"])
    def test_malformed_period_is_a_usage_error_not_an_empty_sweep(
        self, period: str
    ) -> None:
        """yfinance returns an empty frame for a bad period, which would otherwise
        complete as a zero-row success and exit 0."""
        with patch(f"{SCHED}.run_yfinance_step", return_value=True) as fn:
            result = runner.invoke(
                app, ["yfinance", "--mode", "full", "--period", period]
            )

        assert result.exit_code == 2
        fn.assert_not_called()

    @pytest.mark.parametrize("period", ["max", "ytd", "6mo", "60d"])
    def test_named_and_unit_periods_are_forwarded(self, period: str) -> None:
        with patch(f"{SCHED}.run_yfinance_step", return_value=True) as fn:
            result = runner.invoke(app, ["yfinance", "--period", period])

        assert result.exit_code == 0
        assert fn.call_args.kwargs["period"] == period


class TestFlagOptions:
    def test_fred_incremental_default_true(self) -> None:
        with patch(f"{SCHED}.run_fred_step", return_value=True) as fn:
            runner.invoke(app, ["fred"])

        assert fn.call_args.kwargs == {"incremental": True}

    def test_fred_no_incremental_forwarded(self) -> None:
        with patch(f"{SCHED}.run_fred_step", return_value=True) as fn:
            runner.invoke(app, ["fred", "--no-incremental"])

        assert fn.call_args.kwargs == {"incremental": False}

    def test_fred_incremental_help_describes_the_trailing_window(self) -> None:
        """Incremental re-fetches a window behind the last date; help must say so."""
        result = runner.invoke(app, ["fred", "--help"])

        help_text = " ".join(result.output.split())
        assert "trailing" in help_text
        assert "newer than" not in help_text


class TestCompositeCommands:
    def test_daily_runs_the_daily_pipeline(self) -> None:
        with patch(f"{SCHED}.run_daily_pipeline") as fn:
            result = runner.invoke(app, ["daily"])

        assert result.exit_code == 0
        fn.assert_called_once()

    def test_refetch_all_runs_universe_then_weekly_then_fred(self) -> None:
        """Universe must lead: every later step iterates the instruments it writes."""
        calls: list[str] = []

        with (
            patch(
                f"{SCHED}.run_universe_build",
                side_effect=lambda: calls.append("universe"),
            ),
            patch(
                f"{SCHED}.run_weekly_refetch",
                side_effect=lambda: calls.append("weekly"),
            ),
            patch(
                f"{SCHED}.run_fred_step",
                side_effect=lambda **kw: calls.append(f"fred:{kw}"),
            ),
        ):
            result = runner.invoke(app, ["refetch-all"])

        assert result.exit_code == 0
        assert calls == ["universe", "weekly", "fred:{'incremental': False}"]

    def test_daily_exits_zero_when_every_step_fails(self) -> None:
        """The wrappers' "do not gate on the exit status" advice rests on this."""
        with (
            patch(f"{SCHED}.run_yfinance_step", return_value=False),
            patch(f"{SCHED}.run_fx_step", return_value=False),
            patch(f"{SCHED}.run_news_step", return_value=False) as news,
            patch(f"{SCHED}.run_daily_events_step", return_value=False),
        ):
            result = runner.invoke(app, ["daily"])

        assert result.exit_code == 0
        news.assert_not_called()

    def test_refetch_all_exits_zero_when_every_step_fails(self) -> None:
        with (
            patch(f"{SCHED}.run_universe_step", return_value=False),
            patch(f"{SCHED}.run_yfinance_step", return_value=False),
            patch(f"{SCHED}.run_fred_step", return_value=False),
        ):
            result = runner.invoke(app, ["refetch-all"])

        assert result.exit_code == 0


class TestDailyEventsBackfill:
    """`daily-events --backfill START:END` builds one digest per trading day."""

    _CAL = "app.services._shared.trading_calendar.iter_trading_days"
    _BUILD = "app.services.market_data.market_journal_service.run_build_market_journal"

    def test_builds_one_digest_per_trading_day(self) -> None:
        """Each trading day in the range is built with its own ``as_of``."""
        days = [date(2024, 1, 2), date(2024, 1, 3), date(2024, 1, 4)]
        with (
            patch(self._CAL, return_value=days) as cal,
            patch(self._BUILD, return_value={}) as build,
        ):
            result = runner.invoke(
                app, ["daily-events", "--backfill", "2024-01-02:2024-01-04"]
            )

        assert result.exit_code == 0
        cal.assert_called_once()
        assert build.call_count == len(days)
        assert [c.args[0].as_of for c in build.call_args_list] == days

    def test_bad_range_exits_nonzero_without_building(self) -> None:
        """A range with no ``:`` separator is rejected before any build runs."""
        with (
            patch(self._CAL) as cal,
            patch(self._BUILD) as build,
        ):
            result = runner.invoke(app, ["daily-events", "--backfill", "not-a-range"])

        assert result.exit_code == 1
        cal.assert_not_called()
        build.assert_not_called()

    def test_start_after_end_exits_nonzero(self) -> None:
        """START later than END is rejected rather than silently building nothing."""
        with (
            patch(self._CAL) as cal,
            patch(self._BUILD) as build,
        ):
            result = runner.invoke(
                app, ["daily-events", "--backfill", "2024-02-01:2024-01-01"]
            )

        assert result.exit_code == 1
        cal.assert_not_called()
        build.assert_not_called()

    def test_empty_range_builds_nothing_but_succeeds(self) -> None:
        """A range with no trading sessions is a no-op, not a failure."""
        with (
            patch(self._CAL, return_value=[]),
            patch(self._BUILD) as build,
        ):
            result = runner.invoke(
                app, ["daily-events", "--backfill", "2024-01-06:2024-01-07"]
            )

        assert result.exit_code == 0
        build.assert_not_called()

    def test_per_day_failure_exits_nonzero_and_continues(self) -> None:
        """One failing day is logged; the rest still build and the exit is non-zero."""
        days = [date(2024, 1, 2), date(2024, 1, 3), date(2024, 1, 4)]
        with (
            patch(self._CAL, return_value=days),
            patch(self._BUILD, side_effect=[{}, RuntimeError("boom"), {}]) as build,
        ):
            result = runner.invoke(
                app, ["daily-events", "--backfill", "2024-01-02:2024-01-04"]
            )

        assert result.exit_code == 1
        assert build.call_count == 3  # continued past the failing day

    def test_future_end_is_clamped_to_today(self) -> None:
        """A digest for a date that has not happened yet would carry today's data."""
        today = date.today()
        with (
            patch(self._CAL, return_value=[]) as cal,
            patch(self._BUILD) as build,
        ):
            result = runner.invoke(
                app, ["daily-events", "--backfill", "2024-01-02:2999-12-31"]
            )

        assert result.exit_code == 0
        assert cal.call_args.args == (date(2024, 1, 2), today)
        build.assert_not_called()

    def test_start_in_the_future_is_rejected(self) -> None:
        """A range that begins after today has no historical sessions to build."""
        with (
            patch(self._CAL) as cal,
            patch(self._BUILD) as build,
        ):
            result = runner.invoke(
                app, ["daily-events", "--backfill", "2998-01-02:2999-12-31"]
            )

        assert result.exit_code == 1
        cal.assert_not_called()
        build.assert_not_called()

    def test_over_cap_range_without_force_exits_nonzero(self) -> None:
        """A range wider than the session cap is refused unless --force is passed."""
        days = [date(2024, 1, 2)] * 1001
        with (
            patch(self._CAL, return_value=days),
            patch(self._BUILD) as build,
        ):
            result = runner.invoke(
                app, ["daily-events", "--backfill", "2000-01-01:2024-01-01"]
            )

        assert result.exit_code == 1
        build.assert_not_called()

    def test_over_cap_range_with_force_builds(self) -> None:
        """--force bypasses the cap and builds every session."""
        days = [date(2024, 1, 2), date(2024, 1, 3)] * 600  # 1200 > cap
        with (
            patch(self._CAL, return_value=days),
            patch(self._BUILD, return_value={}) as build,
        ):
            result = runner.invoke(
                app,
                ["daily-events", "--backfill", "2000-01-01:2024-01-01", "--force"],
            )

        assert result.exit_code == 0
        assert build.call_count == len(days)


class TestCredentialRedactionInLogs:
    """Entry points that configure logging also mask `?api_key=` in log text.

    FRED accepts its key only as a query parameter and urllib3 logs the request
    path at DEBUG, so ``LOG_LEVEL=DEBUG`` would otherwise write the key to the
    terminal, ``docker logs`` and any log shipper.
    """

    @pytest.mark.parametrize(
        "argv", [["setup", "--non-interactive"], ["start"], ["daily"]]
    )
    def test_entry_point_masks_api_key_in_logged_urls(
        self, argv: list[str], caplog: pytest.LogCaptureFixture
    ) -> None:
        leaked = "FREDSECRETKEY0123456789abcdef"
        with (
            patch("app.setup.wizard.run_setup_noninteractive"),
            patch("app.setup.lifecycle.run_start"),
            patch(f"{SCHED}.run_daily_pipeline"),
            patch("app.services.market_data.yfinance.configure_yfinance"),
            patch.dict(os.environ, {"PORTOPT_PASSPHRASE": "pw"}),
        ):
            result = runner.invoke(app, argv)
        assert result.exit_code == 0

        logging.getLogger("urllib3.connectionpool").warning(
            '"GET /fred/series?series_id=T10Y2Y&api_key=%s HTTP/1.1" 200', leaked
        )

        assert "api_key=***" in caplog.text
        assert leaked not in caplog.text


class TestAddInstrument:
    """`add-instrument` validates one ticker, stores 5y of prices and can pin it."""

    _SERVICE = "app.services.universe.add_instrument.add_instrument"
    _FETCH = "app.services.market_data.yfinance_data_service._fetch_one_ticker"
    _SESSION = "app.database.database_manager.get_session"
    _PIN_REPO = (
        "portopt_db.repositories.universe.pinned_instrument_repository."
        "PinnedInstrumentRepository"
    )
    _CLIENT = "app.services.market_data.yfinance.get_yfinance_client"

    @staticmethod
    def _wiring(*, created: bool = True, warnings: list[str] | None = None):
        """Patch every collaborator; return the mocks and the shared call log."""
        from contextlib import ExitStack, contextmanager
        from unittest.mock import MagicMock
        from uuid import uuid4

        from app.services.universe.add_instrument import AddInstrumentResult

        calls: list[str] = []
        session = MagicMock(name="session")
        session.commit.side_effect = lambda: calls.append("commit")
        row = MagicMock()
        row.id = uuid4()
        row.yfinance_ticker = "VWCE.DE"
        row.exchange.name = "Deutsche Börse Xetra"
        row.currency_code = "EUR"
        row.asset_class = "equity"
        row.instrument_type = "ETF"
        session.get.return_value = row

        @contextmanager
        def get_session():
            yield session

        service = MagicMock(
            return_value=AddInstrumentResult(row.id, created, warnings or [])
        )
        service.side_effect = lambda *a, **k: (
            calls.append("service"),
            service.return_value,
        )[1]
        fetch = MagicMock(
            side_effect=lambda *a, **k: (
                calls.append("fetch"),
                {"counts": {"prices": 1250}, "errors": [], "skipped": []},
            )[1]
        )
        pin_repo = MagicMock()
        pin_repo.return_value.pin.side_effect = lambda *a: calls.append("pin")

        stack = ExitStack()
        patched = {
            "service": stack.enter_context(patch(TestAddInstrument._SERVICE, service)),
            "fetch": stack.enter_context(patch(TestAddInstrument._FETCH, fetch)),
            "pin_repo": stack.enter_context(
                patch(TestAddInstrument._PIN_REPO, pin_repo)
            ),
            "session": session,
            "row": row,
            "calls": calls,
        }
        stack.enter_context(patch(TestAddInstrument._SESSION, get_session))
        stack.enter_context(patch(TestAddInstrument._CLIENT))
        return stack, patched

    def test_adds_pins_commits_then_fetches_five_years(self) -> None:
        """The row is committed before the fetch opens its own session."""
        stack, w = self._wiring()
        with stack:
            result = runner.invoke(
                app, ["add-instrument", "VWCE.DE", "--asset-class", "equity", "--pin"]
            )

        assert result.exit_code == 0, result.output
        assert w["calls"] == ["service", "pin", "commit", "fetch"]
        kwargs = w["service"].call_args.kwargs
        assert kwargs["yahoo_ticker"] == "VWCE.DE"
        assert kwargs["asset_class"] == "equity"
        w["pin_repo"].return_value.pin.assert_called_once_with("VWCE.DE", "manual")
        spec, request = w["fetch"].call_args.args[:2]
        assert (request.mode, request.period) == ("full", "5y")
        assert spec.yfinance_ticker == "VWCE.DE"
        assert spec.instrument_id == w["row"].id
        assert spec.exchange_name == "Deutsche Börse Xetra"
        assert (spec.asset_class, spec.instrument_type) == ("equity", "ETF")
        assert spec.currency_code == "EUR"
        assert "VWCE.DE" in result.output

    def test_without_pin_nothing_is_pinned(self) -> None:
        """--pin is opt-in."""
        stack, w = self._wiring()
        with stack:
            result = runner.invoke(
                app, ["add-instrument", "VWCE.DE", "--asset-class", "equity"]
            )

        assert result.exit_code == 0, result.output
        w["pin_repo"].assert_not_called()
        assert w["calls"] == ["service", "commit", "fetch"]

    def test_every_option_reaches_the_service(self) -> None:
        """Flags map one-to-one onto the service's keyword arguments."""
        stack, w = self._wiring()
        with stack:
            result = runner.invoke(
                app,
                [
                    "add-instrument",
                    "IEGA.DE",
                    "--asset-class",
                    "fixed_income",
                    "--isin",
                    "IE00B3F81K65",
                    "--fi-subclass",
                    "government",
                    "--duration-bucket",
                    "long",
                    "--exchange",
                    "Deutsche Börse Xetra",
                    "--name",
                    "iShares Euro Govt",
                ],
            )

        assert result.exit_code == 0, result.output
        kwargs = w["service"].call_args.kwargs
        assert kwargs == {
            "yahoo_ticker": "IEGA.DE",
            "asset_class": "fixed_income",
            "isin": "IE00B3F81K65",
            "fi_subclass": "government",
            "duration_bucket": "long",
            "exchange": "Deutsche Börse Xetra",
            "name": "iShares Euro Govt",
        }

    def test_rerun_reports_the_existing_row_and_exits_zero(self) -> None:
        """A second run changes nothing visible and succeeds."""
        stack, w = self._wiring(created=False)
        with stack:
            result = runner.invoke(
                app, ["add-instrument", "VWCE.DE", "--asset-class", "equity"]
            )

        assert result.exit_code == 0, result.output
        assert "already" in result.output.lower()

    def test_service_warnings_are_shown(self) -> None:
        """Non-fatal findings reach the operator."""
        stack, _ = self._wiring(warnings=["ISIN IE1 is also carried by IBCI.AS"])
        with stack:
            result = runner.invoke(
                app, ["add-instrument", "IBCI.L", "--asset-class", "equity"]
            )

        assert result.exit_code == 0, result.output
        assert "IBCI.AS" in result.output

    @pytest.mark.parametrize(
        "flag", ["--asset-class", "--fi-subclass", "--duration-bucket"]
    )
    def test_bad_enum_value_fails_before_booting(self, flag: str) -> None:
        """Typos exit 2 with the valid choices, without touching the database."""
        with patch("app.cli._boot") as boot:
            result = runner.invoke(app, ["add-instrument", "VWCE.DE", flag, "bogus"])

        assert result.exit_code == 2
        boot.assert_not_called()
        assert "bogus" in result.output

    def test_commodity_is_an_accepted_asset_class(self) -> None:
        """The value added for gold ETCs is a valid --asset-class."""
        stack, w = self._wiring()
        with stack:
            result = runner.invoke(
                app, ["add-instrument", "EGLN.L", "--asset-class", "commodity"]
            )

        assert result.exit_code == 0, result.output
        assert w["service"].call_args.kwargs["asset_class"] == "commodity"

    def test_validation_error_exits_one_with_the_message(self) -> None:
        """An unsupported venue or empty history is actionable and writes nothing."""
        from app.services.universe.add_instrument import AddInstrumentError

        stack, w = self._wiring()
        w["service"].side_effect = AddInstrumentError("exchange code 'BTS' unsupported")
        with stack:
            result = runner.invoke(
                app, ["add-instrument", "XYZ", "--asset-class", "equity", "--pin"]
            )

        assert result.exit_code == 1
        assert "BTS" in result.output
        w["fetch"].assert_not_called()
        w["pin_repo"].assert_not_called()
        w["session"].commit.assert_not_called()

    def test_price_fetch_failure_exits_one_after_the_row_is_saved(self) -> None:
        """The row stays; the exit code tells the shell the prices are missing."""
        stack, w = self._wiring()
        w["fetch"].side_effect = lambda *a, **k: {
            "counts": {},
            "errors": ["prices: boom"],
            "skipped": [],
        }
        with stack:
            result = runner.invoke(
                app, ["add-instrument", "VWCE.DE", "--asset-class", "equity"]
            )

        assert result.exit_code == 1
        assert "prices: boom" in result.output
        w["session"].commit.assert_called_once()

    def test_other_category_errors_are_warnings_only(self) -> None:
        """A failed news or holders fetch does not fail the command."""
        stack, w = self._wiring()
        w["fetch"].side_effect = lambda *a, **k: {
            "counts": {"prices": 10},
            "errors": ["news: timeout"],
            "skipped": [],
        }
        with stack:
            result = runner.invoke(
                app, ["add-instrument", "VWCE.DE", "--asset-class", "equity"]
            )

        assert result.exit_code == 0, result.output
        assert "news: timeout" in result.output

    def test_claims_no_job_slot(self) -> None:
        """Like `daily-events --backfill`, no background_jobs row is created."""
        stack, _ = self._wiring()
        with (
            stack,
            patch(
                "app.services.jobs.background_job.BackgroundJobService"
            ) as job_service,
        ):
            result = runner.invoke(
                app, ["add-instrument", "VWCE.DE", "--asset-class", "equity"]
            )

        assert result.exit_code == 0, result.output
        job_service.assert_not_called()


_HELP_PANELS: dict[str, tuple[str, ...]] = {
    "Stack": ("setup", "start", "stop", "status", "migrate"),
    "Data": (
        "daily",
        "refetch-all",
        "universe",
        "yfinance",
        "fx",
        "fred",
        "news",
        "market-structure",
        "calendars",
        "market-summary",
        "options",
        "daily-events",
        "add-instrument",
    ),
    "Fund": ("fund",),
}


@pytest.fixture
def plain_help_output(monkeypatch: pytest.MonkeyPatch) -> None:
    """Render Typer help as 120-column plain text, whatever the host environment.

    Typer reads GITHUB_ACTIONS, FORCE_COLOR, PY_COLORS and TERMINAL_WIDTH once, at
    import, to force a terminal (ANSI around every border) and a width; CI sets the
    first, so a test that parses the panel borders must override the module values.
    """
    monkeypatch.setattr("typer.rich_utils.FORCE_TERMINAL", False)
    monkeypatch.setattr("typer.rich_utils.MAX_WIDTH", 120)
    monkeypatch.setenv("NO_COLOR", "1")
    monkeypatch.setenv("COLUMNS", "120")


class TestHelpPanelsAndBareCommand:
    """``portopt --help`` groups the commands and bare ``portopt`` says where to start."""

    @pytest.mark.criterion("REQ-ING-037")
    def test_every_command_is_in_a_panel(self) -> None:
        """Validates ``app.cli.app``: each command sits in its Stack, Data or Fund panel."""
        expected = {
            command: panel
            for panel, commands in _HELP_PANELS.items()
            for command in commands
        }

        registered = typer.main.get_command(app).commands  # type: ignore[attr-defined]
        actual = {name: command.rich_help_panel for name, command in registered.items()}

        assert actual == expected

    @pytest.mark.criterion("REQ-ING-037")
    def test_commands_are_registered_panel_by_panel_in_help_order(self) -> None:
        """Validates ``app.cli._order_commands_by_panel``: Stack, Data, Fund, each in order."""
        panels = [info.rich_help_panel for info in app.registered_commands]
        commands = typer.main.get_command(app).commands  # type: ignore[attr-defined]

        assert list(dict.fromkeys(panels)) == ["Stack", "Data", "Fund"]
        # Definition order in cli.py (migrate is defined before status), which is
        # the order the help shows; `_HELP_PANELS` only records panel membership.
        assert [(c.rich_help_panel, name) for name, c in commands.items()] == [
            *(
                ("Stack", name)
                for name in ("setup", "start", "stop", "migrate", "status")
            ),
            *(("Data", name) for name in _HELP_PANELS["Data"]),
            ("Fund", "fund"),
        ]

    @pytest.mark.criterion("REQ-ING-037")
    @pytest.mark.usefixtures("plain_help_output")
    def test_help_lists_the_panels_stack_data_fund(self) -> None:
        """Validates ``app.cli._order_commands_by_panel``: ``--help`` shows Stack first."""
        result = runner.invoke(app, ["--help"])

        headings = re.findall(r"^╭─ (\w+) ─", result.output, flags=re.MULTILINE)
        assert result.exit_code == 0, result.output
        assert [h for h in headings if h in _HELP_PANELS] == ["Stack", "Data", "Fund"]

    @pytest.mark.criterion("REQ-ING-037")
    def test_bare_portopt_says_where_to_start(self) -> None:
        """Validates ``app.cli._start_here``: bare ``portopt`` prints the start-here text."""
        with patch("app.cli._boot") as boot:
            result = runner.invoke(app, [])

        boot.assert_not_called()
        assert result.exit_code == 0, result.output
        assert "First time:   portopt setup" in result.output
        assert "Open the app: optimizer" in result.output
        assert "All commands: portopt --help" in result.output
        assert "Usage:" not in result.output

    @pytest.mark.criterion("REQ-ING-037")
    def test_a_subcommand_still_runs_after_the_callback(self) -> None:
        """Validates ``app.cli._start_here``: a subcommand runs and the callback prints nothing."""
        from app.setup import lifecycle

        with patch.object(
            lifecycle, "run_status", return_value={"db": lifecycle.STATUS_OK}
        ) as run_status:
            result = runner.invoke(app, ["status"])

        run_status.assert_called_once_with()
        assert result.exit_code == 0, result.output
        assert result.output == "db: ok\n"

    @pytest.mark.criterion("REQ-ING-037")
    @pytest.mark.usefixtures("plain_help_output")
    def test_daily_help_is_unchanged(self) -> None:
        """Validates ``app.cli.daily``: ``portopt daily --help`` still shows the command's help."""
        result = runner.invoke(app, ["daily", "--help"])

        assert result.exit_code == 0, result.output
        assert "daily pipeline" in result.output.lower()

    @pytest.mark.criterion("REQ-ING-037")
    @pytest.mark.usefixtures("plain_help_output")
    def test_help_points_to_the_optimizer_command(self) -> None:
        """Validates ``app.cli.app``: ``portopt --help`` closes with the line that names
        ``optimizer``, so the program that opens the app is findable from the help."""
        result = runner.invoke(app, ["--help"])

        assert result.exit_code == 0, result.output
        assert "Open the app: optimizer" in result.output

    @pytest.mark.criterion("REQ-ING-037")
    @pytest.mark.usefixtures("plain_help_output")
    def test_a_command_help_does_not_carry_the_epilog(self) -> None:
        """Validates ``app.cli.app``: the pointer to ``optimizer`` belongs to the top
        level help only, not to every command's own help."""
        result = runner.invoke(app, ["daily", "--help"])

        assert result.exit_code == 0, result.output
        assert "Open the app" not in result.output


def _registered_commands() -> set[str]:
    return set(typer.main.get_command(app).commands)  # type: ignore[attr-defined]


_INVOCATION = re.compile(r"app\.cli ([a-z][a-z-]*)")
_COMMAND_TOKEN = re.compile(r"[a-z][a-z-]*")


def _documented_commands(doc: Path) -> set[str]:
    """Collect the CLI commands a doc advertises, in any of the forms it uses.

    Covers ``python -m app.cli <cmd>`` invocations, ``# Data: a | b``, ``# Stack:``
    and ``# Fund:`` summary comments (``# also:`` and ``# lifecycle:`` before the
    three groups), and the backticked list under "Full CLI surface". A trailing
    parenthetical (``(there is NO ...)``) is prose, not a command list.
    """
    text = doc.read_text(encoding="utf-8")
    found = set(_INVOCATION.findall(text))
    for line in text.splitlines():
        match = re.match(
            r"#\s*(?:also|lifecycle|stack|data|fund):\s*(.+)", line, flags=re.IGNORECASE
        )
        if match:
            summary = match.group(1).split("(", 1)[0]
            found |= {
                token.strip()
                for token in summary.split("|")
                if _COMMAND_TOKEN.fullmatch(token.strip())
            }
    surface = re.search(r"Full CLI surface.*?\n\n", text, flags=re.DOTALL)
    if surface:
        found |= {
            token
            for token in re.findall(r"`([^`]+)`", surface.group(0))
            if _COMMAND_TOKEN.fullmatch(token)
        }
    return found


_DOCS = [
    pytest.param(_REPO_ROOT / "README.md", id="README.md"),
    pytest.param(_REPO_ROOT / "CLAUDE.md", id="CLAUDE.md"),
    pytest.param(_REPO_ROOT / "ingestion" / "README.md", id="ingestion-README.md"),
]


class TestCliSurfaceMatchesTooling:
    """Launch configs and docs name only commands the Typer app registers."""

    def test_vscode_launch_configs_run_only_registered_commands(self) -> None:
        raw = (_REPO_ROOT / ".vscode" / "launch.json").read_text(encoding="utf-8")
        configs = json.loads(re.sub(r"(?m)^\s*//.*$", "", raw))["configurations"]
        registered = _registered_commands()

        launched = {
            cfg["name"]: cfg["args"][0]
            for cfg in configs
            if cfg.get("module") == "app.cli"
        }

        assert launched, "launch.json no longer has any app.cli configuration"
        dead = {name: cmd for name, cmd in launched.items() if cmd not in registered}
        assert not dead, f"launch configs run unregistered CLI commands: {dead}"

    @pytest.mark.parametrize("doc", _DOCS)
    def test_docs_advertise_only_registered_commands(self, doc: Path) -> None:
        dead = _documented_commands(doc) - _registered_commands()

        assert not dead, f"{doc.name} advertises unregistered commands: {dead}"

    @pytest.mark.parametrize("doc", _DOCS)
    def test_docs_mention_every_registered_command(self, doc: Path) -> None:
        required = _registered_commands()
        if doc.parent.name == "ingestion":
            # The manual-run list drives `docker compose exec scheduler`; the
            # lifecycle commands and `fund` run on the host, not inside that container.
            required -= _LIFECYCLE_COMMANDS

        missing = required - _documented_commands(doc)

        assert not missing, f"{doc.name} never mentions CLI commands: {missing}"
