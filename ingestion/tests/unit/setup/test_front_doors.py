"""Front-door funnel contract.

``setup.sh`` / ``setup.ps1`` / ``setup.cmd`` / ``make setup`` are razor-thin funnels:
ensure ``uv``, install the ``portopt`` CLI from the local checkout, export
``OPTIMIZER_REPO`` (so the out-of-repo tool venv can still locate the
checkout — the repo self-heal), then hand off to ``portopt setup`` with
the caller's args. These assert the funnel shape, not a live run (live smoke is C4).
"""

from __future__ import annotations

import re
import shutil
import subprocess
from pathlib import Path

import pytest

from tests.unit.setup._shell_stubs import run_front_door

_REPO_ROOT = Path(__file__).resolve().parents[4]


def _read(name: str) -> str:
    return (_REPO_ROOT / name).read_text(encoding="utf-8")


class TestSetupSh:
    """The POSIX / Git Bash front door funnels into ``portopt setup``."""

    def test_exists(self) -> None:
        """setup.sh is present at the repo root."""
        assert (_REPO_ROOT / "setup.sh").is_file()

    def test_is_lf_only(self) -> None:
        """A CRLF shebang breaks bash under Git Bash / Linux (.gitattributes forces LF)."""
        assert b"\r" not in (_REPO_ROOT / "setup.sh").read_bytes()

    def test_has_bash_shebang(self) -> None:
        """The first line is a bash shebang."""
        first = _read("setup.sh").splitlines()[0]
        assert first.startswith("#!")
        assert "bash" in first

    def test_exports_optimizer_repo(self) -> None:
        """It exports OPTIMIZER_REPO so the tool-venv code can find the checkout."""
        assert "OPTIMIZER_REPO" in _read("setup.sh")

    def test_installs_cli_from_local_checkout(self) -> None:
        """It installs the CLI from the ingestion member (which provides `portopt`).

        `--from .` (the workspace root = portopt-core) does NOT provide the `portopt`
        command; it must target ``./ingestion``.
        """
        text = _read("setup.sh")
        assert "uv tool install" in text
        assert "--from ./ingestion portopt" in text

    def test_ensures_uv(self) -> None:
        """It bootstraps uv when missing."""
        assert "astral.sh/uv/install.sh" in _read("setup.sh")

    def test_hands_off_to_portopt_setup_with_args(self) -> None:
        """It execs ``portopt setup`` forwarding the caller's args verbatim."""
        text = _read("setup.sh")
        assert "portopt setup" in text
        assert '"$@"' in text

    def test_bash_syntax_is_valid(self) -> None:
        """``bash -n`` parses the script without error."""
        bash = shutil.which("bash")
        if bash is None:
            pytest.skip("bash not available")
        result = subprocess.run(  # noqa: S603 - resolved bash path + our own script
            [bash, "-n", str(_REPO_ROOT / "setup.sh")],
            capture_output=True,
            text=True,
        )
        assert result.returncode == 0, result.stderr

    def test_finds_the_portopt_shim_when_uv_was_already_installed(
        self, tmp_path: Path
    ) -> None:
        """``uv tool install`` drops the shim in ~/.local/bin even for an old uv.

        A uv from Homebrew or a distro package sits on PATH while ~/.local/bin often
        does not, so the handoff needs that directory on PATH regardless of whether
        this run installed uv itself.
        """
        run = run_front_door("setup.sh", tmp_path, "--non-interactive")

        assert run.result.returncode == 0, run.result.stderr
        (setup,) = run.calls_to("portopt")
        assert setup[3] == "setup --non-interactive"
        assert Path(setup[2]).resolve() == _REPO_ROOT

    def test_reinstalls_the_cli_so_a_rerun_picks_up_the_updated_checkout(
        self, tmp_path: Path
    ) -> None:
        """A re-run after ``git pull`` must rebuild the tool-venv copy of the CLI.

        uv keys a directory source on pyproject.toml only and the version is a
        constant, so a plain ``uv tool install`` audits the stale snapshot and the
        wizard/lifecycle fixes in the pulled source never take effect.
        """
        run = run_front_door("setup.sh", tmp_path)

        assert run.result.returncode == 0, run.result.stderr
        (install,) = [c for c in run.calls_to("uv") if c[3].startswith("tool install")]
        assert "--reinstall" in install[3].split()

    @pytest.mark.criterion("REQ-ING-038")
    def test_overwrites_the_optimizer_link_an_old_setup_left(
        self, tmp_path: Path
    ) -> None:
        """Validates ``setup.sh``: ``uv tool install`` runs with ``--force``.

        The tool's ``optimizer`` executable collides with ``~/.local/bin/optimizer``
        while that is the symlink an older setup made, and uv refuses to replace a file
        it does not own. ``--force`` lets the reinstall take that name over.
        """
        run = run_front_door("setup.sh", tmp_path)

        assert run.result.returncode == 0, run.result.stderr
        (install,) = [c for c in run.calls_to("uv") if c[3].startswith("tool install")]
        assert "--force" in install[3].split()


class TestSetupPs1:
    """The Windows PowerShell front door funnels into ``portopt setup``."""

    def test_exists(self) -> None:
        """setup.ps1 is present at the repo root."""
        assert (_REPO_ROOT / "setup.ps1").is_file()

    def test_exports_optimizer_repo(self) -> None:
        """It sets OPTIMIZER_REPO for the tool-venv code to locate the checkout."""
        assert "OPTIMIZER_REPO" in _read("setup.ps1")

    def test_installs_cli_from_local_checkout(self) -> None:
        """It installs the CLI from the ingestion member, not PyPI."""
        text = _read("setup.ps1")
        assert "uv tool install" in text
        assert "--from ./ingestion portopt" in text

    def test_ensures_uv(self) -> None:
        """It bootstraps uv when missing."""
        assert "astral.sh/uv/install.ps1" in _read("setup.ps1")

    def test_hands_off_to_portopt_setup_with_args(self) -> None:
        """It hands off to ``portopt setup`` forwarding @args."""
        text = _read("setup.ps1")
        assert "portopt setup" in text
        assert "@args" in text

    def test_reinstalls_the_cli_so_a_rerun_picks_up_the_updated_checkout(self) -> None:
        """A plain ``uv tool install`` keeps the stale non-editable snapshot."""
        install = next(
            line
            for line in _read("setup.ps1").splitlines()
            if "uv tool install" in line
        )
        assert "--reinstall" in install.split()

    @pytest.mark.criterion("REQ-ING-038")
    def test_overwrites_the_optimizer_file_an_old_setup_left(self) -> None:
        """Validates ``setup.ps1``: ``uv tool install`` runs with ``--force`` so uv may
        replace a ``~/.local/bin/optimizer`` it did not create."""
        install = next(
            line
            for line in _read("setup.ps1").splitlines()
            if "uv tool install" in line
        )
        assert "--force" in install.split()

    def test_puts_uv_tool_bin_on_path_before_installing_the_cli(self) -> None:
        """The session sees ~/.local/bin before ``uv`` and the shim are needed.

        astral's installer only edits the registry PATH, so right after it runs the
        current session still cannot resolve ``uv`` or the ``portopt`` shim, and a
        pre-existing uv does not imply its tool bin dir is on PATH either.
        """
        text = _read("setup.ps1")
        path_export = re.search(
            r'\$env:Path\s*=\s*"\$env:USERPROFILE\\\.local\\bin;', text
        )
        assert path_export is not None
        assert path_export.start() < text.index("uv tool install")

    def test_stops_when_the_cli_install_fails(self) -> None:
        """A failed ``uv tool install`` must not fall through to a stale ``portopt``.

        ``$ErrorActionPreference = "Stop"`` does not turn a native command's non-zero
        exit into an exception, so the exit code has to be checked explicitly.
        """
        text = _read("setup.ps1")
        assert re.search(
            r"^uv tool install[^\n]*\n(?:#[^\n]*\n)*if \(\$LASTEXITCODE -ne 0\) \{ exit \$LASTEXITCODE \}",
            text,
            re.MULTILINE,
        )

    def test_puts_uv_tool_dir_on_session_path_before_using_uv(self) -> None:
        """A freshly bootstrapped uv is callable in the same session.

        Astral's installer only writes the registry PATH, so without a session
        ``$env:Path`` prepend the very next ``uv tool install`` is "not recognized".
        """
        text = _read("setup.ps1")
        prepend = re.search(
            r"^\$env:Path\s*=\s*\"\$env:USERPROFILE\\\.local\\bin;",
            text,
            re.MULTILINE,
        )
        install = re.search(r"^uv tool install", text, re.MULTILINE)
        assert prepend is not None, "setup.ps1 never prepends ~/.local/bin to $env:Path"
        assert install is not None
        assert prepend.start() < install.start()


class TestSetupCmd:
    """The Windows cmd.exe front door funnels into ``portopt setup``."""

    def test_exists(self) -> None:
        """setup.cmd is present at the repo root."""
        assert (_REPO_ROOT / "setup.cmd").is_file()

    def test_exports_optimizer_repo(self) -> None:
        """It sets OPTIMIZER_REPO for the tool-venv code to locate the checkout."""
        assert "OPTIMIZER_REPO" in _read("setup.cmd")

    def test_installs_cli_from_local_checkout(self) -> None:
        """It installs the CLI from the ingestion member, not PyPI."""
        text = _read("setup.cmd")
        assert "uv tool install" in text
        assert "--from ./ingestion portopt" in text

    def test_hands_off_to_portopt_setup_with_args(self) -> None:
        """It hands off to ``portopt setup`` forwarding %* (all args)."""
        text = _read("setup.cmd")
        assert "portopt setup" in text
        assert "%*" in text

    def test_reinstalls_the_cli_so_a_rerun_picks_up_the_updated_checkout(self) -> None:
        """A plain ``uv tool install`` keeps the stale non-editable snapshot."""
        install = next(
            line
            for line in _read("setup.cmd").splitlines()
            if "uv tool install" in line
        )
        assert "--reinstall" in install.split()

    @pytest.mark.criterion("REQ-ING-038")
    def test_overwrites_the_optimizer_file_an_old_setup_left(self) -> None:
        """Validates ``setup.cmd``: ``uv tool install`` runs with ``--force`` so uv may
        replace a ``~/.local/bin/optimizer`` it did not create."""
        install = next(
            line
            for line in _read("setup.cmd").splitlines()
            if "uv tool install" in line
        )
        assert "--force" in install.split()

    def test_puts_uv_tool_bin_on_path_before_installing_the_cli(self) -> None:
        """The session sees ~/.local/bin before ``uv`` and the shim are needed.

        astral's installer only edits the registry PATH, so right after it runs the
        current cmd.exe still cannot resolve ``uv`` or the ``portopt`` shim, and a
        pre-existing uv does not imply its tool bin dir is on PATH either.
        """
        text = _read("setup.cmd")
        path_export = re.search(
            r'set "PATH=%USERPROFILE%\\\.local\\bin;%PATH%"', text, re.IGNORECASE
        )
        assert path_export is not None
        assert path_export.start() < text.index("uv tool install")

    def test_puts_uv_tool_dir_on_session_path_before_using_uv(self) -> None:
        """A freshly bootstrapped uv is callable in the same cmd session.

        The installer runs in a child powershell, which cannot change this
        process's PATH, so the parent must prepend ``%USERPROFILE%\\.local\\bin`` itself.
        """
        text = _read("setup.cmd")
        prepend = re.search(
            r'^set "PATH=%USERPROFILE%\\\.local\\bin;%PATH%"',
            text,
            re.MULTILINE | re.IGNORECASE,
        )
        install = re.search(r"^uv tool install", text, re.MULTILINE)
        assert prepend is not None, "setup.cmd never prepends ~/.local/bin to PATH"
        assert install is not None
        assert prepend.start() < install.start()


class TestMakefileSetup:
    """``make setup`` reaches the wizard via the thin front door."""

    def test_has_setup_target(self) -> None:
        """A ``setup`` target exists."""
        assert "\nsetup:" in _read("Makefile")

    def test_setup_invokes_the_front_door(self) -> None:
        """The target delegates to setup.sh rather than duplicating logic."""
        assert "./setup.sh" in _read("Makefile")

    def test_setup_is_phony(self) -> None:
        """``setup`` is declared .PHONY (it produces no file named setup)."""
        phony = next(
            line for line in _read("Makefile").splitlines() if line.startswith(".PHONY")
        )
        assert "setup" in phony.split()
