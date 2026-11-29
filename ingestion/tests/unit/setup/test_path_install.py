"""PATH step of ``portopt setup``: record the checkout, clean up, keep PATH right.

``optimizer`` is a console script of the ``portopt`` tool, so setup no longer installs
a launcher. What is left is recording the checkout the command starts from, removing
the symlink (POSIX) or ``.cmd`` copy (Windows) an older setup put in ``~/.local/bin``,
and putting that directory on the User PATH via ``userpath``. Every test works in
``tmp_path`` (the real ``~/.local/bin`` is never touched). The symlink tests skip where
the filesystem grants no symlink privilege (Windows without Developer Mode).
"""

from __future__ import annotations

from pathlib import Path

import pytest

from app.setup import path_install


@pytest.fixture
def stub_userpath(monkeypatch: pytest.MonkeyPatch) -> dict:
    """Stub userpath + config persistence so no real PATH/config edit runs.

    Records ``append()`` locations and the ``repo_path`` ``persist_repo_path`` saves,
    keeping the suite hermetic against the developer's real ``~/.portopt/config.toml``.
    """
    calls: dict = {"appended": [], "repo_saved": None}
    monkeypatch.setattr(path_install.userpath, "in_current_path", lambda loc: False)
    monkeypatch.setattr(path_install.userpath, "in_new_path", lambda loc: False)
    monkeypatch.setattr(
        path_install.userpath,
        "append",
        lambda loc, app_name=None: bool(calls["appended"].append(loc)) or True,
    )
    monkeypatch.setattr(
        path_install.config_file,
        "update_config",
        lambda updates, **kw: calls.update(repo_saved=dict(updates)),
    )
    return calls


def _symlinks_supported(tmp_path: Path) -> bool:
    probe = tmp_path / "_probe"
    try:
        probe.symlink_to(tmp_path)
    except (OSError, NotImplementedError):
        return False
    probe.unlink()
    return True


@pytest.fixture
def bin_dir(tmp_path: Path) -> Path:
    """An empty stand-in for ``~/.local/bin``."""
    target = tmp_path / "bin"
    target.mkdir()
    return target


def _require_symlinks(tmp_path: Path) -> None:
    if not _symlinks_supported(tmp_path):
        pytest.skip("filesystem has no symlink privilege")


# --- remove_legacy_launcher ----------------------------------------------------


@pytest.mark.criterion("REQ-ING-038")
@pytest.mark.parametrize("script_exists", [True, False], ids=["existing", "dangling"])
def test_a_link_to_the_removed_script_is_removed(
    tmp_path: Path, bin_dir: Path, script_exists: bool
) -> None:
    """Validates ``path_install.remove_legacy_launcher``: the symlink an old setup
    made at ``bin_dir/optimizer`` (pointing at the repo's ``scripts/optimizer``) goes,
    whether or not the script is still there, and is reported."""
    _require_symlinks(tmp_path)
    script = tmp_path / "repo" / "scripts" / "optimizer"
    if script_exists:
        script.parent.mkdir(parents=True)
        script.write_text("#!/usr/bin/env bash\n", encoding="utf-8")
    link = bin_dir / "optimizer"
    link.symlink_to(script)

    removed = path_install.remove_legacy_launcher(bin_dir)

    assert removed == [link]
    assert not link.is_symlink()
    assert script.exists() is script_exists


@pytest.mark.criterion("REQ-ING-038")
def test_a_relative_link_to_the_removed_script_is_removed(
    tmp_path: Path, bin_dir: Path
) -> None:
    """Validates ``path_install.remove_legacy_launcher`` judges the link's own text,
    so a relative target that ends in ``scripts/optimizer`` counts too."""
    _require_symlinks(tmp_path)
    link = bin_dir / "optimizer"
    link.symlink_to(Path("..") / "repo" / "scripts" / "optimizer")

    assert path_install.remove_legacy_launcher(bin_dir) == [link]


@pytest.mark.criterion("REQ-ING-038")
def test_a_link_to_anything_else_is_left_alone(tmp_path: Path, bin_dir: Path) -> None:
    """Validates ``path_install.remove_legacy_launcher`` never touches the uv tool's
    own ``optimizer`` link (it points into ``tools/portopt/bin``)."""
    _require_symlinks(tmp_path)
    tool_exe = tmp_path / "tools" / "portopt" / "bin" / "optimizer"
    tool_exe.parent.mkdir(parents=True)
    tool_exe.write_text("#!/usr/bin/python\n", encoding="utf-8")
    link = bin_dir / "optimizer"
    link.symlink_to(tool_exe)

    assert path_install.remove_legacy_launcher(bin_dir) == []
    assert link.is_symlink()
    assert link.resolve() == tool_exe.resolve()


@pytest.mark.criterion("REQ-ING-038")
def test_a_link_whose_name_only_ends_alike_is_left_alone(
    tmp_path: Path, bin_dir: Path
) -> None:
    """Validates ``path_install.remove_legacy_launcher`` compares whole path
    components: ``myscripts/optimizer`` is not ``scripts/optimizer``."""
    _require_symlinks(tmp_path)
    link = bin_dir / "optimizer"
    link.symlink_to(tmp_path / "myscripts" / "optimizer")

    assert path_install.remove_legacy_launcher(bin_dir) == []
    assert link.is_symlink()


@pytest.mark.criterion("REQ-ING-038")
def test_a_regular_file_named_optimizer_is_left_alone(bin_dir: Path) -> None:
    """Validates ``path_install.remove_legacy_launcher`` only removes a symlink at
    ``bin_dir/optimizer``, never a regular file the user put there."""
    script = bin_dir / "optimizer"
    script.write_text("#!/bin/sh\n# scripts/optimizer\n", encoding="utf-8")

    assert path_install.remove_legacy_launcher(bin_dir) == []
    assert script.is_file()


@pytest.mark.criterion("REQ-ING-038")
def test_the_old_cmd_copy_is_removed_but_a_foreign_one_is_not(
    tmp_path: Path, bin_dir: Path
) -> None:
    """Validates ``path_install.remove_legacy_launcher``: an ``optimizer.cmd`` that
    runs ``scripts\\optimizer`` (the old Windows copy) is removed; one without that
    text stays."""
    old = bin_dir / "optimizer.cmd"
    old.write_bytes(
        b'@echo off\r\n"%BASH_EXE%" "C:\\Users\\Zo\xe9\\optimizer\\scripts\\optimizer" %*\r\n'
    )
    assert path_install.remove_legacy_launcher(bin_dir) == [old]
    assert not old.exists()

    foreign = bin_dir / "optimizer.cmd"
    foreign.write_text("@echo off\r\necho my own wrapper\r\n", encoding="ascii")
    assert path_install.remove_legacy_launcher(bin_dir) == []
    assert foreign.is_file()


@pytest.mark.criterion("REQ-ING-038")
def test_nothing_to_remove_is_not_an_error(bin_dir: Path, tmp_path: Path) -> None:
    """Validates ``path_install.remove_legacy_launcher`` returns an empty list, and
    does not raise, for an empty bin directory and for one that does not exist."""
    assert path_install.remove_legacy_launcher(bin_dir) == []
    assert path_install.remove_legacy_launcher(tmp_path / "absent") == []


@pytest.mark.criterion("REQ-ING-038")
def test_both_leftovers_are_removed_in_one_call(tmp_path: Path, bin_dir: Path) -> None:
    """Validates ``path_install.remove_legacy_launcher`` returns every path it removed,
    the link first and the ``.cmd`` second."""
    _require_symlinks(tmp_path)
    link = bin_dir / "optimizer"
    link.symlink_to(tmp_path / "repo" / "scripts" / "optimizer")
    cmd = bin_dir / "optimizer.cmd"
    cmd.write_bytes(b'"%BASH_EXE%" "%OPTIMIZER_REPO%\\scripts\\optimizer" %*\r\n')

    assert path_install.remove_legacy_launcher(bin_dir) == [link, cmd]


@pytest.mark.criterion("REQ-ING-038")
def test_remove_legacy_launcher_defaults_to_the_local_bin_directory(
    tmp_path: Path, bin_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Validates ``path_install.remove_legacy_launcher`` cleans ``~/.local/bin`` (the
    module's ``_BIN_DIR``) when no directory is given."""
    monkeypatch.setattr(path_install, "_BIN_DIR", bin_dir)
    old = bin_dir / "optimizer.cmd"
    old.write_bytes(b'"%OPTIMIZER_REPO%\\scripts\\optimizer" %*\r\n')

    assert path_install.remove_legacy_launcher() == [old]


# --- ensure_bin_dir_on_path ----------------------------------------------------


@pytest.mark.criterion("REQ-ING-038")
def test_ensure_bin_dir_on_path_appends_when_absent(
    tmp_path: Path, stub_userpath: dict
) -> None:
    """Validates ``path_install.ensure_bin_dir_on_path``: userpath.append runs with
    the bin dir when it is not already on PATH."""
    path_install.ensure_bin_dir_on_path(tmp_path)
    assert stub_userpath["appended"] == [str(tmp_path)]


@pytest.mark.criterion("REQ-ING-038")
def test_ensure_bin_dir_on_path_defaults_to_the_local_bin_directory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, stub_userpath: dict
) -> None:
    """Validates ``path_install.ensure_bin_dir_on_path`` puts ``~/.local/bin`` (the
    module's ``_BIN_DIR``) on PATH when no directory is given."""
    monkeypatch.setattr(path_install, "_BIN_DIR", tmp_path)
    path_install.ensure_bin_dir_on_path()
    assert stub_userpath["appended"] == [str(tmp_path)]


@pytest.mark.criterion("REQ-ING-038")
def test_ensure_bin_dir_on_path_skips_when_present(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, stub_userpath: dict
) -> None:
    """Validates ``path_install.ensure_bin_dir_on_path``: an already-resolvable bin dir
    short-circuits without touching PATH."""
    monkeypatch.setattr(path_install.userpath, "in_current_path", lambda loc: True)
    path_install.ensure_bin_dir_on_path(tmp_path)
    assert stub_userpath["appended"] == []


@pytest.mark.criterion("REQ-ING-038")
def test_ensure_bin_dir_on_path_wraps_oserror_as_pathinstallerror(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, stub_userpath: dict
) -> None:
    """Validates ``path_install.ensure_bin_dir_on_path``: a PATH-write failure
    surfaces as PathInstallError, not a raw OSError."""

    def boom(loc, app_name=None):
        raise OSError("cannot write PATH")

    monkeypatch.setattr(path_install.userpath, "append", boom)
    with pytest.raises(path_install.PathInstallError):
        path_install.ensure_bin_dir_on_path(tmp_path)


@pytest.mark.criterion("REQ-ING-038")
def test_ensure_bin_dir_on_path_wraps_non_oserror_as_pathinstallerror(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, stub_userpath: dict
) -> None:
    """Validates ``path_install.ensure_bin_dir_on_path``: a non-OSError from userpath
    (e.g. a UnicodeDecodeError from a malformed Windows PATH) is still wrapped, so the
    wizard's best-effort catch keeps setup non-fatal."""

    def boom(loc):
        raise UnicodeDecodeError("utf-8", b"", 0, 1, "bad PATH")

    monkeypatch.setattr(path_install.userpath, "in_current_path", boom)
    with pytest.raises(path_install.PathInstallError):
        path_install.ensure_bin_dir_on_path(tmp_path)


@pytest.mark.criterion("REQ-ING-038")
def test_ensure_bin_dir_on_path_warns_when_append_fails(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    stub_userpath: dict,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Validates ``path_install.ensure_bin_dir_on_path``: a userpath.append that
    returns False warns instead of failing silently."""
    monkeypatch.setattr(
        path_install.userpath, "append", lambda loc, app_name=None: False
    )
    with caplog.at_level("WARNING"):
        path_install.ensure_bin_dir_on_path(tmp_path)
    assert "PATH" in caplog.text


# --- persist_repo_path ---------------------------------------------------------


@pytest.mark.criterion("REQ-ING-038")
def test_persist_repo_path_records_the_checkout(
    tmp_path: Path, stub_userpath: dict
) -> None:
    """Validates ``path_install.persist_repo_path`` writes the checkout as the config
    ``repo_path`` the ``optimizer`` command finds the checkout from."""
    path_install.persist_repo_path(tmp_path)
    assert stub_userpath["repo_saved"] == {"repo_path": str(tmp_path)}


@pytest.mark.criterion("REQ-ING-038")
def test_persist_repo_path_records_an_absolute_path(
    tmp_path: Path, stub_userpath: dict, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Validates ``path_install.persist_repo_path``: a relative checkout (setup run with
    ``OPTIMIZER_REPO=.``) is recorded as the absolute path, because the ``optimizer``
    command reads it back from another working directory."""
    monkeypatch.chdir(tmp_path)

    path_install.persist_repo_path(Path("."))

    assert stub_userpath["repo_saved"] == {"repo_path": str(Path.cwd())}


@pytest.mark.criterion("REQ-ING-038")
@pytest.mark.parametrize("error", [OSError("read-only home"), ValueError("bad key")])
def test_persist_repo_path_failure_is_a_logged_warning(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    error: Exception,
) -> None:
    """Validates ``path_install.persist_repo_path``: a config-write failure is logged
    and swallowed, so it never fails the setup that called it."""

    def boom(updates, **kw):
        raise error

    monkeypatch.setattr(path_install.config_file, "update_config", boom)
    with caplog.at_level("WARNING"):
        path_install.persist_repo_path(tmp_path)
    assert "repo_path" in caplog.text


# --- repo resolution self-heal ------------------------------------------------


@pytest.fixture
def _no_repo_env(monkeypatch: pytest.MonkeyPatch) -> None:
    """Clear OPTIMIZER_REPO + the real config so resolution is deterministic."""
    monkeypatch.delenv("OPTIMIZER_REPO", raising=False)
    monkeypatch.setattr(path_install.config_file, "load_config", lambda **kw: {})


def test_resolve_repo_prefers_explicit_arg(tmp_path: Path, _no_repo_env: None) -> None:
    """An explicit repo argument wins over env, config, and __file__."""
    assert path_install.resolve_repo(tmp_path) == tmp_path


def test_resolve_repo_uses_env_when_it_holds_a_repo(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, _no_repo_env: None
) -> None:
    """OPTIMIZER_REPO is used when it points at a directory holding docker-compose.yml."""
    (tmp_path / "docker-compose.yml").write_text("x", encoding="utf-8")
    monkeypatch.setenv("OPTIMIZER_REPO", str(tmp_path))
    assert path_install.resolve_repo() == tmp_path


def test_resolve_repo_ignores_env_without_compose_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, _no_repo_env: None
) -> None:
    """A stale OPTIMIZER_REPO (no compose file) is ignored, not trusted blindly."""
    monkeypatch.setenv("OPTIMIZER_REPO", str(tmp_path))
    monkeypatch.chdir(tmp_path)  # cwd-walk must find no checkout here
    assert path_install.resolve_repo() == path_install._repo_root()


def test_resolve_repo_falls_back_to_config_repo_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """With no env and a cwd outside any checkout, a valid config ``repo_path``
    self-heals a moved/relocated repo."""
    monkeypatch.delenv("OPTIMIZER_REPO", raising=False)
    monkeypatch.chdir(tmp_path)
    repo = tmp_path / "clone"
    repo.mkdir()
    (repo / "docker-compose.yml").write_text("x", encoding="utf-8")
    monkeypatch.setattr(
        path_install.config_file, "load_config", lambda **kw: {"repo_path": str(repo)}
    )
    assert path_install.resolve_repo() == repo


def test_resolve_repo_final_fallback_is_file_root(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, _no_repo_env: None
) -> None:
    """With nothing set and cwd outside a checkout, resolution falls back to the
    __file__-derived repo root."""
    monkeypatch.chdir(tmp_path)
    assert path_install.resolve_repo() == path_install._repo_root()


def test_resolve_repo_walks_up_from_cwd(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, _no_repo_env: None
) -> None:
    """With no env/config, a cwd inside a checkout is discovered by walking up to it."""
    repo = tmp_path / "checkout"
    (repo / "sub").mkdir(parents=True)
    (repo / "docker-compose.yml").write_text("x", encoding="utf-8")
    monkeypatch.chdir(repo / "sub")
    assert path_install.resolve_repo() == repo


def test_resolve_repo_prefers_the_cwd_checkout_over_config(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, _no_repo_env: None
) -> None:
    """Two valid checkouts: the one the operator is standing in wins over the persisted
    ``repo_path``, so a worktree run does not silently drive the other checkout."""
    configured = tmp_path / "configured"
    configured.mkdir()
    (configured / "docker-compose.yml").write_text("x", encoding="utf-8")
    here = tmp_path / "worktree"
    (here / "sub").mkdir(parents=True)
    (here / "docker-compose.yml").write_text("x", encoding="utf-8")
    monkeypatch.setattr(
        path_install.config_file,
        "load_config",
        lambda **kw: {"repo_path": str(configured)},
    )
    monkeypatch.chdir(here / "sub")
    assert path_install.resolve_repo() == here


def test_resolve_repo_prefers_env_over_the_cwd_checkout(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, _no_repo_env: None
) -> None:
    """An explicit OPTIMIZER_REPO still outranks wherever the operator happens to be."""
    pinned = tmp_path / "pinned"
    pinned.mkdir()
    (pinned / "docker-compose.yml").write_text("x", encoding="utf-8")
    here = tmp_path / "worktree"
    here.mkdir()
    (here / "docker-compose.yml").write_text("x", encoding="utf-8")
    monkeypatch.setenv("OPTIMIZER_REPO", str(pinned))
    monkeypatch.chdir(here)
    assert path_install.resolve_repo() == pinned
