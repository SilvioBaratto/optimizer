"""The unit suite must never edit the developer's real ``~/.local/bin`` or shell files.

``path_install.remove_legacy_launcher`` deletes the old ``optimizer`` link from
``~/.local/bin`` and ``path_install.ensure_bin_dir_on_path`` appends that directory to
the shell startup files (the Windows User PATH on Windows) through ``userpath``. A
wizard test that forgets to patch either one would change the real machine it runs on.
The autouse ``_no_real_home_path_edits`` fixture in ``tests/unit/conftest.py`` prevents
that; these tests pin what it promises.
"""

from __future__ import annotations

from pathlib import Path

import pytest
import userpath

from app.setup import path_install

# Captured at import, before any fixture patches the module: what the suite must never
# call from a test that did not ask for it.
_REAL_USERPATH_CALLS = {
    "append": userpath.append,
    "in_current_path": userpath.in_current_path,
    "in_new_path": userpath.in_new_path,
}


def _real_bin_dir() -> Path:
    return (Path.home() / ".local" / "bin").resolve()


@pytest.mark.criterion("REQ-ING-038")
def test_the_default_bin_directory_is_a_throwaway_one(
    tmp_path_factory: pytest.TempPathFactory,
) -> None:
    """Validates ``path_install._BIN_DIR``: without a patch it is not the real
    ``~/.local/bin`` but a directory under the test session's temporary tree."""
    default = path_install._BIN_DIR.resolve()

    assert default != _real_bin_dir()
    assert default.is_relative_to(tmp_path_factory.getbasetemp().resolve())


@pytest.mark.criterion("REQ-ING-038")
def test_the_default_launcher_cleanup_acts_on_the_throwaway_directory() -> None:
    """Validates ``path_install.remove_legacy_launcher``: called with no directory it
    cleans the throwaway default, so a wizard test that does not patch it deletes
    nothing of the developer's."""
    # Checked before anything is planted: without the guard this test would write into
    # the real bin directory.
    assert path_install._BIN_DIR.resolve() != _real_bin_dir()
    link = path_install._BIN_DIR / "optimizer"
    try:
        link.symlink_to(Path("checkout") / "scripts" / "optimizer")
    except (OSError, NotImplementedError):
        pytest.skip("filesystem has no symlink privilege")

    assert path_install.remove_legacy_launcher() == [link]
    assert not link.is_symlink()


@pytest.mark.criterion("REQ-ING-038")
def test_the_userpath_calls_are_inert_by_default() -> None:
    """Validates ``path_install.ensure_bin_dir_on_path``: the ``userpath`` functions it
    reaches are not the real ones, so a call with no patch edits no shell startup file
    and no User PATH."""
    for name, real in _REAL_USERPATH_CALLS.items():
        assert getattr(userpath, name) is not real, name

    path_install.ensure_bin_dir_on_path()
