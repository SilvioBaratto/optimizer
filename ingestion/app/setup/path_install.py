"""Find the checkout and keep the ``portopt`` tool reachable from the user's PATH.

``optimizer`` is a console script of the ``portopt`` tool, so setup installs no launcher
of its own. What this module still does: find the checkout the commands start from
(``resolve_repo`` / ``locate_repo``), record it for a run from outside any checkout
(``persist_repo_path``), put ``~/.local/bin`` on the User PATH through ``userpath``
(never ``setx``, which truncates PATH at 1024 chars; ``ensure_bin_dir_on_path``), and
clean up the symlink (POSIX) or ``.cmd`` copy (Windows) that an older setup left there
(``remove_legacy_launcher``).
"""

from __future__ import annotations

import logging
import os
from pathlib import Path, PurePosixPath

import userpath

from app.setup import config_file

_logger = logging.getLogger(__name__)

_BIN_DIR = Path.home() / ".local" / "bin"

# What an older setup left in the bin directory. It is recognised by the script it ran,
# never by its name alone: the tool's own `optimizer` link sits at the same path. The
# `.cmd` marker is the same script path in Windows form, so the two checks stay in step.
_LEGACY_LINK_NAME = "optimizer"
_LEGACY_CMD_NAME = "optimizer.cmd"
_LEGACY_SCRIPT_PARTS = ("scripts", "optimizer")
_LEGACY_CMD_MARKER = "\\".join(_LEGACY_SCRIPT_PARTS).encode()

# The env var the front doors (setup.sh/.ps1/.cmd) export so an out-of-repo tool-venv
# install of `portopt` (uv tool install --from .) can still locate the checkout.
_REPO_ENV = "OPTIMIZER_REPO"


class PathInstallError(RuntimeError):
    """Raised when the tool's bin directory cannot be put on the user's PATH."""


def _repo_root() -> Path:
    """Return the repo root (path_install.py -> setup -> app -> ingestion -> root)."""
    return Path(__file__).resolve().parents[3]


def is_repo(path: Path) -> bool:
    """Whether ``path`` is an optimizer checkout (it owns ``docker-compose.yml``)."""
    return (path / "docker-compose.yml").is_file()


def resolve_repo(repo: Path | None = None) -> Path:
    """Locate the repo checkout, in precedence order.

    ``uv tool install --from .`` installs ``portopt`` into an out-of-repo tool venv,
    so ``_repo_root()`` (derived from ``__file__``) no longer points at the checkout.
    Resolution therefore prefers, in order: an explicit ``repo`` argument, the
    ``OPTIMIZER_REPO`` env the front doors export, the current directory or one of
    its parents (a direct ``portopt`` run from inside a checkout, so a worktree is
    never overridden by the other checkout recorded in config), the ``repo_path``
    persisted to ``~/.portopt/config.toml`` (the moved-repo self-heal, for a run from
    outside any checkout), then the ``__file__`` root (correct only for an in-repo
    editable install).

    Args:
        repo: An explicit checkout path that short-circuits resolution.

    Returns:
        The best available repo root; falls back to the ``__file__``-derived root.
    """
    if repo is not None:
        return repo
    env = os.environ.get(_REPO_ENV)
    if env and is_repo(Path(env)):
        return Path(env)
    cwd = Path.cwd()
    for base in (cwd, *cwd.parents):
        if is_repo(base):
            return base
    configured = config_file.load_config().get("repo_path")
    if configured and is_repo(Path(str(configured))):
        return Path(str(configured))
    return _repo_root()


def locate_repo() -> Path | None:
    """Return the checkout that owns ``docker-compose.yml``, or ``None`` without one.

    Unlike ``resolve_repo`` this never hands back a path that has no compose file: the
    ``__file__``-derived fallback points into site-packages for a ``uv tool install``
    with no clone, where compose can only fail with "no configuration file provided".
    """
    repo = resolve_repo()
    return repo if is_repo(repo) else None


def persist_repo_path(repo: Path) -> None:
    """Record ``repo`` as config ``repo_path`` so ``optimizer`` finds it from anywhere.

    Best-effort: a config-write failure is logged and swallowed, because the caller is
    a setup step that must not fail over it.

    Args:
        repo: The checkout to remember; a path that holds ``docker-compose.yml``.
    """
    try:
        # Absolute: the `optimizer` command reads it back from whatever directory it
        # is typed in, where a relative path (`OPTIMIZER_REPO=.`) names nothing.
        config_file.update_config({"repo_path": str(repo.absolute())})
    except (OSError, ValueError) as exc:
        _logger.warning("Could not persist repo_path to config: %s", exc)


def remove_legacy_launcher(bin_dir: Path | None = None) -> list[Path]:
    r"""Remove the ``optimizer`` launcher an older setup put in ``bin_dir``.

    An old setup linked ``bin_dir/optimizer`` at the repo's ``scripts/optimizer``
    (POSIX) or copied ``scripts\optimizer.cmd`` to ``bin_dir/optimizer.cmd`` with the
    repo path baked in (Windows). Both are replaced by the tool's own ``optimizer``
    executable, and the stale link would otherwise stop uv from creating it. A link is
    judged by its target *text* (not resolved, so a dangling link still counts), and
    anything else stays: the uv tool's own link, a regular file, a foreign ``.cmd``.

    Args:
        bin_dir: Directory to clean; defaults to ``~/.local/bin``.

    Returns:
        The paths that were removed, in the order they were removed (empty when
        nothing was left over, including when ``bin_dir`` does not exist).

    Raises:
        OSError: If a leftover cannot be read or deleted (for example no permission).
    """
    target_dir = bin_dir or _BIN_DIR
    removed: list[Path] = []
    link = target_dir / _LEGACY_LINK_NAME
    if _is_legacy_link(link):
        link.unlink()
        removed.append(link)
    cmd = target_dir / _LEGACY_CMD_NAME
    if _is_legacy_cmd(cmd):
        cmd.unlink()
        removed.append(cmd)
    return removed


def _is_legacy_link(path: Path) -> bool:
    """Whether ``path`` is a symlink whose target text ends in ``scripts/optimizer``."""
    if not path.is_symlink():
        return False
    # Compared as text with both separators: a link made under Git Bash on Windows may
    # hold backslashes, and a dangling link cannot be resolved at all.
    target = PurePosixPath(str(path.readlink()).replace("\\", "/"))
    return target.parts[-len(_LEGACY_SCRIPT_PARTS) :] == _LEGACY_SCRIPT_PARTS


def _is_legacy_cmd(path: Path) -> bool:
    r"""Whether ``path`` is a regular file that runs ``scripts\optimizer``."""
    if path.is_symlink() or not path.is_file():
        return False
    # Bytes, not text: cmd.exe wrote the baked repo path in the console code page, so
    # the file is not valid UTF-8 for a non-ASCII checkout, but the marker is ASCII.
    return _LEGACY_CMD_MARKER in path.read_bytes()


def ensure_bin_dir_on_path(bin_dir: Path | None = None) -> None:
    """Add ``bin_dir`` to the User PATH via userpath unless it already resolves.

    A userpath.append that reports failure (returns falsey) is a warning, not an
    error: the tool is still installed and the user can add the directory manually.

    Args:
        bin_dir: Directory to put on PATH; defaults to ``~/.local/bin``, where uv
            places the tool's executables.

    Raises:
        PathInstallError: If userpath fails. Callers treat this as non-fatal.
    """
    location = str(bin_dir or _BIN_DIR)
    try:
        if userpath.in_current_path(location) or userpath.in_new_path(location):
            return
        added = userpath.append(location, "optimizer")
    except Exception as exc:
        # Deliberately broad: userpath can raise beyond OSError (e.g. UnicodeDecodeError
        # on a malformed Windows PATH value), and this is the last, non-critical setup
        # step, so any failure must degrade to a warning at the call site.
        raise PathInstallError(str(exc)) from exc
    if not added:
        _logger.warning(
            "Could not add %s to PATH automatically; add it to PATH manually.",
            location,
        )
