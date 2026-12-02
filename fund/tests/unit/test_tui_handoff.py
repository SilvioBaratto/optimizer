"""The cockpit side of the request channel: recording a host request atomically."""

from __future__ import annotations

import json
import logging
import os
import subprocess
import sys
import uuid
from pathlib import Path

import pytest

from fund.tui import handoff

_NONCE = "0123456789abcdef0123456789abcdef"
_PORTFOLIO = uuid.UUID("abcdef01-2345-4678-89ab-cdef01234567")


@pytest.fixture(autouse=True)
def launch_nonce(monkeypatch: pytest.MonkeyPatch) -> None:
    """Give every test the environment of a cockpit that ``optimizer`` launched."""
    monkeypatch.setenv(handoff.NONCE_ENV, _NONCE)


@pytest.fixture
def exports(tmp_path: Path) -> Path:
    """An empty exports directory; ``tmp_path`` itself holds other fixtures' files."""
    directory = tmp_path / "exports"
    directory.mkdir()
    return directory


def _request_file(directory: Path) -> Path:
    return directory / handoff.REQUEST_FILENAME


def _refuse(*_args: object, **_kwargs: object) -> None:
    raise PermissionError("refused")


@pytest.mark.criterion("REQ-ING-042")
@pytest.mark.parametrize("portfolio", [_PORTFOLIO, None])
def test_writes_exactly_the_five_keys_with_the_launch_nonce(
    exports: Path, portfolio: uuid.UUID | None
) -> None:
    """Validates handoff.write_request(): the file carries the five request keys,
    the nonce of this launch and a canonical portfolio or null, owner-only."""
    handoff.write_request(exports, "stack.migrate", "stack", portfolio)

    written = json.loads(_request_file(exports).read_text(encoding="utf-8"))
    assert tuple(written) == handoff.REQUEST_KEYS
    assert written == {
        "version": 1,
        "nonce": _NONCE,
        "action": "stack.migrate",
        "view": "stack",
        "portfolio": None if portfolio is None else str(portfolio),
    }
    if os.name == "posix":
        assert _request_file(exports).stat().st_mode & 0o777 == 0o600


@pytest.mark.criterion("REQ-ING-042")
def test_the_write_is_atomic(exports: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Validates handoff.write_request(): the request appears by one rename, leaves
    no temporary file, and a failed rename leaves nothing behind."""
    handoff.write_request(exports, "stack.start", "posture", None)
    assert [entry.name for entry in exports.iterdir()] == [handoff.REQUEST_FILENAME]

    _request_file(exports).unlink()
    monkeypatch.setattr(os, "replace", _refuse)
    with pytest.raises(PermissionError):
        handoff.write_request(exports, "stack.start", "posture", None)
    assert list(exports.iterdir()) == []


@pytest.mark.criterion("REQ-ING-042")
def test_a_failed_cleanup_is_logged_and_does_not_hide_the_write_error(
    exports: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Validates handoff.write_request(): when the temporary file cannot be removed
    after a failed rename, the rename error still surfaces and the log names only the
    exception class."""
    monkeypatch.setattr(os, "replace", _refuse)
    monkeypatch.setattr(Path, "unlink", _refuse)
    caplog.set_level(logging.WARNING, logger=handoff.__name__)

    with pytest.raises(PermissionError, match="refused"):
        handoff.write_request(exports, "stack.start", "posture", None)

    messages = [record.getMessage() for record in caplog.records]
    assert len(messages) == 1
    assert "PermissionError" in messages[0]
    assert _NONCE not in messages[0]
    assert str(exports) not in messages[0]


@pytest.mark.criterion("REQ-ING-042")
@pytest.mark.parametrize("action", ["", "stack.start; rm -rf ~", "stack.reboot"])
def test_an_unknown_action_is_refused(exports: Path, action: str) -> None:
    """Validates handoff.write_request(): only the six fixed host actions can be
    requested, and a refused action writes nothing."""
    with pytest.raises(ValueError, match="action"):
        handoff.write_request(exports, action, "stack", None)

    assert list(exports.iterdir()) == []


def _view_for_request_of(exports: Path, size: int) -> str:
    """Return a view key that makes the written request exactly ``size`` bytes."""
    handoff.write_request(exports, "stack.start", "", None)
    request_file = _request_file(exports)
    bare = request_file.stat().st_size
    request_file.unlink()
    return "v" * (size - bare)


@pytest.mark.criterion("REQ-ING-042")
def test_a_request_of_exactly_the_size_cap_is_written(exports: Path) -> None:
    """Validates handoff.MAX_REQUEST_BYTES: a request of exactly the cap, which the
    host still accepts, is written."""
    view = _view_for_request_of(exports, handoff.MAX_REQUEST_BYTES)

    handoff.write_request(exports, "stack.start", view, None)

    assert _request_file(exports).stat().st_size == handoff.MAX_REQUEST_BYTES


@pytest.mark.criterion("REQ-ING-042")
def test_a_request_one_byte_over_the_size_cap_is_refused(exports: Path) -> None:
    """Validates handoff.MAX_REQUEST_BYTES: a request one byte over the cap raises
    and writes nothing, instead of leaving a file the host discards."""
    view = _view_for_request_of(exports, handoff.MAX_REQUEST_BYTES + 1)

    with pytest.raises(ValueError, match="larger"):
        handoff.write_request(exports, "stack.start", view, None)

    assert list(exports.iterdir()) == []


@pytest.mark.criterion("REQ-ING-042")
@pytest.mark.parametrize("name", sorted(handoff.HOST_ACTION_NAMES))
def test_every_fixed_action_can_be_requested(exports: Path, name: str) -> None:
    """Validates handoff.HOST_ACTION_NAMES: each fixed action name is accepted."""
    handoff.write_request(exports, name, "stack", None)

    written = json.loads(_request_file(exports).read_text(encoding="utf-8"))
    assert written["action"] == name


@pytest.mark.criterion("REQ-ING-042")
@pytest.mark.parametrize(
    "nonce",
    [
        None,
        "",
        "0123456789abcdef",
        _NONCE + "0",
        "g" * 32,
        _NONCE.upper(),
        _NONCE + "\n",
    ],
    ids=["unset", "empty", "short", "long", "not-hex", "uppercase", "newline"],
)
def test_without_a_nonce_nothing_is_written(
    exports: Path, monkeypatch: pytest.MonkeyPatch, nonce: str | None
) -> None:
    """Validates handoff.launched_by_optimizer(): a cockpit that optimizer did not
    launch, or that holds a malformed nonce, records no request."""
    if nonce is None:
        monkeypatch.delenv(handoff.NONCE_ENV)
    else:
        monkeypatch.setenv(handoff.NONCE_ENV, nonce)

    assert handoff.launched_by_optimizer() is False
    with pytest.raises(handoff.HandoffUnavailable):
        handoff.write_request(exports, "stack.start", "posture", None)
    assert list(exports.iterdir()) == []


@pytest.mark.criterion("REQ-ING-042")
def test_a_launch_nonce_is_recognised() -> None:
    """Validates handoff.launched_by_optimizer(): 32 lowercase hex digits in the
    environment mean optimizer launched this cockpit."""
    assert handoff.launched_by_optimizer() is True


@pytest.mark.criterion("REQ-ING-042")
def test_importing_the_module_is_light() -> None:
    """Validates fund.tui.handoff: importing it pulls no Textual, agent stack or
    optimizer, so the import guard on fund.tui.app keeps holding."""
    code = (
        "import sys, fund.tui.handoff; "
        "heavy = [name for name in ('textual', 'deepagents', 'langgraph', 'optimizer') "
        "if name in sys.modules]; "
        "assert not heavy, heavy; "
        "print('ok')"
    )
    result = subprocess.run(  # noqa: S603 — fixed argv, our own interpreter
        [sys.executable, "-I", "-c", code],
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    assert "ok" in result.stdout
