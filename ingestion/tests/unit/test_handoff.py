"""The host side of the cockpit request channel: validating and consuming a request."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from app import handoff
from app.setup import lifecycle

_NONCE = "0123456789abcdef0123456789abcdef"
_PORTFOLIO = "abcdef01-2345-4678-89ab-cdef01234567"
_ACTIONS = [
    ("stack.start", ("start",)),
    ("stack.stop", ("stop",)),
    ("stack.stop_all", ("stop", "--all")),
    ("stack.migrate", ("migrate",)),
    ("stack.setup", ("setup", "--reconfigure")),
    ("stack.status", ("status",)),
]
_VIEWS = [
    "posture",
    "deliberation",
    "decisions",
    "mandate",
    "audit",
    "performance",
    "ask",
    "brief",
    "stack",
]


def _payload(**overrides: object) -> dict[str, object]:
    payload: dict[str, object] = {
        "version": 1,
        "nonce": _NONCE,
        "action": "stack.start",
        "view": "posture",
        "portfolio": _PORTFOLIO,
    }
    payload.update(overrides)
    return payload


def _write_text(directory: Path, text: str) -> Path:
    path = directory / handoff.REQUEST_FILENAME
    path.write_text(text, encoding="utf-8")
    return path


def _write(directory: Path, **overrides: object) -> Path:
    return _write_text(directory, json.dumps(_payload(**overrides)))


def _assert_refused(directory: Path) -> None:
    assert handoff.read_request(directory, _NONCE) is None
    assert not (directory / handoff.REQUEST_FILENAME).exists()
    assert not (directory / handoff.REQUEST_FILENAME).is_symlink()


@pytest.mark.criterion("REQ-ING-041")
class TestReadRequest:
    """A request is run only when every field is exactly what the cockpit writes."""

    @pytest.mark.parametrize(("action", "argv"), _ACTIONS)
    @pytest.mark.parametrize("portfolio", [_PORTFOLIO, None])
    def test_a_valid_request_is_returned(
        self,
        tmp_path: Path,
        action: str,
        argv: tuple[str, ...],
        portfolio: str | None,
    ) -> None:
        """Validates handoff.read_request(): each fixed action, with and without a
        portfolio, comes back as written and the file is consumed."""
        _write(tmp_path, action=action, view="stack", portfolio=portfolio)

        request = handoff.read_request(tmp_path, _NONCE)

        assert request == handoff.HandoffRequest(
            action=action, view="stack", portfolio=portfolio
        )
        assert handoff.host_argv(request) == argv
        assert not (tmp_path / handoff.REQUEST_FILENAME).exists()

    @pytest.mark.parametrize("view", _VIEWS)
    def test_every_cockpit_view_is_accepted(self, tmp_path: Path, view: str) -> None:
        """Validates handoff.VIEW_KEYS: the nine cockpit view keys are the whole
        view allowlist."""
        _write(tmp_path, view=view)

        request = handoff.read_request(tmp_path, _NONCE)

        assert request is not None
        assert request.view == view

    def test_the_wrong_nonce_is_refused(self, tmp_path: Path) -> None:
        """Validates handoff.read_request(): a request left by an earlier launch
        never runs."""
        _write(tmp_path, nonce="f" * 32)

        _assert_refused(tmp_path)

    @pytest.mark.parametrize("nonce", ["", 0, None, ["x"]])
    def test_a_nonce_of_the_wrong_kind_is_refused(
        self, tmp_path: Path, nonce: object
    ) -> None:
        """Validates handoff.read_request(): only a string nonce can match the one
        issued."""
        _write(tmp_path, nonce=nonce)

        _assert_refused(tmp_path)

    def test_an_empty_expected_nonce_matches_nothing(self, tmp_path: Path) -> None:
        """Validates handoff.read_request(): a caller without a nonce cannot accept
        a request that carries an empty one."""
        _write(tmp_path, nonce="")

        assert handoff.read_request(tmp_path, "") is None
        assert not (tmp_path / handoff.REQUEST_FILENAME).exists()

    def test_a_non_ascii_nonce_is_refused_without_raising(self, tmp_path: Path) -> None:
        """Validates handoff.read_request(): a nonce that `hmac.compare_digest`
        cannot take as text, such as a lone surrogate, is a refusal and not an
        exception."""
        _write_text(
            tmp_path,
            json.dumps(_payload()).replace(_NONCE, r"\ud800é"),
        )

        _assert_refused(tmp_path)

    @pytest.mark.parametrize(
        "action", ["stack.rm", "stack.start; rm -rf ~", "start", "", 7, None, ["x"]]
    )
    def test_unknown_actions_are_refused(self, tmp_path: Path, action: object) -> None:
        """Validates handoff.HOST_ACTIONS: only the six names of the fixed table
        can run."""
        _write(tmp_path, action=action)

        _assert_refused(tmp_path)

    @pytest.mark.parametrize(
        ("field", "value"),
        [
            ("view", "../x"),
            ("view", "Posture"),
            ("view", ""),
            ("view", 3),
            ("portfolio", "not-a-uuid"),
            ("portfolio", "-" + "a" * 32),
            ("portfolio", _PORTFOLIO.upper()),
            ("portfolio", _PORTFOLIO.replace("-", "")),
            ("portfolio", "urn:uuid:" + _PORTFOLIO),
            ("portfolio", "{" + _PORTFOLIO + "}"),
            ("portfolio", _PORTFOLIO + "\n"),
            ("portfolio", 5),
            ("portfolio", ""),
        ],
    )
    def test_unknown_views_and_bad_portfolios_are_refused(
        self, tmp_path: Path, field: str, value: object
    ) -> None:
        """Validates handoff.read_request(): a view outside the nine keys and a
        portfolio that is not the canonical lowercase UUID (or null) never run."""
        _write(tmp_path, **{field: value})

        _assert_refused(tmp_path)

    @pytest.mark.parametrize(
        "text",
        [
            json.dumps(_payload(version=2)),
            json.dumps(_payload(version=True)),
            json.dumps(_payload(version=1.0)),
            json.dumps(_payload(version="1")),
            json.dumps({**_payload(), "argv": ["rm", "-rf", "~"]}),
            json.dumps({k: v for k, v in _payload().items() if k != "nonce"}),
            json.dumps({k: v for k, v in _payload().items() if k != "portfolio"}),
            json.dumps(list(_payload().values())),
            json.dumps("stack.start"),
            "null",
            "{not json",
            "",
            "[" * 4000,
        ],
    )
    def test_wrong_shapes_are_refused(self, tmp_path: Path, text: str) -> None:
        """Validates handoff.read_request(): anything but a JSON object with exactly
        the five keys and the integer version 1 is refused, undecodable files
        included."""
        _write_text(tmp_path, text)

        _assert_refused(tmp_path)

    def test_undecodable_bytes_are_refused(self, tmp_path: Path) -> None:
        """Validates handoff.read_request(): a file that is not UTF-8 is a refusal,
        not an exception."""
        (tmp_path / handoff.REQUEST_FILENAME).write_bytes(b"\xff\xfe\x00{}")

        _assert_refused(tmp_path)

    def test_an_oversized_file_is_refused(self, tmp_path: Path) -> None:
        """Validates handoff.MAX_REQUEST_BYTES on a request that is otherwise
        valid."""
        _write_text(tmp_path, json.dumps(_payload()) + " " * 5000)

        _assert_refused(tmp_path)

    def test_a_file_of_exactly_the_cap_is_read(self, tmp_path: Path) -> None:
        """Validates handoff.MAX_REQUEST_BYTES: the cap is inclusive, so 4096 bytes
        are accepted."""
        text = json.dumps(_payload())
        _write_text(tmp_path, text + " " * (handoff.MAX_REQUEST_BYTES - len(text)))

        assert handoff.read_request(tmp_path, _NONCE) is not None

    def test_a_symlink_is_refused_and_its_target_is_left_alone(
        self, tmp_path: Path
    ) -> None:
        """Validates handoff.read_request(): a link the container planted is never
        followed, it is removed itself and the host file it names is untouched."""
        target = tmp_path / "elsewhere.json"
        target.write_text(json.dumps(_payload()), encoding="utf-8")
        exports = tmp_path / "exports"
        exports.mkdir()
        link = exports / handoff.REQUEST_FILENAME
        try:
            link.symlink_to(target)
        except (OSError, NotImplementedError):
            pytest.skip("symlinks are not available on this platform")

        _assert_refused(exports)

        assert target.read_text(encoding="utf-8") == json.dumps(_payload())

    def test_a_named_pipe_is_refused_without_blocking(self, tmp_path: Path) -> None:
        """Validates handoff.read_request(): a FIFO planted under the request name
        cannot hang the supervisor, because only a regular file is read."""
        if not hasattr(os, "mkfifo"):
            pytest.skip("named pipes are not available on this platform")
        os.mkfifo(tmp_path / handoff.REQUEST_FILENAME)

        _assert_refused(tmp_path)

    def test_a_directory_under_the_request_name_runs_nothing(
        self, tmp_path: Path
    ) -> None:
        """Validates handoff.read_request(): a directory in place of the file is a
        refusal, not an exception."""
        (tmp_path / handoff.REQUEST_FILENAME).mkdir()

        assert handoff.read_request(tmp_path, _NONCE) is None

    def test_a_missing_file_returns_none(self, tmp_path: Path) -> None:
        """Validates handoff.read_request(): no request is the ordinary case and
        not an error."""
        assert handoff.read_request(tmp_path, _NONCE) is None

    def test_a_missing_directory_returns_none(self, tmp_path: Path) -> None:
        """Validates handoff.read_request(): an exports directory that does not
        exist is not an error."""
        assert handoff.read_request(tmp_path / "absent", _NONCE) is None

    def test_a_request_is_consumed_once(self, tmp_path: Path) -> None:
        """Validates handoff.read_request(): a valid request cannot be replayed."""
        _write(tmp_path)

        assert handoff.read_request(tmp_path, _NONCE) is not None
        assert handoff.read_request(tmp_path, _NONCE) is None


@pytest.mark.criterion("REQ-ING-041")
class TestDiscardRequest:
    """The supervisor can clear a request it will not read."""

    def test_the_file_is_removed(self, tmp_path: Path) -> None:
        """Validates handoff.discard_request(): a pending request is deleted."""
        path = _write(tmp_path)

        handoff.discard_request(tmp_path)

        assert not path.exists()

    def test_no_file_is_not_an_error(self, tmp_path: Path) -> None:
        """Validates handoff.discard_request(): clearing an absent request does
        nothing."""
        handoff.discard_request(tmp_path)
        handoff.discard_request(tmp_path / "absent")


@pytest.mark.criterion("REQ-ING-041")
class TestFixedTables:
    """The constants and tables the cockpit's own copy is pinned against."""

    def test_the_protocol_constants(self) -> None:
        """Validates the handoff module constants: the values both sides of the
        channel share."""
        assert handoff.HANDOFF_EXIT_STATUS == 75
        assert handoff.REQUEST_FILENAME == ".handoff-request.json"
        assert handoff.NONCE_ENV == "PORTOPT_HANDOFF_NONCE"
        assert handoff.PROTOCOL_VERSION == 1
        assert handoff.MAX_REQUEST_BYTES == 4096
        assert handoff.REQUEST_KEYS == (
            "version",
            "nonce",
            "action",
            "view",
            "portfolio",
        )
        assert frozenset(_VIEWS) == handoff.VIEW_KEYS

    @pytest.mark.parametrize(("action", "argv"), _ACTIONS)
    def test_host_argv_is_the_fixed_tuple_for_each_action(
        self, action: str, argv: tuple[str, ...]
    ) -> None:
        """Validates handoff.host_argv(): each action name maps to exactly one
        fixed argv."""
        request = handoff.HandoffRequest(action=action, view="stack", portfolio=None)

        assert handoff.host_argv(request) == argv
        assert set(handoff.HOST_ACTIONS) == {name for name, _ in _ACTIONS}

    def test_the_action_table_cannot_be_edited(self) -> None:
        """Validates handoff.HOST_ACTIONS: no caller can add an action at run
        time."""
        with pytest.raises(TypeError):
            handoff.HOST_ACTIONS["stack.rm"] = ("rm",)  # type: ignore[index]

    def test_a_nonce_is_32_hex_digits_and_fresh(self) -> None:
        """Validates handoff.new_nonce(): the format, and that two launches never
        share one."""
        first, second = handoff.new_nonce(), handoff.new_nonce()

        assert len(first) == 32
        assert int(first, 16) >= 0
        assert first == first.lower()
        assert first != second

    def test_the_exports_directory_is_the_compose_bind_mount(
        self, tmp_path: Path
    ) -> None:
        """Validates handoff.exports_directory(): the channel lives in the
        directory the fund service bind-mounts."""
        assert (
            handoff.exports_directory(tmp_path) == tmp_path / lifecycle.EXPORTS_DIRNAME
        )


@pytest.mark.criterion("REQ-ING-041")
def test_importing_the_module_does_not_import_the_stack_cli() -> None:
    """Validates app.handoff's imports: app.cli loads `.env` at import, so the
    supervisor must stay able to pin the checkout before that happens."""
    probe = (
        "import sys, app.handoff; sys.exit(0 if 'app.cli' not in sys.modules else 1)"
    )

    result = subprocess.run(  # noqa: S603 - fixed argv, no shell
        [sys.executable, "-I", "-c", probe],
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )

    assert result.returncode == 0, result.stderr
