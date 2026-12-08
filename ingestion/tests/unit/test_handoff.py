"""The host side of the cockpit request channel: validating and consuming a request."""

from __future__ import annotations

import concurrent.futures
import json
import logging
import os
import subprocess
import sys
import tempfile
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
    "data",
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


_LOGGER = "app.handoff"


def _records(caplog: pytest.LogCaptureFixture) -> list[logging.LogRecord]:
    return [record for record in caplog.records if record.name == _LOGGER]


def _unlink_error_name() -> str:
    """Name the exception this platform raises when unlinking a directory."""
    probe = Path(tempfile.mkdtemp())
    try:
        probe.unlink()
    except OSError as exc:
        return type(exc).__name__
    finally:
        probe.rmdir()
    raise AssertionError("unlinking a directory succeeded")


def _write_text(directory: Path, text: str) -> Path:
    path = directory / handoff.REQUEST_FILENAME
    path.write_text(text, encoding="utf-8")
    return path


def _write(directory: Path, **overrides: object) -> Path:
    return _write_text(directory, json.dumps(_payload(**overrides)))


def _write_sized(directory: Path, size: int) -> Path:
    """Write a valid request padded with trailing spaces to exactly ``size`` bytes."""
    text = json.dumps(_payload())
    return _write_text(directory, text + " " * (size - len(text)))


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
            pytest.param("[" * handoff.MAX_REQUEST_BYTES, id="unclosed-array-at-cap"),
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
        _write_sized(tmp_path, 2 * handoff.MAX_REQUEST_BYTES)

        _assert_refused(tmp_path)

    def test_a_file_one_byte_over_the_cap_is_refused(self, tmp_path: Path) -> None:
        """Validates handoff.MAX_REQUEST_BYTES: the first size over the cap is
        refused although the request is otherwise valid."""
        _write_sized(tmp_path, handoff.MAX_REQUEST_BYTES + 1)

        _assert_refused(tmp_path)

    def test_a_file_of_exactly_the_cap_is_read(self, tmp_path: Path) -> None:
        """Validates handoff.MAX_REQUEST_BYTES: the cap is inclusive, so a file of
        exactly that size is accepted."""
        _write_sized(tmp_path, handoff.MAX_REQUEST_BYTES)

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
        """Validates handoff.discard_request(): a pending request is deleted and the
        call reports that none is left."""
        path = _write(tmp_path)

        assert handoff.discard_request(tmp_path) is True

        assert not path.exists()

    def test_no_file_is_not_an_error(
        self, tmp_path: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        """Validates handoff.discard_request(): clearing an absent request does
        nothing, reports success and logs nothing."""
        with caplog.at_level(logging.DEBUG, logger=_LOGGER):
            assert handoff.discard_request(tmp_path) is True
            assert handoff.discard_request(tmp_path / "absent") is True

        assert _records(caplog) == []

    def test_a_file_that_cannot_be_removed_is_reported(
        self, tmp_path: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        """Validates handoff.discard_request(): a directory planted under the request
        name cannot be unlinked, which is reported as False and logged, not
        raised."""
        (tmp_path / handoff.REQUEST_FILENAME).mkdir()

        with caplog.at_level(logging.DEBUG, logger=_LOGGER):
            assert handoff.discard_request(tmp_path) is False

        assert [r.getMessage() for r in _records(caplog)] == [
            f"could not remove the cockpit request file ({_unlink_error_name()})"
        ]


@pytest.mark.criterion("REQ-ING-041")
class TestARequestThatCannotBeRemoved:
    """A request whose file stays behind must not be returned for a second run."""

    def test_a_valid_request_is_refused_when_its_file_cannot_be_removed(
        self, tmp_path: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        """Validates handoff.read_request(): a valid request is not returned when the
        unlink fails, because the next call would return it again."""
        path = _write(tmp_path)

        def refuse(self: Path, *args: object, **kwargs: object) -> None:
            raise PermissionError(f"leak-canary {self}")

        with (
            caplog.at_level(logging.DEBUG, logger=_LOGGER),
            pytest.MonkeyPatch.context() as patch,
        ):
            patch.setattr(Path, "unlink", refuse)
            assert handoff.read_request(tmp_path, _NONCE) is None

        assert path.exists()
        assert [r.getMessage() for r in _records(caplog)] == [
            "could not remove the cockpit request file (PermissionError)",
            "cockpit request refused: the request file could not be removed, "
            "so it is not run",
        ]
        assert "leak-canary" not in caplog.text


@pytest.mark.criterion("REQ-ING-041")
class TestRefusalsAreLogged:
    """Each refusal leaves one line with a fixed reason and none of the file."""

    @pytest.mark.parametrize(
        ("overrides", "reason"),
        [
            ({"nonce": "e" * 32}, "the request's nonce is not the one issued"),
            ({"action": "leak-canary-action"}, "the request's action is not in"),
            ({"version": 2}, "the request's protocol version is not the host's (1)"),
            ({"view": "leak-canary-view"}, "the request's view is not a cockpit view"),
            (
                {"portfolio": "leak-canary-portfolio"},
                "the request's portfolio is not a canonical UUID or null",
            ),
        ],
        ids=["nonce", "action", "version", "view", "portfolio"],
    )
    def test_a_refused_field_is_named_and_never_quoted(
        self,
        tmp_path: Path,
        caplog: pytest.LogCaptureFixture,
        overrides: dict[str, object],
        reason: str,
    ) -> None:
        """Validates handoff.read_request(): a wrong nonce, action, version, view or
        portfolio is logged once as a warning that names the field, and the log
        never holds the expected nonce, the one in the file or any other value from
        the file."""
        _write(tmp_path, **overrides)

        with caplog.at_level(logging.DEBUG, logger=_LOGGER):
            assert handoff.read_request(tmp_path, _NONCE) is None

        (record,) = _records(caplog)
        assert record.levelno == logging.WARNING
        assert record.getMessage().startswith("cockpit request refused: ")
        assert reason in record.getMessage()
        for secret in (_NONCE, "e" * 32, "leak-canary"):
            assert secret not in caplog.text

    @pytest.mark.parametrize(
        ("text", "reason"),
        [
            (json.dumps({**_payload(), "argv": ["x"]}), "exactly the expected keys"),
            ("{not json", "not valid UTF-8 JSON"),
            ("[]", "exactly the expected keys"),
        ],
        ids=["extra-key", "invalid-json", "not-an-object"],
    )
    def test_a_malformed_file_is_logged(
        self,
        tmp_path: Path,
        caplog: pytest.LogCaptureFixture,
        text: str,
        reason: str,
    ) -> None:
        """Validates handoff.read_request(): a file of the wrong shape or that is not
        JSON is logged with its reason."""
        _write_text(tmp_path, text)

        with caplog.at_level(logging.DEBUG, logger=_LOGGER):
            assert handoff.read_request(tmp_path, _NONCE) is None

        (record,) = _records(caplog)
        assert reason in record.getMessage()

    def test_an_oversized_file_is_logged(
        self, tmp_path: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        """Validates handoff.read_request(): a file over the cap is logged as too
        large."""
        _write_sized(tmp_path, handoff.MAX_REQUEST_BYTES + 1)

        with caplog.at_level(logging.DEBUG, logger=_LOGGER):
            assert handoff.read_request(tmp_path, _NONCE) is None

        (record,) = _records(caplog)
        assert "larger than the size cap" in record.getMessage()

    def test_a_directory_under_the_request_name_is_logged_twice(
        self, tmp_path: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        """Validates handoff.read_request(): a planted directory is refused as not a
        regular file and its failed removal is logged too, so the channel never goes
        dead without a trace."""
        (tmp_path / handoff.REQUEST_FILENAME).mkdir()

        with caplog.at_level(logging.DEBUG, logger=_LOGGER):
            assert handoff.read_request(tmp_path, _NONCE) is None

        messages = [r.getMessage() for r in _records(caplog)]
        assert messages == [
            "cockpit request refused: the request path is not a regular file",
            f"could not remove the cockpit request file ({_unlink_error_name()})",
        ]

    def test_an_unreadable_file_is_logged_without_its_error_text(
        self, tmp_path: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        """Validates handoff.read_request(): an OSError while opening the file is a
        refusal that names only the exception class, not its message."""
        _write(tmp_path)

        def deny(*args: object, **kwargs: object) -> int:
            raise PermissionError("leak-canary")

        with caplog.at_level(logging.DEBUG, logger=_LOGGER):
            with pytest.MonkeyPatch.context() as patch:
                patch.setattr(handoff.os, "open", deny)
                assert handoff.read_request(tmp_path, _NONCE) is None

        (record,) = _records(caplog)
        assert record.getMessage() == (
            "cockpit request refused: the request file could not be read "
            "(PermissionError)"
        )
        assert not (tmp_path / handoff.REQUEST_FILENAME).exists()

    def test_a_valid_request_and_a_missing_file_log_nothing(
        self, tmp_path: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        """Validates handoff.read_request(): the ordinary outcomes, a request that
        runs and no request at all, are silent."""
        with caplog.at_level(logging.DEBUG, logger=_LOGGER):
            assert handoff.read_request(tmp_path, _NONCE) is None
            _write(tmp_path)
            assert handoff.read_request(tmp_path, _NONCE) is not None

        assert _records(caplog) == []


@pytest.mark.criterion("REQ-ING-041")
class TestTheDescriptorIsAlwaysClosed:
    """A container that races the supervisor must not leak its descriptors."""

    @pytest.mark.skipif(os.name == "nt", reason="a directory cannot be opened here")
    def test_a_directory_swapped_in_after_the_check_is_closed(
        self, tmp_path: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        """Validates handoff.read_request(): when the path passes the lstat check
        and then opens as a directory, the descriptor is refused and closed rather
        than left to a failed `os.fdopen`."""
        _write(tmp_path)
        opened: list[int] = []
        closed: list[int] = []
        real_open, real_close = os.open, os.close

        def open_a_directory(path: object, flags: int, *args: object) -> int:
            descriptor = real_open(tmp_path, os.O_RDONLY)
            opened.append(descriptor)
            return descriptor

        def record_close(descriptor: int) -> None:
            closed.append(descriptor)
            real_close(descriptor)

        with caplog.at_level(logging.DEBUG, logger=_LOGGER):
            with pytest.MonkeyPatch.context() as patch:
                patch.setattr(handoff.os, "open", open_a_directory)
                patch.setattr(handoff.os, "close", record_close)
                assert handoff.read_request(tmp_path, _NONCE) is None

        assert len(opened) == 1
        assert closed == opened
        (record,) = _records(caplog)
        assert "not a regular file" in record.getMessage()


@pytest.mark.criterion("REQ-ING-041")
class TestRequestFormat:
    """The request format and the tables the cockpit's own copy is pinned against."""

    def test_the_request_format_constants(self) -> None:
        """Validates the handoff request format: version, keys, size cap and view
        keys."""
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


@pytest.mark.criterion("REQ-ING-042")
class TestChannelConstants:
    """The host half of the constants both sides of the channel are pinned equal on."""

    def test_the_channel_constants(self) -> None:
        """Validates the handoff channel constants: the exit status, file name and
        nonce variable both sides of the channel share."""
        assert handoff.HANDOFF_EXIT_STATUS == 75
        assert handoff.REQUEST_FILENAME == ".handoff-request.json"
        assert handoff.NONCE_ENV == "PORTOPT_HANDOFF_NONCE"


@pytest.mark.criterion("REQ-ING-041")
class TestLaunchHelpers:
    """The nonce issued for a launch and the directory its request is read from."""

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


class _FakeChild:
    """A stand-in for a ``Popen`` child: ``wait`` follows a script, and any attempt to
    end the child early is recorded."""

    def __init__(self, outcomes: list[int | BaseException]) -> None:
        self._outcomes = outcomes
        self.waits = 0
        self.ended_early: list[str] = []

    def wait(self) -> int:
        """Return the next scripted status, or raise the next scripted interrupt."""
        self.waits += 1
        outcome = self._outcomes.pop(0)
        if isinstance(outcome, BaseException):
            raise outcome
        return outcome

    def kill(self) -> None:
        """Record a kill."""
        self.ended_early.append("kill")

    def terminate(self) -> None:
        """Record a terminate."""
        self.ended_early.append("terminate")

    def send_signal(self, signal: int) -> None:
        """Record a signal sent to the child."""
        self.ended_early.append(f"signal {signal}")


class _RecordedPopen:
    """A stand-in for ``subprocess.Popen`` that records how it was called."""

    def __init__(self) -> None:
        self.outcomes: list[int | BaseException] = [0]
        self.calls: list[tuple[list[str], dict[str, object]]] = []
        self.children: list[_FakeChild] = []

    def __call__(self, args: list[str], **kwargs: object) -> _FakeChild:
        self.calls.append((args, kwargs))
        child = _FakeChild(self.outcomes)
        self.children.append(child)
        return child


@pytest.fixture
def recorded_popen(monkeypatch: pytest.MonkeyPatch) -> _RecordedPopen:
    """Replace ``subprocess.Popen`` so that no command is started."""
    recorded = _RecordedPopen()
    monkeypatch.setattr(subprocess, "Popen", recorded)
    return recorded


@pytest.mark.criterion("REQ-ING-043")
class TestRunHostAction:
    """A request's fixed argument list runs as a ``portopt`` command in the terminal."""

    @pytest.mark.parametrize("argv", [("start",), ("stop", "--all", "--force")])
    def test_it_runs_the_stack_cli_module_without_a_shell(
        self, recorded_popen: _RecordedPopen, argv: tuple[str, ...]
    ) -> None:
        """Validates handoff.run_host_action: the child is this interpreter running
        `app.cli` with exactly the given arguments, as a list that no shell reads."""
        handoff.run_host_action(argv)

        ((args, kwargs),) = recorded_popen.calls
        assert args == [sys.executable, "-m", "app.cli", *argv]
        assert "shell" not in kwargs

    def test_the_child_keeps_the_terminal(self, recorded_popen: _RecordedPopen) -> None:
        """Validates handoff.run_host_action: stdin, stdout and stderr are neither
        redirected nor captured, so a prompt or progress display of the command reaches
        the person."""
        handoff.run_host_action(("migrate",))

        ((_, kwargs),) = recorded_popen.calls
        assert {"stdin", "stdout", "stderr"}.isdisjoint(kwargs)

    @pytest.mark.parametrize("status", [0, 1, 2])
    def test_it_returns_the_exit_status_of_the_command(
        self, recorded_popen: _RecordedPopen, status: int
    ) -> None:
        """Validates handoff.run_host_action: the status of the command is returned
        as it is, whatever it is."""
        recorded_popen.outcomes = [status]

        assert handoff.run_host_action(("status",)) == status

    @pytest.mark.parametrize(
        "child_status", [0, 1, -2], ids=["clean", "failed", "sigint"]
    )
    def test_ctrl_c_waits_for_the_child_to_finish_and_returns_130(
        self, recorded_popen: _RecordedPopen, child_status: int
    ) -> None:
        """Validates handoff.run_host_action: an interrupt makes the supervisor wait
        again for the command instead of ending it, so that `portopt migrate` can
        restart the daemons it stopped and remove its partial dump; the result is the
        shell's status for an interrupt, whatever the command ended with."""
        recorded_popen.outcomes = [KeyboardInterrupt(), child_status]

        assert handoff.run_host_action(("migrate",)) == 130

        (child,) = recorded_popen.children
        assert child.waits == 2
        assert child.ended_early == []

    def test_every_further_ctrl_c_is_waited_through_as_well(
        self, recorded_popen: _RecordedPopen
    ) -> None:
        """Validates handoff.run_host_action: a second and third Ctrl-C while the
        command cleans up do not end it either."""
        recorded_popen.outcomes = [
            KeyboardInterrupt(),
            KeyboardInterrupt(),
            KeyboardInterrupt(),
            1,
        ]

        assert handoff.run_host_action(("migrate",)) == 130

        (child,) = recorded_popen.children
        assert child.waits == 4
        assert child.ended_early == []


@pytest.mark.criterion("REQ-ING-043")
class TestForcedHostActions:
    """A refused stop is run again from a fixed table entry, never from an argv the
    supervisor builds."""

    @pytest.mark.parametrize(
        ("action", "forced"),
        [
            ("stack.stop", ("stop", "--force")),
            ("stack.stop_all", ("stop", "--all", "--force")),
        ],
    )
    def test_a_stop_has_a_forced_table_entry(
        self, action: str, forced: tuple[str, ...]
    ) -> None:
        """Validates handoff.forced_host_argv(): each stop action maps to one fixed
        argv, the entry of the same name in the host table with `--force` added."""
        request = handoff.HandoffRequest(action=action, view="stack", portfolio=None)

        assert handoff.forced_host_argv(request) == forced
        assert forced == (*handoff.host_argv(request), "--force")

    @pytest.mark.parametrize(
        "action",
        ["stack.start", "stack.migrate", "stack.setup", "stack.status"],
    )
    def test_any_other_action_has_no_forced_variant(self, action: str) -> None:
        """Validates handoff.forced_host_argv(): only a stop can be run again with
        `--force`; every other action of the table has no forced entry."""
        request = handoff.HandoffRequest(action=action, view="stack", portfolio=None)

        assert handoff.forced_host_argv(request) is None

    def test_the_forced_table_names_the_stop_actions_and_cannot_be_edited(
        self,
    ) -> None:
        """Validates handoff.FORCED_HOST_ACTIONS and STOP_ACTIONS: the forced entries
        belong to the two stop actions of the host table, and no caller can add one at
        run time."""
        stops = {"stack.stop", "stack.stop_all"}
        assert set(handoff.FORCED_HOST_ACTIONS) == stops
        assert stops == handoff.STOP_ACTIONS
        assert set(handoff.HOST_ACTIONS) >= stops
        with pytest.raises(TypeError):
            handoff.FORCED_HOST_ACTIONS["stack.start"] = ("start",)  # type: ignore[index]


@pytest.mark.criterion("REQ-ING-043")
class TestActionGroups:
    """The groups of actions the supervisor treats alike belong to the fixed table."""

    def test_the_migrate_and_start_groups_are_entries_of_the_host_table(self) -> None:
        """Validates handoff.MIGRATE_ACTION and START_ACTIONS: the action that is
        followed by a start, and the three actions that are meant to leave the fund
        engine running, are names of the host table."""
        assert handoff.HOST_ACTIONS[handoff.MIGRATE_ACTION] == ("migrate",)
        started = {"stack.setup", "stack.start", "stack.migrate"}
        assert started == handoff.START_ACTIONS
        assert set(handoff.HOST_ACTIONS) >= handoff.START_ACTIONS


@pytest.mark.criterion("REQ-ING-043")
def test_the_real_child_runs_the_stack_cli(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capfd: pytest.CaptureFixture[str],
) -> None:
    """Validates handoff.run_host_action: the interpreter and module it starts really
    run the stack CLI, so a wrong module path or interpreter cannot pass the tests
    that stand in for `subprocess.run`."""
    # The child imports app.cli, which loads a `.env` from the working directory and
    # reads the person's home: neither may be the real ones.
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("USERPROFILE", str(tmp_path))
    monkeypatch.delenv("OPTIMIZER_REPO", raising=False)
    monkeypatch.chdir(tmp_path)

    # A hung child would otherwise hang the suite; the thread lets the wait end.
    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
        status = pool.submit(handoff.run_host_action, ["--help"]).result(timeout=120)

    assert status == 0
    assert "Usage" in capfd.readouterr().out


@pytest.mark.criterion("REQ-ING-035")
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
