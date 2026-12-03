"""The cockpit's Data view: it lists the ingestion jobs and starts them off-screen.

Each test runs under Textual's headless pilot over an empty SQLite database. A launch
writes one pending ``data_request:<name>`` row through ``apply_action("data_job")``,
which the scheduler's poller picks up; no scheduler runs here, so a request stays
pending. The cockpit is launched the way ``optimizer`` launches it unless a test says
otherwise, because a Data key must work either way.
"""

from __future__ import annotations

import threading
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace

import pytest
from _fund_fakes import threaded_sqlite_engine
from langgraph.checkpoint.memory import MemorySaver
from langgraph.store.memory import InMemoryStore
from portopt_db.data_jobs import DATA_JOB_NAMES, DataJobError, get_job
from portopt_db.models import BackgroundJob, HumanAuditLog
from portopt_db.repositories.jobs import DataJobRequestRepository
from portopt_db.resilience import BreakerConfig, DbCircuitBreaker
from sqlalchemy import select
from sqlalchemy.exc import DisconnectionError
from sqlalchemy.orm import sessionmaker
from textual.widgets import (
    Button,
    ContentSwitcher,
    DataTable,
    Input,
    Label,
    ListItem,
    ListView,
    Static,
)

from fund import observe
from fund.tui import app as tui_app
from fund.tui import handoff, screens
from fund.tui._mixins.dbgate import DB_WRITE_ACTIONS
from fund.tui._mixins.flight import _ACTION_BUSY
from fund.tui.app import ShellApp, resolve_view
from fund.tui.screens import ConfirmScreen, DataJobFormScreen, form_arguments
from fund.tui.views import VIEW_SPECS, DataView, ShellView

_SIZE = (120, 40)
_WIDE = (220, 40)
_NONCE = "0123456789abcdef0123456789abcdef"
_NOW = datetime(2026, 12, 2, 12, 0, tzinfo=UTC)
_TABLE = "#data-jobs"
_VIEW = "#view-data"
_ACTIONS = ("data_launch", "data_add_instrument")
_REQUEST_PREFIX = "data_request:"
_BREAKER_FAILURES = 2
_LONG_RUN_LINE = "A first full run of daily or yfinance can take many hours."
_LONG_RUN_JOBS = frozenset({"daily", "refetch-all", "yfinance"})
_WORKERS_HINT = "blank = the scheduler's default"
_SEPARATOR = " | "


@pytest.fixture(autouse=True)
def exports(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Path:
    """Launch every test as ``optimizer`` launches the cockpit, exports under tmp."""
    directory = tmp_path / "exports"
    monkeypatch.setenv(handoff.NONCE_ENV, _NONCE)
    monkeypatch.setenv("FUND_EXPORT_DIR", str(directory))
    return directory


@pytest.fixture
def shell_env(tmp_path):
    """An empty isolated SQLite and in-memory LangGraph handles for the shell."""
    engine = threaded_sqlite_engine(tmp_path / "data.db")
    session_local = sessionmaker(bind=engine, autoflush=False, expire_on_commit=False)

    @contextmanager
    def get_session():
        """Yield a session on the shared engine, closed on exit."""
        session = session_local()
        try:
            yield session
        finally:
            session.close()

    yield SimpleNamespace(
        get_session=get_session,
        persistence=SimpleNamespace(
            saver=MemorySaver(), store=InMemoryStore(), pool=None
        ),
    )
    engine.dispose()


def _make_shell(env, **kwargs) -> ShellApp:
    """Build a shell on the Data view; a long poll interval keeps timer ticks away."""
    kwargs.setdefault("initial_view", "data")
    return ShellApp(
        kwargs.pop("portfolio_id", None),
        session_factory=env.get_session,
        persistence=env.persistence,
        model_factory=lambda: None,
        poll_interval=30.0,
        **kwargs,
    )


def _seed_slot(
    env,
    slot: str,
    *,
    status: str,
    current: int = 0,
    total: int = 0,
    finished_at: datetime | None = None,
) -> None:
    with env.get_session() as session:
        session.add(
            BackgroundJob(
                job_type=slot,
                status=status,
                current=current,
                total=total,
                started_at=_NOW,
                finished_at=finished_at,
            )
        )
        session.commit()


def _seed_request(
    env,
    name: str,
    *,
    finished: tuple[bool, str] | None = None,
) -> None:
    """Queue a request; when ``finished`` is given, end it as ``(ok, message)``."""
    with env.get_session() as session:
        repository = DataJobRequestRepository(session)
        request_id = repository.submit(name, {}, requested_by="test")
        if finished is not None:
            ok, message = finished
            repository.finish(request_id, ok=ok, message=message, now=_NOW)
        session.commit()


def _requests(env, name: str | None = None) -> list[BackgroundJob]:
    prefix = _REQUEST_PREFIX if name is None else f"{_REQUEST_PREFIX}{name}"
    with env.get_session() as session:
        return list(
            session.scalars(
                select(BackgroundJob)
                .where(BackgroundJob.job_type.startswith(prefix))
                .order_by(BackgroundJob.started_at)
            )
        )


def _audit_rows(env) -> list[HumanAuditLog]:
    with env.get_session() as session:
        return list(
            session.scalars(
                select(HumanAuditLog).where(HumanAuditLog.action == "data_job")
            )
        )


def _select(app: ShellApp, name: str) -> None:
    """Put the Data table's cursor on the row of job ``name``."""
    app.query_one(_TABLE, DataTable).move_cursor(row=DATA_JOB_NAMES.index(name))


def _view(app: ShellApp) -> DataView:
    view = app.query_one(_VIEW, ShellView)
    assert isinstance(view, DataView)
    return view


def _cells(view: DataView) -> dict[str, list[str]]:
    """The mirrored rows, split into their four cells and keyed by job name."""
    return {
        line.split(_SEPARATOR)[0]: line.split(_SEPARATOR) for line in view.rows_text
    }


def _screen_lines(app: ShellApp) -> list[str]:
    """The text the compositor paints, one string per terminal row."""
    return [strip.text for strip in app.screen._compositor.render_strips()]


async def _press(app: ShellApp, pilot, button_id: str) -> None:
    """Press a button of the dialog on screen and let the app settle."""
    await pilot.pause()
    app.screen.query_one(button_id, Button).press()
    await pilot.pause()


async def _settle(app: ShellApp, pilot) -> None:
    """Wait for the request worker to finish and its status line to land."""
    await app.workers.wait_for_complete()
    await pilot.pause()


async def _launch(app: ShellApp, pilot, name: str) -> None:
    """Select ``name`` and press ``l``."""
    await pilot.pause()
    _select(app, name)
    await pilot.press("l")
    await pilot.pause()


def _open_breaker() -> DbCircuitBreaker:
    breaker = DbCircuitBreaker(
        BreakerConfig(failure_threshold=_BREAKER_FAILURES, reset_timeout_s=3600.0)
    )
    for _ in range(_BREAKER_FAILURES):
        breaker.record_failure(DisconnectionError("server closed the connection"))
    return breaker


# --- the view ---------------------------------------------------------------


@pytest.mark.criterion("REQ-ING-053")
@pytest.mark.asyncio
@pytest.mark.parametrize(("size", "label"), [(_SIZE, "Data"), ((60, 40), "Da")])
async def test_the_sidebar_lists_ten_views_and_the_rail_label_is_da(
    shell_env, size, label
) -> None:
    """Validates VIEW_SPECS and RAIL_LABELS: Data is the ninth of ten sidebar entries,
    just before Stack, shown as Data on a wide terminal and as Da on the narrow rail."""
    app = _make_shell(shell_env, initial_view="posture")
    async with app.run_test(size=size) as pilot:
        await pilot.pause()
        items = list(app.query_one("#sidebar", ListView).query(ListItem))

        assert len(items) == 10
        assert [item.id for item in items[-2:]] == ["nav-data", "nav-stack"]
        assert str(items[-2].query_one(Label).render()) == label
    assert [key for key, _title in VIEW_SPECS][-2:] == ["data", "stack"]


@pytest.mark.criterion("REQ-ING-053")
@pytest.mark.asyncio
async def test_the_view_lists_the_thirteen_jobs(shell_env) -> None:
    """Validates DataView.refresh_view: one row per job in CLI order under the four
    columns, a running yfinance_fetch row reads 40/200 with a dot and a label, and a
    failed request shows its message."""
    _seed_slot(shell_env, "yfinance_fetch", status="running", current=40, total=200)
    _seed_request(shell_env, "fx", finished=(False, "exited with status 1"))
    app = _make_shell(shell_env)
    async with app.run_test(size=_WIDE) as pilot:
        await pilot.pause()
        view = _view(app)
        table = app.query_one(_TABLE, DataTable)

        assert [str(column.label) for column in table.columns.values()] == [
            "Job",
            "Last run",
            "Progress",
            "Request",
        ]
        assert table.row_count == 13
        rows = _cells(view)
        assert list(rows) == list(DATA_JOB_NAMES)
        assert rows["yfinance"][1:3] == ["● running", "40/200"]
        assert rows["fx"][3] == "○ failed: exited with status 1"
        assert rows["daily"] == ["daily", "—", "—", "—"]
        painted = _screen_lines(app)
        assert any("yfinance" in row and "● running" in row for row in painted)
        assert any("○ failed: exited with status 1" in row for row in painted)


@pytest.mark.criterion("REQ-ING-053")
@pytest.mark.asyncio
async def test_a_finished_run_shows_when_it_ended_and_a_pending_request_shows_a_dot(
    shell_env,
) -> None:
    """Validates DataView.refresh_view: a completed slot row names its finish time in
    UTC, and a pending request reads as an open dot plus the word pending."""
    _seed_slot(
        shell_env,
        "fred_fetch",
        status="completed",
        current=9,
        total=9,
        finished_at=_NOW,
    )
    _seed_request(shell_env, "news")
    app = _make_shell(shell_env)
    async with app.run_test(size=_SIZE) as pilot:
        await pilot.pause()
        rows = _cells(_view(app))

        assert rows["fred"][1:3] == ["● completed 2026-12-02 12:00 UTC", "9/9"]
        assert rows["news"][3] == "○ pending"


@pytest.mark.criterion("REQ-ING-053")
@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("finished", "shown"),
    [
        pytest.param((True, "completed"), "● completed", id="status-word-only"),
        pytest.param(
            (True, "finished; see the rows of its steps"),
            "● completed: finished; see the rows of its steps",
            id="message-that-adds-to-completed",
        ),
        pytest.param(
            (False, "exited with status 1"),
            "○ failed: exited with status 1",
            id="failed-with-its-message",
        ),
        pytest.param((False, "failed"), "○ failed", id="failed-saying-only-failed"),
    ],
)
async def test_a_request_shows_its_message_only_when_it_adds_to_the_status(
    shell_env, finished: tuple[bool, str], shown: str
) -> None:
    """Validates DataView.refresh_view: the stored message follows the status only
    when it says something the status word does not, so a plain completed request
    reads ``● completed`` and not ``● completed: completed``."""
    _seed_request(shell_env, "daily", finished=finished)
    app = _make_shell(shell_env)
    async with app.run_test(size=_WIDE) as pilot:
        await pilot.pause()

        assert _cells(_view(app))["daily"][3] == shown


@pytest.mark.criterion("REQ-ING-053")
@pytest.mark.asyncio
async def test_a_message_with_brackets_and_controls_is_painted_literally_and_cleaned(
    shell_env, monkeypatch
) -> None:
    """Validates DataView._paint: a request message with markup-looking brackets is
    painted as written, and its terminal control characters are removed."""
    dirty = "bad [red]x[/red] \x1b[31m [/nothing]\x07 end"
    rows = [
        observe.DataJobRow(
            name=name,
            description="",
            slot_status=None,
            current=0,
            total=0,
            finished_at=None,
            request_status="failed" if name == "fx" else None,
            request_message=dirty if name == "fx" else "",
        )
        for name in DATA_JOB_NAMES
    ]
    monkeypatch.setattr(observe, "data_jobs_summary", lambda session: rows)
    app = _make_shell(shell_env)
    async with app.run_test(size=_WIDE) as pilot:
        await pilot.pause()
        cleaned = "bad [red]x[/red] [31m [/nothing] end"
        fx_row = _view(app).rows_text[DATA_JOB_NAMES.index("fx")]

        assert fx_row.endswith(f"○ failed: {cleaned}")
        assert not any(ord(char) < 0x20 for char in fx_row)
        assert any(f"○ failed: {cleaned}" in line for line in _screen_lines(app))


@pytest.mark.criterion("REQ-ING-053")
@pytest.mark.asyncio
async def test_a_failed_read_keeps_the_rows_and_says_why(
    shell_env, monkeypatch
) -> None:
    """Validates DataView._paint: when the read fails the last rows stay and the note
    line names the error, painted literally; the next good read clears it."""
    app = _make_shell(shell_env)
    async with app.run_test(size=_SIZE) as pilot:
        await pilot.pause()
        view = _view(app)
        real_summary = observe.data_jobs_summary

        def broken(session):
            raise RuntimeError("connection lost [Errno 111]")

        monkeypatch.setattr(observe, "data_jobs_summary", broken)
        view.refresh_view()
        await pilot.pause()
        note = str(view.query_one("#data-note", Static).render())

        assert len(view.rows_text) == 13
        assert "jobs unavailable" in note
        assert "connection lost [Errno 111]" in note

        monkeypatch.setattr(observe, "data_jobs_summary", real_summary)
        view.refresh_view()
        assert str(view.query_one("#data-note", Static).render()) == ""


@pytest.mark.criterion("REQ-ING-053")
@pytest.mark.asyncio
async def test_the_poll_reads_off_the_event_loop_and_a_repaint_keeps_the_cursor(
    shell_env, monkeypatch
) -> None:
    """Validates DataView.poll_task: the read runs on another thread than the event
    loop's, its result paints on the loop, and the cursor stays on its job."""
    reading_threads: list[int] = []
    real_summary = observe.data_jobs_summary

    def recording(session):
        reading_threads.append(threading.get_ident())
        return real_summary(session)

    app = _make_shell(shell_env)
    async with app.run_test(size=_SIZE) as pilot:
        await pilot.pause()
        monkeypatch.setattr(observe, "data_jobs_summary", recording)
        _select(app, "options")
        before = _view(app).render_count

        app._poll()
        await app.workers.wait_for_complete()
        await pilot.pause()

        assert reading_threads
        assert threading.get_ident() not in reading_threads
        assert _view(app).render_count > before
        table = app.query_one(_TABLE, DataTable)
        assert table.cursor_row == DATA_JOB_NAMES.index("options")


# --- launching a job -----------------------------------------------------------


@pytest.mark.criterion("REQ-ING-053")
@pytest.mark.asyncio
async def test_launch_of_a_job_without_arguments_confirms_then_writes_a_request(
    shell_env,
) -> None:
    """Validates DataMixin.action_data_launch: ``l`` on daily opens a confirm naming the
    command and the background run, and Confirm leaves one pending request and one
    audit row, with the result on the status line."""
    app = _make_shell(shell_env)
    async with app.run_test(size=_SIZE) as pilot:
        await _launch(app, pilot, "daily")

        assert isinstance(app.screen, ConfirmScreen)
        prompt = app.screen._prompt
        assert "portopt daily" in prompt
        assert "background" in prompt
        assert "scheduler" in prompt
        assert "cockpit stays open" in prompt
        assert _requests(shell_env) == []

        await _press(app, pilot, "#confirm-yes")
        await _settle(app, pilot)

        (request,) = _requests(shell_env, "daily")
        assert (request.job_type, request.status) == ("data_request:daily", "pending")
        (audit,) = _audit_rows(shell_env)
        assert audit.target == "daily"
        assert "daily requested" in app.last_status
        assert _view(app).rows_text[0].endswith("○ pending")


@pytest.mark.criterion("REQ-ING-053")
@pytest.mark.asyncio
@pytest.mark.parametrize("name", ["daily", "refetch-all", "yfinance", "fx", "universe"])
async def test_only_the_long_jobs_warn_that_a_first_full_run_takes_hours(
    shell_env, name
) -> None:
    """Validates DataMixin: the confirm of daily, refetch-all and yfinance carries the
    many-hours line and the confirm of every other job does not."""
    app = _make_shell(shell_env)
    async with app.run_test(size=_SIZE) as pilot:
        await _launch(app, pilot, name)
        if not isinstance(app.screen, ConfirmScreen):
            await _press(app, pilot, "#data-form-submit")

        assert isinstance(app.screen, ConfirmScreen)
        assert (_LONG_RUN_LINE in app.screen._prompt) is (name in _LONG_RUN_JOBS)


@pytest.mark.criterion("REQ-ING-053")
@pytest.mark.asyncio
async def test_launch_of_yfinance_opens_the_form_prefilled(shell_env) -> None:
    """Validates DataJobFormScreen: yfinance opens a form with mode incremental and
    period 5y filled in, the choices in the mode label, and workers empty with the
    hint that blank is the scheduler's default."""
    app = _make_shell(shell_env)
    async with app.run_test(size=_SIZE) as pilot:
        await _launch(app, pilot, "yfinance")

        assert isinstance(app.screen, DataJobFormScreen)
        mode = app.screen.query_one("#data-arg-mode", Input)
        period = app.screen.query_one("#data-arg-period", Input)
        workers = app.screen.query_one("#data-arg-workers", Input)
        assert (mode.value, period.value, workers.value) == ("incremental", "5y", "")
        assert workers.placeholder == _WORKERS_HINT
        labels = [str(label.render()) for label in app.screen.query(".data-form-label")]
        assert "incremental, full" in labels[0]
        assert "1" in labels[2]
        assert "16" in labels[2]
        assert _requests(shell_env) == []


@pytest.mark.criterion("REQ-ING-053")
@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("mode", "workers", "command", "arguments"),
    [
        (
            "incremental",
            "",
            "portopt yfinance --mode incremental --period 5y",
            {"mode": "incremental", "period": "5y"},
        ),
        (
            "full",
            "4",
            "portopt yfinance --mode full --period 5y --workers 4",
            {"mode": "full", "period": "5y", "workers": 4},
        ),
    ],
)
async def test_the_form_values_become_typed_arguments_and_blank_workers_is_left_out(
    shell_env, mode, workers, command, arguments
) -> None:
    """Validates DataJobFormScreen and DataMixin: the confirm names the command the
    argv builder renders, a blank workers field sends no workers key at all, and the
    stored request holds the typed values."""
    app = _make_shell(shell_env)
    async with app.run_test(size=_SIZE) as pilot:
        await _launch(app, pilot, "yfinance")
        app.screen.query_one("#data-arg-mode", Input).value = mode
        app.screen.query_one("#data-arg-workers", Input).value = workers
        await _press(app, pilot, "#data-form-submit")

        assert isinstance(app.screen, ConfirmScreen)
        assert command in app.screen._prompt
        await _press(app, pilot, "#confirm-yes")
        await _settle(app, pilot)

        (request,) = _requests(shell_env, "yfinance")
        assert request.extra["args"] == arguments


@pytest.mark.criterion("REQ-ING-053")
@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("field", "value", "error"),
    [
        ("workers", "99", "Workers must be at least 1 and at most 16"),
        ("workers", "abc", "Workers must be a whole number"),
        ("period", "5 years", "Period is not in the expected format"),
        ("mode", "sideways", "Mode must be one of: incremental, full"),
    ],
)
async def test_a_bad_form_value_stays_open_with_the_error(
    shell_env, field, value, error
) -> None:
    """Validates DataJobFormScreen._submit: a value the typed validation refuses, or
    one that is no number, keeps the form open with the reason inline and writes
    nothing; fixing it lets the form through."""
    app = _make_shell(shell_env)
    async with app.run_test(size=_SIZE) as pilot:
        await _launch(app, pilot, "yfinance")
        screen = app.screen
        field_input = screen.query_one(f"#data-arg-{field}", Input)
        original = field_input.value
        field_input.value = value
        await _press(app, pilot, "#data-form-submit")

        assert app.screen is screen
        assert error in str(screen.query_one("#data-form-error", Static).render())
        assert _requests(shell_env) == []

        field_input.value = original
        await _press(app, pilot, "#data-form-submit")

        assert isinstance(app.screen, ConfirmScreen)


@pytest.mark.criterion("REQ-ING-053")
@pytest.mark.asyncio
async def test_a_refusal_with_brackets_and_controls_is_painted_literally_in_the_form(
    shell_env, monkeypatch
) -> None:
    """Validates DataJobFormScreen._submit: a refusal that holds markup-looking brackets
    and a terminal control character is shown as written, cleaned, and does not crash
    the form."""

    def refuse(job, texts):
        raise DataJobError("bad [bold]x[/bold]\x1b[31m end")

    monkeypatch.setattr(screens, "form_arguments", refuse)
    app = _make_shell(shell_env)
    async with app.run_test(size=_SIZE) as pilot:
        await _launch(app, pilot, "yfinance")
        await _press(app, pilot, "#data-form-submit")

        error = app.screen.query_one("#data-form-error", Static).render()

        assert str(error) == "⚠ bad [bold]x[/bold][31m end"
        assert isinstance(app.screen, DataJobFormScreen)


@pytest.mark.criterion("REQ-ING-053")
@pytest.mark.asyncio
@pytest.mark.parametrize("stage", ["confirm-button", "confirm-escape", "form-escape"])
async def test_cancel_writes_nothing(shell_env, stage) -> None:
    """Validates DataMixin: declining the confirm, pressing escape on it, or pressing
    escape on the form writes no request and no audit row and says it was cancelled."""
    app = _make_shell(shell_env)
    async with app.run_test(size=_SIZE) as pilot:
        await _launch(app, pilot, "yfinance" if stage == "form-escape" else "daily")
        if stage == "confirm-button":
            await _press(app, pilot, "#confirm-no")
        else:
            await pilot.press("escape")
            await pilot.pause()
        await _settle(app, pilot)

        assert not isinstance(app.screen, (ConfirmScreen, DataJobFormScreen))
        assert "cancelled" in app.last_status
    assert _requests(shell_env) == []
    assert _audit_rows(shell_env) == []


@pytest.mark.criterion("REQ-ING-053")
@pytest.mark.asyncio
async def test_a_pending_request_is_refused_with_the_existing_message(
    shell_env,
) -> None:
    """Validates DataMixin._data_job_worker: a second request for a job that already
    has one waiting is refused with the repository's own message and writes no row."""
    _seed_request(shell_env, "daily")
    app = _make_shell(shell_env)
    async with app.run_test(size=_SIZE) as pilot:
        await _launch(app, pilot, "daily")
        await _press(app, pilot, "#confirm-yes")
        await _settle(app, pilot)

        assert app.last_status == "A request for daily is already pending."
        assert app.return_code is None
    assert len(_requests(shell_env, "daily")) == 1
    assert _audit_rows(shell_env) == []


@pytest.mark.criterion("REQ-ING-053")
@pytest.mark.asyncio
async def test_each_submit_uses_a_fresh_idempotency_key(shell_env) -> None:
    """Validates DataMixin._data_job_worker: after the first request finished, the same
    job can be requested again and both audit rows exist, so no key was reused."""
    app = _make_shell(shell_env)
    async with app.run_test(size=_SIZE) as pilot:
        await _launch(app, pilot, "daily")
        await _press(app, pilot, "#confirm-yes")
        await _settle(app, pilot)
        (first,) = _requests(shell_env, "daily")
        with shell_env.get_session() as session:
            DataJobRequestRepository(session).finish(
                first.id, ok=True, message="done", now=_NOW
            )
            session.commit()

        await _launch(app, pilot, "daily")
        await _press(app, pilot, "#confirm-yes")
        await _settle(app, pilot)

        assert len(_requests(shell_env, "daily")) == 2
        keys = {audit.idempotency_key for audit in _audit_rows(shell_env)}
        assert len(keys) == 2
        assert all(key.startswith("data-job:") for key in keys)


@pytest.mark.criterion("REQ-ING-053")
@pytest.mark.asyncio
async def test_add_instrument_form_submits_the_ticker(shell_env) -> None:
    """Validates DataMixin.action_data_add_instrument: ``d`` opens the add-instrument
    form with the asset-class choices listed, a ticker and class pass the form, the
    confirm names the command, and Confirm queues the request."""
    app = _make_shell(shell_env)
    async with app.run_test(size=_SIZE) as pilot:
        await pilot.pause()
        await pilot.press("d")
        await pilot.pause()

        assert isinstance(app.screen, DataJobFormScreen)
        labels = " ".join(
            str(label.render()) for label in app.screen.query(".data-form-label")
        )
        for choice in ("equity", "fixed_income", "multi_asset", "commodity"):
            assert choice in labels
        app.screen.query_one("#data-arg-yahoo_ticker", Input).value = "VGOV.L"
        app.screen.query_one("#data-arg-asset_class", Input).value = "fixed_income"
        await _press(app, pilot, "#data-form-submit")

        assert isinstance(app.screen, ConfirmScreen)
        assert (
            "portopt add-instrument --asset-class fixed_income -- VGOV.L"
            in app.screen._prompt
        )
        assert _LONG_RUN_LINE not in app.screen._prompt
        await _press(app, pilot, "#confirm-yes")
        await _settle(app, pilot)

        (request,) = _requests(shell_env, "add-instrument")
        assert request.extra["args"] == {
            "yahoo_ticker": "VGOV.L",
            "asset_class": "fixed_income",
            "pin": False,
        }


@pytest.mark.criterion("REQ-ING-053")
@pytest.mark.asyncio
async def test_add_instrument_form_needs_a_ticker(shell_env) -> None:
    """Validates DataJobFormScreen._submit: an empty ticker is refused inline."""
    app = _make_shell(shell_env)
    async with app.run_test(size=_SIZE) as pilot:
        await pilot.pause()
        await pilot.press("d")
        await pilot.pause()
        screen = app.screen
        await _press(app, pilot, "#data-form-submit")

        assert app.screen is screen
        assert "Yahoo ticker is required" in str(
            screen.query_one("#data-form-error", Static).render()
        )


@pytest.mark.criterion("REQ-ING-053")
@pytest.mark.asyncio
async def test_the_keys_work_without_optimizer(shell_env, monkeypatch) -> None:
    """Validates DataMixin: a cockpit started directly, with no optimizer nonce, can
    still start a job, since no hand-off to the host is involved."""
    monkeypatch.delenv(handoff.NONCE_ENV)
    app = _make_shell(shell_env)
    async with app.run_test(size=_SIZE) as pilot:
        await _launch(app, pilot, "fx")
        assert isinstance(app.screen, ConfirmScreen)
        await _press(app, pilot, "#confirm-yes")
        await _settle(app, pilot)

        assert len(_requests(shell_env, "fx")) == 1


@pytest.mark.criterion("REQ-ING-053")
@pytest.mark.asyncio
async def test_data_launch_does_not_close_the_cockpit(shell_env, exports) -> None:
    """Validates DataMixin: starting a job leaves the cockpit running, with no exit
    status and no host hand-off request on disk."""
    app = _make_shell(shell_env)
    async with app.run_test(size=_SIZE) as pilot:
        await _launch(app, pilot, "news")
        await _press(app, pilot, "#confirm-yes")
        await _settle(app, pilot)

        assert app.return_code is None
        assert app.is_running
        assert app.query_one(ContentSwitcher).current == "view-data"
    assert not (exports / handoff.REQUEST_FILENAME).exists()


@pytest.mark.criterion("REQ-ING-053")
@pytest.mark.asyncio
async def test_a_held_action_lock_refuses_the_launch_without_taking_it(
    shell_env,
) -> None:
    """Validates DataMixin: while a gate-mutating action holds the action lock the
    launch is refused with the shared busy line and the lock is left as it was."""
    app = _make_shell(shell_env)
    async with app.run_test(size=_SIZE) as pilot:
        await pilot.pause()
        _select(app, "daily")
        assert app._action_lock.acquire(blocking=False)
        try:
            await pilot.press("l")
            await pilot.pause()

            assert app.last_status == _ACTION_BUSY
            assert not isinstance(app.screen, ConfirmScreen)
        finally:
            app._action_lock.release()

        await pilot.press("l")
        await pilot.pause()
        assert isinstance(app.screen, ConfirmScreen)
        assert not app._action_lock.locked()


@pytest.mark.criterion("REQ-ING-053")
@pytest.mark.asyncio
async def test_launch_with_no_job_selected_says_so(shell_env, monkeypatch) -> None:
    """Validates DataMixin.action_data_launch: with no row to act on the key opens
    nothing and tells the user to pick a job."""

    def broken(session):
        raise RuntimeError("database down")

    monkeypatch.setattr(observe, "data_jobs_summary", broken)
    app = _make_shell(shell_env)
    async with app.run_test(size=_SIZE) as pilot:
        await pilot.pause()
        await pilot.press("l")
        await pilot.pause()

        assert not isinstance(app.screen, ConfirmScreen)
        assert "select a job" in app.last_status


# --- the database write gate ------------------------------------------------------


@pytest.mark.criterion("REQ-ING-053")
@pytest.mark.asyncio
async def test_a_shut_write_gate_refuses_with_its_reason_and_writes_nothing(
    shell_env,
) -> None:
    """Validates DB_WRITE_ACTIONS and DataMixin: with the breaker open both keys read
    as disabled, a key press opens no dialog, and calling either action directly puts
    the gate's reason on the status line and writes no request."""
    app = _make_shell(shell_env)
    app.watch_db_breaker(_open_breaker())
    async with app.run_test(size=_SIZE) as pilot:
        await pilot.pause()
        app._sync_db_gate()
        await pilot.pause()

        assert set(_ACTIONS) <= DB_WRITE_ACTIONS
        assert {app.check_action(name, ()) for name in _ACTIONS} == {None}
        reason = app._db_write_refusal()
        assert reason is not None

        await pilot.press("l", "d")
        await pilot.pause()
        assert not isinstance(app.screen, (ConfirmScreen, DataJobFormScreen))

        for action in (app.action_data_launch, app.action_data_add_instrument):
            app._set_status("")
            action()
            await pilot.pause()

            assert app.last_status == reason
            assert not isinstance(app.screen, (ConfirmScreen, DataJobFormScreen))
    assert _requests(shell_env) == []
    assert _audit_rows(shell_env) == []


@pytest.mark.criterion("REQ-ING-053")
@pytest.mark.asyncio
async def test_a_gate_that_shuts_while_the_confirm_is_open_stops_the_request(
    shell_env,
) -> None:
    """Validates DataMixin: a breaker that opens after the confirm appeared refuses at
    Confirm with the gate's reason, and no request is written."""
    breaker = DbCircuitBreaker(
        BreakerConfig(failure_threshold=_BREAKER_FAILURES, reset_timeout_s=3600.0)
    )
    app = _make_shell(shell_env)
    app.watch_db_breaker(breaker)
    async with app.run_test(size=_SIZE) as pilot:
        await _launch(app, pilot, "daily")
        assert isinstance(app.screen, ConfirmScreen)
        for _ in range(_BREAKER_FAILURES):
            breaker.record_failure(DisconnectionError("server closed the connection"))
        app._sync_db_gate()
        await _press(app, pilot, "#confirm-yes")
        await _settle(app, pilot)

        assert app.last_status == app._db_write_refusal()
    assert _requests(shell_env) == []


# --- the keys, the help and the entry point -----------------------------------------


@pytest.mark.criterion("REQ-ING-053")
def test_the_keys_l_and_d_do_not_collide_with_the_app_level_keys() -> None:
    """Validates DataView.BINDINGS: l and d are bound by the Data view alone, as the
    app binds neither, so the view's keys never shadow a global one."""
    app_keys = {binding[0] for binding in ShellApp.BINDINGS}  # type: ignore[index]
    view_bindings = [binding[:2] for binding in DataView.BINDINGS]  # type: ignore[index]

    assert {"l", "d"}.isdisjoint(app_keys)
    assert view_bindings == [
        ("l", "app.data_launch"),
        ("d", "app.data_add_instrument"),
    ]


@pytest.mark.criterion("REQ-ING-053")
def test_the_help_lists_the_data_keys() -> None:
    """Validates the help overlay text: it names the Data view, its two keys and that
    each asks first."""
    help_text = tui_app._HELP_TEXT

    assert "Data" in help_text
    assert "l launch the selected job" in help_text
    assert "d add instrument (each asks first)" in help_text


@pytest.mark.criterion("REQ-ING-053")
@pytest.mark.asyncio
async def test_fund_tui_view_data_opens_the_data_view(shell_env) -> None:
    """Validates resolve_view and ShellApp(initial_view="data"): fund-tui --view data is
    accepted, shows the Data view with focus on its table and the rows painted."""
    assert resolve_view("data") == "data"
    app = _make_shell(shell_env)
    async with app.run_test(size=_SIZE) as pilot:
        await pilot.pause()
        view = _view(app)

        assert app.query_one(ContentSwitcher).current == "view-data"
        assert app.focused is app.query_one(_TABLE, DataTable)
        assert view.render_count >= 1
        assert len(view.rows_text) == 13


# --- form values -------------------------------------------------------------------


@pytest.mark.criterion("REQ-ING-053")
@pytest.mark.parametrize(
    ("job", "texts", "expected"),
    [
        (
            "yfinance",
            {"mode": "full", "period": "1y", "workers": "8"},
            {"mode": "full", "period": "1y", "workers": 8},
        ),
        (
            "yfinance",
            {"mode": "", "period": "", "workers": ""},
            {"mode": "incremental", "period": "5y"},
        ),
        (
            "yfinance",
            {"workers": " 8 "},
            {"mode": "incremental", "period": "5y", "workers": 8},
        ),
        ("fred", {"incremental": "no"}, {"incremental": False}),
        ("fred", {"incremental": ""}, {"incremental": True}),
        (
            "daily-events",
            {"backfill": "2026-01-01:2026-01-31", "force": "yes"},
            {"backfill": "2026-01-01:2026-01-31", "force": True},
        ),
        (
            "add-instrument",
            {"yahoo_ticker": "VGOV.L", "pin": "TRUE"},
            {"yahoo_ticker": "VGOV.L", "pin": True},
        ),
    ],
)
def test_form_texts_are_typed_by_their_kind_and_blanks_are_left_out(
    job, texts, expected
) -> None:
    """Validates form_arguments: integers and booleans are read from their text, a
    blank field is omitted so its default (or none) applies, and the result is the
    validated mapping."""
    assert form_arguments(get_job(job), texts) == expected


@pytest.mark.criterion("REQ-ING-053")
@pytest.mark.parametrize(
    ("job", "texts", "message"),
    [
        ("yfinance", {"workers": "1.5"}, "Workers must be a whole number."),
        ("yfinance", {"workers": "-"}, "Workers must be a whole number."),
        ("yfinance", {"workers": "0"}, "Workers must be at least 1 and at most 16."),
        ("yfinance", {"workers": "9" * 5000}, "Workers must be a whole number."),
        ("fred", {"incremental": "maybe"}, "Incremental must be true or false."),
        ("add-instrument", {"yahoo_ticker": ""}, "Yahoo ticker is required."),
        (
            "add-instrument",
            {"yahoo_ticker": "VGOV.L", "fi_subclass": "government"},
            "Fixed-income subclass applies only to asset class fixed_income.",
        ),
    ],
)
def test_a_form_text_that_cannot_be_typed_or_validated_is_refused(
    job, texts, message
) -> None:
    """Validates form_arguments: text that is no whole number or boolean, or that the
    job's own rules refuse, raises the refusal the form shows inline."""
    with pytest.raises(DataJobError) as refusal:
        form_arguments(get_job(job), texts)

    assert str(refusal.value) == message
