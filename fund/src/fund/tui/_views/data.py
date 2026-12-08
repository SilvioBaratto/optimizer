"""The Data view: the ingestion jobs, what each last did, and the keys that run them."""

from __future__ import annotations

import datetime as dt
from typing import TYPE_CHECKING, Any, ClassVar

from rich.text import Text
from textual.app import ComposeResult
from textual.widgets import DataTable, Label, Static

from fund import observe
from fund.text_safety import strip_control
from fund.tui._views.shell import ShellView, _keep_cursor, _short_session

if TYPE_CHECKING:
    from collections.abc import Callable
    from contextlib import AbstractContextManager

    from sqlalchemy.orm import Session
    from textual.binding import BindingType

# Status is a dot plus a label, never colour alone: a filled dot for a run that is
# going or went well, an open one for a run that failed or has not started.
_DOT_ON = "●"
_DOT_OFF = "○"
_STATUS_DOTS = {
    "running": _DOT_ON,
    "completed": _DOT_ON,
    "failed": _DOT_OFF,
    "pending": _DOT_OFF,
}
_NOTHING = "—"
_COLUMNS = ("Job", "Last run", "Progress", "Request")
_KEY_HINT = "l launch the selected job · d add instrument"
_FINISHED_FORMAT = "%Y-%m-%d %H:%M"
_ROW_SEPARATOR = " | "

_TABLE_ID = "data-jobs"
_NOTE_ID = "data-note"
_HINT_ID = "data-hint"
_READ_SOURCE = "jobs"
_UNAVAILABLE = "jobs unavailable: {reason}"


def _status_text(status: str | None) -> str:
    """A status as its dot and label, or a dash when there is none."""
    if status is None:
        return _NOTHING
    return f"{_STATUS_DOTS.get(status, _DOT_OFF)} {strip_control(status)}"


def _utc(moment: dt.datetime) -> dt.datetime:
    """``moment`` in UTC; a naive value is taken to be UTC already."""
    if moment.tzinfo is None:
        return moment.replace(tzinfo=dt.UTC)
    return moment.astimezone(dt.UTC)


def _last_run(row: observe.DataJobRow) -> str:
    """The status of the job's scheduler slot, with when it ended once it has."""
    text = _status_text(row.slot_status)
    if row.slot_status is None or row.finished_at is None:
        return text
    return f"{text} {_utc(row.finished_at).strftime(_FINISHED_FORMAT)} UTC"


def _progress(row: observe.DataJobRow) -> str:
    """Units done over units expected, or what is known of them."""
    if row.slot_status is None:
        return _NOTHING
    if row.total:
        return f"{row.current}/{row.total}"
    return str(row.current) if row.current else _NOTHING


def _request(row: observe.DataJobRow) -> str:
    """The newest start request's status, then its stored message as it is.

    The message was written for a person by the scheduler's poller (a refusal, a
    generic status line, or the one error line ``add-instrument`` prints), so nothing is
    added to it here; only terminal control characters are taken out. A message that
    only repeats the status word (``completed`` after ``completed``) is left off.
    """
    text = _status_text(row.request_status)
    message = strip_control(row.request_message)
    if row.request_status is None or not message:
        return text
    if message == strip_control(row.request_status):
        return text
    return f"{text}: {message}"


def _cells(row: observe.DataJobRow) -> tuple[str, str, str, str]:
    return (row.name, _last_run(row), _progress(row), _request(row))


def _read_data_jobs(
    session_factory: Callable[[], AbstractContextManager[Session]],
) -> list[observe.DataJobRow] | Exception:
    """Read the job rows, or return what the read raised.

    Takes the session factory as an argument rather than reaching for the App, so it
    can run on a worker thread. A failed read is returned, not raised, so one tick's
    fault keeps the last rows on screen and never stops the poll loop.
    """
    try:
        with _short_session(session_factory) as session:
            return observe.data_jobs_summary(session)
    except Exception as exc:  # keep the poll alive on any read error
        return exc


class DataView(ShellView):
    """The ingestion data jobs: last run, progress and the newest start request.

    One row per job, read through ``observe.data_jobs_summary`` on a worker thread
    each tick. ``l`` starts the selected job and ``d`` adds an instrument, both through
    :class:`~fund.tui._mixins.data.DataMixin`, which asks first and leaves a request
    for the scheduler to pick up. A failed read keeps the last rows and says why on the
    note line above the table.

    Attributes:
        rows_text: Mirror of the painted rows, one string per job with its four cells
            joined by a vertical bar, as a headless-test hook.
    """

    primary_focus: ClassVar[str | None] = f"#{_TABLE_ID}"
    BINDINGS: ClassVar[list[BindingType]] = [
        ("l", "app.data_launch", "Launch"),
        ("d", "app.data_add_instrument", "Add instrument"),
    ]

    def __init__(self, view_key: str, view_title: str, **kwargs: Any) -> None:
        super().__init__(view_key, view_title, **kwargs)
        self.rows_text: list[str] = []

    def compose(self) -> ComposeResult:
        """Yield the title, the read-error note, the jobs table and the key hint."""
        yield Label(self.view_title, classes="view-title")
        # Literal text: a read error can carry brackets that are not markup.
        yield Static("", id=_NOTE_ID, classes="data-note", markup=False)
        yield DataTable(id=_TABLE_ID, cursor_type="row", classes="data-table")
        yield Static(_KEY_HINT, id=_HINT_ID, classes="data-hint")

    def on_mount(self) -> None:
        """Seed the table's columns once its DataTable has mounted."""
        self.query_one(f"#{_TABLE_ID}", DataTable).add_columns(*_COLUMNS)

    def refresh_view(self) -> None:
        """Read the jobs on the calling thread and repaint the table."""
        self.render_count += 1
        self._paint(_read_data_jobs(self.shell._session_factory))

    def poll_task(self) -> tuple[Callable[[], Any], Callable[[Any], None]] | None:
        """Read the jobs off the event loop and paint the result back on it."""
        session_factory = self.shell._session_factory

        def read() -> list[observe.DataJobRow] | Exception:
            return _read_data_jobs(session_factory)

        def apply(result: list[observe.DataJobRow] | Exception) -> None:
            self.render_count += 1
            self._paint(result)

        return read, apply

    def selected_job(self) -> str | None:
        """The name of the job under the table's cursor, or ``None`` with no rows."""
        table = self.query_one(f"#{_TABLE_ID}", DataTable)
        if not table.row_count:
            return None
        return table.coordinate_to_cell_key(table.cursor_coordinate).row_key.value

    def _paint(self, result: list[observe.DataJobRow] | Exception) -> None:
        """Paint one read; a failed one keeps the last rows and says why."""
        note = self.query_one(f"#{_NOTE_ID}", Static)
        if isinstance(result, Exception):
            reason = strip_control(self._read_failed(_READ_SOURCE, result))
            note.update(_UNAVAILABLE.format(reason=reason))
            return
        self._read_recovered(_READ_SOURCE)
        note.update("")
        table = self.query_one(f"#{_TABLE_ID}", DataTable)
        with _keep_cursor(table, _READ_SOURCE):
            table.clear()
            for row in result:
                # Text objects, not strings: a string cell is parsed as markup.
                table.add_row(*(Text(cell) for cell in _cells(row)), key=row.name)
        self.rows_text = [_ROW_SEPARATOR.join(_cells(row)) for row in result]
