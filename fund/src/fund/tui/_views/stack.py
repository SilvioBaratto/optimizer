"""The Stack view: what the cockpit can tell about the stack, and the keys that run it.

The cockpit runs inside the fund container, so it sees the database and how it was
launched but not the other containers. Its keys call the stack actions of
:class:`~fund.tui._mixins.stack.StackMixin`, which ask the host ``optimizer`` command
to run the matching ``portopt`` command. The view reaches the app only through the
narrowed :class:`~fund.tui._views.shell._ShellContext`.
"""

from __future__ import annotations

from typing import Any, ClassVar

from textual.app import ComposeResult
from textual.binding import BindingType
from textual.widgets import Label, Static

from fund.tui._views.shell import ShellView
from fund.tui.handoff import launched_by_optimizer

# Status is a dot plus a label, never colour alone.
_DOT_ON = "●"
_DOT_OFF = "○"

_DATABASE_REACHABLE = "reachable"
_DATABASE_LINE = "{dot} Database: {state}"
_ENGINE_LINE = f"{_DOT_ON} Fund engine: running (this cockpit is inside it)"
_LAUNCHED_BY_OPTIMIZER = f"{_DOT_ON} Launched by optimizer"
_LAUNCHED_DIRECTLY = (
    f"{_DOT_OFF} Launched directly: use portopt <command> in a terminal"
)
_NOT_VISIBLE = (
    "The ingestion daemon and the other containers are not visible from this cockpit."
)
_STATUS_KEY = "Press i to run portopt status on the host and see them."
_KEY_HINT = "s start · h stop · m migrate · c setup · i status"

_READOUT_ID = "stack-readout"
_READOUT_CLASS = "stack-readout"
_HINT_ID = "stack-hint"
_HINT_CLASS = "stack-hint"


def _database_line(refusal: str | None) -> str:
    """Name the database state: reachable, or why the write gate is shut."""
    if refusal is None:
        return _DATABASE_LINE.format(dot=_DOT_ON, state=_DATABASE_REACHABLE)
    return _DATABASE_LINE.format(dot=_DOT_OFF, state=refusal)


def _readout(database_refusal: str | None, by_optimizer: bool) -> str:
    """Compose the read-out: the three state lines, then what the cockpit cannot see.

    Args:
        database_refusal: Why the database refuses writes, or ``None`` while it answers.
        by_optimizer: Whether ``optimizer`` launched this cockpit, which is the only
            launch the Stack keys can act from.

    Returns:
        The read-out text, one line per state and no trailing newline.
    """
    launch = _LAUNCHED_BY_OPTIMIZER if by_optimizer else _LAUNCHED_DIRECTLY
    return "\n".join(
        [
            _database_line(database_refusal),
            _ENGINE_LINE,
            launch,
            "",
            _NOT_VISIBLE,
            _STATUS_KEY,
        ]
    )


class StackView(ShellView):
    """The database state, the launch mode, and the keys that run the stack commands.

    Each key opens the confirm of one :class:`~fund.tui._mixins.stack.StackMixin`
    action. A cockpit that ``optimizer`` did not launch cannot hand a command to the
    host, so its keys say which ``portopt`` command to run in a terminal instead.

    Attributes:
        readout_text: Mirror of the painted read-out, a headless-test hook.
    """

    # Focusable so the view-scoped keys below fire once a sidebar pick lands here.
    can_focus = True
    BINDINGS: ClassVar[list[BindingType]] = [
        ("s", "app.stack_start", "Start"),
        ("h", "app.stack_stop", "Stop"),
        ("m", "app.stack_migrate", "Migrate"),
        ("c", "app.stack_setup", "Setup"),
        ("i", "app.stack_status", "Status"),
    ]

    def __init__(self, view_key: str, view_title: str, **kwargs: Any) -> None:
        super().__init__(view_key, view_title, **kwargs)
        self.readout_text = ""

    def compose(self) -> ComposeResult:
        """Yield the title, the read-out and the key hint."""
        yield Label(self.view_title, classes="view-title")
        # Literal text: the database refusal can carry brackets that are not markup.
        yield Static("", id=_READOUT_ID, classes=_READOUT_CLASS, markup=False)
        yield Static(_KEY_HINT, id=_HINT_ID, classes=_HINT_CLASS)

    def refresh_view(self) -> None:
        """Repaint the read-out from the database gate and the launch mode."""
        self.render_count += 1
        self.readout_text = _readout(
            self.shell._db_write_refusal(), launched_by_optimizer()
        )
        self.query_one(f"#{_READOUT_ID}", Static).update(self.readout_text)
