"""``fund-tui`` — the ``ShellApp`` multi-view oversight cockpit.

A mission-control shell of thirty-eight functions: ten views (Posture · Deliberation ·
Decisions · Constraints · Audit · Performance · Ask · Daily brief · Data · Stack), the
``GP`` price chart, the twelve instrument screens ``SEC``, ``DES``, ``FA``, ``ANR``,
``HDS``, ``INS``, ``OMON``, ``FIL``, ``N``, ``EVT``, ``HOLD`` and ``MIX``, the
``TICKETS`` screen, the market-wide screens ``ECO``, ``FX``, ``MKTS``, ``TOP`` and
``CAL``, the ``RISK`` and ``PORT`` analysis screens, the ``LIST`` screen of saved lists,
the ``CORR`` correlation screen, the ``EST`` estimates screen, the ``VIEWS`` screen of
typed views, the ``OPT`` optimiser screen, the ``FRONT`` efficient-frontier screen and
the ``TABLE`` browser of the database's tables, hosted one to four panels at a time in a
:class:`~fund.tui.workspace.Workspace`, that can land fund-wide or focused on one
portfolio. A menu bar and a command bar open the functions, and each panel carries a
row of action chips that run the same actions as the keys. Every data surface is read
through the model-free read models (``fund.observe`` and its sibling modules); the App
owns all side effects:

* **Polling, not pushing.** ``ShellApp._poll`` runs on a ``set_interval``
  timer (``poll_interval``, ~2s) and repaints every visible view the way
  ``ShellApp._refresh`` does, each opening a *short read-only* session, extracting
  plain dataclasses, and rolling back — the UI never holds a transaction or an ORM
  row across ticks, and no second path reaches the model. A view with a heavy read
  (Performance, Daily brief) instead splits its tick via ``ShellView.poll_task`` so
  the read runs on a worker thread, one read per view at a time, and only the paint
  touches the event loop.
* **Mutations off the event loop.** Actions (approve/reject/killswitch/mandate/
  onboard/run) dispatch ``@work(thread=True)`` workers that call
  ``fund.actions.apply_action`` on a background thread, commit once, then marshal
  UI updates back with ``call_from_thread``.
* **The layout is remembered.** The workspace layout is read from the LangGraph store
  on a background thread when the shell starts and written there, in order, as the
  panels change and before a host handoff; a store that cannot be read or written
  leaves the default layout and never reaches the status line.
* **Charts read and draw.** ``GP`` and the Performance NAV chart are drawn by the
  engine in :mod:`fund.tui.charts`: a view reads the bars or the marks through
  ``fund.observe`` on a worker, builds a ``ChartSpec`` and hands it to a ``ChartView``,
  which holds no session and runs no action. Mouse input is coalesced onto a redraw
  timer, so a flood of moves costs one repaint per tick.
* **Instrument screens only read.** The twelve instrument screens follow the workspace's
  linked ticker and read one listing's stored data through ``fund.observe`` on a worker,
  in a ``READ ONLY`` transaction with a 5 s limit; ``CAL`` follows no ticker and reads
  one market-wide calendar the same way. None takes an action or converts a currency.
* **Agent-stack-light import.** ``import fund.tui.app`` pulls only Textual, Rich, the
  chart engine and the agent-stack-free read model — no ``deepagents`` /
  ``langgraph`` / model at module scope. The chat model is built lazily via the
  injected ``model_factory`` only when the user acts; the persistence handles
  (checkpointer + store) are built in ``launch``.

Every collaborator is injected (``session_factory`` / ``persistence`` /
``model_factory``), so ``App.run_test`` can drive the whole cockpit headlessly
over SQLite + ``MemorySaver`` + a scripted model with zero network.

The modal screens live in :mod:`fund.tui.screens` and the shell's sections in
:mod:`fund.tui._mixins`. This module holds ``ShellApp``'s state, layout and
navigation, and re-exports the names those modules define so imports from
``fund.tui.app`` resolve. Patching ``fund.tui.app.<name>`` reaches only code
defined here, such as ``_gate_text`` as read by ``ShellApp._ask_approve_gate`` (the
text an Ask approve of a gate other than ``place_orders`` confirms); a test that
patches a name used by a screen or a mixin, such as the pending-gate read behind
Ask's rebalance refusal, must patch the module that defines that code.
"""

from __future__ import annotations

import logging
import threading
import uuid
from concurrent.futures import ThreadPoolExecutor
from typing import TYPE_CHECKING, Any, ClassVar, TypeVar

from textual import work
from textual.app import App, ComposeResult
from textual.containers import Horizontal
from textual.css.query import NoMatches
from textual.events import Resize
from textual.widgets import Footer, Header, Select, Static

from fund.config import FundConfig, settings
from fund.tui import ask as ask
from fund.tui._mixins.analysis import AnalysisMixin
from fund.tui._mixins.ask import _ASK_CONSEQUENCE as _ASK_CONSEQUENCE
from fund.tui._mixins.ask import _ASK_GATE_VERBS as _ASK_GATE_VERBS
from fund.tui._mixins.ask import (
    _ASK_HISTORY_RETRY_SECONDS as _ASK_HISTORY_RETRY_SECONDS,
)
from fund.tui._mixins.ask import AskMixin
from fund.tui._mixins.ask import _ask_confirm_prompt as _ask_confirm_prompt
from fund.tui._mixins.attention import (
    _ATTENTION_TOAST_TIMEOUT_S as _ATTENTION_TOAST_TIMEOUT_S,
)
from fund.tui._mixins.attention import AttentionMixin, _AttentionKey
from fund.tui._mixins.attention import _AttentionRead as _AttentionRead
from fund.tui._mixins.audit import AuditMixin
from fund.tui._mixins.chips import ChipsMixin
from fund.tui._mixins.data import DataMixin
from fund.tui._mixins.dbgate import DbGateMixin
from fund.tui._mixins.decisions import DecisionsMixin
from fund.tui._mixins.decisions import _gate_target as _gate_target
from fund.tui._mixins.drive import _HOLD_POLL_SECONDS as _HOLD_POLL_SECONDS
from fund.tui._mixins.drive import DriveMixin, _QueuedDirective
from fund.tui._mixins.drive import _initial_mandate as _initial_mandate
from fund.tui._mixins.drive import _recorded_train_size as _recorded_train_size
from fund.tui._mixins.flight import _P as _P
from fund.tui._mixins.flight import _ROUND_BUSY as _ROUND_BUSY
from fund.tui._mixins.flight import _round_flight as _round_flight
from fund.tui._mixins.flight import _single_flight as _single_flight
from fund.tui._mixins.list_prompts import ListPromptsMixin
from fund.tui._mixins.mandate import MandateMixin
from fund.tui._mixins.named_layouts import NamedLayoutsMixin
from fund.tui._mixins.optimise import OptimiseMixin
from fund.tui._mixins.picker import PickerMixin
from fund.tui._mixins.stack import StackMixin
from fund.tui._mixins.workspace import (
    LAYOUT_OPTIONS,
    WorkspaceMixin,
    default_instrument_search,
    layout_selector,
    ticker_indicator,
)
from fund.tui.exports import export_path
from fund.tui.native_output import native_output_dropped
from fund.tui.screens import _HELP_TEXT as _HELP_TEXT
from fund.tui.screens import ConfirmScreen as ConfirmScreen
from fund.tui.screens import HelpScreen
from fund.tui.screens import OrderEditScreen as OrderEditScreen
from fund.tui.screens import RationaleConfirmScreen as RationaleConfirmScreen
from fund.tui.screens import ScopePickScreen as ScopePickScreen
from fund.tui.screens import _parse_weights as _parse_weights
from fund.tui.views import (
    VIEW_SPECS,
    AskView,
    DailyBriefView,
    DeliberationView,
    ShellView,
    _gate_text,
    build_views,
)
from fund.tui.workspace import (
    FUNCTIONS,
    CommandBar,
    LayoutStore,
    MenuBar,
    Workspace,
)

if TYPE_CHECKING:
    from collections.abc import Callable
    from contextlib import AbstractContextManager

    from sqlalchemy.orm import Session
    from textual.binding import BindingType
    from textual.worker import Worker

    from fund.tui.workspace.commandbar import InstrumentSearch


logger = logging.getLogger(__name__)


# Below this width the header row is full: a ticker label would squeeze the portfolio
# picker's prompt out of it, so the label is dropped.
_TICKER_LABEL_MIN_WIDTH = 100
_HEADER_BREAKPOINTS: list[tuple[int, str]] = [
    (0, "-header-tight"),
    (_TICKER_LABEL_MIN_WIDTH, "-header-roomy"),
]

DEFAULT_VIEW = "posture"
_VIEW_KEYS = tuple(key for key, _title in VIEW_SPECS)
# Every function, not only the ten views a handoff can name: a saved layout that holds
# the price chart must survive a restart.
_FUNCTION_KEYS = frozenset(function.key for function in FUNCTIONS)

_V = TypeVar("_V", bound=ShellView)


def _require_view_key(value: str) -> str:
    """Return ``value`` when it is the key of a view, else raise ``ValueError``."""
    if value not in _VIEW_KEYS:
        raise ValueError(
            f"{value!r} is not a view; choose one of {', '.join(_VIEW_KEYS)}"
        )
    return value


# Each mixin is a plain class holding one section of the shell. Textual merges
# ``BINDINGS`` and collects ``@on`` handlers only from ``DOMNode`` subclasses,
# so the class attributes Textual reads are defined on ``ShellApp``.
class ShellApp(
    AttentionMixin,
    DecisionsMixin,
    MandateMixin,
    DriveMixin,
    AuditMixin,
    AskMixin,
    PickerMixin,
    StackMixin,
    DataMixin,
    WorkspaceMixin,
    NamedLayoutsMixin,
    ChipsMixin,
    DbGateMixin,
    ListPromptsMixin,
    AnalysisMixin,
    OptimiseMixin,
    App[None],
):
    """Mission-control shell: a status header over one workspace of up to four panels.

    The multi-view frame — a status header (focused portfolio · layout · mode · run
    state), a menu bar and a command bar (``/``) on one row, the
    :class:`~fund.tui.workspace.Workspace` and a key hint bar. The menu opens a
    function (one of the :data:`~fund.tui.views.VIEW_SPECS` views, Posture first and
    Stack last) or changes the layout; the command bar opens a function or points the
    workspace at an instrument. The workspace shows one to four panels, as the header's
    layout selector or the menu's Layout entries ask and the terminal size allows; the
    app-level keys act on the active panel only, and a view keeps its state while
    hidden. It lands **fund-wide**
    (``portfolio_id=None``) and can focus one portfolio.

    Every collaborator is injected through ``__init__`` (so ``run_test`` drives it
    headlessly over SQLite + ``MemorySaver`` with zero network), except the
    database circuit breaker, handed over with ``watch_db_breaker``; the per-view
    ``_refresh`` is synchronous; and the import stays agent-stack-light (Textual +
    the model-free read model only — no ``deepagents`` / ``langgraph``).
    """

    # Textual types this as an instance attribute holding a list or None, so the
    # annotation repeats its own to satisfy the override check.
    HORIZONTAL_BREAKPOINTS: ClassVar[list[tuple[int, str]]] | None = _HEADER_BREAKPOINTS

    CSS = """
    .shell-header { height: 1; background: $panel; color: $text; }
    .shell-header Static { width: auto; padding: 0 2; }
    Screen.-header-tight #hdr-ticker { display: none; }
    /* A bordered Select is 3 rows tall; in the 1-row header its label row would sit
       under the body, so strip the border (focus included) to keep it on one row. */
    .hdr-picker { height: 1; }
    .hdr-picker > SelectCurrent,
    .hdr-picker:focus > SelectCurrent { height: 1; border: none; padding: 0 1; }
    /* The portfolio picker keeps the slack; the layout names are short and fixed. */
    #hdr-layout { width: 24; }
    #hdr-feed { display: none; color: $warning; }
    #shell-nav { height: 1; }
    #shell-nav > CommandBar { width: 1fr; }
    .shell-body { height: 1fr; }
    #content { width: 1fr; padding: 0 1; }
    .view-title { text-style: bold; color: $accent; }
    .view-subtitle { color: $accent; }
    /* Not docked: the Footer owns the bottom dock edge and would paint over it. */
    .status-bar { height: 1; background: $panel; padding: 0 1; }
    .posture-body { height: 1fr; }
    .posture-roster { width: 45%; }
    .posture-detail { width: 1fr; padding: 0 1; color: $warning; }
    .posture-hint { height: 1; color: $accent; }
    .decisions-body { height: 1fr; }
    .decisions-queue { width: 45%; }
    .decisions-detail { width: 1fr; overflow-y: auto; }
    .decisions-gate { height: auto; padding: 0 1; color: $warning; }
    .decisions-candidates { height: auto; max-height: 8; }
    .decisions-pick { height: auto; padding: 0 1; }
    .decisions-hint { height: auto; color: $accent; }
    .mandate-body { height: 1fr; }
    .mandate-policy { width: 50%; }
    .mandate-guardrails { width: 1fr; padding: 0 1; }
    .mandate-section { text-style: bold; color: $accent; }
    .mandate-readonly { height: auto; color: $warning; }
    .mandate-directives { height: 6; border: round $panel; }
    .mandate-hint { height: 1; color: $accent; }
    .audit-body { height: 1fr; }
    .audit-table { width: 55%; }
    .audit-detail { width: 1fr; padding: 0 1; color: $warning; }
    .audit-hint { height: 1; color: $accent; }
    .delib-body { height: 1fr; }
    .delib-left { width: 50%; }
    .delib-runs { height: 40%; }
    .delib-steps { height: 1fr; }
    .delib-live { height: 1fr; }
    .delib-detail-wrap { width: 1fr; }
    .delib-detail { width: 1fr; padding: 0 1; color: $warning; }
    .delib-hint { height: 1; color: $accent; }
    .perf-risk { height: auto; color: $accent; }
    .perf-body { height: 1fr; }
    .perf-holdings { width: 55%; }
    .perf-detail { width: 1fr; padding: 0 1; color: $warning; }
    .perf-hint { height: 1; color: $accent; }
    .ask-log-wrap { height: 1fr; border: round $panel; }
    .ask-log { padding: 0 1; }
    .ask-hint { height: 1; color: $accent; }
    .data-note { height: auto; color: $warning; }
    .data-table { height: 1fr; }
    .data-hint { height: 1; color: $accent; }
    .stack-readout { height: 1fr; padding: 0 1; }
    .stack-hint { height: 1; color: $accent; }
    """

    BINDINGS: ClassVar[list[BindingType]] = [
        ("a", "decide_approve", "Approve"),
        ("r", "decide_reject", "Reject"),
        ("k", "decide_killswitch", "Killswitch"),
        ("K", "rearm", "Re-arm"),
        ("ctrl+s", "save_mandate", "Save constraints"),
        ("o", "override_guardrail", "Override risk limit"),
        ("n", "new_portfolio", "New portfolio"),
        ("p", "profile_portfolio", "Inputs"),
        ("u", "run_portfolio", "Run now"),
        ("b", "barge_in", "Barge in"),
        ("t", "audit_cycle_actor", "Audit actor filter"),
        ("f", "audit_toggle_overrides", "Audit overrides filter"),
        ("g", "audit_toggle_scope", "Audit portfolio scope"),
        ("e", "export_audit", "Export audit"),
        ("slash", "focus_command_bar", "Command bar"),
        ("question_mark", "help", "Help"),
        ("f1", "help", "Help"),
        ("q", "quit", "Quit"),
    ]

    def __init__(
        self,
        portfolio_id: uuid.UUID | None = None,
        *,
        session_factory: Callable[[], AbstractContextManager[Session]],
        persistence: Any,
        model_factory: Callable[[], Any],
        fallback_factory: Callable[[], Any] | None = None,
        config: FundConfig = settings,
        poll_interval: float = 2.0,
        initial_view: str | None = None,
        instrument_search: InstrumentSearch | None = None,
    ) -> None:
        """Initialise the shell, optionally focused on one portfolio.

        Args:
            portfolio_id: Portfolio to focus, or ``None`` for the fund-wide
                landing (``optimizer`` opens the shell before a pick is made).
            session_factory: Callable returning a context-manager-managed
                SQLAlchemy Session for read ticks and the portfolio picker.
            persistence: Langgraph persistence bundle exposing ``.saver`` and
                ``.store`` (used by the data-bearing views in later phases).
            model_factory: Called lazily when the user acts; unused by the
                Phase-0 placeholder views.
            fallback_factory: Called lazily alongside ``model_factory`` to build
                the model the subagents retry on; ``None`` runs without one.
            config: Application settings; defaults to the process singleton.
            poll_interval: Refresh timer cadence in seconds.
            initial_view: Key of the view to show, one of
                :data:`~fund.tui.views.VIEW_SPECS`, or ``None`` for no preference.
                The last saved layout is restored when there is one, and this view
                becomes its active panel (taking the active panel's slot when it was
                not shown); without a saved layout the shell opens on this view, or
                on Posture when there is none.
            instrument_search: Called as ``instrument_search(query, limit)`` on a
                worker thread by the command bar; returns at most ``limit``
                instruments matching ``query``. ``None`` reads the universe through
                ``session_factory``.

        Raises:
            ValueError: ``initial_view`` is not the key of a view.
        """
        super().__init__()
        self._portfolio_id = portfolio_id
        self._session_factory = session_factory
        self._persistence = persistence
        self._model_factory = model_factory
        self._fallback_factory = fallback_factory
        self._config = config
        self._poll_interval = poll_interval
        self.last_status: str = ""
        self.last_worker: Worker[None] | None = None
        # ``_portfolio_ids`` / ``_runstate`` are headless-test hooks mirroring the
        # views' ``render_count``.
        self._portfolio_ids: list[uuid.UUID] = []
        self._runstate = "✓ idle"
        # Latches the header to ``▶ LIVE`` across poll ticks while a round streams,
        # so a mid-stream refresh does not repaint the DB-derived running glyph.
        self._streaming = False
        # When set, the live stream may advance; when cleared, it is held at a step
        # boundary while the user barges in. The stream worker waits on it between
        # steps; the barge-in overlay clears it on open and re-sets it on resolve, so it
        # is never left cleared (which would hang the worker).
        self._stream_resume = threading.Event()
        self._stream_resume.set()
        # Serialises the gate-mutating workers (see ``_single_flight``).
        self._action_lock = threading.Lock()
        # Held by a profile / run / stream thread for as long as it lives (see
        # ``_round_flight``).
        self._round_lock = threading.Lock()
        self._init_ask_state()
        self._init_workspace_state(initial_view, instrument_search)
        # Serialises mandate saves: ``exclusive=True`` only flags the older worker
        # cancelled while its thread keeps running, so two ctrl+s presses would
        # otherwise write the same portfolio at once.
        self._mandate_lock = threading.Lock()
        # A directive sent while the round is still streaming. ``respond`` needs the
        # run row committed and parked at its gate, neither of which holds until the
        # stream worker finishes, so it waits here and ``_deliver_queued_directive``
        # sends it (or drops it) once the stream ends.
        self._queued_directive: _QueuedDirective | None = None
        # Notification bus (poll-diff): attention keys already alerted, so a
        # still-pending gate/breach never re-toasts on the next tick.
        self._seen_attention: set[_AttentionKey] = set()
        self._awaiting_count = 0
        self._attention_degraded = False
        # Failing feed reads already logged, so a read that fails on every ~2s tick
        # writes one line per failure episode instead of one per tick.
        self._logged_attention_failures: set[str] = set()
        self.last_attention: list[str] = []  # headless-test hook (mirrors last_status)
        self._poll_inflight: set[str] = set()
        self._attention_read_inflight = False

    def _init_ask_state(self) -> None:
        """Set up the locks, counters and executor the Ask turns and history share."""
        # Held for the length of one Ask turn: the turns of a scope share one agent
        # thread, and ``exclusive=True`` only flags an older worker cancelled while its
        # thread keeps running.
        self._ask_lock = threading.Lock()
        # Questions dispatched and not yet finished, and whether a clear is running.
        # Both are touched on the event loop only, so a question still building its
        # model, or a clear that has not yet taken the lock, is already counted.
        self._ask_pending = 0
        self._ask_clearing = False
        # Earliest time a failed history load is retried, so a brief outage does not
        # switch saving off for the whole session and a long one is not hammered.
        self._ask_history_retry_at = 0.0
        # Every read, write and delete of the saved conversation runs here, one at a
        # time and in order, so a slow or stalled database never freezes the screen and
        # a clear cannot overtake the messages saved before it.
        self._ask_io = ThreadPoolExecutor(
            max_workers=1, thread_name_prefix="ask-history"
        )

    def _init_workspace_state(
        self, initial_view: str | None, instrument_search: InstrumentSearch | None
    ) -> None:
        """Check the initial view and set up what the workspace and its bar rely on."""
        self._initial_view = (
            None if initial_view is None else _require_view_key(initial_view)
        )
        self._start_view = self._initial_view or DEFAULT_VIEW
        self._instrument_search = instrument_search or default_instrument_search(
            self._session_factory
        )
        # What had focus before the command bar took it, so Escape can give it back.
        self._focus_before_bar = None
        # Without a store (a test, or a fund run without Postgres) the shell works as
        # it always did and keeps no layout.
        backing = getattr(self._persistence, "store", None)
        self._layout_store = (
            None if backing is None else LayoutStore(backing, _FUNCTION_KEYS)
        )
        # Every layout read and write runs here, one at a time and in order, so a slow
        # store never freezes the screen and the last change is the one that is kept.
        self._layout_io = ThreadPoolExecutor(
            max_workers=1, thread_name_prefix="workspace-layout"
        )
        # The layout the store holds or needs no write for, so the change posted by
        # showing it is not written back; and, until the saved layout has been read,
        # the default one on screen.
        self._layout_seen = None
        self._restore_baseline = None
        # Set once the exit has given the layout its turn, so it is not waited on twice.
        self._layout_flushed = False
        # What a handoff names while the active function is not one of the ten views.
        self._last_legacy_view = self._start_view

    # --- layout -------------------------------------------------------------

    def compose(self) -> ComposeResult:
        """Yield the header, the navigation row, the workspace, status line, footer."""
        yield Header()
        with Horizontal(id="shell-header", classes="shell-header"):
            yield Select(
                [],
                prompt="⟨fund-wide⟩",
                id="hdr-portfolio",
                classes="hdr-picker",
                allow_blank=True,
            )
            yield layout_selector()
            yield Static("● ARMED", id="hdr-mode")
            yield Static(self._runstate, id="hdr-runstate")
            yield Static("⏸0 awaiting", id="hdr-attention")
            yield Static("⚠ feed degraded", id="hdr-feed")
            # Last, so a narrow terminal clips the ticker before the mode and attention
            # indicators the operator must always see.
            yield ticker_indicator()
        yield from self._compose_nav()
        with Horizontal(id="shell-body", classes="shell-body"):
            yield Workspace(build_views(), initial=self._start_view, id="content")
        # Status text embeds exception messages (pydantic's "[type=..., input_..]") that
        # Textual would otherwise parse as markup and raise on.
        yield Static("", id="status-bar", classes="status-bar", markup=False)
        yield Footer()

    def _compose_nav(self) -> ComposeResult:
        """Yield the menu bar and the command bar on one row.

        The menu bar keeps its own width and the command bar takes the rest, so a
        24-row terminal loses no room to either.
        """
        with Horizontal(id="shell-nav"):
            yield MenuBar(LAYOUT_OPTIONS, id="menu-bar")
            yield CommandBar(self._instrument_search, id="command-bar")

    def on_mount(self) -> None:
        """Seed the portfolio picker, paint the run-state glyph, and start polling.

        The seeding runs with ``Select.Changed`` prevented (see :meth:`_apply_picker`),
        so it never reaches ``on_select_changed`` as a phantom pick.
        """
        # Seed the picker, then paint once the views have mounted and poll on the
        # cockpit's cadence (the placeholder views' refresh is a no-op counter bump
        # today).
        self._populate_picker()
        self._refresh_runstate()
        self.call_after_refresh(self._paint_landing)
        self._start_layout_restore()
        self.set_interval(self._poll_interval, self._poll)

    def _paint_landing(self) -> None:
        """First paint: repaint the landing view and move focus into it.

        Textual's auto-focus parks on the first focusable widget, the header portfolio
        picker, so without this the landing view's hinted keys (``d`` brief) and arrow
        selection stay dead until the user tabs in. The header stays reachable with
        shift+tab.
        """
        self._refresh()
        view = self._current_view()
        if view is not None:
            view.focus_primary()

    def on_resize(self, event: Resize) -> None:
        """Fold or unfold the menu bar and refit the workspace to the new size."""
        self.refit_menu_bar(event.size.width)
        self.refit_workspace(event.size)

    def action_help(self) -> None:
        """Open the help overlay listing the keymap (bound to ``?`` and ``F1``).

        ``?`` surfaces it for discoverability; ``F1`` fires even while a text input
        (e.g. the Ask input) holds focus, since a function key is not typed into a
        field. Escape dismisses it.
        """
        self.push_screen(HelpScreen())

    # --- navigation + refresh ----------------------------------------------

    def on_select_changed(self, event: Select.Changed) -> None:
        """Re-focus the shell on the picked portfolio (or fund-wide when blank).

        Scoped to the header picker: the layout selector (answered by
        ``WorkspaceMixin.on_select_changed``) and content views own other ``Select``
        widgets (e.g. the Mandate guardrail band), whose values are not portfolio ids —
        handling them here would send a non-UUID down ``uuid.UUID(...)``.

        A no-op pick is dropped: :meth:`focus_portfolio` assigns the ``Select`` a value
        that already equals the focus, and Textual dispatches the resulting
        ``Select.Changed`` *after* the assigning call returns — so the guard is value
        equality, not an "echo in progress" flag (async dispatch would already have
        cleared it). Re-seeding the options never reaches this handler:
        :meth:`_apply_picker` prevents the message. A real change updates the
        run-state glyph and repaints. The no-selection sentinel is ``Select.NULL``
        (the ``NoSelection`` singleton) — *not* ``Select.BLANK``, which resolves to
        ``Widget.BLANK is False`` and would send a blank pick down
        ``uuid.UUID("Select.NULL")``.
        """
        if event.select.id != "hdr-portfolio":
            return
        new_id = None if event.value is Select.NULL else uuid.UUID(str(event.value))
        if new_id == self._portfolio_id:
            return
        self._set_portfolio(new_id)
        self._refresh_runstate()
        self._refresh()

    def _poll(self) -> None:
        """Timer tick: refresh the run-state header, then repaint every visible view.

        The autonomy/run-state glyphs are re-read here (not in :meth:`_refresh`) so an
        external freeze/re-arm — from the scheduler or another session — reflects on the
        next tick instead of lingering stale until the next local action, without making
        every manual/test repaint also re-read the autonomy rows. A view that declares a
        :meth:`~fund.tui.views.ShellView.poll_task` reads on a worker thread (see
        :meth:`_poll_read_worker`); every other view repaints in place. A hidden view is
        not polled: it repaints when it is shown again.
        """
        if not self.is_running:
            # The timer outlives the widgets for a moment on shutdown; Textual clears
            # ``is_running`` before it empties the DOM, so a tick landing in that window
            # has nothing to paint. Any other NoMatches is a real bug and must surface.
            return
        self._sync_db_gate()
        self._refresh_runstate()
        self._sync_picker()
        self._poll_attention_off_loop()
        self._poll_visible_views()

    def _poll_visible_views(self) -> None:
        """Repaint each visible view, starting an off-loop read for the heavy ones.

        A view has at most one read in flight: a read slower than the tick would
        otherwise pile up threads, each repainting an already-superseded snapshot.
        The reads are tracked per view, so one slow view never holds up the others.
        """
        for view in self._visible_views():
            key = view.view_key
            if key in self._poll_inflight:
                continue
            task = view.poll_task()
            if task is None:
                view.refresh_view()
                continue
            self._poll_inflight.add(key)
            self._poll_read_worker(key, *task)

    @work(thread=True, group="poll")
    def _poll_read_worker(
        self, key: str, read: Callable[[], Any], apply: Callable[[Any], None]
    ) -> None:
        """Run a heavy view's read off the event loop, then paint it back on the loop.

        ``read`` and ``apply`` come from :meth:`~fund.tui.views.ShellView.poll_task`
        and ``key`` is the view that asked; this thread never queries the DOM. A
        failed read keeps the last paint rather than crashing the App.
        """
        try:
            result = read()
        except Exception:  # keep the poll loop alive on any read error
            result = None
        self.call_from_thread(self._finish_poll_read, key, apply, result)

    def _finish_poll_read(
        self, key: str, apply: Callable[[Any], None], result: Any
    ) -> None:
        """Free the view's poll slot and paint ``result`` (``None`` means it failed)."""
        self._poll_inflight.discard(key)
        # A read can come back while the cockpit is closing: as for a timer tick (see
        # ``_poll``), the widgets it would paint are being removed.
        if result is not None and self.is_running:
            apply(result)

    def _refresh(self) -> None:
        """Repaint every visible view from the read model — synchronous, test-callable.

        A single sync entry point a headless test can call directly instead of racing
        the poll timer. Runs the cross-portfolio notification bus first (fund-wide,
        independent of the views), then delegates to each visible
        :class:`~fund.tui.views.ShellView` for its repaint. A view that hosts editable
        inputs is responsible for keeping an unsaved edit across this repaint.
        """
        self._poll_attention()
        for view in self._visible_views():
            view.refresh_view()
            if isinstance(view, AskView):
                self._sync_ask_history(view)

    @property
    def workspace(self) -> Workspace:
        """The workspace that hosts the cockpit's views."""
        return self.query_one("#content", Workspace)

    def _current_view(self) -> ShellView | None:
        """The active panel's view, or ``None`` when the workspace shows none."""
        key = self.workspace.active_key
        if key is None:
            return None
        return self.workspace.view(key)

    def _visible_views(self) -> list[ShellView]:
        """The views of the visible panels, in slot order."""
        workspace = self.workspace
        return [workspace.view(key) for key in workspace.visible_keys()]

    def _active_view_of(self, key: str, cls: type[_V]) -> _V | None:
        """The view of function ``key`` when it is the active panel and a ``cls``.

        Every app-level key acts only on the pane the user is looking at, and a
        missing workspace (before mount, during shutdown) means there is none.

        Args:
            key: The function whose view is wanted, such as ``"audit"``.
            cls: The view class the caller drives.

        Returns:
            The view, or ``None`` when ``key`` is not the active panel or its view
            is not a ``cls``.
        """
        try:
            workspace = self.workspace
        except NoMatches:
            return None
        if workspace.active_key != key:
            return None
        view = workspace.view(key)
        return view if isinstance(view, cls) else None

    def focus_portfolio(self, portfolio_id: uuid.UUID) -> None:
        """Focus the shell on a portfolio picked inside a content view (Posture roster).

        Sets the same header context the picker does — updates ``_portfolio_id``,
        repaints the run-state glyph, and repaints the visible views — and keeps the
        header ``Select`` in sync (its echoed ``Select.Changed`` is dropped by
        ``on_select_changed``'s value-equality guard, since ``_portfolio_id`` already
        matches). The roster re-lists portfolios every tick, so a portfolio created
        since the picker was last seeded re-seeds it first; otherwise the header would
        keep showing a different portfolio from the one ``u`` / ``K`` / approvals act
        on, and re-choosing the old one would emit no change.
        """
        self._set_portfolio(portfolio_id)
        if portfolio_id not in self._portfolio_ids:
            # ``set_options`` blanks the Select first; that echo would otherwise read
            # as a fund-wide pick and drop the focus just set.
            with self.query_one("#hdr-portfolio", Select).prevent(Select.Changed):
                self._populate_picker()
        if portfolio_id in self._portfolio_ids:
            self.query_one("#hdr-portfolio", Select).value = str(portfolio_id)
        self._refresh_runstate()
        self._refresh()

    def action_open_brief(self) -> None:
        """Open the Daily brief for the focused portfolio (the Posture ``d`` tile).

        A programmatic view switch mirroring a menu choice
        (:meth:`~fund.tui._mixins.workspace.WorkspaceMixin._open_function`): shows the
        brief in the workspace, which reads the already-focused ``_portfolio_id``, then
        repaints. View-scoped to Posture (``PostureView.BINDINGS``) so it never
        clobbers the global ``b``.
        """
        self.workspace.show("brief")
        self._refresh()
        self.workspace.view("brief").focus()

    def _active_brief_view(self) -> DailyBriefView | None:
        """The Daily brief view when it is the active panel, else ``None``."""
        return self._active_view_of("brief", DailyBriefView)

    def action_open_deliberation(self) -> None:
        """Open the brief's day deliberation and preselect its run (the ↵ binding).

        Switches to the Deliberation view and calls
        :meth:`~fund.tui.views.DeliberationView.select_run` with the brief's
        most-recent-on-or-before run (``DailyBrief.deliberation_run_id``). A no-op with
        a hint off the brief or when the day resolves to no run (a never-run portfolio).
        """
        view = self._active_brief_view()
        if view is None:
            return
        run_id = view.brief.deliberation_run_id if view.brief else None
        if run_id is None:
            self._set_status("no deliberation for this day")
            return
        self.workspace.show("deliberation")
        self.query_one("#view-deliberation", DeliberationView).select_run(run_id)

    def action_export_brief(self) -> None:
        """Export the brief to ``daily-brief-<pf>-<asof>.md`` in the export directory.

        Bound to the ``e`` key.

        View-scoped to the brief (``DailyBriefView.BINDINGS``) so it does not collide
        with the global Audit export ``e``. Re-export overwrites (idempotent); a write
        failure surfaces on the status line. A silent no-op off the brief pane.
        """
        view = self._active_brief_view()
        if view is None or view.brief is None:
            return
        brief = view.brief
        name = f"daily-brief-{brief.portfolio_id}-{brief.asof.isoformat()}.md"
        try:
            written = view.export_markdown(str(export_path(name)))
        except OSError as exc:  # write failure → status bar, never crash
            self._set_status(f"export failed: {exc}")
            return
        self._set_status(f"exported brief to {written}")

    # Defined here rather than on ``AskMixin``: it reads ``_gate_text`` from this
    # module, so replacing that name on ``fund.tui.app`` makes the text unreadable.
    def _ask_approve_gate(self, run_id: uuid.UUID) -> str | None:
        """The gate text an Ask approve shows, or ``None`` when it cannot be read.

        Decisions refuses an approve whose gate has not rendered, so the user has
        always seen the gate they resolve; Ask holds itself to the same rule instead
        of confirming a bare gate id. Only gates other than ``place_orders`` get here,
        since Ask refuses a rebalance approve outright. Read on the event loop over a
        short session, like the target resolution that precedes it.
        """
        try:
            with self._session_factory() as session:
                gate = _gate_text(session, self._persistence.saver, run_id)
                session.rollback()
        except Exception:
            logger.warning("ask approve: gate unreadable", exc_info=True)
            return None
        return gate or None


def resolve_view(value: str | None) -> str | None:
    """Return the view key ``--view`` names, or ``None`` when it is absent.

    Args:
        value: The ``--view`` option as typed, or ``None`` when it was not given.
            The match is exact: a key in another case, with a space around it or
            empty is not a view.

    Returns:
        A key of :data:`~fund.tui.views.VIEW_SPECS`, or ``None`` for no preference,
        which lets the shell reopen the last saved layout.

    Raises:
        typer.BadParameter: ``value`` is not a view key; the message lists the keys.
    """
    import typer

    if value is None:
        return None
    try:
        return _require_view_key(value)
    except ValueError as exc:
        raise typer.BadParameter(str(exc), param_hint="--view") from exc


def launch(portfolio_id: uuid.UUID | None, view: str | None) -> None:
    """Build persistence, run the shell once and exit with the status it returned.

    The chat model stays lazy, so a bare launch needs no ``OLLAMA_API_KEY``; the
    persistence pool is closed however the shell ends. The exit status is the one the
    app returned (0 for a plain quit), so a caller can tell why the cockpit closed.

    Args:
        portfolio_id: Portfolio to focus, or ``None`` for the fund-wide landing.
        view: View key to show, or ``None`` for no preference: the shell then reopens
            the last saved layout, or Posture when there is none (see
            :func:`resolve_view`).

    Raises:
        typer.BadParameter: ``view`` is not a view key; nothing has been built yet.
        typer.Exit: Always once the shell has ended, carrying the app's status.
    """
    import typer

    from fund.agents.model import build_fallback, build_primary
    from fund.audit import setup_langgraph
    from fund.database import database_manager, get_session

    initial_view = resolve_view(view)
    persistence = setup_langgraph(settings)
    try:
        # Textual keeps ``sys.__stdout__`` from the moment the app is built.
        with native_output_dropped():
            app = ShellApp(
                portfolio_id,
                session_factory=get_session,
                persistence=persistence,
                model_factory=lambda: build_primary(settings),
                fallback_factory=lambda: build_fallback(settings),
                initial_view=initial_view,
            )
            app.watch_db_breaker(database_manager.breaker)
            app.run()
    finally:
        persistence.pool.close()
    raise typer.Exit(app.return_code or 0)


def main() -> None:
    """``fund-tui`` entrypoint: ``fund-tui [PORTFOLIO_ID] [--view KEY]``.

    The portfolio id is **optional**: no arg opens the fund-wide shell; ``fund-tui
    <uuid>`` focuses that portfolio. ``--view`` picks the view shown, in the last saved
    layout when there is one (Posture by default). Needs ``DATABASE_URL`` (for the
    checkpointer/store pool). ``typer`` is imported here (not at module top) to keep
    ``import fund.tui.app`` light.
    """
    import typer

    # typer reads the argument spec from the default value, so B008 cannot apply here.
    def _command(
        portfolio_id: uuid.UUID | None = typer.Argument(default=None),  # noqa: B008
        view: str | None = typer.Option(
            None, "--view", help=f"View to open on: {', '.join(_VIEW_KEYS)}."
        ),
    ) -> None:
        """Open the fund cockpit, optionally on one portfolio and view."""
        launch(portfolio_id, view)

    typer.run(_command)


if __name__ == "__main__":
    main()
