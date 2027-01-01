"""The modal screens the ``fund-tui`` shell pushes over its views.

Confirm, order edit, scope pick and rationale confirm guard the consequential
actions; the data job form collects a job's arguments; the help overlay lists the
keymap.
"""

from __future__ import annotations

import re
from typing import TYPE_CHECKING, ClassVar

from portopt_db.data_jobs import ArgSpec, DataJob, DataJobError, validate_args
from textual.app import ComposeResult
from textual.containers import Horizontal, Vertical
from textual.screen import ModalScreen
from textual.widgets import Button, Input, Static

from fund.text_safety import strip_control

if TYPE_CHECKING:
    from collections.abc import Collection, Mapping

    from textual.binding import BindingType


class ConfirmScreen(ModalScreen[bool]):
    """A modal stating an irreversible consequence, awaiting a deliberate choice.

    Pushed before an undo-less action (the killswitch, approving a rebalance gate's
    candidate): it renders the spelled-out consequence over a Confirm | Cancel row and
    dismisses ``True`` only on an explicit Confirm, ``False`` on Cancel or ``escape``
    — so nothing irreversible fires without a second, deliberate step.

    Args:
        prompt: The consequence text shown above the buttons.
    """

    DEFAULT_CSS = """
    ConfirmScreen { align: center middle; }
    .confirm-dialog {
        width: 60; height: auto; max-height: 90%; overflow-y: auto; padding: 1 2;
        border: thick $error; background: $surface;
    }
    .confirm-prompt { height: auto; color: $warning; }
    .confirm-actions { height: auto; align-horizontal: center; padding-top: 1; }
    """

    # The dialog opens right after the Enter that submitted the triggering turn, so a
    # key repeat lands on whatever holds focus: that must be the harmless button.
    AUTO_FOCUS: ClassVar[str | None] = "#confirm-no"

    BINDINGS: ClassVar[list[BindingType]] = [("escape", "cancel", "Cancel")]

    def __init__(self, prompt: str) -> None:
        super().__init__()
        self._prompt = prompt

    def compose(self) -> ComposeResult:
        """Yield the consequence prompt above a Confirm | Cancel button row."""
        with Vertical(classes="confirm-dialog"):
            yield Static(self._prompt, classes="confirm-prompt", markup=False)
            with Horizontal(classes="confirm-actions"):
                yield Button("Confirm", variant="error", id="confirm-yes")
                yield Button("Cancel", variant="primary", id="confirm-no")

    def on_button_pressed(self, event: Button.Pressed) -> None:
        """Resolve the dialog: Confirm dismisses ``True``, else ``False``."""
        self.dismiss(event.button.id == "confirm-yes")

    def action_cancel(self) -> None:
        """``escape`` dismisses the dialog as a cancel — a no-op for the caller."""
        self.dismiss(False)


def _parse_weights(
    raw: str, *, allowed: Collection[str] | None = None
) -> dict[str, float]:
    """Parse a ``"ticker:weight, …"`` edit string into a weights mapping.

    Args:
        raw: Comma-separated ``ticker:weight`` pairs the user typed.
        allowed: The tickers an edit may name (the gate's proposed names). When
            given, each typed ticker is resolved to its canonical spelling (exact
            match first, then case-insensitive) and anything outside the set is
            rejected, so a typo can never reach the order path as a phantom holding.

    Returns:
        The parsed ``{ticker: weight}`` mapping (risk invariants are left to
        ``apply_action("edit")``; this guards the textual shape and the ticker set).

    Raises:
        ValueError: A pair is missing its ``ticker``/``weight``, the weight is not a
            float, the ticker is not in ``allowed`` or appears twice — surfaced
            inline so a typo never dismisses the editor.
    """
    known = frozenset(allowed) if allowed is not None else None
    folded = {name.upper(): name for name in known} if known is not None else {}
    weights: dict[str, float] = {}
    for part in raw.split(","):
        ticker, _, weight = part.partition(":")
        ticker = ticker.strip()
        if not ticker or not weight.strip():
            raise ValueError(f"bad entry {part.strip()!r}; use ticker:weight")
        if known is not None and ticker not in known:
            resolved = folded.get(ticker.upper())
            if resolved is None:
                raise ValueError(
                    f"unknown ticker {ticker!r}; not among the proposed tickers"
                )
            ticker = resolved
        if ticker in weights:
            raise ValueError(f"duplicate ticker {ticker!r}")
        try:
            weights[ticker] = float(weight)
        except ValueError:
            raise ValueError(f"bad weight for {ticker!r}") from None
    return weights


class OrderEditScreen(ModalScreen["dict[str, float] | None"]):
    """A modal to edit the gate's proposed target weights before committing.

    Pre-fills the optimizer's proposed ``{ticker: weight}`` as an editable line; on
    Commit (or ``↵``) it parses the text and — if well-formed — dismisses the edited
    mapping, which the caller threads through ``apply_action("edit")``. A parse error
    or a ticker outside the proposed set surfaces inline (the editor stays open);
    Cancel / ``escape`` / empty dismiss ``None``. The proposed tickers are the only
    names an edit may use. Risk invariants (long-only, fully-invested) are enforced
    downstream.

    Args:
        weights: The proposed target weights to pre-fill.
    """

    DEFAULT_CSS = """
    OrderEditScreen { align: center middle; }
    .edit-dialog {
        width: 70; height: auto; padding: 1 2;
        border: thick $accent; background: $surface;
    }
    .edit-prompt { height: auto; color: $warning; }
    .edit-error { height: auto; color: $error; }
    .edit-actions { height: auto; align-horizontal: center; padding-top: 1; }
    .edit-actions Button { margin: 0 1; }
    """

    BINDINGS: ClassVar[list[BindingType]] = [("escape", "cancel", "Cancel")]

    def __init__(self, weights: dict[str, float]) -> None:
        super().__init__()
        self._weights = weights

    def compose(self) -> ComposeResult:
        """Yield the prompt, the pre-filled weights input, an error line, actions."""
        with Vertical(classes="edit-dialog"):
            yield Static(
                "edit target weights (ticker:weight, comma-separated)",
                classes="edit-prompt",
            )
            yield Input(
                value=", ".join(
                    f"{ticker}:{weight:.10g}"
                    for ticker, weight in sorted(self._weights.items())
                ),
                id="edit-weights",
            )
            yield Static("", id="edit-error", classes="edit-error", markup=False)
            with Horizontal(classes="edit-actions"):
                yield Button("Commit", variant="primary", id="edit-commit")
                yield Button("Cancel", id="edit-cancel")

    def on_button_pressed(self, event: Button.Pressed) -> None:
        """Commit submits the edited weights; any other button cancels."""
        if event.button.id == "edit-commit":
            self._submit()
        else:
            self.dismiss(None)

    def on_input_submitted(self, event: Input.Submitted) -> None:
        """``↵`` in the weights field submits the edit."""
        self._submit()

    def action_cancel(self) -> None:
        """``escape`` dismisses the editor as a cancel (a caller no-op)."""
        self.dismiss(None)

    def _submit(self) -> None:
        """Dismiss the parsed weights, surfacing a parse error inline instead."""
        raw = self.query_one("#edit-weights", Input).value.strip()
        if not raw:
            self.dismiss(None)
            return
        try:
            edited = _parse_weights(raw, allowed=self._weights)
        except ValueError as exc:
            self.query_one("#edit-error", Static).update(f"⚠ {exc}")
            return
        self.dismiss(edited)


class ScopePickScreen(ModalScreen["str | None"]):
    """A modal offering a scope choice (each button a deliberate, consequential pick).

    Used by the killswitch (``run`` / ``portfolio`` / ``fund``) and re-arm
    (``portfolio`` / ``fund``): the prompt spells out each scope's consequence and every
    scope button dismisses its value; Cancel / ``escape`` dismiss ``None``.

    Args:
        prompt: The consequence text shown above the scope buttons.
        scopes: ``(label, value)`` pairs; each becomes a button dismissing ``value``.
    """

    DEFAULT_CSS = """
    ScopePickScreen { align: center middle; }
    .scope-dialog {
        width: 70; height: auto; padding: 1 2;
        border: thick $error; background: $surface;
    }
    .scope-prompt { height: auto; color: $warning; }
    .scope-actions { height: auto; align-horizontal: center; padding-top: 1; }
    .scope-actions Button { margin: 0 1; }
    """

    # Every scope button is consequential, so a stray Enter right after the opening
    # keypress must land on Cancel rather than the first scope.
    AUTO_FOCUS: ClassVar[str | None] = "#scope-cancel"

    BINDINGS: ClassVar[list[BindingType]] = [("escape", "cancel", "Cancel")]

    def __init__(self, prompt: str, scopes: list[tuple[str, str]]) -> None:
        super().__init__()
        self._prompt = prompt
        self._scopes = scopes

    def compose(self) -> ComposeResult:
        """Yield the consequence prompt above one button per scope, plus Cancel."""
        with Vertical(classes="scope-dialog"):
            yield Static(self._prompt, classes="scope-prompt")
            with Horizontal(classes="scope-actions"):
                for label, value in self._scopes:
                    yield Button(label, variant="error", id=f"scope-{value}")
                yield Button("Cancel", variant="primary", id="scope-cancel")

    def on_button_pressed(self, event: Button.Pressed) -> None:
        """Dismiss the picked scope value; Cancel dismisses ``None``."""
        bid = event.button.id or ""
        if bid == "scope-cancel" or not bid.startswith("scope-"):
            self.dismiss(None)
        else:
            self.dismiss(bid[len("scope-") :])

    def action_cancel(self) -> None:
        """``escape`` dismisses the picker as a cancel (a caller no-op)."""
        self.dismiss(None)


class RationaleConfirmScreen(ModalScreen["str | None"]):
    """A confirm that is gated on a non-empty rationale (the fund-re-arm ceremony).

    Confirm stays disabled until the user types a rationale; confirming dismisses
    the (stripped) rationale, which the caller records on the audit row. Cancel /
    ``escape`` / an empty confirm dismiss ``None``.

    Args:
        prompt: The consequence text shown above the rationale field.
    """

    DEFAULT_CSS = """
    RationaleConfirmScreen { align: center middle; }
    .rationale-dialog {
        width: 70; height: auto; padding: 1 2;
        border: thick $error; background: $surface;
    }
    .rationale-prompt { height: auto; color: $warning; }
    .rationale-actions { height: auto; align-horizontal: center; padding-top: 1; }
    .rationale-actions Button { margin: 0 1; }
    """

    BINDINGS: ClassVar[list[BindingType]] = [("escape", "cancel", "Cancel")]

    def __init__(self, prompt: str) -> None:
        super().__init__()
        self._prompt = prompt

    def compose(self) -> ComposeResult:
        """Yield the prompt, the required rationale field, and a gated Confirm row."""
        with Vertical(classes="rationale-dialog"):
            yield Static(self._prompt, classes="rationale-prompt")
            yield Input(placeholder="rationale (required)", id="rationale-text")
            with Horizontal(classes="rationale-actions"):
                yield Button(
                    "Confirm", variant="error", id="rationale-yes", disabled=True
                )
                yield Button("Cancel", variant="primary", id="rationale-no")

    def on_input_changed(self, event: Input.Changed) -> None:
        """Enable Confirm only while the rationale field is non-empty."""
        self.query_one("#rationale-yes", Button).disabled = not event.value.strip()

    def on_button_pressed(self, event: Button.Pressed) -> None:
        """Confirm dismisses the rationale; any other button cancels."""
        if event.button.id == "rationale-yes":
            self._submit()
        else:
            self.dismiss(None)

    def on_input_submitted(self, event: Input.Submitted) -> None:
        """``↵`` confirms when a rationale is present."""
        self._submit()

    def action_cancel(self) -> None:
        """``escape`` dismisses as a cancel (a caller no-op)."""
        self.dismiss(None)

    def _submit(self) -> None:
        """Dismiss the stripped rationale, or ``None`` when it is empty."""
        rationale = self.query_one("#rationale-text", Input).value.strip()
        self.dismiss(rationale or None)


# The one data job whose optional fields have no scheduler setting behind them.
ADD_INSTRUMENT_JOB = "add-instrument"

_INPUT_ID_PREFIX = "data-arg-"
_FORM_ERROR_ID = "data-form-error"
_FORM_SUBMIT_ID = "data-form-submit"
_WHOLE_NUMBER = re.compile(r"-?[0-9]+")
_TRUE_WORDS = frozenset({"true", "yes", "y", "1", "on"})
_FALSE_WORDS = frozenset({"false", "no", "n", "0", "off"})
_REQUIRED_HINT = "required"
_SCHEDULER_DEFAULT_HINT = "blank = the scheduler's default"
_LEFT_OUT_HINT = "blank = leave it out"
# What a pattern-checked field looks like, which its regular expression cannot say.
_FORMAT_HINTS = {
    "period": "such as 5y, 6mo, 30d, ytd or max",
    "backfill": "START:END, such as 2026-01-01:2026-01-31",
    "yahoo_ticker": "such as VGOV.L",
    "isin": "12 characters, such as IE00B4L5Y983",
}


def _prefill(spec: ArgSpec) -> str:
    """The text a field starts with: its default, or empty when it has none."""
    if spec.default is None:
        return ""
    if isinstance(spec.default, bool):
        return "true" if spec.default else "false"
    return str(spec.default)


def _blank_hint(job: DataJob, spec: ArgSpec) -> str:
    """What leaving the field blank does, shown while the field is empty."""
    if spec.required:
        return _REQUIRED_HINT
    if spec.default is not None:
        return f"blank = {_prefill(spec)}"
    return _LEFT_OUT_HINT if job.name == ADD_INSTRUMENT_JOB else _SCHEDULER_DEFAULT_HINT


def _bounds_phrase(spec: ArgSpec) -> str:
    low, high = spec.minimum, spec.maximum
    if low is not None and high is not None:
        return f"{low} to {high}"
    if low is not None:
        return f"at least {low}"
    if high is not None:
        return f"at most {high}"
    return ""


def _label_details(spec: ArgSpec) -> str:
    """The choices, bounds or format a field's label names beside its title."""
    if spec.kind == "choice":
        return ", ".join(spec.choices)
    if spec.kind == "bool":
        return "true or false"
    bounds = _bounds_phrase(spec)
    if spec.kind == "int":
        return f"whole number, {bounds}" if bounds else "whole number"
    if spec.pattern:
        return _FORMAT_HINTS.get(spec.key, "")
    return f"{bounds} characters" if bounds else ""


def _field_label(spec: ArgSpec) -> str:
    details = _label_details(spec)
    return f"{spec.label} ({details})" if details else spec.label


def _whole_number(spec: ArgSpec, text: str) -> int:
    if _WHOLE_NUMBER.fullmatch(text):
        try:
            return int(text)
        except ValueError:
            # int() refuses a digit string past the interpreter's length limit.
            pass
    raise DataJobError(f"{spec.label} must be a whole number.")


def _truth_value(spec: ArgSpec, text: str) -> bool:
    word = text.lower()
    if word in _TRUE_WORDS:
        return True
    if word in _FALSE_WORDS:
        return False
    raise DataJobError(f"{spec.label} must be true or false.")


def _typed_value(spec: ArgSpec, text: str) -> object:
    """Read a field's text as the type its argument takes.

    Raises:
        DataJobError: The text is no whole number for an ``int`` argument, or no
            true/false word for a ``bool`` one.
    """
    if spec.kind == "int":
        return _whole_number(spec, text)
    if spec.kind == "bool":
        return _truth_value(spec, text)
    return text


def form_arguments(job: DataJob, texts: Mapping[str, str]) -> dict[str, object]:
    """Turn what a data job form holds into the arguments of a start request.

    Each field's text is read as its argument's type, so a number reaches
    :func:`~portopt_db.data_jobs.validate_args` as an ``int`` and a flag as a
    ``bool``. A blank field is left out, never sent as an empty string or a made-up
    default: the job's own default applies, and an argument with none (``workers``)
    stays unset so the scheduler's setting decides.

    Args:
        job: The data job the form belongs to.
        texts: The text of each field, keyed by the argument's key.

    Returns:
        The validated arguments, safe to store and to build the command line from.

    Raises:
        DataJobError: A value cannot be read as its type, or the job's own checks
            refuse the arguments; the message names the field and is fit to show.
    """
    typed: dict[str, object] = {}
    for spec in job.args:
        text = texts.get(spec.key, "").strip()
        if text:
            typed[spec.key] = _typed_value(spec, text)
    return validate_args(job.name, typed)


class DataJobFormScreen(ModalScreen["dict[str, object] | None"]):
    """A modal collecting the arguments of one ingestion data job.

    One field per argument of the job, with its default filled in and its choices,
    bounds or format in the label. Submitting reads the fields through
    :func:`form_arguments` and dismisses the validated arguments; a value that does
    not read or validate shows its reason inline and the form stays open. Cancel and
    ``escape`` dismiss ``None``.

    Args:
        job: The data job whose arguments the form collects.
    """

    DEFAULT_CSS = """
    DataJobFormScreen { align: center middle; }
    .data-form-dialog {
        width: 78; height: auto; max-height: 95%; overflow-y: auto; padding: 1 2;
        border: thick $accent; background: $surface;
    }
    .data-form-title { height: auto; color: $warning; padding-bottom: 1; }
    .data-form-label { height: auto; }
    .data-form-error { height: auto; color: $error; }
    .data-form-actions { height: auto; align-horizontal: center; padding-top: 1; }
    .data-form-actions Button { margin: 0 1; }
    """

    BINDINGS: ClassVar[list[BindingType]] = [("escape", "cancel", "Cancel")]

    def __init__(self, job: DataJob) -> None:
        super().__init__()
        self._job = job

    def compose(self) -> ComposeResult:
        """Yield the job's title, one labelled field per argument, and the actions."""
        with Vertical(classes="data-form-dialog"):
            yield Static(
                f"portopt {self._job.name}\n{self._job.description}",
                classes="data-form-title",
                markup=False,
            )
            for spec in self._job.args:
                yield Static(
                    _field_label(spec), classes="data-form-label", markup=False
                )
                yield Input(
                    value=_prefill(spec),
                    placeholder=_blank_hint(self._job, spec),
                    compact=True,
                    id=f"{_INPUT_ID_PREFIX}{spec.key}",
                )
            yield Static("", id=_FORM_ERROR_ID, classes="data-form-error", markup=False)
            with Horizontal(classes="data-form-actions"):
                yield Button("Continue", variant="primary", id=_FORM_SUBMIT_ID)
                yield Button("Cancel", id="data-form-cancel")

    def on_button_pressed(self, event: Button.Pressed) -> None:
        """Continue submits the fields; any other button cancels."""
        if event.button.id == _FORM_SUBMIT_ID:
            self._submit()
        else:
            self.dismiss(None)

    def on_input_submitted(self, event: Input.Submitted) -> None:
        """``↵`` in a field submits the form."""
        self._submit()

    def action_cancel(self) -> None:
        """``escape`` dismisses the form as a cancel (a caller no-op)."""
        self.dismiss(None)

    def _submit(self) -> None:
        """Dismiss the validated arguments, or show why they are refused and stay."""
        texts = {
            spec.key: self.query_one(f"#{_INPUT_ID_PREFIX}{spec.key}", Input).value
            for spec in self._job.args
        }
        try:
            arguments = form_arguments(self._job, texts)
        except DataJobError as refusal:
            self.query_one(f"#{_FORM_ERROR_ID}", Static).update(
                f"⚠ {strip_control(str(refusal))}"
            )
            return
        self.dismiss(arguments)


# The keymap the help overlay lists: the global shortcuts plus the view-scoped ones
# (kept in sync with ShellApp.BINDINGS, each view's BINDINGS and ChartView's mouse
# handlers and BINDINGS). It is packed to fit a
# 24-row, 80-column terminal with the Close button visible, so a line is at most 76
# columns wide (the dialog's content width) and the body at most 21 lines (24 rows less
# the border and the header row): a new line needs another one freed. The stored-data
# screens share family lines (scroll, paging, a mode of their own) that name each one by
# its code, rather than a line each; the analysis screens say once what they share.
_HELP_TEXT = """\
GLOBAL a approve  r reject  k killswitch  K re-arm  ctrl+s save constraints
 o override risk limit  n new portfolio  p inputs  u run now  b barge in
 Audit t actor  f overrides  g this-pf  e export   menu bar: ↵ picks ↑/↓ esc
 tab/shift+tab focus  / command bar  ?/F1 help  q quit  MOUSE titles/buttons
CHARTS wheel zooms at the pointer, drag pans, click pins the crosshair;
       ←/→ move it, +/- zoom, 0 resets; range buttons, GP style buttons
FUND  Posture d brief  Constraints x remove  Deliberation f follow  x expand
 Decisions     ↵ pick gate / candidate (a confirms)  e edit weights  s steer
 Performance  ↵ drill into a holding (the NAV chart takes the CHARTS keys)
 Ask ↵ ask, /clear, e export  Daily brief ←/→ day, ↵ deliberation, e export
 RISK PORT CORR EST VIEWS OPT FRONT  s/w source/window x/X out/back r reload
 PORT m c h CORR l v m h ↵ ⌫ EST l m VIEWS l c d m z ↑↓ OPT l c d m h v ↵ ↑↓
 RISK m FRONT l z c j h m v ← → LIST s/w source/window l c m d +/- i linked
 Data          l launch the selected job  d add instrument (each asks first)
 Stack         s start  h stop  m migrate  c setup  i status (all ask first)
 DES ANR HDS INS EVT OMON MIX  ↑ ↓ PgUp PgDn Home End scroll  r reload
 SEC FIL N CAL TOP HOLD TICKETS ECO FX MKTS LIST  ↑ ↓ move ↵ opens  r reload
 SEC FIL N CAL TOP  PgUp PgDn Home End jump   CAL 1-4 calendar  w window
 ANR INS FIL N CAL TOP n/p page OMON n/p expiry FIL 1-7 form MKTS ECO FX esc
 FA            1-6 mode  y annual  m quarterly  g chart  esc back  r reload
 TABLE         n/p page f filter c cols h hidden g chart e CSV esc back"""


class HelpScreen(ModalScreen[None]):
    """A dismissable overlay listing the global + view-scoped keymap.

    Pushed by the help action (``?`` / ``F1``); ``escape`` or the Close button dismisses
    it. A read-only reference — it mutates nothing.
    """

    DEFAULT_CSS = """
    HelpScreen { align: center middle; }
    .help-dialog {
        width: 80; max-width: 100%; height: auto; max-height: 100%; padding: 0 1;
        border: thick $accent; background: $surface;
    }
    .help-header { height: 1; }
    .help-title { width: 1fr; text-style: bold; color: $accent; }
    .help-body { height: auto; }
    """

    BINDINGS: ClassVar[list[BindingType]] = [("escape", "close_help", "Close")]

    def compose(self) -> ComposeResult:
        """Yield the title with a Close button beside it, then the keymap body."""
        with Vertical(classes="help-dialog"):
            with Horizontal(classes="help-header"):
                yield Static("optimizer — keymap", classes="help-title")
                yield Button("Close", variant="primary", id="help-close", compact=True)
            yield Static(_HELP_TEXT, id="help-body", classes="help-body")

    def on_button_pressed(self, event: Button.Pressed) -> None:
        """Any button dismisses the overlay."""
        self.dismiss(None)

    def action_close_help(self) -> None:
        """``escape`` dismisses the overlay."""
        self.dismiss(None)
