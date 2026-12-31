"""The form of the VIEWS screen: what a view is about and the figure it takes.

The form offers only what the chosen kind of figure allows, collects one view and
dismisses with it; it reads and keeps nothing. Every name shown is stripped of control
characters and drawn as plain text, never markup.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, ClassVar

from rich.text import Text
from textual.containers import Horizontal, Vertical
from textual.screen import ModalScreen
from textual.widgets import Button, Checkbox, Input, Select, Static

from fund.lab_types import Subject, View, ViewKind
from fund.tui._views.views_form_model import (
    KIND_OPTIONS,
    FormError,
    FormNames,
    kind_hint,
    multiple_allowed,
    other_options,
    relation_options,
    subject_options,
    typed_view,
    unit_words,
)

if TYPE_CHECKING:
    from collections.abc import Sequence

    from textual.app import ComposeResult
    from textual.binding import BindingType
    from textual.widget import Widget

__all__ = ["AddViewScreen"]


class AddViewScreen(ModalScreen[View | None]):
    """A modal that types one view on the names of a source.

    ``Enter`` in the value field and ``Add view`` dismiss the view; ``Cancel`` and
    ``Escape`` dismiss ``None``. What cannot be read as a view is said in the form,
    which then stays open.

    Args:
        source: The names and sectors a view can be typed on, with at least one name.
    """

    DEFAULT_CSS = """
    AddViewScreen { align: center middle; }
    .view-dialog {
        width: 68; height: auto; max-height: 100%; padding: 0 2;
        border: thick $accent; background: $surface;
    }
    .view-dialog > Static { height: auto; }
    .view-title { text-style: bold; padding-bottom: 1; }
    .view-row { height: auto; margin-bottom: 1; }
    .view-label { width: 16; }
    .view-row Select { width: 1fr; }
    .view-row Input { width: 16; margin-right: 1; }
    #view-unit { width: 1fr; }
    #view-error { color: $error; }
    .view-buttons { height: auto; margin-top: 1; }
    .view-buttons Button { margin-right: 2; }
    """

    BINDINGS: ClassVar[list[BindingType]] = [("escape", "cancel", "Cancel")]

    def __init__(self, source: FormNames) -> None:
        super().__init__()
        self._source = source
        self._offered: dict[str, list[tuple[str, object]]] = {}

    def compose(self) -> ComposeResult:
        """Yield one row per part of a view, then the hint, the error and buttons."""
        kind = KIND_OPTIONS[0][1]
        subjects = subject_options(kind, self._source)
        others = other_options(kind, subjects[0][1], self._source)
        with Vertical(classes="view-dialog"):
            yield Static("Add a view", classes="view-title", markup=False)
            yield self._row("Figure", self._select("view-kind", KIND_OPTIONS))
            yield self._row("Of", self._select("view-subject", subjects))
            yield self._row(
                "Compared with",
                self._select("view-other", others),
                id="view-other-row",
            )
            yield self._row(
                "Relation", self._select("view-relation", relation_options(kind))
            )
            yield self._row(
                "Value",
                Input(id="view-value", compact=True),
                Static("", id="view-unit", markup=False),
            )
            yield self._row(
                "", Checkbox("a multiple of before", id="view-multiple", compact=True)
            )
            yield Static("", id="view-hint", markup=False)
            yield Static("", id="view-error", markup=False)
            with Horizontal(classes="view-buttons"):
                yield Button("Add view", id="view-add", compact=True)
                yield Button("Cancel", id="view-cancel", compact=True)

    def _row(self, label: str, *widgets: Widget, id: str | None = None) -> Horizontal:
        name = Static(label, classes="view-label", markup=False)
        return Horizontal(name, *widgets, classes="view-row", id=id)

    def _select(self, key: str, options: Sequence[tuple[str, object]]) -> Select:
        self._offered[key] = list(options)
        return Select(
            [(Text(label), value) for label, value in options],
            id=key,
            allow_blank=False,
            compact=True,
        )

    def on_mount(self) -> None:
        """Say the units of the first kind and put the keyboard on it."""
        self._follow()
        self.query_one("#view-kind", Select).focus()

    def on_select_changed(self, event: Select.Changed) -> None:
        """Offer what the parts chosen so far allow."""
        event.stop()
        self._say("")
        self._follow()

    def on_checkbox_changed(self, event: Checkbox.Changed) -> None:
        """Name the units a multiple is typed in."""
        event.stop()
        self._say("")
        self._follow()

    def on_input_changed(self, event: Input.Changed) -> None:
        """Drop what was said about the figure typed before."""
        event.stop()
        self._say("")

    def _say(self, error: str) -> None:
        self.query_one("#view-error", Static).update(Text(error))

    def _offer(self, key: str, options: Sequence[tuple[str, object]]) -> None:
        """Give a select new options, keeping its choice when still offered."""
        if self._offered[key] == list(options):
            return
        self._offered[key] = list(options)
        select = self.query_one(f"#{key}", Select)
        chosen = select.value
        select.set_options((Text(label), value) for label, value in options)
        if any(value == chosen for _, value in options):
            select.value = chosen

    def _chosen(self, key: str) -> Any:
        # No select of the form can be left blank, so each holds one of its values.
        return self.query_one(f"#{key}", Select).value

    def _kind(self) -> ViewKind:
        return self._chosen("view-kind")

    def _subject(self) -> Subject:
        return self._chosen("view-subject")

    def _other(self) -> Subject | None:
        if not self.query_one("#view-other-row").display:
            return None
        return self._chosen("view-other")

    def _follow(self) -> None:
        kind = self._kind()
        self._offer("view-subject", subject_options(kind, self._source))
        self._offer("view-relation", relation_options(kind))
        others = other_options(kind, self._subject(), self._source)
        self.query_one("#view-other-row").display = bool(others)
        if others:
            self._offer("view-other", others)
        self._follow_multiple(kind)

    def _follow_multiple(self, kind: ViewKind) -> None:
        multiple = self.query_one("#view-multiple", Checkbox)
        multiple.disabled = not multiple_allowed(kind, self._other())
        if multiple.disabled and multiple.value:
            multiple.value = False
        units = unit_words(kind, multiple.value)
        self.query_one("#view-unit", Static).update(Text(units))
        hint = kind_hint(kind, sector=self._subject().is_sector)
        self.query_one("#view-hint", Static).update(Text(hint))

    def on_input_submitted(self, event: Input.Submitted) -> None:
        """``Enter`` in the value field adds the view."""
        event.stop()
        self._submit()

    def on_button_pressed(self, event: Button.Pressed) -> None:
        """Add the view, or cancel."""
        event.stop()
        if event.button.id == "view-add":
            self._submit()
        else:
            self.dismiss(None)

    def _submit(self) -> None:
        try:
            view = typed_view(
                self._kind(),
                self._subject(),
                self._chosen("view-relation"),
                self.query_one("#view-value", Input).value,
                other=self._other(),
                times_current=self.query_one("#view-multiple", Checkbox).value,
            )
        except FormError as problem:
            self._say(str(problem))
            return
        self.dismiss(view)

    def action_cancel(self) -> None:
        """``Escape`` dismisses the dialog as a cancel."""
        self.dismiss(None)
