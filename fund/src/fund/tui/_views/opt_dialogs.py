"""The dialogs that choose from a list and that type an optimiser row's settings.

A chooser asks for one of a list, such as which optimiser a new row runs; the form shows
a row's settings, greyed as :mod:`fund.tui._views.opt_form_model` says and greyed again
at every change. Neither writes anything: each dismisses what was chosen, or ``None``.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, ClassVar, cast

from rich.text import Text
from textual.containers import Horizontal, Vertical, VerticalScroll
from textual.screen import ModalScreen
from textual.widgets import Button, Checkbox, Input, OptionList, Select, Static

from fund.opt_types import LABEL_CHARS, Optimiser, OptRow
from fund.tui._views.opt_form_model import (
    OPTIMISER_NAMES,
    Field,
    FieldKind,
    FormError,
    FormSource,
    RowForm,
    member_choices,
    takes_input,
)

if TYPE_CHECKING:
    from collections.abc import Iterable, Sequence

    from textual.app import ComposeResult
    from textual.binding import BindingType
    from textual.widget import Widget

__all__ = ["ChooseOptimiserScreen", "ChooseScreen", "RowFormScreen"]

_MEMBERS_TITLE = "Combines these rows (two or more), as copies:"
_HINT = (
    "A blank field follows the profile or the default. Only what you change is kept."
)


class ChooseScreen(ModalScreen[Any]):
    """A modal that asks for one of a list of choices.

    ``Enter`` or a click dismisses the value of the choice; ``Cancel`` and ``Escape``
    dismiss ``None``.

    Args:
        title: The question asked.
        choices: ``(words, value)`` for each choice.
        current: The value to open on; the first choice when it is not among them.
    """

    DEFAULT_CSS = """
    ChooseScreen { align: center middle; }
    .opt-chooser {
        width: 40; height: auto; max-height: 100%; padding: 0 2;
        border: thick $accent; background: $surface;
    }
    .opt-chooser > Static { height: auto; text-style: bold; }
    .opt-chooser > OptionList { height: auto; max-height: 16; }
    .opt-chooser > Button { margin-top: 1; }
    """

    BINDINGS: ClassVar[list[BindingType]] = [("escape", "cancel", "Cancel")]

    def __init__(
        self,
        title: str,
        choices: Sequence[tuple[str, object]],
        current: object = None,
    ) -> None:
        super().__init__()
        self._title = title
        self._words = [words for words, _ in choices]
        self._values = [value for _, value in choices]
        found = current in self._values
        self._opening = self._values.index(current) if found else 0

    def compose(self) -> ComposeResult:
        """Yield the choices above ``Cancel``."""
        with Vertical(classes="opt-chooser"):
            yield Static(self._title, markup=False)
            yield OptionList(*self._words, id="opt-choices")
            yield Button("Cancel", id="opt-cancel", compact=True)

    def on_mount(self) -> None:
        """Put the keyboard on the choice to open on."""
        choices = self.query_one(OptionList)
        choices.highlighted = self._opening
        choices.focus()

    def on_option_list_option_selected(self, event: OptionList.OptionSelected) -> None:
        """Dismiss the value picked."""
        event.stop()
        self.dismiss(self._values[event.option_index])

    def on_button_pressed(self, event: Button.Pressed) -> None:
        """Cancel."""
        event.stop()
        self.dismiss(None)

    def action_cancel(self) -> None:
        """``Escape`` dismisses the dialog as a cancel."""
        self.dismiss(None)


class ChooseOptimiserScreen(ChooseScreen):
    """A :class:`ChooseScreen` of which optimiser a new row runs."""

    def __init__(self) -> None:
        names = [(OPTIMISER_NAMES[each], each) for each in Optimiser]
        super().__init__("Which optimiser?", names)


class RowFormScreen(ModalScreen[OptRow | None]):
    """A modal that shows a row's label and settings and dismisses the typed row.

    ``Enter`` in a field and ``Save`` dismiss the row; ``Cancel`` and ``Escape``
    dismiss ``None``. What cannot be read is said under the fields, which then stay
    open. The settings scroll; the message and the buttons stay below them.

    Args:
        row: The row to change, or a new one with no settings.
        source: The source on screen.
        others: ``(number, row)`` of every other row, for a stacking row to combine.
        title: What the dialog is headed.

    Attributes:
        HAS_LABEL: Whether the form asks for the row's label.
        SETTINGS: The settings asked for; ``None`` for all the optimiser's.
    """

    HAS_LABEL: ClassVar[bool] = True
    SETTINGS: ClassVar[tuple[str, ...] | None] = None

    DEFAULT_CSS = """
    RowFormScreen { align: center middle; }
    .opt-dialog {
        width: 76; height: 100%; padding: 0 2;
        border: thick $accent; background: $surface;
    }
    .opt-title { height: auto; text-style: bold; }
    #opt-form-body { height: 1fr; }
    .opt-row { height: auto; }
    .opt-label { width: 22; }
    .opt-row Input { width: 14; margin-right: 1; }
    .opt-row Input.opt-wide { width: 40; }
    .opt-row Select { width: 30; margin-right: 1; }
    .opt-unit { width: 1fr; }
    .opt-why, .opt-hint { height: auto; padding-left: 22; color: $text-muted; }
    .opt-note { height: auto; }
    #opt-error { height: auto; color: $error; }
    .opt-buttons { height: auto; }
    .opt-buttons Button { margin-right: 2; }
    """

    BINDINGS: ClassVar[list[BindingType]] = [("escape", "cancel", "Cancel")]

    def __init__(
        self,
        row: OptRow,
        source: FormSource,
        others: Sequence[tuple[str, OptRow]] = (),
        *,
        title: str,
    ) -> None:
        super().__init__()
        self._form = RowForm(row, source, self.SETTINGS)
        stacking = row.optimiser is Optimiser.STACKING
        self._members = member_choices(row, others) if stacking else ()
        self._title = title
        self._controls: dict[str, Input | Select | Checkbox] = {}
        self._boxes: list[Checkbox] = []

    def compose(self) -> ComposeResult:
        """Yield the fields, which scroll, above the message and the buttons."""
        with Vertical(classes="opt-dialog"):
            yield Static(self._title, classes="opt-title", markup=False)
            with VerticalScroll(id="opt-form-body", can_focus=False):
                yield from self._compose_fields()
            yield Static("", id="opt-error", markup=False)
            with Horizontal(classes="opt-buttons"):
                yield Button("Save", id="opt-save", compact=True)
                yield Button("Cancel", id="opt-cancel", compact=True)

    def on_mount(self) -> None:
        """Grey what does not act and put the keyboard on the first field."""
        self._follow()
        self._first_control().focus()

    def on_select_changed(self, event: Select.Changed) -> None:
        """Grey again for the choice made."""
        event.stop()
        self._edited()

    def on_checkbox_changed(self, event: Checkbox.Changed) -> None:
        """Grey again for the box ticked."""
        event.stop()
        self._edited()

    def on_input_changed(self, event: Input.Changed) -> None:
        """Grey again for the figure typed."""
        event.stop()
        self._edited()

    def on_input_submitted(self, event: Input.Submitted) -> None:
        """``Enter`` in a field saves."""
        event.stop()
        self._submit()

    def on_button_pressed(self, event: Button.Pressed) -> None:
        """Save, or cancel."""
        event.stop()
        if event.button.id == "opt-save":
            self._submit()
        else:
            self.dismiss(None)

    def action_cancel(self) -> None:
        """``Escape`` dismisses the dialog as a cancel."""
        self.dismiss(None)

    def _first_control(self) -> Widget:
        if self.HAS_LABEL:
            return self.query_one("#opt-label", Input)
        open_fields = (each for each in self._controls.values() if not each.disabled)
        return next(open_fields, self.query_one("#opt-save", Button))

    def _compose_fields(self) -> Iterable[Widget]:
        row = self._form.row
        if self.HAS_LABEL:
            label = Input(
                row.label,
                placeholder=OPTIMISER_NAMES[row.optimiser],
                id="opt-label",
                compact=True,
                max_length=LABEL_CHARS,
                classes="opt-wide",
            )
            yield self._line("Label", label)
        if row.optimiser is Optimiser.STACKING:
            yield from self._compose_members()
        for field in self._form.fields:
            yield from self._compose_field(field)
        yield Static(_HINT, classes="opt-note", markup=False)

    def _compose_members(self) -> Iterable[Widget]:
        yield Static(_MEMBERS_TITLE, classes="opt-note", markup=False)
        for number, choice in enumerate(self._members):
            box = Checkbox(
                Text(choice.words),
                choice.chosen,
                id=f"opt-member-{number}",
                compact=True,
            )
            self._boxes.append(box)
            yield box

    def _compose_field(self, field: Field) -> Iterable[Widget]:
        unit = Static("", id=f"opt-unit-{field.key}", classes="opt-unit", markup=False)
        control = self._controls[field.key] = self._control(field)
        yield self._line(field.label, control, unit)
        yield Static("", id=f"opt-why-{field.key}", classes="opt-why", markup=False)
        hint = self._form.hint(field)
        if hint:
            yield Static(hint, classes="opt-hint", markup=False)

    def _control(self, field: Field) -> Input | Select | Checkbox:
        opening = self._form.opening[field.key]
        name = f"opt-field-{field.key}"
        if field.kind is FieldKind.FLAG:
            return Checkbox("yes", bool(opening), id=name, compact=True)
        if field.kind is FieldKind.CHOICE:
            return Select(
                [(Text(words), value) for words, value in field.choices],
                value=opening,
                allow_blank=False,
                id=name,
                compact=True,
            )
        wide = "opt-wide" if field.kind is FieldKind.SHARES else ""
        return Input(str(opening), id=name, compact=True, classes=wide)

    def _line(self, label: str, *widgets: Widget) -> Horizontal:
        name = Static(label, classes="opt-label", markup=False)
        return Horizontal(name, *widgets, classes="opt-row")

    def _typed(self) -> dict[str, str | bool]:
        # No select of the form can be left blank, so each control holds a str or bool.
        return {
            key: cast("str | bool", control.value)
            for key, control in self._controls.items()
        }

    def _edited(self) -> None:
        self._say("")
        self._follow()

    def _say(self, error: str) -> None:
        self.query_one("#opt-error", Static).update(Text(error))

    def _follow(self) -> None:
        """Grey each field for what is typed now, and say why."""
        typed = self._typed()
        reasons = self._form.reasons(typed)
        for field in self._form.fields:
            key = field.key
            self._controls[key].disabled = not takes_input(key, reasons)
            why = self.query_one(f"#opt-why-{key}", Static)
            why.update(Text(reasons.get(key, "")))
            why.display = key in reasons
            unit = self.query_one(f"#opt-unit-{key}", Static)
            unit.update(Text(self._form.unit_of(field, typed)))
        self._mark_boxes()

    def _mark_boxes(self) -> None:
        """Say in words which boxes are ticked, since the box shows it by colour."""
        for choice, box in zip(self._members, self._boxes, strict=True):
            box.label = Text(f"{'● ' if box.value else '  '}{choice.words}")
        for control in self._controls.values():
            if isinstance(control, Checkbox):
                control.label = "yes" if control.value else "no"

    def _submit(self) -> None:
        members = [
            choice.row
            for choice, box in zip(self._members, self._boxes, strict=True)
            if box.value
        ]
        label = self.query_one("#opt-label", Input).value if self.HAS_LABEL else ""
        try:
            row = self._form.row_from(label, self._typed(), members)
        except FormError as problem:
            self._say(str(problem))
            if problem.key is not None:
                self._controls[problem.key].focus()
            return
        self.dismiss(row)
