"""The chooser of the EST screen's estimation methods.

The dialog only collects a choice and dismisses with it; it reads and keeps nothing. Its
words are the program's own method names.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, ClassVar

from textual.containers import Horizontal, Vertical
from textual.screen import ModalScreen
from textual.widgets import Button, Checkbox, Static

from fund.lab_types import RETURN_METHODS, RISK_METHODS
from fund.tui._views.est_model import RETURN_LABELS, RISK_LABELS, MethodChoice

if TYPE_CHECKING:
    from collections.abc import Collection, Mapping, Sequence

    from textual.app import ComposeResult
    from textual.binding import BindingType

__all__ = ["ChooseMethodsScreen"]

_RETURN_PREFIX = "return"
_RISK_PREFIX = "risk"
_APPLY_ID = "methods-apply"


class ChooseMethodsScreen(ModalScreen[MethodChoice | None]):
    """A modal with a checkbox for each method, return beside risk.

    Apply dismisses the checked methods in the library's order; Cancel and ``Escape``
    dismiss ``None``. A greyed method cannot be changed and keeps what it was.

    Args:
        choice: The methods switched on when the dialog opens.
        greyed: Risk methods that cannot be switched now.
    """

    DEFAULT_CSS = """
    ChooseMethodsScreen { align: center middle; }
    .method-dialog {
        width: 60; max-width: 100%; height: auto; max-height: 100%; padding: 1 2;
        border: thick $accent; background: $surface;
    }
    .method-title { height: auto; padding-bottom: 1; }
    .method-columns { height: auto; }
    .method-column { width: 1fr; height: auto; }
    .method-heading { height: auto; text-style: bold; }
    .method-actions { height: auto; padding-top: 1; }
    .method-actions Button { margin-right: 2; }
    """

    BINDINGS: ClassVar[list[BindingType]] = [("escape", "cancel", "Cancel")]

    def __init__(self, choice: MethodChoice, greyed: Collection[str]) -> None:
        super().__init__()
        self._choice = choice
        self._greyed = frozenset(greyed)

    def compose(self) -> ComposeResult:
        """Yield the two columns of checkboxes, and Apply | Cancel."""
        with Vertical(classes="method-dialog"):
            yield Static("Methods to compare", classes="method-title", markup=False)
            with Horizontal(classes="method-columns"):
                with Vertical(classes="method-column"):
                    yield Static("Expected return", classes="method-heading")
                    yield from self._boxes(
                        _RETURN_PREFIX,
                        RETURN_METHODS,
                        RETURN_LABELS,
                        self._choice.returns,
                    )
                with Vertical(classes="method-column"):
                    yield Static("Risk", classes="method-heading")
                    yield from self._boxes(
                        _RISK_PREFIX, RISK_METHODS, RISK_LABELS, self._choice.risks
                    )
            with Horizontal(classes="method-actions"):
                yield Button("Apply", variant="primary", id=_APPLY_ID)
                yield Button("Cancel")

    def on_button_pressed(self, event: Button.Pressed) -> None:
        """Apply returns the checked methods; any other button cancels."""
        event.stop()
        self.dismiss(self._chosen() if event.button.id == _APPLY_ID else None)

    def action_cancel(self) -> None:
        """``Escape`` dismisses the dialog as a cancel."""
        self.dismiss(None)

    def _boxes(
        self,
        prefix: str,
        methods: Sequence[str],
        labels: Mapping[str, str],
        chosen: Collection[str],
    ) -> ComposeResult:
        for method in methods:
            greyed = method in self._greyed
            yield Checkbox(
                f"⊘ {labels[method]}" if greyed else labels[method],
                value=method in chosen and not greyed,
                compact=True,
                disabled=greyed,
                id=f"{prefix}-{method}",
            )

    def _chosen(self) -> MethodChoice:
        # By id: the hygiene guard reads a ``.query(`` call as an ORM one.
        returns = tuple(
            method
            for method in RETURN_METHODS
            if self.query_one(f"#{_RETURN_PREFIX}-{method}", Checkbox).value
        )
        risks = tuple(
            method
            for method in RISK_METHODS
            if (
                method in self._choice.risks
                if method in self._greyed
                else self.query_one(f"#{_RISK_PREFIX}-{method}", Checkbox).value
            )
        )
        return MethodChoice(returns, risks)
