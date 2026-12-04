"""The cockpit workspace: panels that each host one registered function.

Re-exports the function registry with its action chips, the layout model, the layout
store, the command-bar grammar and widget, the menu bar, the two layout dialogs and the
choice the open dialog returns, the ticker protocol a view implements to follow the
workspace ticker, and the panel and workspace widgets that draw the layout. Keep this
package import-light: no ``deepagents``, ``langgraph``, ``optimizer`` or ``skfolio`` at
module scope.
"""

from __future__ import annotations

from fund.tui.workspace.command import (
    COMMAND_CHARS,
    ParsedCommand,
    parse_command,
    suggest_functions,
)
from fund.tui.workspace.commandbar import CommandBar
from fund.tui.workspace.dialogs import (
    LayoutChoice,
    NameLayoutScreen,
    OpenLayoutScreen,
)
from fund.tui.workspace.layout import (
    DEFAULT_LAYOUT,
    SLOT_COUNT,
    Arrangement,
    LayoutSpec,
    clean_label,
    fit_arrangement,
    layout_from_record,
    layout_to_record,
)
from fund.tui.workspace.menubar import MenuBar
from fund.tui.workspace.panel import Panel
from fund.tui.workspace.registry import (
    FUNCTIONS,
    GROUPS,
    LEGACY_KEYS,
    Accepts,
    ActionChip,
    FunctionSpec,
    chips_for,
    find_function,
    functions_by_group,
    get_function,
)
from fund.tui.workspace.store import LayoutStore
from fund.tui.workspace.ticker import TickerAware
from fund.tui.workspace.workspace import Workspace

__all__ = [
    "COMMAND_CHARS",
    "DEFAULT_LAYOUT",
    "FUNCTIONS",
    "GROUPS",
    "LEGACY_KEYS",
    "SLOT_COUNT",
    "Accepts",
    "ActionChip",
    "Arrangement",
    "CommandBar",
    "FunctionSpec",
    "LayoutChoice",
    "LayoutSpec",
    "LayoutStore",
    "MenuBar",
    "NameLayoutScreen",
    "OpenLayoutScreen",
    "Panel",
    "ParsedCommand",
    "TickerAware",
    "Workspace",
    "chips_for",
    "clean_label",
    "find_function",
    "fit_arrangement",
    "functions_by_group",
    "get_function",
    "layout_from_record",
    "layout_to_record",
    "parse_command",
    "suggest_functions",
]
