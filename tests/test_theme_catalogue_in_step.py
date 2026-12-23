"""Guard: the themes the TOP screen offers are those ingestion tags news with.

``fund`` may not import ingestion, so the TOP screen keeps its own list of the macro
themes with the words its chips show. The test reads both files with ``ast``, never
imports either, and fails when a theme is added, dropped or renamed on one side only.
"""

from __future__ import annotations

import ast
from pathlib import Path

from ._ast_values import module_value

_REPO_ROOT = Path(__file__).resolve().parents[1]
_NEWS = _REPO_ROOT / "ingestion" / "app" / "services" / "market_data" / "yfinance"
_INGESTION = _NEWS / "news" / "macro_news.py"
_VIEWS = _REPO_ROOT / "fund" / "src" / "fund" / "tui" / "_views"
_CATALOGUE = _VIEWS / "top_model.py"


def _ingestion_themes() -> set[str]:
    tree = ast.parse(_INGESTION.read_text(encoding="utf-8"))
    (enum,) = [
        node
        for node in tree.body
        if isinstance(node, ast.ClassDef) and node.name == "MacroTheme"
    ]
    return {
        ast.literal_eval(statement.value)
        for statement in enum.body
        if isinstance(statement, ast.Assign)
    }


def _offered_themes() -> list[str | None]:
    value = module_value(_CATALOGUE.read_text(encoding="utf-8"), "THEMES")
    assert isinstance(value, ast.Tuple), "THEMES is no tuple literal"
    themes = []
    for call in value.elts:
        assert isinstance(call, ast.Call), "THEMES holds something but ThemeChoice(...)"
        themes.append(ast.literal_eval(call.args[0]))
    return themes


def test_the_screen_offers_every_theme_once_after_all_of_them() -> None:
    every, *themes = _offered_themes()

    assert every is None
    assert sorted(themes) == sorted(_ingestion_themes())
