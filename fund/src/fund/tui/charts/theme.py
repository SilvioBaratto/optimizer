"""The chart colours: the only place in the engine that names one.

A series carries a theme key, never a colour, so the whole look can change here and a
test can check that every key resolves. Direction is never shown by colour alone; the
glyphs and signs that go with it live in the drawing code.
"""

from __future__ import annotations

from rich.style import Style

COLOR_AXIS = "#9ca3af"
COLOR_GRID = "#374151"
COLOR_LABEL = "#d1d5db"
COLOR_PRICE = "#e5e7eb"
COLOR_BENCHMARK = "#f59e0b"
COLOR_VOLUME = "#6b7280"
COLOR_DRAWDOWN = "#b45454"
COLOR_UP = "#22c55e"
COLOR_DOWN = "#ef4444"
COLOR_CROSS = "#ffffff"

# Blue for the lowest bucket, a flat grey in the middle, red for the highest. The steps
# are linear in RGB between the ends, so every bucket stays distinct on a dark terminal.
HEAT_PALETTE: tuple[str, ...] = (
    "#2563eb",
    "#3a68ce",
    "#4f6eb2",
    "#637395",
    "#787878",
    "#916464",
    "#aa4f4f",
    "#c33c3c",
    "#dc2626",
)
HEAT_BUCKET_LIMIT = len(HEAT_PALETTE) // 2

_DEFAULT_KEY = ""


def _build_styles() -> dict[str, Style]:
    styles = {
        _DEFAULT_KEY: Style(),
        "axis": Style(color=COLOR_AXIS),
        "grid": Style(color=COLOR_GRID),
        "label": Style(color=COLOR_LABEL),
        "price": Style(color=COLOR_PRICE),
        "benchmark": Style(color=COLOR_BENCHMARK),
        "volume": Style(color=COLOR_VOLUME),
        "drawdown": Style(color=COLOR_DRAWDOWN),
        "up": Style(color=COLOR_UP),
        "down": Style(color=COLOR_DOWN),
        "cross": Style(color=COLOR_CROSS, bold=True),
    }
    for bucket, color in zip(
        range(-HEAT_BUCKET_LIMIT, HEAT_BUCKET_LIMIT + 1), HEAT_PALETTE, strict=True
    ):
        styles[f"heat:{bucket}"] = Style(color=color)
    return styles


_STYLES = _build_styles()


def style_for(key: str) -> Style:
    """Return the Rich style a theme key stands for.

    The keys are ``""`` (no colour), ``axis``, ``grid``, ``label``, ``price``,
    ``benchmark``, ``volume``, ``drawdown``, ``up``, ``down``, ``cross`` and
    ``heat:-4`` to ``heat:4``. The heat keys run from blue (negative) through a neutral
    grey at ``heat:0`` to red (positive).

    Args:
        key: Theme key carried by a series or a drawing step.

    Returns:
        The style for the key. An unknown key gets the plain style, so a mistyped key
        draws uncoloured instead of stopping the chart.
    """
    return _STYLES.get(key, _STYLES[_DEFAULT_KEY])
