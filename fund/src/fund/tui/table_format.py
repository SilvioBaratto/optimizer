"""How a database value looks in the table browser, and how its text reaches the screen.

Cells hold text nobody here wrote (news and filing titles, free-text notes), so two
things matter beyond looks: Rich must draw it literally, never as markup, and a raw
terminal escape in it must not reach the terminal. :func:`format_cell` and
:func:`as_text` are the one way a cell becomes something the screen draws.

At import time this needs only the standard library, Rich, ``portopt_db.table_browser``
(standard library only) and :mod:`fund.text_safety`, so the cockpit import stays light.
"""

from __future__ import annotations

import datetime as dt
import json
from decimal import Decimal

from portopt_db.table_browser import ColumnKind
from rich.text import Text

from fund.text_safety import strip_control

__all__ = ["as_text", "format_cell"]

NULL_TEXT = "NULL"
# Two quote characters, so an empty string cannot be mistaken for NULL.
EMPTY_STRING_TEXT = '""'
_TRUE_TEXT = "true"
_FALSE_TEXT = "false"
# A JSON value is a whole document in one cell; past this it only pushes the other
# columns off the screen.
_JSON_CELL_CHARS = 60
_ELLIPSIS = "…"
_BINARY_TYPES = (bytes, bytearray, memoryview)
_NUMBER_TYPES = (int, float, Decimal)
# A table row is one line high, so a line break inside a cell would break the grid.
_ONE_LINE = str.maketrans({"\n": " ", "\t": " "})


def as_text(text: str) -> Text:
    """Wrap untrusted text in a Rich ``Text`` that draws it literally.

    The text is never parsed for markup, so ``[red]x[/]`` shows as those characters,
    and terminal control and escape characters are removed so none reaches the
    terminal. Line feeds and tabs are kept, for a pane that shows a whole value.

    Args:
        text: The text to show, as it came from the database or a user.

    Returns:
        A ``Text`` with no spans.
    """
    return Text(strip_control(text))


def format_cell(value: object, kind: ColumnKind) -> str:
    """Return the one-line text a table cell shows for a database value.

    ``None`` is ``NULL`` and an empty string is ``""``, so the two differ. A boolean
    is ``true`` or ``false`` whatever the kind. A date is ISO and a timestamp is ISO
    with a space and whole seconds, plus its offset when it has one. In a
    ``NUMBER`` column an ``int``, ``float`` or ``Decimal`` has thousands separators
    and no trailing zeros, and is never in scientific notation. Binary shows its
    size, not its bytes, and a JSON value shows as sorted-key JSON of at most 60
    characters, ending in an ellipsis when it was cut. Anything else is its
    ``str()``. Control and escape characters are removed and line breaks become
    spaces, so the result is safe to draw and stays on one line.

    Args:
        value: The value as the driver returned it.
        kind: The column's kind; it decides how a number is shown.

    Returns:
        The text to draw; wrap it with :func:`as_text` before handing it to Rich.
    """
    return strip_control(_describe(value, kind)).translate(_ONE_LINE)


def _describe(value: object, kind: ColumnKind) -> str:
    if value is None:
        return NULL_TEXT
    if isinstance(value, str):
        return value or EMPTY_STRING_TEXT
    if isinstance(value, bool):
        return _TRUE_TEXT if value else _FALSE_TEXT
    if isinstance(value, _BINARY_TYPES):
        return f"(binary {memoryview(value).nbytes} bytes)"
    if isinstance(value, dt.date):
        return _date_text(value)
    if isinstance(value, dict | list):
        return _json_text(value)
    if kind is ColumnKind.NUMBER and isinstance(value, _NUMBER_TYPES):
        return _number_text(value)
    return str(value)


def _date_text(value: dt.date) -> str:
    # A datetime is a date too, so it is the case to tell apart first.
    if isinstance(value, dt.datetime):
        return value.isoformat(sep=" ", timespec="seconds")
    return value.isoformat()


def _json_text(value: dict[str, object] | list[object]) -> str:
    # ``ensure_ascii`` stays on: a non-ASCII control or direction-override character
    # in untrusted JSON is then written as an escape sequence instead of being drawn.
    text = json.dumps(value, sort_keys=True, default=str)
    if len(text) <= _JSON_CELL_CHARS:
        return text
    return text[: _JSON_CELL_CHARS - len(_ELLIPSIS)] + _ELLIPSIS


def _number_text(value: int | float | Decimal) -> str:
    if isinstance(value, int):
        return f"{value:,}"
    # ``repr`` of a float is its shortest exact text; going through it keeps 0.1 as
    # 0.1 instead of the binary expansion.
    exact = value if isinstance(value, Decimal) else Decimal(repr(value))
    # The ``f`` presentation never switches to an exponent, whatever the scale.
    text = format(exact, ",f")
    if "." in text:
        text = text.rstrip("0").rstrip(".")
    return text
