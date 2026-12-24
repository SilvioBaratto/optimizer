"""Cell text for the table browser: what a value looks like and what is never drawn.

Table cells hold untrusted text (news and filing titles, free-text notes), so a cell
must reach the screen as literal characters: no Rich markup, no terminal escape.
"""

from __future__ import annotations

import datetime as dt
import subprocess
import sys
import textwrap
import uuid
from decimal import Decimal

import pytest
from portopt_db.table_browser import ColumnKind
from rich.text import Text

from fund.tui.table_format import as_text, format_cell


def test_null_and_empty_string_look_different() -> None:
    assert format_cell(None, ColumnKind.TEXT) == "NULL"
    assert format_cell("", ColumnKind.TEXT) == '""'
    assert format_cell(None, ColumnKind.NUMBER) == "NULL"


@pytest.mark.parametrize(
    ("value", "shown"),
    [
        (1234567, "1,234,567"),
        (-1234567, "-1,234,567"),
        (0, "0"),
        (Decimal("12.50"), "12.5"),
        (Decimal("1234567.800"), "1,234,567.8"),
        (Decimal("100"), "100"),
        (Decimal("100.00"), "100"),
        (Decimal("-0.50"), "-0.5"),
        (1234.5, "1,234.5"),
        (2.0, "2"),
        (0.1, "0.1"),
    ],
)
def test_numbers_get_thousands_separators(value: object, shown: str) -> None:
    assert format_cell(value, ColumnKind.NUMBER) == shown


@pytest.mark.parametrize(
    ("value", "shown"),
    [
        (Decimal("1E+3"), "1,000"),
        (Decimal("0.0000001"), "0.0000001"),
        (Decimal("1E-9"), "0.000000001"),
        (Decimal("1E+22"), "10,000,000,000,000,000,000,000"),
        (1e-7, "0.0000001"),
    ],
)
def test_a_number_is_never_shown_in_scientific_notation(
    value: object, shown: str
) -> None:
    assert format_cell(value, ColumnKind.NUMBER) == shown


@pytest.mark.parametrize("value", [float("nan"), float("inf"), Decimal("NaN")])
def test_a_number_without_a_magnitude_is_shown_by_name(value: object) -> None:
    assert format_cell(value, ColumnKind.NUMBER) in {"NaN", "Infinity"}


@pytest.mark.parametrize("kind", list(ColumnKind))
def test_booleans_are_words_whatever_the_kind(kind: ColumnKind) -> None:
    assert format_cell(True, kind) == "true"
    assert format_cell(False, kind) == "false"


def test_dates_and_timestamps_are_iso() -> None:
    naive = dt.datetime(2026, 12, 12, 9, 5, 7, 123456)
    aware = dt.datetime(2026, 12, 12, 9, 5, 7, tzinfo=dt.timezone.utc)

    assert format_cell(dt.date(2026, 12, 12), ColumnKind.DATE) == "2026-12-12"
    assert format_cell(naive, ColumnKind.TIMESTAMP) == "2026-12-12 09:05:07"
    assert format_cell(aware, ColumnKind.TIMESTAMP) == "2026-12-12 09:05:07+00:00"


def test_json_is_compacted_with_sorted_keys() -> None:
    shown = format_cell({"b": 1, "a": [1, 2]}, ColumnKind.JSON)

    assert shown == '{"a": [1, 2], "b": 1}'
    assert format_cell(["x", 2], ColumnKind.JSON) == '["x", 2]'


def test_json_is_cut_with_an_ellipsis() -> None:
    shown = format_cell({"key": "x" * 200}, ColumnKind.JSON)

    assert shown.endswith("…")
    assert len(shown) == 60
    assert shown.startswith('{"key": "xxx')


def test_json_of_exactly_the_limit_is_not_cut() -> None:
    value = ["y" * 56]  # the brackets and the quotes make it 60 characters

    shown = format_cell(value, ColumnKind.JSON)

    assert len(shown) == 60
    assert not shown.endswith("…")


def test_json_with_a_value_json_cannot_hold_still_shows() -> None:
    shown = format_cell({"when": dt.date(2026, 1, 2)}, ColumnKind.JSON)

    assert shown == '{"when": "2026-01-02"}'


def test_binary_shows_its_size() -> None:
    assert format_cell(b"\x00\x01\x02", ColumnKind.BINARY) == "(binary 3 bytes)"
    assert format_cell(memoryview(b"abcd"), ColumnKind.BINARY) == "(binary 4 bytes)"
    assert format_cell(b"", ColumnKind.BINARY) == "(binary 0 bytes)"


def test_other_values_are_shown_as_their_text() -> None:
    identifier = uuid.UUID("aaaaaaaa-0000-0000-0000-00000000000a")

    assert format_cell(identifier, ColumnKind.UUID) == str(identifier)
    assert format_cell("n/a", ColumnKind.NUMBER) == "n/a"
    assert format_cell(7, ColumnKind.TEXT) == "7"


def test_markup_in_a_cell_is_drawn_literally() -> None:
    cell = as_text("[red]x[/]")

    assert isinstance(cell, Text)
    assert cell.plain == "[red]x[/]"
    assert cell.spans == []
    assert format_cell("[red]x[/]", ColumnKind.TEXT) == "[red]x[/]"


def test_a_markup_link_and_an_emoji_code_stay_literal() -> None:
    cell = as_text("[link=https://evil.example]go[/link] :smile:")

    assert cell.plain == "[link=https://evil.example]go[/link] :smile:"
    assert cell.spans == []


def test_escape_and_control_characters_are_removed() -> None:
    raw = "a\x1b[31mb\x07\x9b2Jc\x00"

    shown = format_cell(raw, ColumnKind.TEXT)
    drawn = as_text(raw).plain

    for forbidden in ("\x1b", "\x07", "\x9b", "\x00"):
        assert forbidden not in shown
        assert forbidden not in drawn


def test_an_escape_inside_a_json_cell_is_removed() -> None:
    shown = format_cell({"title": "\x1b]0;pwned\x07"}, ColumnKind.JSON)

    assert "\x1b" not in shown
    assert "\x07" not in shown


def test_a_cell_stays_on_one_line() -> None:
    assert format_cell("a\r\nb\tc\nd", ColumnKind.TEXT) == "a b c d"


def test_as_text_keeps_line_breaks_for_a_detail_pane() -> None:
    assert as_text("a\nb\x1b").plain == "a\nb"


def test_cell_text_modules_are_import_light() -> None:
    code = textwrap.dedent(
        """
        import sys
        import fund.tui.table_export
        import fund.tui.table_format
        forbidden = {
            "deepagents",
            "langgraph",
            "optimizer",
            "skfolio",
            "sqlalchemy",
            "textual",
        }
        leaked = sorted({m.split(".")[0] for m in sys.modules} & forbidden)
        assert not leaked, leaked
        for module in ("fund.observe", "fund.readers"):
            assert module not in sys.modules, module
        print("ok")
        """
    )
    result = subprocess.run(  # noqa: S603 — fixed argv, our own interpreter
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
    )

    assert result.returncode == 0, result.stderr
    assert "ok" in result.stdout
