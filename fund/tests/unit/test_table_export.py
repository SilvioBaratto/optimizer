"""The table browser's CSV export: private file, capped rows, no spreadsheet formulas.

Cells come from untrusted text, so a string that a spreadsheet would evaluate gets a
leading apostrophe; numbers are written as they are, so a negative one stays a number.
"""

from __future__ import annotations

import csv
import datetime as dt
import itertools
import stat
from collections.abc import Iterator
from decimal import Decimal
from pathlib import Path

import pytest
from portopt_db.table_browser import EXPORT_ROW_CAP

from fund.tui.exports import export_path
from fund.tui.table_export import ExportResult, write_table_csv


@pytest.fixture
def target(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setenv("FUND_EXPORT_DIR", str(tmp_path))
    return export_path("table.csv")


def _read(path: Path) -> list[list[str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.reader(handle))


@pytest.mark.parametrize("trigger", ["=cmd", "+1", "-x", "@a", "\tx", "\rx"])
def test_formula_triggers_in_strings_are_neutralised(
    target: Path, trigger: str
) -> None:
    write_table_csv(target, ["title"], [[trigger]])

    assert _read(target) == [["title"], ["'" + trigger]]


def test_formula_triggers_in_the_header_are_neutralised(target: Path) -> None:
    write_table_csv(target, ["=HYPERLINK('http://evil')", "ok"], [])

    assert _read(target) == [["'=HYPERLINK('http://evil')", "ok"]]


def test_a_string_without_a_trigger_is_left_alone(target: Path) -> None:
    write_table_csv(target, ["a", "b"], [["safe, with a comma", "two\nlines"]])

    assert _read(target)[1] == ["safe, with a comma", "two\nlines"]


def test_numbers_are_not_touched(target: Path) -> None:
    rows = [[Decimal("-5.2"), -3, -1.5, 0, Decimal("1234567.80")]]

    write_table_csv(target, list("abcde"), rows)

    assert _read(target)[1] == ["-5.2", "-3", "-1.5", "0", "1234567.80"]


def test_dates_and_booleans_are_written_plainly(target: Path) -> None:
    moment = dt.datetime(2026, 12, 12, 9, 5, 7, tzinfo=dt.timezone.utc)
    rows = [[dt.date(2026, 12, 12), moment, True, False]]

    write_table_csv(target, list("abcd"), rows)

    assert _read(target)[1] == [
        "2026-12-12",
        "2026-12-12 09:05:07+00:00",
        "True",
        "False",
    ]


def test_the_cap_is_flagged(target: Path) -> None:
    rows = [[1], [2], [3]]

    result = write_table_csv(target, ["n"], rows, cap=2)

    assert result == ExportResult(rows=2, capped=True)
    assert _read(target) == [["n"], ["1"], ["2"]]


def test_exactly_the_cap_is_not_capped(target: Path) -> None:
    result = write_table_csv(target, ["n"], [[1], [2]], cap=2)

    assert result == ExportResult(rows=2, capped=False)


def test_fewer_rows_than_the_cap_are_not_capped(target: Path) -> None:
    result = write_table_csv(target, ["n"], [[1]], cap=5)

    assert result == ExportResult(rows=1, capped=False)


def test_no_rows_writes_the_header_only(target: Path) -> None:
    result = write_table_csv(target, ["a", "b"], [])

    assert result == ExportResult(rows=0, capped=False)
    assert _read(target) == [["a", "b"]]


def test_a_negative_cap_is_refused_before_the_file_is_touched(target: Path) -> None:
    with pytest.raises(ValueError, match="negative"):
        write_table_csv(target, ["n"], [[1]], cap=-1)

    assert not target.exists()


def test_a_zero_cap_writes_the_header_and_flags_the_cut(target: Path) -> None:
    result = write_table_csv(target, ["n"], [[1]], cap=0)

    assert result == ExportResult(rows=0, capped=True)
    assert _read(target) == [["n"]]


def test_the_default_cap_is_the_export_row_cap(target: Path) -> None:
    rows = ([n] for n in range(EXPORT_ROW_CAP + 1))

    result = write_table_csv(target, ["n"], rows)

    assert result == ExportResult(rows=EXPORT_ROW_CAP, capped=True)


def test_the_rows_are_read_one_at_a_time_and_one_past_the_cap(target: Path) -> None:
    pulled: list[int] = []

    def endless() -> Iterator[list[int]]:
        for number in itertools.count():
            pulled.append(number)
            yield [number]

    result = write_table_csv(target, ["n"], endless(), cap=3)

    assert result == ExportResult(rows=3, capped=True)
    assert pulled == [0, 1, 2, 3]


def test_the_file_is_private(target: Path) -> None:
    target.write_text("old", encoding="utf-8")
    target.chmod(0o644)

    write_table_csv(target, ["n"], [[1]])

    assert stat.S_IMODE(target.stat().st_mode) == 0o600


def test_a_symlink_target_is_refused(tmp_path: Path, target: Path) -> None:
    victim = tmp_path / "victim.txt"
    victim.write_text("keep", encoding="utf-8")
    target.symlink_to(victim)

    with pytest.raises(OSError):
        write_table_csv(target, ["n"], [[1]])

    assert victim.read_text(encoding="utf-8") == "keep"


def test_json_and_none_cells(target: Path) -> None:
    rows = [[{"b": 1, "a": ["=x"]}, ["=y", 2], None, dt.date(2026, 1, 2)]]

    write_table_csv(target, list("abcd"), rows)

    assert _read(target)[1] == [
        '{"a": ["=x"], "b": 1}',
        '["=y", 2]',
        "",
        "2026-01-02",
    ]


def test_a_json_value_json_cannot_hold_is_written_as_text(target: Path) -> None:
    write_table_csv(target, ["a"], [[{"when": dt.date(2026, 1, 2)}]])

    assert _read(target)[1] == ['{"when": "2026-01-02"}']


def test_binary_cells_are_not_dumped(target: Path) -> None:
    write_table_csv(target, ["a", "b"], [[b"\x00\x01", memoryview(b"abc")]])

    assert _read(target)[1] == ["(binary 2 bytes)", "(binary 3 bytes)"]


def test_other_objects_are_written_as_guarded_text(target: Path) -> None:
    class Label:
        def __str__(self) -> str:
            return "=label"

    write_table_csv(target, ["a"], [[Label()]])

    assert _read(target)[1] == ["'=label"]
