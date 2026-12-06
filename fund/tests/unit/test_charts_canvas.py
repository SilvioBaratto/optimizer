"""The braille dot grid and its line drawing."""

from __future__ import annotations

import pytest

from fund.tui.charts.canvas import BrailleCanvas

_BRAILLE_BASE = 0x2800


def _dot_total(canvas: BrailleCanvas) -> int:
    return sum(
        bin(ord(char) - _BRAILLE_BASE).count("1")
        for row in canvas.cell_chars()
        for char in row
        if char != " "
    )


def test_a_new_canvas_is_blank_rows_of_spaces() -> None:
    canvas = BrailleCanvas(3, 2)

    assert canvas.cell_chars() == ["   ", "   "]


@pytest.mark.parametrize(
    ("dot_x", "dot_y", "bits"),
    [
        (0, 0, 0x01),
        (0, 1, 0x02),
        (0, 2, 0x04),
        (0, 3, 0x40),
        (1, 0, 0x08),
        (1, 1, 0x10),
        (1, 2, 0x20),
        (1, 3, 0x80),
    ],
)
def test_each_dot_of_a_cell_has_its_braille_bit(
    dot_x: int, dot_y: int, bits: int
) -> None:
    canvas = BrailleCanvas(1, 1)

    canvas.set_dot(dot_x, dot_y)

    assert canvas.cell_chars() == [chr(_BRAILLE_BASE + bits)]


def test_dots_land_in_the_cell_that_holds_them() -> None:
    canvas = BrailleCanvas(3, 2)

    canvas.set_dot(5, 7)

    rows = canvas.cell_chars()
    assert rows[0] == "   "
    assert rows[1] == "  " + chr(_BRAILLE_BASE + 0x80)


def test_dots_of_one_cell_combine() -> None:
    canvas = BrailleCanvas(1, 1)

    canvas.set_dot(0, 0)
    canvas.set_dot(1, 3)

    assert canvas.cell_chars() == [chr(_BRAILLE_BASE + 0x01 + 0x80)]


@pytest.mark.parametrize("dot", [(-1, 0), (0, -1), (2, 0), (0, 4), (99, 99)])
def test_dots_outside_the_canvas_are_ignored(dot: tuple[int, int]) -> None:
    canvas = BrailleCanvas(1, 1)

    canvas.set_dot(*dot)

    assert canvas.cell_chars() == [" "]


@pytest.mark.parametrize("size", [(0, 0), (0, 3), (3, 0), (-2, -2)])
def test_an_empty_or_negative_canvas_has_no_rows_and_takes_no_dots(
    size: tuple[int, int],
) -> None:
    canvas = BrailleCanvas(*size)

    canvas.set_dot(0, 0)
    canvas.line(0, 0, 3, 3)

    assert all(set(row) <= {" "} for row in canvas.cell_chars())


def test_a_horizontal_line_fills_its_row_of_dots() -> None:
    canvas = BrailleCanvas(3, 1)

    canvas.line(0, 0, 5, 0)

    assert canvas.cell_chars() == [chr(_BRAILLE_BASE + 0x01 + 0x08) * 3]


def test_a_vertical_line_fills_its_column_of_dots() -> None:
    canvas = BrailleCanvas(1, 2)

    canvas.line(0, 0, 0, 7)

    assert canvas.cell_chars() == [chr(_BRAILLE_BASE + 0x01 + 0x02 + 0x04 + 0x40)] * 2


def test_a_diagonal_line_has_one_dot_per_step() -> None:
    canvas = BrailleCanvas(4, 2)

    canvas.line(0, 0, 7, 7)

    assert _dot_total(canvas) == 8


def test_a_line_has_the_same_dots_in_both_directions() -> None:
    forward, backward = BrailleCanvas(6, 3), BrailleCanvas(6, 3)

    forward.line(1, 1, 10, 9)
    backward.line(10, 9, 1, 1)

    assert forward.cell_chars() == backward.cell_chars()


def test_a_line_to_the_same_point_is_one_dot() -> None:
    canvas = BrailleCanvas(2, 2)

    canvas.line(3, 3, 3, 3)

    assert _dot_total(canvas) == 1


def test_a_shallow_line_reaches_both_ends_without_gaps() -> None:
    canvas = BrailleCanvas(8, 1)

    canvas.line(0, 0, 15, 3)

    assert _dot_total(canvas) == 16
    assert all(char != " " for char in canvas.cell_chars()[0])


def test_the_canvas_reports_its_size_in_cells_and_dots() -> None:
    canvas = BrailleCanvas(5, 3)

    assert (canvas.width_cells, canvas.height_cells) == (5, 3)
    assert (canvas.width_dots, canvas.height_dots) == (10, 12)
