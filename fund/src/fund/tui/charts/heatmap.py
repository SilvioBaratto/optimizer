"""Heatmap series: one coloured full block per matrix entry, on a bounded palette.

A heatmap has no y scale. Its entries are divided by the largest absolute value of the
matrix and rounded to one of nine buckets, ``heat:-4`` to ``heat:4``, so zero is always
the neutral middle and a negative entry is the mirror of a positive one. The nine keys
are the whole palette: the terminal repaints slowly when every cell has its own colour.
Colour is never the only carrier: a cell is the same block whatever its bucket, and the
legend in the notes row gives the value the extreme buckets stand for.

A matrix smaller than the plot is stretched over whole cell blocks and centred, so every
entry stays one rectangle; a larger one is averaged, rows and columns separately, over
the entries that fall in each plot cell.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from fund.tui.charts.axes import format_axis_value
from fund.tui.charts.drawable import Extent
from fund.tui.charts.frame import Cell, Geometry, PaneBox, clean_text
from fund.tui.charts.model import Series, Window, YScale
from fund.tui.charts.theme import HEAT_BUCKET_LIMIT

FULL_BLOCK = "█"
ROW_LABEL_LIMIT = 12

_COLUMN_LABEL_LIMIT = 60
_NO_ENTRIES = range(0)
_ZERO_LEGEND = "0"
_LEGEND_DECADES_BELOW = 1

_Ratios = tuple[tuple[float | None, ...], ...]


def axis_spans(count: int, room: int) -> list[range]:
    """Say which entries of one matrix axis each plot cell along it shows.

    Args:
        count: Entries along the axis, rows or columns.
        room: Plot cells along the axis.

    Returns:
        One range of entry indices per plot cell. A matrix with more entries than room
        gives each cell the consecutive entries it averages. A smaller one gives each
        entry a block of ``room // count`` cells, centred, with empty ranges in the
        cells left over. The result is empty when there is no room.
    """
    if room <= 0:
        return []
    if count <= 0:
        return [_NO_ENTRIES] * room
    if count > room:
        return [range(i * count // room, (i + 1) * count // room) for i in range(room)]
    block = room // count
    spans = [_NO_ENTRIES] * ((room - block * count) // 2)
    for index in range(count):
        spans.extend([range(index, index + 1)] * block)
    return spans + [_NO_ENTRIES] * (room - len(spans))


def _blocks(spans: list[range]) -> list[tuple[int, int, int]]:
    first: dict[int, int] = {}
    size: dict[int, int] = {}
    for position, span in enumerate(spans):
        if span:
            first.setdefault(span.start, position)
            size[span.start] = size.get(span.start, 0) + 1
    return [(first[index], index, size[index]) for index in first]


def _name_of(names: tuple[str, ...], index: int) -> str:
    return names[index] if index < len(names) else ""


def _bucket_key(ratio: float) -> str:
    bucket = round(ratio * HEAT_BUCKET_LIMIT)
    return f"heat:{max(-HEAT_BUCKET_LIMIT, min(HEAT_BUCKET_LIMIT, bucket))}"


def _legend_step(peak: float) -> float:
    # The step sets the decimals of the legend value; one decade below its leading
    # digit gives two significant digits, enough to read an extreme without noise.
    return 10.0 ** (math.floor(math.log10(peak)) - _LEGEND_DECADES_BELOW)


@dataclass(frozen=True)
class HeatmapCells:
    """The entries of one heatmap, ready to draw.

    Attributes:
        ratios: Rectangular rows; each finite entry divided by the largest absolute
            value, so it lies between -1 and 1, and ``None`` for a missing entry, a
            NaN or an infinity. A short row is padded with ``None``.
        peak: The largest absolute finite value; 0 when every entry is zero or missing.
        row_names: Cleaned row labels, cut to :data:`ROW_LABEL_LIMIT` characters.
        column_names: Cleaned column labels.
        cells: Number of entries that hold a value.
    """

    ratios: _Ratios
    peak: float
    row_names: tuple[str, ...]
    column_names: tuple[str, ...]
    cells: int

    @property
    def columns(self) -> int:
        """Number of columns, the length of the longest source row."""
        return len(self.ratios[0]) if self.ratios else 0

    def extent(self, window: Window) -> Extent | None:
        """Return ``None``: a heatmap asks no y scale to hold anything."""
        return None

    def note(self, window: Window) -> str | None:
        """Return the legend that names the values of the extreme buckets.

        The text is ``-<peak> .. 0 .. +<peak>``, ``0`` when every value is zero, and
        ``None`` when no entry holds a value.
        """
        if not self.cells:
            return None
        if self.peak == 0:
            return _ZERO_LEGEND
        text = format_axis_value(self.peak, _legend_step(self.peak))
        return f"-{text} .. 0 .. +{text}"

    def cell_count(self) -> int:
        """Return how many entries hold a value."""
        return self.cells

    def row_labels(self, height: int) -> tuple[tuple[int, str], ...]:
        """Return the row labels, each on the first plot row of its entry's block.

        Args:
            height: Rows of the pane.

        Returns:
            The ``(row, text)`` pairs; empty when the matrix has more rows than the
            pane, because a plot row then averages several rows and a label would name
            only one of them.
        """
        if not 0 < len(self.ratios) <= height:
            return ()
        blocks = _blocks(axis_spans(len(self.ratios), height))
        named = ((row, _name_of(self.row_names, index)) for row, index, _ in blocks)
        return tuple((row, name) for row, name in named if name)

    def column_labels(self, width: int) -> tuple[tuple[int, str], ...]:
        """Return the column labels, centred in the cell block of their entry.

        Args:
            width: Plot columns of the pane.

        Returns:
            The ``(column, text)`` pairs; empty when the matrix has more columns than
            the plot, or when any label is longer than its block is wide.
        """
        if not 0 < self.columns <= width:
            return ()
        blocks = _blocks(axis_spans(self.columns, width))
        named = [
            (column, _name_of(self.column_names, index), size)
            for column, index, size in blocks
        ]
        if any(len(name) > size for _, name, size in named):
            return ()
        return tuple(
            (column + (size - len(name)) // 2, name)
            for column, name, size in named
            if name
        )

    def paint(self, grid: list[list[Cell]], box: PaneBox, geometry: Geometry) -> None:
        """Draw one block in every plot cell that shows at least one entry with a value.

        A cell with no value is left as it is, blank on a fresh frame.
        """
        row_spans = axis_spans(len(self.ratios), box.height)
        column_spans = axis_spans(self.columns, geometry.plot_width)
        for offset, rows in enumerate(row_spans):
            if not rows:
                continue
            line = grid[box.top + offset]
            for index, columns in enumerate(column_spans):
                ratio = self._average(rows, columns)
                if ratio is not None:
                    line[geometry.plot_left + index] = Cell(
                        FULL_BLOCK, _bucket_key(ratio)
                    )

    def _average(self, rows: range, columns: range) -> float | None:
        total = 0.0
        seen = 0
        for row in rows:
            for ratio in self.ratios[row][columns.start : columns.stop]:
                if ratio is not None:
                    total += ratio
                    seen += 1
        return total / seen if seen else None


def _finite(value: float | None) -> float | None:
    return value if value is not None and math.isfinite(value) else None


def prepare_heatmap(series: Series, kind: YScale) -> HeatmapCells:
    """Tidy the matrix of a heatmap series for drawing.

    Args:
        series: The series; its ``matrix``, ``row_labels`` and ``col_labels`` are read.
        kind: The scale of the pane; a heatmap has no y scale, so it is ignored.

    Returns:
        The entries as ratios of the largest absolute value, with the labels cleaned of
        control characters. A ``None``, NaN or infinite entry is a missing cell.
    """
    rows = [[_finite(value) for value in row] for row in series.matrix]
    columns = max((len(row) for row in rows), default=0)
    peak = max((abs(v) for row in rows for v in row if v is not None), default=0.0)
    ratios = tuple(
        tuple(
            None if value is None else (value / peak if peak else 0.0)
            for value in row + [None] * (columns - len(row))
        )
        for row in rows
    )
    return HeatmapCells(
        ratios=ratios,
        peak=peak,
        row_names=tuple(
            clean_text(name, ROW_LABEL_LIMIT) for name in series.row_labels
        ),
        column_names=tuple(
            clean_text(name, _COLUMN_LABEL_LIMIT) for name in series.col_labels
        ),
        cells=sum(value is not None for row in ratios for value in row),
    )
