"""The CORR screen's figures: names ordered by a grouping tree, and the tree drawn."""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import TYPE_CHECKING, Any

import numpy as np
import numpy.typing as npt
import pandas as pd

from fund.analysis_types import MIN_SHARED_DAYS, Window
from fund.lab_types import (
    CorrAnalysis,
    CorrFigure,
    CorrView,
    Grouping,
    LabBook,
    Similarity,
)
from fund.periods import periods_per_year

if TYPE_CHECKING:
    from skfolio.cluster import HierarchicalClustering

_UP, _DOWN, _LEFT, _RIGHT = 1, 2, 4, 8
# The box character for each sum of the four directions above, indexed by that sum.
_BOX = " │││─┘┐┤─└┌├─┴┬┼"
_MIN_ROWS = 2
# A tree needs one column for the rows' own lines and one for a junction.
_MIN_TREE_WIDTH = 2
# Names that move as one come out this close by rounding alone (distances run 0 to 1),
# and scaling a tree to that noise would draw it differently from run to run.
_ROUNDING_DISTANCE = 1e-6

_Matrix = npt.NDArray[np.floating[Any]]


def _distances(returns: pd.DataFrame, similarity: Similarity) -> _Matrix:
    from optimizer.distance import DistanceConfig, DistanceEstimatorType, build_distance

    config = DistanceConfig(estimator=DistanceEstimatorType(similarity.value))
    return build_distance(config).fit(returns).distance_


def _cluster(distances: _Matrix, grouping: Grouping) -> HierarchicalClustering:
    from optimizer.cluster import (
        HierarchicalClusteringConfig,
        LinkageMethodType,
        build_hierarchical_clustering,
    )

    method = LinkageMethodType(grouping.value)
    config = HierarchicalClusteringConfig(linkage_method=method)
    return build_hierarchical_clustering(config).fit(distances)


def _without_last_merges(linkage: _Matrix, groups: int) -> list[int]:
    """Number each leaf by the subtree it is in once the latest merges are undone."""
    leaves = len(linkage) + 1
    subtrees = {leaf: [leaf] for leaf in range(leaves)}
    for node, merge in enumerate(linkage[: leaves - groups], start=leaves):
        subtrees[node] = subtrees.pop(int(merge[0])) + subtrees.pop(int(merge[1]))
    group_of = {
        leaf: group
        for group, members in enumerate(subtrees.values())
        for leaf in members
    }
    return [group_of[leaf] for leaf in range(leaves)]


def _group_of_each(model: HierarchicalClustering, max_rows: int) -> Sequence[int]:
    """Say which row each name goes in: its own while the names fit."""
    names = len(model.linkage_matrix_) + 1
    if names <= max_rows:
        return range(names)
    if 1 < model.n_clusters_ <= max_rows:
        return model.labels_.tolist()
    from scipy.cluster.hierarchy import fcluster

    cut = fcluster(model.linkage_matrix_, t=max_rows, criterion="maxclust").tolist()
    # Names tied at one height cannot be parted by any cut through the tree.
    if len(set(cut)) > 1:
        return cut
    return _without_last_merges(model.linkage_matrix_, max_rows)


def _level(
    distances: _Matrix, grouping: Grouping, max_rows: int
) -> tuple[_Matrix, list[list[int]]]:
    """Cluster one level's names and split them into rows, both in tree order."""
    from scipy.cluster.hierarchy import leaves_list

    model = _cluster(distances, grouping)
    group_of = _group_of_each(model, max_rows)
    rows: dict[int, list[int]] = {}
    for leaf in leaves_list(model.linkage_matrix_).tolist():
        rows.setdefault(group_of[leaf], []).append(leaf)
    return model.linkage_matrix_, list(rows.values())


def _open_path(
    distances: _Matrix,
    grouping: Grouping,
    max_rows: int,
    open_rows: int,
    path: tuple[int, ...],
) -> tuple[_Matrix, list[list[int]], npt.NDArray[np.intp], tuple[int, ...]]:
    """Follow ``path`` down the groups for as long as it names one.

    Returns that level's tree, its rows as leaves of the tree, the position of each
    leaf among all the names, and the part of ``path`` followed.
    """
    positions = np.arange(len(distances))
    opened: list[int] = []
    linkage, rows = _level(distances, grouping, max_rows)
    for choice in path:
        if not (0 <= choice < len(rows) and len(rows[choice]) > 1):
            break
        positions = positions[rows[choice]]
        within = distances[np.ix_(positions, positions)]
        linkage, rows = _level(within, grouping, open_rows)
        opened.append(choice)
    return linkage, rows, positions, tuple(opened)


def _join(
    lines: list[list[int]],
    first: tuple[int, int],
    second: tuple[int, int],
    column: int,
) -> tuple[int, int]:
    """Draw the junction of two ``(row, column)`` ends and return its own end."""
    for row, end in (first, second):
        for step in range(column, end):
            lines[row][step] |= _RIGHT
            lines[row][step + 1] |= _LEFT
    top, bottom = sorted((first[0], second[0]))
    for row in range(top, bottom):
        lines[row][column] |= _DOWN
        lines[row + 1][column] |= _UP
    return (top + bottom) // 2, column


def _tree_lines(linkage: _Matrix, rows: list[list[int]], width: int) -> tuple[str, ...]:
    """Draw the merges above the rows, root at the left and rows at the right."""
    if width < _MIN_TREE_WIDTH:
        return (" " * max(width, 0),) * len(rows)
    lines = [[0] * width for _ in rows]
    # Centroid and median trees can merge lower than a merge they contain.
    heights = np.maximum.accumulate(linkage[:, 2])
    tallest = heights[-1]
    shares = heights / tallest if tallest > _ROUNDING_DISTANCE else heights * 0
    ends = {leaf: (row, width - 1) for row, held in enumerate(rows) for leaf in held}
    for node, (merge, share) in enumerate(
        zip(linkage, shares, strict=True), start=len(linkage) + 1
    ):
        first, second = ends[int(merge[0])], ends[int(merge[1])]
        # A merge inside one row is that row's own line, so nothing is drawn.
        ends[node] = (
            first
            if first == second
            else _join(lines, first, second, round((1 - share) * (width - 2)))
        )
    return tuple("".join(_BOX[cell] for cell in line) for line in lines)


def _arranged(
    returns: pd.DataFrame,
    similarity: Similarity,
    grouping: Grouping,
    *,
    max_rows: int,
    open_rows: int,
    tree_width: int,
    path: tuple[int, ...],
) -> tuple[list[npt.NDArray[np.intp]], tuple[str, ...], tuple[int, ...]]:
    """Return the columns each row holds, the tree beside them and the path taken."""
    if returns.shape[1] < 2:
        return [np.arange(1)] * returns.shape[1], (), ()
    linkage, rows, positions, opened = _open_path(
        _distances(returns, similarity), grouping, max_rows, open_rows, path
    )
    tree = _tree_lines(linkage, rows, tree_width)
    return [positions[row] for row in rows], tree, opened


def _sample_figures(returns: pd.DataFrame, figure: CorrFigure, periods: int) -> _Matrix:
    if figure is CorrFigure.COVARIANCE:
        return returns.cov().to_numpy() * periods
    return returns.corr().to_numpy()


def _cell(
    figures: _Matrix,
    row: npt.NDArray[np.intp],
    column: npt.NDArray[np.intp],
    *,
    diagonal: bool,
) -> float | None:
    block = figures[np.ix_(row, column)]
    # A group's own cell says how its names move with each other, not with itself.
    if diagonal and len(row) > 1:
        block = block[~np.eye(len(row), dtype=bool)]
    mean = float(block.mean())
    return mean if math.isfinite(mean) else None


def _row_label(tickers: tuple[str, ...]) -> str:
    return tickers[0] if len(tickers) == 1 else f"{tickers[0]} +{len(tickers) - 1}"


def correlation_view(
    returns: pd.DataFrame,
    *,
    figure: CorrFigure | str = CorrFigure.CORRELATION,
    similarity: Similarity | str = Similarity.PEARSON,
    grouping: Grouping | str = Grouping.WARD,
    max_rows: int,
    open_rows: int | None = None,
    tree_width: int,
    path: tuple[int, ...] = (),
    periods: int,
) -> CorrView:
    """Arrange a source's names for a heatmap of how they moved together.

    The similarity and the grouping decide the tree, and so the order of the rows and
    which names share one; the cells are always the sample correlation or covariance.

    Args:
        returns: Linear daily returns, one column per name, without gaps. A name whose
            return never changes is reported in ``flat`` and left out of the rest.
        figure: A ``CorrFigure`` or its value: what each cell holds.
        similarity: A ``Similarity`` or its value: how alike two names are judged.
        grouping: A ``Grouping`` or its value: how the tree joins them.
        max_rows: Rows the caller can draw; under 2 is taken as 2. With more names
            than this, each row is a group of names.
        open_rows: Rows the caller can draw once a group is open; under 2 is taken as
            2, and ``None`` for as many as ``max_rows``.
        tree_width: Characters in each line of the tree.
        path: Rows chosen so far, outermost first, each opening that row's group of
            the level before it. It is cut at the first row that is no group.
        periods: Trading days in a year, by which a covariance is multiplied.

    Returns:
        The level ``path`` leads to; its own ``path`` says which level that is.

    Raises:
        ValueError: ``figure``, ``similarity`` or ``grouping`` is not a known value.
    """
    shown = CorrFigure(figure)
    moving = returns.nunique() > 1
    kept = returns.loc[:, moving]
    rows, tree, opened = _arranged(
        kept,
        Similarity(similarity),
        Grouping(grouping),
        max_rows=max(max_rows, _MIN_ROWS),
        open_rows=max(max_rows if open_rows is None else open_rows, _MIN_ROWS),
        tree_width=tree_width,
        path=path,
    )
    members = tuple(tuple(str(kept.columns[at]) for at in row) for row in rows)
    figures = _sample_figures(kept, shown, periods)
    cells = tuple(
        tuple(
            _cell(figures, row, column, diagonal=down == across)
            for across, column in enumerate(rows)
        )
        for down, row in enumerate(rows)
    )
    return CorrView(
        labels=tuple(_row_label(tickers) for tickers in members),
        members=members,
        cells=cells,
        tree=tree,
        flat=tuple(str(ticker) for ticker in returns.columns[~moving]),
        path=opened,
    )


def book_correlation(
    book: LabBook,
    *,
    window: Window | str,
    dropped: frozenset[str],
    max_rows: int,
    open_rows: int | None = None,
    tree_width: int,
    figure: CorrFigure | str = CorrFigure.CORRELATION,
    similarity: Similarity | str = Similarity.PEARSON,
    grouping: Grouping | str = Grouping.WARD,
    path: tuple[int, ...] = (),
) -> CorrAnalysis:
    """Arrange a book's names for a heatmap over the days they all have a price.

    Args:
        book: What was read about the source.
        window: A ``Window`` or its value, counted back from the period's end.
        dropped: Names to leave out; names the book does not price are ignored.
        max_rows: As for :func:`correlation_view`.
        open_rows: As for :func:`correlation_view`.
        tree_width: As for :func:`correlation_view`.
        figure: As for :func:`correlation_view`.
        similarity: As for :func:`correlation_view`.
        grouping: As for :func:`correlation_view`.
        path: As for :func:`correlation_view`.

    Returns:
        The shared period and, with two names and ``MIN_SHARED_DAYS`` days or more,
        the heatmap; a covariance is a year of the period's own calendar.

    Raises:
        ValueError: ``window``, ``figure``, ``similarity`` or ``grouping`` is not a
            known value.
    """
    # Loads skfolio, which importing this module must not.
    from fund.analysis_period import shared_period

    returns, period = shared_period(book.prices, window=window, dropped=dropped)
    names = sum(1 for ticker in book.prices.columns if ticker not in dropped)
    if names < _MIN_ROWS or period.days < MIN_SHARED_DAYS:
        return CorrAnalysis(period, names, None)
    view = correlation_view(
        returns,
        figure=figure,
        similarity=similarity,
        grouping=grouping,
        max_rows=max_rows,
        open_rows=open_rows,
        tree_width=tree_width,
        path=path,
        periods=periods_per_year(returns.index),
    )
    return CorrAnalysis(period, names, view)


__all__ = ["book_correlation", "correlation_view"]
