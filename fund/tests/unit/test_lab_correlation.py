"""``fund.lab_correlation``: names ordered by a grouping tree, and the tree drawn.

Every series is a sum of orthogonal up/down patterns that repeat every eight days, so
two names correlate as the cosine of their loads and each figure can be worked out by
hand.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

import numpy as np
import pandas as pd
import pytest
from optimizer.cluster import LinkageMethodType
from optimizer.distance import DistanceEstimatorType

from fund.lab_correlation import book_correlation, correlation_view
from fund.lab_types import (
    MAX_LIST_NAMES,
    RISK_METHODS,
    SLOW_LIMITS,
    CorrAnalysis,
    CorrFigure,
    CorrView,
    Grouping,
    LabBook,
    LabSource,
    Similarity,
)
from fund.periods import periods_per_year

_PERIODS = 252
# Four turns of the patterns: mutual information cannot bin fewer than nine days.
_DAYS = 32
# A year's covariance of two names is this times the dot product of their loads.
_UNIT_COVARIANCE = 0.01**2 * _DAYS / (_DAYS - 1) * _PERIODS
_AA2 = 1 / math.sqrt(1.01)
_BB2 = 1 / math.sqrt(1.04 * 1.25)


def _sign(day: int, pattern: int) -> int:
    return -1 if bin(day & pattern).count("1") % 2 else 1


def _returns(**loads: Sequence[float]) -> pd.DataFrame:
    """Return one series per name, ``loads`` weighting patterns 1, 2 and so on."""
    return pd.DataFrame(
        {
            name: [
                sum(
                    0.01 * load * _sign(day, pattern)
                    for pattern, load in enumerate(weights, start=1)
                )
                for day in range(_DAYS)
            ]
            for name, weights in loads.items()
        }
    )


def _two_pairs() -> pd.DataFrame:
    # The pairs are interleaved, so a view left in input order fails.
    return _returns(A=(1,), B=(0.2, 0, 1), A2=(1, 0.1), B2=(0, 0, 1, 0.5))


def _nested_pairs() -> pd.DataFrame:
    return _returns(
        P1=(1, 0.5, 0, 0.1),
        Q1=(0, 0, 1, 0, 0, 0.1),
        P3=(1, -0.5, 0, 0, 0.1),
        P2=(1, 0.5, 0, -0.1),
        Q2=(0, 0, 1, 0, 0, -0.1),
        P4=(1, -0.5, 0, 0, -0.1),
    )


def _view(
    returns: pd.DataFrame,
    *,
    figure: CorrFigure | str = "correlation",
    similarity: Similarity | str = Similarity.PEARSON,
    grouping: Grouping | str = Grouping.WARD,
    max_rows: int = 20,
    tree_width: int = 12,
    path: tuple[int, ...] = (),
) -> CorrView:
    return correlation_view(
        returns,
        figure=figure,
        similarity=similarity,
        grouping=grouping,
        max_rows=max_rows,
        tree_width=tree_width,
        path=path,
        periods=_PERIODS,
    )


def _assert_cells(view: CorrView, expected: Sequence[Sequence[float]]) -> None:
    cells = np.array(view.cells, dtype=float)
    assert cells == pytest.approx(np.array(expected), abs=1e-12)


def _names_of(view: CorrView) -> list[str]:
    return sorted(name for row in view.members for name in row)


def test_alike_names_sit_next_to_each_other() -> None:
    view = _view(_two_pairs())

    ab = 0.2 / math.sqrt(1.04)
    a2b = 0.2 / math.sqrt(1.01 * 1.04)
    assert view.labels == ("A", "A2", "B", "B2")
    assert view.members == (("A",), ("A2",), ("B",), ("B2",))
    assert view.flat == ()
    _assert_cells(
        view,
        [
            [1, _AA2, ab, 0],
            [_AA2, 1, a2b, 0],
            [ab, a2b, 1, _BB2],
            [0, 0, _BB2, 1],
        ],
    )


def test_the_closest_pair_joins_nearest_the_labels() -> None:
    view = _view(_two_pairs())

    assert view.tree == (
        "┌────────┬──",
        "│        └──",
        "└──────┬────",
        "       └────",
    )


def test_pearson_and_ward_are_the_defaults() -> None:
    returns = _two_pairs()

    defaulted = correlation_view(returns, max_rows=20, tree_width=12, periods=_PERIODS)

    assert defaulted == _view(returns, similarity="pearson", grouping="ward")
    assert defaulted != _view(returns, similarity=Similarity.KENDALL)
    assert defaulted != _view(returns, grouping=Grouping.SINGLE)


def test_a_covariance_is_a_year_of_the_sample_figure() -> None:
    view = _view(_two_pairs(), figure=CorrFigure.COVARIANCE)

    assert view.cells[0][0] == pytest.approx(_UNIT_COVARIANCE)
    assert view.cells[0][2] == pytest.approx(0.2 * _UNIT_COVARIANCE)
    assert view.cells[2][2] == pytest.approx(1.04 * _UNIT_COVARIANCE)


@pytest.mark.parametrize("similarity", list(Similarity))
def test_the_similarity_does_not_change_the_cells(similarity: Similarity) -> None:
    view = _view(_two_pairs(), similarity=similarity)

    at = {label: index for index, label in enumerate(view.labels)}
    assert sorted(view.labels) == ["A", "A2", "B", "B2"]
    assert view.cells[at["A"]][at["A2"]] == pytest.approx(_AA2)
    assert view.cells[at["B"]][at["B2"]] == pytest.approx(_BB2)


def test_more_names_than_rows_gives_group_rows() -> None:
    view = _view(_two_pairs(), max_rows=2)

    assert view.labels == ("A +1", "B +1")
    assert view.members == (("A", "A2"), ("B", "B2"))
    assert view.tree == ("┌───────────", "└───────────")
    assert len(_view(_two_pairs(), max_rows=4).labels) == 4


def test_a_group_cell_is_the_average_of_its_pairs() -> None:
    view = _view(_two_pairs(), max_rows=2)

    across = (0.2 / math.sqrt(1.04) + 0.2 / math.sqrt(1.01 * 1.04)) / 4
    _assert_cells(view, [[_AA2, across], [across, _BB2]])
    covariance = _view(_two_pairs(), figure="covariance", max_rows=2)
    assert covariance.cells[0][0] == pytest.approx(_UNIT_COVARIANCE)
    assert covariance.cells[0][1] == pytest.approx(0.1 * _UNIT_COVARIANCE)


def test_a_group_of_one_shows_the_names_own_figure() -> None:
    returns = _two_pairs()[["A", "B", "A2"]]

    view = _view(returns, figure="covariance", max_rows=2)

    assert view.members == (("B",), ("A", "A2"))
    assert view.labels == ("B", "A +1")
    assert view.cells[0][0] == pytest.approx(1.04 * _UNIT_COVARIANCE)


def test_a_path_opens_one_group() -> None:
    view = _view(_two_pairs(), max_rows=2, path=(1,))

    assert view.labels == ("B", "B2")
    assert view.members == (("B",), ("B2",))
    assert view.path == (1,)
    assert view.tree == ("┌───────────", "└───────────")
    _assert_cells(view, [[1, _BB2], [_BB2, 1]])


def test_an_opened_group_is_grouped_again_when_it_does_not_fit() -> None:
    returns = _nested_pairs()

    opened = _view(returns, max_rows=2, path=(1,))

    assert _view(returns, max_rows=2).members == (
        ("Q1", "Q2"),
        ("P1", "P2", "P3", "P4"),
    )
    assert opened.members == (("P1", "P2"), ("P3", "P4"))
    assert _view(returns, max_rows=2, path=(1, 1)).labels == ("P3", "P4")


def test_an_open_group_can_be_given_another_number_of_rows_than_the_top() -> None:
    opened = correlation_view(
        _nested_pairs(),
        max_rows=2,
        open_rows=4,
        tree_width=12,
        path=(1,),
        periods=_PERIODS,
    )

    assert sorted(opened.members) == [("P1",), ("P2",), ("P3",), ("P4",)]


@pytest.mark.parametrize(
    ("path", "opened"),
    [
        ((7,), ()),
        ((-1,), ()),
        ((1, 0), (1,)),
        ((1, 9, 0), (1,)),
    ],
)
def test_a_path_that_matches_no_group_stops_at_the_deepest_level(
    path: tuple[int, ...], opened: tuple[int, ...]
) -> None:
    view = _view(_two_pairs(), max_rows=2, path=path)

    assert view.path == opened
    assert view == _view(_two_pairs(), max_rows=2, path=opened)


def test_a_path_into_a_group_left_with_one_name_stays_above_it() -> None:
    returns = _two_pairs().drop(columns="B2")

    view = _view(returns, max_rows=2, path=(0,))

    assert view.members[0] == ("B",)
    assert view.path == ()


def test_single_linkage_chaining_still_gives_groups() -> None:
    chain = {f"N{length}": (1.0,) + (0.6,) * length for length in range(6)}

    view = _view(_returns(**chain), grouping=Grouping.SINGLE, max_rows=3)

    assert 2 <= len(view.labels) <= 3
    assert _names_of(view) == sorted(chain)
    assert len(view.tree) == len(view.labels)


@pytest.mark.parametrize("max_rows", [0, 2, 3])
def test_names_tied_in_the_tree_still_make_groups(max_rows: int) -> None:
    returns = _returns(**{f"N{number}": (1,) for number in range(6)})

    view = _view(returns, max_rows=max_rows)

    assert len(view.labels) == max(max_rows, 2)
    assert _names_of(view) == list(returns)
    largest = max(range(len(view.members)), key=lambda row: len(view.members[row]))
    assert _view(returns, max_rows=max_rows, path=(largest,)).path == (largest,)


@pytest.mark.parametrize("grouping", [Grouping.CENTROID, Grouping.MEDIAN])
def test_centroid_and_median_draw(grouping: Grouping) -> None:
    correlations = [[1, 0.52, 0.5], [0.52, 1, 0.5], [0.5, 0.5, 1]]
    a, b, c = np.linalg.cholesky(np.array(correlations)).tolist()

    view = _view(_returns(A=a, B=b, C=c), grouping=grouping, tree_width=8)

    # C joins the pair below the height at which the pair formed, so the outer
    # merge is drawn no nearer the labels than the pair's.
    assert view.labels == ("C", "A", "B")
    assert view.tree == ("┌───────", "├───────", "└───────")


@pytest.mark.parametrize("similarity", list(Similarity))
def test_identical_series_draw(similarity: Similarity) -> None:
    returns = _returns(X=(1,), X2=(1,), Y=(0, 1))

    view = _view(returns, similarity=similarity, tree_width=8)

    assert view.labels == ("Y", "X", "X2")
    assert view.tree == ("┌───────", "└─────┬─", "      └─")
    _assert_cells(view, [[1, 0, 0], [0, 1, 1], [0, 1, 1]])


def test_names_apart_only_by_rounding_join_next_to_the_labels() -> None:
    view = _view(_returns(A=(1,), B=(1, 1e-7)), tree_width=8)

    assert view.tree == ("      ┌─", "      └─")


@pytest.mark.parametrize("grouping", list(Grouping))
@pytest.mark.parametrize("similarity", list(Similarity))
def test_names_that_all_move_alike_draw_with_every_method(
    similarity: Similarity, grouping: Grouping
) -> None:
    view = _view(
        _returns(X=(1,), Y=(1,), Z=(1,)), similarity=similarity, grouping=grouping
    )

    assert sorted(view.labels) == ["X", "Y", "Z"]
    assert [len(line) for line in view.tree] == [12, 12, 12]
    _assert_cells(view, [[1, 1, 1]] * 3)


@pytest.mark.parametrize(
    ("similarity", "tree"),
    [
        (Similarity.PEARSON, ("┌───────", "└───────")),
        (Similarity.KENDALL, ("┌───────", "└───────")),
        (Similarity.SPEARMAN, ("┌───────", "└───────")),
        (Similarity.COVARIANCE, ("┌───────", "└───────")),
        # These two ignore the sign, so opposite names are no distance apart.
        (Similarity.DISTANCE_CORRELATION, ("      ┌─", "      └─")),
        (Similarity.MUTUAL_INFORMATION, ("      ┌─", "      └─")),
    ],
)
def test_two_names_that_move_exactly_opposite_draw(
    similarity: Similarity, tree: tuple[str, str]
) -> None:
    view = _view(_returns(A=(1,), B=(-1,)), similarity=similarity, tree_width=8)

    assert view.tree == tree
    _assert_cells(view, [[1, -1], [-1, 1]])


@pytest.mark.parametrize("similarity", list(Similarity))
def test_a_flat_series_is_named_not_nan(similarity: Similarity) -> None:
    returns = _two_pairs().assign(F=0.0, G=0.001)

    view = _view(returns, similarity=similarity)

    assert view.flat == ("F", "G")
    assert _names_of(view) == ["A", "A2", "B", "B2"]
    assert all(cell is not None and math.isfinite(cell) for cell in sum(view.cells, ()))


def test_only_flat_series_give_an_empty_view() -> None:
    view = _view(_returns(F=(0,), G=(0,)))

    assert view == CorrView((), (), (), (), ("F", "G"))


@pytest.mark.parametrize(
    ("figure", "own"), [("correlation", 1.0), ("covariance", _UNIT_COVARIANCE)]
)
def test_one_name_gives_no_tree(figure: str, own: float) -> None:
    view = _view(_returns(A=(1,), F=(0,)), figure=figure, path=(0,))

    assert view.labels == ("A",)
    assert view.members == (("A",),)
    assert view.tree == ()
    assert view.path == ()
    assert view.flat == ("F",)
    _assert_cells(view, [[own]])


@pytest.mark.parametrize(
    ("tree_width", "tree"),
    [(2, ("┌─", "└─")), (1, (" ", " ")), (0, ("", ""))],
)
def test_a_tree_without_room_is_left_blank(
    tree_width: int, tree: tuple[str, ...]
) -> None:
    view = _view(_returns(A=(1,), B=(0, 1)), tree_width=tree_width)

    assert view.tree == tree


@pytest.mark.parametrize("choice", ["figure", "similarity", "grouping"])
def test_an_unknown_choice_is_refused(choice: str) -> None:
    with pytest.raises(ValueError, match="nonsense"):
        _view(_returns(A=(1,)), **{choice: "nonsense"})


def test_the_choices_are_the_ones_the_library_offers() -> None:
    assert {choice.value for choice in Similarity} == {
        kind.value for kind in DistanceEstimatorType
    }
    assert {choice.value for choice in Grouping} == {
        method.value for method in LinkageMethodType
    }


def test_a_size_limit_is_listed_only_for_a_method_the_screens_offer() -> None:
    assert set(SLOW_LIMITS) <= {*Similarity, *RISK_METHODS}
    # Holdings and candidates have no cap, so a risk method's limit may pass a list's.
    assert all(SLOW_LIMITS.get(each, 0) < MAX_LIST_NAMES for each in Similarity)


# --- from a book ----------------------------------------------------------------


def _priced(returns: pd.DataFrame) -> pd.DataFrame:
    """Return closes on weekdays whose daily returns are ``returns``."""
    opening = pd.DataFrame(0.0, index=[0], columns=returns.columns)
    closes = (1 + pd.concat([opening, returns])).cumprod() * 100
    closes.index = pd.bdate_range("2025-01-06", periods=len(closes))
    return closes


def _book(prices: pd.DataFrame) -> LabBook:
    return LabBook(
        source=LabSource(list_name="made up"),
        tickers=tuple(prices.columns),
        weights=None,
        base_currency="EUR",
        run_asof=None,
        candidate_method=None,
        prices=prices,
        left_out=(),
        asof=prices.index[-1].date(),
        names={},
        currencies={},
        sectors={},
    )


def _from_book(
    prices: pd.DataFrame, *, dropped: frozenset[str] = frozenset(), **changes: Any
) -> CorrAnalysis:
    options: dict[str, Any] = {"max_rows": 20, "tree_width": 8} | changes
    return book_correlation(_book(prices), window="max", dropped=dropped, **options)


def test_a_book_is_arranged_over_the_days_its_names_share() -> None:
    prices = _priced(_two_pairs())
    prices.loc[prices.index[:4], "B2"] = np.nan

    analysis = _from_book(prices, figure="covariance")

    assert (analysis.names, analysis.period.days) == (4, _DAYS - 4)
    assert analysis.period.start == prices.index[4].date()
    assert analysis.view is not None
    assert _names_of(analysis.view) == ["A", "A2", "B", "B2"]
    # A year of the book's own calendar, which holds weekdays only.
    shared = prices.iloc[4:].pct_change().iloc[1:]
    expected = shared["A"].var() * periods_per_year(shared.index)
    row = analysis.view.labels.index("A")
    assert analysis.view.cells[row][row] == pytest.approx(expected)


def test_a_left_out_name_is_not_analysed() -> None:
    analysis = _from_book(_priced(_two_pairs()), dropped=frozenset({"B2", "ZZZ"}))

    assert analysis.names == 3
    assert analysis.view is not None
    assert _names_of(analysis.view) == ["A", "A2", "B"]


def test_one_name_has_no_view() -> None:
    analysis = _from_book(_priced(_returns(A=(1,))))

    assert (analysis.names, analysis.view) == (1, None)


def test_under_20_shared_days_has_no_view() -> None:
    analysis = _from_book(_priced(_two_pairs().iloc[:19]))

    assert (analysis.period.days, analysis.view) == (19, None)
    assert _from_book(_priced(_two_pairs().iloc[:20])).view is not None
