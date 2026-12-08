"""Stack panes into the rows of a chart and drop the ones that do not fit.

The chart height is shared by the panes by weight. When a pane would get fewer than
:data:`MIN_PANE_ROWS` rows the pane with the highest priority is dropped and the rest
are laid out again, until every remaining pane is tall enough or one pane is left. A
dropped pane is not mentioned: the chart is simply smaller, and the notes of a pane that
is not drawn do not take a row.
"""

from __future__ import annotations

from dataclasses import dataclass

from fund.tui.charts.axes import YAxis, build_y_axis
from fund.tui.charts.drawable import first_scaleless
from fund.tui.charts.frame import PaneBox, clean_text
from fund.tui.charts.model import Pane
from fund.tui.charts.plan import PanePlan
from fund.tui.charts.scales import LinearScale

MIN_PANE_ROWS = 3
NAME_LIMIT = 60
NOT_ENOUGH = "not enough data"

# A pane with nothing to show still needs a scale for its box.
_EMPTY_SCALE = LinearScale(0.0, 1.0)
_NO_AXIS = YAxis((), ())


@dataclass(frozen=True)
class Band:
    """One laid-out pane: where it sits, what it draws and how its y axis reads."""

    box: PaneBox
    plan: PanePlan
    axis: YAxis


@dataclass(frozen=True)
class Layout:
    """Which panes are drawn and how tall they are.

    Attributes:
        indices: Positions in the spec of the panes that are drawn, in order.
        heights: Plot rows of each of those panes.
        notes: The chart's notes with those of the drawn panes only.
    """

    indices: tuple[int, ...]
    heights: list[int]
    notes: list[str]


def split_rows(total: int, weights: list[int]) -> list[int]:
    """Share rows between panes by weight, at least one row each.

    Args:
        total: Rows to share.
        weights: One positive weight per pane.

    Returns:
        The rows of each pane. Rows left over by rounding go to the panes with the
        largest remainders, and they add up to ``total`` when it is at least the number
        of panes; fewer rows than panes gives one row each.
    """
    spare = max(0, total - len(weights))
    quotas = [spare * weight / sum(weights) for weight in weights]
    extra = [int(quota) for quota in quotas]
    by_remainder = sorted(range(len(weights)), key=lambda i: (extra[i] - quotas[i], i))
    for index in by_remainder[: spare - sum(extra)]:
        extra[index] += 1
    return [1 + rows for rows in extra]


def pane_note(index: int, pane: Pane, plan: PanePlan) -> str | None:
    """Say what a drawn pane lacks: data to draw, or a second point to make a range."""
    if not plan.drawable:
        name = clean_text(pane.title, NAME_LIMIT) or f"pane {index + 1}"
        return f"{name}: {NOT_ENOUGH}"
    return "1 point" if plan.count == 1 else None


def _notes_for(
    spec_notes: list[str],
    panes: tuple[Pane, ...],
    plans: list[PanePlan],
    kept: list[int],
) -> list[str]:
    found = list(spec_notes)
    for index in kept:
        found.extend(plans[index].notes)
        remark = pane_note(index, panes[index], plans[index])
        if remark:
            found.append(remark)
    # A dict removes repeats while keeping the order the notes were found in.
    return list(dict.fromkeys(found))


def choose_layout(
    panes: tuple[Pane, ...],
    plans: list[PanePlan],
    spec_notes: list[str],
    height: int,
) -> Layout:
    """Pick the panes that fit a chart height and give each its rows.

    Args:
        panes: The panes of the chart; at least one.
        plans: The plan of each pane, in the same order.
        spec_notes: The cleaned notes of the chart spec.
        height: Rows of the whole frame, at least as many as the floor needs for one
            pane, the x label row and a notes row.

    Returns:
        The drawn panes and their rows. One row goes to the x labels, and one more to
        the notes when the drawn panes have any, which can cost a pane its place.
    """
    kept = list(range(len(panes)))
    while True:
        notes = _notes_for(spec_notes, panes, plans, kept)
        plot_rows = height - 1 - (1 if notes else 0)
        heights = split_rows(plot_rows, [max(1, panes[i].weight) for i in kept])
        if len(kept) == 1 or min(heights) >= MIN_PANE_ROWS:
            return Layout(tuple(kept), heights, notes)
        kept.remove(max(kept, key=lambda i: (panes[i].priority, i)))


def _axis_of(pane: Pane, plan: PanePlan, rows: int) -> YAxis:
    if plan.scale is not None:
        # Rebased labels are index points; the unit belongs to the raw values.
        unit = "" if pane.rebase else pane.unit
        return build_y_axis(plan.scale, (plan.low, plan.high), rows, unit)
    scaleless = first_scaleless(plan.items) if plan.scaleless else None
    # A pane with no scale has no value labels; one that draws cells names its rows.
    return YAxis(scaleless.row_labels(rows), ()) if scaleless else _NO_AXIS


def make_bands(
    panes: list[Pane], plans: list[PanePlan], heights: list[int]
) -> list[Band]:
    """Place the drawn panes one under the other and build their y axes.

    Args:
        panes: The drawn panes, top to bottom.
        plans: The plan of each, in the same order.
        heights: Plot rows of each, in the same order.

    Returns:
        One band per pane. A pane without a scale gets an empty axis, or, when it draws
        cells that need no scale such as a heatmap, an axis of their row labels.
    """
    bands: list[Band] = []
    top = 0
    for pane, plan, rows in zip(panes, plans, heights, strict=True):
        axis = _axis_of(pane, plan, rows)
        box = PaneBox(top, rows, plan.scale or _EMPTY_SCALE, pane)
        bands.append(Band(box, plan, axis))
        top += rows
    return bands
