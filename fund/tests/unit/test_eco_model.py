"""The text of the ECO screen: the economic series as a grouped table.

``build_eco_text`` lays the catalogue's series out with the levels read for them, so
what is tested here is what each cell says, how a narrow panel keeps every figure and
when a series is called stale.
"""

from __future__ import annotations

import datetime as dt

import pytest
from _macro_fakes import make_level
from portopt_db.macro_views import SeriesLevel

from fund.tui._views.board_model import BoardRow
from fund.tui._views.eco_catalogue import SERIES
from fund.tui._views.eco_model import build_eco_text

_NOW = dt.datetime(2026, 12, 12, 12, 0, tzinfo=dt.timezone.utc)
_STAMP = dt.datetime(2026, 12, 12, 7, 0)
_COMPACT_LINE = 75
_WIDE_LINE = 120
_CURSOR_WIDTH = 2
_IDS = tuple(info.series_id for info in SERIES)
_GROUPS = (
    "Rates",
    "Credit and volatility",
    "Leading indicators",
    "Recession",
    "Growth",
    "Dollar",
)


def _all_levels(**overrides: object) -> tuple[SeriesLevel, ...]:
    return tuple(make_level(series_id=series_id, **overrides) for series_id in _IDS)


def _row(levels: tuple[SeriesLevel, ...], series_id: str, width: int) -> BoardRow:
    rows = build_eco_text(levels, _NOW, width).rows
    return next(row for row in rows if row.key == series_id)


def test_every_catalogue_series_has_one_row_in_group_order() -> None:
    text = build_eco_text(_all_levels(), _NOW, _COMPACT_LINE)

    assert [row.key for row in text.rows] == list(_IDS)
    assert tuple(row.title for row in text.rows if row.title) == _GROUPS


def test_a_row_shows_value_unit_date_and_both_changes() -> None:
    line = _row((make_level(),), "DGS10", _COMPACT_LINE).line

    assert line.startswith("10-year Treasury yield")
    assert line.split()[-5:] == ["4.25", "percent", "2026-12-11", "+0.05", "+0.35"]


def test_the_column_names_say_what_each_figure_is() -> None:
    heading = build_eco_text((make_level(),), _NOW, _COMPACT_LINE).heading

    assert heading.split() == ["series", "latest", "unit", "date", "chg", "1y", "chg"]


def test_a_series_with_one_observation_has_no_change() -> None:
    level = make_level(previous=None, year_ago=None)

    line = _row((level,), "DGS10", _COMPACT_LINE).line

    assert line.split()[-2:] == ["-", "-"]


def test_a_series_with_nothing_stored_shows_dashes_and_no_stale_note() -> None:
    row = _row((make_level(),), "DGS2", _COMPACT_LINE)

    assert row.line.split()[-5:] == ["-", "percent", "-", "-", "-"]
    assert row.note == ""


def test_no_level_at_all_gives_no_rows() -> None:
    assert build_eco_text((), _NOW, _COMPACT_LINE).rows == ()


@pytest.mark.parametrize("width", [_COMPACT_LINE, 90, _WIDE_LINE])
def test_no_line_is_wider_than_the_panel_and_no_figure_is_cut(width: int) -> None:
    levels = _all_levels(latest=121.4567, previous=120.0, year_ago=110.0)

    text = build_eco_text(levels, _NOW, width)

    for row in text.rows:
        assert len(row.line) <= width - _CURSOR_WIDTH, row.line
        assert "…" not in row.line, row.line
    assert len(text.heading) <= width - _CURSOR_WIDTH
    assert max(len(line) for line in text.header.split("\n")) <= width
    assert len(text.footnote) <= width


def test_a_wide_panel_spells_the_units_in_full() -> None:
    levels = _all_levels()

    assert "index, 100 = trend" in _row(levels, "USALOLITOAASTSAM", _WIDE_LINE).line
    assert "index, January 2006 = 100" in _row(levels, "DTWEXBGS", _WIDE_LINE).line
    assert "% change, annual rate" in _row(levels, "A191RL1Q225SBEA", _WIDE_LINE).line
    assert "percentage points" in _row(levels, "JHGDPBRINDX", _WIDE_LINE).line


def test_a_narrow_panel_shortens_the_units_and_keeps_one_on_every_row() -> None:
    levels = _all_levels()

    assert "100=trend" in _row(levels, "USALOLITOAASTSAM", _COMPACT_LINE).line
    assert "% annual" in _row(levels, "A191RL1Q225SBEA", _COMPACT_LINE).line
    assert "pct points" in _row(levels, "JHGDPBRINDX", _COMPACT_LINE).line


def test_a_recession_flag_is_spelled_as_the_whole_number_it_is() -> None:
    level = make_level(series_id="USREC", latest=0.0, previous=1.0, year_ago=None)

    line = _row((level,), "USREC", _COMPACT_LINE).line

    assert line.split()[-7:] == ["0", "0", "or", "1", "2026-12-11", "-1", "-"]


@pytest.mark.parametrize(
    ("series_id", "age_days", "stale"),
    [
        ("DGS10", 4, False),
        ("DGS10", 5, True),
        ("USREC", 40, False),
        ("USREC", 41, True),
    ],
)
def test_a_monthly_series_is_stale_after_40_days_a_daily_one_after_4(
    series_id: str, age_days: int, stale: bool
) -> None:
    fetched = _NOW - dt.timedelta(days=age_days)
    level = make_level(series_id=series_id, updated_at=fetched)

    note = _row((level,), series_id, _COMPACT_LINE).note

    assert bool(note) is stale
    assert not stale or f"stale, age {age_days}.0 d" in note


def test_the_header_tells_the_newest_fetch() -> None:
    levels = (
        make_level(updated_at=_STAMP),
        make_level(series_id="USREC", updated_at=_STAMP - dt.timedelta(days=20)),
    )

    header = build_eco_text(levels, _NOW, _COMPACT_LINE).header

    assert header == "ECO  economic series  fetched 2026-12-12  age 5 h"


def test_the_chart_of_a_series_is_headed_by_its_name_id_and_unit() -> None:
    chart = _row((make_level(),), "DGS10", _COMPACT_LINE).chart

    # Two lines, so that neither wraps on an 80-column terminal and squeezes the plot.
    assert chart.heading == (
        "10-year Treasury yield (DGS10), percent\nfetched 2026-12-12  age 5 h"
    )
    assert (chart.name, chart.label, chart.unit) == (
        "10-year Treasury yield",
        "DGS10",
        "%",
    )


def test_an_index_has_no_unit_sign_on_its_chart() -> None:
    chart = _row(_all_levels(), "VIXCLS", _COMPACT_LINE).chart

    assert chart.unit == ""
