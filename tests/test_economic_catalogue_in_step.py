"""Guard: the cockpit's economic series catalogue names what ingestion fetches.

``fund`` may not import ingestion, so the ECO screen keeps its own list of the FRED
series with their readable names and units. The tests below read both files with
``ast``, never import either, and fail when a series is added, dropped or moved in or
out of the daily pipeline on one side only. The daily flag decides after how many days a
series is shown as stale.
"""

from __future__ import annotations

import ast
from pathlib import Path

from ._ast_values import module_value

_REPO_ROOT = Path(__file__).resolve().parents[1]
_SCRAPERS = _REPO_ROOT / "ingestion" / "app" / "services" / "macro" / "scrapers"
_SCRAPER = _SCRAPERS / "fred_scraper.py"
_VIEWS = _REPO_ROOT / "fund" / "src" / "fund" / "tui" / "_views"
_CATALOGUE = _VIEWS / "eco_catalogue.py"


def _ingestion_ids(name: str) -> set[str]:
    """The series ids of one of the scraper's dicts, its ``**`` parts included."""
    value = module_value(_SCRAPER.read_text(encoding="utf-8"), name)
    assert isinstance(value, ast.Dict), f"{name} is no dict literal"
    ids: set[str] = set()
    for key, part in zip(value.keys, value.values, strict=True):
        if key is not None:
            ids.add(ast.literal_eval(key))
            continue
        assert isinstance(part, ast.Name), f"{name} spreads something unnamed"
        ids |= _ingestion_ids(part.id)
    return ids


def _catalogue() -> list[tuple[str, bool]]:
    """Each entry of the catalogue as its series id and daily flag, in order."""
    value = module_value(_CATALOGUE.read_text(encoding="utf-8"), "SERIES")
    assert isinstance(value, ast.Tuple), "SERIES is no tuple literal"
    entries = []
    for call in value.elts:
        assert isinstance(call, ast.Call), "SERIES holds something but SeriesInfo(...)"
        flags = {keyword.arg: keyword.value for keyword in call.keywords}
        series_id = ast.literal_eval(call.args[0])
        entries.append((series_id, ast.literal_eval(flags["daily"])))
    return entries


def test_the_catalogue_names_every_series_ingestion_fetches_and_no_other() -> None:
    named = {series_id for series_id, _daily in _catalogue()}

    assert named == _ingestion_ids("FRED_SERIES")


def test_the_catalogue_names_each_series_once() -> None:
    named = [series_id for series_id, _daily in _catalogue()]

    assert len(named) == len(set(named))


def test_the_daily_flags_are_the_series_of_the_daily_pipeline() -> None:
    daily = {series_id for series_id, is_daily in _catalogue() if is_daily}

    assert daily == _ingestion_ids("FRED_DAILY_SERIES")
