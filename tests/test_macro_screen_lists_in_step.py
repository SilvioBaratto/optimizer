"""Guard: the regions and markets of the MKTS screen are those ingestion sweeps.

Neither ``fund`` nor ``portopt-db`` may import ingestion, so the screen's region chips
and the order the market groups are listed in are copies. The tests below read both
sides with ``ast``, never import either, and fail when one side is changed alone.
"""

from __future__ import annotations

import ast
from pathlib import Path

from ._ast_values import module_value

_REPO_ROOT = Path(__file__).resolve().parents[1]
_MARKET_DATA = _REPO_ROOT / "ingestion" / "app" / "services" / "market_data"
_SECTOR_SWEEP = _MARKET_DATA / "market_structure_service.py"
_SUMMARY_SWEEP = _MARKET_DATA / "yfinance" / "market" / "market_summary.py"
_VIEWS = _REPO_ROOT / "fund" / "src" / "fund" / "tui" / "_views"
_REGION_CHIPS = _VIEWS / "mkts_model.py"
_PORTOPT_DB = _REPO_ROOT / "packages" / "portopt-db" / "src" / "portopt_db"
_READ_PORT = _PORTOPT_DB / "macro_views.py"


def _codes(path: Path, name: str) -> tuple[str, ...]:
    return ast.literal_eval(module_value(path.read_text(encoding="utf-8"), name))


def test_the_region_chips_are_the_regions_the_sector_sweep_stores() -> None:
    assert _codes(_REGION_CHIPS, "REGIONS") == _codes(_SECTOR_SWEEP, "DEFAULT_REGIONS")


def test_the_market_groups_follow_the_order_the_summary_sweep_takes_them() -> None:
    listed = _codes(_READ_PORT, "MARKET_ORDER")

    assert listed == _codes(_SUMMARY_SWEEP, "MARKET_IDENTIFIERS")
