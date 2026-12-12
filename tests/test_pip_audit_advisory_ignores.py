"""Guard: CI's ``pip-audit`` ignores only the orjson advisories recorded here.

orjson 3.13.0 is the newest release and the four advisories below list no fixed
version, while langgraph, langgraph-checkpoint-postgres and langsmith (all in the fund
container) require orjson, so ``pip-audit --strict`` could not pass without ignoring
them. An ignore must not outlive the release it was granted for: the second test fails
as soon as ``uv.lock`` pins another orjson, which forces a fresh audit without the
ignores before the entries are kept, adjusted or dropped.
"""

from __future__ import annotations

import re
from pathlib import Path

import tomllib

_ROOT = Path(__file__).resolve().parents[1]
_CI_WORKFLOW = _ROOT / ".github" / "workflows" / "ci.yml"
_UV_LOCK = _ROOT / "uv.lock"

# PYSEC-2026-4403: two JSON keys with the same 64-bit hash reuse one cached key.
# PYSEC-2026-4404 and -4406: dumps() writes past its buffer for crafted lists, tuples
# and nested arrays. PYSEC-2026-4405: loads() reads a released memoryview.
_IGNORED_ADVISORIES = {
    "PYSEC-2026-4403",
    "PYSEC-2026-4404",
    "PYSEC-2026-4405",
    "PYSEC-2026-4406",
}
_ORJSON_RELEASE_WITHOUT_A_FIX = "3.13.0"


def _advisories_ignored_by_ci() -> set[str]:
    workflow = _CI_WORKFLOW.read_text(encoding="utf-8")
    return set(re.findall(r"--ignore-vuln\s+([A-Z]+-[0-9]+-[0-9]+)", workflow))


def _locked_orjson_versions() -> set[str]:
    lock = tomllib.loads(_UV_LOCK.read_text(encoding="utf-8"))
    return {p["version"] for p in lock["package"] if p["name"] == "orjson"}


def test_ci_ignores_exactly_the_recorded_orjson_advisories() -> None:
    """Adding or dropping an ignore in ci.yml needs the same change here."""
    assert _advisories_ignored_by_ci() == _IGNORED_ADVISORIES


def test_the_ignores_expire_with_the_orjson_release_they_were_granted_for() -> None:
    """A new orjson may fix the advisories: audit without the ignores, then update."""
    assert _locked_orjson_versions() == {_ORJSON_RELEASE_WITHOUT_A_FIX}, (
        "uv.lock pins another orjson: run pip-audit without --ignore-vuln; drop the "
        "ignores the new release fixes, or record the release these ones still hold for"
    )
