"""``PORTOPT_AUTO_MIGRATE`` reaches both migrating containers and is documented off.

The scheduler and fund entrypoints each run the pending-migration check, so the
opt-out must reach both: with it on only one of them, the other would keep refusing
the same database. The templates document it commented out, so copying one verbatim
keeps the check on.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest
from dotenv import dotenv_values

yaml = pytest.importorskip("yaml")

# unit -> setup -> tests -> ingestion -> repo root (docker-compose.yml owner).
_REPO_ROOT = Path(__file__).resolve().parents[4]
_COMPOSE = _REPO_ROOT / "docker-compose.yml"
_TEMPLATES = [_REPO_ROOT / ".env.example", _REPO_ROOT / "ingestion" / ".env.example"]
_VARIABLE = "PORTOPT_AUTO_MIGRATE"


def _environment(service: str) -> dict[str, str]:
    doc = yaml.safe_load(_COMPOSE.read_text(encoding="utf-8"))
    return doc["services"][service]["environment"]


@pytest.mark.criterion("REQ-OPS-006")
@pytest.mark.parametrize("service", ["scheduler", "fund"])
def test_both_migrating_services_receive_the_opt_out_defaulting_to_off(
    service: str,
) -> None:
    """Validates docker-compose.yml: each service whose entrypoint runs the check gets
    the variable from the shell or the project .env, ``false`` when unset."""
    assert _environment(service)[_VARIABLE] == "${PORTOPT_AUTO_MIGRATE:-false}"


@pytest.mark.criterion("REQ-OPS-006")
@pytest.mark.parametrize(
    "template", _TEMPLATES, ids=lambda p: str(p.relative_to(_REPO_ROOT))
)
def test_the_templates_document_the_opt_out_commented_and_unset(
    template: Path,
) -> None:
    """Validates .env.example and ingestion/.env.example: named for the operator to
    find, but not active, so a verbatim copy keeps the pending check on."""
    text = template.read_text(encoding="utf-8")

    assert _VARIABLE not in dotenv_values(template)
    assert re.search(rf"^#\s*{_VARIABLE}=false$", text, re.MULTILINE)
