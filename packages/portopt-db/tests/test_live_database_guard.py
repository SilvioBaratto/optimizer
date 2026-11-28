"""The live-database guard of the PostgreSQL integration suite.

``tests/integration/conftest.py`` refuses a ``PORTOPT_TEST_DATABASE_URL`` that could
reach the live stack, because the integration tests create, migrate and drop
databases. A ``_test`` suffix alone is not enough: a scratch database on the live
server is still the live server.
"""

from __future__ import annotations

import pytest
from _live_database_guard import live_database_refusal

_SCRATCH = "postgresql://postgres:postgres@localhost:54399/portopt_test"


@pytest.mark.criterion("REQ-DB-012")
def test_a_scratch_database_on_another_server_is_accepted() -> None:
    """Validates _live_database_guard.live_database_refusal on the README example."""
    assert live_database_refusal(_SCRATCH, live_url=None) is None


@pytest.mark.criterion("REQ-DB-012")
def test_a_name_without_the_test_suffix_is_refused() -> None:
    """Validates _live_database_guard.live_database_refusal on the database name."""
    url = "postgresql://postgres:postgres@localhost:54399/portopt"

    assert "_test" in (live_database_refusal(url, live_url=None) or "")


@pytest.mark.criterion("REQ-DB-012")
@pytest.mark.parametrize("host", ["localhost", "127.0.0.1"])
def test_the_live_stacks_published_port_is_refused(host: str) -> None:
    """Validates _live_database_guard.live_database_refusal: port 54320 is where the
    compose stack publishes its database, whatever the database is called."""
    url = f"postgresql://postgres:postgres@{host}:54320/scratch_test"

    assert "54320" in (live_database_refusal(url, live_url=None) or "")


@pytest.mark.criterion("REQ-DB-012")
def test_the_server_database_url_points_at_is_refused() -> None:
    """Validates _live_database_guard.live_database_refusal against DATABASE_URL: a
    scratch database on the same server and port as the live one is refused too."""
    live = "postgresql://postgres:postgres@db.internal:6543/optimizer_db"
    url = "postgresql://postgres:postgres@db.internal:6543/scratch_test"

    assert "DATABASE_URL" in (live_database_refusal(url, live_url=live) or "")


@pytest.mark.criterion("REQ-DB-012")
def test_loopback_spellings_count_as_one_host() -> None:
    """Validates _live_database_guard.live_database_refusal: localhost and 127.0.0.1
    name the same server, and an omitted port is PostgreSQL's 5432."""
    live = "postgresql://postgres:postgres@localhost/optimizer_db"
    url = "postgresql://postgres:postgres@127.0.0.1:5432/scratch_test"

    assert live_database_refusal(url, live_url=live) is not None
