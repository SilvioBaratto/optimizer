"""The live-database guard of the PostgreSQL integration suite.

``tests/integration/conftest.py`` refuses a ``PORTOPT_TEST_DATABASE_URL`` that could
reach the live stack or the database ``DATABASE_URL`` names, because the integration
tests create, migrate and drop databases. The guard is a pure function: these tests
never connect anywhere, they only hand it URLs and an environment.
"""

from __future__ import annotations

from pathlib import Path

import pytest
from _live_database_guard import live_database_refusal

_REPO_ROOT = Path(__file__).resolve().parents[3]
_CI_WORKFLOW = _REPO_ROOT / ".github" / "workflows" / "ci.yml"
_SCRATCH = "postgresql://postgres:postgres@localhost:54399/portopt_test"
_CI_LIVE = "postgresql://postgres:postgres@localhost:5432/optimizer_db"
_CI_TEST = "postgresql://postgres:postgres@localhost:5432/portopt_test"


def _refusal(
    url: str, *, live_url: str | None = None, environ: dict[str, str] | None = None
) -> str | None:
    return live_database_refusal(url, live_url=live_url, environ=environ or {})


def _ci_integration_urls() -> tuple[str, str]:
    yaml = pytest.importorskip("yaml")
    job = yaml.safe_load(_CI_WORKFLOW.read_text(encoding="utf-8"))["jobs"][
        "postgres-integration"
    ]
    test_urls = [
        step["env"]["PORTOPT_TEST_DATABASE_URL"]
        for step in job["steps"]
        if "PORTOPT_TEST_DATABASE_URL" in step.get("env", {})
    ]
    assert len(test_urls) == 1
    return job["env"]["DATABASE_URL"], test_urls[0]


@pytest.mark.criterion("REQ-DB-012")
def test_ci_s_own_pair_of_urls_passes_the_guard() -> None:
    """Validates _live_database_guard.live_database_refusal on the URLs the
    postgres-integration job sets: one service container, two databases."""
    live, test = _ci_integration_urls()

    assert (live, test) == (_CI_LIVE, _CI_TEST)
    assert _refusal(test, live_url=live) is None


@pytest.mark.criterion("REQ-DB-012")
def test_ci_s_pair_passes_without_reading_the_workflow() -> None:
    """Validates _live_database_guard.live_database_refusal on CI's URLs as literals,
    so the regression test still runs where PyYAML is missing (the test above then
    skips)."""
    assert _refusal(_CI_TEST, live_url=_CI_LIVE) is None


@pytest.mark.criterion("REQ-DB-012")
def test_a_scratch_database_on_another_server_is_accepted() -> None:
    """Validates _live_database_guard.live_database_refusal on the README example."""
    assert _refusal(_SCRATCH, live_url=_CI_LIVE) is None


@pytest.mark.criterion("REQ-DB-012")
def test_a_name_without_the_test_suffix_is_refused() -> None:
    """Validates _live_database_guard.live_database_refusal on the database name."""
    url = "postgresql://postgres:postgres@localhost:54399/portopt"

    assert "_test" in (_refusal(url) or "")


@pytest.mark.criterion("REQ-DB-012")
@pytest.mark.parametrize("host", ["localhost", "127.0.0.1"])
def test_the_live_stacks_published_port_is_refused(host: str) -> None:
    """Validates _live_database_guard.live_database_refusal: port 54320 is where the
    compose stack publishes its database, whatever the database is called."""
    url = f"postgresql://postgres:postgres@{host}:54320/scratch_test"

    assert "54320" in (_refusal(url) or "")


@pytest.mark.criterion("REQ-DB-012")
def test_the_database_database_url_names_is_refused() -> None:
    """Validates _live_database_guard.live_database_refusal: the same server and the
    same database as DATABASE_URL, even with a ``_test`` name."""
    live = "postgresql://postgres:postgres@db.internal:6543/shared_test"
    url = "postgresql://other:secret@db.internal:6543/shared_test"

    assert "DATABASE_URL" in (_refusal(url, live_url=live) or "")


@pytest.mark.criterion("REQ-DB-012")
def test_a_test_url_equal_to_database_url_is_refused() -> None:
    """Validates _live_database_guard.live_database_refusal when both variables hold
    the same URL."""
    assert _refusal(_CI_TEST, live_url=_CI_TEST) is not None


@pytest.mark.criterion("REQ-DB-012")
def test_loopback_spellings_and_the_default_port_count_as_one_server() -> None:
    """Validates _live_database_guard.live_database_refusal: localhost and 127.0.0.1
    name the same server, and an omitted port is PostgreSQL's 5432."""
    live = "postgresql://postgres:postgres@localhost/scratch_test"
    url = "postgresql://postgres:postgres@127.0.0.1:5432/scratch_test"

    assert _refusal(url, live_url=live) is not None


@pytest.mark.criterion("REQ-DB-012")
@pytest.mark.parametrize(
    "url",
    [
        "postgresql://postgres:postgres@localhost/scratch_test?port=54320",
        "postgresql://postgres:postgres@/scratch_test?host=localhost&port=54320",
        "postgresql://postgres:postgres@/scratch_test?host=a,b&port=5432,54320",
        "postgresql://postgres:postgres@/scratch_test?host=localhost:54320",
        "postgresql://postgres:postgres@/scratch_test?host=a:5432&host=b:54320",
    ],
    ids=[
        "port-in-query",
        "host-and-port-in-query",
        "multi-host",
        "host-colon-port",
        "repeated-host-colon-port",
    ],
)
def test_a_port_given_in_the_query_string_is_checked_too(url: str) -> None:
    """Validates _live_database_guard.live_database_refusal: libpq takes host and port
    from the query string as well, so 54320 there is refused like in the netloc."""
    assert "54320" in (_refusal(url) or "")


@pytest.mark.criterion("REQ-DB-012")
def test_pgport_fills_in_a_port_the_url_omits() -> None:
    """Validates _live_database_guard.live_database_refusal with PGPORT=54320: libpq
    uses it when the URL names no port."""
    url = "postgresql://postgres:postgres@localhost/scratch_test"

    assert "54320" in (_refusal(url, environ={"PGPORT": "54320"}) or "")


@pytest.mark.criterion("REQ-DB-012")
def test_pgport_is_ignored_when_the_url_names_a_port() -> None:
    """Validates _live_database_guard.live_database_refusal: an explicit port wins
    over PGPORT, as in libpq."""
    assert _refusal(_SCRATCH, environ={"PGPORT": "54320"}) is None


@pytest.mark.criterion("REQ-DB-012")
@pytest.mark.parametrize(
    ("url", "environ"),
    [
        ("postgresql://postgres:postgres@/optimizer_db_test?hostaddr=127.0.0.1", {}),
        ("postgresql://postgres:postgres@/optimizer_db_test", {"PGHOST": "localhost"}),
    ],
    ids=["hostaddr", "pghost"],
)
def test_a_host_given_outside_the_netloc_is_compared_with_database_url(
    url: str, environ: dict[str, str]
) -> None:
    """Validates _live_database_guard.live_database_refusal: ``hostaddr`` and PGHOST
    point libpq at a server too, so they count when comparing with DATABASE_URL."""
    live = "postgresql://postgres:postgres@localhost:5432/optimizer_db_test"

    assert _refusal(url, live_url=live, environ=environ) is not None


@pytest.mark.criterion("REQ-DB-012")
def test_a_dbname_in_the_query_string_must_be_a_scratch_name_too() -> None:
    """Validates _live_database_guard.live_database_refusal: ``?dbname=`` would make
    libpq connect to that database instead of the path's ``_test`` one."""
    url = "postgresql://postgres:postgres@localhost:54399/portopt_test?dbname=optimizer_db"

    assert "_test" in (_refusal(url) or "")


@pytest.mark.criterion("REQ-DB-012")
def test_a_port_that_is_not_a_number_is_refused() -> None:
    """Validates _live_database_guard.live_database_refusal: a port the guard cannot
    read is a port it cannot rule out."""
    url = "postgresql://postgres:postgres@localhost/scratch_test?port=five"

    assert _refusal(url) is not None


@pytest.mark.criterion("REQ-DB-012")
def test_a_url_with_no_host_at_all_counts_as_this_machine() -> None:
    """Validates _live_database_guard.live_database_refusal: with no host anywhere
    libpq connects locally, so it matches a DATABASE_URL on localhost."""
    url = "postgresql://postgres:postgres@/optimizer_db_test"
    live = "postgresql://postgres:postgres@localhost:5432/optimizer_db_test"

    assert _refusal(url, live_url=live) is not None
