"""Refuse a PostgreSQL test URL that could reach the live stack or the live database.

The integration suite creates, migrates and drops databases, so its URL must name a
scratch database (``_test`` suffix), never the compose stack's published port 54320,
and never the very database ``DATABASE_URL`` names. A scratch database on the same
server as ``DATABASE_URL`` is allowed: that is how CI runs, with one service
container holding both. libpq also takes the host, port and database from the
query string (``?host=``, ``?hostaddr=``, ``?port=``, ``?dbname=``, comma-separated
for several hosts) and fills an omitted host, port or database from ``PGHOST``,
``PGPORT`` and ``PGDATABASE``, so every one of those is read too. The check is a
pure function of the URLs and the environment; it never connects.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

from sqlalchemy import make_url

TEST_DATABASE_SUFFIX = "_test"
# docker-compose.yml publishes the stack's database on this loopback port.
LIVE_STACK_PORT = 54320
_POSTGRES_DEFAULT_PORT = 5432
_LOOPBACK_HOSTS = frozenset({"localhost", "127.0.0.1", "::1"})
_LOOPBACK = "loopback"


@dataclass(frozen=True)
class _Targets:
    """Every host, port and database libpq could connect to for one URL."""

    hosts: frozenset[str]
    ports: frozenset[int]
    databases: frozenset[str]


def _query_values(query: Mapping[str, str | tuple[str, ...]], key: str) -> list[str]:
    raw = query.get(key)
    if raw is None:
        return []
    items = (raw,) if isinstance(raw, str) else raw
    return [part.strip() for item in items for part in item.split(",") if part.strip()]


def _host_key(host: str) -> str:
    lowered = host.lower()
    return _LOOPBACK if lowered in _LOOPBACK_HOSTS else lowered


def _targets(url: str, environ: Mapping[str, str]) -> _Targets:
    """Return what libpq could connect to for ``url``.

    Raises:
        ValueError: A port is not a number.
    """
    parsed = make_url(url)
    query = parsed.query
    hosts = [*_query_values(query, "host"), *_query_values(query, "hostaddr")]
    hosts += [parsed.host] if parsed.host else []
    ports = [int(port) for port in _query_values(query, "port")]
    ports += [parsed.port] if parsed.port else []
    databases = _query_values(query, "dbname")
    databases += [parsed.database] if parsed.database else []
    # No host at all means libpq connects on this machine.
    fallback_host = environ.get("PGHOST") or _LOOPBACK
    return _Targets(
        hosts=frozenset(_host_key(host) for host in hosts or [fallback_host]),
        ports=frozenset(
            ports or [int(environ.get("PGPORT") or _POSTGRES_DEFAULT_PORT)]
        ),
        databases=frozenset(databases or [environ.get("PGDATABASE", "")]),
    )


def live_database_refusal(
    url: str, *, live_url: str | None, environ: Mapping[str, str]
) -> str | None:
    """Return why ``url`` must not be used by the integration suite, or ``None``.

    Args:
        url: The ``PORTOPT_TEST_DATABASE_URL`` under check.
        live_url: The ambient ``DATABASE_URL`` (the database the code would really
            use), if any.
        environ: The environment libpq would read ``PGHOST``, ``PGPORT`` and
            ``PGDATABASE`` from.

    Returns:
        A reason when a database libpq could connect to lacks the ``_test`` suffix,
        a port is 54320 or not a number, or a host, port and database libpq could
        use all match the ones ``live_url`` names (loopback spellings taken as one);
        ``None`` otherwise.
    """
    try:
        target = _targets(url, environ)
        live = _targets(live_url, environ) if live_url else None
    except ValueError:
        return "names a port that is not a number"
    names = sorted(target.databases)
    if not all(name.endswith(TEST_DATABASE_SUFFIX) for name in names):
        return f"must name a scratch database ending in '{TEST_DATABASE_SUFFIX}', got {names}"
    if LIVE_STACK_PORT in target.ports:
        return f"must not use port {LIVE_STACK_PORT}, where the compose stack's database is"
    if live is not None and (
        target.hosts & live.hosts
        and target.ports & live.ports
        and target.databases & live.databases
    ):
        return "must not be the database DATABASE_URL names"
    return None
