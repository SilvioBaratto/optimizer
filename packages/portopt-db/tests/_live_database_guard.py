"""Refuse a PostgreSQL test URL that could reach the live stack's database.

The integration suite creates, migrates and drops databases on the server its URL
names, so the name check alone (``_test`` suffix) is not enough: a scratch database
on the live server is still the live server.
"""

from __future__ import annotations

from sqlalchemy import make_url
from sqlalchemy.engine import URL

TEST_DATABASE_SUFFIX = "_test"
# docker-compose.yml publishes the stack's database on this loopback port.
LIVE_STACK_PORT = 54320
_POSTGRES_DEFAULT_PORT = 5432
_LOOPBACK_HOSTS = frozenset({"localhost", "127.0.0.1", "::1"})
_LOOPBACK = "loopback"


def _server(url: URL) -> tuple[str, int]:
    host = (url.host or _LOOPBACK).lower()
    return (
        _LOOPBACK if host in _LOOPBACK_HOSTS else host,
        url.port or _POSTGRES_DEFAULT_PORT,
    )


def live_database_refusal(url: str, *, live_url: str | None) -> str | None:
    """Return why ``url`` must not be used by the integration suite, or ``None``.

    Args:
        url: The ``PORTOPT_TEST_DATABASE_URL`` under check.
        live_url: The ambient ``DATABASE_URL`` (the database the code would really
            use), if any.

    Returns:
        A reason when the database name lacks the ``_test`` suffix, the port is the
        stack's published one, or the server (host and port, loopback spellings
        taken as one) is the one ``live_url`` names; ``None`` otherwise.
    """
    target = make_url(url)
    if not (target.database or "").endswith(TEST_DATABASE_SUFFIX):
        return (
            f"must name a scratch database ending in '{TEST_DATABASE_SUFFIX}', "
            f"got {target.database!r}"
        )
    if _server(target)[1] == LIVE_STACK_PORT:
        return f"must not use port {LIVE_STACK_PORT}, where the compose stack's database is"
    if live_url and _server(make_url(live_url)) == _server(target):
        return "must point at another server than DATABASE_URL"
    return None
