"""Refuse a PostgreSQL test URL that could reach the live stack or the live database.

The integration suite creates, migrates and drops databases, so its URL must name a
scratch database (``_test`` suffix), never the compose stack's published port 54320,
and never the very database ``DATABASE_URL`` names. A scratch database on the same
server as ``DATABASE_URL`` is allowed: that is how CI runs, with one service
container holding both.

What is checked is what the code would really connect to: the connection
parameters SQLAlchemy's psycopg2 dialect hands libpq for the URL (the netloc,
``?host=`` including ``host:port`` and comma-separated lists, ``?hostaddr=``,
``?port=``, ``?dbname=``), with ``PGHOST``, ``PGHOSTADDR``, ``PGPORT`` and
``PGDATABASE`` standing in for whichever of those the URL leaves out. The first three
may be comma-separated lists; ``PGDATABASE`` is one name, as in libpq. A
``service=`` entry (``PGSERVICE``, pg_service.conf) is not read.
Input the guard cannot read (either URL, or a ``PGPORT`` it needs) is refused with
a reason naming it. The check is a pure function of the URLs and the environment;
it never connects.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from sqlalchemy import make_url
from sqlalchemy.dialects.postgresql.psycopg2 import PGDialect_psycopg2
from sqlalchemy.exc import ArgumentError

TEST_DATABASE_SUFFIX = "_test"
# docker-compose.yml publishes the stack's database on this loopback port.
LIVE_STACK_PORT = 54320
_POSTGRES_DEFAULT_PORT = 5432
_LOOPBACK_HOSTS = frozenset({"localhost", "127.0.0.1", "::1"})
_LOOPBACK = "loopback"
# Building connect arguments touches no driver and no network.
_DIALECT = PGDialect_psycopg2()
# The conftest puts the test URL's variable name in front of every reason.
_UNPARSABLE = "is not a URL SQLAlchemy can parse"
_PORT_NOT_A_NUMBER = "names a port that is not a number"
_PGPORT_NOT_A_NUMBER = (
    "cannot be checked: PGPORT, which libpq uses for a port a URL leaves out, is "
    "not a number"
)


class _UnreadableError(Exception):
    """The guard cannot tell what libpq would connect to; the message says why."""


class _UnreadableUrlError(_UnreadableError):
    """The URL itself cannot be read, as opposed to the environment it relies on."""


@dataclass(frozen=True)
class _Targets:
    """Every host, port and database libpq could connect to for one URL."""

    hosts: frozenset[str]
    ports: frozenset[int]
    databases: frozenset[str]


def _split(value: object) -> list[str]:
    if value is None:
        return []
    return [part.strip() for part in str(value).split(",") if part.strip()]


def _host_key(host: str) -> str:
    lowered = host.lower()
    return _LOOPBACK if lowered in _LOOPBACK_HOSTS else lowered


def _pgport(environ: Mapping[str, str]) -> list[int]:
    try:
        return [int(port) for port in _split(environ.get("PGPORT"))]
    except ValueError as exc:
        raise _UnreadableError(_PGPORT_NOT_A_NUMBER) from exc


def _connect_params(url: str) -> dict[str, Any]:
    try:
        parsed = make_url(url)
    except ArgumentError as exc:
        raise _UnreadableUrlError(_UNPARSABLE) from exc
    except ValueError as exc:
        # SQLAlchemy reads the netloc port with int() while it splits the URL.
        raise _UnreadableUrlError(_PORT_NOT_A_NUMBER) from exc
    try:
        return _DIALECT.create_connect_args(parsed)[1]
    except ArgumentError as exc:
        # The dialect refuses a ?port= or ?host=name:port that is not a number.
        raise _UnreadableUrlError(_PORT_NOT_A_NUMBER) from exc


def _targets(url: str, environ: Mapping[str, str]) -> _Targets:
    """Return what libpq could connect to for ``url``.

    libpq fills each parameter the URL leaves out from its own variable, and reads
    a comma-separated value as one entry per host.

    Raises:
        _UnreadableUrlError: ``url`` cannot be parsed or names a port that is not a
            number.
        _UnreadableError: ``PGPORT`` is needed and is not a number.
    """
    params = _connect_params(url)
    hosts = [
        *(_split(params.get("host")) or _split(environ.get("PGHOST"))),
        *(_split(params.get("hostaddr")) or _split(environ.get("PGHOSTADDR"))),
    ]
    # The dialect has already refused a port in the URL that is not a number.
    ports = [int(port) for port in _split(params.get("port"))] or _pgport(environ)
    databases = _split(params.get("dbname"))
    return _Targets(
        # No host at all means libpq connects on this machine.
        hosts=frozenset(_host_key(host) for host in hosts or [_LOOPBACK]),
        ports=frozenset(ports or [_POSTGRES_DEFAULT_PORT]),
        databases=frozenset(databases or [environ.get("PGDATABASE", "")]),
    )


def _live_targets(live_url: str | None, environ: Mapping[str, str]) -> _Targets | None:
    """Return what ``DATABASE_URL`` points libpq at, ``None`` when it is unset.

    Raises:
        _UnreadableError: The targets cannot be read; the message says which input,
            read as the continuation of the test URL's name.
    """
    if not live_url:
        return None
    try:
        return _targets(live_url, environ)
    except _UnreadableUrlError as exc:
        raise _UnreadableError(
            f"cannot be compared with DATABASE_URL, which {exc}"
        ) from exc


def live_database_refusal(
    url: str, *, live_url: str | None, environ: Mapping[str, str]
) -> str | None:
    """Return why ``url`` must not be used by the integration suite, or ``None``.

    Args:
        url: The ``PORTOPT_TEST_DATABASE_URL`` under check.
        live_url: The ambient ``DATABASE_URL`` (the database the code would really
            use), if any.
        environ: The environment libpq would read ``PGHOST``, ``PGHOSTADDR``,
            ``PGPORT`` and ``PGDATABASE`` from.

    Returns:
        A reason, worded to follow the test URL's variable name, when a database
        libpq could connect to lacks the ``_test`` suffix, a port is 54320, a host,
        port and database libpq could use all match the ones ``live_url`` names
        (loopback spellings taken as one), or the guard cannot read one of its
        inputs (either URL, or a ``PGPORT`` it needs); ``None`` otherwise.
    """
    try:
        target = _targets(url, environ)
        live = _live_targets(live_url, environ)
    except _UnreadableError as exc:
        return str(exc)
    names = sorted(target.databases)
    if not all(name.endswith(TEST_DATABASE_SUFFIX) for name in names):
        return (
            f"must name a scratch database ending in '{TEST_DATABASE_SUFFIX}', "
            f"got {names}"
        )
    if LIVE_STACK_PORT in target.ports:
        return (
            f"must not use port {LIVE_STACK_PORT}, where the compose stack's "
            "database is"
        )
    if live is not None and (
        target.hosts & live.hosts
        and target.ports & live.ports
        and target.databases & live.databases
    ):
        return "must not be the database DATABASE_URL names"
    return None
