import os
from logging.config import fileConfig

from sqlalchemy import engine_from_config, pool

from alembic import context
from portopt_db.config import pin_postgres_driver

# this is the Alembic Config object, which provides
# access to the values within the .ini file in use.
config = context.config

# Interpret the config file for Python logging.
# This line sets up loggers basically.
if config.config_file_name is not None:
    fileConfig(config.config_file_name)

# The URL is injected via the DATABASE_URL environment variable (the consumer —
# ingestion, a future fund/, or a CI/dev shell — sets it). portopt_db does not
# import any application settings, so it cannot read the daemon's .env. To avoid
# silently migrating the credentialed alembic.ini default DB when the caller
# forgot to export DATABASE_URL, online migrations refuse to run without it.
# Offline mode (`--sql`) only renders SQL against the ini URL and never touches a
# real database, so the fallback is harmless there.
_db_url = os.getenv("DATABASE_URL")
if _db_url:
    # Alembic keeps option values in a ConfigParser that treats '%' as an
    # interpolation marker; a percent-encoded password would otherwise raise.
    # The driver is pinned because SQLAlchemy 2.1 would resolve a bare
    # postgresql:// to psycopg 3, which migrations were never run against.
    config.set_main_option(
        "sqlalchemy.url", pin_postgres_driver(_db_url).replace("%", "%%")
    )
elif not context.is_offline_mode():
    raise RuntimeError(
        "DATABASE_URL is not set — refusing to run online migrations against "
        "the alembic.ini default database. Export DATABASE_URL (or run via "
        "Docker, which sets it) before `alembic upgrade`."
    )

from portopt_db.migration_lock import acquire_migration_lock

# Importing the models package registers every model on Base.metadata, so
# autogenerate/upgrade see the complete schema.
from portopt_db.models import Base

target_metadata = Base.metadata

# APScheduler's SQLAlchemyJobStore creates these tables at daemon start, outside
# Base.metadata. Autogenerate would otherwise report them as stale and emit a
# drop_table that wipes the persisted schedule of a running daemon.
_DAEMON_OWNED_TABLES = frozenset({"apscheduler_jobs", "fund_apscheduler_jobs"})


def include_object(obj, name, type_, reflected, compare_to) -> bool:
    """Exclude daemon-owned tables, and their indexes, from autogenerate."""
    table = obj if type_ == "table" else getattr(obj, "table", None)
    return getattr(table, "name", None) not in _DAEMON_OWNED_TABLES


def run_migrations_offline() -> None:
    """Run migrations in 'offline' mode."""
    url = config.get_main_option("sqlalchemy.url")
    context.configure(
        url=url,
        target_metadata=target_metadata,
        include_object=include_object,
        literal_binds=True,
        dialect_opts={"paramstyle": "named"},
    )

    with context.begin_transaction():
        context.run_migrations()


def run_migrations_online() -> None:
    """Run migrations in 'online' mode."""
    connectable = engine_from_config(
        config.get_section(config.config_ini_section, {}),
        prefix="sqlalchemy.",
        poolclass=pool.NullPool,
    )

    with connectable.connect() as connection:
        context.configure(
            connection=connection,
            target_metadata=target_metadata,
            include_object=include_object,
        )

        with context.begin_transaction():
            # The scheduler and fund containers come up together and both may
            # migrate on start (a new or up-to-date database, or a stamped one that
            # is behind while PORTOPT_AUTO_MIGRATE is true); taking the lock before
            # Alembic reads alembic_version makes the second runner wait and then
            # see nothing left to apply.
            acquire_migration_lock(connection)
            context.run_migrations()


if context.is_offline_mode():
    run_migrations_offline()
else:
    run_migrations_online()
