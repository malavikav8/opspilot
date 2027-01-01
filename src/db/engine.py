"""
Task 3: PostgreSQL engine and session management.

Every database connection in OpsPilot is created here. The ingestion loader, the KPI
queries, the feature builder and the agent's analytical tools all go through this
module, so connection settings, pooling and credential handling exist in one place.

Two guarantees this layer provides:

1. No credential ever reaches a log or a traceback. The DSN is read from src.config
   (never os.environ) and every error message raised here routes the DSN through
   mask_database_url first. SQLAlchemy's own Engine repr masks the password too, but
   a raw DSN in an exception message would defeat that, so connection failures are
   re-raised with a masked target.

2. Read-only access is enforced by the database, not by convention. The PRD requires
   the Gemini agent to call read-only analytical tools; read_only_connection() opens a
   connection whose transaction Postgres itself marks READ ONLY, so an INSERT, UPDATE,
   DELETE or DDL statement fails at the server even if a tool is written incorrectly
   or a model-generated query asks for one. Write access requires the separate,
   explicitly named write_connection(), which ingestion uses.

Check connectivity without revealing the DSN:

    python -m src.db.engine
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from functools import lru_cache

from sqlalchemy import Engine, create_engine, text
from sqlalchemy.engine import Connection
from sqlalchemy.exc import SQLAlchemyError

from src.config import ConfigError, get_settings, mask_database_url

# Identifies OpsPilot connections in pg_stat_activity, so a long-running query from
# this app is distinguishable from anything else hitting the same database.
APPLICATION_NAME = "opspilot"

# Seconds to wait for a TCP connection before failing. Neon's free tier suspends idle
# compute and takes a few seconds to wake, so this is deliberately not aggressive.
CONNECT_TIMEOUT_SECONDS = 15

# Small pool: this is a single-user Streamlit app plus batch ingestion, not a service.
# Staying well under a free-tier connection cap matters more than concurrency here.
POOL_SIZE = 5
MAX_OVERFLOW = 2
# Recycle below typical server-side and proxy idle timeouts so a pooled connection is
# never handed out after the server has already dropped it.
POOL_RECYCLE_SECONDS = 300


class DatabaseError(Exception):
    """Raised when the database is unreachable or misconfigured."""


def normalize_dsn(dsn: str) -> str:
    """
    Return the DSN with an explicit psycopg2 driver.

    Neon, Heroku and several hosted providers hand out URLs beginning with
    'postgres://', which SQLAlchemy 2.x no longer accepts, and a bare 'postgresql://'
    resolves to whatever DBAPI happens to be installed. Pinning the driver here means
    the dialect is decided by this project, not by the environment it runs in.
    """
    for prefix in ("postgres://", "postgresql://"):
        if dsn.startswith(prefix):
            return "postgresql+psycopg2://" + dsn[len(prefix) :]
    return dsn


def make_engine(dsn: str, *, echo: bool = False) -> Engine:
    """
    Build an Engine for an explicit DSN.

    Separate from get_engine() so tests can construct an engine for a fake DSN without
    touching the process-wide settings or the developer's .env. Creating an Engine does
    not open a connection, so this stays offline until something actually connects.
    """
    return create_engine(
        normalize_dsn(dsn),
        echo=echo,
        # Verify a pooled connection is still alive before handing it out. Required on
        # serverless Postgres, where idle connections are closed underneath the pool.
        pool_pre_ping=True,
        pool_size=POOL_SIZE,
        max_overflow=MAX_OVERFLOW,
        pool_recycle=POOL_RECYCLE_SECONDS,
        connect_args={
            "connect_timeout": CONNECT_TIMEOUT_SECONDS,
            "application_name": APPLICATION_NAME,
        },
    )


@lru_cache(maxsize=1)
def get_engine() -> Engine:
    """
    The process-wide Engine, built from configured settings.

    Cached because an Engine owns a connection pool: building a second one would open a
    second pool against the same database. Every caller in the app should use this.
    """
    settings = get_settings()
    return make_engine(settings.database_url)


@contextmanager
def read_only_connection(engine: Engine | None = None) -> Iterator[Connection]:
    """
    Open a connection whose transaction Postgres marks READ ONLY, then roll it back.

    This is the only connection the analytical tools and the agent are allowed to use.
    The transaction is read-only at the server, so a write attempted through it raises
    instead of committing, and the unconditional rollback on exit means even a
    read-only transaction leaves no state behind.

    Postgres rejects writes in a read-only transaction with error 25006
    (read_only_sql_transaction); that surfaces to the caller as a SQLAlchemy error
    rather than being silently swallowed here.
    """
    engine = engine or get_engine()
    connection = engine.connect().execution_options(postgresql_readonly=True)
    try:
        yield connection
    finally:
        # Reads need no commit, and rolling back guarantees nothing is left open on a
        # pooled connection that is about to be reused.
        connection.rollback()
        connection.close()


@contextmanager
def write_connection(engine: Engine | None = None) -> Iterator[Connection]:
    """
    Open a read-write connection in a transaction, committing only on success.

    Named explicitly so that write access is a deliberate choice at the call site.
    Ingestion and schema creation use this; nothing in the agent path should. A failure
    anywhere in the block rolls the whole transaction back, so a partial load cannot
    leave half a table behind.
    """
    engine = engine or get_engine()
    connection = engine.connect()
    try:
        yield connection
    except Exception:
        connection.rollback()
        raise
    else:
        connection.commit()
    finally:
        connection.close()


def healthcheck(engine: Engine | None = None) -> dict[str, str]:
    """
    Confirm the database is reachable and report what answered.

    Returns the server version, database name and connected user, which is enough to
    catch the common misconfiguration of pointing at the wrong database. Connection
    failures are re-raised as DatabaseError with the DSN masked, because the original
    psycopg2 message can contain the full connection string.
    """
    engine = engine or get_engine()
    try:
        with read_only_connection(engine) as connection:
            row = connection.execute(
                text("SELECT version(), current_database(), current_user")
            ).one()
    except SQLAlchemyError as exc:
        target = engine.url.render_as_string(hide_password=False)
        raise DatabaseError(
            f"Could not query {mask_database_url(target)}. "
            f"Check DATABASE_URL in .env and that the database is running.\n"
            f"Underlying error: {type(exc).__name__}"
        ) from None
    version, database, user = row
    return {
        "server_version": str(version).split(" on ")[0],
        "database": str(database),
        "user": str(user),
    }


def main() -> None:
    try:
        settings = get_settings()
    except ConfigError as exc:
        # Same clean exit as python -m src.config: a missing .env is a setup problem,
        # not a crash worth a traceback.
        print(f"Configuration incomplete:\n{exc}")
        raise SystemExit(1)
    print(f"Target: {mask_database_url(settings.database_url)}")
    try:
        info = healthcheck()
    except DatabaseError as exc:
        print(f"\nDatabase unreachable:\n{exc}")
        raise SystemExit(1)
    print("\nConnected:")
    for key, value in info.items():
        print(f"  {key}: {value}")


if __name__ == "__main__":
    main()
