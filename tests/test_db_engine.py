"""
Task 3 tests: engine construction, credential hygiene and read-only enforcement.

Most of these run with no database at all. Creating a SQLAlchemy Engine does not open a
connection, so pool and driver configuration can be asserted offline against a fake DSN,
and the credential-leak guard uses a port that refuses instantly rather than a real host.

The final group needs a live Postgres and is skipped unless DATABASE_URL is configured
and reachable. Those are the tests that prove the read-only transaction is enforced by
the server rather than by convention, so they must not be allowed to pass vacuously:
each one executes real SQL.
"""

from __future__ import annotations

import pytest
from sqlalchemy import text
from sqlalchemy.exc import SQLAlchemyError

from src.config import ConfigError, load_settings
from src.db.engine import (
    APPLICATION_NAME,
    CONNECT_TIMEOUT_SECONDS,
    MAX_OVERFLOW,
    POOL_RECYCLE_SECONDS,
    POOL_SIZE,
    DatabaseError,
    get_engine,
    healthcheck,
    make_engine,
    normalize_dsn,
    read_only_connection,
    write_connection,
)

# Matches the fake credentials used in test_config.py: not shaped like a real key, so
# GitHub secret scanning and push protection stay quiet on every commit.
FAKE_PASSWORD = "sup3rs3cret"
FAKE_DSN = f"postgresql://opsuser:{FAKE_PASSWORD}@db.example.com:5432/opspilot"

# 127.0.0.1:1 is reserved and closed, so connecting fails immediately with "connection
# refused" instead of waiting out CONNECT_TIMEOUT_SECONDS against a real host.
UNREACHABLE_DSN = f"postgresql://opsuser:{FAKE_PASSWORD}@127.0.0.1:1/opspilot"


# --- DSN normalisation --------------------------------------------------------------


@pytest.mark.parametrize(
    "dsn",
    [
        "postgres://u:p@h:5432/db",
        "postgresql://u:p@h:5432/db",
        "postgresql+psycopg2://u:p@h:5432/db",
    ],
)
def test_normalize_dsn_pins_the_psycopg2_driver(dsn):
    assert normalize_dsn(dsn) == "postgresql+psycopg2://u:p@h:5432/db"


def test_normalize_dsn_leaves_other_schemes_alone():
    # Guards against mangling a sqlite DSN if tests or a local script ever use one.
    assert normalize_dsn("sqlite:///local.db") == "sqlite:///local.db"


def test_engine_uses_the_psycopg2_dialect():
    assert make_engine(FAKE_DSN).url.drivername == "postgresql+psycopg2"


# --- pool configuration -------------------------------------------------------------


def test_engine_pre_pings_connections():
    # Serverless Postgres drops idle connections; without pre-ping the pool hands out
    # dead ones and the first query of a session fails.
    assert make_engine(FAKE_DSN).pool._pre_ping is True


def test_engine_pool_is_sized_for_a_single_user_app():
    pool = make_engine(FAKE_DSN).pool
    assert pool.size() == POOL_SIZE
    assert pool._max_overflow == MAX_OVERFLOW
    assert pool._recycle == POOL_RECYCLE_SECONDS


def test_engine_sets_connect_timeout_and_application_name(monkeypatch):
    """
    connect_args are consumed inside create_engine and aren't readable off the Engine
    afterwards, so capture what make_engine actually passes. application_name makes
    OpsPilot queries identifiable in pg_stat_activity, and connect_timeout stops a
    wrong host from hanging the app indefinitely.
    """
    captured: dict = {}

    def fake_create_engine(url, **kwargs):
        captured["url"] = url
        captured.update(kwargs)
        return "engine-placeholder"

    monkeypatch.setattr("src.db.engine.create_engine", fake_create_engine)
    make_engine(FAKE_DSN)

    assert captured["connect_args"] == {
        "connect_timeout": CONNECT_TIMEOUT_SECONDS,
        "application_name": APPLICATION_NAME,
    }
    assert captured["pool_pre_ping"] is True
    assert captured["url"] == normalize_dsn(FAKE_DSN)


def test_get_engine_is_cached_so_only_one_pool_exists():
    try:
        load_settings()
    except ConfigError:
        pytest.skip("No DATABASE_URL configured; get_engine() needs real settings.")
    assert get_engine() is get_engine()


# --- credential hygiene -------------------------------------------------------------


def test_engine_repr_does_not_expose_the_password():
    assert FAKE_PASSWORD not in repr(make_engine(FAKE_DSN))


def test_engine_url_string_hides_the_password_by_default():
    assert FAKE_PASSWORD not in make_engine(FAKE_DSN).url.render_as_string()


def test_connection_failure_does_not_leak_the_password():
    """
    The most likely place for a DSN to escape is a connection error: psycopg2's own
    message can contain the full connection string, and that message ends up in
    terminals and CI logs. healthcheck() must mask it.
    """
    engine = make_engine(UNREACHABLE_DSN)
    with pytest.raises(DatabaseError) as exc_info:
        healthcheck(engine)
    message = str(exc_info.value)
    assert FAKE_PASSWORD not in message
    assert "***" in message
    # Host and database are not secret and are what make the error actionable.
    assert "127.0.0.1" in message
    assert "opspilot" in message


def test_connection_failure_does_not_chain_the_raw_driver_error():
    """
    psycopg2's OperationalError text contains the host and port, and for some failure
    modes the connection string. Raising "from None" suppresses that context so it is
    not printed under "during handling of the above exception".
    """
    engine = make_engine(UNREACHABLE_DSN)
    with pytest.raises(DatabaseError) as exc_info:
        healthcheck(engine)
    assert exc_info.value.__cause__ is None
    assert exc_info.value.__suppress_context__ is True


# --- live database: read-only enforcement -------------------------------------------

def _live_engine():
    """Return an engine for the configured database, or skip if there isn't one."""
    try:
        settings = load_settings()
    except ConfigError:
        pytest.skip("No DATABASE_URL configured. See .env.example.")
    engine = make_engine(settings.database_url)
    try:
        healthcheck(engine)
    except DatabaseError:
        pytest.skip("DATABASE_URL is set but the database is not reachable.")
    return engine


def test_healthcheck_reports_the_connected_database():
    engine = _live_engine()
    info = healthcheck(engine)
    assert set(info) == {"server_version", "database", "user"}
    assert info["server_version"]
    assert info["database"]


def test_read_only_connection_can_read():
    engine = _live_engine()
    with read_only_connection(engine) as connection:
        assert connection.execute(text("SELECT 1")).scalar() == 1


@pytest.mark.parametrize(
    "statement",
    [
        "CREATE TABLE opspilot_readonly_probe (id int)",
        "INSERT INTO pg_class (relname) VALUES ('x')",
    ],
)
def test_read_only_connection_refuses_writes(statement):
    """
    Postgres must reject the write itself. If this ever passes without raising, the
    read-only execution option stopped applying and the agent's tools would be able to
    mutate the warehouse.
    """
    engine = _live_engine()
    with pytest.raises(SQLAlchemyError):
        with read_only_connection(engine) as connection:
            connection.execute(text(statement))


def test_write_connection_rolls_back_on_failure():
    """A failed load must leave no table behind, not half of one."""
    engine = _live_engine()
    table = "opspilot_rollback_probe"
    with pytest.raises(RuntimeError):
        with write_connection(engine) as connection:
            connection.execute(text(f"CREATE TABLE {table} (id int)"))
            raise RuntimeError("simulated failure mid-transaction")
    with read_only_connection(engine) as connection:
        exists = connection.execute(
            text("SELECT to_regclass(:name)"), {"name": table}
        ).scalar()
    assert exists is None
