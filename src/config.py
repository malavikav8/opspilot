"""
Task 2: Central configuration, loaded from the environment.

Every credential this project needs (the Postgres DSN and the Gemini API key) is read
here and nowhere else, so the ingestion, model and agent layers never touch os.environ
directly and never carry a hard-coded secret.

Secrets come from a local .env file, which is git-ignored and must never be committed.
.env.example documents the required keys with placeholder values and is the only env
file that belongs in version control.

Secret values are never printed. Settings.__repr__, the module's print output and every
ConfigError message show a masked fingerprint instead, so a stray print() or a pytest
traceback in CI can't leak a key.

Check your local setup without revealing any secret:
    python -m src.config
"""
from __future__ import annotations

import os
from collections.abc import Mapping
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from urllib.parse import urlsplit, urlunsplit

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parents[1]
ENV_PATH = PROJECT_ROOT / ".env"

# Verify the current flash-tier model name at build time, naming changes over time.
DEFAULT_GEMINI_MODEL = "gemini-2.0-flash"

# The literal values shipped in .env.example. If one of these survives into a real .env
# it means the file was copied and never filled in, which fails here with a clear
# message instead of as a confusing connection error deep inside an ingestion run.
PLACEHOLDER_VALUES = frozenset(
    {
        "postgresql://user:password@host:port/dbname",
        "your-gemini-api-key-here",
    }
)


class ConfigError(Exception):
    """Raised when required configuration is missing, blank or still a placeholder."""


def mask_secret(value: str, keep: int = 4) -> str:
    """
    Render a secret as a short fingerprint, e.g. "AIza...(39 chars)".

    Enough to confirm which key is loaded, not enough to use it.
    """
    if not value:
        return "(empty)"
    if len(value) <= keep:
        return f"...({len(value)} chars)"
    return f"{value[:keep]}...({len(value)} chars)"


def mask_database_url(url: str) -> str:
    """
    Return the DSN with its password replaced by ***, safe for logs and error messages.

    Host, port and database name are kept because they're useful when debugging a
    connection and aren't secret. An unparseable DSN yields a constant string rather
    than echoing the raw value back.
    """
    if not url:
        return "(empty)"
    try:
        parts = urlsplit(url)
        host = parts.hostname
        port = parts.port  # raises ValueError on a non-numeric port
        username = parts.username
        password = parts.password
    except ValueError:
        return "(unparseable DSN)"
    if host is None:
        return "(unparseable DSN)"

    userinfo = username or ""
    if password:
        userinfo = f"{userinfo}:***"
    netloc = f"{host}:{port}" if port else host
    if userinfo:
        netloc = f"{userinfo}@{netloc}"
    # Query and fragment are dropped: Postgres DSNs carry sslmode and occasionally
    # credentials there, and none of it is needed to identify the target.
    return urlunsplit((parts.scheme, netloc, parts.path, "", ""))


@dataclass(frozen=True, repr=False)
class Settings:
    """Validated runtime configuration. Immutable, and never prints its own secrets."""

    database_url: str
    gemini_api_key: str
    gemini_model: str

    def __repr__(self) -> str:
        return (
            "Settings("
            f"database_url={mask_database_url(self.database_url)!r}, "
            f"gemini_api_key={mask_secret(self.gemini_api_key)!r}, "
            f"gemini_model={self.gemini_model!r})"
        )

    def __str__(self) -> str:
        return self.__repr__()


def _require(name: str, env: Mapping[str, str]) -> str:
    """
    Fetch a required variable, failing loudly and without echoing its value.

    The error message names the variable and how to fix it. It never contains the value,
    because these messages end up in terminals, CI logs and bug reports.
    """
    raw = env.get(name)
    if raw is None or not raw.strip():
        raise ConfigError(
            f"{name} is not set. Copy the template and fill it in:\n"
            f"    cp .env.example .env\n"
            f"Then set {name} in .env (never commit that file)."
        )
    value = raw.strip()
    if value in PLACEHOLDER_VALUES:
        raise ConfigError(
            f"{name} is still the placeholder from .env.example. "
            f"Replace it with a real value in .env."
        )
    return value


def load_settings(
    env: Mapping[str, str] | None = None,
    env_path: Path = ENV_PATH,
) -> Settings:
    """
    Build Settings from the environment, reading .env when no mapping is supplied.

    Real environment variables take precedence over .env, which is what you want in CI
    and in deployment, where secrets arrive through the environment and no .env exists.
    Tests pass an explicit mapping so they never depend on the developer's own .env.
    """
    if env is None:
        load_dotenv(env_path)  # does not override variables already set
        env = os.environ
    model = (env.get("GEMINI_MODEL") or "").strip()
    return Settings(
        database_url=_require("DATABASE_URL", env),
        gemini_api_key=_require("GEMINI_API_KEY", env),
        gemini_model=model or DEFAULT_GEMINI_MODEL,
    )


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Process-wide settings. Every other module should call this, not load_settings."""
    return load_settings()


def main() -> None:
    print(f"Project root: {PROJECT_ROOT}")
    print(f".env present: {ENV_PATH.exists()}")
    try:
        settings = load_settings()
    except ConfigError as exc:
        print(f"\nConfiguration incomplete:\n{exc}")
        raise SystemExit(1)
    print("\nConfiguration loaded (secrets masked):")
    print(f"  DATABASE_URL:   {mask_database_url(settings.database_url)}")
    print(f"  GEMINI_API_KEY: {mask_secret(settings.gemini_api_key)}")
    print(f"  GEMINI_MODEL:   {settings.gemini_model}")


if __name__ == "__main__":
    main()
