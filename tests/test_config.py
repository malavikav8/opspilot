"""
Task 2 tests: configuration loading, secret masking and env-file hygiene.

Every test passes an explicit env mapping, so none of them read the developer's real
.env and none of them need a database or an API key to run.

The final group is a guard rather than a unit test: it asserts that .env stays
git-ignored and that no env file other than .env.example is ever tracked. If someone
later loosens .gitignore or force-adds a .env, pytest fails before the secret reaches
a public commit.
"""
from __future__ import annotations

import subprocess
from pathlib import Path

import pytest

from src.config import (
    DEFAULT_GEMINI_MODEL,
    PROJECT_ROOT,
    ConfigError,
    Settings,
    load_settings,
    mask_database_url,
    mask_secret,
)

# Deliberately not shaped like a real Google API key: a literal "AIzaSy..." string
# here would trip GitHub secret scanning and push protection on every commit.
FAKE_DSN = "postgresql://opsuser:sup3rs3cret@db.example.com:5432/opspilot"
FAKE_KEY = "test-gemini-key-not-a-real-credential"

VALID_ENV = {
    "DATABASE_URL": FAKE_DSN,
    "GEMINI_API_KEY": FAKE_KEY,
    "GEMINI_MODEL": "gemini-2.0-flash",
}


# --- loading and validation -------------------------------------------------------

def test_loads_a_complete_environment():
    settings = load_settings(env=VALID_ENV)
    assert settings.database_url == FAKE_DSN
    assert settings.gemini_api_key == FAKE_KEY
    assert settings.gemini_model == "gemini-2.0-flash"


def test_model_falls_back_to_default_when_absent():
    env = {k: v for k, v in VALID_ENV.items() if k != "GEMINI_MODEL"}
    assert load_settings(env=env).gemini_model == DEFAULT_GEMINI_MODEL


def test_model_falls_back_to_default_when_blank():
    env = VALID_ENV | {"GEMINI_MODEL": "   "}
    assert load_settings(env=env).gemini_model == DEFAULT_GEMINI_MODEL


@pytest.mark.parametrize("missing", ["DATABASE_URL", "GEMINI_API_KEY"])
def test_missing_required_variable_raises(missing):
    env = {k: v for k, v in VALID_ENV.items() if k != missing}
    with pytest.raises(ConfigError, match=missing):
        load_settings(env=env)


@pytest.mark.parametrize("blank", ["", "   ", "\n"])
def test_blank_required_variable_raises(blank):
    env = VALID_ENV | {"GEMINI_API_KEY": blank}
    with pytest.raises(ConfigError, match="GEMINI_API_KEY"):
        load_settings(env=env)


@pytest.mark.parametrize(
    ("name", "placeholder"),
    [
        ("DATABASE_URL", "postgresql://user:password@host:port/dbname"),
        ("GEMINI_API_KEY", "your-gemini-api-key-here"),
    ],
)
def test_unfilled_placeholder_from_env_example_raises(name, placeholder):
    env = VALID_ENV | {name: placeholder}
    with pytest.raises(ConfigError, match="placeholder"):
        load_settings(env=env)


def test_values_are_stripped():
    env = VALID_ENV | {"GEMINI_API_KEY": f"  {FAKE_KEY}  "}
    assert load_settings(env=env).gemini_api_key == FAKE_KEY


def test_settings_are_immutable():
    settings = load_settings(env=VALID_ENV)
    with pytest.raises(Exception):
        settings.gemini_api_key = "overwritten"  # type: ignore[misc]


# --- secret masking ---------------------------------------------------------------

def test_repr_does_not_contain_the_api_key():
    settings = load_settings(env=VALID_ENV)
    assert FAKE_KEY not in repr(settings)
    assert FAKE_KEY not in str(settings)
    # Only a 4-char prefix and the length survive.
    assert f"test...({len(FAKE_KEY)} chars)" in repr(settings)


def test_repr_does_not_contain_the_database_password():
    settings = load_settings(env=VALID_ENV)
    assert "sup3rs3cret" not in repr(settings)
    assert "sup3rs3cret" not in str(settings)


def test_repr_keeps_non_secret_context_for_debugging():
    text = repr(load_settings(env=VALID_ENV))
    assert "db.example.com" in text
    assert "opspilot" in text
    assert "gemini-2.0-flash" in text


def test_error_message_never_echoes_the_secret():
    # A too-short key is still a secret: the message must name the variable, not quote it.
    env = VALID_ENV | {"DATABASE_URL": ""}
    with pytest.raises(ConfigError) as excinfo:
        load_settings(env=env)
    assert "sup3rs3cret" not in str(excinfo.value)
    assert FAKE_KEY not in str(excinfo.value)


def test_mask_secret_truncates():
    assert mask_secret("AIzaSyVerySecretValue") == "AIza...(21 chars)"
    assert mask_secret("") == "(empty)"
    assert "abc" not in mask_secret("abc", keep=4)


def test_mask_database_url_replaces_password():
    masked = mask_database_url(FAKE_DSN)
    assert masked == "postgresql://opsuser:***@db.example.com:5432/opspilot"


def test_mask_database_url_drops_query_string():
    # sslmode and friends can carry credentials; none of it is needed to identify a host.
    masked = mask_database_url(f"{FAKE_DSN}?sslmode=require&password=leaky")
    assert "leaky" not in masked
    assert "sslmode" not in masked


def test_mask_database_url_handles_unparseable_input():
    # The .env.example placeholder has a non-numeric port and must not crash masking.
    assert mask_database_url("postgresql://user:password@host:port/dbname") == (
        "(unparseable DSN)"
    )
    assert mask_database_url("") == "(empty)"


def test_mask_database_url_without_credentials():
    assert mask_database_url("postgresql://localhost:5432/opspilot") == (
        "postgresql://localhost:5432/opspilot"
    )


# --- env file hygiene (guards the repo, not the code) ------------------------------

def _git(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["git", *args],
        cwd=PROJECT_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )


requires_git = pytest.mark.skipif(
    not (PROJECT_ROOT / ".git").exists(),
    reason="not a git checkout",
)


@requires_git
@pytest.mark.parametrize(
    "candidate",
    [".env", ".env.local", ".env.production", ".env.development"],
)
def test_env_files_are_git_ignored(candidate):
    result = _git("check-ignore", "-q", candidate)
    assert result.returncode == 0, (
        f"{candidate} is NOT git-ignored. Add it to .gitignore before creating it, "
        f"or a real secret can reach a public commit."
    )


@requires_git
def test_env_example_stays_tracked():
    # The template is the one env file that belongs in version control.
    assert not _git("check-ignore", "-q", ".env.example").returncode == 0


@requires_git
def test_no_real_env_file_is_tracked():
    tracked = _git("ls-files").stdout.split()
    offenders = [
        path
        for path in tracked
        if Path(path).name.startswith(".env") and Path(path).name != ".env.example"
    ]
    assert not offenders, f"env files committed to the repo: {offenders}"


@requires_git
def test_no_private_key_files_are_tracked():
    tracked = _git("ls-files").stdout.split()
    offenders = [p for p in tracked if p.endswith((".pem", ".key", ".p12", ".pfx"))]
    assert not offenders, f"private key material committed to the repo: {offenders}"
