"""What a deployed API refuses to run with, and that saying so gives no secret away."""

import json
import os
import subprocess
import sys
from pathlib import Path
from urllib.parse import quote

import pytest
from pydantic import ValidationError
from sqlalchemy.engine import make_url

from app.config import Settings

BACKEND = Path(__file__).resolve().parents[1]

# Everything a deployed API needs. Tests start from this and break one thing.
GOOD = {
    "RAILWAY_ENVIRONMENT_NAME": "production",
    "DATABASE_URL": "postgresql://postgres.abc:pass%40word@pooler.test:5432/postgres",
    "S3_ENDPOINT_URL": "https://s3.us-east-1.amazonaws.com",
    "S3_ACCESS_KEY": "access",
    "S3_SECRET_KEY": "secret",
    "S3_BUCKET": "film",
    "S3_PUBLIC_URL": "",
    "AUTH_ENABLED": "true",
    "SUPABASE_JWKS_URL": "https://abc.supabase.co/auth/v1/.well-known/jwks.json",
    "FRONTEND_ORIGIN": "https://site.test",
    "API_PUBLIC_URL": "https://api.test",
    "WEBHOOK_SECRET": "w" * 32,
    "MODAL_TOKEN_ID": "ak-1",
    "MODAL_TOKEN_SECRET": "as-1",
}
# Every variable wrong, each with a value to look for in what comes out.
BAD = {
    "RAILWAY_ENVIRONMENT_NAME": "production",
    "DATABASE_URL": "postgresql://leak-user:leak-pass@leak-word@leak-host:leak-port/leak-name",
    "S3_ENDPOINT_URL": "http://leak-endpoint",
    "S3_ACCESS_KEY": "leak-access key",
    "S3_SECRET_KEY": "leak-secret key",
    "S3_BUCKET": "leak-bucket name",
    "S3_PUBLIC_URL": "https://leak-public",
    "AUTH_ENABLED": "leak-auth",
    "SUPABASE_JWKS_URL": "https://leak-jwks",
    "FRONTEND_ORIGIN": "https://leak-origin/",
    "API_PUBLIC_URL": "http://leak-api",
    "WEBHOOK_SECRET": "leak-webhook",
    "MODAL_TOKEN_ID": "leak-token id",
    "MODAL_TOKEN_SECRET": "leak-token secret",
}
CHECKED = sorted(set(GOOD) - {"RAILWAY_ENVIRONMENT_NAME"})


@pytest.fixture
def environ(monkeypatch):
    """Sets the whole environment as far as the settings care. None leaves a variable out."""

    def _environ(values: dict[str, str | None]) -> None:
        for name in GOOD:
            monkeypatch.delenv(name, raising=False)
        for name, value in values.items():
            if value is not None:
                monkeypatch.setenv(name, value)

    return _environ


def _refused() -> list[str]:
    """The variables that the refusal names, sorted."""
    with pytest.raises(RuntimeError) as error:
        Settings()
    return sorted(line.split()[1] for line in str(error.value).splitlines() if line[0] == "-")


def test_a_dev_machine_is_not_deployed(settings):
    assert settings.deployed is False


def test_a_good_configuration_is_deployed(environ):
    environ(GOOD)
    assert Settings().deployed is True


@pytest.mark.parametrize(
    "sign",
    [
        {"RAILWAY_ENVIRONMENT_NAME": "production"},
        {"FRONTEND_ORIGIN": "https://site.test"},
        {"FRONTEND_ORIGIN": " HTTPS://Site.test"},
    ],
)
def test_either_sign_of_a_deploy_is_enough(environ, sign):
    environ({"DATABASE_URL": "postgresql://u@h/d", "S3_ENDPOINT_URL": "https://s3.test",
             "S3_ACCESS_KEY": "a", "S3_SECRET_KEY": "s", "S3_BUCKET": "b", **sign})
    assert "AUTH_ENABLED" in _refused()


def test_there_is_no_switch(environ, monkeypatch, settings):
    environ(GOOD)
    monkeypatch.setenv("DEPLOYED", "false")
    assert Settings().deployed is True
    with pytest.raises(AttributeError):
        settings.deployed = True


@pytest.mark.parametrize(
    ("name", "value"),
    [
        ("AUTH_ENABLED", "false"),
        ("AUTH_ENABLED", ""),
        ("AUTH_ENABLED", None),
        ("AUTH_ENABLED", "ture"),
        ("SUPABASE_JWKS_URL", None),
        ("SUPABASE_JWKS_URL", "http://abc.supabase.co/auth/v1/.well-known/jwks.json"),
        ("SUPABASE_JWKS_URL", "https://abc.supabase.co"),
        ("SUPABASE_JWKS_URL", "https://abc.supabase.co/auth/v1/.well-known/jwks.json/"),
        ("S3_PUBLIC_URL", "https://film.test"),
        ("S3_ENDPOINT_URL", "http://s3.test"),
        ("S3_ENDPOINT_URL", None),
        ("S3_ACCESS_KEY", ""),
        ("S3_SECRET_KEY", None),
        ("S3_BUCKET", None),
        ("API_PUBLIC_URL", None),
        ("API_PUBLIC_URL", "http://api.test"),
        ("API_PUBLIC_URL", "https://api.test "),
        ("FRONTEND_ORIGIN", None),
        ("FRONTEND_ORIGIN", "http://site.test"),
        ("FRONTEND_ORIGIN", "https://site.test/"),
        ("FRONTEND_ORIGIN", "https://site.test/videos"),
        ("FRONTEND_ORIGIN", "https://Site.test"),
        ("FRONTEND_ORIGIN", "https://a.test,https://b.test"),
        ("FRONTEND_ORIGIN", "https://site.test\n"),
        ("FRONTEND_ORIGIN", "*"),
        ("WEBHOOK_SECRET", None),
        ("WEBHOOK_SECRET", "w" * 31),
        ("MODAL_TOKEN_ID", None),
        ("MODAL_TOKEN_SECRET", ""),
        ("DATABASE_URL", None),
        ("DATABASE_URL", "https://abc.supabase.co"),
        ("DATABASE_URL", "postgresql://postgres:p@ss@pooler.test:5432/postgres"),
        ("DATABASE_URL", "postgresql://postgres:pass@pooler.test:6543/postgres"),
    ],
)
def test_each_mistake_is_refused_by_name(environ, name, value):
    environ({**GOOD, name: value})
    assert _refused() == [name]


@pytest.mark.parametrize("origin", ["https://site.test:8443", "https://xn--bcher-kva.test"])
def test_origins_as_browsers_write_them(environ, origin):
    environ({**GOOD, "FRONTEND_ORIGIN": origin})
    assert Settings().frontend_origin == origin


@pytest.mark.parametrize("values", [BAD, {"RAILWAY_ENVIRONMENT_NAME": "production"}])
def test_every_mistake_is_named_at_once(environ, values):
    environ(values)
    missing_is_fine = {"S3_PUBLIC_URL"} - set(values)
    assert _refused() == [name for name in CHECKED if name not in missing_is_fine]


def test_modal_tokens_in_a_dotenv_file_do_not_count(environ, tmp_path):
    """The Modal client reads the environment only, so with these alone no game gets analyzed."""
    environ({**GOOD, "MODAL_TOKEN_ID": None})
    file = tmp_path / ".env"
    file.write_text("MODAL_TOKEN_ID=ak-1\n")
    with pytest.raises(RuntimeError, match="MODAL_TOKEN_ID"):
        Settings(_env_file=file)


@pytest.mark.parametrize("command", [["-c", "import app.main"], ["-m", "alembic", "upgrade", "head"]])
def test_a_refused_start_leaks_nothing(command):
    """The API and Railway's pre-deploy command, with everything that would end up in the log."""
    env = {**os.environ, **BAD, "SENTRY_DSN": "https://public@sentry.test/1"}
    run = subprocess.run(
        [sys.executable, *command],
        cwd=BACKEND, env=env, capture_output=True, text=True, check=False,
    )
    output = run.stdout + run.stderr
    assert run.returncode != 0
    assert "Traceback" in output
    assert [name for name in CHECKED if f"- {name} " not in output] == []
    assert "leak" not in output


def test_a_deployed_api_has_no_documentation(client, tmp_path):
    """In a process of its own, because the app decides that when it is imported."""
    paths = ["/docs", "/docs/oauth2-redirect", "/redoc", "/openapi.json", "/health"]
    assert [client.get(path).status_code for path in paths] == [200] * 5  # on a dev machine
    code = f"""
import json
from fastapi.testclient import TestClient
from app.main import app
print(json.dumps([TestClient(app).get(path).status_code for path in {paths}]))
"""
    env = {**os.environ, **GOOD, "PYTHONPATH": str(BACKEND)}
    run = subprocess.run(
        [sys.executable, "-c", code], cwd=tmp_path, env=env, stdout=subprocess.PIPE, check=True
    )
    assert json.loads(run.stdout) == [404, 404, 404, 404, 200]


def test_pydantics_own_errors_leak_nothing(environ):
    """On a dev machine, where the rules above don't apply."""
    environ({"S3_SECRET_KEY": "leak-secret", "AUTH_ENABLED": "leak-auth"})
    with pytest.raises(ValidationError) as error:
        Settings()
    assert "database_url" in str(error.value)
    assert "auth_enabled" in str(error.value)
    assert "leak" not in str(error.value)


@pytest.mark.parametrize("scheme", ["postgres", "postgresql", "postgresql+psycopg"])
def test_database_url_gets_the_installed_driver(environ, scheme):
    address = "postgres.abc:postgres://@h:5432/postgres?sslmode=disable"
    for others in (GOOD, {**GOOD, "RAILWAY_ENVIRONMENT_NAME": None, "FRONTEND_ORIGIN": None}):
        environ({**others, "DATABASE_URL": f"{scheme}://{address}"})
        assert Settings().database_url == f"postgresql+psycopg://{address}"


def test_a_deployed_api_encrypts_the_way_to_the_database(environ):
    """And the password survives that, whatever is in it."""
    password = "p@ss/w%rd?&#: +"
    address = f"postgresql://postgres.abc:{quote(password, safe='')}@pooler.test:5432/postgres"
    environ({**GOOD, "DATABASE_URL": address})
    url = make_url(Settings().database_url)
    assert url.query == {"sslmode": "require"}
    assert (url.password, url.host, url.database) == (password, "pooler.test", "postgres")

    environ({**GOOD, "DATABASE_URL": f"{address}?sslmode=verify-full"})
    assert make_url(Settings().database_url).query == {"sslmode": "verify-full"}

    environ({**GOOD, "DATABASE_URL": address, "RAILWAY_ENVIRONMENT_NAME": None,
             "FRONTEND_ORIGIN": None})
    assert make_url(Settings().database_url).query == {}
