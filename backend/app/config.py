import hashlib
import hmac
import os
import re
from functools import lru_cache
from typing import Any, Self

from pydantic import field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict
from sqlalchemy.engine import make_url

# What a deployed API insists on: the pattern a variable has to match as a whole, and what to say
# if it doesn't. The saying ends up in a log, so it never quotes the value.
_WHEN_DEPLOYED = {
    "AUTH_ENABLED": (r"(?i)true", "must be true, or everyone shares one account"),
    "SUPABASE_JWKS_URL": (
        r"https://[^/\s]+/auth/v1/\.well-known/jwks\.json",
        "must be https://<project>.supabase.co/auth/v1/.well-known/jwks.json",
    ),
    # With a second @, part of the password would pass for the host and be quoted in errors.
    # Supabase's other pooler, on port 6543, loses the statements that psycopg prepares.
    "DATABASE_URL": (
        r"postgres(ql(\+psycopg)?)?://[^@\s]+@[^@/:\s]+(:(?!6543\b)\d+)?(/[^@\s]*)?",
        (
            "must be postgresql://user:password@host:5432/name, for Supabase its session pooler "
            "(not port 6543), with special characters in the password percent-encoded (@ is %40)"
        ),
    ),
    "S3_ENDPOINT_URL": (r"https://\S+", "must be an https:// address"),
    "S3_ACCESS_KEY": (r"\S+", "must be set"),
    "S3_SECRET_KEY": (r"\S+", "must be set"),
    "S3_BUCKET": (r"\S+", "must be set"),
    "S3_PUBLIC_URL": (r"", "must be blank, or film is public"),
    "API_PUBLIC_URL": (r"https://\S+", "must be an https:// address"),
    "FRONTEND_ORIGIN": (
        r"https://[a-z0-9.-]+(:\d+)?",
        (
            "must be https:// and the website's host in lower case, with no path and no slash "
            "after it, or browsers may not use the API"
        ),
    ),
    "WEBHOOK_SECRET": (r".{32,}", "must have at least 32 characters"),
    "MODAL_TOKEN_ID": (r"\S+", "must be set"),
    "MODAL_TOKEN_SECRET": (r"\S+", "must be set"),
}


def _is_deployed(frontend_origin: str) -> bool:
    on_railway = "RAILWAY_ENVIRONMENT_NAME" in os.environ
    return on_railway or frontend_origin.strip().lower().startswith("https://")


class Settings(BaseSettings):
    # By default pydantic's errors quote their input, which here means passwords.
    model_config = SettingsConfigDict(env_file=".env", extra="ignore", hide_input_in_errors=True)

    # postgres:// and postgresql://, as in Supabase's dashboard, work too.
    database_url: str

    s3_endpoint_url: str
    s3_region: str = "us-east-1"
    s3_access_key: str
    s3_secret_key: str
    s3_bucket: str
    s3_public_url: str = ""

    # S3 multipart: every part but the last must be >= 5 MiB, and at most 10,000 parts.
    upload_part_size: int = 16 * 1024 * 1024
    max_upload_bytes: int = 8 * 1024**3

    auth_enabled: bool = False
    supabase_jwks_url: str = ""
    supabase_jwt_aud: str = "authenticated"

    frontend_origin: str = "http://localhost:3000"

    # The GPU job (tracking/remote/job.py). The Modal client finds its own credentials: the
    # MODAL_TOKEN_ID and MODAL_TOKEN_SECRET variables, or ~/.modal.toml on a dev machine.
    modal_app: str = "nextup-player-inference"
    modal_function: str = "process_video"
    modal_environment: str = "main"
    # How the job reports back: this API's public address, and the secret that signs the call
    # (NEXTUP_WEBHOOK_SECRET in the Modal secret "nextup-webhook"). With either one blank, as
    # on a laptop Modal can't reach, a job is finished when its status is next polled.
    api_public_url: str = ""
    webhook_secret: str = ""

    @property
    def deployed(self) -> bool:
        """Whether real film is at stake. It follows from where the API runs, on purpose: a
        switch of its own could be forgotten."""
        return _is_deployed(self.frontend_origin)

    @model_validator(mode="before")
    @classmethod
    def _refuse_an_unsafe_deploy(cls, given: dict[str, Any]) -> dict[str, Any]:
        """Name every problem at once. That is why this looks at the values as they were given:
        pydantic checks the fields first, and would stop at the ones that are missing."""
        if not _is_deployed(given.get("frontend_origin", "")):
            return given
        values = {name.upper(): str(value) for name, value in given.items()}
        # The Modal client reads these two itself, and doesn't know about .env.
        for name in ("MODAL_TOKEN_ID", "MODAL_TOKEN_SECRET"):
            values[name] = os.environ.get(name, "")
        problems = [
            f"- {name} {saying}"
            for name, (pattern, saying) in _WHEN_DEPLOYED.items()
            if not re.fullmatch(pattern, values.get(name, ""))
        ]
        if problems:
            # Not a ValueError: pydantic would wrap the text in some of its own.
            raise RuntimeError(
                "The API refuses to run with these settings. It counts as deployed, because "
                "Railway runs it or FRONTEND_ORIGIN is https://, and then:\n" + "\n".join(problems)
            )
        return given

    @field_validator("database_url")
    @classmethod
    def _name_the_driver(cls, url: str) -> str:
        """Without a name, SQLAlchemy would look for psycopg2."""
        return re.sub(r"^postgres(ql)?://", "postgresql+psycopg://", url)

    @model_validator(mode="after")
    def _encrypt_the_way_to_the_database(self) -> Self:
        """Left to itself, the Postgres client does without encryption if the server offers none.
        An address that names an sslmode keeps it."""
        if self.deployed and "sslmode" not in (url := make_url(self.database_url)).query:
            url = url.update_query_dict({"sslmode": "require"})
            self.database_url = url.render_as_string(hide_password=False)
        return self

    @property
    def webhook_key(self) -> str:
        """For the address that the job reports to. Proves less than a signature, but before the
        body is read (routers/webhooks.py)."""
        return hmac.new(self.webhook_secret.encode(), b"address", hashlib.sha256).hexdigest()


@lru_cache
def get_settings() -> Settings:
    return Settings()
