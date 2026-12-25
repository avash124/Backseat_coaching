from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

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


@lru_cache
def get_settings() -> Settings:
    return Settings()
