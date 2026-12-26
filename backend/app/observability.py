"""Error reporting with Sentry. Does nothing unless SENTRY_DSN is set.

The app stores minors' game footage and their coaches' accounts, so events carry
as little as possible: no default PII (no IPs, cookies, query strings or user
fields), no request bodies, no local variables in stack frames. Emails,
presigned-URL credentials and database rows that still turn up in a message or
breadcrumb are replaced before the event leaves the process.

SENTRY_DSN is read from the process environment, not from .env, so local runs stay
off. The SDK itself reads SENTRY_ENVIRONMENT (default "production").
"""

import logging
import os
import re
from pathlib import Path
from typing import Any

import sentry_sdk
from sentry_sdk.integrations.logging import LoggingIntegration, ignore_logger_for_events
from sentry_sdk.integrations.starlette import StarletteIntegration

# Written by the deploy job just before it uploads the code (.github/workflows/ci.yml).
COMMIT_FILE = Path(__file__).with_name("COMMIT")

_EMAIL = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
# A presigned S3 link is a credential until it expires: its query string holds the signature.
_AMZ_SECRET = re.compile(
    r"(X-Amz-(?:Signature|Credential|Security-Token)=)[^&\s\"']+", re.IGNORECASE
)
# Postgres quotes the row it refused, and a file name can name a player.
_ROW = re.compile(r"DETAIL:.*?(?=\n\[SQL|\Z)", re.DOTALL)


def running_commit() -> str | None:
    """The deployed commit and the CI run that deployed it, or None on a dev machine."""
    return COMMIT_FILE.read_text().strip() if COMMIT_FILE.exists() else None


def _scrub(value: Any) -> Any:
    if isinstance(value, str):
        value = _ROW.sub("DETAIL: [Filtered]", value)
        return _AMZ_SECRET.sub(r"\1[Filtered]", _EMAIL.sub("[email]", value))
    if isinstance(value, dict):
        return {_scrub(k): _scrub(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_scrub(v) for v in value]
    return value


def _before_send(event: dict, hint: dict) -> dict:
    # max_request_body_size="never" already keeps bodies out; this covers any integration
    # that attaches one anyway.
    event.get("request", {}).pop("data", None)
    return _scrub(event)


def init_sentry() -> None:
    """Call once, before the FastAPI app is created."""
    dsn = os.environ.get("SENTRY_DSN")
    if not dsn:
        return
    # The last log lines go along with an event. Those about requests name the callers' addresses.
    ignore_logger_for_events("uvicorn.access")
    sentry_sdk.init(
        dsn=dsn,
        release=running_commit(),
        # Any field left out here defaults to collecting, so every category is listed.
        data_collection={
            "user_info": False,  # no IP address, no user fields
            "cookies": {"mode": "off"},
            "http_headers": {
                "request": {"mode": "allowlist", "terms": ["user-agent", "content-type"]}
            },
            "http_bodies": [],
            "url_query_params": {"mode": "off"},
            "database_query_data": False,
            "queues": False,
            "graphql": {"document": False, "variables": False},
            "gen_ai": {"inputs": False, "outputs": False},
            "stack_frame_variables": False,
        },
        max_request_body_size="never",
        # Errors only: with no traces_sample_rate, the SDK sends no performance data.
        before_send=_before_send,
        # A failed job is only ever logged, and the SDK doesn't report logged errors by itself.
        # Keep level=None: otherwise it also sends plain log lines, and those skip before_send,
        # so nothing would scrub them.
        integrations=[
            LoggingIntegration(level=None, event_level=logging.ERROR),
            # Crashes are reported anyway. This is about answers with a 5xx: while Supabase is away,
            # every request gets a 503, and auth.py logs the outage once.
            StarletteIntegration(failed_request_status_codes=set()),
        ],
    )
