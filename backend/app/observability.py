"""Error reporting with Sentry. Does nothing unless SENTRY_DSN is set.

The app stores minors' game footage and their coaches' accounts, so events carry
as little as possible: no default PII (no IPs, cookies, query strings or user
fields), no request bodies, no local variables in stack frames. Emails and
presigned-URL credentials that still turn up in a message or breadcrumb are
replaced before the event leaves the process.

SENTRY_DSN is read from the process environment, not from .env, so local runs stay
off. The SDK itself reads SENTRY_ENVIRONMENT (default "production") and
SENTRY_RELEASE.
"""

import os
import re
from typing import Any

import sentry_sdk

_EMAIL = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
# A presigned S3 link is a credential until it expires: its query string holds the signature.
_AMZ_SECRET = re.compile(
    r"(X-Amz-(?:Signature|Credential|Security-Token)=)[^&\s\"']+", re.IGNORECASE
)


def _scrub(value: Any) -> Any:
    if isinstance(value, str):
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
    sentry_sdk.init(
        dsn=dsn,
        # data_collection replaces send_default_pii (deprecated in sentry-sdk 2.75). Any
        # field left out here defaults to collecting, so every category is listed.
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
        before_send=_before_send,
        before_send_transaction=_before_send,
    )
