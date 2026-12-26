"""Who is signed in: checks the access token that the browser got from Supabase Auth.

Supabase signs every token with a private key and publishes the matching public keys at
SUPABASE_JWKS_URL. A token names its key by an id, "kid". With those public keys the API checks
a token by itself, without asking Supabase about every request.
"""

import asyncio
import logging
import time
import uuid
from functools import lru_cache

import httpx
import jwt
from fastapi import Depends, Header, HTTPException

from app.config import Settings, get_settings

logger = logging.getLogger(__name__)

DEV_USER = "dev-local-user"

# A token says itself how it is signed, so it must not have a choice: "none" needs no signature,
# and for HS256 the public key, which everybody can read, would count as the password.
ALGORITHMS = ["ES256", "RS256", "EdDSA"]
CURVES = ["P-256", None, "Ed25519"]  # of the keys for these; RSA has none

# All in seconds.
LEEWAY = 30  # how far Supabase's clock and ours may be apart
# A key that was revoked at Supabase works until then, and up to 10 minutes longer: Supabase's own
# servers remember the list for that long, too.
REFRESH_AFTER = 10 * 60
PAUSE = 30  # at least this long between two fetches
TIMEOUT = 5  # for a whole fetch


class KeysUnavailable(Exception):
    """Supabase doesn't give us its keys, so we can't tell whether a token is good."""


class SigningKeys:
    """Supabase's public keys, shared by all requests.

    The list is fetched again when it is 10 minutes old, and at once when a token names a key
    that isn't in it: Supabase may have a new one. But anybody can make up a key id, so there
    are 30 seconds between two fetches. If a fetch fails, the keys we have go on working.
    """

    def __init__(self, url: str) -> None:
        self._url = url
        self._keys: dict[str, jwt.PyJWK] = {}  # by id
        self._failing = False  # whether the last fetch failed
        self._refresh_at = 0.0
        self._pause_until = 0.0
        self._fetch: asyncio.Task[None] | None = None

    async def find(self, kid: str) -> jwt.PyJWK:
        """Raises InvalidTokenError if Supabase has no such key, KeysUnavailable if we can't tell."""
        if time.monotonic() >= (self._refresh_at if kid in self._keys else self._pause_until):
            start = self._fetch is None or self._fetch.done()
            if start:
                self._fetch = asyncio.create_task(self._refresh())
            # Without the key we have to wait. With it we needn't, but the one request that starts
            # the fetch does: after a quiet night, the key may have been revoked hours ago.
            if start or kid not in self._keys:
                await asyncio.wait([self._fetch])

        if key := self._keys.get(kid):
            return key
        if self._failing:
            raise KeysUnavailable
        raise jwt.InvalidTokenError(f"unknown key id {kid}")

    async def _refresh(self) -> None:
        try:
            self._keys = await _published_keys(self._url)
            self._failing = False
        except Exception as exc:  # noqa: BLE001 - whatever went wrong, the keys we have still work.
            # Sentry gets what is logged as an error: once per outage, if nobody can use the app.
            log = logger.warning if self._keys or self._failing else logger.error
            log("Couldn't get Supabase's signing keys: %r", exc)
            self._failing = True
        self._pause_until = time.monotonic() + PAUSE
        self._refresh_at = time.monotonic() + (PAUSE if self._failing else REFRESH_AFTER)


async def _published_keys(url: str) -> dict[str, jwt.PyJWK]:
    """The keys Supabase lists right now, without the ones we can't use."""
    # httpx's own limit is for each read, so an answer that trickles in could take for ever.
    async with asyncio.timeout(TIMEOUT), httpx.AsyncClient(follow_redirects=False) as client:
        response = await client.get(url)
    answer = response.raise_for_status().json()
    if answer["keys"] == []:
        raise ValueError(
            "the list is empty: the project still signs with the legacy JWT secret. "
            "Supabase's dashboard can migrate it, on the page JWT signing keys"
        )
    keys = {}
    for entry in answer["keys"]:
        try:
            key = jwt.PyJWK(entry)
            usable = key.algorithm_name in ALGORITHMS and entry.get("crv") in CURVES
            if usable and key.public_key_use in ("sig", None):
                keys[key.key_id] = key
        except Exception as exc:  # noqa: BLE001 - one bad entry must not cost us the good ones.
            logger.warning("Skipped a signing key we can't read: %r", exc)
    if not keys:
        raise ValueError("no ES256, RS256 or Ed25519 key in the list")
    return keys


@lru_cache
def _signing_keys(url: str) -> SigningKeys:
    return SigningKeys(url)


async def _user_id(token: str, settings: Settings) -> str:
    """The Supabase id of the token's user. Raises if there is anything wrong with the token."""
    header = jwt.get_unverified_header(token)
    # Before the key is looked up: these can't be Supabase's, so they are no reason to fetch.
    if header.get("alg") not in ALGORITHMS:
        raise jwt.InvalidTokenError(
            "not signed with ES256, RS256 or EdDSA (does the project still use the legacy JWT "
            "secret?)"
        )
    if "kid" not in header:
        raise jwt.InvalidTokenError("no key id")

    claims = jwt.decode(
        token,
        await _signing_keys(settings.supabase_jwks_url).find(header["kid"]),
        algorithms=ALGORITHMS,
        issuer=settings.supabase_jwks_url.removesuffix("/.well-known/jwks.json"),
        audience=settings.supabase_jwt_aud,
        leeway=LEEWAY,
        # Without this, a token that has no "exp" would be good for ever.
        options={"require": ["exp", "iss", "aud", "sub"]},
    )
    if claims.get("is_anonymous"):
        raise jwt.InvalidTokenError("an anonymous user")
    try:
        uuid.UUID(claims["sub"])  # as all of Supabase's are; Postgres chokes on some other texts
    except ValueError:
        raise jwt.InvalidTokenError("the user id isn't a UUID") from None
    return claims["sub"]


# Async, so that requests can wait for the keys without taking up FastAPI's 40 threads.
async def current_user_id(
    authorization: str | None = Header(default=None),
    settings: Settings = Depends(get_settings),
) -> str:
    """401: the token is no good, and the website asks the coach to sign in again.
    503: we can't tell, which is our problem, so the coach stays signed in.
    """
    if not settings.auth_enabled:
        return DEV_USER

    scheme, _, token = (authorization or "").partition(" ")
    if scheme.lower() != "bearer":
        raise HTTPException(status_code=401, detail="Missing bearer token")
    try:
        return await _user_id(token, settings)
    except KeysUnavailable as exc:
        raise HTTPException(status_code=503, detail="Can't check the sign-in right now") from exc
    except jwt.PyJWTError as exc:
        # The reason is for our log only. It isn't logged as an error, or anybody could flood
        # Sentry. %r and the limit are there because it can quote the token.
        logger.warning("Refused a token: %.200r", exc)
        raise HTTPException(status_code=401, detail="Invalid token") from exc
