"""The sign-in check, against a stand-in for Supabase that answers inside httpx.

Tokens are signed here by hand, because a JWT library refuses to make most of the bad ones. The
tests only use `current_user_id` as FastAPI does, and nothing else of app.auth.
"""

import asyncio
import base64
import hashlib
import hmac
import json
import logging
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor

import httpx
import pytest
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import ec, ed448, ed25519, padding, rsa
from cryptography.hazmat.primitives.asymmetric.utils import decode_dss_signature
from fastapi import Depends, FastAPI
from fastapi.testclient import TestClient

from app.auth import DEV_USER, current_user_id
from app.config import get_settings

COACH = str(uuid.uuid4())
LEFT_OUT = object()  # as the value of a claim or header
real_time = time.time  # `later` replaces time.time, but PyJWT doesn't look at that one


def _b64(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode()


NEW_KEY = {
    "ES256": lambda: ec.generate_private_key(ec.SECP256R1()),
    "ES384": lambda: ec.generate_private_key(ec.SECP384R1()),
    "RS256": lambda: rsa.generate_private_key(65537, 2048),
    "Ed25519": ed25519.Ed25519PrivateKey.generate,
    "Ed448": ed448.Ed448PrivateKey.generate,
}


class SigningKey:
    """One of Supabase's keys, or somebody else's."""

    def __init__(self, kind: str = "ES256"):
        self.kind, self.kid = kind, str(uuid.uuid4())
        self.alg = "EdDSA" if kind.startswith("Ed") else kind
        self.hash = hashes.SHA384() if kind == "ES384" else hashes.SHA256()
        self.private = NEW_KEY[kind]()

    def published(self) -> dict:
        """The entry in Supabase's list."""
        public = self.private.public_key()
        entry = {"kid": self.kid, "alg": self.alg, "use": "sig", "key_ops": ["verify"]}
        if self.alg == "EdDSA":
            return {**entry, "kty": "OKP", "crv": self.kind, "x": _b64(public.public_bytes_raw())}
        numbers = public.public_numbers()
        if self.alg == "RS256":
            return {**entry, "kty": "RSA", "n": _b64(numbers.n.to_bytes(256, "big")), "e": "AQAB"}
        size = public.key_size // 8
        x, y = (_b64(n.to_bytes(size, "big")) for n in (numbers.x, numbers.y))
        return {**entry, "kty": "EC", "crv": f"P-{public.key_size}", "x": x, "y": y}

    def public_bytes(self, encoding: serialization.Encoding) -> bytes:
        spki = serialization.PublicFormat.SubjectPublicKeyInfo
        return self.private.public_key().public_bytes(encoding, spki)

    def sign(self, data: bytes) -> bytes:
        if self.alg == "EdDSA":
            return self.private.sign(data)
        if self.alg == "RS256":
            return self.private.sign(data, padding.PKCS1v15(), self.hash)
        size = self.private.key_size // 8
        r, s = decode_dss_signature(self.private.sign(data, ec.ECDSA(self.hash)))
        return r.to_bytes(size, "big") + s.to_bytes(size, "big")


class Supabase:
    """A project with one key. `answer` replaces the key list: a response, or a function."""

    def __init__(self):
        self.auth_url = f"https://{uuid.uuid4().hex}.supabase.test/auth/v1"
        self.key = SigningKey()
        self.keys = [self.key.published()]
        self.answer = None
        self.asked: list[str] = []

    def handle(self, request: httpx.Request) -> httpx.Response:
        self.asked.append(str(request.url))
        if callable(self.answer):
            return self.answer()
        return self.answer or httpx.Response(200, json={"keys": self.keys})

    def token(self, key: SigningKey | None = None, sign=None, headers=None, **claims) -> str:
        """A good token for COACH, but for the changes asked for."""
        key = key or self.key
        now = int(real_time())
        header = {"alg": key.alg, "kid": key.kid, "typ": "JWT", **(headers or {})}
        payload = {
            "iss": self.auth_url,
            "aud": "authenticated",
            "sub": COACH,
            "iat": now,
            "exp": now + 3600,
            "role": "authenticated",
            "email": "coach@school.test",
            "is_anonymous": False,
            **claims,
        }
        parts = [
            _b64(json.dumps({k: v for k, v in part.items() if v is not LEFT_OUT}).encode())
            for part in (header, payload)
        ]
        return ".".join([*parts, _b64((sign or key.sign)(".".join(parts).encode()))])


@pytest.fixture
def supabase(monkeypatch):
    project = Supabase()

    async def handle_async(_, request):
        return await asyncio.to_thread(project.handle, request)

    monkeypatch.setattr(httpx.AsyncHTTPTransport, "handle_async_request", handle_async)
    monkeypatch.setattr(
        httpx.HTTPTransport, "handle_request", lambda _, request: project.handle(request)
    )
    return project


@pytest.fixture
def later(monkeypatch):
    """The clock stands still, and later(60) moves it forward a minute. Tokens keep to the real
    time."""
    skipped = 0.0
    for name in ("monotonic", "time"):
        now = getattr(time, name)()
        monkeypatch.setattr(time, name, lambda now=now: now + skipped)

    def skip(seconds):
        nonlocal skipped
        skipped += seconds

    return skip


@pytest.fixture
def ask(supabase):
    """ask(token) -> the status and what the endpoint returned: the user id, if all is well."""
    app = FastAPI()

    async def arrives():
        _ask.arrived += 1

    @app.get("/me", dependencies=[Depends(arrives)])
    def me(user_id: str = Depends(current_user_id)) -> str:
        return user_id

    @app.get("/health")
    def health() -> str:
        return "ok"

    settings = get_settings().model_copy(
        update={
            "auth_enabled": True,
            "supabase_jwks_url": f"{supabase.auth_url}/.well-known/jwks.json",
        }
    )
    app.dependency_overrides[get_settings] = lambda: settings

    def _ask(token=None, **headers):
        if token is not None:
            headers["Authorization"] = f"Bearer {token}"
        response = client.get("/me", headers=headers)
        return response.status_code, response.json()

    # `with`: all requests share one event loop and its 40 threads, as on the server.
    with TestClient(app) as client:
        _ask.settings, _ask.client, _ask.arrived = settings, client, 0
        yield _ask


REFUSED = (401, {"detail": "Invalid token"})
UNAVAILABLE = (503, {"detail": "Can't check the sign-in right now"})


@pytest.mark.parametrize("kind", ["ES256", "RS256", "Ed25519"])
def test_a_good_token_gives_the_user_id(ask, supabase, kind):
    key = SigningKey(kind)
    supabase.keys.append(key.published())
    assert ask(supabase.token(key)) == (200, COACH)
    assert ask(supabase.token(key)) == (200, COACH)
    assert supabase.asked == [f"{supabase.auth_url}/.well-known/jwks.json"]


def test_with_sign_in_off_everybody_is_the_local_user(ask, supabase):
    ask.settings.auth_enabled = False
    assert ask() == (200, DEV_USER)
    assert supabase.asked == []


@pytest.mark.parametrize("header", [None, "", "Bearer", "Basic Y29hY2g6c2VjcmV0", "{token}"])
def test_no_bearer_token(ask, supabase, header):
    sent = {} if header is None else {"Authorization": header.format(token=supabase.token())}
    status, _ = ask(**sent)
    assert status == 401


@pytest.mark.parametrize(
    "claims",
    [
        {"exp": LEFT_OUT},
        {"exp": None},
        {"exp": float("inf")},
        {"exp": 1_700_000_000},
        {"nbf": 9_999_999_999},
        {"iss": LEFT_OUT},
        {"iss": "https://somebody-else.supabase.test/auth/v1"},
        {"aud": LEFT_OUT},
        {"aud": "anon"},
        {"sub": LEFT_OUT},
        {"sub": ""},
        {"sub": 5},
        {"sub": COACH + "\0"},
        {"sub": "\ud800"},
        {"is_anonymous": True},
    ],
    ids=str,
)
def test_a_signed_token_with_a_bad_claim(ask, supabase, claims):
    assert ask(supabase.token(**claims)) == REFUSED
    assert ask(supabase.token()) == (200, COACH)  # so it was the claim


def test_the_audience_is_the_one_in_the_settings(ask, supabase):
    ask.settings.supabase_jwt_aud = "coaches"
    assert ask(supabase.token()) == REFUSED
    assert ask(supabase.token(aud=["coaches", "others"])) == (200, COACH)


def test_clocks_that_differ_by_seconds(ask, supabase):
    now = int(time.time())
    assert ask(supabase.token(iat=now + 10, nbf=now + 10)) == (200, COACH)
    assert ask(supabase.token(exp=now - 10)) == (200, COACH)
    assert ask(supabase.token(exp=now - 90)) == REFUSED


def _hs256(secret: bytes):
    return lambda data: hmac.new(secret, data, hashlib.sha256).digest()


def test_forged_tokens(ask, supabase):
    """All of these name Supabase's real key, which is public, but weren't signed with it."""
    real, mine = supabase.key, SigningKey()
    pem = real.public_bytes(serialization.Encoding.PEM)
    der = real.public_bytes(serialization.Encoding.DER)
    jwk = json.dumps(real.published()).encode()
    head, _, signature = supabase.token().split(".")
    other_claims = supabase.token(sub="somebody else").split(".")[1]
    as_real = {"kid": real.kid}
    forged = {
        "another key": supabase.token(mine, headers=as_real),
        "changed claims": f"{head}.{other_claims}.{signature}",
        "no signature": supabase.token(sign=lambda _: b""),
        "alg none": supabase.token(sign=lambda _: b"", headers={"alg": "none"}),
        "alg None": supabase.token(sign=lambda _: b"", headers={"alg": "None"}),
        "no alg": supabase.token(headers={"alg": LEFT_OUT}),
        "alg is a list": supabase.token(headers={"alg": ["ES256"]}),
        "HS256, PEM": supabase.token(sign=_hs256(pem), headers={"alg": "HS256"}),
        "HS256, DER": supabase.token(sign=_hs256(der), headers={"alg": "HS256"}),
        "HS256, JWK": supabase.token(sign=_hs256(jwk), headers={"alg": "HS256"}),
        "HS256, says ES256": supabase.token(sign=_hs256(pem)),
        "its own key": supabase.token(mine, headers={**as_real, "jwk": mine.published()}),
        "its own key list": supabase.token(
            mine, headers={**as_real, "jku": "https://attacker.test/jwks.json"}
        ),
    }
    assert ask(supabase.token()) == (200, COACH)
    assert {name: ask(token) for name, token in forged.items()} == dict.fromkeys(forged, REFUSED)
    assert len(supabase.asked) == 1  # and that was Supabase, not the attacker


def test_the_algorithm_has_to_be_the_one_of_the_key(ask, supabase):
    keys = [supabase.key, SigningKey("RS256"), SigningKey("Ed25519")]
    supabase.keys = [key.published() for key in keys]
    for named in keys:
        for other in keys:
            expected = (200, COACH) if named is other else REFUSED
            # Really signed with the other key, and only said to be.
            assert ask(supabase.token(other, headers={"kid": named.kid})) == expected
            assert ask(supabase.token(named, headers={"alg": other.alg})) == expected


def test_text_that_is_no_token(ask, supabase):
    deep = _b64(b'{"alg":' + b"[" * 20_000 + b"]" * 20_000 + b"}")
    for text in ("", ".", "..", "a.b.c", "null", "x" * 5000, f"{deep}.{deep}.AAAA"):
        assert ask(text) == REFUSED
    for headers in ({"kid": LEFT_OUT}, {"kid": None}, {"kid": ["a"]}, {"crit": ["x"], "x": 1}):
        assert ask(supabase.token(headers=headers)) == REFUSED
    assert supabase.asked == []  # no reason to ask Supabase


def test_keys_we_cannot_use_do_not_spoil_the_others(ask, supabase):
    encryption, es384, ed448 = SigningKey(), SigningKey("ES384"), SigningKey("Ed448")
    shared = {"kid": "shared", "alg": "HS256", "kty": "oct", "k": _b64(b"secret" * 8)}
    good = supabase.key.published()
    supabase.keys = [
        *(None, "text", {}, {"kid": "a"}, {**good, "alg": {}}, {**good, "x": "AAAA"}, shared),
        *(es384.published(), ed448.published(), {**encryption.published(), "use": "enc"}),
        good,
        {**good, "kid": ["b"]},
    ]
    assert ask(supabase.token()) == (200, COACH)
    for key in (encryption, es384, ed448):
        assert ask(supabase.token(key)) == REFUSED
    signed = {"sign": _hs256(b"secret" * 8), "headers": {"alg": "HS256", "kid": "shared"}}
    assert ask(supabase.token(**signed)) == REFUSED


def test_a_new_key_works_at_once_and_a_revoked_one_stops_within_10_minutes(ask, supabase, later):
    old, new = supabase.key, SigningKey()
    assert ask(supabase.token(old)) == (200, COACH)
    later(60)
    supabase.keys.append(new.published())
    assert ask(supabase.token(new)) == (200, COACH)
    assert ask(supabase.token(old)) == (200, COACH)
    assert len(supabase.asked) == 2

    supabase.keys = [new.published()]
    later(601)
    assert ask(supabase.token(old)) == REFUSED
    assert ask(supabase.token(new)) == (200, COACH)
    assert len(supabase.asked) == 3


def test_made_up_key_ids_cause_one_fetch_in_30_seconds(ask, supabase, later):
    assert ask(supabase.token()) == (200, COACH)
    for _ in range(10):  # 50 seconds
        for _ in range(3):
            assert ask(supabase.token(headers={"kid": str(uuid.uuid4())})) == REFUSED
        later(5)
    assert len(supabase.asked) == 2


def _raise(error):
    raise error


OUTAGES = {
    "no connection": lambda: _raise(httpx.ConnectError("refused")),
    "no answer": lambda: _raise(httpx.ReadTimeout("timed out")),
    "error": httpx.Response(500, json={"message": "sorry"}),
    "error with keys": httpx.Response(503, json={"keys": [SigningKey().published()]}),
    "web page": httpx.Response(200, html="<h1>Be right back</h1>"),
    "moved": httpx.Response(302, headers={"Location": "https://elsewhere.test/jwks.json"}),
    "null": httpx.Response(200, json=None),
    "list": httpx.Response(200, json=[]),
    "no list": httpx.Response(200, json={}),
    "no keys": httpx.Response(200, json={"keys": []}),
    "no key we can use": httpx.Response(200, json={"keys": [SigningKey("ES384").published()]}),
}


@pytest.fixture(params=OUTAGES)
def outage(request):
    return OUTAGES[request.param]


def test_an_outage_does_not_sign_anybody_out(ask, supabase, later, outage):
    assert ask(supabase.token()) == (200, COACH)
    supabase.answer = outage
    for _ in range(3):
        later(3600)
        assert ask(supabase.token()) == (200, COACH)
        assert ask(supabase.token()) == (200, COACH)
    assert len(supabase.asked) == 1 + 3

    # Supabase may have made this key since. We can't know, so it isn't the token's fault.
    new = SigningKey()
    assert ask(supabase.token(new)) == UNAVAILABLE
    supabase.answer = None
    supabase.keys.append(new.published())
    later(31)
    assert ask(supabase.token(new)) == (200, COACH)


def test_an_outage_before_the_first_key(ask, supabase, later, outage, caplog):
    supabase.answer = outage
    for _ in range(4):
        assert ask(supabase.token()) == UNAVAILABLE
        assert ask(supabase.token(headers={"alg": "none"})) == REFUSED  # bad in any case
    assert len(supabase.asked) == 1
    later(31)
    assert ask(supabase.token()) == UNAVAILABLE
    assert len(supabase.asked) == 2
    # Sentry gets each logged error, and would soon be full of one long outage.
    assert len([r for r in caplog.records if r.levelno >= logging.ERROR]) == 1

    supabase.answer = None
    later(31)
    assert ask(supabase.token()) == (200, COACH)


@pytest.mark.parametrize("status", [200, 401, 404, 502, 503])
def test_the_words_of_an_error_are_no_password(ask, supabase, status):
    """They once were: the error was kept as if it were the keys, and its texts taken for secrets
    that sign tokens. Everybody can guess these."""
    supabase.answer = httpx.Response(status, json={"message": "name resolution failed"})
    for word in ("message", "name resolution failed", ""):
        for alg in ("HS256", "ES256"):
            token = supabase.token(sign=_hs256(word.encode()), headers={"alg": alg})
            assert ask(token) == (REFUSED if alg == "HS256" else UNAVAILABLE)
    assert len(supabase.asked) == 1


def test_the_log_names_the_legacy_secret(ask, supabase, caplog):
    """A project that still signs with the shared secret, as Supabase used to, publishes no keys.
    It's a likely mistake on the first day, and to coaches it looks like any other failure."""
    supabase.keys = []
    assert ask(supabase.token(sign=_hs256(b"secret"), headers={"alg": "HS256"})) == REFUSED
    assert ask(supabase.token()) == UNAVAILABLE
    messages = [(r.levelname, r.getMessage()) for r in caplog.records if r.name == "app.auth"]
    assert [level for level, _ in messages] == ["WARNING", "ERROR"]
    assert all("legacy JWT secret" in message for _, message in messages)


def test_the_reason_is_only_logged_and_without_the_token(ask, supabase, caplog):
    bad = [
        supabase.token(exp=1_700_000_000),
        supabase.token(SigningKey()),
        supabase.token(headers={"crit": ["a\nforged line" + "x" * 5000]}),
        supabase.token(headers={"kid": "a\nforged line" + "x" * 5000}),
    ]
    assert [ask(token) for token in bad] == [REFUSED] * 4
    lines = [r for r in caplog.records if r.name == "app.auth"]
    assert [r.levelno for r in lines] == [logging.WARNING] * 4
    assert "expired" in lines[0].getMessage()
    assert "unknown key" in lines[1].getMessage()
    for line in lines:
        assert "\n" not in line.getMessage() and len(line.getMessage()) < 300
    for token in bad:
        assert not [part for part in token.split(".") if part in caplog.text]
    assert "coach@school.test" not in caplog.text


@pytest.fixture
def together():
    with ThreadPoolExecutor(80) as pool:

        def run(function, arguments):
            return [pool.submit(function, argument) for argument in arguments]

        yield run


class SlowAnswer:
    """Supabase takes the request and is silent until `end`."""

    def __init__(self):
        self.reached, self.end = threading.Event(), threading.Event()

    def __call__(self):
        self.reached.set()
        self.end.wait(60)
        raise httpx.ReadTimeout("timed out")


@pytest.fixture
def slow():
    answer = SlowAnswer()
    yield answer
    answer.end.set()  # or a failed test would wait for its own threads


def _until(condition):
    end = real_time() + 30
    while not condition():
        assert real_time() < end
        time.sleep(0.01)


def test_a_known_key_does_not_wait_for_a_slow_supabase(ask, supabase, later, together, slow):
    assert ask(supabase.token()) == (200, COACH)
    later(3600)
    supabase.answer = slow
    [first] = together(ask, [supabase.token()])
    assert slow.reached.wait(30)
    strangers = together(ask, [supabase.token(SigningKey()) for _ in range(70)])
    _until(lambda: ask.arrived == 72)
    others = together(ask, [supabase.token()] * 5)
    assert [o.result(30) for o in others] == [(200, COACH)] * 5
    assert not first.done() and not any(s.done() for s in strangers)

    slow.end.set()
    assert first.result(30) == (200, COACH)
    assert [s.result(30) for s in strangers] == [UNAVAILABLE] * 70
    assert len(supabase.asked) == 2


def test_waiting_for_the_first_keys(ask, supabase, later, together, slow):
    """Requests that wait must leave threads for the others: the host asks for /health, and
    restarts an API that doesn't answer. And they must not wait long, however slowly the answer
    trickles in. (httpx's own timeout is for each read.)"""
    supabase.answer = slow
    waiting = together(ask, [supabase.token()] * 70)
    _until(lambda: ask.arrived == 70 and slow.reached.is_set())
    [health] = together(ask.client.get, ["/health"])
    assert health.result(30).status_code == 200
    assert not any(w.done() for w in waiting)

    later(11)
    ask("wakes up the server, which doesn't know that its clock has moved")
    assert [w.result(30) for w in waiting] == [UNAVAILABLE] * 70
    assert not slow.end.is_set()
    assert len(supabase.asked) == 1


@pytest.mark.parametrize("known", [False, True], ids=["first requests", "new key"])
def test_requests_that_arrive_together_cause_one_fetch(ask, supabase, later, together, known):
    if known:
        assert ask(supabase.token()) == (200, COACH)
        later(60)
    new = SigningKey()
    supabase.keys.append(new.published())
    supabase.asked.clear()

    def answer():
        time.sleep(0.3)  # so that the others arrive in the meantime
        return httpx.Response(200, json={"keys": supabase.keys})

    supabase.answer = answer
    answers = [r.result(30) for r in together(ask, [supabase.token(new)] * 60)]
    assert answers == [(200, COACH)] * 60
    assert len(supabase.asked) == 1
