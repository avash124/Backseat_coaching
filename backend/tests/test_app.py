"""What every answer of the API has in common, and what happens when many are wanted at once."""

import asyncio
import json
import time

import httpx
import pytest
from fastapi import HTTPException
from fastapi.testclient import TestClient

from app import observability, storage
from app.auth import current_user_id
from app.db import engine, get_db
from app.main import MAX_BODY_BYTES, app

SITE = "http://localhost:3000"
HEADERS = {
    "cache-control": "no-store",
    "x-content-type-options": "nosniff",
    "x-robots-tag": "noindex, nofollow",
}
ASK = {"Access-Control-Request-Method": "POST", "Access-Control-Request-Headers": "authorization"}


@pytest.fixture
def browser(client):
    """Like a browser, it sees an answer where the test client would raise the server's error."""
    return TestClient(app, raise_server_exceptions=False, headers={"x-test-user": "alice"})


@pytest.fixture
def crash(monkeypatch):
    def _crash(*args):
        raise RuntimeError("boom")

    monkeypatch.setattr(storage, "create_multipart_upload", _crash)


UPLOAD = {"filename": "game.mp4", "size_bytes": 1}


@pytest.mark.parametrize(
    ("method", "path", "options", "status"),
    [
        ("GET", "/health", {}, 200),
        ("GET", "/videos", {}, 200),
        ("GET", "/docs", {}, 200),
        ("GET", "/videos/", {"follow_redirects": False}, 404),  # not a redirect to http://
        ("POST", "/webhooks/modal", {}, 401),
        ("GET", "/nowhere", {}, 404),
        ("POST", "/health", {}, 405),
        ("POST", "/uploads", {"json": {}}, 422),
        ("POST", "/uploads", {"json": UPLOAD}, 500),
        ("OPTIONS", "/uploads", {"headers": {"Origin": SITE, **ASK}}, 200),
        ("OPTIONS", "/uploads", {"headers": {"Origin": "https://evil.test", **ASK}}, 400),
    ],
)
def test_every_answer_is_private(browser, crash, method, path, options, status):
    answer = browser.request(method, path, **options)
    assert answer.status_code == status
    assert {name: answer.headers.get(name) for name in HEADERS} == HEADERS


@pytest.mark.parametrize("path", ["/health", "/uploads"])
def test_only_the_website_may_read_an_answer(browser, crash, path):
    """Even when it is an error: without this a browser reports a crash as a network failure."""
    method, body = ("GET", None) if path == "/health" else ("POST", UPLOAD)
    for origin, allowed in ((SITE, SITE), ("https://evil.test", None), (f"{SITE}.evil.test", None)):
        answer = browser.request(method, path, json=body, headers={"Origin": origin})
        assert answer.status_code == (200 if path == "/health" else 500)
        assert answer.headers.get("access-control-allow-origin") == allowed


@pytest.mark.parametrize("in_pieces", [False, True])
@pytest.mark.parametrize(
    ("path", "size", "status"),
    [
        ("/uploads", MAX_BODY_BYTES, 200),
        ("/uploads", MAX_BODY_BYTES + 1, 413),
        ("/uploads", 10 * MAX_BODY_BYTES, 413),
        ("/webhooks/modal", 10 * MAX_BODY_BYTES, 401),
    ],
)
def test_a_large_body_is_not_read(client, path, size, status, in_pieces):
    """In pieces there is no Content-Length: a sender can leave it out, and so can a proxy."""
    body = json.dumps(UPLOAD).encode().ljust(size)  # still valid JSON
    read = 0

    async def pieces():
        nonlocal read
        for start in range(0, size, 1000):
            piece = body[start : start + 1000]
            read += len(piece)
            yield piece

    async def post() -> httpx.Response:
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app), base_url="http://api.test"
        ) as browser:
            return await browser.post(
                path,
                content=pieces() if in_pieces else body,
                headers={"x-test-user": "alice", "content-type": "application/json", "origin": SITE},
            )

    answer = asyncio.run(post())
    assert ("content-length" in answer.request.headers) is not in_pieces
    assert answer.status_code == status
    if status == 413:
        assert answer.json() == {"detail": "Body is too large"}
        assert read <= MAX_BODY_BYTES + 1000
    if status == 401:
        assert read <= 1000
    assert answer.headers["access-control-allow-origin"] == SITE
    assert {name: answer.headers.get(name) for name in HEADERS} == HEADERS


def test_health_shows_the_deployed_commit(client, monkeypatch, tmp_path):
    monkeypatch.setattr(observability, "COMMIT_FILE", tmp_path / "COMMIT")
    assert client.get("/health").json() == {"status": "ok", "commit": None}
    observability.COMMIT_FILE.write_text(f"{'c0' * 20}\n")
    assert client.get("/health").json() == {"status": "ok", "commit": "c0" * 20}


def test_the_sign_in_comes_before_the_database(client):
    """Otherwise requests that wait for Supabase's keys would use up the turns of everybody else."""

    def refuse():
        raise HTTPException(401)

    asked = []
    app.dependency_overrides[current_user_id] = refuse
    app.dependency_overrides[get_db] = lambda: asked.append(True)
    paths = app.openapi()["paths"].items()
    routes = [(method, path) for path, methods in paths for method in methods]
    private = [(m, p) for m, p in routes if p not in ("/health", "/webhooks/modal")]
    assert len(private) >= 10
    for method, path in private:
        assert client.request(method, path, json={}).status_code == 401, (method, path)
        assert not asked, (method, path)


def test_a_deploy_fits_into_the_databases_connections():
    """Supabase's pooler takes 15: from the old version, the new one and the migration."""
    assert 2 * (engine.pool.size() + engine.pool._max_overflow) + 1 <= 15


def test_more_requests_than_threads_and_connections(client, monkeypatch):
    """All get their answer. Without app.db's _turn, the requests that wait for a connection take
    every thread, and those that have one can't finish: a standstill of 30 s, and then errors."""
    video = client.post("/uploads", json=UPLOAD).json()["video_id"]
    monkeypatch.setattr(storage, "list_parts", lambda key, upload_id: time.sleep(0.05) or [])

    async def burst() -> list[int]:
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app), base_url="http://api.test", timeout=None,
            headers={"x-test-user": "alice"},
        ) as browsers:
            calls = [browsers.get(f"/uploads/{video}/parts") for _ in range(100)]
            return [answer.status_code for answer in await asyncio.gather(*calls)]

    assert asyncio.run(burst()) == [200] * 100
