"""POST /webhooks/modal. Signed with the job's own code, so the two sides are proven to agree."""

import asyncio
import json

import pytest
from botocore.exceptions import ClientError
from fastapi.testclient import TestClient

from app import launcher, outcomes, storage
from app.db import SessionLocal
from app.main import app
from app.models import Artifact, Job, Track, Video
from app.routers.webhooks import MAX_BODY_BYTES
from tracking.remote.job import SIGNATURE_HEADER, sign

BODY = b'{"job_id": "1", "status": "succeeded"}'


@pytest.fixture
def post(s3, settings):
    """What the GPU job sends: no signed-in user, only a signature (a good one by default)."""
    client = TestClient(app, raise_server_exceptions=False)

    def _post(body: bytes, key=settings.webhook_key, **headers):
        headers = {SIGNATURE_HEADER: sign(body, settings.webhook_secret), **headers}
        headers = {name: value for name, value in headers.items() if value is not None}
        return client.post(f"/webhooks/modal?key={key}", content=body, headers=headers)

    return _post


@pytest.fixture
def applied(monkeypatch) -> list[dict]:
    """The outcomes that got past every check. They are collected here, not applied."""
    calls = []
    monkeypatch.setattr(outcomes, "apply_outcome", lambda db, outcome: calls.append(outcome))
    return calls


@pytest.fixture
def outcome(db, finish) -> dict:
    """What a real job, now finished, is about to report."""
    video = Video(storage_key="videos/1/raw.mp4", status="processing")
    db.add(video)
    db.flush()
    job = Job(video_id=video.id, status="processing")
    db.add(job)
    db.commit()
    uploads = {
        name: {"url": storage.presigned_put(storage.staging_key(str(job.id), name), headers)}
        for name, headers in launcher.ARTIFACTS.items()
    }
    return finish({"job_id": str(job.id), "video_id": str(video.id), "uploads": uploads})


def _state() -> tuple:
    """(job status, video status, files recorded, tracks recorded) of the only job."""
    with SessionLocal() as db:
        job, video = db.query(Job).one(), db.query(Video).one()
        return job.status, video.status, db.query(Artifact).count(), db.query(Track).count()


def test_a_signed_outcome_is_applied_once(post, s3, settings, outcome, monkeypatch):
    monkeypatch.setattr(settings, "auth_enabled", True)  # nobody is signed in, and need not be
    body = json.dumps(outcome).encode()

    resp = post(body)
    assert (resp.status_code, resp.content) == (204, b"")
    assert _state() == ("done", "done", 3, 2)
    files = dict(s3.objects)

    assert post(body).status_code == 204  # the job retries if this answer gets lost
    assert _state() == ("done", "done", 3, 2)
    assert s3.objects == files


@pytest.mark.parametrize(
    "signature",
    [
        None,
        "",
        "sha256=",
        sign(BODY, "another secret"),
        sign(BODY, ""),
        b"sha256=\xe9",  # not ASCII
    ],
)
def test_a_missing_or_wrong_signature_is_401(post, applied, signature):
    assert post(BODY, **{SIGNATURE_HEADER: signature}).status_code == 401
    assert applied == []


@pytest.mark.parametrize("key", ["", "x", "\u00e9", "0" * 64])
def test_the_key_is_needed_as_well_as_the_signature(post, applied, key):
    assert post(BODY, key=key).status_code == 401
    assert applied == []


def test_the_signature_must_match_exactly(post, applied, settings):
    good = sign(BODY, settings.webhook_secret)
    for bad in (good.removeprefix("sha256="), good[:-1], good + "0", good.upper()):
        assert post(BODY, **{SIGNATURE_HEADER: bad}).status_code == 401, bad
    assert applied == []
    assert post(BODY, **{SIGNATURE_HEADER: good}).status_code == 204
    assert applied == [json.loads(BODY)]


def test_a_changed_body_is_401(post, applied, settings):
    signature = sign(BODY, settings.webhook_secret)
    # The second one means the same as JSON: it is the bytes that are signed.
    for body in (BODY.replace(b"succeeded", b"failed"), BODY + b" "):
        assert post(body, **{SIGNATURE_HEADER: signature}).status_code == 401
    assert applied == []


@pytest.mark.parametrize("signature", [sign(BODY, ""), "sha256=", "", None])
def test_with_no_secret_configured_nothing_is_accepted(
    post, applied, settings, monkeypatch, signature
):
    monkeypatch.setattr(settings, "webhook_secret", "")
    assert post(BODY, **{SIGNATURE_HEADER: signature}).status_code == 401
    assert applied == []


@pytest.mark.parametrize("body", [b"", b"not json", b"\xff\xff", b"[]", b'"text"', b"null", b"7"])
def test_a_signed_body_that_is_not_an_object_is_422(post, applied, body):
    assert post(body).status_code == 422
    assert applied == []


def test_the_signature_is_checked_before_the_body_is_parsed(post, applied):
    assert post(b"not json", **{SIGNATURE_HEADER: "sha256=0"}).status_code == 401


def test_an_oversized_body_is_413(post, applied):
    largest = BODY + b" " * (MAX_BODY_BYTES - len(BODY))
    assert post(largest).status_code == 204
    assert len(applied) == 1

    assert post(largest + b" ").status_code == 413
    assert post(largest + b" ", **{"Content-Length": "38"}).status_code == 413  # it lies
    assert len(applied) == 1


@pytest.mark.parametrize("known", [True, False])
def test_a_body_that_never_ends_is_not_read_to_the_end(applied, settings, known):
    """Sent in chunks with no Content-Length, as anyone on the internet can. Without the key
    nothing is read, or a hundred strangers with 10 MB each could take the server down."""
    received, answer = 0, []

    async def receive():
        nonlocal received
        received += 2**20
        assert received < 2 * MAX_BODY_BYTES, "still reading"
        return {"type": "http.request", "body": b" " * 2**20, "more_body": True}

    async def send(message):
        answer.append(message)

    scope = {
        "type": "http", "http_version": "1.1", "method": "POST", "scheme": "https",
        "path": "/webhooks/modal", "raw_path": b"/webhooks/modal", "root_path": "",
        "query_string": b"key=" + (settings.webhook_key if known else "x").encode(),
        "headers": [(b"transfer-encoding", b"chunked")],
    }  # fmt: skip
    asyncio.run(app(scope, receive, send))

    assert answer[0]["status"] == (413 if known else 401)
    assert received == (MAX_BODY_BYTES + 2**20 if known else 0)
    assert applied == []


def test_the_work_happens_off_the_event_loop(post, monkeypatch):
    loops = []

    def apply(db, outcome):
        try:
            loops.append(asyncio.get_running_loop())
        except RuntimeError:  # none in this thread, so waiting here holds up nobody else
            loops.append(None)

    monkeypatch.setattr(outcomes, "apply_outcome", apply)
    assert post(BODY).status_code == 204
    assert loops == [None]


def test_passing_storage_trouble_is_500_and_the_jobs_retry_succeeds(post, s3, outcome, monkeypatch):
    """The job retries after a 5xx answer, but gives up after a 4xx (tracking/remote/job.py)."""

    def busy(source_key, target_key):
        raise ClientError({"Error": {"Code": "SlowDown"}}, "CopyObject")

    body = json.dumps(outcome).encode()
    with monkeypatch.context() as patch:
        patch.setattr(storage, "copy_object", busy)
        assert post(body).status_code == 500
    assert _state() == ("processing", "processing", 0, 0)

    assert post(body).status_code == 204
    assert _state() == ("done", "done", 3, 2)


def test_an_outcome_from_another_version_fails_the_job(post, outcome):
    """And is answered 204: sending it again would not help."""
    del outcome["tracks"]
    assert post(json.dumps(outcome).encode()).status_code == 204
    assert _state() == ("failed", "failed", 0, 0)


def test_an_unknown_job_is_204(post, db, s3, outcome):
    db.delete(db.query(Video).one())
    db.commit()
    assert post(json.dumps(outcome).encode()).status_code == 204
    assert s3.objects == {}
