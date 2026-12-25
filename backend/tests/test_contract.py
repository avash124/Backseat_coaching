"""The API and the real GPU job (tracking/remote/job.py), run together.

Other tests write the job's outcome by hand (conftest's `finish`), so if the job renamed a field
they would all still pass, while every real game failed. Here the job's own code takes the request
that the launcher built and reports to the real webhook. Only three things are replaced: the
network, the decoder and the pipeline. The last two need av, torch, ultralytics and boxmot, which
CI doesn't install for the API tests.
"""

import gzip
import json
import sys
import urllib.error
import urllib.request
from io import BytesIO
from types import SimpleNamespace
from urllib.parse import urlsplit

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import select

from app import storage
from app.db import Base, engine
from app.main import app
from app.models import Artifact, Job, Track, Video
from app.routers.jobs import FAILED
from tracking import config
from tracking.artifacts import write_json
from tracking.overlay import build_overlay
from tracking.remote import job as gpu_job
from tracking.tests.test_overlay import SPANS, artifact, write_tracks

FILM = b"\x00\x00\x00\x14ftypisom\x00\x00\x02\x00isom"


@pytest.fixture
def pipeline(monkeypatch) -> SimpleNamespace:
    """Replaces tracking/pipeline.py and tracking/decode.py. `error` makes the analysis fail."""
    fake = SimpleNamespace(error=None)

    def run_pipeline(video, weights, output, detector_config, *, decode_config, preview):
        if fake.error:
            raise fake.error
        output.mkdir()
        tracks = artifact()
        write_tracks(output / "tracks.json", tracks)
        write_json(output / "tracking_summary.json", {"frames": 4})
        write_json(output / "video.json", {"video": tracks.video.model_dump(), "frame_count": 4})
        return {
            "tracks": str(output / "tracks.json"),
            "tracking_summary": str(output / "tracking_summary.json"),
            "detections": 6,
            "detection_seconds": 1.5,
            "tracking_seconds": 0.5,
            "postprocess_and_preview_seconds": 0.25,
            "provenance": {"weights_sha256": "0" * 64},
        }

    class VideoReader:
        metadata = SimpleNamespace(fps=29.97)

        def __init__(self, path, _config):
            assert path.read_bytes().startswith(FILM)

        def __enter__(self):
            return self

        def __exit__(self, *_):
            pass

    for module, contents in (
        ("tracking.pipeline", SimpleNamespace(run_pipeline=run_pipeline)),
        ("tracking.decode", SimpleNamespace(VideoReader=VideoReader)),
    ):
        monkeypatch.setitem(sys.modules, module, contents)
    return fake


class Response(BytesIO):
    """What urlopen returns."""

    def __init__(self, body: bytes):
        super().__init__(body)
        self.headers = {"Content-Length": str(len(body))}


@pytest.fixture
def run_job(s3, settings, pipeline, tmp_path, monkeypatch):
    """Runs the job. At the other end of its network are the bucket and the real webhook."""
    (tmp_path / gpu_job.promoted_weights_name()).touch()
    monkeypatch.setenv(gpu_job.WEBHOOK_SECRET_ENV, settings.webhook_secret)
    api = TestClient(app)  # signed in as nobody

    def urlopen(request, timeout):
        if isinstance(request, str):
            request = urllib.request.Request(request)
        link, method = urlsplit(request.full_url), request.get_method()
        headers = {name.lower(): value for name, value in request.header_items()}
        status, body = 200, b""
        if link.netloc != "s3.test":
            reply = api.request(method, request.full_url, content=request.data, headers=headers)
            status = reply.status_code
        elif method == "GET":
            body = s3.objects[link.path[1:]]
        else:
            headers.pop("content-length")
            signed = s3.signed_headers[link.path[1:]]
            if headers == {name.lower(): value for name, value in signed.items()}:
                s3.objects[link.path[1:]] = request.data.read()
            else:
                status = 403  # S3 accepts exactly the headers that were signed into the link
        if status >= 400:
            raise urllib.error.HTTPError(request.full_url, status, "refused", {}, None)
        return Response(body)

    monkeypatch.setattr(urllib.request, "urlopen", urlopen)
    return lambda request: gpu_job.run_job(request, tmp_path, device="cpu")


def _upload(client, s3, film: bytes = FILM) -> tuple[str, str]:
    """A coach sends a game. Returns the ids of the video and of the job that analyzes it."""
    body = {"filename": "game.mp4", "size_bytes": len(film)}
    vid = client.post("/uploads", json=body).json()["video_id"]
    [part] = client.post(f"/uploads/{vid}/parts", json={"part_numbers": [1]}).json()["parts"]
    s3.put(part["url"], film)
    return vid, client.post(f"/uploads/{vid}/confirm").json()["job_id"]


def _download(s3, link: str) -> bytes:
    return s3.objects[urlsplit(link).path[1:]]


# --- The outcome, from the job to the coach ---


def test_a_real_success(client, s3, db, gpu, run_job):
    vid, job_id = _upload(client, s3)
    outcome = run_job(gpu.requests[0])
    assert outcome["status"] == "succeeded", outcome["error"]
    versions = gpu_job.stage_versions()

    [game] = client.get("/videos").json()["videos"]
    assert (game["id"], game["status"], game["job_id"]) == (vid, "done", job_id)
    assert game["duration_s"] == 0.133  # 4 frames at 29.97 fps
    assert client.get(f"/jobs/{job_id}").json() == {
        "id": job_id,
        "video_id": vid,
        "status": "done",
        "pipeline_version": versions["overlay"],
        "error": None,
        "can_retry": False,
    }
    results = client.get(f"/videos/{vid}/results").json()
    assert results["status"] == "done"
    assert _download(s3, results["video_url"]) == FILM
    overlay = json.loads(gzip.decompress(_download(s3, results["overlay_url"])))
    assert overlay == build_overlay(artifact())

    video, job = db.scalars(select(Video)).one(), db.scalars(select(Job)).one()
    assert (video.width, video.height, video.fps) == (1920, 1080, 29.97)
    assert set(job.stage_seconds) == {
        "download", "detect", "track", "postprocess", "overlay", "upload"
    }  # fmt: skip
    for field in ("stage_seconds", "gpu_seconds", "est_cost_usd"):
        assert getattr(job, field) == outcome[field]
    tracks = db.scalars(select(Track).order_by(Track.track_id)).all()
    assert [
        {"track_id": t.track_id, "role": t.kind, "start_s": t.start_s, "end_s": t.end_s}
        for t in tracks
    ] == SPANS
    assert {t.stage_version for t in tracks} == {versions["postprocess"]}
    # Besides the film, the bucket holds the files on record and no staged ones.
    files = {a.storage_key: a.meta["bytes"] for a in db.scalars(select(Artifact))}
    assert len(files) == 3
    sizes = {key: len(data) for key, data in s3.objects.items()}
    assert sizes == {video.storage_key: len(FILM), **files}


def test_a_real_failure(client, s3, db, gpu, run_job, pipeline):
    pipeline.error = RuntimeError("CUDA out of memory")
    vid, job_id = _upload(client, s3)
    outcome = run_job(gpu.requests[0])

    [game] = client.get("/videos").json()["videos"]
    assert (game["status"], game["duration_s"], game["job_id"]) == ("failed", None, job_id)
    assert client.get(f"/jobs/{job_id}").json() == {
        "id": job_id,
        "video_id": vid,
        "status": "failed",
        "pipeline_version": None,
        "error": FAILED,
        "can_retry": True,
    }
    results = client.get(f"/videos/{vid}/results").json()
    assert (results["status"], results["overlay_url"]) == ("failed", None)

    job = db.scalars(select(Job)).one()
    assert job.error == "RuntimeError: CUDA out of memory"  # and not that it can't be read
    assert set(job.stage_seconds) == {"download"}
    for field in ("gpu_seconds", "est_cost_usd"):
        assert getattr(job, field) == outcome[field]
    assert db.scalars(select(Artifact)).all() == db.scalars(select(Track)).all() == []
    assert s3.objects == {storage.raw_key(vid): FILM}


# --- Everything a coach does with a game, in order ---


def _journey(name, s3, gpu, run_job, pipeline, monkeypatch):
    """Stops after every step, so that coaches can take turns."""
    client = TestClient(app, headers={"x-test-user": name})
    film = FILM + name.encode()

    def look() -> tuple[str, str | None]:
        """The status of this coach's only game, and the link to its overlay."""
        [game] = client.get("/videos").json()["videos"]
        results = client.get(f"/videos/{vid}/results").json()
        assert (game["id"], game["job_id"]) == (vid, job_id)
        assert client.get(f"/jobs/{job_id}").json()["video_id"] == vid
        assert _download(s3, results["video_url"]) == film
        assert results["status"] == game["status"]
        return game["status"], results["overlay_url"]

    def finish_job() -> None:
        [request] = [r for r in gpu.requests if r["job_id"] == job_id]
        run_job(request)

    def try_again() -> str:
        return client.post(f"/videos/{vid}/reprocess").json()["job_id"]

    def newest_overlay() -> str:
        version = gpu_job.stage_versions()["overlay"]
        return storage.presigned_get(storage.artifact_key(vid, "overlay", version, "overlay.json"))

    vid, job_id = _upload(client, s3, film)
    assert look() == ("processing", None)
    yield

    with monkeypatch.context() as patch:
        patch.setattr(pipeline, "error", RuntimeError("CUDA out of memory"))
        finish_job()
    assert look() == ("failed", None)
    yield

    job_id = try_again()
    assert look() == ("processing", None)
    yield

    finish_job()
    first = newest_overlay()
    assert look() == ("done", first)
    yield

    job_id = try_again()
    assert look() == ("processing", first)  # still there to watch in the meantime
    yield

    with monkeypatch.context() as patch:
        patch.setattr(config, "TRACK_VERSION", "tracker-next")
        finish_job()
        second = newest_overlay()
    assert first != second
    assert look() == ("done", second)
    yield

    assert client.delete(f"/videos/{vid}").status_code == 204
    assert client.get("/videos").json()["videos"] == []
    yield


@pytest.mark.parametrize("coaches", [["alice"], ["alice", "bob"]], ids=["one", "two_at_once"])
def test_from_upload_to_delete(client, s3, gpu, run_job, pipeline, monkeypatch, coaches):
    """The first analysis fails, the second works, a third replaces it, and nothing is left."""
    journeys = [_journey(name, s3, gpu, run_job, pipeline, monkeypatch) for name in coaches]
    for _ in zip(*journeys, strict=True):
        pass
    assert (s3.objects, s3.uploads) == ({}, {})
    with engine.connect() as conn:
        rows = {t.name: len(conn.execute(select(t)).all()) for t in Base.metadata.sorted_tables}
    assert rows == {**dict.fromkeys(rows, 0), "users": len(coaches)}
