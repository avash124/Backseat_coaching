"""The API and the real jobs (tracking/remote/job.py), run together.

Other tests write the job's outcome by hand (conftest's `finish`), so if the job renamed a field
they would all still pass, while every real game failed. Here the job's own code takes the request
that the launcher built and reports to the real webhook. Only these are replaced: the network, the
decoder, the pipeline and the court solver. All but the first need av, OpenCV, torch, ultralytics
or boxmot, which CI doesn't install for the API tests.
"""

import copy
import gzip
import json
import sys
import urllib.error
import urllib.request
from io import BytesIO
from types import SimpleNamespace
from urllib.parse import urlsplit

import pytest
from conftest import SOLUTION
from fastapi.testclient import TestClient
from sqlalchemy import select

from app import storage
from app.db import Base, engine
from app.main import app
from app.models import Artifact, Calibration, Job, SavedCourt, Track, Video
from app.routers.jobs import FAILED
from tracking import config
from tracking.artifacts import write_json
from tracking.overlay import build_overlay
from tracking.remote import job as gpu_job
from tracking.schemas import CourtGap, CourtProblem, CourtSolution, PreviewFrame, PreviewLine
from tracking.tests.test_overlay import SPANS, artifact, write_tracks

FILM = b"\x00\x00\x00\x14ftypisom\x00\x00\x02\x00isom"


@pytest.fixture
def pipeline(monkeypatch) -> SimpleNamespace:
    """Replaces the modules that see pictures. `error` makes an analysis fail, `problems` a check."""
    fake = SimpleNamespace(error=None, problems=[])

    def run_pipeline(
        video, weights, output, detector_config, *, decode_config, preview, court_solution=None
    ):
        if fake.error:
            raise fake.error
        output.mkdir(parents=True, exist_ok=True)
        (output / "detect.complete.json").touch()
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
            **(map_players(output, court_solution) if court_solution else {}),
        }

    def map_players(output, solution):
        write_json(output / "trajectories.json", {"schema_version": "trajectories-1"})
        topdown = {"schema_version": "topdown-1", "tracks": build_overlay(artifact())["tracks"]}
        (output / "topdown.json.gz").write_bytes(gzip.compress(json.dumps(topdown).encode()))
        gap = CourtGap(start_s=0.033, end_s=0.067, reason="drifted")
        return {
            "trajectories": str(output / "trajectories.json"),
            "topdown": str(output / "topdown.json.gz"),
            "topdown_raw_bytes": len(json.dumps(topdown)),
            "motion_seconds": 0.75,
            "court_seconds": 0.5,
            "trajectory_seconds": 0.25,
            "court": {
                "mapped_fraction": 0.75,
                "length_ft": solution.court.length_ft,
                "length_source": solution.court.length_source,
                "gaps": [gap.model_dump(mode="json")],
            },
        }

    def solve_court(clicks, images, masks=None):
        assert [frame.timestamp_s for frame in clicks.keyframes] == list(images)
        return (None, fake.problems) if fake.problems else (solution(), [])

    def solution():
        return CourtSolution.model_validate_json(json.dumps(SOLUTION))

    def preview(solution):
        line = PreviewLine(name="halfcourt", points=[(960.0, 300.0), (962.5, 900.0)])
        return [PreviewFrame(timestamp_s=f.timestamp_s, lines=[line]) for f in solution.keyframes]

    def read_frames_at(link, times):
        assert link.startswith("https://s3.test/")
        return {t: SimpleNamespace(shape=(1080, 1920, 3)) for t in times}

    class VideoReader:
        metadata = SimpleNamespace(fps=29.97)

        def __init__(self, path, _config):
            assert path.read_bytes().startswith(FILM)

        def __enter__(self):
            return self

        def __exit__(self, *_):
            pass

    for module, contents in (
        (
            "tracking.pipeline",
            SimpleNamespace(run_pipeline=run_pipeline, detections_saved=lambda *_: True),
        ),
        (
            "tracking.decode",
            SimpleNamespace(
                VideoReader=VideoReader,
                read_frames_at=read_frames_at,
                film_span=lambda link: (0.0, 3600.0),
            ),
        ),
        ("tracking.court_solve", SimpleNamespace(solve_court=solve_court, preview=preview)),
        (
            "tracking.registration",
            SimpleNamespace(
                locate_saved=lambda saved, images, masks: None if fake.problems else saved
            ),
        ),
    ):
        monkeypatch.setitem(sys.modules, module, contents)
    return fake


class Response(BytesIO):
    """What urlopen returns."""

    def __init__(self, body: bytes):
        super().__init__(body)
        self.headers = {"Content-Length": str(len(body))}


@pytest.fixture
def run_job(s3, gpu, settings, pipeline, tmp_path, monkeypatch):
    """Runs the job that a request was sent to, as Modal would. At the other end of its network
    are the bucket and the real webhook. What it returns is there for a poll."""
    stages = tmp_path / "stages"
    stages.mkdir()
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

    def run(request: dict) -> dict:
        n = gpu.requests.index(request)
        function, outcome = gpu.functions[n], None
        if function == "check_court":
            outcome = gpu_job.run_check(request, stages)
        elif function == "map_court":
            outcome = gpu_job.run_job(request, tmp_path, stages, device="cpu", on_gpu=False)
        if outcome is None:  # process_video, or map_court without saved detections
            outcome = gpu_job.run_job(request, tmp_path, stages, device="cpu")
        gpu.results[f"fc-{n + 1}"] = copy.deepcopy(outcome)
        return outcome

    run.stages = stages
    return run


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
        "kind": "analysis",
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
        "kind": "analysis",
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


# --- A court, from the clicks to the top-down view ---

CLICKS = {
    "level": "hs",
    "length_ft": None,
    "image_size": [1920, 1080],
    "keyframes": [{"timestamp_s": 12.5, "landmarks": {"center": [960.5, 540.0]}}],
}


def _check(client, gpu, run_job, vid: str, **changes) -> dict:
    """Sends clicks and lets the real check answer. Returns the calibration."""
    url = f"/videos/{vid}/court/calibrations"
    sent = client.post(url, json={**CLICKS, **changes})
    assert sent.status_code == 202, sent.text
    run_job(gpu.requests[-1])
    return client.get(f"{url}/{sent.json()['id']}").json()


def _apply(client, vid: str, calibration: dict, save_as: str | None = None) -> str:
    url = f"/videos/{vid}/court/calibrations/{calibration['id']}/apply"
    return client.post(url, json={"save_as": save_as}).json()["job_id"]


@pytest.mark.parametrize("saved_detections", [True, False])
def test_a_real_court(client, s3, db, gpu, run_job, saved_detections):
    vid, _ = _upload(client, s3)
    run_job(gpu.requests[0])
    if not saved_detections:  # the volume has lost them since
        (run_job.stages / vid / "detect.complete.json").unlink()

    calibration = _check(client, gpu, run_job, vid)
    assert calibration["status"] == "ready", db.scalars(select(Calibration)).one().error
    assert calibration["court"] == {
        "length_ft": 85.5, "width_ft": 50.0, "length_source": "measured"
    }  # fmt: skip
    [frame] = calibration["preview"]
    assert (frame["timestamp_s"], frame["lines"][0]["name"]) == (12.5, "halfcourt")

    job_id = _apply(client, vid, calibration)
    assert gpu.functions[-1] == "map_court"
    outcome = run_job(gpu.requests[-1])
    assert outcome["status"] == "succeeded", outcome["error"]
    assert (outcome["gpu_seconds"] == 0) is saved_detections

    versions = gpu_job.stage_versions(court=True)
    job = client.get(f"/jobs/{job_id}").json()
    assert (job["status"], job["kind"]) == ("done", "court")
    assert job["pipeline_version"] == versions["topdown"]
    applied = client.get(f"/videos/{vid}/court").json()["applied"]
    assert applied["id"] == calibration["id"]
    assert applied["mapping"] == {
        "mapped_fraction": 0.75,
        "gaps": [{"start_s": 0.033, "end_s": 0.067, "reason": "drifted"}],
    }
    results = client.get(f"/videos/{vid}/results").json()
    overlay, topdown = (
        json.loads(gzip.decompress(_download(s3, results[link])))
        for link in ("overlay_url", "topdown_url")
    )
    assert topdown["tracks"] == overlay["tracks"]
    assert versions["overlay"] in results["overlay_url"]
    # Three files of the first analysis, five of this one, the film, and none staged.
    assert len(s3.objects) == 9
    assert {a.storage_key for a in db.scalars(select(Artifact))} < set(s3.objects)


def test_a_real_rejection(client, s3, gpu, run_job, pipeline):
    vid, _ = _upload(client, s3)
    pipeline.problems = [
        CourtProblem(code="wrong_level", detail="3.1 px against 9.4 px", better_level="ncaa"),
        CourtProblem(code="landmark_misplaced", timestamp_s=12.5, landmarks=["center"]),
        CourtProblem(code="lines_do_not_fit", better_length_ft=85.7),
    ]
    calibration = _check(client, gpu, run_job, vid)
    assert (calibration["status"], calibration["court"]) == ("rejected", None)
    assert calibration["problems"] == [
        {"code": "wrong_level", "timestamp_s": None, "landmarks": [],
         "better_level": "ncaa", "better_length_ft": None},
        {"code": "landmark_misplaced", "timestamp_s": 12.5, "landmarks": ["center"],
         "better_level": None, "better_length_ft": None},
        {"code": "lines_do_not_fit", "timestamp_s": None, "landmarks": [],
         "better_level": None, "better_length_ft": 85.7},
    ]  # fmt: skip


def test_a_real_saved_court(client, s3, gpu, run_job, pipeline):
    vid, _ = _upload(client, s3)
    run_job(gpu.requests[-1])
    _apply(client, vid, _check(client, gpu, run_job, vid), save_as="Home gym")
    [court] = client.get("/courts").json()

    vid, _ = _upload(client, s3)
    saved = {"keyframes": [], "saved_court_id": court["id"]}
    assert _check(client, gpu, run_job, vid, **saved)["status"] == "ready"
    pipeline.problems = ["another camera"]
    calibration = _check(client, gpu, run_job, vid, **saved)
    assert [p["code"] for p in calibration["problems"]] == ["saved_court_not_found"]

    # Clicks at the same court: its measured length needn't be measured again.
    pipeline.problems = []
    calibration = _check(client, gpu, run_job, vid, saved_court_id=court["id"])
    assert calibration["court"]["length_source"] == "measured"


def test_the_real_check_fails_on_our_side(client, s3, gpu, run_job, pipeline):
    vid, _ = _upload(client, s3)
    pipeline.problems = [RuntimeError("not a problem at all")]
    calibration = _check(client, gpu, run_job, vid)
    assert (calibration["status"], calibration["problems"]) == ("failed", [])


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
        [request] = [r for r in gpu.requests if r.get("job_id") == job_id]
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

    calibration = _check(client, gpu, run_job, vid)
    job_id = _apply(client, vid, calibration, save_as="Home gym")
    assert look() == ("processing", second)
    yield

    finish_job()
    assert look()[0] == "done"
    assert client.get(f"/videos/{vid}/results").json()["topdown_url"]
    yield

    assert client.delete(f"/videos/{vid}").status_code == 204
    assert client.get("/videos").json()["videos"] == []
    assert [court["name"] for court in client.get("/courts").json()] == ["Home gym"]
    yield


@pytest.mark.parametrize("coaches", [["alice"], ["alice", "bob"]], ids=["one", "two_at_once"])
def test_from_upload_to_delete(client, s3, gpu, run_job, pipeline, monkeypatch, coaches):
    """The first analysis fails, the second works, a third replaces it, and then the court is
    mapped. After the delete, only the saved court is left."""
    journeys = [_journey(name, s3, gpu, run_job, pipeline, monkeypatch) for name in coaches]
    for _ in zip(*journeys, strict=True):
        pass
    assert (s3.objects, s3.uploads) == ({}, {})
    with engine.connect() as conn:
        rows = {t.name: len(conn.execute(select(t)).all()) for t in Base.metadata.sorted_tables}
    left = {"users": len(coaches), SavedCourt.__tablename__: len(coaches)}
    assert rows == {**dict.fromkeys(rows, 0), **left}
