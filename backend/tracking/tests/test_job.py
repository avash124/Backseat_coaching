"""The jobs on Modal, against a local server that plays both S3 and the API's webhook.

Most tests replace run_pipeline with a fake that writes a small tracks.json. The last ones run
the real pipeline on a synthetic clip and replace only the detector. No footage or weights.
"""

import gzip
import hashlib
import hmac
import json
import os
import re
import threading
import time
from contextlib import nullcontext
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from types import SimpleNamespace
from typing import NamedTuple
from urllib.parse import urlsplit

import numpy as np
import pytest

from tracking import config, court_solve, decode, pipeline, registration
from tracking.artifacts import write_json
from tracking.overlay import build_overlay
from tracking.remote import job
from tracking.schemas import CourtProblem, TrajectoriesArtifact, UnreadableVideo
from tracking.tests.test_decode import garbage, only_sound, without_index
from tracking.tests.test_overlay import SPANS, artifact, write_tracks
from tracking.tests.test_pipeline import (
    COURT_SIZE,
    FakeDetector,
    PlayerAndSpectator,
    fake_register_video,
    seen_from_above,
    write_video,
)

# Part of every storage link, and echoed in the server's error pages as S3 does. Whoever has it
# can use the link, so the job must never repeat it.
SIGNATURE = "do-not-leak"
SECRET = "test-webhook-secret"
JSON = {"Content-Type": "application/json"}
HEADERS = {
    "tracks.json": JSON,
    "tracking_summary.json": JSON,
    "overlay.json": {**JSON, "Content-Encoding": "gzip"},
}
COURT_HEADERS = {name: HEADERS["overlay.json"] for name in job.COURT_FILES}
VIDEO = "/videos/video-1/raw.mp4"
OVERLAY = "/staging/job-1/overlay.json"
TRACKS = "/staging/job-1/tracks.json"  # the largest file, so the last one uploaded
WEBHOOK = "/webhooks/modal"
# Ways for the server to fail, besides an HTTP status.
CUT = "sends half the body, then hangs up"
DROP = "hangs up without an answer"
GARBLE = "answers with something that isn't HTTP"


class Received(NamedTuple):
    method: str
    path: str
    headers: dict[str, str]
    body: bytes


class Server:
    """Answers 200 (or 206 with a part of the film), after going through the failures listed in
    `replies` for that path."""

    def __init__(self, video: bytes):
        self.video = video
        self.replies: dict[str, list[int | str]] = {}
        self.received: list[Received] = []
        server = self

        class Handler(BaseHTTPRequestHandler):
            def answer(self):
                body = self.rfile.read(int(self.headers.get("Content-Length", 0)))
                path = urlsplit(self.path).path
                server.received.append(Received(self.command, path, dict(self.headers), body))
                replies = server.replies.get(path)
                reply = replies.pop(0) if replies else 200
                if reply == DROP:
                    return
                if reply == GARBLE:
                    self.wfile.write(b"garbage\r\n\r\n")
                    return
                status = 200 if reply == CUT else reply
                content = server.video if self.command == "GET" else b""
                part = re.fullmatch(r"bytes=(\d+)-(\d+)", self.headers.get("Range", ""))
                if part and status == 200:
                    first, last = map(int, part.groups())
                    status, content = 206, server.video[first : last + 1]
                elif status != 200:
                    content = f"<SignatureProvided>{SIGNATURE}</SignatureProvided>".encode()
                self.send_response(status)
                if status == 206:
                    size = len(server.video)
                    self.send_header("Content-Range", f"bytes {part[1]}-{part[2]}/{size}")
                self.send_header("Content-Length", str(len(content)))
                self.end_headers()
                self.wfile.write(content[: len(content) // 2] if reply == CUT else content)

            do_GET = do_PUT = do_POST = answer

            def log_message(self, *_):
                pass

        self.http = ThreadingHTTPServer(("127.0.0.1", 0), Handler)

    def request(self, *names: str, court=None) -> dict:
        """What the API asks for: these files, or all of them."""
        headers = {**HEADERS, **(COURT_HEADERS if court else {})}
        base = f"http://127.0.0.1:{self.http.server_port}"
        signed = f"?X-Amz-Signature={SIGNATURE}"
        return {
            "job_id": "job-1",
            "video_id": "video-1",
            "video_url": base + VIDEO + signed,
            "uploads": {
                name: {
                    "url": f"{base}/staging/job-1/{name}{signed}",
                    "headers": dict(headers[name]),
                }
                for name in names or headers
            },
            "callback_url": base + WEBHOOK,
            **({"court": court.model_dump(mode="json")} if court else {}),
        }

    def sent(self, path: str) -> list[Received]:
        return [received for received in self.received if received.path == path]


def write_clip(path, times):
    write_video(path, [np.zeros((64, 64, 3), np.uint8)] * len(times), times)
    return path


@pytest.fixture(scope="module")
def clip(tmp_path_factory) -> bytes:
    path = tmp_path_factory.mktemp("clip") / "clip.mp4"
    return write_clip(path, [i / 30 for i in range(12)]).read_bytes()


@pytest.fixture
def server(clip):
    server = Server(clip)
    threading.Thread(target=server.http.serve_forever, args=(0.01,), daemon=True).start()
    yield server
    server.http.shutdown()
    server.http.server_close()


@pytest.fixture
def weights(tmp_path):
    """The promoted weights, as they sit in the volume."""
    path = tmp_path / "weights" / job.promoted_weights_name()
    path.parent.mkdir()
    path.write_bytes(b"stub")
    return path


@pytest.fixture(autouse=True)
def pauses(monkeypatch) -> list[float]:
    """How long the job waited between attempts, without the waiting."""
    pauses = []
    monkeypatch.setattr(job.time, "sleep", pauses.append)
    monkeypatch.setenv(job.WEBHOOK_SECRET_ENV, SECRET)
    return pauses


@pytest.fixture
def tracker(monkeypatch):
    """Replaces run_pipeline. `runs` holds each run's decode settings; `error` makes it fail."""
    tracker = SimpleNamespace(runs=[], error=None)

    def run_pipeline(video, weights, output, detector_config, *, decode_config, preview):
        tracker.runs.append(decode_config)
        if tracker.error:
            raise tracker.error
        output.mkdir(parents=True, exist_ok=True)
        source = artifact()
        write_tracks(output / "tracks.json", source)
        write_json(output / "tracking_summary.json", {"frames": 4})
        write_json(
            output / "video.json", {"video": source.video.model_dump(), "frame_count": 4}
        )
        return {
            "tracks": str(output / "tracks.json"),
            "tracking_summary": str(output / "tracking_summary.json"),
            "detections": 9,
            "detection_seconds": 1.23456,
            "tracking_seconds": 0.5,
            "postprocess_and_preview_seconds": 0.25,
            "provenance": {
                "weights_sha256": "0" * 64,
                "detect_version": "people-v3",
                "detector": {"imgsz": 1280},
            },
        }

    monkeypatch.setattr(pipeline, "run_pipeline", run_pipeline)
    return tracker


@pytest.fixture
def run(server, weights, tracker, tmp_path, capsys):
    """Runs the job and checks what must hold however it ends."""

    def _run(request: dict, webhook_works: bool = True, readable: bool = True) -> dict:
        outcome = job.run_job(request, weights.parent, tmp_path / "stages", device="cpu")
        text = json.dumps(outcome, allow_nan=False)
        assert json.loads(text) == outcome
        # Only when it is the film's fault: the API then tells the coach not to try again.
        assert str(outcome["error"]).startswith("Unreadable video: ") is not readable
        printed = capsys.readouterr()
        reports = server.sent(WEBHOOK)
        for place in (text, printed.out, printed.err, *(r.body.decode() for r in reports)):
            assert SIGNATURE not in place
        if webhook_works:
            [report] = reports
            digest = hmac.new(SECRET.encode(), report.body, hashlib.sha256).hexdigest()
            assert report.headers["X-Nextup-Signature"] == f"sha256={digest}"
            assert json.loads(report.body) == outcome
        return outcome

    return _run


def test_success_from_end_to_end(server, run):
    request = server.request()
    outcome = run(request)

    seconds = outcome.pop("stage_seconds")
    assert set(seconds) == {"download", "detect", "track", "postprocess", "overlay", "upload"}
    assert seconds["detect"] == 1.235
    assert outcome.pop("est_cost_usd") == job.estimate_cost_usd(outcome.pop("gpu_seconds"))
    assert outcome.pop("usd_per_gpu_hour") == 1.0581
    chain = (
        f"{config.DECODE_VERSION}.{config.DETECT_VERSION}"
        f".{config.TRACK_VERSION}.{config.POSTPROCESS_VERSION}"
    )
    video, *puts, _ = server.received
    assert (video.method, video.path) == ("GET", VIDEO)
    summary, overlay, tracks = puts  # smallest first
    raw_overlay = gzip.decompress(overlay.body)
    plain = {"stage": "postprocess", "stage_version": chain, "content_encoding": None}
    assert outcome == {
        "job_id": "job-1",
        "video_id": "video-1",
        "status": "succeeded",
        "error": None,
        "pipeline_version": f"{chain}.overlay-1",
        "artifacts": [
            {
                "name": "tracking_summary.json",
                "type": "tracking_summary",
                "bytes": len(summary.body),
                **plain,
            },
            {
                "name": "overlay.json",
                "stage": "overlay",
                "stage_version": f"{chain}.overlay-1",
                "type": "overlay",
                "bytes": len(overlay.body),
                "content_encoding": "gzip",
                "raw_bytes": len(raw_overlay),
            },
            {"name": "tracks.json", "type": "tracks", "bytes": len(tracks.body), **plain},
        ],
        "tracks": SPANS,
        "video": {
            "width": 1920,
            "height": 1080,
            "fps": 29.97,
            "timestamp_origin": "media_timeline",
            "frames": 4,
            "duration_s": 0.133,
        },
        "counts": {"detections": 9, "overlay_boxes": 6, "tracks": 3},
        "provenance": {"weights_sha256": "0" * 64, "detect_version": "people-v3"},
    }

    # The browser gets a valid overlay-1, and S3 exactly the headers that were signed: urllib
    # adds only these, none of which is part of a signature apart from Host.
    assert json.loads(raw_overlay) == build_overlay(artifact())
    added = {"Host", "User-Agent", "Accept-Encoding", "Connection", "Content-Length"}
    for put, item in zip(puts, outcome["artifacts"], strict=True):
        assert (put.method, put.path) == ("PUT", f"/staging/job-1/{item['name']}")
        signed = request["uploads"][item["name"]]["headers"]
        assert {k: v for k, v in put.headers.items() if k not in added} == signed


def test_only_requested_files_are_uploaded(server, run):
    outcome = run(server.request("overlay.json"))
    assert [received.path for received in server.received] == [VIDEO, OVERLAY, WEBHOOK]
    assert [item["name"] for item in outcome["artifacts"]] == ["overlay.json"]


def unknown_name(request):
    request["uploads"]["plays.json"] = request["uploads"]["tracks.json"]


def overlay_not_signed_as_gzip(request):
    del request["uploads"]["overlay.json"]["headers"]["Content-Encoding"]


def tracks_signed_as_gzip(request):
    request["uploads"]["tracks.json"]["headers"]["Content-Encoding"] = "gzip"


def upload_is_only_a_link(request):
    request["uploads"]["tracks.json"] = request["uploads"]["tracks.json"]["url"]


def video_link_without_scheme(request):
    request["video_url"] = request["video_url"].removeprefix("http://")


def folder_outside_the_volume(request):
    request["video_id"] = "../weights"


def positions_without_a_court(request):
    upload = {**request["uploads"]["overlay.json"]}
    request["uploads"]["topdown.json"] = upload


def upload_link_with_a_space(request):
    upload = request["uploads"]["tracks.json"]
    upload["url"] = upload["url"].replace("tracks.json", "my tracks.json")


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (unknown_name, "cannot produce ['plays.json']"),
        (overlay_not_signed_as_gzip, "overlay.json's encoding"),
        (tracks_signed_as_gzip, "tracks.json's encoding"),
        (upload_is_only_a_link, "tracks.json"),
        (video_link_without_scheme, "video_url"),
        (upload_link_with_a_space, "tracks.json"),
        (folder_outside_the_volume, "video_id"),
        (positions_without_a_court, "without a solved court"),
    ],
)
def test_a_bad_request_is_reported_before_any_work(server, run, tracker, change, message):
    request = server.request()
    change(request)
    outcome = run(request)
    assert outcome["status"] == "failed" and message in outcome["error"]
    assert (outcome["job_id"], outcome["video_id"]) == ("job-1", request["video_id"])
    assert [received.path for received in server.received] == [WEBHOOK]
    assert tracker.runs == []


def test_missing_weights(server, run, weights):
    weights.unlink()
    outcome = run(server.request())
    assert outcome["status"] == "failed" and "nextup-weights" in outcome["error"]
    assert [received.path for received in server.received] == [WEBHOOK]


@pytest.mark.parametrize("path", [VIDEO, TRACKS])
def test_a_refused_transfer_is_not_retried(server, run, pauses, path):
    server.replies[path] = [403]
    outcome = run(server.request())
    # For tracks.json, the other files are uploaded by then. That is still a failure.
    assert outcome["status"] == "failed" and "403" in outcome["error"]
    assert "artifacts" not in outcome
    assert len(server.sent(path)) == 1 and pauses == []


@pytest.mark.parametrize(
    ("path", "trouble"),
    [(path, trouble) for path in (VIDEO, TRACKS) for trouble in (503, DROP, GARBLE)]
    + [(VIDEO, CUT)],
)
def test_a_broken_transfer_is_retried(server, run, pauses, path, trouble):
    server.replies[path] = [trouble, trouble]
    outcome = run(server.request())
    assert outcome["status"] == "succeeded"
    attempts = server.sent(path)
    assert len(attempts) == 3 and pauses == [2, 4]
    assert len({attempt.body for attempt in attempts}) == 1  # Each one sent the whole file.


@pytest.mark.parametrize(("path", "trouble"), [(VIDEO, 500), (VIDEO, CUT), (TRACKS, 500)])
def test_a_transfer_that_stays_broken_fails(server, run, path, trouble):
    server.replies[path] = [trouble] * 3
    outcome = run(server.request())
    assert outcome["status"] == "failed" and "after 3 attempts" in outcome["error"]
    assert len(server.sent(path)) == 3


@pytest.mark.parametrize("trouble", [503, DROP])
def test_the_result_survives_a_webhook_that_is_down(server, run, trouble):
    server.replies[WEBHOOK] = [trouble] * 3
    outcome = run(server.request(), webhook_works=False)
    assert outcome["status"] == "succeeded"
    assert len(server.sent(WEBHOOK)) == 3


@pytest.mark.parametrize("callback_url", [None, "api.test/webhooks/modal"])
def test_the_result_survives_without_a_usable_webhook(server, run, callback_url):
    outcome = run({**server.request(), "callback_url": callback_url}, webhook_works=False)
    assert outcome["status"] == "succeeded"
    assert server.sent(WEBHOOK) == []


def test_a_pipeline_error_is_reported(server, run, tracker):
    tracker.error = RuntimeError("CUDA out of memory")
    outcome = run(server.request())
    assert (outcome["status"], outcome["error"]) == ("failed", "RuntimeError: CUDA out of memory")
    assert set(outcome["stage_seconds"]) == {"download"}
    assert [received.path for received in server.received] == [VIDEO, WEBHOOK]


@pytest.mark.parametrize("damage", [garbage, without_index, only_sound])
def test_an_unreadable_film_fails_before_the_model_is_loaded(server, run, tracker, damage):
    server.video = damage(server.video)
    outcome = run(server.request(), readable=False)
    assert outcome["status"] == "failed"
    assert set(outcome["stage_seconds"]) == {"download"}
    assert tracker.runs == []


def test_a_film_can_turn_out_to_be_unreadable_during_the_analysis(server, run, tracker):
    tracker.error = UnreadableVideo("Frame dimensions changed within the video")
    outcome = run(server.request(), readable=False)
    assert outcome["error"] == f"{job.UNREADABLE}: Frame dimensions changed within the video"


def test_the_price_covers_everything_the_function_requests():
    """An L4, physical CPU cores and GiB of memory, at the list prices of 2026-12-24."""
    requested = job.process_video.spec
    assert requested.gpus == "L4"
    per_second = 0.000206 + requested.cpu * 0.0000131 + requested.memory / 1024 * 0.00000222
    assert job.estimate_cost_usd(3600) == pytest.approx(3600 * per_second, abs=1e-4)

    for function in (job.map_court, job.check_court):
        requested = function.spec
        assert not requested.gpus
        per_second = requested.cpu * 0.0000131 + requested.memory / 1024 * 0.00000222
        assert job.USD_PER_COURT_HOUR == pytest.approx(3600 * per_second)


def test_a_long_game_fits_the_time_limits():
    """2.5 h at 30 pictures per second, with everything to do, which only the GPU job ever has.
    A busy laptop needs about 0.09 s for each: 25 ms to find people, 48 for the court, 16 to track."""
    everything_s = 2.5 * 3600 * 30 * 0.09
    assert job.JOB_TIMEOUT_S > 1.5 * everything_s
    # map_court waits for all of it if the saved detections are gone.
    assert job.MAP_TIMEOUT_S >= job.JOB_TIMEOUT_S + 4 * 3600


def test_a_volume_that_cannot_refresh_is_not_fatal(server, tmp_path, monkeypatch):
    """run_job still runs, so whatever comes of it (no weights, here) is reported."""

    def reload():
        raise RuntimeError("there are open files preventing the operation")

    volume = SimpleNamespace(reload=reload, commit=reload)
    monkeypatch.setattr(job, "weights_volume", volume)
    monkeypatch.setattr(job, "stages_volume", volume)
    monkeypatch.setattr(job, "STAGES_DIR", tmp_path / "stages")
    outcome = job.process_video.get_raw_f()(server.request())
    assert outcome["status"] == "failed" and "nextup-weights" in outcome["error"]
    assert json.loads(server.sent(WEBHOOK)[0].body) == outcome


# A phone recording at 60 fps that missed every third frame: 40 fps on average.
PHONE = [i / 60 for i in range(90) if i % 3 != 2]


@pytest.mark.parametrize(
    ("times", "stride"),
    [
        ([i / 30 for i in range(60)], 1),
        ([i / 50 for i in range(60)], 2),
        ([i / 60 for i in range(60)], 2),
        (PHONE, 1),
    ],
    ids=["30fps", "50fps", "60fps", "phone"],
)
def test_fast_film_is_analyzed_every_second_frame(tmp_path, weights, tracker, times, stride):
    clip = write_clip(tmp_path / "clip.mp4", times)
    folders = tmp_path / "stages", tmp_path
    job.process_local_video(clip, weights, *folders, device="cpu", max_seconds=5)
    assert tracker.runs == [config.DecodeConfig(stride=stride, max_seconds=5)]


class NoPlayers(FakeDetector):
    def detect(self, image):
        return np.empty((0, 8), np.float32)


@pytest.mark.parametrize(
    ("detector", "start"), [(FakeDetector, 0), (FakeDetector, 0.5), (NoPlayers, 0)]
)
def test_one_second_at_60_fps_through_the_real_pipeline(
    tmp_path, weights, monkeypatch, detector, start
):
    monkeypatch.setattr(pipeline, "PersonDetector", detector)
    times = [start + i / 60 for i in range(60)]
    clip = write_clip(tmp_path / "clip.mp4", times)
    folders = tmp_path / "stages", tmp_path
    outcome, files = job.process_local_video(clip, weights, *folders, device="cpu")

    overlay = json.loads(gzip.decompress(files["overlay.json"].read_bytes()))
    assert overlay["t"] == pytest.approx(times[::2], abs=1e-3)
    assert outcome["video"]["frames"] == 30
    assert outcome["video"]["duration_s"] == pytest.approx(1.0, abs=2e-3)
    assert set(outcome["stage_seconds"]) == {"detect", "track", "postprocess", "overlay"}
    if detector is NoPlayers:
        assert outcome["tracks"] == [] and overlay["boxes"] == [[]] * 30
        assert outcome["counts"] == {"detections": 0, "overlay_boxes": 0, "tracks": 0}
    else:
        [track] = outcome["tracks"]
        assert track == {
            "track_id": 0,
            "role": "player",
            "start_s": start,
            "end_s": overlay["t"][-1],
        }


# --- With a solved court, through the real pipeline ---


@pytest.fixture
def game(server, weights, tmp_path, monkeypatch, capsys):
    """Runs process_video or map_court on a film with a player and a spectator. Everything is real
    but the detector, the registration, and Modal itself."""
    pictures = [np.zeros((96, 128, 3), np.uint8)] * 40
    write_video(tmp_path / "game.mp4", pictures, [i / 30 for i in range(40)])
    server.video = (tmp_path / "game.mp4").read_bytes()
    FakeDetector.starts = 0
    monkeypatch.setattr(pipeline, "PersonDetector", PlayerAndSpectator)
    monkeypatch.setattr(pipeline, "register_video", fake_register_video)
    stages = tmp_path / "stages"
    monkeypatch.setattr(job, "WEIGHTS_DIR", weights.parent)
    monkeypatch.setattr(job, "STAGES_DIR", stages)
    calls = []
    volume = SimpleNamespace(
        reload=lambda: calls.append("reload"), commit=lambda: calls.append("commit")
    )
    monkeypatch.setattr(job, "weights_volume", SimpleNamespace(reload=lambda: None))
    monkeypatch.setattr(job, "stages_volume", volume)
    process_video = job.process_video.get_raw_f()
    remote = SimpleNamespace(remote=lambda r: calls.append("gpu") or process_video(r))
    monkeypatch.setattr(job, "process_video", remote)
    functions = {"process_video": process_video, "map_court": job.map_court.get_raw_f()}

    def _run(name: str, request: dict) -> dict:
        server.received.clear()
        calls.clear()
        outcome = functions[name](request)
        assert outcome["status"] == "succeeded", outcome["error"]
        assert calls[0] == "reload" and calls[-1] == "commit"
        [report] = server.sent(WEBHOOK)  # one, whichever function did the work
        assert json.loads(report.body) == outcome
        printed = capsys.readouterr()
        assert SIGNATURE not in printed.out + printed.err + json.dumps(outcome)
        return outcome

    return SimpleNamespace(run=_run, folder=stages / "video-1", calls=calls)


def test_mapping_a_court_after_the_first_analysis(server, game):
    plain = game.run("process_video", server.request())
    assert FakeDetector.starts == 1 and plain["gpu_seconds"] > 0 and "court" not in plain
    assert plain["pipeline_version"] == job.stage_versions()["overlay"]

    outcome = game.run("map_court", server.request(court=seen_from_above(length_ft=85.75)))
    assert FakeDetector.starts == 1 and "gpu" not in game.calls
    assert {"motion", "court", "trajectories"} < set(outcome["stage_seconds"])
    court = outcome["court"]
    assert (court["length_ft"], court["length_source"]) == (85.75, "measured")
    assert 0 < court["mapped_fraction"] < 1
    assert [set(gap) for gap in court["gaps"]] == [{"start_s", "end_s", "reason"}]
    assert "court_solution_sha256" in outcome["provenance"]
    # The CPU's price, not the GPU's.
    assert (outcome["gpu_seconds"], outcome["usd_per_gpu_hour"]) == (0, 0)
    assert 0 <= outcome["est_cost_usd"] < job.USD_PER_COURT_HOUR / 60

    # Other keys than the run without a court, and all of them name the mapping's version.
    versions = {item["name"]: item["stage_version"] for item in outcome["artifacts"]}
    assert versions.keys() == job.PUBLISHED.keys()
    assert all(config.REGISTRATION_VERSION in version for version in versions.values())
    assert versions.items().isdisjoint((i["name"], i["stage_version"]) for i in plain["artifacts"])

    # What arrived at S3 is what the outcome says it is.
    for item in outcome["artifacts"]:
        [put] = server.sent(f"/staging/job-1/{item['name']}")
        assert len(put.body) == item["bytes"]
        zipped = item["name"] in ("overlay.json", "trajectories.json", "topdown.json")
        assert item["content_encoding"] == put.headers.get("Content-Encoding")
        assert (put.headers.get("Content-Encoding") == "gzip") is zipped
        if zipped:
            content = gzip.decompress(put.body)
            assert len(content) == item["raw_bytes"]
            if item["name"] == "trajectories.json":
                TrajectoriesArtifact.model_validate_json(content)
            elif item["name"] == "topdown.json":
                topdown = json.loads(content)
                assert topdown["court"]["length_ft"] == 85.75 and any(topdown["dots"])

    # The film is not among what stays, whatever its name.
    film = server.video
    assert all(film not in path.read_bytes() for path in game.folder.iterdir())
    assert not list(game.folder.glob("*.mp4"))


def test_mapping_is_billed_at_the_price_of_a_cpu(server, game, monkeypatch):
    monkeypatch.setattr(job, "USD_PER_COURT_HOUR", 1e9)  # the runs take less than a second
    request = server.request(court=seen_from_above())
    assert game.run("process_video", request)["est_cost_usd"] < 1
    assert game.run("map_court", request)["est_cost_usd"] > 1


def test_analyzing_again_with_a_court_on_the_gpu(server, game):
    outcome = game.run("process_video", server.request(court=seen_from_above()))
    assert outcome["gpu_seconds"] > 0 and "court" in outcome
    assert len(outcome["artifacts"]) == 5
    # Mapping it again on a CPU finds these detections: the same settings, device included.
    again = game.run("map_court", server.request(court=seen_from_above()))
    assert "gpu" not in game.calls and FakeDetector.starts == 1
    assert [a["bytes"] for a in again["artifacts"]] == [a["bytes"] for a in outcome["artifacts"]]


def nothing_saved(folder, server):
    for path in folder.iterdir():
        path.unlink()


def cut_off_detections(folder, server):
    path = folder / "detections.jsonl"
    path.write_bytes(path.read_bytes()[:-100])


def another_film(folder, server):
    server.video += b"\0\0\0\x08free"


@pytest.mark.parametrize("change", [nothing_saved, cut_off_detections, another_film])
def test_without_usable_detections_the_gpu_job_takes_over(server, game, change):
    game.run("process_video", server.request())
    change(game.folder, server)
    outcome = game.run("map_court", server.request(court=seen_from_above()))
    assert "gpu" in game.calls and FakeDetector.starts == 2
    assert outcome["gpu_seconds"] > 0 and "court" in outcome


STAGES = ("_detect", "_motion", "_register", "_track", "_postprocess", "_trajectories")


@pytest.mark.parametrize("stopped", STAGES)
def test_the_next_try_goes_on_where_a_job_stopped(server, game, monkeypatch, stopped):
    """As after the time limit: what was finished by then is not done, or paid for, again."""
    ran, trouble = [], [stopped]

    def watch(name, stage):
        def call(*args):
            ran.append(name)
            stage(*args)
            if name in trouble:
                trouble.clear()
                raise RuntimeError("stopped before the stage was marked as complete")

        return call

    for name in STAGES:
        monkeypatch.setattr(pipeline, name, watch(name, getattr(pipeline, name)))
    request = server.request(court=seen_from_above())
    failed = job.run_job(request, job.WEIGHTS_DIR, job.STAGES_DIR)
    assert failed["status"] == "failed" and "stopped before" in failed["error"]
    assert ran == list(STAGES[: STAGES.index(stopped) + 1])

    ran.clear()
    # On a CPU, once the people have been found.
    outcome = game.run("map_court", request)
    assert ran == list(STAGES[STAGES.index(stopped) :])
    assert ("gpu" in game.calls) is (stopped == "_detect")
    assert len(outcome["artifacts"]) == 5


def test_what_a_crash_left_behind_is_cleared(server, game):
    game.folder.mkdir(parents=True)
    leftover = game.folder / ".detections-0123.partial.jsonl"
    leftover.write_text("half")
    # A marker can be saved to the volume before the file it speaks of.
    write_json(game.folder / "detect.complete.json", {"key": "k", "files": {}})
    game.run("process_video", server.request())
    assert not leftover.exists() and FakeDetector.starts == 1


@pytest.mark.parametrize("status", [403, 404])  # S3 says 403 to who may not list the bucket
@pytest.mark.parametrize("stopped", [False, True])
def test_a_game_deleted_while_its_job_runs_leaves_nothing_behind(
    server, game, monkeypatch, stopped, status
):
    """The GPU job that map_court calls goes on for a while after the API deleted the folder."""
    run_pipeline = pipeline.run_pipeline

    def deleted_meanwhile(*args, **kwargs):
        result = run_pipeline(*args, **kwargs)
        assert (game.folder / "detections.jsonl").is_file()
        server.replies[VIDEO] = [status] * 9
        if stopped:
            raise KeyboardInterrupt  # not an Exception, like Modal's InputCancellation
        return result

    monkeypatch.setattr(pipeline, "run_pipeline", deleted_meanwhile)
    another = game.folder.with_name("video-2")
    another.mkdir(parents=True)
    (another / "detections.jsonl").touch()
    with pytest.raises(KeyboardInterrupt) if stopped else nullcontext():
        game.run("map_court", server.request(court=seen_from_above()))
    assert "gpu" in game.calls and game.calls[-1] == "commit"
    assert not game.folder.exists() and another.exists()


@pytest.mark.parametrize("trouble", [500, DROP])
def test_storage_trouble_does_not_delete_the_stages(server, game, monkeypatch, trouble):
    run_pipeline = pipeline.run_pipeline

    def then_trouble(*args, **kwargs):
        server.replies[VIDEO] = [trouble]
        return run_pipeline(*args, **kwargs)

    monkeypatch.setattr(pipeline, "run_pipeline", then_trouble)
    game.run("process_video", server.request())
    assert (game.folder / "detections.jsonl").is_file()


def test_map_court_needs_a_court(server, weights, tmp_path):
    outcome = job.run_job(server.request(), weights.parent, tmp_path, on_gpu=False)
    assert outcome["status"] == "failed" and "without a solved court" in outcome["error"]


def test_old_files_are_deleted_at_the_end_of_a_job(tmp_path):
    day = 24 * 60 * 60
    for name, age in (("old/a", 61), ("old/b", 90), ("mixed/a", 61), ("mixed/b", 59)):
        path = tmp_path / name
        path.parent.mkdir(exist_ok=True)
        path.touch()
        os.utime(path, (time.time() - age * day,) * 2)
    job.delete_old_stages(tmp_path)
    assert [path.name for path in tmp_path.iterdir()] == ["mixed"]
    assert [path.name for path in (tmp_path / "mixed").iterdir()] == ["b"]


# --- check_court ---


@pytest.fixture
def check(server, tmp_path, monkeypatch, capfd):
    """Checks clicks on a one-second film. `solver` holds what the solver was asked and answers."""
    write_video(
        tmp_path / "game.mp4", [np.zeros((96, 128, 3), np.uint8)] * 30, [i / 30 for i in range(30)]
    )
    server.video = (tmp_path / "game.mp4").read_bytes()
    monkeypatch.setattr(decode.time, "sleep", lambda _: None)
    solver = SimpleNamespace(asked=[], answer=(seen_from_above(), []), located=seen_from_above())

    def answer(solved):
        def call(what, images, masks=None):
            solver.asked.append((what, images, masks))
            if isinstance(solver.answer, Exception):
                raise solver.answer
            return getattr(solver, solved)

        return call

    monkeypatch.setattr(court_solve, "solve_court", answer("answer"))
    monkeypatch.setattr(registration, "locate_saved", answer("located"))

    def _check(**request) -> dict:
        link = server.request()["video_url"]
        payload = {"calibration_id": "c-1", "video_url": link, "video_id": "video-1", **request}
        outcome = job.run_check(payload, tmp_path / "stages")
        assert json.loads(json.dumps(outcome, allow_nan=False)) == outcome
        assert outcome["calibration_id"] == "c-1"
        assert outcome.keys() == {
            "calibration_id", "status", "error", "solution", "problems", "preview"
        }  # fmt: skip
        printed = capfd.readouterr()
        assert SIGNATURE not in printed.out + printed.err + json.dumps(outcome)
        assert server.sent(WEBHOOK) == []
        return outcome

    return _check, solver


def clicks(length_ft=None, times=(0.5,)) -> dict:
    return {
        "level": "hs",
        "length_ft": length_ft,
        "image_size": COURT_SIZE,
        "keyframes": [{"timestamp_s": time, "landmarks": {"center": [64, 48]}} for time in times],
    }


def test_clicks_become_a_solved_court(check, tmp_path):
    check, solver = check
    outcome = check(clicks=clicks())
    assert (outcome["status"], outcome["error"], outcome["problems"]) == ("solved", None, [])
    assert outcome["solution"] == seen_from_above().model_dump(mode="json")
    [preview] = outcome["preview"]
    assert preview["timestamp_s"] == 0 and len(preview["lines"]) > 5
    [(_, images, masks)] = solver.asked
    assert images[0.5].shape == (96, 128, 3) and masks is None

    # Once the game was analyzed, people are hidden from the solver.
    (tmp_path / "stages" / "video-1").mkdir(parents=True)
    saved = {"frame_index": 15, "timestamp_s": 0.5, "detections": [[10, 10, 20, 40, 0.9, 0]]}
    (tmp_path / "stages" / "video-1" / "detections.jsonl").write_text(json.dumps(saved) + "\n")
    check(clicks=clicks())
    assert solver.asked[1][2][0.5][20, 15] == 0


def test_clicks_that_do_not_fit(check):
    check, solver = check
    solver.answer = (None, [CourtProblem(code="landmark_misplaced", landmarks=["center"])])
    outcome = check(clicks=clicks())
    assert (outcome["status"], outcome["solution"], outcome["error"]) == ("rejected", None, None)
    assert outcome["problems"][0]["code"] == "landmark_misplaced"
    outcome = check(clicks=clicks(times=(0.5, 60)))
    assert outcome["status"] == "rejected"
    assert [p["code"] for p in outcome["problems"]] == ["frame_not_found"]
    # Clicked in pictures of another size, so the points would be in the wrong places.
    outcome = check(clicks={**clicks(), "image_size": [2 * side for side in COURT_SIZE]})
    assert [p["code"] for p in outcome["problems"]] == ["frame_not_found"]
    assert len(solver.asked) == 1


@pytest.mark.parametrize(
    ("typed", "source", "used"),
    [(None, "measured", 85.75), (None, "standard", None), (86.0, "measured", 86.0)],
)
def test_a_saved_court_fills_in_the_length_of_new_clicks(check, typed, source, used):
    check, solver = check
    court = seen_from_above(length_ft=85.75)
    saved = court.model_copy(
        update={"court": court.court.model_copy(update={"length_source": source})}
    )
    # The solver calls every length that it is given "given".
    given = court.court.model_copy(update={"length_source": "given"})
    solver.answer = (court.model_copy(update={"court": given}), [])
    outcome = check(clicks=clicks(typed), saved=saved.model_dump(mode="json"))
    assert solver.asked[0][0].length_ft == used
    expected = "measured" if used == 85.75 else "given"
    assert outcome["solution"]["court"]["length_source"] == expected


def test_a_saved_court_is_looked_for_all_over_the_film(check):
    check, solver = check
    saved = seen_from_above().model_dump(mode="json")
    assert check(saved=saved)["status"] == "solved"
    [(_, images, _)] = solver.asked
    assert len(images) == job.SAVED_COURT_PICTURES
    assert min(images) < 0.1 and max(images) > 0.9
    solver.located = None
    outcome = check(saved=saved)
    assert outcome["status"] == "rejected"
    assert [p["code"] for p in outcome["problems"]] == ["saved_court_not_found"]
    other_size = seen_from_above(size=(1920, 1080)).model_dump(mode="json")
    assert check(saved=other_size)["problems"][0]["code"] == "saved_court_not_found"


def test_a_check_that_fails_says_why_and_never_raises(check, server):
    check, solver = check
    for request, message in (
        ({}, "Neither clicks nor a saved court"),
        ({"clicks": clicks(), "video_url": "ftp://do-not-leak"}, "video_url"),
        ({"clicks": {**clicks(), "level": "college"}}, "level"),
    ):
        outcome = check(**request)
        assert outcome["status"] == "failed" and message in outcome["error"]
    solver.answer = RuntimeError("singular matrix")
    assert check(clicks=clicks())["error"] == "RuntimeError: singular matrix"
    server.replies[VIDEO] = [403]
    assert "403" in check(clicks=clicks())["error"]
    server.video = garbage(server.video)
    assert check(clicks=clicks())["error"].startswith("Unreadable video: ")
