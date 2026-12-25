"""The GPU job, against a local server that plays both S3 and the API's webhook.

Most tests replace run_pipeline with a fake that writes a small tracks.json. The last ones run
the real pipeline on a synthetic clip and replace only the detector. No footage or weights.
"""

import gzip
import hashlib
import hmac
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from types import SimpleNamespace
from typing import NamedTuple
from urllib.parse import urlsplit

import numpy as np
import pytest

from tracking import config, pipeline
from tracking.artifacts import write_json
from tracking.overlay import build_overlay
from tracking.remote import job
from tracking.schemas import UnreadableVideo
from tracking.tests.test_decode import garbage, only_sound, without_index
from tracking.tests.test_overlay import SPANS, artifact, write_tracks
from tracking.tests.test_pipeline import FakeDetector, write_video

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
    """Answers 200, after going through the failures listed in `replies` for that path."""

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
                if status != 200:
                    content = f"<SignatureProvided>{SIGNATURE}</SignatureProvided>".encode()
                self.send_response(status)
                self.send_header("Content-Length", str(len(content)))
                self.end_headers()
                self.wfile.write(content[: len(content) // 2] if reply == CUT else content)

            do_GET = do_PUT = do_POST = answer

            def log_message(self, *_):
                pass

        self.http = ThreadingHTTPServer(("127.0.0.1", 0), Handler)

    def request(self, *names: str) -> dict:
        """What the API asks for: these files, or all of them."""
        base = f"http://127.0.0.1:{self.http.server_port}"
        signed = f"?X-Amz-Signature={SIGNATURE}"
        return {
            "job_id": "job-1",
            "video_id": "video-1",
            "video_url": base + VIDEO + signed,
            "uploads": {
                name: {
                    "url": f"{base}/staging/job-1/{name}{signed}",
                    "headers": dict(HEADERS[name]),
                }
                for name in names or HEADERS
            },
            "callback_url": base + WEBHOOK,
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
        output.mkdir(parents=True)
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
def run(server, weights, tracker, capsys):
    """Runs the job and checks what must hold however it ends."""

    def _run(request: dict, webhook_works: bool = True, readable: bool = True) -> dict:
        outcome = job.run_job(request, weights.parent, device="cpu")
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
    ],
)
def test_a_bad_request_is_reported_before_any_work(server, run, tracker, change, message):
    request = server.request()
    change(request)
    outcome = run(request)
    assert outcome["status"] == "failed" and message in outcome["error"]
    assert (outcome["job_id"], outcome["video_id"]) == ("job-1", "video-1")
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


def test_a_volume_that_cannot_refresh_is_not_fatal(server, monkeypatch):
    """run_job still runs, so whatever comes of it (no weights, here) is reported."""

    def reload():
        raise RuntimeError("there are open files preventing the operation")

    monkeypatch.setattr(job, "weights_volume", SimpleNamespace(reload=reload))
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
    job.process_local_video(clip, weights, tmp_path / "work", device="cpu", max_seconds=5)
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
    outcome, files = job.process_local_video(clip, weights, tmp_path / "work", device="cpu")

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
