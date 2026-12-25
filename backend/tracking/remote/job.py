"""Production GPU job: one uploaded video in, versioned artifacts out.

Deploy from backend/ (CD runs exactly this):

    modal deploy -m tracking.remote.job --env main

The API spawns ``process_video`` via
``modal.Function.from_name("nextup-player-inference", "process_video")`` with a
request shaped like ``JobRequest``. The job holds no storage credentials:

1. It downloads the source video through a presigned GET.
2. It runs ``run_pipeline`` with production defaults (no annotated preview) and
   builds the overlay-1 file (tracking/overlay.py). Film faster than 45 fps is
   analyzed every second frame.
3. It uploads each requested artifact through its presigned PUT into the job's
   staging prefix, sending exactly the headers the API signed.
4. It reports the outcome. The API copies the staged files to
   ``videos/{video_id}/{stage}/{stage_version}/{name}`` and writes Artifact rows.

The outcome is plain JSON. Every outcome has:

    job_id, video_id    from the request
    status, error       "succeeded" and null, or "failed" and what went wrong. If the film
                        itself is the problem, error starts with "Unreadable video: ":
                        another try can't work, another file can
    stage_seconds       {stage: seconds} for each stage that finished
    gpu_seconds, est_cost_usd, usd_per_gpu_hour
                        how long the job held its GPU, and what that cost at a price per
                        hour that includes the CPU cores and memory it holds with it

A successful one also has:

    pipeline_version    the version of every stage, joined
    artifacts           [{name, stage, stage_version, type, bytes, content_encoding}], and
                        raw_bytes for the compressed overlay; stage_version is read from
                        tracking/config.py when the job runs
    tracks              [{track_id, role, start_s, end_s}], sorted by track_id
    video               {width, height, fps, timestamp_origin, frames, duration_s}: the size
                        is that of the upright picture, fps is the source's, frames counts
                        the analyzed ones, and duration_s is the length of film they cover
    counts, provenance  totals; the versions and checksums behind the result

Times are the film's own, as a browser's video.currentTime counts them, in seconds rounded to
ms. A film can start later than 0, so a track can end after duration_s.

The outcome travels two ways, and the API applies it idempotently from either:
a webhook POST to ``callback_url`` signed with HMAC-SHA256 over the raw body (key:
``NEXTUP_WEBHOOK_SECRET`` from the Modal Secret ``nextup-webhook``; header
``X-Nextup-Signature: sha256=<hex>``), and the function's return value, which the
API reads with ``modal.FunctionCall.from_id(call_id).get(timeout=0)`` when the job
is polled. Every failure, a bad request included, is returned as ``status="failed"``
rather than raised, so both paths carry the same message.

Weights: the promoted ``player-detector`` in tracking/weights_registry.json, read
from the ``nextup-weights`` volume as ``<sha256>.pt`` (the name remote/infer.py
uploads it under). Upload it once with infer.py or ``modal volume put``.
"""

import hashlib
import hmac
import http.client
import json
import os
import shutil
import time
import traceback
import urllib.error
import urllib.request
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Annotated

import modal
from pydantic import BaseModel, ConfigDict, Field

from tracking.remote.app import app, image, weights_volume
from tracking.schemas import UnreadableVideo

# What the job requests from Modal, and is billed for while it runs, used or not.
GPU = "L4"
CPU_CORES = 4.0
MEMORY_GIB = 16
# List prices per second, from https://modal.com/pricing on 2026-12-24. Modal also bills the
# container's load time, its idle seconds at the end and any use above the request; the
# estimate leaves those out.
GPU_USD = {"L4": 0.000206}
CORE_USD = 0.0000131
GIB_USD = 0.00000222
USD_PER_GPU_HOUR = 3600 * (GPU_USD[GPU] + CPU_CORES * CORE_USD + MEMORY_GIB * GIB_USD)
# How the error starts when the film itself is the problem. The API looks for it, to tell the
# coach to send another file instead of trying again.
UNREADABLE = "Unreadable video"
WEBHOOK_SECRET_NAME = "nextup-webhook"
WEBHOOK_SECRET_ENV = "NEXTUP_WEBHOOK_SECRET"
SIGNATURE_HEADER = "X-Nextup-Signature"
# A full game can run for hours; the presigned URLs the API issues must outlive
# this plus any queueing.
JOB_TIMEOUT_S = 8 * 60 * 60
# Caps concurrent GPU containers so a burst of uploads cannot run up the bill.
MAX_CONTAINERS = 2
PLAYER_ROLE = "player-detector"
REGISTRY_FILE = Path(__file__).resolve().parents[1] / "weights_registry.json"
# The tracker is tuned for about 30 fps, so on faster film every second frame is enough, and
# halves the GPU's work. Changing this changes the results: bump DECODE_VERSION with it.
MAX_FULL_RATE_FPS = 45
_CHUNK = 8 * 1024 * 1024
_ATTEMPTS = 3

# Artifact name -> (stage, artifact type). The API requests a subset by name.
PUBLISHED = {
    "tracks.json": ("postprocess", "tracks"),
    "tracking_summary.json": ("postprocess", "tracking_summary"),
    "overlay.json": ("overlay", "overlay"),
}
# The one file stored compressed; the API signs Content-Encoding: gzip into its link.
GZIPPED = "overlay.json"

# A presigned URL is a credential until it expires, and urllib quotes a malformed one in its
# error. So links are checked with the request, whose errors leave the input out.
Link = Annotated[str, Field(pattern=r"^https?://[!-~]+$")]


class Upload(BaseModel):
    model_config = ConfigDict(extra="forbid")
    url: Link
    # Sent verbatim: they are part of the presigned signature. Without a Content-Type,
    # urllib would send one of its own.
    headers: dict[str, str] = Field(default_factory=dict)


class JobRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", hide_input_in_errors=True)
    job_id: str
    video_id: str
    video_url: Link
    uploads: dict[str, Upload]
    callback_url: str | None = None
    # Testing only: process the first N seconds. Production sends None.
    max_seconds: float | None = Field(default=None, gt=0)


def stage_versions() -> dict[str, str]:
    """Version segment of each published stage's storage key.

    A stage's output depends on every stage before it, so its version names the
    whole chain; bumping any upstream version moves downstream outputs to new keys
    instead of overwriting them.
    """
    from tracking import config
    from tracking.overlay import OVERLAY_SCHEMA_VERSION

    chain = (
        f"{config.DECODE_VERSION}.{config.DETECT_VERSION}"
        f".{config.TRACK_VERSION}.{config.POSTPROCESS_VERSION}"
    )
    return {"postprocess": chain, "overlay": f"{chain}.{OVERLAY_SCHEMA_VERSION}"}


def estimate_cost_usd(gpu_seconds: float) -> float:
    return round(gpu_seconds / 3600 * USD_PER_GPU_HOUR, 4)


def sign(body: bytes, secret: str) -> str:
    return "sha256=" + hmac.new(secret.encode(), body, hashlib.sha256).hexdigest()


def promoted_weights_name() -> str:
    from tracking.registry import load_registry

    record = load_registry(REGISTRY_FILE).promoted(PLAYER_ROLE)
    if record is None:
        raise RuntimeError(f"No promoted {PLAYER_ROLE} in weights_registry.json")
    return f"{record.sha256}.pt"


def process_local_video(
    video: Path,
    weights: Path,
    work_dir: Path,
    *,
    device: str,
    max_seconds: float | None = None,
) -> tuple[dict, dict[str, Path]]:
    """Run the pipeline and build the overlay; no network.

    Returns the outcome fields that do not depend on uploads, and the local file
    for each name in PUBLISHED. overlay.json is written gzip-compressed.
    """
    from tracking.config import DecodeConfig, DetectorConfig
    from tracking.decode import VideoReader
    from tracking.overlay import write_overlay
    from tracking.pipeline import run_pipeline

    # MP4 and MOV files report their real average rate, so phone film that says 60 fps but
    # holds fewer frames is judged by the frames it has.
    with VideoReader(video, DecodeConfig()) as reader:
        fps = reader.metadata.fps
    stride = 2 if fps > MAX_FULL_RATE_FPS else 1
    pipeline_dir = work_dir / "pipeline"
    result = run_pipeline(
        video,
        weights,
        pipeline_dir,
        DetectorConfig(device=device),
        decode_config=DecodeConfig(stride=stride, max_seconds=max_seconds),
        preview=False,
    )
    started = time.perf_counter()
    overlay_path = work_dir / "overlay.json.gz"
    overlay_stats = write_overlay(Path(result["tracks"]), overlay_path, compress=True)
    overlay_seconds = time.perf_counter() - started
    files = {
        "tracks.json": Path(result["tracks"]),
        "tracking_summary.json": Path(result["tracking_summary"]),
        "overlay.json": overlay_path,
    }
    video_info = json.loads((pipeline_dir / "video.json").read_text(encoding="utf-8"))
    versions = stage_versions()
    artifacts = [
        {
            "name": name,
            "stage": PUBLISHED[name][0],
            "stage_version": versions[PUBLISHED[name][0]],
            "type": PUBLISHED[name][1],
            "bytes": path.stat().st_size,
            "content_encoding": "gzip" if name == GZIPPED else None,
            **({"raw_bytes": overlay_stats["raw_bytes"]} if name == GZIPPED else {}),
        }
        for name, path in files.items()
    ]
    outcome = {
        "pipeline_version": versions["overlay"],
        "artifacts": artifacts,
        "stage_seconds": {
            **{
                stage: round(result[key], 3)
                for stage, key in (
                    ("detect", "detection_seconds"),
                    ("track", "tracking_seconds"),
                    ("postprocess", "postprocess_and_preview_seconds"),
                )
                if isinstance(result.get(key), (int, float))
            },
            "overlay": round(overlay_seconds, 3),
        },
        "tracks": overlay_stats["track_spans"],
        "video": {
            **video_info["video"],
            "frames": video_info["frame_count"],
            # The last analyzed frame stands for the film up to where the next would be.
            "duration_s": round(overlay_stats["span_s"] + stride / fps, 3),
        },
        "counts": {
            "detections": result.get("detections"),
            "overlay_boxes": overlay_stats["boxes"],
            "tracks": overlay_stats["tracks"],
        },
        "provenance": {
            key: value
            for key, value in result.get("provenance", {}).items()
            if key.endswith(("_version", "_sha256"))
        },
    }
    return outcome, files


def _retry(action, what: str):
    for attempt in range(1, _ATTEMPTS + 1):
        try:
            return action()
        # Timeouts, resets and TLS errors are OSErrors; a garbled answer is an HTTPException.
        except (OSError, http.client.HTTPException) as exc:
            # Never include the URL: a presigned URL is a credential until it expires.
            client_error = isinstance(exc, urllib.error.HTTPError) and exc.code < 500
            if client_error or attempt == _ATTEMPTS:
                raise RuntimeError(f"{what} failed after {attempt} attempts: {exc}") from None
            print(f"{what} failed ({exc}); retrying", flush=True)
            time.sleep(2**attempt)


def _download(url: str, target: Path):
    def fetch():
        with urllib.request.urlopen(url, timeout=60) as response, target.open("wb") as out:
            shutil.copyfileobj(response, out, _CHUNK)
            # A dropped connection only ends the body early. Unnoticed, the job would call the
            # coach's video corrupt instead of downloading it again.
            expected = response.headers.get("Content-Length")
            if expected and out.tell() != int(expected):
                raise ConnectionError(f"got {out.tell()} of {expected} bytes")

    _retry(fetch, "Video download")


def _upload(upload: Upload, path: Path):
    def put():
        with path.open("rb") as body:
            request = urllib.request.Request(
                upload.url,
                data=body,
                method="PUT",
                headers={**upload.headers, "Content-Length": str(path.stat().st_size)},
            )
            with urllib.request.urlopen(request, timeout=300) as response:
                response.read()

    _retry(put, f"Upload of {path.name}")


def _notify(callback_url: str | None, outcome: dict):
    secret = os.environ.get(WEBHOOK_SECRET_ENV)
    if not callback_url or not secret:
        print("No webhook configured; the API will read the result when it polls.", flush=True)
        return
    try:
        body = json.dumps(outcome, allow_nan=False).encode()
        request = urllib.request.Request(
            callback_url,
            data=body,
            method="POST",
            headers={"Content-Type": "application/json", SIGNATURE_HEADER: sign(body, secret)},
        )
        _retry(lambda: urllib.request.urlopen(request, timeout=30).read(), "Webhook")
    except Exception as exc:  # noqa: BLE001 - the return value still carries the outcome.
        print(f"Webhook not delivered ({exc}); the API will reconcile on poll.", flush=True)


def run_job(payload: dict, weights_dir: Path, *, device: str = "0") -> dict:
    """Check the request, download, process, upload, notify. Failures are returned, not raised."""
    started = time.perf_counter()
    # Read before the request is checked, so that a bad one is reported like any other failure.
    outcome: dict = {"job_id": payload.get("job_id"), "video_id": payload.get("video_id")}
    stage_seconds: dict[str, float] = {}
    try:
        request = JobRequest.model_validate(payload)
        unknown = sorted(set(request.uploads) - set(PUBLISHED))
        if unknown:
            raise ValueError(f"This job cannot produce {unknown}; redeploy tracking.remote.job")
        for name, upload in request.uploads.items():
            if (upload.headers.get("Content-Encoding") == "gzip") != (name == GZIPPED):
                raise ValueError(f"API and job disagree on {name}'s encoding")
        weights = weights_dir / promoted_weights_name()
        if not weights.is_file():
            raise FileNotFoundError(
                f"Weights {weights.name} are not in the nextup-weights volume; upload them "
                "with tracking.remote.infer or `modal volume put`"
            )
        with TemporaryDirectory(prefix="nextup-job-") as temporary:
            work_dir = Path(temporary)
            video = work_dir / "source"
            step = time.perf_counter()
            _download(request.video_url, video)
            stage_seconds["download"] = round(time.perf_counter() - step, 3)
            print(f"Downloaded {video.stat().st_size / 1e6:.1f} MB", flush=True)
            result, files = process_local_video(
                video, weights, work_dir, device=device, max_seconds=request.max_seconds
            )
            stage_seconds.update(result.pop("stage_seconds"))
            step = time.perf_counter()
            published = []
            # Smallest first: S3 may refuse a large file by hanging up on it, which hides the
            # reason. If it refuses all of this job's links, the small file brings the answer.
            for artifact in sorted(result.pop("artifacts"), key=lambda item: item["bytes"]):
                upload = request.uploads.get(artifact["name"])
                if upload is None:
                    continue  # The API did not ask for it.
                _upload(upload, files[artifact["name"]])
                published.append(artifact)
            stage_seconds["upload"] = round(time.perf_counter() - step, 3)
            missing = sorted(set(request.uploads) - {a["name"] for a in published})
            if missing:
                raise RuntimeError(f"Requested artifacts were not produced: {missing}")
        outcome.update(status="succeeded", error=None, artifacts=published, **result)
    except Exception as exc:  # noqa: BLE001 - every failure becomes a reported outcome.
        traceback.print_exc()
        kind = UNREADABLE if isinstance(exc, UnreadableVideo) else type(exc).__name__
        outcome.update(status="failed", error=f"{kind}: {exc}"[:2000])
    gpu_seconds = round(time.perf_counter() - started, 3)
    outcome.update(
        stage_seconds=stage_seconds,
        gpu_seconds=gpu_seconds,
        est_cost_usd=estimate_cost_usd(gpu_seconds),
        usd_per_gpu_hour=round(USD_PER_GPU_HOUR, 4),
    )
    _notify(payload.get("callback_url"), outcome)
    return outcome


job_image = image.add_local_file(REGISTRY_FILE, "/root/tracking/weights_registry.json")


@app.function(
    image=job_image,
    gpu=GPU,
    cpu=CPU_CORES,
    memory=MEMORY_GIB * 1024,
    timeout=JOB_TIMEOUT_S,
    max_containers=MAX_CONTAINERS,
    scaledown_window=10,
    volumes={"/weights": weights_volume},
    secrets=[modal.Secret.from_name(WEBHOOK_SECRET_NAME, required_keys=[WEBHOOK_SECRET_ENV])],
    # The image already carries tracking/*.py; the default would also mount
    # tracking/runs and tracking/weights (hundreds of MB) on every deploy.
    include_source=False,
)
def process_video(request: dict) -> dict:
    try:
        weights_volume.reload()  # Shows weights uploaded since this container started.
    except Exception as exc:  # noqa: BLE001 - run_job reports the weights if they are missing.
        print(f"Weights volume not refreshed: {exc}", flush=True)
    return run_job(request, Path("/weights"))
