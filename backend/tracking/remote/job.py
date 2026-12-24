"""Production GPU job: one uploaded video in, versioned artifacts out.

Deploy from backend/ (CD runs exactly this):

    modal deploy -m tracking.remote.job --env main

The API spawns ``process_video`` via
``modal.Function.from_name("nextup-player-inference", "process_video")`` with a
request shaped like ``JobRequest``. The job holds no storage credentials:

1. It downloads the source video through a presigned GET.
2. It runs ``run_pipeline`` with production defaults (no annotated preview) and
   builds the overlay-1 file (tracking/overlay.py).
3. It uploads each requested artifact through its presigned PUT into the job's
   staging prefix, sending exactly the headers the API signed.
4. It reports the outcome: each artifact's ``stage`` and ``stage_version``
   (read from tracking/config.py when the job runs), per-stage seconds, GPU
   seconds and an estimated cost. The API copies the staged files to
   ``videos/{video_id}/{stage}/{stage_version}/{name}`` and writes Artifact rows.

The outcome travels two ways, and the API applies it idempotently from either:
a webhook POST to ``callback_url`` signed with HMAC-SHA256 over the raw body (key:
``NEXTUP_WEBHOOK_SECRET`` from the Modal Secret ``nextup-webhook``; header
``X-Nextup-Signature: sha256=<hex>``), and the function's return value, which the
API reads with ``modal.FunctionCall.from_id(call_id).get(timeout=0)`` when the job
is polled. Pipeline errors are returned as ``status="failed"`` rather than raised,
so both paths carry the same message.

Weights: the promoted ``player-detector`` in tracking/weights_registry.json, read
from the ``nextup-weights`` volume as ``<sha256>.pt`` (the name remote/infer.py
uploads it under). Upload it once with infer.py or ``modal volume put``.
"""

import hashlib
import hmac
import json
import os
import shutil
import time
import traceback
import urllib.error
import urllib.request
from pathlib import Path
from tempfile import TemporaryDirectory

import modal
from pydantic import BaseModel, ConfigDict, Field

from tracking.remote.app import app, image, weights_volume

# Modal's on-demand L4 list price; the estimate covers GPU seconds only. CPU and
# memory are billed separately and are small next to the GPU.
L4_USD_PER_HOUR = 0.80
WEBHOOK_SECRET_NAME = "nextup-webhook"
WEBHOOK_SECRET_ENV = "NEXTUP_WEBHOOK_SECRET"
SIGNATURE_HEADER = "X-Nextup-Signature"
# A full game at 60 fps runs for hours; the presigned URLs the API issues must
# outlive this plus any queueing.
JOB_TIMEOUT_S = 8 * 60 * 60
# Caps concurrent GPU containers so a burst of uploads cannot run up the bill.
MAX_CONTAINERS = 2
PLAYER_ROLE = "player-detector"
REGISTRY_FILE = Path(__file__).resolve().parents[1] / "weights_registry.json"
_CHUNK = 8 * 1024 * 1024
_ATTEMPTS = 3

# Artifact name -> (stage, artifact type). The API requests a subset by name.
PUBLISHED = {
    "tracks.json": ("postprocess", "tracks"),
    "tracking_summary.json": ("postprocess", "tracking_summary"),
    "overlay.json": ("overlay", "overlay"),
}


class Upload(BaseModel):
    model_config = ConfigDict(extra="forbid")
    url: str
    # Sent verbatim: they are part of the presigned signature.
    headers: dict[str, str] = Field(default_factory=dict)


class JobRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    job_id: str
    video_id: str
    video_url: str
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
    return round(gpu_seconds / 3600 * L4_USD_PER_HOUR, 4)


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
    from tracking.overlay import write_overlay
    from tracking.pipeline import run_pipeline

    pipeline_dir = work_dir / "pipeline"
    result = run_pipeline(
        video,
        weights,
        pipeline_dir,
        DetectorConfig(device=device),
        decode_config=DecodeConfig(max_seconds=max_seconds),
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
            "content_encoding": "gzip" if name == "overlay.json" else None,
            **({"raw_bytes": overlay_stats["raw_bytes"]} if name == "overlay.json" else {}),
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
        "video": {**video_info["video"], "frames": video_info["frame_count"]},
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
        except (urllib.error.URLError, TimeoutError, ConnectionError) as exc:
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
    body = json.dumps(outcome, allow_nan=False).encode()
    request = urllib.request.Request(
        callback_url,
        data=body,
        method="POST",
        headers={"Content-Type": "application/json", SIGNATURE_HEADER: sign(body, secret)},
    )
    try:
        _retry(lambda: urllib.request.urlopen(request, timeout=30).read(), "Webhook")
    except Exception as exc:  # noqa: BLE001 - the return value still carries the outcome.
        print(f"Webhook not delivered ({exc}); the API will reconcile on poll.", flush=True)


def run_job(request: JobRequest, weights_dir: Path, *, device: str = "0") -> dict:
    """Download, process, upload, notify. Never raises for pipeline errors."""
    started = time.perf_counter()
    outcome: dict = {"job_id": request.job_id, "video_id": request.video_id}
    stage_seconds: dict[str, float] = {}
    try:
        unknown = sorted(set(request.uploads) - set(PUBLISHED))
        if unknown:
            raise ValueError(f"This job cannot produce {unknown}; redeploy tracking.remote.job")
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
            for artifact in result.pop("artifacts"):
                upload = request.uploads.get(artifact["name"])
                if upload is None:
                    continue  # The API did not ask for it.
                signed_gzip = upload.headers.get("Content-Encoding") == "gzip"
                if signed_gzip != (artifact["content_encoding"] == "gzip"):
                    raise ValueError(f"API and job disagree on {artifact['name']}'s encoding")
                _upload(upload, files[artifact["name"]])
                published.append(artifact)
            stage_seconds["upload"] = round(time.perf_counter() - step, 3)
            missing = sorted(set(request.uploads) - {a["name"] for a in published})
            if missing:
                raise RuntimeError(f"Requested artifacts were not produced: {missing}")
        outcome.update(status="succeeded", error=None, artifacts=published, **result)
    except Exception as exc:  # noqa: BLE001 - every failure becomes a reported outcome.
        traceback.print_exc()
        outcome.update(status="failed", error=f"{type(exc).__name__}: {exc}"[:2000])
    gpu_seconds = round(time.perf_counter() - started, 3)
    outcome.update(
        stage_seconds=stage_seconds,
        gpu_seconds=gpu_seconds,
        est_cost_usd=estimate_cost_usd(gpu_seconds),
        usd_per_gpu_hour=L4_USD_PER_HOUR,
    )
    _notify(request.callback_url, outcome)
    return outcome


job_image = image.add_local_file(REGISTRY_FILE, "/root/tracking/weights_registry.json")


@app.function(
    image=job_image,
    gpu="L4",
    cpu=4.0,
    memory=16 * 1024,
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
    weights_volume.reload()
    return run_job(JobRequest.model_validate(request), Path("/weights"))
