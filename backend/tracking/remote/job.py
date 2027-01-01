"""Production jobs: one uploaded video in, versioned artifacts out.

Deploy from backend/ (CD runs exactly this):

    modal deploy -m tracking.remote.job --env main

Three functions, which the API spawns via
``modal.Function.from_name("nextup-player-inference", <name>)``:

    process_video   GPU. Finds and tracks people; with a solved court it also maps every
                    frame and places everybody on the court.
    map_court       CPU. The same request and outcome, for a game whose detections were saved
                    by process_video. If they are gone, it hands the request to process_video.
    check_court     CPU, about a minute. Clicks on court landmarks in, solved court out.

The first two take a request shaped like ``JobRequest``. They hold no storage credentials:

1. It downloads the source video through a presigned GET.
2. It runs ``run_pipeline`` with production defaults (no annotated preview) and
   builds the overlay-1 file (tracking/overlay.py). Film faster than 45 fps is
   analyzed every second frame. The pipeline works in ``/<video_id>/`` on the
   ``nextup-stages`` volume, so a later job reuses the stages that didn't change.
   The film itself never goes there. Files older than 60 days are deleted.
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
                        hour that includes the CPU cores and memory it holds with it. For
                        map_court the cost is that of its CPU and memory, the others are 0

A successful one also has:

    pipeline_version    the version of every stage, joined
    artifacts           [{name, stage, stage_version, type, bytes, content_encoding}], and
                        raw_bytes for the compressed ones; stage_version is read from
                        tracking/config.py when the job runs
    tracks              [{track_id, role, start_s, end_s}], sorted by track_id
    video               {width, height, fps, timestamp_origin, frames, duration_s}: the size
                        is that of the upright picture, fps is the source's, frames counts
                        the analyzed ones, and duration_s is the length of film they cover
    counts, provenance  totals; the versions and checksums behind the result
    court               only with a court: {mapped_fraction, length_ft, length_source,
                        gaps: [{start_s, end_s, reason}]}

Times are the film's own, as a browser's video.currentTime counts them, in seconds rounded to
ms. A film can start later than 0, so a track can end after duration_s.

The outcome travels two ways, and the API applies it idempotently from either:
a webhook POST to ``callback_url`` signed with HMAC-SHA256 over the raw body (key:
``NEXTUP_WEBHOOK_SECRET`` from the Modal Secret ``nextup-webhook``; header
``X-Nextup-Signature: sha256=<hex>``), and the function's return value, which the
API reads with ``modal.FunctionCall.from_id(call_id).get(timeout=0)`` when the job
is polled. Every failure, a bad request included, is returned as ``status="failed"``
rather than raised, so both paths carry the same message. check_court sends no
webhook; ``CheckRequest`` and ``run_check`` describe what goes in and out.

Weights: the promoted ``player-detector`` in tracking/weights_registry.json, read
from the ``nextup-weights`` volume as ``<sha256>.pt`` (the name remote/infer.py
uploads it under). Upload it once with infer.py or ``modal volume put``.
"""

import gzip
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

from tracking.remote.app import app, image, stages_volume, weights_volume
from tracking.schemas import CourtClicks, CourtProblem, CourtSolution, UnreadableVideo

# What the GPU job requests from Modal, and is billed for while it runs, used or not.
GPU = "L4"
CPU_CORES = 4.0
MEMORY_GIB = 16
# The same for map_court and check_court.
COURT_CPU_CORES = 4.0
COURT_MEMORY_GIB = 8
# List prices per second, from https://modal.com/pricing on 2026-12-24. Modal also bills the
# container's load time, its idle seconds at the end and any use above the request; the
# estimate leaves those out.
GPU_USD = {"L4": 0.000206}
CORE_USD = 0.0000131
GIB_USD = 0.00000222
USD_PER_GPU_HOUR = 3600 * (GPU_USD[GPU] + CPU_CORES * CORE_USD + MEMORY_GIB * GIB_USD)
USD_PER_COURT_HOUR = 3600 * (COURT_CPU_CORES * CORE_USD + COURT_MEMORY_GIB * GIB_USD)
# How the error starts when the film itself is the problem. The API looks for it, to tell the
# coach to send another file instead of trying again.
UNREADABLE = "Unreadable video"
WEBHOOK_SECRET_NAME = "nextup-webhook"
WEBHOOK_SECRET_ENV = "NEXTUP_WEBHOOK_SECRET"
SIGNATURE_HEADER = "X-Nextup-Signature"
# A full game can run for hours; the presigned URLs the API issues must outlive
# this plus any queueing. With a court and nothing saved yet, 2.5 h of film took a laptop's
# cores 4 to 7 h, and Modal's may be slower. A job that hangs costs 12 * USD_PER_GPU_HOUR, $12.70.
# One that is stopped has saved its finished stages, and the next try goes on from there.
JOB_TIMEOUT_S = 12 * 60 * 60
# map_court may have to wait for a GPU and then for all of process_video. At most $4.04.
MAP_TIMEOUT_S = 16 * 60 * 60
# Seconds for one picture, but 6 minutes on a laptop for 8 of them and a wrong length typed in.
CHECK_TIMEOUT_S = 20 * 60
# Caps concurrent GPU containers so a burst of uploads cannot run up the bill.
MAX_CONTAINERS = 2
MAX_COURT_CONTAINERS = 4
WEIGHTS_DIR = Path("/weights")
STAGES_DIR = Path("/stages")
KEEP_STAGES_S = 60 * 24 * 60 * 60
# How many pictures of a new game a saved court is looked for in.
SAVED_COURT_PICTURES = 12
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
    "trajectories.json": ("trajectories", "trajectories"),
    "topdown.json": ("topdown", "topdown"),
}
# Those that need a solved court in the request.
COURT_FILES = ("trajectories.json", "topdown.json")
# Stored compressed; the API signs Content-Encoding: gzip into their links.
GZIPPED = {"overlay.json", *COURT_FILES}

# A presigned URL is a credential until it expires, and urllib quotes a malformed one in its
# error. So links are checked with the request, whose errors leave the input out.
Link = Annotated[str, Field(pattern=r"^https?://[!-~]+$")]
# Also the name of the video's folder on the stages volume.
VideoId = Annotated[str, Field(pattern=r"^[A-Za-z0-9-]+$")]


class Upload(BaseModel):
    model_config = ConfigDict(extra="forbid")
    url: Link
    # Sent verbatim: they are part of the presigned signature. Without a Content-Type,
    # urllib would send one of its own.
    headers: dict[str, str] = Field(default_factory=dict)


class JobRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", hide_input_in_errors=True)
    job_id: str
    video_id: VideoId
    video_url: Link
    uploads: dict[str, Upload]
    callback_url: str | None = None
    # Without it nobody is placed on a court, and the result is that of a game before M4.
    court: CourtSolution | None = None
    # Testing only: process the first N seconds. Production sends None.
    max_seconds: float | None = Field(default=None, gt=0)


class CheckRequest(BaseModel):
    """Clicks to solve, or a saved court to find in this film. With both, the clicks count, and
    the saved court only tells how long the court is."""

    model_config = ConfigDict(extra="forbid", hide_input_in_errors=True)
    calibration_id: str
    video_url: Link
    # Finds the detections saved for this video, to hide people from the solver.
    video_id: VideoId | None = None
    clicks: CourtClicks | None = None
    saved: CourtSolution | None = None


def stage_versions(court: bool = False) -> dict[str, str]:
    """Version segment of each published stage's storage key.

    A stage's output depends on every stage before it, so its version names the
    whole chain; bumping any upstream version moves downstream outputs to new keys
    instead of overwriting them. With a court that includes its mapping: people outside
    the lines aren't tracked then.
    """
    from tracking import config
    from tracking.overlay import OVERLAY_SCHEMA_VERSION

    mapping = f".{config.MOTION_VERSION}.{config.REGISTRATION_VERSION}" if court else ""
    chain = (
        f"{config.DECODE_VERSION}.{config.DETECT_VERSION}{mapping}"
        f".{config.TRACK_VERSION}.{config.POSTPROCESS_VERSION}"
    )
    versions = {"postprocess": chain, "overlay": f"{chain}.{OVERLAY_SCHEMA_VERSION}"}
    if court:
        from tracking.topdown import TOPDOWN_SCHEMA_VERSION

        versions["trajectories"] = f"{chain}.{config.TRAJECTORY_VERSION}"
        versions["topdown"] = f"{versions['trajectories']}.{TOPDOWN_SCHEMA_VERSION}"
    return versions


def estimate_cost_usd(seconds: float, usd_per_hour: float = USD_PER_GPU_HOUR) -> float:
    return round(seconds / 3600 * usd_per_hour, 4)


def sign(body: bytes, secret: str) -> str:
    return "sha256=" + hmac.new(secret.encode(), body, hashlib.sha256).hexdigest()


def promoted_weights_name() -> str:
    from tracking.registry import load_registry

    record = load_registry(REGISTRY_FILE).promoted(PLAYER_ROLE)
    if record is None:
        raise RuntimeError(f"No promoted {PLAYER_ROLE} in weights_registry.json")
    return f"{record.sha256}.pt"


def analysis_settings(video: Path, device: str, max_seconds: float | None):
    """The film's frame rate and how it is analyzed. All of the settings are part of the
    detections' cache key, so map_court has to arrive at the same ones, its device too."""
    from tracking.config import DecodeConfig, DetectorConfig
    from tracking.decode import VideoReader

    # MP4 and MOV files report their real average rate, so phone film that says 60 fps but
    # holds fewer frames is judged by the frames it has.
    with VideoReader(video, DecodeConfig()) as reader:
        fps = reader.metadata.fps
    stride = 2 if fps > MAX_FULL_RATE_FPS else 1
    return fps, DetectorConfig(device=device), DecodeConfig(stride=stride, max_seconds=max_seconds)


def process_local_video(
    video: Path,
    weights: Path,
    pipeline_dir: Path,
    work_dir: Path,
    *,
    device: str,
    max_seconds: float | None = None,
    court: CourtSolution | None = None,
) -> tuple[dict, dict[str, Path]]:
    """Run the pipeline and build the overlay; no network.

    Returns the outcome fields that do not depend on uploads, and the local file
    for each name in PUBLISHED that this run makes. Those in GZIPPED are compressed.
    The pipeline's files stay in ``pipeline_dir``; the others go to ``work_dir``.
    """
    from tracking.overlay import write_overlay
    from tracking.pipeline import run_pipeline

    fps, detector_config, decode_config = analysis_settings(video, device, max_seconds)
    result = run_pipeline(
        video,
        weights,
        pipeline_dir,
        detector_config,
        decode_config=decode_config,
        preview=False,
        **({"court_solution": court} if court else {}),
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
    raw_bytes = {"overlay.json": overlay_stats["raw_bytes"]}
    if court:
        trajectories = Path(result["trajectories"])
        files["trajectories.json"] = work_dir / "trajectories.json.gz"
        _compress(trajectories, files["trajectories.json"])
        files["topdown.json"] = Path(result["topdown"])
        raw_bytes["trajectories.json"] = trajectories.stat().st_size
        raw_bytes["topdown.json"] = result["topdown_raw_bytes"]
    video_info = json.loads((pipeline_dir / "video.json").read_text(encoding="utf-8"))
    versions = stage_versions(court is not None)
    artifacts = [
        {
            "name": name,
            "stage": PUBLISHED[name][0],
            "stage_version": versions[PUBLISHED[name][0]],
            "type": PUBLISHED[name][1],
            "bytes": path.stat().st_size,
            "content_encoding": "gzip" if name in GZIPPED else None,
            **({"raw_bytes": raw_bytes[name]} if name in GZIPPED else {}),
        }
        for name, path in files.items()
    ]
    outcome = {
        "pipeline_version": versions["topdown" if court else "overlay"],
        "artifacts": artifacts,
        "stage_seconds": {
            **{
                stage: round(result[key], 3)
                for stage, key in (
                    ("detect", "detection_seconds"),
                    ("motion", "motion_seconds"),
                    ("court", "court_seconds"),
                    ("track", "tracking_seconds"),
                    ("postprocess", "postprocess_and_preview_seconds"),
                    ("trajectories", "trajectory_seconds"),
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
            "duration_s": round(overlay_stats["span_s"] + decode_config.stride / fps, 3),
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
    if court:
        outcome["court"] = result["court"]
    return outcome, files


def _compress(source: Path, target: Path):
    # mtime=0, as in overlay.py: the same positions give the same bytes.
    with source.open("rb") as raw, gzip.GzipFile(target, "wb", mtime=0) as compressed:
        shutil.copyfileobj(raw, compressed, _CHUNK)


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


def run_job(
    payload: dict,
    weights_dir: Path,
    stages_dir: Path,
    *,
    device: str = "0",
    on_gpu: bool = True,
) -> dict | None:
    """Check the request, download, process, upload, notify. Failures are returned, not raised.

    Without a GPU (map_court) only saved detections will do. If there are none for this film and
    these settings, nothing is reported and the answer is None.
    """
    started = time.perf_counter()
    # Read before the request is checked, so that a bad one is reported like any other failure.
    outcome: dict = {"job_id": payload.get("job_id"), "video_id": payload.get("video_id")}
    stage_seconds: dict[str, float] = {}
    try:
        request = JobRequest.model_validate(payload)
        unknown = sorted(set(request.uploads) - set(PUBLISHED))
        if unknown:
            raise ValueError(f"This job cannot produce {unknown}; redeploy tracking.remote.job")
        needs_court = not on_gpu or any(name in COURT_FILES for name in request.uploads)
        if needs_court and request.court is None:
            raise ValueError("A court mapping was asked for without a solved court")
        for name, upload in request.uploads.items():
            if (upload.headers.get("Content-Encoding") == "gzip") != (name in GZIPPED):
                raise ValueError(f"API and job disagree on {name}'s encoding")
        weights = weights_dir / promoted_weights_name()
        if not weights.is_file():
            raise FileNotFoundError(
                f"Weights {weights.name} are not in the nextup-weights volume; upload them "
                "with tracking.remote.infer or `modal volume put`"
            )
        pipeline_dir = stages_dir / request.video_id
        if not on_gpu and not (pipeline_dir / "detect.complete.json").is_file():
            return None
        # What a job that was stopped halfway through a file left behind.
        for leftover in pipeline_dir.glob(".*.partial*"):
            leftover.unlink(missing_ok=True)
        with TemporaryDirectory(prefix="nextup-job-") as temporary:
            work_dir = Path(temporary)
            video = work_dir / "source"
            step = time.perf_counter()
            _download(request.video_url, video)
            stage_seconds["download"] = round(time.perf_counter() - step, 3)
            print(f"Downloaded {video.stat().st_size / 1e6:.1f} MB", flush=True)
            if not on_gpu:
                from tracking.pipeline import detections_saved

                _, *settings = analysis_settings(video, device, request.max_seconds)
                if not detections_saved(video, weights, pipeline_dir, *settings):
                    return None
            result, files = process_local_video(
                video,
                weights,
                pipeline_dir,
                work_dir,
                device=device,
                max_seconds=request.max_seconds,
                court=request.court,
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
    seconds = round(time.perf_counter() - started, 3)
    usd_per_hour = USD_PER_GPU_HOUR if on_gpu else USD_PER_COURT_HOUR
    outcome.update(
        stage_seconds=stage_seconds,
        gpu_seconds=seconds if on_gpu else 0.0,
        est_cost_usd=estimate_cost_usd(seconds, usd_per_hour),
        usd_per_gpu_hour=round(USD_PER_GPU_HOUR, 4) if on_gpu else 0.0,
    )
    _notify(payload.get("callback_url"), outcome)
    return outcome


def run_check(payload: dict, stages_dir: Path) -> dict:
    """Solve a court from clicks, or find a saved one. Failures are returned, not raised.

    calibration_id      from the request
    status              "solved"; "rejected": the clicks or the saved court don't fit the film,
                        and problems says why; "failed": something else went wrong
    error               what went wrong, if failed. Starts with "Unreadable video: " as above
    solution, preview   the solved court (CourtSolution), and its lines in the clicked pictures
                        ([PreviewFrame]), if solved
    problems            [CourtProblem], if rejected
    """
    outcome = {
        "calibration_id": payload.get("calibration_id"),
        "status": "failed",
        "error": None,
        "solution": None,
        "problems": [],
        "preview": [],
    }
    try:
        from tracking.court_solve import preview

        request = CheckRequest.model_validate(payload)
        detections = stages_dir / (request.video_id or "") / "detections.jsonl"
        solution, problems = _solve(request, detections if detections.is_file() else None)
        if solution is None:
            outcome["problems"] = [problem.model_dump(mode="json") for problem in problems]
            outcome["status"] = "rejected"
        else:
            outcome["solution"] = solution.model_dump(mode="json")
            outcome["preview"] = [frame.model_dump(mode="json") for frame in preview(solution)]
            outcome["status"] = "solved"
    except Exception as exc:  # noqa: BLE001 - every failure becomes a reported outcome.
        traceback.print_exc()
        kind = UNREADABLE if isinstance(exc, UnreadableVideo) else type(exc).__name__
        outcome["error"] = f"{kind}: {exc}"[:2000]
    return outcome


def _solve(
    request: CheckRequest, detections: Path | None
) -> tuple[CourtSolution | None, list[CourtProblem]]:
    from tracking.court import people_masks, solve_clicks
    from tracking.decode import film_span, read_frames_at
    from tracking.registration import locate_saved

    clicks, saved = request.clicks, request.saved
    if clicks is not None:
        # A saved length that was only the level's standard is worth less than measuring again.
        known = saved is not None and saved.court.length_source != "standard"
        if clicks.length_ft is not None or not known:
            return solve_clicks(request.video_url, clicks, detections)
        clicks = clicks.model_copy(update={"length_ft": saved.court.length_ft})
        solution, problems = solve_clicks(request.video_url, clicks, detections)
        if solution is not None:
            source = {"length_source": saved.court.length_source}
            court = solution.court.model_copy(update=source)
            solution = solution.model_copy(update={"court": court})
        return solution, problems

    if saved is None:
        raise ValueError("Neither clicks nor a saved court to check")
    start, end = film_span(request.video_url)
    step = (end - start) / SAVED_COURT_PICTURES
    times = [round(start + (i + 0.5) * step, 3) for i in range(SAVED_COURT_PICTURES)]
    images = read_frames_at(request.video_url, times)
    if any((image.shape[1], image.shape[0]) != saved.image_size for image in images.values()):
        detail = f"the saved court is for {saved.image_size} pictures"
        return None, [CourtProblem(code="saved_court_not_found", detail=detail)]
    masks = people_masks(detections, images) if detections else None
    solution = locate_saved(saved, images, masks)
    if solution is None:
        return None, [CourtProblem(code="saved_court_not_found")]
    return solution, []


def delete_old_stages(stages_dir: Path) -> None:
    """Deletes files older than 60 days, and folders that are empty after that."""
    oldest = time.time() - KEEP_STAGES_S
    for folder in stages_dir.iterdir():
        for path in folder.iterdir():
            if path.stat().st_mtime < oldest:
                path.unlink(missing_ok=True)
        if not any(folder.iterdir()):
            folder.rmdir()


def _refresh(*volumes: modal.Volume):
    """Shows what other containers wrote since this one started."""
    for volume in volumes:
        try:
            volume.reload()
        except Exception as exc:  # noqa: BLE001 - whatever is missing then is noticed later.
            print(f"Volume not refreshed: {exc}", flush=True)


def _film_is_gone(url: str) -> bool:
    """Whether the coach has deleted the game. Its film goes first, then its folder here."""
    try:
        with urllib.request.urlopen(
            urllib.request.Request(url, headers={"Range": "bytes=0-0"}), timeout=10
        ):
            return False
    except urllib.error.HTTPError as exc:
        # S3 says 403 to an API that may not list the bucket. An expired link gets one too; that
        # only costs the saved stages.
        return exc.code in (403, 404)


def _save_stages(payload: dict):
    """Modal saves the volume every few seconds and when a container ends, but the next job can
    start before that.

    Runs even if the job was cancelled: a job started by map_court goes on for up to two minutes
    after its game was deleted, and would leave the folder behind. The film is looked for after
    saving. If it is still there then, the API has yet to delete the folder, with all of this.
    """
    try:
        delete_old_stages(STAGES_DIR)
        stages_volume.commit()
        request = JobRequest.model_validate(payload)
        if _film_is_gone(request.video_url):
            shutil.rmtree(STAGES_DIR / request.video_id, ignore_errors=True)
            stages_volume.commit()
    except Exception as exc:  # noqa: BLE001 - the job's result is already reported.
        print(f"Stages volume not tidied up or saved: {exc}", flush=True)


job_image = image.add_local_file(REGISTRY_FILE, "/root/tracking/weights_registry.json")
webhook_secret = modal.Secret.from_name(WEBHOOK_SECRET_NAME, required_keys=[WEBHOOK_SECRET_ENV])


# include_source=False: the image already carries tracking/*.py; the default would also mount
# tracking/runs and tracking/weights (hundreds of MB) on every deploy.
@app.function(
    image=job_image,
    gpu=GPU,
    cpu=CPU_CORES,
    memory=MEMORY_GIB * 1024,
    timeout=JOB_TIMEOUT_S,
    max_containers=MAX_CONTAINERS,
    scaledown_window=10,
    volumes={WEIGHTS_DIR.as_posix(): weights_volume, STAGES_DIR.as_posix(): stages_volume},
    secrets=[webhook_secret],
    include_source=False,
)
def process_video(request: dict) -> dict:
    _refresh(weights_volume, stages_volume)
    try:
        return run_job(request, WEIGHTS_DIR, STAGES_DIR)
    finally:
        _save_stages(request)


@app.function(
    image=job_image,
    cpu=COURT_CPU_CORES,
    memory=COURT_MEMORY_GIB * 1024,
    timeout=MAP_TIMEOUT_S,
    max_containers=MAX_COURT_CONTAINERS,
    scaledown_window=10,
    volumes={WEIGHTS_DIR.as_posix(): weights_volume, STAGES_DIR.as_posix(): stages_volume},
    secrets=[webhook_secret],
    include_source=False,
)
def map_court(request: dict) -> dict:
    _refresh(weights_volume, stages_volume)
    try:
        outcome = run_job(request, WEIGHTS_DIR, STAGES_DIR, on_gpu=False)
    finally:
        _save_stages(request)
    if outcome is None:
        print("No saved detections for this film; the GPU job has to run first.", flush=True)
        # Not spawn: if this call is cancelled, Modal ends a remote() call within two minutes.
        return process_video.remote(request)
    return outcome


@app.function(
    image=job_image,
    cpu=COURT_CPU_CORES,
    memory=COURT_MEMORY_GIB * 1024,
    timeout=CHECK_TIMEOUT_S,
    max_containers=MAX_COURT_CONTAINERS,
    # Coaches often correct a click and check again; a container that is still up answers sooner.
    scaledown_window=60,
    volumes={STAGES_DIR.as_posix(): stages_volume},
    include_source=False,
)
def check_court(request: dict) -> dict:
    _refresh(stages_volume)
    return run_check(request, STAGES_DIR)
