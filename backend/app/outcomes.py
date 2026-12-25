"""Applies what the GPU job reported, exactly once.

The same outcome can arrive twice, from the webhook and from a poll, even at the same moment.
Whoever locks the job row first applies it; the other finds the job finished and does nothing.
The outcome's fields are documented in tracking/remote/job.py.
"""

import logging
import uuid
from datetime import UTC, datetime
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, TypeAdapter, ValidationError, field_validator
from sqlalchemy import delete, func, insert, select
from sqlalchemy.dialects import postgresql
from sqlalchemy.orm import Session

# launcher imports this module too. That is safe only while each uses the other inside functions
# alone: whichever is imported second gets a module that is still half empty.
from app import launcher, storage
from app.models import Artifact, Job, Track, Video

logger = logging.getLogger(__name__)

FINISHED = ("done", "failed")

# The classes below are what we need from an outcome. The job is deployed separately and can run
# another version than the API, so all of it is checked before any of it is used.

# A stage and its version become part of a storage key: no "/", and never "..".
_Name = Annotated[str, Field(pattern=r"^[A-Za-z0-9][A-Za-z0-9._-]*$")]
# What fits in a Postgres integer column.
_Int = Annotated[int, Field(ge=0, lt=2**31)]


class _Model(BaseModel):
    model_config = ConfigDict(allow_inf_nan=False)  # a JSONB column can't hold NaN


class _File(_Model):
    name: str
    stage: _Name
    stage_version: _Name
    type: _Name
    bytes: int


class _TrackInfo(_Model):
    track_id: _Int
    role: _Name
    start_s: float
    end_s: float


class _VideoInfo(_Model):
    width: _Int
    height: _Int
    fps: float
    duration_s: float


class _Run(_Model):
    """In every outcome: a failed run costs money too."""

    stage_seconds: dict[_Name, float]
    gpu_seconds: float
    est_cost_usd: float


class _Failed(_Run):
    status: Literal["failed"]
    error: str


class _Succeeded(_Run):
    status: Literal["succeeded"]
    pipeline_version: _Name
    artifacts: list[_File]
    tracks: list[_TrackInfo]
    video: _VideoInfo

    @field_validator("artifacts")
    @classmethod
    def _what_we_asked_for(cls, files: list[_File]) -> list[_File]:
        if sorted(f.name for f in files) != sorted(launcher.ARTIFACTS):
            raise ValueError(f"expected one each of {', '.join(launcher.ARTIFACTS)}")
        if len({(f.stage, f.stage_version, f.type) for f in files}) != len(files):
            raise ValueError("two files have the same stage, version and type")
        return files

    @field_validator("tracks")
    @classmethod
    def _unique_ids(cls, tracks: list[_TrackInfo]) -> list[_TrackInfo]:
        if len({t.track_id for t in tracks}) != len(tracks):
            raise ValueError("a track_id appears twice")
        return tracks


_OUTCOME = TypeAdapter(Annotated[_Failed | _Succeeded, Field(discriminator="status")])


def apply_outcome(db: Session, outcome: dict) -> None:
    """Publish a job's files and mark the job and its video finished. Commits.

    Succeeded: copies each file from storage.staging_key to storage.artifact_key, upserts its
    Artifact row, replaces the video's Track rows of that stage version, and stores the
    video's size and length and the job's versions, timings and cost. Failed: see fail_job.
    Does nothing if the job already finished. If the job no longer exists (its video was
    deleted while it ran), only the staged files are cleaned up.

    An outcome that can never be applied fails the job. Raises only for trouble that may pass,
    such as storage being unreachable; nothing has changed then, so the caller can try again.
    """
    try:
        job_id = uuid.UUID(str(outcome.get("job_id")))
    except ValueError:
        logger.error("Ignored an outcome that names no job: %r", outcome.get("job_id"))
        return
    locked = _lock(db, job_id)
    if locked is None:
        _delete_staged(job_id)
        return
    job, video = locked
    if job.status in FINISHED:
        return

    try:
        report = _OUTCOME.validate_python(outcome)
    except ValidationError as exc:
        # A retry or a poll would only bring the same outcome again, so raising can't help.
        error = f"Can't read the outcome; do the job and the API run different versions? {exc}"
        _fail(db, job, video, error[:2000])
        return
    if isinstance(report, _Failed):
        _fail(db, job, video, report.error, report)
        return

    staged = {f.name: storage.staging_key(str(job_id), f.name) for f in report.artifacts}
    gone = [name for name, key in staged.items() if not storage.object_exists(key)]
    if gone:
        _fail(db, job, video, f"Staged files are gone: {', '.join(gone)}", report)
        return

    # Every copy comes before the first change to a row, so a storage error leaves no trace.
    artifacts = []
    for f in report.artifacts:
        key = storage.artifact_key(str(video.id), f.stage, f.stage_version, f.name)
        storage.copy_object(staged[f.name], key)
        artifacts.append(
            {
                "video_id": video.id,
                "stage": f.stage,
                "stage_version": f.stage_version,
                "type": f.type,
                "storage_key": key,
                "meta": {"bytes": f.bytes, "job_id": str(job_id)},
            }
        )
    new = postgresql.insert(Artifact).values(artifacts)
    db.execute(
        new.on_conflict_do_update(
            constraint="uq_artifacts_video_stage_type",
            set_={
                "storage_key": new.excluded.storage_key,
                "meta": new.excluded.meta,
                # The results page shows the newest overlay, and this file was just replaced.
                "created_at": func.now(),
            },
        )
    )

    version = next(f.stage_version for f in report.artifacts if f.name == "tracks.json")
    db.execute(delete(Track).where(Track.video_id == video.id, Track.stage_version == version))
    if report.tracks:  # given an empty list, SQLAlchemy inserts one row of defaults
        db.execute(
            insert(Track),
            [
                {
                    "video_id": video.id,
                    "stage_version": version,
                    "track_id": t.track_id,
                    "kind": t.role,
                    "start_s": t.start_s,
                    "end_s": t.end_s,
                }
                for t in report.tracks
            ],
        )

    video.width = report.video.width
    video.height = report.video.height
    video.fps = report.video.fps
    video.duration_s = report.video.duration_s
    video.status = "done"
    job.pipeline_version = report.pipeline_version
    _finish(job, "done", report)
    db.commit()
    _delete_staged(job_id)


def fail_job(db: Session, job_id: uuid.UUID, error: str) -> None:
    """Mark a job failed, unless it already finished. Commits.

    `error` is technical: it is logged and stored for us, never shown to a coach. The video
    becomes "failed", or goes back to "done" if an earlier job already gave it an overlay.
    """
    locked = _lock(db, job_id)
    if locked is None:
        return
    job, video = locked
    if job.status not in FINISHED:
        _fail(db, job, video, error)


def _lock(db: Session, job_id: uuid.UUID) -> tuple[Job, Video] | None:
    """The job and its video, locked until the next commit, or None if they were deleted.

    The video comes first because deleting it locks the two in that order (routers/videos.py),
    and taking the same locks in opposite orders can deadlock. populate_existing, because the
    caller may have loaded these rows before the wait for the lock, when they said something else.
    """
    video_id = db.scalar(select(Job.video_id).where(Job.id == job_id))
    if video_id is None:
        return None
    video = db.get(Video, video_id, with_for_update=True, populate_existing=True)
    job = db.get(Job, job_id, with_for_update=True, populate_existing=True)
    return (job, video) if job and video else None


def _fail(db: Session, job: Job, video: Video, error: str, run: _Run | None = None) -> None:
    logger.error("Job %s failed: %s", job.id, error)
    overlay = select(Artifact.id).where(Artifact.video_id == video.id, Artifact.type == "overlay")
    video.status = "done" if db.scalar(overlay.limit(1)) else "failed"
    # Postgres refuses text that holds a NUL or half of a surrogate pair.
    job.error = error.replace("\0", "").encode(errors="replace").decode()
    _finish(job, "failed", run)
    db.commit()


def _finish(job: Job, status: str, run: _Run | None) -> None:
    job.status = status
    job.finished_at = datetime.now(UTC)
    if run:
        job.stage_seconds = run.stage_seconds
        job.gpu_seconds = run.gpu_seconds
        job.est_cost_usd = run.est_cost_usd


def _delete_staged(job_id: uuid.UUID) -> None:
    """Best effort: a bucket rule expires whatever is left behind (infra/s3/lifecycle.json)."""
    try:
        storage.delete_objects(
            [storage.staging_key(str(job_id), name) for name in launcher.ARTIFACTS]
        )
    except Exception:
        logger.warning("Could not delete the staged files of job %s", job_id, exc_info=True)
