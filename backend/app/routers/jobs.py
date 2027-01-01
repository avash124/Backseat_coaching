"""GET /jobs/{id}: how the analysis of a game, or the mapping of its court, is going.

A poll also repairs what a crash or a lost webhook left undone: it launches a job that never
started, and collects the result of one whose report never arrived.
"""

import uuid
from datetime import UTC, datetime, timedelta

from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy import func, or_, select, update
from sqlalchemy.orm import Session

from app import launcher, outcomes
from app.db import get_db
from app.deps import get_current_user
from app.models import Job, User, Video
from app.schemas import JobStatusResponse

router = APIRouter(prefix="/jobs", tags=["jobs"])

# The page polls every 2 s; Modal is asked about a job no more often than this.
CHECK_EVERY = timedelta(seconds=15)
# A job that has waited this long lost its launcher to a crash. A launch takes seconds, but if
# Modal accepts the connection and never answers, its client was seen to keep trying for almost
# 3 minutes. Launching again in the meantime could start the same paid job twice.
ORPHANED_AFTER = timedelta(minutes=10)
# By now the job's links have expired, so whatever it is doing, it can't deliver.
GIVE_UP_AFTER = timedelta(seconds=launcher.URL_SECONDS)

FAILED = (
    "Something went wrong while we were analyzing this game, but you can try again without "
    "uploading the video again."
)
BAD_FILE = (
    "We couldn't read this video. The file may be damaged or incomplete. Please export the game "
    "again as an MP4 and upload the new file."
)
COURT_FAILED = (
    "We couldn't map the court this time. The game's earlier results are still there, and you can "
    "start the mapping again from its court page."
)
MOVED_ON = "This attempt didn't work, but the game has another one. Open My games to see it."


def _owned_job(db: Session, job_id: uuid.UUID, user: User) -> tuple[Job, Video]:
    """Always the stored state, even of rows this session has read before."""
    row = db.execute(
        select(Job, Video)
        .join(Video, Video.id == Job.video_id)
        .where(Job.id == job_id, Video.user_id == user.id)
        .execution_options(populate_existing=True)
    ).one_or_none()
    if row is None:
        raise HTTPException(status_code=404, detail="Job not found")
    job, video = row
    return job, video


def _claim(db: Session, job: Job, wait: timedelta) -> bool:
    """Reserve the job for this request, unless another one did so less than `wait` ago.

    The UPDATE locks the row and looks again, so only one of two simultaneous polls gets it.
    It is committed at once: a call to Modal can take a minute to fail, and neither the
    webhook nor a delete should have to wait for that.
    """
    claimed = db.scalar(
        update(Job)
        .where(
            Job.id == job.id,
            Job.status == job.status,
            or_(Job.last_checked_at.is_(None), Job.last_checked_at < func.now() - wait),
        )
        .values(last_checked_at=func.now())
        .returning(Job.id)
    )
    db.commit()
    return claimed is not None


def _catch_up(db: Session, job: Job, video: Video) -> None:
    """Launch an unfinished job if it was orphaned; otherwise ask Modal how it went."""
    if job.modal_call_id is None:
        orphaned = datetime.now(UTC) - job.created_at > ORPHANED_AFTER
        if orphaned and _claim(db, job, ORPHANED_AFTER):
            launcher.launch(db, job, video)
    elif _claim(db, job, CHECK_EVERY):
        try:
            outcome = launcher.fetch_outcome(job.modal_call_id)
        except launcher.JobCrashed as exc:
            outcomes.fail_job(db, job.id, str(exc))
        else:
            if outcome is not None:
                outcomes.apply_outcome(db, outcome)
            elif datetime.now(UTC) - job.started_at > GIVE_UP_AFTER:
                outcomes.fail_job(db, job.id, f"No result {GIVE_UP_AFTER} after the launch")


@router.get("/{job_id}", response_model=JobStatusResponse)
def get_job(
    job_id: uuid.UUID,
    db: Session = Depends(get_db),
    user: User = Depends(get_current_user),
) -> JobStatusResponse:
    job, video = _owned_job(db, job_id, user)
    if job.status in ("queued", "processing"):
        _catch_up(db, job, video)
        job, video = _owned_job(db, job_id, user)
    # job.error is for us. The coach needs to know what to do next.
    error, can_retry = None, job.can_retry
    if job.status == "failed" and job.kind == "court":
        # Trying again from here would start the whole analysis, which costs far more.
        error, can_retry = COURT_FAILED, False
    elif job.status == "failed" and video.status != "failed":
        # It was analyzed again since, or an earlier result is still there. The browser's Back
        # button can lead here, and a retry would start another paid job for nothing.
        error, can_retry = MOVED_ON, False
    elif job.status == "failed":
        error = FAILED if can_retry else BAD_FILE
    return JobStatusResponse(
        id=job.id,
        video_id=video.id,
        status=job.status,
        kind=job.kind,
        pipeline_version=job.pipeline_version,
        error=error,
        can_retry=can_retry,
    )
