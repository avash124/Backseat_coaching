"""The coach's games: list them, delete one with everything made from it, analyze one again."""

import uuid

from botocore.exceptions import ClientError
from fastapi import APIRouter, BackgroundTasks, Depends, HTTPException
from sqlalchemy import select, true
from sqlalchemy.orm import Session, aliased

from app import launcher, storage
from app.db import get_db
from app.deps import get_current_user
from app.models import Artifact, Calibration, Job, User, Video
from app.schemas import ReprocessResponse, VideoOut, VideosResponse

router = APIRouter(prefix="/videos", tags=["videos"])


def locked_video(db: Session, video_id: uuid.UUID, user: User) -> Video:
    """The caller's video, with its row locked until the next commit."""
    video = db.get(Video, video_id, with_for_update=True)
    if video is None or video.user_id != user.id:
        raise HTTPException(status_code=404, detail="Video not found")
    return video


def refuse_unless_stored(video: Video, busy: tuple[str, ...]) -> None:
    """409 if the video is in one of the `busy` statuses, or its file isn't there to work on."""
    if video.status in busy:
        raise HTTPException(status_code=409, detail=f"Video is still {video.status}")
    if not storage.object_exists(video.storage_key):
        raise HTTPException(status_code=409, detail="The video file is gone")


@router.get("", response_model=VideosResponse)
def list_videos(
    db: Session = Depends(get_db),
    user: User = Depends(get_current_user),
) -> VideosResponse:
    newest_job = aliased(
        Job,
        select(Job)
        .where(Job.video_id == Video.id)
        .order_by(Job.created_at.desc())
        .limit(1)
        .lateral(),
    )
    rows = db.execute(
        select(Video, newest_job)
        .outerjoin(newest_job, true())
        .where(Video.user_id == user.id)
        .order_by(Video.created_at.desc())
    )
    return VideosResponse(
        videos=[
            VideoOut(
                id=video.id,
                filename=video.filename,
                status=video.status,
                created_at=video.created_at,
                duration_s=video.duration_s,
                job_id=job.id if job else None,
                can_retry=job is not None and job.can_retry,
            )
            for video, job in rows
            # Failed without ever having a job: an upload that was cancelled or rejected.
            if job or video.status != "failed"
        ]
    )


@router.delete("/{video_id}", status_code=204)
def delete_video(
    video_id: uuid.UUID,
    background: BackgroundTasks,
    db: Session = Depends(get_db),
    user: User = Depends(get_current_user),
) -> None:
    # While these rows are locked, outcomes.apply_outcome can't publish files that nobody would
    # delete, and launcher.launch can't store a call id that nobody would cancel: afterwards both
    # find the job gone. If either got here first, this waits, and then sees what it wrote.
    video = locked_video(db, video_id, user)
    jobs = db.scalars(select(Job).where(Job.video_id == video.id).with_for_update()).all()
    checks = db.scalars(
        select(Calibration)
        .where(Calibration.video_id == video.id, Calibration.status == "checking")
        .with_for_update()
    ).all()

    for job in jobs:
        if job.status not in ("done", "failed") and job.modal_call_id:
            launcher.cancel(job.modal_call_id)
    for check in checks:
        if check.modal_call_id:
            launcher.cancel(check.modal_call_id)

    if video.status == "uploading":
        try:
            storage.abort_multipart_upload(video.storage_key, video.upload_id)
        except ClientError as exc:
            if exc.response["Error"]["Code"] != "NoSuchUpload":
                raise

    # Files first. If this raises, the rows stay, and they are the only record of these keys.
    keys = [video.storage_key]
    keys += db.scalars(select(Artifact.storage_key).where(Artifact.video_id == video.id))
    keys += [key for job in jobs for key in launcher.staged_keys(job.id)]
    storage.delete_objects(keys)

    db.delete(video)
    db.commit()
    if jobs:
        # Modal can take minutes to answer, and the coach needn't wait for that.
        background.add_task(launcher.delete_stages, video_id)


@router.post("/{video_id}/reprocess", response_model=ReprocessResponse)
def reprocess_video(
    video_id: uuid.UUID,
    db: Session = Depends(get_db),
    user: User = Depends(get_current_user),
) -> ReprocessResponse:
    # The second of two clicks waits here until start_job commits, then finds "processing".
    video = locked_video(db, video_id, user)
    refuse_unless_stored(video, busy=("uploading", "processing"))

    # With its court, or the game would lose the top-down view.
    job = launcher.start_job(db, video, calibration=launcher.applied_calibration(db, video.id))
    return ReprocessResponse(job_id=job.id)
