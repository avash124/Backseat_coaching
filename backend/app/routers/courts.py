"""Where the court is in a video: check the coach's clicks, map the game, keep the court.

The coach clicks landmarks, check_court works out the camera from them (a Calibration), the coach
looks at the preview, and apply starts the job that maps the whole game. The solution itself stays
between us and the jobs.
"""

import uuid
from datetime import UTC, datetime, timedelta

from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy import func, or_, select, update
from sqlalchemy.orm import Session

from app import launcher, outcomes, storage
from app.db import get_db
from app.deps import get_current_user
from app.models import Calibration, SavedCourt, User, Video
from app.routers.videos import locked_video, refuse_unless_stored
from app.schemas import (
    ApplyCourtRequest,
    ApplyCourtResponse,
    CourtCalibration,
    CourtRequest,
    CourtSetup,
    SavedCourtOut,
)

router = APIRouter(tags=["courts"])

# Modal is asked about a check no more often than this: a coach is waiting for the answer.
CHECK_EVERY = timedelta(seconds=2)
# Counted from the request. Modal stops a check that has run for 20 minutes, but before it runs
# it may wait for a machine and for the container to start.
GIVE_UP_AFTER = timedelta(minutes=25)


def _locked_court(db: Session, court_id: uuid.UUID, user: User) -> SavedCourt:
    """One of the caller's saved courts, with its row locked until the next commit."""
    court = db.get(SavedCourt, court_id, with_for_update=True)
    if court is None or court.user_id != user.id:
        raise HTTPException(status_code=404, detail="Saved court not found")
    return court


def _saved_courts(db: Session, user: User) -> list[SavedCourtOut]:
    courts = db.scalars(
        select(SavedCourt)
        .where(SavedCourt.user_id == user.id)
        .order_by(SavedCourt.created_at.desc())
    )
    return [SavedCourtOut.model_validate(court, from_attributes=True) for court in courts]


def _calibration(
    db: Session, video_id: uuid.UUID, calibration_id: uuid.UUID, user: User
) -> Calibration:
    """Always the stored state, even of a row this session has read before."""
    calibration = db.scalar(
        select(Calibration)
        .join(Video, Video.id == Calibration.video_id)
        .where(
            Calibration.id == calibration_id,
            Calibration.video_id == video_id,
            Video.user_id == user.id,
        )
        .execution_options(populate_existing=True)
    )
    if calibration is None:
        raise HTTPException(status_code=404, detail="Calibration not found")
    return calibration


def _out(calibration: Calibration, applied: Calibration | None) -> CourtCalibration:
    return CourtCalibration(
        id=calibration.id,
        status=calibration.status,
        created_at=calibration.created_at,
        applied=applied is not None and applied.id == calibration.id,
        level=calibration.clicks["level"],
        length_ft=calibration.clicks["length_ft"],
        keyframes=calibration.clicks["keyframes"],
        saved_court_id=calibration.saved_court_id,
        problems=calibration.problems,
        preview=calibration.preview,
        court=calibration.solution["court"] if calibration.solution else None,
        mapping=calibration.mapping,
    )


@router.get("/videos/{video_id}/court", response_model=CourtSetup)
def get_court(
    video_id: uuid.UUID,
    db: Session = Depends(get_db),
    user: User = Depends(get_current_user),
) -> CourtSetup:
    video = db.get(Video, video_id)
    if video is None or video.user_id != user.id:
        raise HTTPException(status_code=404, detail="Video not found")
    latest = db.scalar(
        select(Calibration)
        .where(Calibration.video_id == video.id)
        .order_by(Calibration.created_at.desc())
        .limit(1)
    )
    applied = launcher.applied_calibration(db, video.id)
    return CourtSetup(
        video_id=video.id,
        status=video.status,
        video_url=storage.presigned_get(video.storage_key) if video.storage_key else None,
        latest=_out(latest, applied) if latest else None,
        applied=_out(applied, applied) if applied else None,
        saved_courts=_saved_courts(db, user),
    )


@router.post(
    "/videos/{video_id}/court/calibrations", response_model=CourtCalibration, status_code=202
)
def check_court(
    video_id: uuid.UUID,
    body: CourtRequest,
    db: Session = Depends(get_db),
    user: User = Depends(get_current_user),
) -> CourtCalibration:
    video = locked_video(db, video_id, user)
    saved_court = _locked_court(db, body.saved_court_id, user) if body.saved_court_id else None
    refuse_unless_stored(video, busy=("uploading",))

    clicks = body.model_dump(mode="json", exclude={"saved_court_id"})
    if not body.keyframes:
        clicks["level"] = saved_court.level  # it is that very court that is looked for
    started = launcher.start_check(db, video, clicks, saved_court)
    return _out(_calibration(db, video_id, started.id, user), applied=None)


@router.get(
    "/videos/{video_id}/court/calibrations/{calibration_id}", response_model=CourtCalibration
)
def get_calibration(
    video_id: uuid.UUID,
    calibration_id: uuid.UUID,
    db: Session = Depends(get_db),
    user: User = Depends(get_current_user),
) -> CourtCalibration:
    calibration = _calibration(db, video_id, calibration_id, user)
    if calibration.status == "checking" and _claim(db, calibration):
        _catch_up(db, calibration)
        calibration = _calibration(db, video_id, calibration_id, user)
    return _out(calibration, launcher.applied_calibration(db, video_id))


def _claim(db: Session, calibration: Calibration) -> bool:
    """Let one request at a time ask Modal, and not too often. As in routers/jobs.py."""
    claimed = db.scalar(
        update(Calibration)
        .where(
            Calibration.id == calibration.id,
            Calibration.status == "checking",
            or_(
                Calibration.last_checked_at.is_(None),
                Calibration.last_checked_at < func.now() - CHECK_EVERY,
            ),
        )
        .values(last_checked_at=func.now())
        .returning(Calibration.id)
    )
    db.commit()
    return claimed is not None


def _catch_up(db: Session, calibration: Calibration) -> None:
    """Ask Modal how the check went, and give it up if it takes too long.

    Without a call id it is still being launched, or the API crashed while it was. It isn't
    launched again: the coach's page still has the clicks and can send them once more.
    """
    call_id = calibration.modal_call_id
    if call_id:
        try:
            outcome = launcher.fetch_outcome(call_id)
        except launcher.JobCrashed as exc:
            outcomes.fail_check(db, calibration.id, str(exc))
            return
        if outcome is not None:
            outcomes.apply_check(db, calibration.id, outcome)
            return
    if datetime.now(UTC) - calibration.created_at > GIVE_UP_AFTER:
        outcomes.fail_check(db, calibration.id, f"No result after {GIVE_UP_AFTER}")
        if call_id:
            launcher.cancel(call_id)


@router.post(
    "/videos/{video_id}/court/calibrations/{calibration_id}/apply",
    response_model=ApplyCourtResponse,
)
def apply_calibration(
    video_id: uuid.UUID,
    calibration_id: uuid.UUID,
    body: ApplyCourtRequest,
    db: Session = Depends(get_db),
    user: User = Depends(get_current_user),
) -> ApplyCourtResponse:
    # The second of two clicks waits here until start_job commits, then finds "processing".
    video = locked_video(db, video_id, user)
    calibration = _calibration(db, video_id, calibration_id, user)
    if calibration.status != "ready":
        raise HTTPException(status_code=409, detail=f"Calibration is {calibration.status}")
    refuse_unless_stored(video, busy=("uploading", "processing"))

    if body.save_as:
        court = calibration.solution["court"]
        db.add(
            SavedCourt(
                user_id=user.id,
                name=body.save_as,
                level=court["level"],
                length_ft=court["length_ft"],
                solution=calibration.solution,
            )
        )
    # "done" means that there are results. Without any, people have to be found first, on a GPU.
    kind = "court" if video.status == "done" else "analysis"
    job = launcher.start_job(db, video, kind, calibration)
    return ApplyCourtResponse(job_id=job.id)


@router.get("/courts", response_model=list[SavedCourtOut])
def list_courts(
    db: Session = Depends(get_db),
    user: User = Depends(get_current_user),
) -> list[SavedCourtOut]:
    return _saved_courts(db, user)


@router.delete("/courts/{court_id}", status_code=204)
def delete_court(
    court_id: uuid.UUID,
    db: Session = Depends(get_db),
    user: User = Depends(get_current_user),
) -> None:
    """The games mapped with it stay as they are: a calibration has a solution of its own."""
    # Deleting it changes the calibrations that name it, so their videos have to be locked first
    # (see app/outcomes.py).
    db.scalars(
        select(Video)
        .where(
            Video.user_id == user.id,
            Video.id.in_(
                select(Calibration.video_id).where(Calibration.saved_court_id == court_id)
            ),
        )
        .order_by(Video.id)
        .with_for_update()
    ).all()
    db.delete(_locked_court(db, court_id, user))
    db.commit()
