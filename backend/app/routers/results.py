import uuid

from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy import and_, select
from sqlalchemy.orm import Session, aliased

from app import storage
from app.db import get_db
from app.deps import get_current_user
from app.models import Artifact, Play, User, Video
from app.schemas import PlayOut, ResultsResponse

router = APIRouter(prefix="/videos", tags=["results"])


@router.get("/{video_id}/results", response_model=ResultsResponse)
def get_results(
    video_id: uuid.UUID,
    db: Session = Depends(get_db),
    user: User = Depends(get_current_user),
) -> ResultsResponse:
    video = db.get(Video, video_id)
    if video is None or video.user_id != user.id:
        raise HTTPException(status_code=404, detail="Video not found")

    # The two files are shown together and name people by their track ids, which only mean the same
    # if one job made both. One query, so that a job can't replace them between two.
    overlay, topdown = aliased(Artifact), aliased(Artifact)
    keys = db.execute(
        select(overlay.storage_key, topdown.storage_key)
        .outerjoin(
            topdown,
            and_(
                topdown.video_id == overlay.video_id,
                topdown.type == "topdown",
                topdown.meta["job_id"].astext == overlay.meta["job_id"].astext,
            ),
        )
        .where(overlay.video_id == video.id, overlay.type == "overlay")
        .order_by(overlay.created_at.desc())
        .limit(1)
    ).one_or_none()
    overlay_key, topdown_key = keys or (None, None)
    plays = db.scalars(select(Play).where(Play.video_id == video.id).order_by(Play.start_s)).all()
    return ResultsResponse(
        video_id=video.id,
        status=video.status,
        video_url=storage.presigned_get(video.storage_key) if video.storage_key else None,
        overlay_url=storage.presigned_get(overlay_key) if overlay_key else None,
        topdown_url=storage.presigned_get(topdown_key) if topdown_key else None,
        plays=[PlayOut.model_validate(p, from_attributes=True) for p in plays],
    )
