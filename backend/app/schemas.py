import uuid
from datetime import datetime

from pydantic import BaseModel, Field, field_validator


class CreateUploadRequest(BaseModel):
    filename: str
    content_type: str = "video/mp4"
    size_bytes: int = Field(gt=0)

    @field_validator("filename")
    @classmethod
    def _storable(cls, name: str) -> str:
        # Windows allows half a surrogate pair in a file name, and Postgres can't store that
        # or a NUL. The name is only for show, so replace them instead of refusing the film.
        return name.encode("utf-8", "replace").decode().replace("\0", "?")


class CreateUploadResponse(BaseModel):
    video_id: uuid.UUID
    storage_key: str
    part_size: int
    part_count: int


class PresignPartsRequest(BaseModel):
    part_numbers: list[int] = Field(max_length=100)


class PartUrl(BaseModel):
    part_number: int
    url: str


class PresignPartsResponse(BaseModel):
    parts: list[PartUrl]


class UploadedPart(BaseModel):
    part_number: int
    size_bytes: int


class UploadPartsResponse(BaseModel):
    part_size: int
    part_count: int
    uploaded: list[UploadedPart]


class ConfirmUploadResponse(BaseModel):
    job_id: uuid.UUID


class JobStatusResponse(BaseModel):
    id: uuid.UUID
    video_id: uuid.UUID
    status: str
    pipeline_version: str | None = None
    # Why it failed, in words for a coach, and whether it makes sense to try again.
    error: str | None = None
    can_retry: bool = False


class PlayOut(BaseModel):
    start_s: float
    end_s: float
    team: int | None = None
    play_type: str | None = None
    outcome: str | None = None
    confidence: float | None = None


class ResultsResponse(BaseModel):
    video_id: uuid.UUID
    status: str
    video_url: str | None = None
    # Presigned link to the newest overlay-1 file (tracking/overlay.py); None until one exists.
    overlay_url: str | None = None
    plays: list[PlayOut] = []


class VideoOut(BaseModel):
    id: uuid.UUID
    filename: str | None = None
    status: str
    created_at: datetime
    duration_s: float | None = None
    # The newest job: the page to watch while status is "processing".
    job_id: uuid.UUID | None = None
    # That job failed, but analyzing the same video again could work.
    can_retry: bool = False


class VideosResponse(BaseModel):
    videos: list[VideoOut]


class ReprocessResponse(BaseModel):
    job_id: uuid.UUID
