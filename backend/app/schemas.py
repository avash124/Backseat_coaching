import uuid
from datetime import datetime
from typing import Annotated, Literal

from pydantic import BaseModel, Field, StringConstraints, field_validator, model_validator

from app.court_landmarks import LANDMARKS


def _storable(text: str) -> str:
    """Postgres can't store half a surrogate pair or a NUL."""
    return text.encode("utf-8", "replace").decode().replace("\0", "?")


class CreateUploadRequest(BaseModel):
    filename: str
    content_type: str = "video/mp4"
    size_bytes: int = Field(gt=0)

    @field_validator("filename")
    @classmethod
    def _storable_name(cls, name: str) -> str:
        # Windows allows half a surrogate pair in a file name. The name is only for show, so
        # that is replaced instead of refusing the film.
        return _storable(name)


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
    # "court": it only maps the court of a game that was analyzed before.
    kind: str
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
    # The same for topdown-1 (tracking/topdown.py). Its track ids are those of that overlay.
    topdown_url: str | None = None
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


# --- Court mapping. The jobs' side of these shapes is tracking/schemas.py ---

CourtLevel = Literal["hs", "ncaa", "nba"]
_Finite = Annotated[float, Field(allow_inf_nan=False)]
_Seconds = Annotated[float, Field(ge=0, allow_inf_nan=False)]
_Pixels = Annotated[int, Field(gt=0, le=16384)]
Pixel = tuple[_Finite, _Finite]


class CourtKeyframe(BaseModel):
    timestamp_s: _Seconds
    # Not more than there are, so a limit on their number isn't needed.
    landmarks: dict[str, Pixel] = Field(min_length=1)


class CourtClicks(BaseModel):
    level: CourtLevel
    # None: measure it. Courts are not all as long as the rule book says.
    length_ft: float | None = Field(default=None, gt=60, le=100)
    image_size: tuple[_Pixels, _Pixels]
    keyframes: list[CourtKeyframe] = Field(max_length=12)

    @model_validator(mode="after")
    def _possible(self) -> "CourtClicks":
        width, height = self.image_size
        for frame in self.keyframes:
            if not frame.landmarks.keys() <= LANDMARKS[self.level]:
                raise ValueError("unknown landmark")
            if not all(0 <= x <= width and 0 <= y <= height for x, y in frame.landmarks.values()):
                raise ValueError("a point is outside the picture")
        # The job looks the pictures up by their time.
        if len({frame.timestamp_s for frame in self.keyframes}) != len(self.keyframes):
            raise ValueError("two keyframes have the same time")
        return self


class CourtRequest(CourtClicks):
    saved_court_id: uuid.UUID | None = None

    @model_validator(mode="after")
    def _something_to_go_by(self) -> "CourtRequest":
        if not self.keyframes and self.saved_court_id is None:
            raise ValueError("neither keyframes nor a saved court")
        return self


class ApplyCourtRequest(BaseModel):
    save_as: (
        Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=100)]
        | None
    ) = None

    @field_validator("save_as")
    @classmethod
    def _storable_name(cls, name: str | None) -> str | None:
        return name and _storable(name)


class ApplyCourtResponse(BaseModel):
    job_id: uuid.UUID


class CourtProblem(BaseModel):
    code: str
    timestamp_s: _Finite | None = None
    landmarks: list[str] = []
    better_level: str | None = None
    better_length_ft: _Finite | None = None


class CourtPreviewLine(BaseModel):
    name: str
    points: list[Pixel]


class CourtPreview(BaseModel):
    timestamp_s: _Finite
    lines: list[CourtPreviewLine]


class CourtGap(BaseModel):
    start_s: _Finite
    end_s: _Finite
    reason: str


class CourtMapping(BaseModel):
    mapped_fraction: _Finite
    gaps: list[CourtGap]


class CourtSize(BaseModel):
    length_ft: _Finite
    width_ft: _Finite
    length_source: str


class CourtCalibration(BaseModel):
    id: uuid.UUID
    # checking | ready | rejected | failed
    status: str
    created_at: datetime
    # Whether the game was, or is being, mapped with it.
    applied: bool
    level: str
    length_ft: float | None
    keyframes: list[CourtKeyframe]
    saved_court_id: uuid.UUID | None
    problems: list[CourtProblem]
    preview: list[CourtPreview]
    court: CourtSize | None
    mapping: CourtMapping | None


class SavedCourtOut(BaseModel):
    id: uuid.UUID
    name: str
    level: str
    length_ft: float
    created_at: datetime


class CourtSetup(BaseModel):
    video_id: uuid.UUID
    status: str
    video_url: str | None
    latest: CourtCalibration | None
    applied: CourtCalibration | None
    saved_courts: list[SavedCourtOut]
