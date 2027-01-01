"""Artifact contracts.

Schema 1.1 (tracks.json) keeps every 1.0 field and adds:
- ``role`` on every box: the track-level decision ``player``/``referee``/``unknown``.
  Referee and unknown tracks stay in the artifact; consumers that want players
  must filter on ``role == "player"``.
- ``observed=false`` boxes, which are interpolated inside short gaps.
- ``track_info``: one entry per track ID with its role vote and stitch history.
- ``shot_cuts``: frames where a hard cut was detected and the tracker restarted.
- ``class_names``: detector class IDs used by ``class_id`` and the role vote.

tracks_raw.json holds the tracker output before cleanup; its boxes carry per-class
scores and whether the track was confirmed (``min_hits``) at that frame.
"""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

Role = Literal["player", "referee", "unknown"]
Box = tuple[float, float, float, float]


class ArtifactModel(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)


class UnreadableVideo(ValueError):
    """The film itself is the problem: another try can't work, another file can."""


class VideoMetadata(ArtifactModel):
    width: int = Field(gt=0)
    height: int = Field(gt=0)
    fps: float = Field(gt=0)
    # media_timeline: times are the file's own, like a browser's video.currentTime. Older
    # artifacts count from the first picture, which differs only if that isn't at 0.
    timestamp_origin: Literal["media_timeline", "first_decoded_frame"] = "media_timeline"


def _check_box(box: Box):
    x1, y1, x2, y2 = box
    if x1 < 0 or y1 < 0 or x2 <= x1 or y2 <= y1:
        raise ValueError("Expected a positive-area box in original-frame pixels")


class PlayerTrack(ArtifactModel):
    """One person box in one frame (the name predates referee tracking)."""

    track_id: int = Field(ge=0)
    bbox_xyxy: Box
    # Detector score of this box; 0 for interpolated (observed=false) boxes.
    confidence: float = Field(ge=0, le=1)
    # Detector class of this box (see class_names); the track decision is `role`.
    class_id: int = Field(ge=0)
    observed: bool = True
    role: Role | None = None

    @model_validator(mode="after")
    def valid_box(self):
        _check_box(self.bbox_xyxy)
        return self


class FrameTracks(ArtifactModel):
    frame_index: int = Field(ge=0)
    timestamp_s: float = Field(ge=0)
    tracks: list[PlayerTrack] = Field(default_factory=list)


class ShotCut(ArtifactModel):
    """The first frame of a new shot; the tracker restarted here."""

    frame_index: int = Field(ge=0)
    timestamp_s: float = Field(ge=0)
    distance: float = Field(ge=0, le=1)


class StitchRecord(ArtifactModel):
    """Raw track `merged_id` continues `previous_id` after a gap; it is now `kept_id`."""

    kept_id: int = Field(ge=0)
    merged_id: int = Field(ge=0)
    previous_id: int = Field(ge=0)
    gap_s: float = Field(ge=0)
    distance_px: float = Field(ge=0)
    gate_px: float = Field(ge=0)
    # Torso-color Bhattacharyya distance; None when appearance was unavailable.
    color_distance: float | None = Field(default=None, ge=0, le=1)
    cost: float = Field(ge=0)


class TrackInfo(ArtifactModel):
    track_id: int = Field(ge=0)
    role: Role
    # Confidence-weighted vote: summed per-class detector scores of observed boxes.
    role_votes: dict[str, float]
    first_frame_index: int = Field(ge=0)
    last_frame_index: int = Field(ge=0)
    observed_boxes: int = Field(ge=0)
    interpolated_boxes: int = Field(ge=0)
    # Raw tracker IDs merged into this one by stitching, in temporal order.
    merged_ids: list[int] = Field(default_factory=list)


class TracksArtifact(ArtifactModel):
    schema_version: Literal["1.0", "1.1"] = "1.1"
    video: VideoMetadata
    provenance: dict
    class_names: dict[int, str] = Field(default_factory=dict)
    shot_cuts: list[ShotCut] = Field(default_factory=list)
    track_info: list[TrackInfo] = Field(default_factory=list)
    frames: list[FrameTracks]

    @model_validator(mode="after")
    def chronological_frames(self):
        previous_index, previous_time = -1, -1.0
        version_1_0 = self.schema_version == "1.0"
        if version_1_0 and (self.class_names or self.shot_cuts or self.track_info):
            raise ValueError("Schema 1.0 artifacts have no class_names, shot_cuts, or track_info")
        roles = {info.track_id: info.role for info in self.track_info}
        if len(roles) != len(self.track_info):
            raise ValueError("Duplicate track_info entry")
        seen = set()
        for frame in self.frames:
            if frame.frame_index <= previous_index or frame.timestamp_s <= previous_time:
                raise ValueError("Frames and timestamps must increase strictly")
            ids = [track.track_id for track in frame.tracks]
            if len(ids) != len(set(ids)):
                raise ValueError("Duplicate track ID within a frame")
            for track in frame.tracks:
                if track.bbox_xyxy[2] > self.video.width or track.bbox_xyxy[3] > self.video.height:
                    raise ValueError("Track box exceeds source dimensions")
                if version_1_0:
                    if track.role is not None:
                        raise ValueError("Schema 1.0 boxes have no role")
                elif roles.get(track.track_id) != track.role or track.role is None:
                    raise ValueError("Each 1.1 box needs the role listed in track_info")
                seen.add(track.track_id)
            previous_index, previous_time = frame.frame_index, frame.timestamp_s
        if not version_1_0 and seen != set(roles):
            raise ValueError("track_info must list exactly the track IDs present in frames")
        frame_indices = {frame.frame_index for frame in self.frames}
        if any(cut.frame_index not in frame_indices for cut in self.shot_cuts):
            raise ValueError("Shot cuts must refer to processed frames")
        return self


class RawObservation(ArtifactModel):
    """A tracker-associated detection before cleanup (tracks_raw.json)."""

    track_id: int = Field(ge=0)
    bbox_xyxy: Box
    confidence: float = Field(ge=0, le=1)
    class_id: int = Field(ge=0)
    # Always true: the raw artifact contains detector boxes only.
    observed: Literal[True] = True
    # Detector score per class, ordered like the artifact's class_names keys.
    class_scores: tuple[float, ...]
    # False while the track had fewer than min_hits consecutive observations.
    confirmed: bool

    @model_validator(mode="after")
    def valid_box(self):
        _check_box(self.bbox_xyxy)
        return self


class RawFrameTracks(ArtifactModel):
    frame_index: int = Field(ge=0)
    timestamp_s: float = Field(ge=0)
    tracks: list[RawObservation] = Field(default_factory=list)


class RawTracksArtifact(ArtifactModel):
    schema_version: Literal["1.1"] = "1.1"
    video: VideoMetadata
    provenance: dict
    class_names: dict[int, str]
    frames: list[RawFrameTracks]


# --- camera_motion.json (tracking agent; see motion.py) ------------------------------
Matrix3 = tuple[
    tuple[float, float, float], tuple[float, float, float], tuple[float, float, float]
]


class CameraMotionFrame(ArtifactModel):
    """Camera motion INTO this processed frame from the previous one."""

    frame_index: int = Field(ge=0)
    timestamp_s: float = Field(ge=0)
    # Homography mapping previous-frame pixels to this frame's pixels (row-major).
    # Identity whenever ok is false.
    H: Matrix3
    ok: bool
    inliers: int = Field(ge=0)
    # First frame of the video or of a shot (after a cut): no previous frame to chain.
    reset: bool


class CameraMotionArtifact(ArtifactModel):
    schema_version: Literal["1.0"] = "1.0"
    motion_version: str
    video: VideoMetadata
    provenance: dict
    # Static broadcast overlays (scoreboard, logos) excluded from motion features.
    overlay_boxes: list[Box] = Field(default_factory=list)
    frames: list[CameraMotionFrame]

    @model_validator(mode="after")
    def chronological_frames(self):
        previous = -1
        for frame in self.frames:
            if frame.frame_index <= previous:
                raise ValueError("Frames must increase strictly")
            previous = frame.frame_index
        if self.frames and not self.frames[0].reset:
            raise ValueError("The first frame starts a chain and must be a reset")
        return self


# --- ball.json and possession.json (ball agent; roadmap 2.3b) --------------------------
# Both cover exactly the processed frames of tracks.json, one entry per frame, same
# frame_index/timestamp_s. Pixel coordinates are original-frame pixels.
BallState = Literal["observed", "interpolated", "missing"]
BallMethod = Literal["detected", "held", "ballistic"]
PossessionState = Literal["player", "in_air", "unknown"]


def _check_frames_increase(frames) -> None:
    previous_index, previous_time = -1, -1.0
    for frame in frames:
        if frame.frame_index <= previous_index or frame.timestamp_s <= previous_time:
            raise ValueError("Frames and timestamps must increase strictly")
        previous_index, previous_time = frame.frame_index, frame.timestamp_s


class BallFrame(ArtifactModel):
    """The ball in one frame. observed = a selected detection (bbox_xyxy, score);
    interpolated = filled inside a short gap, by following a holder (method held) or a
    gravity arc (ballistic); missing = no position (xy null)."""

    frame_index: int = Field(ge=0)
    timestamp_s: float = Field(ge=0)
    state: BallState
    xy: tuple[float, float] | None = None
    bbox_xyxy: Box | None = None
    score: float | None = Field(default=None, ge=0, le=1)
    method: BallMethod | None = None
    tracklet_id: int | None = Field(default=None, ge=0)
    # Track whose carry region both gap ends were in (held fills only).
    holder_hint: int | None = Field(default=None, ge=0)

    @model_validator(mode="after")
    def consistent(self):
        if self.state == "missing":
            if self.xy is not None or self.method is not None:
                raise ValueError("A missing ball has no position or method")
        elif self.xy is None:
            raise ValueError(f"A {self.state} ball needs xy")
        if self.state == "observed" and (self.method != "detected" or self.bbox_xyxy is None):
            raise ValueError("An observed ball has method detected and a bbox")
        if self.state == "interpolated" and self.method not in ("held", "ballistic"):
            raise ValueError("An interpolated ball has method held or ballistic")
        if self.bbox_xyxy is not None:
            _check_box(self.bbox_xyxy)
        return self


class BallTracklet(ArtifactModel):
    tracklet_id: int = Field(ge=0)
    first_frame_index: int = Field(ge=0)
    last_frame_index: int = Field(ge=0)
    detections: int = Field(ge=1)
    max_score: float = Field(ge=0, le=1)
    weight: float = Field(ge=0)
    # Fixed object (scoreboard icon, cooler): never part of the ball path.
    static: bool
    selected: bool


class BallArtifact(ArtifactModel):
    """ball.json: per-frame ball position, schema 1.0 (BALL_SCHEMA_VERSION)."""

    schema_version: Literal["1.0"] = "1.0"
    video: VideoMetadata
    provenance: dict
    config: dict
    stats: dict
    tracklets: list[BallTracklet] = Field(default_factory=list)
    frames: list[BallFrame]

    @model_validator(mode="after")
    def chronological_frames(self):
        _check_frames_increase(self.frames)
        ids = {t.tracklet_id for t in self.tracklets if t.selected}
        if any(f.tracklet_id is not None and f.tracklet_id not in ids for f in self.frames):
            raise ValueError("Observed frames must come from selected tracklets")
        return self


class PossessionFrameState(ArtifactModel):
    frame_index: int = Field(ge=0)
    timestamp_s: float = Field(ge=0)
    state: PossessionState
    # The holder's tracks.json track_id (role player) when state is player, else null.
    track_id: int | None = Field(default=None, ge=0)
    # Posterior probability of this state given the whole clip.
    confidence: float = Field(ge=0, le=1)

    @model_validator(mode="after")
    def holder_only_for_player(self):
        if (self.state == "player") != (self.track_id is not None):
            raise ValueError("track_id is set exactly when state is player")
        return self


class PossessionSegment(ArtifactModel):
    """A maximal run of one state over [start_s, end_s)."""

    state: PossessionState
    track_id: int | None = Field(default=None, ge=0)
    start_frame_index: int = Field(ge=0)
    end_frame_index: int = Field(ge=0)  # inclusive
    start_s: float = Field(ge=0)
    end_s: float = Field(ge=0)
    mean_confidence: float = Field(ge=0, le=1)


class PossessionArtifact(ArtifactModel):
    """possession.json: who has the ball, schema 1.0 (BALL_SCHEMA_VERSION)."""

    schema_version: Literal["1.0"] = "1.0"
    video: VideoMetadata
    provenance: dict
    config: dict
    summary: dict
    segments: list[PossessionSegment]
    frames: list[PossessionFrameState]

    @model_validator(mode="after")
    def consistent(self):
        _check_frames_increase(self.frames)
        for k, segment in enumerate(self.segments):
            if segment.end_frame_index < segment.start_frame_index:
                raise ValueError("Segments must not end before they start")
            if k and segment.start_frame_index <= self.segments[k - 1].end_frame_index:
                raise ValueError("Segments must be ordered and disjoint")
        return self


# --- Court mapping (M4): clicks -> solution -> registration -> trajectories --------------
# Court feet, "left/right" and "near/far" are defined in court_model.py. Pixels are those of
# the upright source picture. Times are the film's own, like a browser's video.currentTime.
CourtLevel = Literal["hs", "ncaa", "nba"]
# measured: fitted to this film's painted lines. standard: the level's rulebook length, because
# the film doesn't show enough to measure it. given: the coach typed it in.
LengthSource = Literal["measured", "standard", "given"]
Pixel = tuple[float, float]


class ClickedFrame(ArtifactModel):
    timestamp_s: float = Field(ge=0)
    landmarks: dict[str, Pixel] = Field(min_length=1)  # names: CourtSpec.landmarks()


class CourtClicks(ArtifactModel):
    """What the coach clicked. The level sets the painted lines (3-point arc, lane) and only the
    usual length: high schools also play on 94 ft floors, and older gyms are shorter than 84."""

    schema_version: Literal["court-clicks-1"] = "court-clicks-1"
    level: CourtLevel
    # None: measure it.
    length_ft: float | None = Field(default=None, gt=60, le=100)
    # The picture size the browser clicked in (videoWidth, videoHeight).
    image_size: tuple[int, int]
    keyframes: list[ClickedFrame] = Field(min_length=1, max_length=12)


class CourtDimensions(ArtifactModel):
    """CourtSpec.to_dict() and where the length comes from."""

    level: CourtLevel
    length_ft: float = Field(gt=60, le=100)
    width_ft: float = Field(ge=30, le=60)
    length_source: LengthSource
    lane_width_ft: float
    three_radius_ft: float
    three_corner_ft: float
    ft_line_from_baseline_ft: float
    basket_from_baseline_ft: float
    circle_radius_ft: float
    restricted_radius_ft: float | None = None


class SolvedFrame(ArtifactModel):
    timestamp_s: float = Field(ge=0)
    camera: dict  # calibration.camera_from_dict
    # Share of the visible model lines that sit on painted lines, 0..1.
    alignment: float = Field(ge=0, le=1)
    # The clicks behind it; empty for a frame that a saved court was found in.
    landmarks: dict[str, Pixel] = Field(default_factory=dict)


class CourtSolution(ArtifactModel):
    """A checked calibration: everything registration needs, and nothing that may be refused."""

    schema_version: Literal["court-solution-1"] = "court-solution-1"
    solver_version: str
    court: CourtDimensions
    image_size: tuple[int, int]
    camera_model: Literal["planar", "panorama"]
    # Camera parameters that may change from frame to frame; the others hold for the film.
    frame_params: tuple[str, ...]
    line_style: Literal["dark", "bright", "edge", "any"]
    exclude_lines: tuple[str, ...] = ()
    keyframes: list[SolvedFrame] = Field(min_length=1)


CourtProblemCode = Literal[
    "too_few_landmarks",  # fewer than 6 in every frame, or too few to fix the camera
    "landmarks_bunched",  # nearly on one line, or in one small part of the picture
    "landmark_misplaced",  # these landmarks disagree with the rest (mixed-up names, a slip)
    "lines_do_not_fit",  # the projected court misses the painted lines
    "wrong_level",  # another level's lines fit as well or better
    "frame_not_found",  # the film has no picture at this time, or of another size
    "saved_court_not_found",  # the saved camera doesn't fit this film
]


class CourtProblem(ArtifactModel):
    code: CourtProblemCode
    timestamp_s: float | None = None
    landmarks: list[str] = Field(default_factory=list)
    detail: str = ""  # technical, for us; the website has its own words for each code
    better_level: CourtLevel | None = None  # with wrong_level: whose fit clearly better
    # With lines_do_not_fit: measured, unlike the typed one; with none typed, only roughly.
    better_length_ft: float | None = None


class PreviewLine(ArtifactModel):
    name: str
    points: list[Pixel]


class PreviewFrame(ArtifactModel):
    """The solved court drawn into one keyframe, for the coach to judge by eye."""

    timestamp_s: float = Field(ge=0)
    lines: list[PreviewLine]


class RegisteredFrame(ArtifactModel):
    frame_index: int = Field(ge=0)
    timestamp_s: float = Field(ge=0)
    # Values of the artifact's frame_params, put into its base camera with with_vector().
    # None where the court is lost: never guess a position from such a frame.
    params: tuple[float, ...] | None
    # Measured on frames that were snapped to the painted lines, else None.
    alignment: float | None = Field(default=None, ge=0, le=1)


GapReason = Literal["no_court_in_view", "drifted", "other_view"]


class CourtGap(ArtifactModel):
    """A stretch without court mapping. ``drifted`` is one a new click could repair."""

    start_s: float = Field(ge=0)
    end_s: float = Field(ge=0)
    reason: GapReason


class RegistrationArtifact(ArtifactModel):
    """court_registration.json: the camera of every processed frame."""

    schema_version: Literal["registration-1"] = "registration-1"
    video: VideoMetadata
    provenance: dict
    court: CourtDimensions
    base_camera: dict
    frame_params: tuple[str, ...]
    gaps: list[CourtGap] = Field(default_factory=list)
    frames: list[RegisteredFrame]


class TrajectoryTrack(ArtifactModel):
    """One track on the shared time grid. Lists start at grid step ``start`` and are equally
    long; None where the player has no trustworthy position at that moment."""

    track_id: int = Field(ge=0)
    role: Role
    start: int = Field(ge=0)
    x_ft: list[float | None]
    y_ft: list[float | None]
    # Normalized court space, the same for every level and length (court_model.py).
    u: list[float | None]
    v: list[float | None]
    # False where the box behind the position was filled in rather than detected.
    observed: list[bool]


class TrajectoriesArtifact(ArtifactModel):
    """trajectories.json: where everybody stood, ``rate_hz`` times a second."""

    schema_version: Literal["trajectories-1"] = "trajectories-1"
    video: VideoMetadata
    provenance: dict
    court: CourtDimensions
    rate_hz: float = Field(gt=0)
    t: list[float]
    mapped: list[bool]  # whether the court was mapped at t
    gaps: list[CourtGap] = Field(default_factory=list)
    tracks: list[TrajectoryTrack]
