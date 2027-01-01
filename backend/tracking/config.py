"""Inference settings. Defaults are starting points to evaluate on our own footage.

No threshold here has been calibrated against labeled holdout footage. Every stage
has its own version string; bump it when that stage's algorithm or output changes
so only that stage and the stages after it are recomputed.
"""

from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

# v2: frames are turned upright by the angle a phone stores with its video.
# v3: times are the file's own, like a browser's, not counted from the first picture.
DECODE_VERSION = "pyav-v3"
# v3: detect players and referees, one row per box with per-class scores.
DETECT_VERSION = "people-v3"
# v3: class-agnostic tracking of all people, tentative observations recorded,
# selectable BoxMOT tracker, tracker reset at shot cuts, tracks_raw.json output.
# v4: optional pan correction; results without it are those of v3.
TRACK_VERSION = "tracker-v4"
# Role vote, backfill, stitching, interpolation, short-track removal, preview.
# v3: a filled-in box can no longer be rounded past the edge of the picture.
POSTPROCESS_VERSION = "postprocess-v3"
SCHEMA_VERSION = "1.1"
WEIGHTS_DIR = Path(__file__).resolve().parent / "weights"
DEFAULT_WEIGHTS = WEIGHTS_DIR / "players-v1.pt"
# ReID checkpoints are looked up here by their BoxMOT catalog filename; the
# filename selects the architecture, and the file's SHA-256 enters the cache key.
REID_WEIGHTS_DIR = WEIGHTS_DIR / "reid"
DEFAULT_REID_WEIGHTS = "osnet_x0_25_msmt17.pt"

TrackerKind = Literal["ocsort", "deepocsort", "botsort", "strongsort", "hybridsort", "boosttrack"]
Role = Literal["player", "referee", "unknown"]


class DetectorConfig(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)
    imgsz: int = Field(default=1280, ge=32, multiple_of=32)
    # Keep weak observations available for association; they cannot start tracks.
    confidence: float = Field(default=0.1, gt=0, lt=1)
    device: str = "cpu"
    max_detections: int = Field(default=100, ge=1)
    # Frames per YOLO forward pass. Boxes match single-frame mode to ~1e-4 px but
    # are not bit-identical, so this is part of the detection cache key.
    batch_size: int = Field(default=8, ge=1, le=256)


class TrackerConfig(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)
    # Any BoxMOT 25.0.0 box tracker below. ocsort is motion-only; the others can
    # use ReID appearance embeddings (strongsort always does).
    kind: TrackerKind = "ocsort"
    # Before association, boxes overlapping a stronger box by at least this IoU are
    # treated as the same person and their class scores merged (see
    # detect.merge_duplicates). 0.7 matches Ultralytics' default NMS IoU; values
    # above 1 disable merging.
    duplicate_iou: float = Field(default=0.7, gt=0, le=1.01)
    # Counted in processed frames, so its duration depends on FPS and stride.
    max_age: int = Field(default=30, ge=1)
    min_hits: int = Field(default=3, ge=1)
    iou_threshold: float = Field(default=0.3, gt=0, le=1)
    track_threshold: float = Field(default=0.5, gt=0, lt=1)
    use_byte: bool = True
    # Use ReID embeddings where the tracker supports toggling them.
    appearance: bool = True
    reid_weights: str = Field(default=DEFAULT_REID_WEIGHTS, pattern=r"^[A-Za-z0-9_.-]+\.pt$")
    # Take the camera's own movement out of the boxes before association, so that a pan
    # doesn't look like everybody running. Boxes in the output stay as detected.
    pan_correction: bool = False

    @model_validator(mode="after")
    def corrects_pans_only_without_pictures(self):
        # The others also look at the picture, or estimate the camera themselves; moved
        # boxes would no longer lie on the people in it.
        if self.pan_correction and self.kind != "ocsort":
            raise ValueError("pan_correction works only with the ocsort tracker")
        return self


class ShotConfig(BaseModel):
    """Hard-cut detection from HSV-histogram changes between consecutive frames."""

    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)
    enabled: bool = True
    # Bhattacharyya distance in [0, 1]. Starting point: fixed-camera frames of the
    # demo clip stay far below it; a hard cut to another view usually exceeds it.
    threshold: float = Field(default=0.35, gt=0, le=1)
    # Cuts closer than this to the previous cut (or the start) are ignored.
    min_shot_seconds: float = Field(default=1.0, ge=0)
    # Width of the downscaled frame used for the histogram.
    width: int = Field(default=160, ge=16, le=1920)


class PostprocessConfig(BaseModel):
    """Offline track cleanup. All values are uncalibrated starting points."""

    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)
    # (b) Restore observations hidden while a track waited for min_hits.
    backfill: bool = True
    # Role vote: referee share of the summed per-class scores. A track is a referee
    # above boundary + margin, a player below boundary - margin, otherwise unknown.
    # 0.5 means "more referee than player evidence". The NBA-trained referee class
    # is under-confident on HS officials, so calibrate the boundary on labeled
    # tracks before lowering it; do not tune it to one clip.
    role_boundary: float = Field(default=0.5, gt=0, lt=1)
    role_margin: float = Field(default=0.1, ge=0, lt=0.5)
    # (c) Link a track's end to another's start across a gap no longer than this.
    # Off by default (0) until calibrated on labeled tracks: reviewed links on the
    # demo clip were mostly wrong at 1-2 s gaps, and 2 of 3 at <= 1 s still ran into
    # multi-person boxes. A false merge corrupts identity; a fragment only splits it.
    # Try 1.0 when measuring against ground truth.
    stitch_max_gap_s: float = Field(default=0.0, ge=0)
    # Distance gate in box heights: base + per_second * gap. Prediction error of a
    # constant-velocity model grows with the gap; a player covers ~3 heights/s.
    stitch_gate_base: float = Field(default=0.5, ge=0)
    stitch_gate_per_s: float = Field(default=1.0, ge=0)
    # Seconds of the ending track used to estimate its final velocity.
    stitch_velocity_window_s: float = Field(default=0.5, gt=0)
    # Box heights at the two ends may differ by at most this factor.
    stitch_max_height_ratio: float = Field(default=1.5, ge=1)
    # Boxes wider than tall at either end usually enclose several people in a
    # crowd; their foot point and colors are unreliable, so they are not linked.
    stitch_max_aspect: float = Field(default=1.0, gt=0)
    # Torso-color (jersey) gate: Bhattacharyya distance between the mean HSV
    # histogram of the last boxes of one track and the first boxes of the other.
    # 0.45 is near the 90th percentile of same-track distances 1 s apart on the
    # demo clip; it mainly rejects links across teams. 1 disables the gate.
    stitch_max_appearance: float = Field(default=0.45, gt=0, le=1)
    # (a) Fill gaps up to this long inside a track with observed=false boxes.
    interpolate_max_gap_s: float = Field(default=1.0, ge=0)
    # (d) Remove tracks spanning less than this after stitching.
    min_track_s: float = Field(default=0.5, ge=0)


class DecodeConfig(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)
    stride: Literal[1, 2] = 1
    max_seconds: float | None = Field(default=None, gt=0)
    max_frames: int | None = Field(default=None, ge=1)


# --- Ball, ball tracking and possession (roadmap 2.3b) -------------------------------
# Each is its own cached stage after `detect`; see ball_detect.py, ball_track.py and
# possession.py. None of these thresholds is calibrated on labeled footage yet.
# v1: separate small-object pass, top-k ball candidates per frame (ball_detections.jsonl).
BALL_DETECT_VERSION = "ball-detect-v1"
# v1: tracklets + interval selection, ballistic/holder gap fill (ball.json).
BALL_TRACK_VERSION = "ball-track-v1"
# v1: HMM over {holder track, in_air, unknown} (possession.json).
POSSESSION_VERSION = "possession-v1"
BALL_SCHEMA_VERSION = "1.0"
# Interim ball weights until a registry `ball-detector` is promoted: stock COCO YOLO26
# (`sports ball`, class 32). Ultralytics downloads it here on first use.
STOCK_BALL_WEIGHTS = WEIGHTS_DIR / "coco" / "yolo26s.pt"


class BallDetectConfig(BaseModel):
    """Dedicated ball pass. `full` runs the whole (rescaled) frame at once; `tiled` runs
    overlapping native-scale tiles. Frames shorter than `min_height` are upsampled first,
    so a 6-10 px ball in 360p film reaches a size the detector can see."""

    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)
    mode: Literal["full", "tiled"] = "full"
    min_height: int = Field(default=1080, ge=32)
    tile_size: int = Field(default=640, ge=64, multiple_of=32)
    tile_overlap: float = Field(default=0.25, ge=0, lt=0.9)
    # Low floor on purpose: the tracker chooses among candidates, so recall matters here.
    confidence: float = Field(default=0.05, gt=0, lt=1)
    top_k: int = Field(default=5, ge=1, le=50)
    device: str = "cpu"
    batch_size: int = Field(default=8, ge=1, le=256)
    max_detections: int = Field(default=50, ge=1)


class BallTrackConfig(BaseModel):
    """Offline ball path reconstruction. Distances are in player heights (median box
    height of the tracked people in that frame), so one setting works at 360p and 1080p."""

    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)
    min_score: float = Field(default=0.08, gt=0, lt=1)
    # A tracklet is kept only if one of its detections reaches this score.
    confirm_score: float = Field(default=0.25, gt=0, lt=1)
    min_tracklet_detections: int = Field(default=3, ge=1)
    # Ball diameter / player height. Real ratio ~0.24 m / 1.9 m = 0.13.
    size_ratio_range: tuple[float, float] = (0.03, 0.35)
    # Fastest plausible ball (a hard pass is ~15 m/s, about 8 player heights/s).
    max_speed_heights_per_s: float = Field(default=10.0, gt=0)
    # Hard gate around the last observation: base + max_speed x elapsed time.
    gate_base_heights: float = Field(default=0.25, gt=0)
    # Kalman association gate: squared Mahalanobis distance (13.8 = 99.9% for 2 dof).
    gate_chi2: float = Field(default=13.8, gt=0)
    # White-noise acceleration (player heights / s^2). In flight the ball follows gravity
    # closely; near a player it is dribbled or handled, which reverses it within frames.
    flight_accel_std: float = Field(default=3.0, gt=0)
    held_accel_std: float = Field(default=40.0, gt=0)
    # Center measurement noise, in ball diameters (at least 1 px).
    measurement_std_diameters: float = Field(default=0.25, gt=0)
    max_coast_s: float = Field(default=0.3, gt=0)
    # Tracklets spanning >= static_min_s that never leave a static_radius_heights disc are
    # fixed objects (scoreboard ball icon, orange cooler, rim padding).
    static_min_s: float = Field(default=1.5, gt=0)
    static_radius_heights: float = Field(default=0.08, gt=0)
    # Gaps up to this long are filled (interpolated=true); longer gaps stay missing.
    max_gap_s: float = Field(default=1.0, ge=0)
    # Gap ends within this distance of the same player's carry region follow that player.
    held_distance_heights: float = Field(default=0.35, ge=0)
    gravity_m_s2: float = Field(default=9.81, ge=0)
    player_height_m: float = Field(default=1.9, gt=0)


class PossessionConfig(BaseModel):
    """HMM over per-frame states {player track, in_air, unknown}. Costs are negative
    log-probabilities; distances are ball-to-carry-region in the holder's box heights."""

    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)
    roles: tuple[str, ...] = ("player",)
    carry_sigma: float = Field(default=0.25, gt=0)
    # Beyond this distance a player cannot be holding the ball.
    max_carry_distance: float = Field(default=0.9, gt=0)
    # in_air emission rises as the nearest carry distance passes this.
    in_air_distance: float = Field(default=0.45, gt=0)
    # Per-frame cost of keeping a holder while the ball is not seen; with
    # missing_unknown_cost this sets how long a holder survives an occlusion.
    missing_hold_cost: float = Field(default=0.25, ge=0)
    missing_unknown_cost: float = Field(default=0.0, ge=0)
    switch_cost: float = Field(default=6.0, ge=0)  # holder -> another holder directly
    air_cost: float = Field(default=2.0, ge=0)  # holder <-> in_air
    unknown_cost: float = Field(default=3.0, ge=0)  # any state <-> unknown
    # Holder segments shorter than this become in_air (if flanked by flight) or unknown.
    min_hold_s: float = Field(default=0.2, ge=0)


# --- Camera motion (tracking agent; see motion.py) -----------------------------------
# v1: KLT features outside people/overlays, forward-backward check, RANSAC homography,
# one H per processed frame (previous frame -> current frame), reset at shot cuts,
# measured against keyframes so chained steps do not drift.
# v2: overlay detection blurs before measuring the pan, so a sharp logo cannot hide it.
# v3: overlays are looked for in upright frames, spread over the film whatever time it starts at.
# v4: a turn and a zoom are fitted to the tracked points where a free homography isn't needed.
MOTION_VERSION = "klt-keyframe-turn-zoom-v4"


class MotionConfig(BaseModel):
    """Frame-to-frame camera motion. Thresholds are in pixels at the estimation scale
    (long side <= max_side) unless stated otherwise; none is calibrated on labels."""

    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)
    # Frames are downscaled so the long side is at most this before feature tracking.
    max_side: int = Field(default=640, ge=64)
    max_corners: int = Field(default=600, ge=10)
    quality_level: float = Field(default=0.01, gt=0, lt=1)
    min_distance: int = Field(default=7, ge=1)
    # Forward-backward KLT consistency, and RANSAC reprojection threshold.
    max_flow_error: float = Field(default=1.0, gt=0)
    ransac_threshold: float = Field(default=1.5, gt=0)
    min_inliers: int = Field(default=25, ge=4)
    min_inlier_ratio: float = Field(default=0.3, ge=0, le=1)
    # Plausibility of one inter-frame step: zoom factor, corner shift as a fraction of
    # the image diagonal, and projective distortion across the frame.
    max_scale_change: float = Field(default=1.15, gt=1)
    max_shift: float = Field(default=0.2, gt=0, le=1)
    max_perspective: float = Field(default=0.08, gt=0)
    # A new keyframe is taken when fewer than this fraction of its features remain inliers.
    rekey_fraction: float = Field(default=0.5, gt=0, le=1)
    # Detected people are masked out of the features, grown by this fraction of their
    # size; boxes below the confidence are ignored.
    people_margin: float = Field(default=0.15, ge=0)
    people_min_confidence: float = Field(default=0.1, ge=0, le=1)
    # Static broadcast overlays (scoreboard bug, logo), from frames sampled by seeking.
    detect_overlays: bool = True
    overlay_samples: int = Field(default=40, ge=3, le=500)
    overlay_width: int = Field(default=320, ge=32)
    # Consecutive samples count as "camera moved" above this phase-correlation shift
    # (pixels at overlay_width); fewer moving pairs than the fraction -> no overlays.
    overlay_min_pan_px: float = Field(default=3.0, gt=0)
    overlay_min_moving_pairs: float = Field(default=0.2, ge=0, le=1)
    # Gray-level standard deviation across the samples below which a pixel is static.
    overlay_max_std: float = Field(default=6.0, gt=0)
    overlay_min_area: float = Field(default=0.001, gt=0, lt=1)
    overlay_padding: int = Field(default=2, ge=0)
    # A camera whose view wanders more than this fraction of the image diagonal within
    # a shot is reported as moving (camera_moving in the motion summary).
    moving_wander: float = Field(default=0.02, ge=0)


# --- Court mapping (M4) --------------------------------------------------------------
# v1: camera model, line style and court length chosen by fit; see court_solve.py.
# v2: small pictures take the usual length unless they clearly show another.
COURT_SOLVER_VERSION = "court-solver-v2"
# v1: camera of every frame from one checked calibration; see registration.py.
REGISTRATION_VERSION = "registration-v1"
# v1: foot points to court feet at 10 Hz, smoothed; see trajectories.py.
# v2: the foot point is the middle between the shoes, not the bottom middle of the box.
# v3: a player's usual height is the median of their boxes, not the 70th percentile.
TRAJECTORY_VERSION = "trajectories-v3"
# How far outside the lines somebody still counts as on the court (inbounders, foot error).
COURT_FILTER_MARGIN_FT = 3.0


class RegistrationConfig(BaseModel):
    """registration.py. Set by eye on three films; none is calibrated on hand-read points yet."""

    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)
    # A snap is good if this share of the lines in view lies on painted ones. Right cameras
    # reached 0.55 to 0.9 on our films and wrong ones up to 0.48. Also at least this share
    # of what is usual in the film, and with this many feet of line in view.
    min_alignment: float = Field(default=0.5, ge=0, le=1)
    usual_share: float = Field(default=0.7, ge=0, le=1)
    min_visible_ft: int = Field(default=50, ge=1)
    # How often the lines are looked at while the camera is known, and while it is lost.
    snap_every_s: float = Field(default=0.4, gt=0)
    look_up_every_s: float = Field(default=1.0, gt=0)
    # Longest time that measured camera motion alone may stand in for the lines.
    max_carry_s: float = Field(default=3.0, gt=0)
    # Two snaps that differ by more than this after motion between them can't both be right.
    max_disagreement_ft: float = Field(default=3.0, gt=0)
    # Pictures from all over the film that are searched for the court before the pass over it.
    survey_frames: int = Field(default=48, ge=0)
    survey_step_s: float = Field(default=4.0, gt=0)
    library_views: int = Field(default=32, ge=1)
    # Camera position and lens are fitted again if the survey found this many views.
    min_place_views: int = Field(default=6, ge=2)
    # Finding a view again by its features, at this picture width.
    features: int = Field(default=1200, ge=50)
    feature_width: int = Field(default=960, ge=160)
    min_matches: int = Field(default=12, ge=4)
    # Below this share of floor-colored pixels a picture is a close-up or the crowd.
    min_floor_share: float = Field(default=0.25, ge=0, le=1)
    # So is one where the median person is this much of its height: 0.6 to 0.9 in close-ups, at
    # most 0.37 where the court was found.
    close_up_height: float = Field(default=0.5, gt=0)


class TrajectoryConfig(BaseModel):
    """trajectories.py. Noise: measured on g001-a and g002-a boxes. Foot height: 85 hand-read
    people in g001-a, g002-a and g006-a. The rest: tuned on simulated players
    (tests/test_trajectories.py)."""

    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)
    rate_hz: float = Field(default=10.0, gt=0)
    # The middle between the shoes lies this share of the box's height above its bottom edge.
    # Each film alone would have 0.055 to 0.07.
    foot_height: float = Field(default=0.065, ge=0, lt=0.5)
    # Error of a foot point in pixels: a fixed part and a part of the player's height.
    noise_px: float = Field(default=0.5, gt=0)
    noise_heights: float = Field(default=0.025, ge=0)
    # For this long, frames repeat each other's error rather than adding knowledge.
    noise_correlation_s: float = Field(default=0.1, gt=0)
    # The player's usual box height is taken from this long around each moment.
    height_window_s: float = Field(default=4.0, gt=0)
    # How freely players change speed, (ft/s^2)^2 * s. Lower is smoother and rounds off cuts.
    accel_density: float = Field(default=150.0, gt=0)
    # Points this many standard deviations off the curve count a quarter. Above it, where
    # jumps and hidden feet put them, sooner.
    outlier_sigmas: float = Field(default=2.0, gt=0)
    outlier_sigmas_up: float = Field(default=1.2, gt=0)
    max_speed_ft_s: float = Field(default=30.0, gt=0)
    # Longest hole within a path, and the shortest path worth showing.
    max_gap_s: float = Field(default=1.0, gt=0)
    min_path_s: float = Field(default=0.5, gt=0)
    # Boxes that end this close to the picture's bottom edge are cut off: no feet.
    edge_px: float = Field(default=2.0, ge=0)
    # Foot points farther outside the lines say nothing about the game.
    max_outside_ft: float = Field(default=15.0, ge=0)
