"""Frame-to-frame camera motion as one homography per processed frame.

Stable contract (the court stage chains these to propagate its calibration):

- ``estimate_motion(prev_gray, gray, mask=None, config=None) -> MotionEstimate``.
  ``MotionEstimate.H`` is a 3x3 float64 homography that maps PREVIOUS-frame pixel
  coordinates to CURRENT-frame pixel coordinates (``H[2, 2] == 1``). ``mask`` has the
  previous frame's shape; nonzero pixels may supply features. Build it with
  ``motion_mask`` so detected people and static overlays (scoreboard, channel logo)
  are excluded. ``ok=False`` means the estimate failed or was implausible: ``H`` is
  then the identity and must not be trusted.
- ``camera_motion.json`` (``compute_camera_motion``): one entry per processed frame.
  Entry k holds H from processed frame k-1 to frame k. ``reset: true`` marks the
  first frame and the first frame after each shot cut; there H is the identity and
  ``ok`` is false, so a chain must restart there. The artifact is measured against
  keyframes (``KeyframeMotion``), so chaining its steps does not accumulate drift
  while a keyframe lasts; a fixed camera keeps a single keyframe.
- ``CameraMotion.load(path)`` reads it; ``CameraMotion.cumulative()`` returns, per
  frame, the homography from its shot's first frame to that frame.
- ``CameraMotion.cumulative_shift_zoom()`` is the same with every step reduced to a shift
  and a zoom, for the tracker's pan correction (see ``shift_and_zoom``).

Why one homography is enough: an operated camera on a tripod pans, tilts and zooms
about (nearly) its optical centre, and pure rotation + zoom moves every scene point,
floor or stands, by the same homography. A camera that translates (handheld, a
moving rig) adds parallax; then the estimate is dominated by whatever textured
plane has the most features, usually the crowd, and the court agent should refine
against court lines.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from itertools import pairwise, zip_longest
from pathlib import Path

import cv2
import numpy as np

from tracking.config import MOTION_VERSION, DecodeConfig, MotionConfig, ShotConfig
from tracking.decode import _TURNS, VideoReader
from tracking.schemas import CameraMotionArtifact, CameraMotionFrame, VideoMetadata
from tracking.shots import ShotDetector

IDENTITY = np.eye(3, dtype=np.float64)
Box = tuple[float, float, float, float]
FIRST_FOCAL = 1.5  # in picture widths, until the film shows better
# Movements are a turn and a zoom unless a free homography is this many pixels closer.
MAX_TURN_ERROR = 0.15
# A broadcast graphic stays put in at least this share of the sampled camera movements.
OVERLAY_SHARE = 0.7
LK_PARAMS = {
    "winSize": (21, 21),
    "maxLevel": 3,
    "criteria": (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01),
}


@dataclass(frozen=True, eq=False)
class MotionEstimate:
    """Homography from the previous frame's pixels to the current frame's pixels."""

    H: np.ndarray
    inliers: int
    ok: bool


def failed(inliers: int = 0) -> MotionEstimate:
    return MotionEstimate(IDENTITY.copy(), int(inliers), False)


def to_gray(image: np.ndarray) -> np.ndarray:
    return image if image.ndim == 2 else cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)


def motion_mask(
    shape: tuple[int, ...],
    people: Iterable[Sequence[float]] = (),
    overlays: Iterable[Sequence[float]] = (),
    people_margin: float = 0.15,
) -> np.ndarray:
    """uint8 mask (255 = usable) excluding expanded people boxes and overlay boxes."""
    height, width = shape[:2]
    mask = np.full((height, width), 255, np.uint8)
    for box in people:
        x1, y1, x2, y2 = (float(v) for v in box[:4])
        dx, dy = (x2 - x1) * people_margin, (y2 - y1) * people_margin
        _fill(mask, (x1 - dx, y1 - dy, x2 + dx, y2 + dy))
    for box in overlays:
        _fill(mask, box)
    return mask


def _fill(mask: np.ndarray, box: Sequence[float]):
    height, width = mask.shape
    x1, y1 = max(int(np.floor(box[0])), 0), max(int(np.floor(box[1])), 0)
    x2, y2 = min(int(np.ceil(box[2])), width), min(int(np.ceil(box[3])), height)
    if x2 > x1 and y2 > y1:
        mask[y1:y2, x1:x2] = 0


def plausible(H: np.ndarray, width: int, height: int, config: MotionConfig) -> bool:
    """Reject warps a real pan/tilt/zoom cannot produce between consecutive frames."""
    if not np.isfinite(H).all() or abs(H[2, 2]) < 1e-12:
        return False
    H = H / H[2, 2]
    scale = float(np.sqrt(abs(np.linalg.det(H[:2, :2]))))
    if not 1 / config.max_scale_change <= scale <= config.max_scale_change:
        return False
    if abs(H[2, 0]) * width + abs(H[2, 1]) * height > config.max_perspective:
        return False
    corners = np.array([[0, 0], [width, 0], [width, height], [0, height]], np.float64)
    moved = apply_homography(H, corners)
    shift = float(np.linalg.norm(moved - corners, axis=1).max())
    return shift <= config.max_shift * float(np.hypot(width, height))


def apply_homography(H: np.ndarray, points: np.ndarray) -> np.ndarray:
    """Map (N, 2) pixel points through a 3x3 homography."""
    points = np.asarray(points, np.float64).reshape(-1, 2)
    homogeneous = np.column_stack((points, np.ones(len(points)))) @ np.asarray(H).T
    return homogeneous[:, :2] / homogeneous[:, 2:3]


def shift_and_zoom(H: np.ndarray, width: int, height: int) -> np.ndarray:
    """The part of one step that only shifts and zooms the picture, as a 3x3 matrix.

    Chained homographies can't take boxes back over a long pan: past about 90 degrees from
    the first view a point has no place in it, and long before that boxes are stretched.
    Shifts and zooms keep every box a box of the same shape, however far the camera went.
    What they leave out of a single step (at the picture's sides, a fraction of a turning
    camera's movement) is small, and a tracker only looks back about a second.
    """
    # Halfway between centre and border, so the error is spread over the picture.
    points = np.array([[width * x, height * y] for x in (0.25, 0.75) for y in (0.25, 0.75)])
    moved = apply_homography(H, points)
    centre, moved_centre = points.mean(axis=0), moved.mean(axis=0)
    around = points - centre
    zoom = float(((moved - moved_centre) * around).sum() / (around**2).sum())
    dx, dy = moved_centre - zoom * centre
    return np.array([[zoom, 0.0, dx], [0.0, zoom, dy], [0.0, 0.0, 1.0]])


def estimation_scale(shape: tuple[int, ...], config: MotionConfig) -> float:
    return min(1.0, config.max_side / max(shape[:2]))


def downscale(image: np.ndarray, scale: float, *, nearest: bool = False) -> np.ndarray:
    if scale >= 1.0:
        return image
    height, width = image.shape[:2]
    size = (max(1, round(width * scale)), max(1, round(height * scale)))
    return cv2.resize(image, size, interpolation=cv2.INTER_NEAREST if nearest else cv2.INTER_AREA)


def to_full_resolution(H_small: np.ndarray, scale: float) -> np.ndarray:
    """H in full-resolution pixels = S^-1 H_small S, S scaling full-resolution pixels down."""
    S = np.diag((scale, scale, 1.0))
    H = np.linalg.inv(S) @ H_small @ S
    return H / H[2, 2]


def to_small(H: np.ndarray, scale: float) -> np.ndarray:
    S = np.diag((scale, scale, 1.0))
    H_small = S @ H @ np.linalg.inv(S)
    return H_small / H_small[2, 2]


def find_features(small: np.ndarray, small_mask: np.ndarray | None, config: MotionConfig):
    """(N, 1, 2) float32 corners on usable pixels, or None when there are too few."""
    if small_mask is not None:
        small_mask = (np.asarray(small_mask) > 0).astype(np.uint8) * 255
    points = cv2.goodFeaturesToTrack(
        small,
        maxCorners=config.max_corners,
        qualityLevel=config.quality_level,
        minDistance=config.min_distance,
        mask=small_mask,
        blockSize=7,
    )
    if points is None or len(points) < config.min_inliers:
        return None
    return points.astype(np.float32)


def track_and_fit(
    source: np.ndarray,
    target: np.ndarray,
    points: np.ndarray,
    config: MotionConfig,
    initial: np.ndarray | None = None,
    focal: float | None = None,
) -> tuple[np.ndarray | None, int, tuple[float, float] | None]:
    """KLT ``points`` from ``source`` into ``target`` (both at estimation scale), keep
    forward-backward consistent tracks, fit a RANSAC homography, and to its inliers a camera
    that turns and zooms. ``initial`` holds predicted target positions (for large
    keyframe-to-frame displacements), ``focal`` the focal length of ``source`` if known.
    Also returns the focal lengths of both pictures."""
    if initial is None:
        forward, status, _ = cv2.calcOpticalFlowPyrLK(source, target, points, None, **LK_PARAMS)
    else:
        guess = np.asarray(initial, np.float32).reshape(-1, 1, 2).copy()
        forward, status, _ = cv2.calcOpticalFlowPyrLK(
            source, target, points, guess, flags=cv2.OPTFLOW_USE_INITIAL_FLOW, **LK_PARAMS
        )
    backward, back_status, _ = cv2.calcOpticalFlowPyrLK(
        target, source, forward, points.copy(), flags=cv2.OPTFLOW_USE_INITIAL_FLOW, **LK_PARAMS
    )
    error = np.linalg.norm((points - backward).reshape(-1, 2), axis=1)
    good = (status.reshape(-1) == 1) & (back_status.reshape(-1) == 1)
    good &= error < config.max_flow_error
    if int(good.sum()) < config.min_inliers:
        return None, 0, None
    src, dst = points.reshape(-1, 2)[good], forward.reshape(-1, 2)[good]
    H, inlier_mask = cv2.findHomography(
        src, dst, cv2.RANSAC, config.ransac_threshold, maxIters=2000, confidence=0.995
    )
    if H is None or inlier_mask is None:
        return None, 0, None
    inliers = int(inlier_mask.sum())
    if inliers < config.min_inliers or inliers < config.min_inlier_ratio * len(src):
        return None, inliers, None
    H = H / H[2, 2]
    kept = inlier_mask.ravel() > 0
    src, dst = src[kept], dst[kept]
    size = source.shape[1::-1]
    turned, *focals = turn_and_zoom(src, dst, size, focal or FIRST_FOCAL * size[0])

    def error(M):
        return float(np.median(np.linalg.norm(apply_homography(M, src) - dst, axis=1)))

    # A camera that also moves needs the free homography.
    if error(turned) <= error(H) + MAX_TURN_ERROR:
        H = turned
    return H, inliers, (focals[0], focals[1])


def turn_and_zoom(
    src: np.ndarray, dst: np.ndarray, size: tuple[int, int], focal: float
) -> tuple[np.ndarray, float, float]:
    """The movement of a camera that only turns and zooms, fitted to tracked points.

    Returns H and the focal lengths before and after, in pixels. ``focal`` is what is known of
    the first; it decides as long as the camera hasn't turned far enough to show it.
    """
    centre = np.array(size) / 2
    points = np.column_stack((np.asarray(src, np.float64) - centre, np.ones(len(src))))
    target = (np.asarray(dst, np.float64) - centre).T
    turn, before, after = np.eye(3), focal, focal
    for _ in range(4):
        rays = points / (before, before, 1.0)
        X, Y, Z = turn @ rays.T
        u, v = after * X / Z, after * Y / Z
        rest = target - (u, v)
        weight = 1 / np.maximum(1.0, np.hypot(*rest) / 0.5)  # Huber: a player counts little
        # A longer lens before the turn: its rays are less steep, and the one after grows along.
        dX, dY, dZ = turn[:, :2] @ -rays[:, :2].T
        du = (after * dX - u * dZ) / Z + u
        dv = (after * dY - v * dZ) / Z + v
        J = np.hstack(
            (
                (-u * v / after, after + u * u / after, -v, du, u),
                (-after - v * v / after, u * v / after, u, dv, v),
            )
        )
        weighted = J * np.concatenate((weight, weight))
        A, b = weighted @ J.T, weighted @ rest.ravel()
        A[3, 3] += 100.0
        b[3] += 100.0 * np.log(focal / before)
        step = np.linalg.solve(A + 1e-9 * np.eye(5), b)
        turn = cv2.Rodrigues(step[:3])[0] @ turn
        before *= float(np.exp(np.clip(step[3], -0.3, 0.3)))
        after *= float(np.exp(np.clip(step[3] + step[4], -0.3, 0.3)))
    to_centre = np.array([[1, 0, -centre[0]], [0, 1, -centre[1]], [0, 0, 1.0]])
    H = np.diag((after, after, 1.0)) @ turn @ np.diag((1 / before, 1 / before, 1.0))
    H = np.linalg.inv(to_centre) @ H @ to_centre
    return H / H[2, 2], before, after


def estimate_motion(
    prev_gray: np.ndarray,
    gray: np.ndarray,
    mask: np.ndarray | None = None,
    config: MotionConfig | None = None,
) -> MotionEstimate:
    """KLT features on usable pixels -> forward/backward check -> RANSAC homography."""
    config = config or MotionConfig()
    prev_gray, gray = to_gray(prev_gray), to_gray(gray)
    if prev_gray.shape != gray.shape:
        raise ValueError("Both frames must have the same size")
    if mask is not None and mask.shape[:2] != prev_gray.shape[:2]:
        raise ValueError("The mask must have the previous frame's size")
    height, width = prev_gray.shape[:2]
    scale = estimation_scale(prev_gray.shape, config)
    prev_small, small = downscale(prev_gray, scale), downscale(gray, scale)
    small_mask = None if mask is None else downscale(mask, scale, nearest=True)
    points = find_features(prev_small, small_mask, config)
    if points is None:
        return failed()
    H_small, inliers, _ = track_and_fit(prev_small, small, points, config)
    if H_small is None:
        return failed(inliers)
    H = to_full_resolution(H_small, scale)
    if not plausible(H, width, height, config):
        return failed(inliers)
    return MotionEstimate(H.astype(np.float64), inliers, True)


class KeyframeMotion:
    """Per-frame motion measured against a keyframe, so errors do not accumulate.

    Features found once in the keyframe are tracked into every later frame (seeded
    by the predicted homography), giving H(keyframe -> frame) directly; the reported
    step is H(key -> frame) @ H(key -> previous)^-1, so chaining the steps telescopes
    back to the keyframe estimate. A new keyframe is taken when too few keyframe
    features survive (pan, zoom, occlusion) or the fit fails; that step falls back to
    a pairwise estimate. A fixed camera keeps one keyframe and never drifts.
    """

    def __init__(self, config: MotionConfig):
        self.config = config
        self.key_small = None
        self.key_points = None
        self.H_key_prev = IDENTITY.copy()
        self.last_step = IDENTITY.copy()
        self.keyframes = 0
        # Focal lengths at estimation scale: the keyframe's, and that of the latest frame.
        self.key_focal = self.focal = None

    def start(self, gray: np.ndarray, mask: np.ndarray | None = None):
        """Begin a chain (first frame or after a cut) with ``gray`` as the keyframe."""
        self.last_step = IDENTITY.copy()
        self.focal = None
        self._rekey(gray, mask)

    def _rekey(self, gray: np.ndarray, mask: np.ndarray | None):
        scale = estimation_scale(gray.shape, self.config)
        self.key_small = downscale(gray, scale)
        small_mask = None if mask is None else downscale(mask, scale, nearest=True)
        self.key_points = find_features(self.key_small, small_mask, self.config)
        self.H_key_prev = IDENTITY.copy()
        self.key_focal = self.focal
        self.keyframes += 1

    def update(
        self,
        prev_gray: np.ndarray,
        gray: np.ndarray,
        prev_mask: np.ndarray | None = None,
        mask: np.ndarray | None = None,
    ) -> MotionEstimate:
        """Motion from ``prev_gray`` (the previous processed frame) to ``gray``.

        ``prev_mask``/``mask`` exclude people and overlays in the previous and the
        current frame (the current one is used if this frame becomes a keyframe).
        """
        config = self.config
        height, width = gray.shape[:2]
        scale = estimation_scale(gray.shape, config)
        estimate = None
        if self.key_points is not None:
            small = downscale(gray, scale)
            predicted = self.last_step @ self.H_key_prev
            guess = apply_homography(to_small(predicted, scale), self.key_points.reshape(-1, 2))
            H_small, inliers, focals = track_and_fit(
                self.key_small, small, self.key_points, config, guess, self.key_focal
            )
            if H_small is not None:
                H_key = to_full_resolution(H_small, scale)
                step = H_key @ np.linalg.inv(self.H_key_prev)
                step = step / step[2, 2]
                if plausible(step, width, height, config):
                    estimate = MotionEstimate(step, inliers, True)
                    self.H_key_prev = H_key
                    # Half a picture to ten: beyond, the lens is not what the film shows.
                    low, high = 0.5 * small.shape[1], 10.0 * small.shape[1]
                    self.key_focal, self.focal = np.clip(focals, low, high).tolist()
                    if inliers < config.rekey_fraction * len(self.key_points):
                        self._rekey(gray, mask)
        if estimate is None:
            estimate = estimate_motion(prev_gray, gray, prev_mask, config)
            self._rekey(gray, mask)
        self.last_step = estimate.H if estimate.ok else IDENTITY.copy()
        return estimate


def _phase_shift(first: np.ndarray, second: np.ndarray) -> float:
    window = cv2.createHanningWindow(first.shape[::-1], cv2.CV_32F)
    # Phase correlation weighs all spatial frequencies equally, so a sharp static logo
    # outvotes a softer moving scene and hides the pan. Blurring drops the logo's edges.
    # The blur also returns new arrays, which matters: phaseCorrelate windows float32
    # inputs IN PLACE; never hand it caller arrays.
    (dx, dy), _ = cv2.phaseCorrelate(
        cv2.GaussianBlur(np.asarray(first, np.float32), (0, 0), 3.0),
        cv2.GaussianBlur(np.asarray(second, np.float32), (0, 0), 3.0),
        window,
    )
    return float(np.hypot(dx, dy))


def detect_static_overlays(gray_frames: Sequence[np.ndarray], config: MotionConfig) -> list[Box]:
    """Boxes (full-resolution pixels) of regions that stay fixed while the scene moves.

    Broadcast graphics (scoreboard bug, channel logo) do not move when the camera
    pans, so they bias motion estimates toward "no motion" and are not players.
    Gate: the camera must have clearly moved (phase correlation) between enough pairs
    of consecutive samples; a fixed camera returns no overlays, however much the
    players or the gym lighting change. Then a pixel that most of those movements leave
    alone, on an edge, is overlay. Not all of them: replays often go without it.
    """
    if len(gray_frames) < 3:
        return []
    height, width = gray_frames[0].shape[:2]
    scale = min(1.0, config.overlay_width / width)
    small_frames = [downscale(to_gray(frame), scale) for frame in gray_frames]
    stack = np.stack(small_frames).astype(np.float32)
    moved = [(a, b) for a, b in pairwise(stack) if _phase_shift(a, b) > config.overlay_min_pan_px]
    if len(moved) < max(2, config.overlay_min_moving_pairs * (len(stack) - 1)):
        return []
    stays = sum((np.abs(a - b) < 1.5 * config.overlay_max_std).astype(int) for a, b in moved)
    static = stays >= OVERLAY_SHARE * len(moved)
    # Overlays carry text/edges; flat static areas (letterbox bars) are skipped.
    edges = np.mean([cv2.Canny(small, 60, 160) > 0 for small in small_frames], axis=0)
    candidate = static & (edges > 0.2)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (7, 7))
    candidate = cv2.morphologyEx(candidate.astype(np.uint8), cv2.MORPH_CLOSE, kernel)
    count, _, stats, _ = cv2.connectedComponentsWithStats(candidate, connectivity=8)
    boxes = []
    min_area = config.overlay_min_area * candidate.size
    pad = config.overlay_padding
    for index in range(1, count):
        x, y, w, h, area = stats[index]
        if area < min_area:
            continue
        boxes.append(
            (
                max(0.0, (x - pad) / scale),
                max(0.0, (y - pad) / scale),
                min(float(width), (x + w + pad) / scale),
                min(float(height), (y + h + pad) / scale),
            )
        )
    return sorted(boxes)


def sample_gray_frames(video: Path, count: int) -> list[np.ndarray]:
    """``count`` grayscale frames spread over the video, read by seeking (no full decode).

    Upright, because the overlays found in them are masked in VideoReader's frames."""
    import av

    frames = []
    # Titles that aren't UTF-8 don't matter here either (see decode.py).
    with av.open(str(video), metadata_errors="replace") as container:
        stream = container.streams.video[0]
        stream.thread_type = "AUTO"
        start = float((stream.start_time or 0) * stream.time_base)
        end = (
            start + float(stream.duration * stream.time_base)
            if stream.duration
            else float(container.duration or 0) / 1e6  # Matroska's counts from zero
        )
        if end <= start:
            return frames
        for k in range(count):
            target = start + (end - start) * (k + 0.5) / count
            container.seek(int(target / stream.time_base), stream=stream, backward=True)
            for frame in container.decode(stream):
                if frame.time is None or frame.time >= target:
                    gray = frame.to_ndarray(format="gray")
                    turn = _TURNS.get(frame.rotation % 360)
                    frames.append(gray if turn is None else cv2.rotate(gray, turn))
                    break
    return frames


def _people_boxes(record: dict, min_confidence: float) -> list[list[float]]:
    return [row[:4] for row in record["detections"] if row[4] >= min_confidence]


def compute_camera_motion(
    video: Path,
    detections: Path,
    output: Path,
    header: dict,
    decode_config: DecodeConfig,
    shot_config: ShotConfig,
    config: MotionConfig,
) -> dict:
    """Write camera_motion.json for every processed frame; return summary stats.

    People boxes come from the cached detections of the same frame; shot cuts come
    from a ShotDetector with the tracking stage's settings, so both stages restart at
    the same frames.
    """
    from tracking.artifacts import tracks_writer

    overlays = (
        detect_static_overlays(sample_gray_frames(video, config.overlay_samples), config)
        if config.detect_overlays
        else []
    )
    shots = ShotDetector(shot_config)
    keyframes = KeyframeMotion(config)
    stats = {"frames": 0, "ok": 0, "resets": 0}
    inliers, shifts = [], []
    top = {
        "schema_version": "1.0",
        "motion_version": MOTION_VERSION,
        "video": header["video"],
        "provenance": header["provenance"],
        "overlay_boxes": [list(map(float, box)) for box in overlays],
    }
    previous, previous_mask = None, None
    with (
        VideoReader(video, decode_config) as reader,
        Path(detections).open(encoding="utf-8") as detections_file,
        tracks_writer(output, top) as save_frame,
    ):
        width, height = reader.metadata.width, reader.metadata.height
        centre = np.array([[width / 2, height / 2]])
        for frame, line in zip_longest(reader, detections_file):
            if frame is None or line is None:
                raise ValueError("Cached detections do not match the decoded frame count")
            record = json.loads(line)
            if record["frame_index"] != frame.index:
                raise ValueError("Cached detections do not match the video frames")
            gray = to_gray(frame.image)
            mask = motion_mask(
                gray.shape,
                _people_boxes(record, config.people_min_confidence),
                overlays,
                config.people_margin,
            )
            cut = shots.update(frame.index, frame.timestamp_s, frame.image)
            if previous is None or cut is not None:
                estimate, reset = failed(), True
                keyframes.start(gray, mask)
                stats["resets"] += 1
            else:
                estimate, reset = keyframes.update(previous, gray, previous_mask, mask), False
                if estimate.ok:
                    stats["ok"] += 1
                    inliers.append(estimate.inliers)
                    moved = apply_homography(estimate.H, centre)
                    shifts.append(float(np.linalg.norm(moved - centre)))
            save_frame(
                CameraMotionFrame(
                    frame_index=frame.index,
                    timestamp_s=frame.timestamp_s,
                    H=tuple(tuple(float(v) for v in row) for row in estimate.H),
                    ok=estimate.ok,
                    inliers=estimate.inliers,
                    reset=reset,
                )
            )
            stats["frames"] += 1
            previous, previous_mask = gray, mask
    estimable = stats["frames"] - stats["resets"]
    shift = np.asarray(shifts) if shifts else np.zeros(1)
    # How far the view wanders within a shot: the current image centre, mapped back
    # into the shot's first frame, versus that frame's centre.
    wander = max(
        (
            float(np.linalg.norm(apply_homography(np.linalg.inv(H), centre) - centre))
            for H in CameraMotion.load(output).cumulative().values()
        ),
        default=0.0,
    )
    diagonal = float(np.hypot(width, height))
    return {
        **stats,
        "estimable_frames": estimable,
        "ok_fraction": round(stats["ok"] / estimable, 4) if estimable else None,
        "keyframes": keyframes.keyframes,
        "median_inliers": float(np.median(inliers)) if inliers else 0.0,
        # Image-centre displacement per frame.
        "median_shift_px": round(float(np.median(shift)), 3),
        "p95_shift_px": round(float(np.percentile(shift, 95)), 3),
        "max_wander_px": round(wander, 1),
        "camera_moving": wander > config.moving_wander * diagonal,
        "overlay_boxes": [[round(v, 1) for v in box] for box in overlays],
    }


class CameraMotion:
    """Reader for camera_motion.json."""

    def __init__(self, artifact: CameraMotionArtifact):
        self.artifact = artifact
        self.frames = artifact.frames
        self.video: VideoMetadata = artifact.video
        self.overlay_boxes: list[Box] = [tuple(box) for box in artifact.overlay_boxes]
        self._by_index = {frame.frame_index: frame for frame in self.frames}

    @classmethod
    def load(cls, path: Path) -> CameraMotion:
        return cls(
            CameraMotionArtifact.model_validate_json(Path(path).read_text(encoding="utf-8"))
        )

    def estimate(self, frame_index: int) -> MotionEstimate:
        """H from the previous processed frame to ``frame_index``."""
        frame = self._by_index[frame_index]
        return MotionEstimate(np.asarray(frame.H, np.float64), frame.inliers, frame.ok)

    def is_reset(self, frame_index: int) -> bool:
        return self._by_index[frame_index].reset

    def cumulative(self) -> dict[int, np.ndarray]:
        """Per frame: H from its shot's first frame to it. Failed steps count as identity.

        Steps are keyframe-relative, so the chain only drifts at keyframe changes; over
        long pans, still re-anchor against the scene (court lines).
        """
        return self._chain(lambda H: H)

    def cumulative_shift_zoom(self) -> dict[int, np.ndarray]:
        """Like ``cumulative``, with each step reduced by ``shift_and_zoom`` first."""
        return self._chain(lambda H: shift_and_zoom(H, self.video.width, self.video.height))

    def _chain(self, step: Callable[[np.ndarray], np.ndarray]) -> dict[int, np.ndarray]:
        result, current = {}, IDENTITY.copy()
        for frame in self.frames:
            if frame.reset:
                current = IDENTITY.copy()
            elif frame.ok:
                current = step(np.asarray(frame.H, np.float64)) @ current
                current = current / current[2, 2]
            result[frame.frame_index] = current.copy()
        return result
