"""Physics-aware ball tracking: ballistic Kalman tracklets + gap interpolation (2.3b).

The ball is invisible for long stretches (in hands, behind bodies) and the detector
fires on heads, orange shoes, coolers and the scoreboard's ball icon. Frame-wise argmax
does not give a usable path; this reconstructs one offline, in four steps:

1. Candidates. ball_detect.py's top-k boxes per frame, kept if the score clears
   `min_score` and the diameter is plausible for a ball next to the people around it
   (`size_ratio_range` x local player height).
2. Tracklets. Every candidate is associated to a running tracklet or starts one.
   Each tracklet carries a Kalman filter on [x, y, vx, vy] (pixels, px/s) whose motion
   model switches with context: in flight, gravity enters as a known acceleration in
   image +y (g x local px-per-metre, from player heights) with little process noise;
   near a player's carry region it gets large acceleration noise and no gravity,
   because dribbles and handling reverse the ball within a few frames. Association is
   Hungarian on Mahalanobis distance, gated by chi-square AND by a physical speed cap.
   Tracklets end after `max_coast_s` unseen, and all of them end at a camera cut.
3. Selection. Tracklets with too few detections or no confident one are dropped, and
   so are static ones (long, never leaving a small disc, rarely near a player): those
   are fixed objects. The ball path is the max-weight set of tracklets that do not
   overlap in time (weighted interval scheduling; weight = summed detection score).
4. Gap fill (`max_gap_s`, never across a cut, never faster than `max_speed`): if both
   ends sit in the same player's carry region, the ball follows that player (its
   offset inside the box is interpolated); otherwise it follows a ballistic arc through
   both ends (x linear, y with gravity). Filled frames are `interpolated` with their
   method; everything else stays `missing`.

All distances are in local player heights (median box height of the nearest people),
so one configuration serves 360p and 1080p film. Image-space gravity is an
approximation: perspective foreshortening varies across the frame.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from itertools import pairwise

import numpy as np

from tracking.config import BallTrackConfig

STATES = ("observed", "interpolated", "missing")


# --------------------------------------------------------------------------- geometry


def carry_region(box: Sequence[float]) -> tuple[float, float, float, float]:
    """Where a ball held or dribbled by this person can be: shoulders to just below the
    feet, padded sideways by arm reach. Pixels, xyxy."""
    x1, y1, x2, y2 = box
    h = y2 - y1
    return x1 - 0.15 * h, y1 + 0.15 * h, x2 + 0.15 * h, y2 + 0.05 * h


def carry_distance(xy: Sequence[float], box: Sequence[float]) -> float:
    """Distance from a ball center to the person's carry region, in that box's heights."""
    x1, y1, x2, y2 = carry_region(box)
    dx = max(x1 - xy[0], 0.0, xy[0] - x2)
    dy = max(y1 - xy[1], 0.0, xy[1] - y2)
    return float(np.hypot(dx, dy) / max(box[3] - box[1], 1e-6))


@dataclass(frozen=True)
class People:
    """Person boxes in one frame (all roles): ids (M,), boxes (M, 4), roles."""

    ids: np.ndarray
    boxes: np.ndarray
    roles: tuple[str, ...] = ()

    @classmethod
    def empty(cls) -> People:
        return cls(np.empty(0, int), np.empty((0, 4)), ())

    def local_height(self, xy: Sequence[float], fallback: float, k: int = 3) -> float:
        if not len(self.boxes):
            return fallback
        feet = np.column_stack(((self.boxes[:, 0] + self.boxes[:, 2]) / 2, self.boxes[:, 3]))
        order = np.argsort(np.linalg.norm(feet - np.asarray(xy, float), axis=1))[:k]
        return float(np.median(self.boxes[order, 3] - self.boxes[order, 1]))

    def nearest_carry(self, xy: Sequence[float]) -> tuple[float, int | None]:
        """(smallest carry distance, its track id) over everyone in the frame."""
        best, owner = float("inf"), None
        for track_id, box in zip(self.ids, self.boxes):
            distance = carry_distance(xy, box)
            if distance < best:
                best, owner = distance, int(track_id)
        return best, owner


# --------------------------------------------------------------------------- Kalman filter


class BallKalman:
    """Constant velocity + known gravity input, discrete white-noise acceleration."""

    H = np.array([[1.0, 0, 0, 0], [0, 1.0, 0, 0]])

    def __init__(self, xy, t: float, position_std: float, velocity_std: float):
        self.x = np.array([xy[0], xy[1], 0.0, 0.0])
        self.P = np.diag([position_std**2] * 2 + [velocity_std**2] * 2)
        self.t = t

    def predict(self, t: float, gravity: float, accel_std: float):
        dt = t - self.t
        if dt <= 0:
            return
        F = np.eye(4)
        F[0, 2] = F[1, 3] = dt
        self.x = F @ self.x + np.array([0.0, 0.5 * gravity * dt * dt, 0.0, gravity * dt])
        q = accel_std**2
        block = np.array([[dt**4 / 4, dt**3 / 2], [dt**3 / 2, dt**2]]) * q
        Q = np.zeros((4, 4))
        Q[np.ix_([0, 2], [0, 2])] = block
        Q[np.ix_([1, 3], [1, 3])] = block
        self.P = F @ self.P @ F.T + Q
        self.t = t

    def mahalanobis2(self, z, measurement_std: float) -> float:
        S = self.H @ self.P @ self.H.T + np.eye(2) * measurement_std**2
        innovation = np.asarray(z, float) - self.H @ self.x
        return float(innovation @ np.linalg.solve(S, innovation))

    def update(self, z, measurement_std: float):
        S = self.H @ self.P @ self.H.T + np.eye(2) * measurement_std**2
        K = self.P @ self.H.T @ np.linalg.inv(S)
        self.x = self.x + K @ (np.asarray(z, float) - self.H @ self.x)
        self.P = (np.eye(4) - K @ self.H) @ self.P

    @property
    def position(self) -> np.ndarray:
        return self.x[:2]


# --------------------------------------------------------------------------- tracklets


@dataclass
class Tracklet:
    tracklet_id: int
    kf: BallKalman
    positions: list[int] = field(default_factory=list)  # sequence positions observed
    boxes: list[np.ndarray] = field(default_factory=list)  # (5,) xyxy + score
    heights: list[float] = field(default_factory=list)  # local player height there
    near_player: int = 0
    last_t: float = 0.0
    static: bool = False

    @property
    def weight(self) -> float:
        return float(sum(box[4] for box in self.boxes))

    @property
    def max_score(self) -> float:
        return float(max(box[4] for box in self.boxes))

    def centers(self) -> np.ndarray:
        boxes = np.asarray(self.boxes)
        return (boxes[:, :2] + boxes[:, 2:4]) / 2


def _center(box) -> np.ndarray:
    return np.array([(box[0] + box[2]) / 2, (box[1] + box[3]) / 2])


def _diameter(box) -> float:
    return float(max(box[2] - box[0], box[3] - box[1]))


@dataclass(frozen=True)
class BallFrameState:
    frame_index: int
    timestamp_s: float
    state: str
    xy: tuple[float, float] | None = None
    bbox_xyxy: tuple[float, float, float, float] | None = None
    score: float | None = None
    method: str | None = None  # detected | held | ballistic
    tracklet_id: int | None = None
    holder_hint: int | None = None  # player followed by a held fill

    def to_dict(self) -> dict:
        return {
            "frame_index": self.frame_index,
            "timestamp_s": self.timestamp_s,
            "state": self.state,
            "xy": None if self.xy is None else [round(v, 2) for v in self.xy],
            "bbox_xyxy": None if self.bbox_xyxy is None else [round(v, 2) for v in self.bbox_xyxy],
            "score": None if self.score is None else round(self.score, 4),
            "method": self.method,
            "tracklet_id": self.tracklet_id,
            "holder_hint": self.holder_hint,
        }


@dataclass
class BallTrackResult:
    frames: list[BallFrameState]
    tracklets: list[Tracklet]
    selected: list[int]
    stats: dict


def select_tracklets(tracklets: Sequence[Tracklet]) -> list[int]:
    """Max-weight subset with no two tracklets overlapping in time (interval scheduling)."""
    items = sorted(range(len(tracklets)), key=lambda i: tracklets[i].positions[-1])
    ends = [tracklets[i].positions[-1] for i in items]
    best = [0.0] * (len(items) + 1)
    take = [False] * len(items)
    previous = []
    for k, i in enumerate(items):
        start = tracklets[i].positions[0]
        # Last item (in end order) ending strictly before this one starts.
        p = int(np.searchsorted(ends, start, side="left"))
        previous.append(p)
        with_it = best[p] + tracklets[i].weight
        take[k] = with_it > best[k]
        best[k + 1] = max(best[k], with_it)
    chosen, k = [], len(items)
    while k > 0:
        if take[k - 1]:
            chosen.append(items[k - 1])
            k = previous[k - 1]
        else:
            k -= 1
    return sorted(chosen, key=lambda i: tracklets[i].positions[0])


def track_ball(
    frames: Sequence[tuple[int, float, np.ndarray]],
    people: Sequence[People],
    cuts: set[int],
    image_height: int,
    config: BallTrackConfig,
) -> BallTrackResult:
    """`frames`: (frame_index, timestamp_s, candidates (N, 5)); `people` aligned with it;
    `cuts`: frame indices where a new shot starts."""
    from scipy.optimize import linear_sum_assignment

    if len(frames) != len(people):
        raise ValueError("Ball detections and tracks must cover the same frames")
    fallback_height = 0.2 * image_height
    per_m = 1.0 / config.player_height_m
    active: list[Tracklet] = []
    finished: list[Tracklet] = []
    next_id = 0
    counts = {"candidates": 0, "rejected_score": 0, "rejected_size": 0}

    for position, ((frame_index, t, candidates), crowd) in enumerate(zip(frames, people)):
        if frame_index in cuts:
            finished.extend(active)
            active = []
        kept = []
        for box in np.asarray(candidates, float).reshape(-1, 5):
            counts["candidates"] += 1
            if box[4] < config.min_score:
                counts["rejected_score"] += 1
                continue
            height = crowd.local_height(_center(box), fallback_height)
            ratio = _diameter(box) / max(height, 1e-6)
            if not config.size_ratio_range[0] <= ratio <= config.size_ratio_range[1]:
                counts["rejected_size"] += 1
                continue
            kept.append((box, height))
        # Predict every running tracklet to this frame with its context's motion model.
        for tracklet in active:
            xy = tracklet.kf.position
            height = crowd.local_height(xy, tracklet.heights[-1])
            held = crowd.nearest_carry(xy)[0] <= config.held_distance_heights
            gravity = 0.0 if held else config.gravity_m_s2 * per_m * height
            accel = (config.held_accel_std if held else config.flight_accel_std) * height
            tracklet.kf.predict(t, gravity, accel)
        cost = np.full((len(active), len(kept)), np.inf)
        for r, tracklet in enumerate(active):
            for c, (box, height) in enumerate(kept):
                center = _center(box)
                reach = height * (config.gate_base_heights
                                  + config.max_speed_heights_per_s * (t - tracklet.last_t))
                if np.linalg.norm(center - tracklet.centers()[-1]) > reach:
                    continue
                std = max(1.0, config.measurement_std_diameters * _diameter(box))
                d2 = tracklet.kf.mahalanobis2(center, std)
                if d2 <= config.gate_chi2:
                    cost[r, c] = d2 - 2.0 * np.log(max(box[4], 1e-3))
        matched_cols = set()
        if cost.size and np.isfinite(cost).any():
            rows, cols = linear_sum_assignment(np.where(np.isfinite(cost), cost, 1e9))
            for r, c in zip(rows, cols):
                if not np.isfinite(cost[r, c]):
                    continue
                box, height = kept[c]
                tracklet = active[r]
                std = max(1.0, config.measurement_std_diameters * _diameter(box))
                tracklet.kf.update(_center(box), std)
                _observe(tracklet, position, box, height, t, crowd, config)
                matched_cols.add(c)
        for c, (box, height) in enumerate(kept):
            if c in matched_cols:
                continue
            tracklet = Tracklet(
                next_id,
                BallKalman(_center(box), t, height * config.gate_base_heights / 2,
                           height * config.max_speed_heights_per_s / 2),
            )
            next_id += 1
            _observe(tracklet, position, box, height, t, crowd, config)
            active.append(tracklet)
        still = []
        for tracklet in active:
            (still if t - tracklet.last_t <= config.max_coast_s else finished).append(tracklet)
        active = still
    finished.extend(active)
    finished.sort(key=lambda tr: tr.tracklet_id)

    valid = []
    for tracklet in finished:
        if len(tracklet.positions) < config.min_tracklet_detections:
            continue
        if tracklet.max_score < config.confirm_score:
            continue
        tracklet.static = _is_static(tracklet, frames, config)
        if not tracklet.static:
            valid.append(tracklet)
    chosen = [valid[i] for i in select_tracklets(valid)]
    states = _assemble(frames, people, cuts, chosen, image_height, config)
    stats = {
        **counts,
        "tracklets": len(finished),
        "valid_tracklets": len(valid),
        "static_tracklets": sum(tr.static for tr in finished),
        "selected_tracklets": len(chosen),
        **{f"frames_{s}": sum(f.state == s for f in states) for s in STATES},
        "frames_interpolated_held": sum(f.method == "held" for f in states),
        "frames_interpolated_ballistic": sum(f.method == "ballistic" for f in states),
    }
    return BallTrackResult(states, finished, [tr.tracklet_id for tr in chosen], stats)


def _observe(tracklet, position, box, height, t, crowd: People, config):
    tracklet.positions.append(position)
    tracklet.boxes.append(np.asarray(box, float))
    tracklet.heights.append(height)
    tracklet.last_t = t
    tracklet.near_player += crowd.nearest_carry(_center(box))[0] <= config.held_distance_heights


def _is_static(tracklet: Tracklet, frames, config: BallTrackConfig) -> bool:
    duration = frames[tracklet.positions[-1]][1] - frames[tracklet.positions[0]][1]
    if duration < config.static_min_s:
        return False
    centers = tracklet.centers()
    spread = np.linalg.norm(centers - np.median(centers, axis=0), axis=1).max()
    if spread > config.static_radius_heights * float(np.median(tracklet.heights)):
        return False
    # A ball held still by a player (free throw routine) is near that player.
    return tracklet.near_player < 0.5 * len(tracklet.positions)


def _assemble(frames, people, cuts, chosen, image_height, config) -> list[BallFrameState]:
    observed: dict[int, tuple[np.ndarray, int]] = {}
    for tracklet in chosen:
        for position, box in zip(tracklet.positions, tracklet.boxes):
            observed[position] = (box, tracklet.tracklet_id)
    states: list[BallFrameState | None] = [None] * len(frames)
    for position, (box, tracklet_id) in observed.items():
        frame_index, t, _ = frames[position]
        center = _center(box)
        states[position] = BallFrameState(
            frame_index, t, "observed", (float(center[0]), float(center[1])),
            tuple(float(v) for v in box[:4]), float(box[4]), "detected", tracklet_id,
        )
    cut_positions = [p for p, (frame_index, _, _) in enumerate(frames) if frame_index in cuts]
    anchors = sorted(observed)
    for a, b in pairwise(anchors):
        if b - a < 2:
            continue
        if any(a < p <= b for p in cut_positions):
            continue
        t0, t1 = frames[a][1], frames[b][1]
        gap = t1 - t0
        if gap > config.max_gap_s:
            continue
        p0, p1 = _center(observed[a][0]), _center(observed[b][0])
        h0 = people[a].local_height(p0, 0.2 * image_height)
        h1 = people[b].local_height(p1, 0.2 * image_height)
        if np.linalg.norm(p1 - p0) > (h0 + h1) / 2 * config.max_speed_heights_per_s * gap:
            continue
        holder = _shared_holder(people[a], people[b], p0, p1, config)
        for position in range(a + 1, b):
            frame_index, t, _ = frames[position]
            u = (t - t0) / gap
            if holder is not None:
                xy = _follow_holder(people, a, b, position, holder, p0, p1, u)
                method = "held"
            else:
                gravity = config.gravity_m_s2 / config.player_height_m * (h0 + h1) / 2
                tau = t - t0
                vy = (p1[1] - p0[1] - 0.5 * gravity * gap * gap) / gap
                xy = np.array([p0[0] + u * (p1[0] - p0[0]),
                               p0[1] + vy * tau + 0.5 * gravity * tau * tau])
                method = "ballistic"
            if not 0 <= xy[1] < image_height * 4:  # absurd arcs stay missing
                continue
            states[position] = BallFrameState(
                frame_index, t, "interpolated", (float(xy[0]), float(xy[1])), None, None,
                method, None, holder,
            )
    return [
        state or BallFrameState(frames[p][0], frames[p][1], "missing")
        for p, state in enumerate(states)
    ]


def _shared_holder(start: People, end: People, p0, p1, config) -> int | None:
    near0 = {int(i) for i, box in zip(start.ids, start.boxes)
             if carry_distance(p0, box) <= config.held_distance_heights}
    near1 = {int(i) for i, box in zip(end.ids, end.boxes)
             if carry_distance(p1, box) <= config.held_distance_heights}
    shared = near0 & near1
    if not shared:
        return None
    # Closest at both ends.
    def score(track_id):
        b0 = start.boxes[list(start.ids).index(track_id)]
        b1 = end.boxes[list(end.ids).index(track_id)]
        return carry_distance(p0, b0) + carry_distance(p1, b1)

    return min(shared, key=score)


def _follow_holder(people, a, b, position, holder, p0, p1, u) -> np.ndarray:
    def relative(crowd: People, xy):
        box = crowd.boxes[list(crowd.ids).index(holder)]
        w, h = box[2] - box[0], box[3] - box[1]
        return np.array([(xy[0] - box[0]) / w, (xy[1] - box[1]) / h])

    offset = (1 - u) * relative(people[a], p0) + u * relative(people[b], p1)
    crowd = people[position]
    ids = list(crowd.ids)
    if holder not in ids:
        return (1 - u) * np.asarray(p0) + u * np.asarray(p1)
    box = crowd.boxes[ids.index(holder)]
    return np.array([box[0] + offset[0] * (box[2] - box[0]),
                     box[1] + offset[1] * (box[3] - box[1])])


# --------------------------------------------------------------------------- artifact IO


def people_from_tracks(tracks_frames: Sequence[dict]) -> list[People]:
    """tracks.json frames -> People per frame (every role; possession filters roles)."""
    out = []
    for frame in tracks_frames:
        tracks = frame["tracks"]
        out.append(People(
            np.asarray([t["track_id"] for t in tracks], int),
            np.asarray([t["bbox_xyxy"] for t in tracks], float).reshape(-1, 4),
            tuple(t.get("role") or "unknown" for t in tracks),
        ))
    return out


def ball_artifact(result: BallTrackResult, video: dict, provenance: dict, schema_version: str,
                  config: BallTrackConfig) -> dict:
    """The ball.json payload (validated by schemas.BallArtifact)."""
    chosen = set(result.selected)
    return {
        "schema_version": schema_version,
        "video": video,
        "provenance": provenance,
        "config": config.model_dump(),
        "stats": result.stats,
        "tracklets": [
            {
                "tracklet_id": tr.tracklet_id,
                "first_frame_index": result.frames[tr.positions[0]].frame_index,
                "last_frame_index": result.frames[tr.positions[-1]].frame_index,
                "detections": len(tr.positions),
                "max_score": round(tr.max_score, 4),
                "weight": round(tr.weight, 4),
                "static": tr.static,
                "selected": tr.tracklet_id in chosen,
            }
            for tr in result.tracklets
            if len(tr.positions) >= config.min_tracklet_detections
        ],
        "frames": [state.to_dict() for state in result.frames],
    }
