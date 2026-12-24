"""Possession attribution -> possession.json (roadmap 2.3b).

Inference, not detection. Per frame the state is one of
    ("player", track_id)  that player has the ball (only tracks whose role is in
                          PossessionConfig.roles, i.e. never a referee)
    ("in_air", None)      pass or shot in flight, or a loose ball nobody controls
    ("unknown", None)     no ball evidence and no reason to keep the last holder
decoded jointly over the clip by an HMM (Viterbi for the path, forward-backward for
each frame's posterior = its `confidence`).

Emission costs (negative log-likelihoods, per 30 fps frame, scaled by 30 x dt so a
stride-2 run behaves the same):
- ball seen or filled: holder j costs 0.5 (d_j / carry_sigma)^2, d_j = distance from the
  ball to j's carry region in j's own box heights (ball_track.carry_distance), and is
  impossible beyond max_carry_distance. in_air costs 0.5 ((in_air_distance - d_min)+ /
  carry_sigma)^2, halved on ballistic fills. unknown is discouraged while the ball is
  visible. Filled (interpolated) frames count half.
- ball missing: holder pays missing_hold_cost per frame, in_air twice that, unknown
  missing_unknown_cost; so a holder survives a short occlusion and then fades to unknown.
Transition costs: switch_cost (holder -> other holder), air_cost (holder <-> in_air),
unknown_cost (to or from unknown); free at a camera cut.

Holder segments shorter than min_hold_s are relabeled in_air when they touch a flight
segment (a ball passing a player's hands), else unknown.

Distances come from `distances_fn(ball_xy, people)` -> {track_id: distance}; the default
is image-space carry distance. A court-space version (trajectories.json, feet) can
replace it without touching the HMM: that is the seam for Phase 3.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from itertools import pairwise

import numpy as np

from tracking.ball_track import People, carry_distance
from tracking.config import PossessionConfig

UNKNOWN = ("unknown", None)
IN_AIR = ("in_air", None)
REFERENCE_FPS = 30.0
VISIBLE_UNKNOWN_COST = 3.0

DistancesFn = Callable[[Sequence[float], People], dict[int, float]]


def image_distances(ball_xy: Sequence[float], people: People) -> dict[int, float]:
    return {int(i): carry_distance(ball_xy, box) for i, box in zip(people.ids, people.boxes)}


def eligible(people: People, roles: Sequence[str]) -> People:
    keep = [k for k, role in enumerate(people.roles) if role in roles]
    return People(people.ids[keep], people.boxes[keep], tuple(people.roles[k] for k in keep))


@dataclass(frozen=True)
class PossessionFrame:
    frame_index: int
    timestamp_s: float
    state: str
    track_id: int | None
    confidence: float

    def to_dict(self) -> dict:
        return {"frame_index": self.frame_index, "timestamp_s": self.timestamp_s,
                "state": self.state, "track_id": self.track_id,
                "confidence": round(self.confidence, 4)}


def emissions(ball: dict, people: People, config: PossessionConfig, weight: float,
              distances_fn: DistancesFn) -> dict[tuple, float]:
    """State -> cost for one frame. `ball` is a ball.json frame."""
    costs: dict[tuple, float] = {}
    if ball["state"] == "missing" or ball["xy"] is None:
        for track_id in people.ids:
            costs[("player", int(track_id))] = config.missing_hold_cost * weight
        costs[IN_AIR] = 2 * config.missing_hold_cost * weight
        costs[UNKNOWN] = config.missing_unknown_cost * weight
        return costs
    strength = weight * (0.5 if ball["state"] == "interpolated" else 1.0)
    distances = distances_fn(ball["xy"], people)
    for track_id, distance in distances.items():
        if distance <= config.max_carry_distance:
            costs[("player", track_id)] = strength * 0.5 * (distance / config.carry_sigma) ** 2
    nearest = min(distances.values(), default=math.inf)
    shortfall = max(0.0, config.in_air_distance - nearest)
    air = strength * 0.5 * (shortfall / config.carry_sigma) ** 2
    costs[IN_AIR] = air * (0.5 if ball.get("method") == "ballistic" else 1.0)
    costs[UNKNOWN] = VISIBLE_UNKNOWN_COST * strength
    return costs


def transition(a: tuple, b: tuple, config: PossessionConfig) -> float:
    if a == b:
        return 0.0
    if a == UNKNOWN or b == UNKNOWN:
        return config.unknown_cost
    if a == IN_AIR or b == IN_AIR:
        return config.air_cost
    return config.switch_cost


def _logsumexp(values: np.ndarray) -> float:
    peak = float(np.max(values))
    return peak + float(np.log(np.sum(np.exp(values - peak)))) if np.isfinite(peak) else peak


def decode(
    ball_frames: Sequence[dict],
    people: Sequence[People],
    cuts: set[int],
    config: PossessionConfig,
    distances_fn: DistancesFn = image_distances,
) -> list[PossessionFrame]:
    """Viterbi path + forward-backward posteriors over variable per-frame state sets."""
    if len(ball_frames) != len(people):
        raise ValueError("ball.json and tracks.json must cover the same frames")
    if not ball_frames:
        return []
    times = [frame["timestamp_s"] for frame in ball_frames]
    steps = np.diff(times, prepend=times[0] - 1 / REFERENCE_FPS)
    states, costs = [], []
    for frame, crowd, dt in zip(ball_frames, people, steps):
        players = eligible(crowd, config.roles)
        emission = emissions(frame, players, config, REFERENCE_FPS * float(dt), distances_fn)
        keys = list(emission)
        states.append(keys)
        costs.append(np.array([emission[k] for k in keys]))

    def trans_matrix(t: int) -> np.ndarray:
        free = ball_frames[t]["frame_index"] in cuts
        return np.array([[0.0 if free else transition(a, b, config) for b in states[t]]
                         for a in states[t - 1]])

    count = len(ball_frames)
    # Viterbi (costs) and forward (log potentials).
    best = [costs[0]]
    back = [None]
    forward = [-costs[0]]
    matrices = [None]
    for t in range(1, count):
        matrix = trans_matrix(t)
        matrices.append(matrix)
        total = best[-1][:, None] + matrix
        back.append(np.argmin(total, axis=0))
        best.append(total.min(axis=0) + costs[t])
        forward.append(np.array([_logsumexp(forward[-1] - matrix[:, j])
                                 for j in range(len(states[t]))]) - costs[t])
    backward = [None] * count
    backward[-1] = np.zeros(len(states[-1]))
    for t in range(count - 2, -1, -1):
        matrix = matrices[t + 1]
        backward[t] = np.array([_logsumexp(-matrix[i] - costs[t + 1] + backward[t + 1])
                                for i in range(len(states[t]))])
    path = [int(np.argmin(best[-1]))]
    for t in range(count - 1, 0, -1):
        path.append(int(back[t][path[-1]]))
    path.reverse()
    out = []
    for t, index in enumerate(path):
        log_marginal = forward[t] + backward[t]
        posterior = float(np.exp(log_marginal[index] - _logsumexp(log_marginal)))
        kind, track_id = states[t][index]
        out.append(PossessionFrame(ball_frames[t]["frame_index"], times[t], kind, track_id,
                                   posterior))
    return out


def _runs(frames: Sequence[PossessionFrame]) -> list[tuple[int, int]]:
    """(first, last) positions of maximal runs with the same (state, track_id)."""
    runs: list[list[int]] = []
    for k, frame in enumerate(frames):
        head = frames[runs[-1][0]] if runs else None
        if head is not None and (head.state, head.track_id) == (frame.state, frame.track_id):
            runs[-1][1] = k
        else:
            runs.append([k, k])
    return [(first, last) for first, last in runs]


def _end_s(frames: Sequence[PossessionFrame], last: int) -> float:
    """Half-open end: the next frame's time, or one median step past the last frame."""
    if last + 1 < len(frames):
        return frames[last + 1].timestamp_s
    step = (frames[-1].timestamp_s - frames[0].timestamp_s) / max(len(frames) - 1, 1)
    return frames[last].timestamp_s + step


def segments(frames: Sequence[PossessionFrame]) -> list[dict]:
    """Runs of one state over [start_s, end_s)."""
    return [
        {
            "state": frames[first].state,
            "track_id": frames[first].track_id,
            "start_frame_index": frames[first].frame_index,
            "end_frame_index": frames[last].frame_index,
            "start_s": frames[first].timestamp_s,
            "end_s": _end_s(frames, last),
            "mean_confidence": round(
                float(np.mean([f.confidence for f in frames[first:last + 1]])), 4),
        }
        for first, last in _runs(frames)
    ]


def enforce_min_hold(frames: list[PossessionFrame], min_hold_s: float) -> list[PossessionFrame]:
    """Relabel holder runs shorter than min_hold_s: in_air if a neighbor is in flight."""
    if min_hold_s <= 0 or not frames:
        return frames
    frames = list(frames)
    runs = _runs(frames)
    states = [frames[first].state for first, _ in runs]
    for k, (first, last) in enumerate(runs):
        if states[k] != "player" or _end_s(frames, last) - frames[first].timestamp_s >= min_hold_s:
            continue
        neighbors = {states[j] for j in (k - 1, k + 1) if 0 <= j < len(runs)}
        state = "in_air" if "in_air" in neighbors else "unknown"
        for i in range(first, last + 1):
            f = frames[i]
            frames[i] = PossessionFrame(f.frame_index, f.timestamp_s, state, None, f.confidence)
    return frames


def summarize(frames: Sequence[PossessionFrame], runs: Sequence[dict]) -> dict:
    duration = frames[-1].timestamp_s - frames[0].timestamp_s if len(frames) > 1 else 0.0
    holds = [r for r in runs if r["state"] == "player"]
    changes = sum(1 for a, b in pairwise(holds) if a["track_id"] != b["track_id"])
    # A flip: holder A -> (anything shorter than 0.5 s) -> A again.
    flips = sum(
        1 for a, mid, b in zip(runs, runs[1:], runs[2:])
        if a["state"] == b["state"] == "player" and a["track_id"] == b["track_id"]
        and mid["end_s"] - mid["start_s"] < 0.5
    )
    share = {s: sum(f.state == s for f in frames) / len(frames)
             for s in ("player", "in_air", "unknown")} if frames else {}
    return {
        "frames": len(frames),
        "duration_s": round(duration, 3),
        "state_share": {k: round(v, 4) for k, v in share.items()},
        "holder_segments": len(holds),
        "distinct_holders": len({r["track_id"] for r in holds}),
        "holder_changes": changes,
        "holder_changes_per_min": round(changes / duration * 60, 2) if duration else None,
        "holder_flips": flips,
        "median_hold_s": round(float(np.median([r["end_s"] - r["start_s"] for r in holds])), 3)
        if holds else None,
        "note": "Label-free proxies; accuracy needs a corrected possession ground truth.",
    }


def possession_artifact(ball_payload: dict, people: Sequence[People], cuts: set[int],
                        config: PossessionConfig, provenance: dict, schema_version: str,
                        distances_fn: DistancesFn = image_distances) -> dict:
    """The possession.json payload (validated by schemas.PossessionArtifact)."""
    frames = enforce_min_hold(
        decode(ball_payload["frames"], people, cuts, config, distances_fn), config.min_hold_s)
    runs = segments(frames)
    return {
        "schema_version": schema_version,
        "video": ball_payload["video"],
        "provenance": provenance,
        "config": config.model_dump(),
        "summary": summarize(frames, runs),
        "segments": runs,
        "frames": [frame.to_dict() for frame in frames],
    }


# --------------------------------------------------------------------------- debug preview

BALL_COLORS = {"detected": (0, 255, 0), "held": (0, 220, 255), "ballistic": (255, 255, 0)}


def write_preview(path, video, decode_config, tracks_frames, ball_payload, possession_payload):
    """Silent H.264 debug video: people, the ball (green seen, yellow held fill, cyan
    ballistic fill) and the holder (thick white box) with the state in the header."""
    from fractions import Fraction

    import av
    import cv2

    from tracking.decode import VideoReader
    from tracking.schemas import VideoMetadata
    from tracking.viz import track_color

    meta = VideoMetadata.model_validate(ball_payload["video"])
    with (
        VideoReader(video, decode_config) as reader,
        av.open(str(path), mode="w", format="mp4", options={"movflags": "+faststart"}) as out,
    ):
        stream = out.add_stream(
            "libx264", rate=Fraction(str(meta.fps / decode_config.stride)).limit_denominator(100000))
        stream.width, stream.height = meta.width + meta.width % 2, meta.height + meta.height % 2
        stream.pix_fmt = "yuv420p"
        stream.time_base = Fraction(1, 90000)
        stream.codec_context.time_base = Fraction(1, 90000)
        stream.options = {"crf": "23", "preset": "fast", "bf": "0"}
        thickness = max(1, round(meta.height / 540))
        frames = zip(reader, tracks_frames, ball_payload["frames"], possession_payload["frames"],
                     strict=True)
        for frame, tracked, ball, owner in frames:
            image = frame.image.copy()
            holder = owner["track_id"] if owner["state"] == "player" else None
            for track in tracked["tracks"]:
                x1, y1, x2, y2 = (round(v) for v in track["bbox_xyxy"])
                is_holder = track["track_id"] == holder
                color = (255, 255, 255) if is_holder else track_color(track["track_id"],
                                                                       track.get("role"))
                cv2.rectangle(image, (x1, y1), (x2, y2), color,
                              3 * thickness if is_holder else thickness)
                cv2.putText(image, str(track["track_id"]), (x1, max(12, y1 - 3)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.35 * thickness, color, thickness)
            if ball["xy"] is not None:
                center = tuple(round(v) for v in ball["xy"])
                radius = max(6, round(meta.height / 70))
                cv2.circle(image, center, radius, BALL_COLORS[ball["method"]], 2 * thickness)
            label = owner["state"] if holder is None else f"holder {holder}"
            header = (f"{frame.timestamp_s:6.2f}s  ball {ball['state'][:4]}  {label}  "
                      f"p={owner['confidence']:.2f}")
            cv2.putText(image, header, (8, 8 + 14 * thickness), cv2.FONT_HERSHEY_SIMPLEX,
                        0.45 * thickness, (255, 255, 255), thickness + 1)
            image = cv2.copyMakeBorder(image, 0, image.shape[0] % 2, 0, image.shape[1] % 2,
                                       cv2.BORDER_CONSTANT)
            encoded = av.VideoFrame.from_ndarray(image, format="bgr24")
            encoded.pts = round(frame.timestamp_s * 90000)
            encoded.time_base = Fraction(1, 90000)
            for packet in stream.encode(encoded):
                out.mux(packet)
        for packet in stream.encode():
            out.mux(packet)
