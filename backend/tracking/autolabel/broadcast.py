"""Offline, verified video windows for registered broadcast training splits."""

from dataclasses import dataclass
from pathlib import Path

import av
import cv2
import numpy as np

from tracking.autolabel import acc
from tracking.autolabel.decide import match_boxes
from tracking.autolabel.evidence import Detectors
from tracking.ball_detect import BallDetector, merge_candidates
from tracking.ball_track import People, track_ball
from tracking.config import WEIGHTS_DIR, BallDetectConfig, BallTrackConfig
from tracking.footage import check_frames, load_footage
from tracking.labeling import box_iou, role_evidence, sha256_file

GROUP = "g002-a"
FPS = 29.97
RADIUS = 6
BALL = WEIGHTS_DIR / "ball-v1" / "best.pt"


@dataclass(frozen=True)
class Profile:
    width: int
    height: int
    fps: float
    step: int = 1


# Keep ~0.2 s on each side at either frame rate. Offsets always count source frames.
SD = Profile(640, 360, FPS)
HD = Profile(1920, 1080, 60000 / 1001, step=2)
PROFILES = {GROUP: SD, acc.GROUP: HD}


class Broadcast:
    """No panorama court or uniform assumptions. Never open a held-out group."""

    def __init__(self, info):
        video = info["video"]
        group = info["group_id"]
        if group not in PROFILES:
            raise ValueError("No broadcast training profile for this group")
        self.group = load_footage().groups[group]
        self.path = Path(video["path"])
        if (
            self.group.held_out
            or info.get("quarantined")
            or video["sha256"] != self.group.video_sha256
            or (video["width"], video["height"]) != (self.profile.width, self.profile.height)
            or sha256_file(self.path) != video["sha256"]
        ):
            raise ValueError("Wrong source for the broadcast training split")

    @property
    def profile(self):
        return PROFILES[self.group.id]

    def __enter__(self):
        if self.profile == HD:
            # Use the same AV1 decoder as labeling.sample. The WebM stores
            # millisecond timestamps and reports an approximate average rate.
            self.container = av.open(str(self.path))
            try:
                self.stream = self.container.streams.video[0]
                self.stream.thread_type = "AUTO"
                rate = self.stream.average_rate
                if rate is None or abs(float(rate) - self.profile.fps) > 0.001:
                    raise ValueError("Unexpected frame rate for the HD broadcast")
            except BaseException:
                self.container.close()
                raise
            return self
        self.cap = cv2.VideoCapture(str(self.path))
        if not self.cap.isOpened() or abs(self.cap.get(cv2.CAP_PROP_FPS) - FPS) > 0.001:
            self.cap.release()
            raise ValueError("Cannot open the registered broadcast at 29.97 fps")
        return self

    def __exit__(self, *args):
        if self.profile == HD:
            self.container.close()
        else:
            self.cap.release()

    def preview(self, index, reference_path, offsets):
        """Decode the original picture or a filmstrip in memory, without another JPEG pass."""
        with self:
            images = self.window(index, cv2.imread(str(reference_path)))
        if offsets != [0] and offsets != list(images):
            raise ValueError("Replay does not match the verified training window")
        pixels = images[0] if offsets == [0] else np.vstack(list(images.values()))
        ok, data = cv2.imencode(".png", pixels, [cv2.IMWRITE_PNG_COMPRESSION, 1])
        if not ok:
            raise ValueError("Could not encode broadcast preview")
        return data.tobytes(), "image/png"

    def window(self, index, reference):
        first, last = self.group.frames
        step, fps = self.profile.step, self.profile.fps
        # The time limit is exclusive even when the final nominal frame rounds to it.
        indices = [
            i
            for i in range(index - RADIUS * step, index + RADIUS * step + 1, step)
            if first <= i <= last and self.group.start_s <= i / fps < self.group.end_s
        ]
        if index not in indices:
            raise ValueError("Frame outside broadcast training split")
        check_frames(self.group.video_sha256, self.group.id, [(i, i / fps) for i in indices])
        if self.profile == HD:
            images = self._webm(index, indices)
        else:
            images = self._mp4(index, indices)
        if (
            reference is None
            or reference.shape != images[0].shape
            or cv2.absdiff(reference, images[0]).mean() > 5
        ):
            raise ValueError(f"Broadcast frame {index} does not match the sample")
        return images

    def _webm(self, index, indices):
        """Seek to the previous keyframe and require every requested presentation time."""
        fps = self.profile.fps
        tick = float(self.stream.time_base)
        tolerance = tick / 2 + 1e-9  # one half-tick of rounding in the WebM
        self.container.seek(int(indices[0] / fps / tick), stream=self.stream)
        images = {}
        for frame in self.container.decode(self.stream):
            i = indices[len(images)]
            if frame.time is None:
                raise ValueError("Missing broadcast timestamp")
            delta = frame.time - i / fps
            if delta < -tolerance:
                continue
            if delta > tolerance or (frame.width, frame.height) != (
                self.profile.width,
                self.profile.height,
            ):
                break
            images[i - index] = frame.to_ndarray(format="bgr24")
            if len(images) == len(indices):
                return images
        raise ValueError(f"Cannot decode broadcast frame {indices[len(images)]}")

    def _mp4(self, index, indices):
        if not self.cap.set(cv2.CAP_PROP_POS_FRAMES, indices[0]):
            raise ValueError("Cannot seek to broadcast sample")
        images = {}
        for i in indices:
            ok, image = self.cap.read()
            if not ok or image.shape != (360, 640, 3):
                raise ValueError(f"Cannot decode broadcast frame {i}")
            images[i - index] = image
        return images


class BroadcastDetectors(Detectors):
    def __init__(self, device="0"):
        super().__init__(device)
        self.ball = BallDetector(
            BALL,
            BallDetectConfig(
                device=device, min_height=720, confidence=0.035, top_k=6, batch_size=4
            ),
        )

    def observe(self, film, target, index):
        frames = film.window(index, target)
        images = list(frames.values())
        # Native plus a second scale (720p) for both source resolutions.
        big = self.ball.detect_batch(images)
        small = self.ball._predict(images, min(film.profile.width, 1280))
        balls = {}
        for dt, high, raw in zip(frames, big, small, strict=True):
            low, _ = self.ball._split(*raw)
            balls[str(dt)] = [
                high.balls.astype(float).round(4).tolist(),
                low.astype(float).round(4).tolist(),
            ]
        general = self._predict(self.people, frames[0], 1280, [0, 32])
        balls["0"].append(general[general[:, 5] == 32, :5].round(4).tolist())
        roles = {}
        role_size = 1280 if film.profile == HD else 960
        for sample in (-3, -1, 0, 1, 3):
            dt = sample * film.profile.step
            if dt in frames:
                rows = self._predict(self.roles, frames[dt], role_size, [0, 1])
                roles[str(dt)] = rows.round(4).tolist()
        return {
            "people": general[general[:, 5] == 0, :5].round(4).tolist(),
            "roles": roles,
            "balls": balls,
            "cuts": cuts(frames),
        }


def cuts(frames):
    """Reject disjoint shots before matching people or the ball."""
    changes = []
    previous = None
    for offset, image in frames.items():
        gray = cv2.resize(
            cv2.cvtColor(image, cv2.COLOR_BGR2GRAY), (80, 45), interpolation=cv2.INTER_AREA
        )
        if previous is not None and cv2.absdiff(gray, previous).mean() > 35:
            changes.append(offset)
        previous = gray
    return changes


def same_shot(dt, changes):
    return not any(min(0, dt) < cut <= max(0, dt) for cut in changes)


def independent_votes(boxes, rows):
    """A detection can support one body only, even when a second box overlaps it."""
    rows = np.asarray(rows, float).reshape(-1, 6)
    votes = np.zeros((len(boxes), 2))
    # The role model may predict both classes for the same person. Keep the
    # strongest box as the anchor, preserving conflicting scores on that box.
    anchors = []
    for row in rows[rows[:, 4].argsort()[::-1]]:
        if not anchors or box_iou(row[:4], np.asarray(anchors)).max() < 0.75:
            anchors.append(row[:4])
    anchors = np.asarray(anchors).reshape(-1, 4)
    scores = role_evidence(anchors, rows, 0.75)
    for i, j in match_boxes(boxes, anchors, 0.38).items():
        votes[i] = scores[j, :2]
    return votes


def select_people(record, original, *, court=None):
    """Keep the original multi-view teacher as a prior on this tighter camera.

    Recover a missed body only if the role detector corroborates the general
    detector in the target and in other pictures. No ten-player quota.
    """
    general = np.asarray(record["people"], float).reshape(-1, 5)
    before = original[original[:, 0] < 2]
    match = box_iou(general[:, :4], before[:, 1:])
    extra = np.ones(len(general), bool)
    for i in match_boxes(general[:, :4], before[:, 1:], 0.35):
        extra[i] = False
    if len(before):
        extra &= match.max(1) < 0.75
    extra &= general[:, 4] >= 0.25
    boxes = np.vstack((before[:, 1:], general[extra, :4]))
    scores = match.max(0) if len(general) else np.zeros(len(before))
    scores = np.r_[
        np.where(scores >= 0.45, general[match.argmax(0), 4] if len(general) else 0, 0),
        general[extra, 4],
    ]
    evidence = {
        int(key): independent_votes(boxes, rows)
        for key, rows in record["roles"].items()
        if same_shot(int(key), record["cuts"])
    }
    kept, excluded = [], []
    for i, box in enumerate(boxes):
        votes = np.array([arr[i] for arr in evidence.values()])
        strongest = np.max(votes, axis=1)
        supported = strongest >= 0.35
        role = int(votes.sum(0).argmax())
        agree = int(np.sum(supported & (votes.argmax(1) == role)))
        current = evidence[0][i]
        flags = []
        if i < len(before):
            prior = int(before[i, 0])
            if role != prior:
                flags.append("role_ambiguous")
                if agree < 3 or current[role] < 0.5 or current[prior] > 0.25:
                    role = prior
            if np.sum(supported) < 2:
                flags.append("no_temporal_match")
        else:
            persistent_official = (
                role == 1
                and current[1] >= 0.10
                and current[1] > current[0]
                and np.sum((votes[:, 1] >= 0.45) & (votes[:, 1] > votes[:, 0])) >= 3
            )
            if not persistent_official and (scores[i] < 0.4 or current[role] < 0.3 or agree < 3):
                if scores[i] > 0.45 and current.max() > 0.1:
                    excluded.append({"index": i, "reason": "weak_role", "xyxy": box.tolist()})
                continue
            if persistent_official and (scores[i] < 0.4 or current[1] < 0.3):
                flags.append("role_ambiguous")
            flags.append("recovered")
        if court is not None:
            checked, reason = court.role(box, role, votes)
            if checked is None:
                excluded.append({"index": i, "reason": reason, "xyxy": box.tolist()})
                continue
            if checked != role:
                flags.append("uniform_change")
                role = checked
        confidence = float(max(scores[i], current.max()))
        if confidence < 0.5:
            flags.append("low_score")
        kept.append(
            {"cls": role, "xyxy": box.tolist(), "score": round(confidence, 3), "flags": flags}
        )
    return kept, excluded


def ball_candidates(passes, height=360):
    """Remove out-of-scale objects, including the persistent round broadcast logo."""
    hits = []
    scale = height / 360
    for view in passes:
        for x, y, r, b, score in view:
            w, h = r - x, b - y
            if 4 * scale <= min(w, h) and max(w, h) <= 29 * scale and 0.5 <= w / h <= 2:
                hits.append([x, y, r, b, score])
    return merge_candidates(np.asarray(hits), 8)


def select_ball(record, profile=SD, *, court=None):
    """Motion can confirm a measurement or suggest a location, never label a gap."""
    frames, people = [], []
    for dt in sorted(map(int, record["balls"])):
        passes = record["balls"][str(dt)]
        if dt == 0 and court is not None:
            # Check the actual annotated picture before merging the two scales.
            # A higher-scoring logo must not suppress a visible ball.
            passes = [[row for row in view if acc.ball_visible(court.image, row)] for view in passes]
        candidates = ball_candidates(passes, profile.height)
        frames.append((dt, dt / profile.fps, candidates))
        # Use nearby people for scale and motion noise only. No identity is
        # inferred across frames, so interpolation never assumes a shared holder.
        key = min(map(int, record["roles"]), key=lambda n: abs(n - dt))
        rows = np.asarray(record["roles"][str(key)]).reshape(-1, 6)
        boxes = rows[rows[:, 4] >= 0.35, :4] if same_shot(dt, record["cuts"]) else np.empty((0, 4))
        people.append(People(np.arange(len(boxes)) + 1000 * dt, boxes))
    track = track_ball(
        frames,
        people,
        set(record["cuts"]),
        profile.height,
        BallTrackConfig(min_score=0.06, confirm_score=0.32, max_gap_s=0.17, max_coast_s=0.14),
    )
    state = next(s for s in track.frames if s.frame_index == 0)
    if state.state == "observed":
        flags = ["ball_low"] if state.score < 0.5 else []
        return {
            "cls": 2,
            "xyxy": list(state.bbox_xyxy),
            "score": round(state.score, 4),
            "flags": flags,
        }, None
    if (
        court is None
        and state.state == "interpolated"
        and 0 <= state.xy[0] < profile.width
        and 0 <= state.xy[1] < profile.height
    ):
        return None, [round(v, 2) for v in state.xy]
    return None, None
